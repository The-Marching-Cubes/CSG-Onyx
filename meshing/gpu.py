"""Runs the meshing passes on the GPU with wgpu.

    mesher = GpuMesher(result.wgsl)
    mesh = mesher.run(MeshSettings(voxel_size=1e-4), progress=callback)

Passes
  1. Octree descent, one level per pass, from the region's root cube down to
     brick cells (8^3 voxels). Children that the SDF proves empty are dropped,
     so a 1 km region costs only a few extra levels.
  2. Marching Cubes over the surviving bricks, in chunks sized to take about
     a quarter second each (no GPU timeouts, quick cancel).
  3. CPU weld of shared edge vertices (mesh.weld).
  4. Optional smooth normals from the SDF gradient at each vertex.
"""

import math
import struct
import threading
import time

import numpy as np
import wgpu

from . import shaders as sh
from .mc_table import gpu_table
from .mesh import Mesh, weld
from .options import MeshSettings

COUNTER_SIZE = 16
MAX_GROUPS = 65535
TARGET_SECONDS = 0.25


class MeshError(Exception):
    """Meshing can't go on (no GPU, too much surface, nothing to mesh...)."""


class MeshCancelled(MeshError):
    pass


_device_lock = threading.Lock()
_device = None


def gpu_device():
    """A shared compute device with roomy storage buffer limits, or MeshError."""
    global _device
    with _device_lock:
        if _device is None:
            try:
                adapter = wgpu.gpu.request_adapter_sync(power_preference="high-performance")
                lim = adapter.limits
                wanted = {
                    "max-storage-buffer-binding-size":
                        min(lim["max-storage-buffer-binding-size"], 1 << 30),
                    "max-buffer-size": min(lim["max-buffer-size"], 1 << 30),
                }
                _device = adapter.request_device_sync(required_limits=wanted)
            except Exception as error:
                raise MeshError(f"no usable GPU for meshing: {error}") from None
        return _device


def _groups(n_groups):
    """Spread a 1D workgroup count over x and y (x is capped at 65535)."""
    gx = max(1, min(n_groups, MAX_GROUPS))
    return gx, max(1, math.ceil(n_groups / gx))


class GpuMesher:
    def __init__(self, sdf_wgsl: str, device=None):
        self.device = device or gpu_device()
        self.limit = self.device.limits["max-storage-buffer-binding-size"]
        # starting chunk sizes and output room; tests shrink them to hit every path
        self.descend_chunk = 4096                       # parent cells per dispatch
        self.brick_chunk = 256                          # bricks per dispatch
        self.record_capacity = min(self.limit, 256 << 20) // 16   # vertex records
        try:
            self._descend = self._pipeline(sh.module(sdf_wgsl, "descend"), "mc_descend")
            self._bricks = self._pipeline(sh.module(sdf_wgsl, "bricks"), "mc_mesh_bricks")
            self._normals = self._pipeline(sh.module(sdf_wgsl, "normals"), "mc_normals_main")
        except Exception as error:
            raise MeshError(f"the mesher's shaders didn't compile: {error}") from None

    # ---- plumbing --------------------------------------------------------

    def _pipeline(self, code, entry):
        module = self.device.create_shader_module(code=code)
        return self.device.create_compute_pipeline(
            layout=wgpu.AutoLayoutMode.auto, compute={"module": module, "entry_point": entry})

    def _buffer(self, size, usage):
        return self.device.create_buffer(size=max(16, int(size)), usage=usage)

    def _storage(self, size):
        U = wgpu.BufferUsage
        return self._buffer(size, U.STORAGE | U.COPY_DST | U.COPY_SRC)

    def _bind(self, pipeline, buffers):
        return self.device.create_bind_group(
            layout=pipeline.get_bind_group_layout(0),
            entries=[{"binding": i, "resource": {"buffer": b, "offset": 0, "size": b.size}}
                     for i, b in enumerate(buffers)])

    def _dispatch(self, pipeline, bind_group, groups):
        encoder = self.device.create_command_encoder()
        cpass = encoder.begin_compute_pass()
        cpass.set_pipeline(pipeline)
        cpass.set_bind_group(0, bind_group)
        cpass.dispatch_workgroups(*_groups(groups))
        cpass.end()
        self.device.queue.submit([encoder.finish()])

    def _read_u32(self, buffer, count, offset=0):
        if count == 0:
            return np.zeros(0, dtype=np.uint32)
        data = self.device.queue.read_buffer(buffer, offset, count * 4)
        return np.frombuffer(data, dtype=np.uint32).copy()

    def _zero_counter(self, counter):
        self.device.queue.write_buffer(counter, 0, bytes(COUNTER_SIZE))

    @staticmethod
    def _report(progress, fraction, message):
        if progress is not None and progress(min(max(fraction, 0.0), 1.0), message) is False:
            raise MeshCancelled("export cancelled")

    # ---- the passes ------------------------------------------------------

    def run(self, settings: MeshSettings, progress=None) -> Mesh:
        try:
            settings.check()
        except ValueError as error:
            raise MeshError(str(error)) from None
        start = time.perf_counter()
        depth = settings.depth()
        brick_level = depth - sh.BRICK_LEVELS
        voxel = settings.voxel_size
        half = settings.effective_half_size()
        center = tuple(float(x) for x in settings.root_center)

        capacity = max(64, min(settings.max_bricks, self.limit // 16))
        bricks, n_bricks, reached = self._descend_octree(settings, half, brick_level, capacity,
                                                         progress)
        limited_by = []                             # which limits coarsened the voxels
        if reached < brick_level:                   # the next level didn't fit: mesh this one
            limited_by.append("brick limit")
            depth -= brick_level - reached
            voxel *= 2 ** (brick_level - reached)

        while True:
            records, projected = self._mesh_bricks(center, voxel, depth, bricks, n_bricks,
                                                   settings.max_triangles, progress)
            if records is not None:
                break
            # Too many triangles. A level up has ~4x fewer, and bricks are integer
            # coords, so their parents are just ijk >> k: no new descent needed.
            k = max(1, math.ceil(math.log(projected / (0.8 * settings.max_triangles), 4)))
            if settings.strict or depth - k < sh.BRICK_LEVELS:
                bricks.destroy()
                raise MeshError(
                    f"the mesh would have about {projected / 1e6:.1f} million triangles, more "
                    f"than the limit of {settings.max_triangles / 1e6:g} million. Use a bigger "
                    "voxel size or a smaller region, and check the script's length unit: the "
                    "voxel size has to suit the model's size.")
            n_bricks = self._coarsen(bricks, n_bricks, k)
            depth -= k
            voxel *= 2 ** k
            if "triangle limit" not in limited_by:
                limited_by.append("triangle limit")
        bricks.destroy()

        self._report(progress, 0.9, "Welding vertices")
        mesh = weld(records, center, voxel, 2 ** (depth - 1))
        if len(mesh.faces) == 0:
            raise MeshError("the surface didn't cross any voxel; try a smaller voxel size")
        if settings.normals:
            self._report(progress, 0.95, "Computing normals")
            mesh.normals = self._vertex_normals(center, voxel, mesh.vertices, progress)

        mesh.info.update(depth=depth, voxel=voxel, requested_voxel=settings.voxel_size,
                         limited_by=tuple(limited_by), bricks=n_bricks, region_half_size=half,
                         seconds=time.perf_counter() - start)
        self._report(progress, 1.0, "Done")
        return mesh

    def _descend_octree(self, s, half, brick_level, capacity, progress):
        """Cells the surface may pass through, at the brick level or, if a level
        doesn't fit in `capacity`, at the deepest one that does.
        Returns (buffer, count, level reached)."""
        U = wgpu.BufferUsage
        cells = [self._storage(capacity * 16), self._storage(capacity * 16)]
        counter = self._storage(COUNTER_SIZE)
        params = self._buffer(48, U.UNIFORM | U.COPY_DST)
        binds = [self._bind(self._descend, [params, cells[i], cells[1 - i], counter])
                 for i in (0, 1)]

        self.device.queue.write_buffer(cells[0], 0, bytes(16))    # the root, ijk = 0
        count, cur = 1, 0
        chunk = self.descend_chunk
        growth = []                     # survivors per parent, by level
        for level in range(brick_level):
            self._report(progress, 0.25 * level / max(brick_level, 1),
                         f"Octree level {level + 1} of {brick_level}: {count:,} cells")
            child_size = 2 * half / 2 ** (level + 1)
            child_offset = 2 ** (level + 1) - 1
            self._zero_counter(counter)
            first = 0
            while first < count:
                n = min(chunk, count - first)
                self.device.queue.write_buffer(params, 0, struct.pack(
                    sh.DESCEND_PARAMS, *s.root_center, child_size, child_offset,
                    n, capacity, s.margin, first, 0, 0, 0))
                t0 = time.perf_counter()
                self._dispatch(self._descend, binds[cur], math.ceil(n * 8 / sh.WORKGROUP))
                found = int(self._read_u32(counter, 1)[0])     # waits for the GPU
                chunk = self._next_chunk(chunk, n, time.perf_counter() - t0, 1 << 22)
                first += n
                self._report(progress, 0.25 * (level + first / count) / max(brick_level, 1),
                             f"Octree level {level + 1} of {brick_level}: {count:,} cells")
            growth.append(found / count)
            if found > capacity:
                # A surface makes the cell count grow about 4x per level. Close to 8x
                # means nearly every cell survives: the SDF is tiny far from the part,
                # and a coarser level would have voxels bigger than the part.
                if len(growth) >= 3 and min(growth[-3:]) > 6.0:
                    for b in cells:
                        b.destroy()
                    raise MeshError(
                        f"the distance field is too weak to skip empty space: nearly every "
                        f"cell survived down to level {level + 1} ({found:,} cells), so a "
                        "bigger brick limit won't help. A warp or a non-uniform scale "
                        "probably shrinks the distance far from the part. Fit the region "
                        "to the model, or use a custom region around it.")
                if s.strict:
                    for b in cells:
                        b.destroy()
                    raise MeshError(
                        f"too much surface: level {level + 1} needs {found:,} cells, more than "
                        f"the limit of {capacity:,}. Use a bigger voxel size, a smaller region, "
                        "or hide unbounded solids (plane, repeat, helix_infinite...)")
                cells[1 - cur].destroy()            # the children didn't all fit
                return cells[cur], count, level
            if found == 0:
                for b in cells:
                    b.destroy()
                raise MeshError("no surface inside the export region")
            count, cur = found, 1 - cur
        cells[1 - cur].destroy()
        return cells[cur], count, brick_level

    @staticmethod
    def _next_chunk(chunk, used, seconds, cap):
        """Grow or shrink a chunk so a dispatch takes about TARGET_SECONDS."""
        if used < chunk:
            return chunk
        factor = TARGET_SECONDS / max(seconds, 1e-4)
        return int(min(max(chunk * min(max(factor, 0.5), 2.0), 1), cap))

    def _mesh_bricks(self, center, voxel, depth, bricks, n_bricks, max_triangles, progress):
        U = wgpu.BufferUsage
        record_capacity = self.record_capacity
        out = self._storage(record_capacity * 16)
        counter = self._storage(COUNTER_SIZE)
        params = self._buffer(32, U.UNIFORM | U.COPY_DST)
        table = gpu_table()
        table_buf = self._storage(table.nbytes)
        self.device.queue.write_buffer(table_buf, 0, table.tobytes())
        bind = self._bind(self._bricks, [params, bricks, out, counter, table_buf])

        parts, done, chunk, total = [], 0, self.brick_chunk, 0
        while done < n_bricks:
            self._report(progress, 0.25 + 0.65 * done / n_bricks,
                         f"Marching cubes: {done:,} of {n_bricks:,} bricks")
            n = min(chunk, n_bricks - done)
            self.device.queue.write_buffer(params, 0, struct.pack(
                sh.BRICK_PARAMS, *center, voxel, 2 ** (depth - 1), done, n, record_capacity))
            self._zero_counter(counter)
            t0 = time.perf_counter()
            self._dispatch(self._bricks, bind, n)
            written = int(self._read_u32(counter, 1)[0])
            seconds = time.perf_counter() - t0
            if written > record_capacity:          # too many triangles at once: retry smaller
                if n == 1:
                    raise MeshError("the GPU output buffer can't hold one brick's triangles")
                chunk = max(1, n // 2)
                continue
            parts.append(self._read_u32(out, written * 4).reshape(-1, 4))
            done += n
            total += written
            # The weld needs a few hundred bytes per triangle, so stop before the
            # CPU runs out of memory: on the real count, or on a projection once
            # a tenth of the bricks are done. The caller coarsens and retries.
            projected = total / 3 * n_bricks / done
            if total / 3 > max_triangles or (done >= n_bricks / 10 and projected > 1.2 * max_triangles):
                for b in (out, counter, params, table_buf):
                    b.destroy()
                return None, projected
            chunk = self._next_chunk(chunk, n, seconds, 1 << 20)
            if written:                            # keep the next chunk's output in range
                chunk = max(1, min(chunk, int(0.8 * record_capacity * n / written)))
        for b in (out, counter, params, table_buf):
            b.destroy()
        return (np.concatenate(parts) if parts else np.zeros((0, 4), dtype=np.uint32)), None

    def _coarsen(self, bricks, n_bricks, k):
        """Replace the brick list with its ancestors k levels up, in place."""
        cells = self._read_u32(bricks, n_bricks * 4).reshape(-1, 4)
        parents = np.unique(cells[:, :3] >> np.uint32(k), axis=0)
        out = np.zeros((len(parents), 4), dtype=np.uint32)
        out[:, :3] = parents
        self.device.queue.write_buffer(bricks, 0, out.tobytes())
        return len(parents)

    def _vertex_normals(self, center, voxel, vertices, progress=None):
        U = wgpu.BufferUsage
        rel = np.zeros((len(vertices), 4), dtype=np.float32)
        rel[:, :3] = vertices - np.asarray(center)
        cap = min(len(rel), self.limit // 16, 1 << 22)
        pts, out = self._storage(cap * 16), self._storage(cap * 16)
        params = self._buffer(32, U.UNIFORM | U.COPY_DST)
        bind = self._bind(self._normals, [params, pts, out])
        normals = np.empty((len(rel), 3), dtype=np.float32)
        first, chunk = 0, min(cap, 1 << 16)
        while first < len(rel):
            self._report(progress, 0.95 + 0.05 * first / len(rel),
                         f"Computing normals: {first:,} of {len(rel):,} vertices")
            part = rel[first:first + chunk]
            self.device.queue.write_buffer(pts, 0, part.tobytes())
            self.device.queue.write_buffer(params, 0, struct.pack(
                sh.NORMAL_PARAMS, *center, 0.5 * voxel, len(part), 0, 0, 0))
            t0 = time.perf_counter()
            self._dispatch(self._normals, bind, math.ceil(len(part) / sh.WORKGROUP))
            data = self.device.queue.read_buffer(out, 0, len(part) * 16)
            normals[first:first + len(part)] = np.frombuffer(data, np.float32).reshape(-1, 4)[:, :3]
            first += len(part)
            chunk = self._next_chunk(chunk, len(part), time.perf_counter() - t0, cap)
        for b in (pts, out, params):
            b.destroy()
        return normals
