"""Indexed triangle mesh and the CPU welding step."""

from dataclasses import dataclass, field

import numpy as np

T_SCALE = float(2 ** 24 - 1)      # t is stored in the low 24 bits


@dataclass
class Mesh:
    vertices: np.ndarray                 # (N, 3) float64, meters
    faces: np.ndarray                    # (M, 3) int64, counter-clockwise seen from outside
    normals: np.ndarray | None = None    # (N, 3) float32 unit vectors
    info: dict = field(default_factory=dict)

    @property
    def triangle_count(self):
        return len(self.faces)

    def scaled(self, meters_per_unit: float) -> "Mesh":
        return Mesh(self.vertices / meters_per_unit, self.faces, self.normals, dict(self.info))

    def y_up(self) -> "Mesh":
        """Z-up to Y-up: (x, y, z) -> (x, z, -y). A rotation, so winding stays valid."""
        rot = lambda a: None if a is None else np.stack([a[:, 0], a[:, 2], -a[:, 1]], axis=1)
        return Mesh(rot(self.vertices), self.faces, rot(self.normals), dict(self.info))

    def face_normals(self) -> np.ndarray:
        v = self.vertices
        n = np.cross(v[self.faces[:, 1]] - v[self.faces[:, 0]],
                     v[self.faces[:, 2]] - v[self.faces[:, 0]])
        length = np.linalg.norm(n, axis=1, keepdims=True)
        return np.divide(n, length, out=np.zeros_like(n), where=length > 0)

    def volume(self) -> float:
        """Signed volume; positive for a closed mesh wound outward."""
        v = self.vertices
        a, b, c = v[self.faces[:, 0]], v[self.faces[:, 1]], v[self.faces[:, 2]]
        return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0)

    def boundary_edge_count(self) -> int:
        """Edges used by only one triangle (0 for a closed mesh)."""
        e = np.concatenate([self.faces[:, [0, 1]], self.faces[:, [1, 2]], self.faces[:, [2, 0]]])
        e.sort(axis=1)
        _, counts = np.unique(e, axis=0, return_counts=True)
        return int((counts == 1).sum())


def weld(records: np.ndarray, center, voxel: float, lattice_half: int) -> Mesh:
    """Turn GPU vertex records into an indexed mesh.

    records: (3 * triangles, 4) uint32 = (x, y, z, axis << 30 | t * T_SCALE), where
    (x, y, z) is the centered lattice point at the edge's lower end. Equal
    edges are equal records, so they weld exactly; positions are rebuilt in
    float64 from the lattice, which keeps them precise far from the origin.
    """
    if len(records) == 0:
        return Mesh(np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64))
    coords = records[:, :3].view(np.int32).astype(np.int64)
    w = records[:, 3]
    axis = (w >> 30).astype(np.int64)
    t = (w & 0xFFFFFF).astype(np.float64) / T_SCALE

    lo = coords.min(axis=0)
    span = coords.max(axis=0) - lo
    if span.max() < 2 ** 20:
        rel = coords - lo
        keys = (rel[:, 0] << 42) | (rel[:, 1] << 22) | (rel[:, 2] << 2) | axis
        _, first, inverse = np.unique(keys, return_index=True, return_inverse=True)
    else:
        rows = np.ascontiguousarray(np.column_stack([coords, axis]))
        _, first, inverse = np.unique(rows, axis=0, return_index=True, return_inverse=True)
    inverse = inverse.reshape(-1)

    pos = coords[first].astype(np.float64)
    pos[np.arange(len(first)), axis[first]] += t[first]
    vertices = np.asarray(center, dtype=np.float64) + pos * voxel

    faces = inverse.reshape(-1, 3)
    keep = (faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 2] != faces[:, 0])
    faces = faces[keep]

    touches = bool((coords <= -lattice_half).any() or (coords >= lattice_half).any())
    return Mesh(vertices, faces, info={"touches_region_boundary": touches})
