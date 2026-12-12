"""CPU side of the export: settings, welding, axes/units, OBJ and STL files."""
import math
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np

from meshing import (DEFAULT_ROOT_HALF_SIZE, ExportSettings, Mesh, MeshSettings, describe,
                     make_mesh_settings, prepare_for_export, unit_scale, write_mesh)
from meshing.mesh import T_SCALE, weld
from meshing.writers import STL_DTYPE


def tetra():
    """Unit right tetrahedron, wound outward, in meters."""
    v = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], float)
    f = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
    n = np.array([[-1, -1, -1], [1, 0, 0], [0, 1, 0], [0, 0, 1]], np.float32)
    return Mesh(v, f, n / np.linalg.norm(n, axis=1, keepdims=True))


def read_obj(path):
    v, vn, f = [], [], []
    for line in Path(path).read_text().splitlines():
        parts = line.split()
        if not parts or parts[0].startswith("#"):
            continue
        if parts[0] == "v":
            v.append([float(x) for x in parts[1:]])
        elif parts[0] == "vn":
            vn.append([float(x) for x in parts[1:]])
        elif parts[0] == "f":
            f.append([int(p.split("/")[0]) - 1 for p in parts[1:]])
    return np.array(v), np.array(vn), np.array(f)


class MeshTests(unittest.TestCase):
    def test_volume_and_closed(self):
        m = tetra()
        self.assertAlmostEqual(m.volume(), 1 / 6)
        self.assertEqual(m.boundary_edge_count(), 0)
        open_mesh = Mesh(m.vertices, m.faces[:3])
        self.assertEqual(open_mesh.boundary_edge_count(), 3)

    def test_y_up_is_a_rotation(self):
        m = tetra().y_up()
        self.assertAlmostEqual(m.volume(), 1 / 6)          # winding still outward
        np.testing.assert_allclose(m.vertices[3], [0, 1, 0])   # +Z -> +Y
        np.testing.assert_allclose(m.normals[3], [0, 1, 0], atol=1e-7)

    def test_units(self):
        m = prepare_for_export(tetra(), ExportSettings(unit="mm"))
        np.testing.assert_allclose(m.vertices[1], [1000, 0, 0])
        np.testing.assert_allclose(prepare_for_export(tetra(), ExportSettings(unit="in")).vertices[1],
                                   [1 / 0.0254, 0, 0])
        with self.assertRaises(ValueError):
            prepare_for_export(tetra(), ExportSettings(unit="furlong"))
        with self.assertRaises(ValueError):
            prepare_for_export(tetra(), ExportSettings(up_axis="X"))


class WeldTests(unittest.TestCase):
    def record(self, x, y, z, axis, t):
        w = (axis << 30) | int(round(t * T_SCALE))
        return [x & 0xFFFFFFFF, y & 0xFFFFFFFF, z & 0xFFFFFFFF, w]

    def test_shared_edges_weld(self):
        # two triangles sharing the edges at (0,0,0)x and (0,0,0)y
        r = np.array([self.record(0, 0, 0, 0, 0.5), self.record(0, 0, 0, 1, 0.5),
                      self.record(0, 0, 0, 2, 0.25),
                      self.record(0, 0, 0, 1, 0.5), self.record(0, 0, 0, 0, 0.5),
                      self.record(-3, 0, 0, 2, 1.0)], dtype=np.uint32)
        m = weld(r, (10.0, 0, 0), 0.5, 2 ** 20)
        self.assertEqual(len(m.vertices), 4)
        self.assertEqual(m.faces.shape, (2, 3))
        np.testing.assert_allclose(m.vertices[m.faces[0]],
                                   [[10.25, 0, 0], [10, 0.25, 0], [10, 0, 0.125]])
        np.testing.assert_allclose(m.vertices[m.faces[1][2]], [10 - 1.5, 0, 0.5])
        self.assertFalse(m.info["touches_region_boundary"])

    def test_degenerate_triangles_dropped(self):
        r = np.array([self.record(1, 1, 1, 0, 0.5)] * 3, dtype=np.uint32)
        self.assertEqual(len(weld(r, (0, 0, 0), 1.0, 64).faces), 0)

    def test_wide_lattice_uses_row_unique(self):
        big = 2 ** 25
        r = np.array([self.record(-big, 0, 0, 0, 0.0), self.record(big, 0, 0, 0, 0.0),
                      self.record(0, big, 0, 2, 0.0)], dtype=np.uint32)
        m = weld(r, (0, 0, 0), 1.0, big)
        self.assertEqual(len(m.vertices), 3)
        self.assertEqual(m.vertices[0, 0], -big)
        self.assertTrue(m.info["touches_region_boundary"])

    def test_empty(self):
        self.assertEqual(len(weld(np.zeros((0, 4), np.uint32), (0, 0, 0), 1.0, 8).faces), 0)


class SettingsTests(unittest.TestCase):
    def test_depth_and_region(self):
        s = MeshSettings(voxel_size=1e-4)                  # 0.1 mm in the 1 km cube
        self.assertEqual(s.depth(), 24)
        self.assertGreaterEqual(s.effective_half_size(), DEFAULT_ROOT_HALF_SIZE)
        self.assertLess(s.effective_half_size(), 2 * DEFAULT_ROOT_HALF_SIZE)
        self.assertAlmostEqual(2 * s.effective_half_size() / 2 ** s.depth(), 1e-4)

    def test_minimum_depth_is_one_brick(self):
        self.assertEqual(MeshSettings(voxel_size=10, root_half_size=1).depth(), 3)

    def test_too_deep(self):
        with self.assertRaises(ValueError):
            MeshSettings(voxel_size=1e-9).check()          # 1 km / 1 nm

    def test_make_settings(self):
        b = ((0.0, 0.0, 0.01), 0.02)
        s = make_mesh_settings(b, "mm", voxel=0.5)
        self.assertAlmostEqual(s.voxel_size, 5e-4)
        self.assertEqual(s.root_half_size, DEFAULT_ROOT_HALF_SIZE)
        s = make_mesh_settings(b, "mm", detail="Draft", region="fit")
        self.assertAlmostEqual(s.voxel_size, 0.04 / 64)
        self.assertEqual(s.root_center, (0.0, 0.0, 0.01))
        self.assertAlmostEqual(s.root_half_size, 0.021)
        s = make_mesh_settings(None, "cm", voxel=1, region="custom", center=(1, 2, 3),
                               half_size=10)
        self.assertEqual(s.root_center, (0.01, 0.02, 0.03))
        self.assertAlmostEqual(s.root_half_size, 0.1)

    def test_make_settings_errors(self):
        for kwargs in (dict(detail="Fine"),                         # no bounds for a preset
                       dict(voxel=1, region="fit"),                 # no bounds to fit
                       dict(voxel=0),
                       dict(voxel=1, region="custom", half_size=0),
                       dict(voxel=1, region="moon")):
            with self.subTest(**kwargs):
                with self.assertRaises(ValueError):
                    make_mesh_settings(None, "mm", **kwargs)

    def test_strict_passes_through(self):
        self.assertFalse(make_mesh_settings(None, "mm", voxel=1).strict)
        self.assertTrue(make_mesh_settings(None, "mm", voxel=1, strict=True).strict)

    def test_describe(self):
        text = describe(make_mesh_settings(None, "mm", voxel=0.1), "mm")
        self.assertIn("voxel 0.1 mm", text)
        self.assertIn("octree depth 24", text)
        self.assertIn("region ±838.9 m", text)

    def test_unit_scale(self):
        self.assertEqual(unit_scale("mm"), 0.001)
        with self.assertRaises(ValueError):
            unit_scale("parsec")


class WriterTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)

    def path(self, name):
        return Path(self.dir.name) / name

    def test_obj_round_trip(self):
        m = tetra()
        write_mesh(m, self.path("t.obj"), unit="mm")
        v, vn, f = read_obj(self.path("t.obj"))
        np.testing.assert_allclose(v, m.vertices)
        np.testing.assert_allclose(vn, m.normals, atol=1e-6)
        np.testing.assert_array_equal(f, m.faces)
        text = self.path("t.obj").read_text()
        self.assertIn("# units: mm", text)
        self.assertIn("f 1//1 3//3 2//2", text)

    def test_obj_without_normals(self):
        write_mesh(tetra(), self.path("t.obj"), normals=False)
        text = self.path("t.obj").read_text()
        self.assertNotIn("vn ", text)
        self.assertIn("f 1 3 2", text)

    def test_stl(self):
        m = tetra()
        write_mesh(m, self.path("t.STL"), unit="mm")
        raw = self.path("t.STL").read_bytes()
        self.assertEqual(len(raw), 84 + 50 * 4)
        self.assertTrue(raw[:80].startswith(b"CSG:Onyx binary STL, units: mm"))
        self.assertEqual(struct.unpack("<I", raw[80:84])[0], 4)
        tris = np.frombuffer(raw[84:], dtype=STL_DTYPE)
        np.testing.assert_allclose(tris["v"], m.vertices[m.faces])
        np.testing.assert_allclose(tris["normal"][3], np.ones(3) / math.sqrt(3), atol=1e-6)

    def test_unknown_extension(self):
        with self.assertRaises(ValueError):
            write_mesh(tetra(), self.path("t.fbx"))


if __name__ == "__main__":
    unittest.main()
