"""GPU meshing end to end (skipped without a GPU adapter; lavapipe works)."""
import io
import math
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path

import numpy as np

from scriptlang import translate

from . import gpu

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


def mesh(src, **settings):
    from meshing import MeshSettings, mesh_sdf
    return mesh_sdf(translate(src).wgsl, MeshSettings(**settings))


@gpu.needs_gpu
class SphereTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # 10 mm sphere, 0.5 mm voxels, inside the default 1 km region
        cls.m = mesh("> set unit length mm; sphere(10);", voxel_size=5e-4)

    def test_huge_root_is_cheap(self):
        self.assertEqual(self.m.info["depth"], 21)
        self.assertLess(self.m.info["bricks"], 1000)

    def test_closed(self):
        self.assertEqual(self.m.boundary_edge_count(), 0)
        v, e, f = len(self.m.vertices), 3 * len(self.m.faces) // 2, len(self.m.faces)
        self.assertEqual(v - e + f, 2)                     # a sphere has genus 0

    def test_on_the_surface(self):
        r = np.linalg.norm(self.m.vertices, axis=1)
        self.assertLess(np.abs(r - 0.01).max(), 5e-5)      # well under a voxel

    def test_volume_and_winding(self):
        exact = 4 / 3 * math.pi * 0.01 ** 3
        self.assertAlmostEqual(self.m.volume() / exact, 1.0, delta=0.01)   # > 0: outward

    def test_normals(self):
        n = self.m.normals
        np.testing.assert_allclose(np.linalg.norm(n, axis=1), 1.0, atol=1e-4)
        radial = self.m.vertices / np.linalg.norm(self.m.vertices, axis=1, keepdims=True)
        self.assertGreater(np.einsum("ij,ij->i", n, radial).min(), 0.999)

    def test_face_winding_matches_normals(self):
        fn = self.m.face_normals()
        vn = self.m.normals[self.m.faces].mean(axis=1)
        self.assertGreater(np.einsum("ij,ij->i", fn, vn).min(), 0.5)


@gpu.needs_gpu
class MesherTests(unittest.TestCase):
    def test_tiny_voxels_in_huge_region(self):
        # 10 um voxels, 1 km region: depth 27, positions still exact near the origin
        m = mesh("> set unit length mm; sphere(1);", voxel_size=2e-5, normals=False)
        self.assertGreaterEqual(m.info["depth"], 26)
        r = np.linalg.norm(m.vertices, axis=1)
        self.assertLess(np.abs(r - 1e-3).max(), 2e-6)
        self.assertEqual(m.boundary_edge_count(), 0)

    def test_offset_model(self):
        m = mesh("> set unit length mm; apply(translate({30, -20, 5}), cube(4));",
                 voxel_size=5e-4, normals=False)
        lo, hi = m.vertices.min(axis=0), m.vertices.max(axis=0)
        np.testing.assert_allclose(lo, [0.026, -0.024, 0.001], atol=1e-6)
        np.testing.assert_allclose(hi, [0.034, -0.016, 0.009], atol=1e-6)
        # Marching Cubes bevels sharp edges a little, so the volume comes out low
        self.assertAlmostEqual(m.volume(), 0.008 ** 3, delta=0.008 ** 3 * 0.03)

    def test_custom_region_clips_open(self):
        m = mesh("plane({0, 0, 1}, 0);", voxel_size=0.1, root_half_size=1.0, normals=False)
        self.assertTrue(m.info["touches_region_boundary"])
        np.testing.assert_allclose(m.vertices[:, 2], 0.0, atol=1e-7)
        self.assertGreater(m.boundary_edge_count(), 0)

    def test_brick_limit_coarsens(self):
        # an infinite plane in the 1 km region: the depth stops where the bricks fit
        m = mesh("plane({0, 0, 1}, 0);", voxel_size=1e-3, normals=False, max_bricks=50_000)
        self.assertIn("brick limit", m.info["limited_by"])
        self.assertGreater(m.info["voxel"], 1e-3)
        self.assertLessEqual(m.info["bricks"], 50_000)
        np.testing.assert_allclose(m.vertices[:, 2], 0.0, atol=1e-6)

    def test_brick_limit_strict(self):
        from meshing import MeshError
        with self.assertRaisesRegex(MeshError, "too much surface"):
            mesh("plane({0, 0, 1}, 0);", voxel_size=1e-3, max_bricks=50_000, strict=True)

    def test_nothing_shown(self):
        from meshing import MeshError
        with self.assertRaisesRegex(MeshError, "no surface"):
            mesh("x = 1;", voxel_size=1e-3)

    def test_cancel(self):
        from meshing import MeshCancelled, MeshSettings, mesh_sdf
        calls = []

        def progress(fraction, message):
            calls.append(fraction)
            return len(calls) < 3

        with self.assertRaises(MeshCancelled):
            mesh_sdf(translate("sphere(1);").wgsl, MeshSettings(voxel_size=0.01), progress)
        self.assertEqual(len(calls), 3)

    def test_small_chunks_give_the_same_mesh(self):
        # force many descend/brick dispatches and the overflow-retry path
        from meshing import MeshSettings
        from meshing.gpu import GpuMesher
        src = translate("> set unit length mm; smooth_union(1, sphere(5), "
                        "apply(translate({6, 0, 0}), cube(3)));").wgsl
        settings = MeshSettings(voxel_size=4e-4, normals=False)
        ref = GpuMesher(src).run(settings)
        small = GpuMesher(src)
        small.descend_chunk, small.brick_chunk, small.record_capacity = 3, 2, 9000
        m = small.run(settings)
        self.assertEqual(len(m.faces), len(ref.faces))
        order = lambda x: x.vertices[np.lexsort(x.vertices.T)]
        np.testing.assert_allclose(order(m), order(ref))
        self.assertEqual(m.boundary_edge_count(), 0)

    def test_twist_in_huge_region(self):
        # twist's safety correction flattens the field far from the Z axis; without
        # the bounding-sphere clamp every octree cell survived and the export failed
        m = mesh("> set unit length mm; > set unit angle deg; apply(twist(30), box({3, 3, 10}));",
                 voxel_size=4e-4, normals=False, max_bricks=20_000)
        self.assertLess(m.info["bricks"], 2_000)
        self.assertEqual(m.boundary_edge_count(), 0)

    def test_bounds_clamp_keeps_geometry(self):
        import re
        clamp = re.compile(r"\n\s*d = max\(d, length\(p - vec3f\([^;]*;")
        from meshing import MeshSettings, mesh_sdf
        for src in ["> set unit length mm; > set unit angle deg; "
                    "apply(transform(translate({4, 1, 0}), twist(45), rotate({20, 0, 10})), cube(3));",
                    "> set unit length mm; apply(mirror({1, 0, 0}), "
                    "apply(translate({3, 0, 0}), sphere(2)));"]:
            with self.subTest(src=src):
                r = translate(src)
                c, rad = r.bounds
                s = MeshSettings(voxel_size=2e-4, normals=False, root_center=c,
                                 root_half_size=1.2 * rad)
                clamped = mesh_sdf(r.wgsl, s)
                plain = mesh_sdf(clamp.sub("", r.wgsl), s)
                self.assertAlmostEqual(clamped.volume() / plain.volume(), 1.0, places=6)

    def test_weak_field_is_explained(self):
        # invert(invert(...)) hides the bounds, so nothing clamps the twist
        from meshing import MeshError
        with self.assertRaisesRegex(MeshError, "too weak to skip empty space"):
            mesh("> set unit length mm; > set unit angle deg; "
                 "apply(twist(30), invert(invert(box({3, 3, 10}))));",
                 voxel_size=4e-4, max_bricks=50_000)

    def test_examples_are_closed(self):
        from meshing import MeshSettings, mesh_sdf, unit_scale
        for path in sorted(EXAMPLES.glob("*.csg")):
            with self.subTest(example=path.name):
                result = translate(path.read_text(encoding="utf-8"))
                m = mesh_sdf(result.wgsl, example_settings(result))
                self.assertGreater(len(m.faces), 1000)
                self.assertEqual(m.boundary_edge_count(), 0)
                self.assertGreater(m.volume(), 0)

    def test_example_settings_follow_the_model_size(self):
        # the same part in mm and in m gets the same number of voxels across it
        small = translate("> set unit length mm; sphere(10);")
        big = translate("sphere(10);")
        ratio = example_settings(big).voxel_size / example_settings(small).voxel_size
        self.assertAlmostEqual(ratio, 1000)

    def test_triangle_limit_coarsens(self):
        m = mesh("> set unit length mm; sphere(10);", voxel_size=1e-4, normals=False,
                 max_triangles=20_000)
        self.assertEqual(m.info["limited_by"], ("triangle limit",))
        self.assertLessEqual(len(m.faces), 20_000)
        self.assertGreater(len(m.faces), 20_000 / 16)        # at most ~2 levels too coarse
        ratio = m.info["voxel"] / 1e-4                     # coarsened by whole levels
        self.assertGreaterEqual(ratio, 2)
        self.assertEqual(ratio, 2 ** round(math.log2(ratio)))
        self.assertEqual(m.boundary_edge_count(), 0)
        r = np.linalg.norm(m.vertices, axis=1)
        self.assertLess(np.abs(r - 0.01).max(), m.info["voxel"] / 4)

    def test_triangle_limit_strict(self):
        from meshing import MeshError
        with self.assertRaisesRegex(MeshError, "million triangles"):
            mesh("> set unit length mm; sphere(10);", voxel_size=2e-4, max_triangles=5_000,
                 strict=True)

    def test_no_limit_hit(self):
        m = mesh("> set unit length mm; sphere(10);", voxel_size=5e-4, normals=False)
        self.assertEqual(m.info["limited_by"], ())
        self.assertEqual(m.info["voxel"], m.info["requested_voxel"])


def example_settings(result):
    """Voxels sized to the model, so examples can use any length unit: about 100
    voxels across the bounds, or 0.4 of the script's length unit if unknown."""
    from meshing import MeshSettings, root_for_bounds, unit_scale
    if result.bounds is not None:
        center, half = root_for_bounds(result.bounds)
        return MeshSettings(voxel_size=2 * result.bounds[1] / 100, root_center=center,
                            root_half_size=half, normals=False)
    return MeshSettings(voxel_size=0.4 * unit_scale(result.length_unit), normals=False)


@gpu.needs_gpu
class CommandLineTests(unittest.TestCase):
    def run_cli(self, *args):
        from meshing.__main__ import main
        err = io.StringIO()
        with redirect_stderr(err):
            code = main(list(args))
        return code, err.getvalue()

    def test_export_obj_and_stl(self):
        with tempfile.TemporaryDirectory() as d:
            script = Path(d) / "part.csg"
            script.write_text("> set unit length mm;\nsphere(5);\n", encoding="utf-8")
            code, err = self.run_cli(str(script), str(Path(d) / "part.obj"), "--voxel", "0.5",
                                     "--quiet")
            self.assertEqual(code, 0, err)
            text = (Path(d) / "part.obj").read_text()
            self.assertIn("# units: mm", text)
            xs = [float(l.split()[1]) for l in text.splitlines() if l.startswith("v ")]
            self.assertAlmostEqual(max(xs), 5.0, delta=0.05)          # millimeters

            code, err = self.run_cli(str(script), str(Path(d) / "part.stl"), "--detail",
                                     "Draft", "--region", "fit", "--unit", "cm", "--quiet")
            self.assertEqual(code, 0, err)
            self.assertGreater((Path(d) / "part.stl").stat().st_size, 84)

    def test_errors_are_reported(self):
        with tempfile.TemporaryDirectory() as d:
            script = Path(d) / "bad.csg"
            script.write_text("sphere(1)", encoding="utf-8")
            code, err = self.run_cli(str(script), str(Path(d) / "x.obj"), "--voxel", "1")
            self.assertEqual(code, 1)
            self.assertIn("expected ';'", err)


if __name__ == "__main__":
    unittest.main()
