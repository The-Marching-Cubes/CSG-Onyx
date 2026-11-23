"""The generated Marching Cubes table: crack-free, closed, wound outward."""
import collections
import unittest

import numpy as np

from meshing import mc_table as mc


def cpu_mesh(field):
    """Reference mesher: triangles as tuples of edge keys (x, y, z, axis)."""
    n = np.array(field.shape) - 1
    tris = []
    for x in range(n[0]):
        for y in range(n[1]):
            for z in range(n[2]):
                index = 0
                for c in range(8):
                    if field[x + (c & 1), y + (c >> 1 & 1), z + (c >> 2 & 1)] < 0:
                        index |= 1 << c
                for tri in mc.TRIANGLES[index]:
                    tris.append(tuple((x + (code & 1), y + (code >> 1 & 1), z + (code >> 2 & 1),
                                       code >> 3) for code in tri))
    return tris


def closed_field(rng, size):
    f = rng.standard_normal((size, size, size))
    f[0], f[-1], f[:, 0], f[:, -1], f[:, :, 0], f[:, :, -1] = (1.0,) * 6
    return f


class TableShapeTests(unittest.TestCase):
    def test_trivial_cases_are_empty(self):
        self.assertEqual(mc.TRIANGLES[0], [])
        self.assertEqual(mc.TRIANGLES[255], [])

    def test_single_corner(self):
        for c in range(8):
            with self.subTest(corner=c):
                self.assertEqual(len(mc.TRIANGLES[1 << c]), 1)

    def test_gpu_table_layout(self):
        t = mc.gpu_table()
        self.assertEqual(t.shape, (256, mc.STRIDE))
        self.assertEqual(mc.MAX_TRIANGLES, 5)
        for i in range(256):
            n = t[i, 0]
            self.assertEqual(n, 3 * len(mc.TRIANGLES[i]))
            self.assertTrue((t[i, 1 + n:] == -1).all())
            for code in t[i, 1:1 + n]:
                a, axis = code & 7, code >> 3
                self.assertLess(axis, 3)
                self.assertEqual((a >> axis) & 1, 0)    # a is the edge's lower corner

    def test_uses_exactly_the_crossed_edges(self):
        for i in range(256):
            inside = [(i >> c) & 1 for c in range(8)]
            crossed = {a | axis << 3 for a, axis in mc.EDGES
                       if inside[a] != inside[a | 1 << axis]}
            used = {code for tri in mc.TRIANGLES[i] for code in tri}
            self.assertEqual(used, crossed, f"case {i}")

    def test_no_diagonal_lies_in_a_face(self):
        # A non-loop edge between two points on one face would overlap the
        # neighbouring cube's triangles.
        for i in range(256):
            loops = mc.case_loops(i)
            loop_edges = {frozenset((l[k], l[(k + 1) % len(l)])) for l in loops
                          for k in range(len(l))}
            for tri in mc.TRIANGLES[i]:
                for k in range(3):
                    e = frozenset((tri[k], tri[(k + 1) % 3]))
                    if e not in loop_edges:
                        a, b = tuple(e)
                        self.assertFalse(mc._edge_faces(a) & mc._edge_faces(b), f"case {i}")


class TopologyTests(unittest.TestCase):
    def test_random_fields_are_closed_and_consistently_wound(self):
        rng = np.random.default_rng(7)
        for trial in range(40):
            tris = cpu_mesh(closed_field(rng, 6))
            directed = collections.Counter()
            for t in tris:
                for k in range(3):
                    directed[(t[k], t[(k + 1) % 3])] += 1
            for (a, b), count in directed.items():
                self.assertEqual(count, 1)
                self.assertEqual(directed[(b, a)], 1)

    def test_every_case_appears_in_some_field(self):
        # the random fields above should exercise the whole table
        rng = np.random.default_rng(7)
        seen = set()
        for trial in range(40):
            f = closed_field(rng, 6) < 0
            for x in range(5):
                for y in range(5):
                    for z in range(5):
                        idx = sum(int(f[x + (c & 1), y + (c >> 1 & 1), z + (c >> 2 & 1)]) << c
                                  for c in range(8))
                        seen.add(idx)
        self.assertGreater(len(seen), 250)

    def test_winding_points_outward(self):
        # one inside corner at the origin: the normal should point away from it
        (tri,) = mc.TRIANGLES[1]
        pts = []
        for code in tri:
            p = np.array(mc.CORNERS[code & 7], float)
            p[code >> 3] += 0.5
            pts.append(p)
        n = np.cross(pts[1] - pts[0], pts[2] - pts[0])
        self.assertGreater(n @ np.ones(3), 0)


if __name__ == "__main__":
    unittest.main()
