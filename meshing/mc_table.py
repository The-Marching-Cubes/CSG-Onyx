"""Marching Cubes case table, generated instead of typed in.

Corner c of a cube sits at (c & 1, (c >> 1) & 1, (c >> 2) & 1). A corner is
"inside" when the SDF there is < 0; case index bit c is set for inside corners.

An edge is named by its lower corner a and its axis: code = a | axis << 3, the
other corner is a | 1 << axis. The GPU decodes that directly.

How a case is built:
  1. On each of the 6 faces, walk the corners counter-clockwise as seen from
     outside the cube. Sign changes alternate out->in, in->out. Each out->in
     crossing is joined to the next crossing. That cuts off the inside
     corners, so on ambiguous faces (two diagonal inside corners) the inside
     corners stay apart. The rule only looks at the face's own corners, so
     the cube on the other side of the face makes the same choice: no cracks.
  2. The directed segments chain into closed loops; each loop is fanned into
     triangles. Their winding gives normals that point from inside to outside.
"""

import numpy as np

CORNERS = [((c >> 0) & 1, (c >> 1) & 1, (c >> 2) & 1) for c in range(8)]

# (lower corner, axis) for the 12 edges
EDGES = [(a, axis) for axis in range(3) for a in range(8) if not (a >> axis) & 1]


def edge_code(a, b):
    lo, hi = min(a, b), max(a, b)
    axis = (hi ^ lo).bit_length() - 1
    return lo | axis << 3


def _faces():
    """Each face as 4 corners, counter-clockwise around its outward normal."""
    faces = []
    for axis in range(3):
        u, v = (axis + 1) % 3, (axis + 2) % 3        # u x v = +axis
        for side in (0, 1):
            ring = []
            for du, dv in ((0, 0), (1, 0), (1, 1), (0, 1)):   # CCW in (u, v)
                c = side << axis | du << u | dv << v
                ring.append(c)
            if side == 0:                                 # normal is -axis
                ring.reverse()
            faces.append(ring)
    return faces


FACES = _faces()


def case_loops(index):
    """Closed loops of edge codes for one case, wound outward."""
    inside = [(index >> c) & 1 for c in range(8)]
    nxt = {}
    for ring in FACES:
        crossings = []
        for i in range(4):
            a, b = ring[i], ring[(i + 1) % 4]
            if inside[a] != inside[b]:
                crossings.append((edge_code(a, b), inside[b]))   # 1 = out -> in
        for i, (code, out_to_in) in enumerate(crossings):
            if out_to_in:
                end = crossings[(i + 1) % len(crossings)][0]
                assert code not in nxt
                nxt[code] = end
    loops = []
    while nxt:
        start = min(nxt)
        loop, cur = [start], nxt.pop(start)
        while cur != start:
            loop.append(cur)
            cur = nxt.pop(cur)
        loops.append(loop)
    return loops


def _edge_faces(code):
    a, axis = code & 7, code >> 3
    return {(k, (a >> k) & 1) for k in range(3) if k != axis}


def _midpoint(code):
    a, axis = code & 7, code >> 3
    p = np.array(CORNERS[a], dtype=float)
    p[axis] += 0.5
    return p


def _triangulations(poly):
    """Every triangulation of a convex-indexed polygon, as lists of triangles."""
    if len(poly) < 3:
        yield []
        return
    a, b = poly[0], poly[-1]
    for k in range(1, len(poly) - 1):
        for left in _triangulations(poly[:k + 1]):
            for right in _triangulations(poly[k:]):
                yield left + [(a, poly[k], b)] + right


def _min_angle(tri):
    p = [_midpoint(c) for c in tri]
    worst = np.pi
    for i in range(3):
        u, v = p[(i + 1) % 3] - p[i], p[(i + 2) % 3] - p[i]
        cos = u @ v / (np.linalg.norm(u) * np.linalg.norm(v))
        worst = min(worst, np.arccos(np.clip(cos, -1, 1)))
    return worst


def _triangulate(loop):
    """Pick a triangulation whose added diagonals all cross the cube interior.

    A diagonal between two edge points on the same face would lie flat in that
    face, and the cube next door may put a triangle there too. Among the valid
    choices, keep the one with the best smallest angle (on edge midpoints).
    """
    n = len(loop)
    best, best_score = None, -1.0
    for tris in _triangulations(loop):
        ok = True
        for tri in tris:
            for i in range(3):
                x, y = tri[i], tri[(i + 1) % 3]
                adjacent = abs(loop.index(x) - loop.index(y)) in (1, n - 1)
                if not adjacent and _edge_faces(x) & _edge_faces(y):
                    ok = False
        if ok:
            score = min(_min_angle(t) for t in tris)
            if score > best_score + 1e-9:
                best, best_score = tris, score
    if best is None:
        raise RuntimeError(f"no crack-free triangulation for loop {loop}")
    # keep the loop's winding: triangles above are (a, poly[k], b) in loop order
    return best


def case_triangles(index):
    tris = []
    for loop in case_loops(index):
        tris += _triangulate(loop)
    return tris


TRIANGLES = [case_triangles(i) for i in range(256)]
MAX_TRIANGLES = max(len(t) for t in TRIANGLES)

# GPU layout: per case one row of STRIDE i32: [entry count, edge codes..., -1 padding]
STRIDE = 1 + 3 * MAX_TRIANGLES


def gpu_table() -> np.ndarray:
    table = np.full((256, STRIDE), -1, dtype=np.int32)
    for i, tris in enumerate(TRIANGLES):
        flat = [code for tri in tris for code in tri]
        table[i, 0] = len(flat)
        table[i, 1:1 + len(flat)] = flat
    return table
