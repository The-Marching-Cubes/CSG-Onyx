"""Python-side 3x3 math and bounding-sphere helpers.

Bounds are ((cx, cy, cz), r) in base units (meters), or None for
unbounded / unknown.
"""

import math

IDENTITY = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
ZERO = (0.0, 0.0, 0.0)


# ---- matrices -------------------------------------------------------------

def mat_mul(a, b):
    return tuple(tuple(sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3))
                 for i in range(3))


def mat_vec(m, v):
    return tuple(sum(m[i][k] * v[k] for k in range(3)) for i in range(3))


def mat_inverse(m):
    (a, b, c), (d, e, f), (g, h, i) = m
    det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)
    inv = ((e * i - f * h, c * h - b * i, b * f - c * e),
           (f * g - d * i, a * i - c * g, c * d - a * f),
           (d * h - e * g, b * g - a * h, a * e - b * d))
    return tuple(tuple(x / det for x in row) for row in inv)


def rotation(ax, ay, az):
    """Rotate about X, then Y, then Z (radians)."""
    cx, sx = math.cos(ax), math.sin(ax)
    cy, sy = math.cos(ay), math.sin(ay)
    cz, sz = math.cos(az), math.sin(az)
    rx = ((1, 0, 0), (0, cx, -sx), (0, sx, cx))
    ry = ((cy, 0, sy), (0, 1, 0), (-sy, 0, cy))
    rz = ((cz, -sz, 0), (sz, cz, 0), (0, 0, 1))
    return mat_mul(rz, mat_mul(ry, rx))


def reflection(n):
    k = math.hypot(*n)
    n = tuple(x / k for x in n)
    return tuple(tuple((1.0 if i == j else 0.0) - 2.0 * n[i] * n[j] for j in range(3))
                 for i in range(3))


# ---- bounding spheres -----------------------------------------------------

def merge_finite(bounds):
    """Smallest-ish sphere containing all finite spheres; ignores None."""
    bounds = [b for b in bounds if b is not None]
    if not bounds:
        return None
    (c, r) = bounds[0]
    for (c2, r2) in bounds[1:]:
        d = math.dist(c, c2)
        if d + r2 <= r:
            continue
        if d + r <= r2:
            c, r = c2, r2
            continue
        new_r = (d + r + r2) / 2
        k = (new_r - r) / d
        c = tuple(c[i] + (c2[i] - c[i]) * k for i in range(3))
        r = new_r
    return (c, r)


def merge_all(bounds):
    """Like merge_finite, but any unbounded input makes the result unbounded."""
    if not bounds or any(b is None for b in bounds):
        return None
    return merge_finite(bounds)


def smallest(bounds):
    finite = [b for b in bounds if b is not None]
    return min(finite, key=lambda b: b[1]) if finite else None


def at_origin(r):
    return (ZERO, r)


def grow(b, d):
    return None if b is None or d is None else (b[0], b[1] + d)


def to_base_length(x, u):
    """User length -> meters; None stays None (value only known on the GPU)."""
    return None if x is None else x * u.length


def isometry_bounds(b, v=None, u=None):
    """Any isometry that fixes the origin keeps the sphere inside |c| + r."""
    return None if b is None else at_origin(math.hypot(*b[0]) + b[1])


def axial_bounds(b, v=None, u=None):
    """Maps that keep z and distance from the Z axis (twist, revolve)."""
    if b is None:
        return None
    (cx, cy, cz), r = b
    return ((0.0, 0.0, cz), r + math.hypot(cx, cy))
