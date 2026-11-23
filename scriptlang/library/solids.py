"""Primitives, booleans and solid -> solid operations."""

import math

from ..geometry import (ZERO, at_origin, axial_bounds, grow, merge_all, smallest,
                        to_base_length as _len)
from ..specs import SolidOp
from ..wgsl import wgsl_float


# ---- body builders ---------------------------------------------------------

def _body(*lines):
    return "\n".join(lines)


def _loads(n):
    return [f"let d{k} = ${{f_{k}}}(p);" for k in range(n)]


def _ds(n):
    return [f"d{k}" for k in range(n)]


def _fold(fn, xs):
    e = xs[0]
    for x in xs[1:]:
        e = f"{fn}({e}, {x})"
    return e


def _boolean(kind):
    def body(n):
        if kind == "union":
            e = _fold("min", _ds(n))
        elif kind == "intersect":
            e = _fold("max", _ds(n))
        else:
            e = _fold("max", ["d0"] + [f"-d{k}" for k in range(1, n)])
        return _body(*_loads(n), f"return {e};")
    return body


def _smooth(kind):
    # smooth_union = -smax(-d...); smooth_subtract = smax(d0, -d1, ...)
    def body(n):
        if kind == "union":
            xs, sign = [f"-d{k}" for k in range(n)], "-"
        elif kind == "intersect":
            xs, sign = _ds(n), ""
        else:
            xs, sign = ["d0"] + [f"-d{k}" for k in range(1, n)], ""
        lines = _loads(n) + ["let j = ${in_0} * ${unit_length};"]
        if n == 2:
            lines += [f"let a = {xs[0]};",
                      f"let b = {xs[1]};",
                      "let h = a - b;",
                      f"if (abs(h) >= j) {{ return {sign}max(a, b); }}",
                      f"return {sign}(0.5 * (a + b + 2.0 * j - sqrt(2.0 * j * j - h * h)));"]
        else:
            lines.append(f"return {sign}onyx_smax_{n}(array<f32, {n}>({', '.join(xs)}), j);")
        return _body(*lines)
    return body


def _smooth_needs(n):
    return (f"smax_{n}",) if n > 2 else ()


_BOX = "return length(max(q, vec3f(0.0))) + min(max(q.x, max(q.y, q.z)), 0.0);"
_SOLIDS2 = (("S", "solid"), ("S", "solid"), ("S*", "solid"))
_SMOOTH = (("N0", "smoothing radius"),) + _SOLIDS2


# ---- bounds ---------------------------------------------------------------

def _capsule_bounds(v, b, u):
    if v[0] is None or v[1] is None or v[2] is None:
        return None
    a = tuple(x * u.length for x in v[0])
    c = tuple(x * u.length for x in v[1])
    mid = tuple((x + y) / 2 for x, y in zip(a, c))
    return (mid, math.dist(a, c) / 2 + v[2] * u.length)


def _extrude_bounds(v, b, u):
    if b[0] is None or v[0] is None:
        return None
    (cx, cy, _), r = b[0]
    return ((cx, cy, 0.0), math.hypot(r, v[0] * u.length))


def _helix_bounds(v, b, u):
    if b[0] is None or v[1] is None:
        return None
    (cx, _, _), r = b[0]
    return (ZERO, math.hypot(abs(cx) + r, v[1] * u.length))


def _helix_rmin(v, b, u):
    """Smallest radius the swept profile can reach, from its bounding sphere."""
    if b[0] is None:
        return {"rmin": "0.0"}
    (cx, _, _), r = b[0]
    return {"rmin": wgsl_float(max(cx - r, 0.0))}


def _revolve_bounds(v, b, u):
    return axial_bounds(b[0])


# Profile in the child's XZ half-plane (x = radius, z = axial), one tooth in |z| <= |pitch|/2.
# Positive pitch = right-handed. Leaves d (signed, safe) in scope.
_HELIX = [
    "let P = ${in_0} * ${unit_length};",
    "let c = P / 6.283185307179586;",
    "let r = length(p.xy);",
    "var z = p.z - c * atan2(p.y, p.x);",
    "z = z - P * round(z / P);",
    "let da = ${f_0}(vec3f(r, 0.0, z));",
    "let db = ${f_0}(vec3f(r, 0.0, z - sign(z) * abs(P)));",      # neighbour cell
    "let a = min(da, db);",
    "let B = r + abs(c) + abs(a);",
    "var d = sign(a) * 2.0 * abs(a) * r / (B + sqrt(max(B * B - 4.0 * abs(a) * r, 0.0)));",
    "d = max(d, ${rmin} - r);",
]


SOLIDS = {
    # -- primitives: Z up, half sizes --
    "sphere": SolidOp((("N+", "radius"),), _body(
        "let r = ${in_0} * ${unit_length};",
        "return length(p) - r;"),
        lambda v, b, u: None if v[0] is None else at_origin(_len(v[0], u))),

    "cube": SolidOp((("N+", "size"),), _body(
        "let q = abs(p) - vec3f(${in_0} * ${unit_length});",
        _BOX),
        lambda v, b, u: None if v[0] is None else at_origin(_len(v[0], u) * math.sqrt(3))),

    "box": SolidOp((("V+", "size"),), _body(
        "let q = abs(p) - ${in_0} * ${unit_length};",
        _BOX),
        lambda v, b, u: None if v[0] is None else at_origin(math.hypot(*v[0]) * u.length)),

    "cylinder": SolidOp((("N+", "radius"), ("N+", "height")), _body(
        "let d = abs(vec2f(length(p.xy), p.z)) - vec2f(${in_0}, ${in_1}) * ${unit_length};",
        "return min(max(d.x, d.y), 0.0) + length(max(d, vec2f(0.0)));"),
        lambda v, b, u: None if None in v else at_origin(math.hypot(*v) * u.length)),

    "torus": SolidOp((("N+", "ring radius"), ("N+", "tube radius")), _body(
        "let q = vec2f(length(p.xy) - ${in_0} * ${unit_length}, p.z);",
        "return length(q) - ${in_1} * ${unit_length};"),
        lambda v, b, u: None if None in v else at_origin((v[0] + v[1]) * u.length)),

    "capsule": SolidOp((("V", "start"), ("V", "end"), ("N+", "radius")), _body(
        "let a = ${in_0} * ${unit_length};",
        "let ba = ${in_1} * ${unit_length} - a;",
        "let pa = p - a;",
        "let h = clamp(dot(pa, ba) / max(dot(ba, ba), 1e-30), 0.0, 1.0);",
        "return length(pa - ba * h) - ${in_2} * ${unit_length};"),
        _capsule_bounds),

    "plane": SolidOp((("Vn", "normal"), ("N", "offset")), _body(   # solid on the -normal side
        "return dot(p, normalize(${in_0})) - ${in_1} * ${unit_length};")),

    # -- booleans --
    "union":     SolidOp(_SOLIDS2, _boolean("union"),     lambda v, b, u: merge_all(b)),
    "intersect": SolidOp(_SOLIDS2, _boolean("intersect"), lambda v, b, u: smallest(b)),
    "subtract":  SolidOp(_SOLIDS2, _boolean("subtract"),  lambda v, b, u: b[0]),

    "smooth_union":     SolidOp(_SMOOTH, _smooth("union"),
                                lambda v, b, u: grow(merge_all(b), _len(v[0], u)), _smooth_needs),
    "smooth_intersect": SolidOp(_SMOOTH, _smooth("intersect"),
                                lambda v, b, u: smallest(b), _smooth_needs),
    "smooth_subtract":  SolidOp(_SMOOTH, _smooth("subtract"),
                                lambda v, b, u: b[0], _smooth_needs),

    # -- general SDF -> SDF --
    "invert": SolidOp((("S", "solid"),), "return -${f_0}(p);"),

    "expand": SolidOp((("S", "solid"), ("N", "distance")),
        "return ${f_0}(p) - ${in_0} * ${unit_length};",
        lambda v, b, u: None if v[0] is None else grow(b[0], max(_len(v[0], u), 0.0))),

    "shell": SolidOp((("S", "solid"), ("N+", "thickness")),     # half-thickness
        "return abs(${f_0}(p)) - ${in_0} * ${unit_length};",
        lambda v, b, u: grow(b[0], _len(v[0], u))),

    "extrude": SolidOp((("S", "profile"), ("N+", "height")), _body(   # z = 0 slice, -h..h
        "let d = ${f_0}(vec3f(p.xy, 0.0));",
        "let w = vec2f(d, abs(p.z) - ${in_0} * ${unit_length});",
        "return min(max(w.x, w.y), 0.0) + length(max(w, vec2f(0.0)));"),
        _extrude_bounds),

    "revolve": SolidOp((("S", "profile"), ("N+", "angle")), _body(   # from +X, CCW about Z
        "let ang = ${in_0} * ${unit_angle};",
        "let d = ${f_0}(vec3f(length(p.xy), 0.0, p.z));",
        "let e0 = -p.y;",                                        # plane at angle 0
        "let e1 = dot(p.xy, vec2f(-sin(ang), cos(ang)));",       # plane at angle ang
        "let w = select(min(e0, e1), max(e0, e1), ang <= 3.141592653589793);",
        "return select(max(d, w), d, ang >= 6.283185307179586);"),
        _revolve_bounds),

    "helix": SolidOp((("S", "profile"), ("N!0", "pitch"), ("N+", "height")), _body(
        *_HELIX,
        "return max(d, abs(p.z) - ${in_1} * ${unit_length});"),
        _helix_bounds, derive=_helix_rmin),

    "helix_infinite": SolidOp((("S", "profile"), ("N!0", "pitch")), _body(
        *_HELIX,
        "return d;"),
        derive=_helix_rmin),
}
