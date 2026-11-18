import math
from dataclasses import dataclass
from string import Template
from typing import Callable


# ═════════════════════════════ units ═════════════════════════════
# Default
# length:   meter
# angle:    radian
unitconversions = {
    "length":
    {
        # Metric
        "km":   1000,
        "m":    1,
        "cm":   0.01,
        "mm":   0.001,

        # US
        "in":   0.0254,
        "ft":   0.3048,
        "yd":   0.9144,
        "mi":   1609.344,
        "mil":  0.0000254,

        "ly":   9460730472580800,
        "lns":  0.299792458,
    },
    "angle":
    {
        "rad":      1,
        "mrad":     0.001,
        "urad":     0.000001,

        "deg":      math.pi/180,
        "arcmin":   math.pi/180/60,
        "arcsec":   math.pi/180/60/60,

        "grad":     math.pi/200,
        "turn":     2*math.pi,
    },
}


@dataclass(frozen=True)
class Scales:
    length: float   # base units (m) per current length unit
    angle: float    # radians per current angle unit


def scales(units: dict) -> Scales:
    return Scales(float(unitconversions["length"][units["length"]]),
                  float(unitconversions["angle"][units["angle"]]))


def wgsl_float(x) -> str:
    x = float(x)
    if not math.isfinite(x) or abs(x) > 3.0e38:
        raise ValueError(f"number out of range: {x}")
    s = repr(x)
    return s if ("." in s or "e" in s) else s + ".0"


def substitute(string: str, args: list, units: dict, **extra):
    t = Template(string)

    arg_replacements = {f"in_{i}": value for i, value in enumerate(args)}
    unit_replacements = {f"unit_{dim}": wgsl_float(unitconversions[dim][unit])
                         for dim, unit in units.items()}

    return t.substitute({**arg_replacements, **unit_replacements, **extra})


# ═════════════════════════ conversion to SSA ═════════════════════════

def update_references(node: tuple, context: dict):
    match node[0]:
        case "num":
            return node
        case "vec":
            return ("vec", [update_references(n, context) for n in node[1]])
        case "var":
            return ("var", context[node[1]])
        case "expr":
            return ("expr", update_references(node[1], context))
        case "bin":
            return ("bin", node[1], update_references(node[2], context), update_references(node[3], context))
        case "un":
            return ("un", node[1], update_references(node[2], context))
        case "call":
            return ("call", node[1], [update_references(n, context) for n in node[2]])
        case "assign":
            raise SyntaxError("assignment inside an expression")
        case _:
            raise ValueError(f"unknown node {node!r}")


class UndefinedVariable(Exception):
    def __init__(self, name, line_index):
        super().__init__(f"unknown variable {name!r}")
        self.name = name
        self.line_index = line_index


def add_references(ast: list):
    ast_out = {}

    context = {}
    for i, line in enumerate(ast):
        try:
            match line[0]:
                case "directive":
                    ast_out[i] = line
                case "assign":
                    ast_out[i] = ("expr", update_references(line[2], context))
                    context[line[1]] = i
                case _:
                    ast_out[i] = update_references(line, context)
        except KeyError as missing:
            raise UndefinedVariable(missing.args[0], i) from None
    return ast_out


# ═════════════════════ Python-side geometry ═════════════════════
IDENTITY = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
ZERO = (0.0, 0.0, 0.0)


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


# Bounds: ((cx, cy, cz), r) in base units, or None = unbounded / unknown.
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


def _origin(r):
    return (ZERO, r)


def _grow(b, d):
    return None if b is None or d is None else (b[0], b[1] + d)


def _len(x, u):
    return None if x is None else x * u.length


# ═════════════════════════════ specs ═════════════════════════════
# Kinds:  N number   N+ > 0   N0 ≥ 0    N!0 != 0
#         V vector   V+ every axis > 0   Vn not {0,0,0}
#         VN vector, or number used on all axes   VN!0 same, no axis 0
#         S solid    "*" suffix on the last kind: repeat it 0+ times
#
# Templates
#   all          ${in_k}  k-th non-solid argument, user units
#                ${unit_length}, ${unit_angle}
#   SolidOp      body of fn solid_N(p: vec3f) -> f32
#                every ${in_k} is first bound as `let iK = …;`
#                ${f_k}   name of the k-th solid's function, call as ${f_k}(point)
#                Do not name body locals iK or dK.
#   TransformOp  inv   statements, world → local, edit q (vec3f, base units)
#                post  statements, local → outer distance, edit d (f32)
#                fwd   statements, local → world, edit v (vec3f, base units);
#                      None = not a point map (apply to a vector is an error)
#                ${s}  unique prefix per use; name locals ${s}x.
#                      inv and post share scope.

@dataclass(frozen=True)
class NumFunc:
    sig:  tuple
    ret:  str                       # "N" or "V"
    py:   Callable                  # py(scales, *args) in user units
    wgsl: str
    fold: bool = False              # variadic: apply wgsl pairwise


@dataclass(frozen=True)
class SolidOp:
    sig:    tuple                   # ((kind, label), ...)
    body:   str | Callable          # str, or body(n_solids) -> str
    bounds: Callable | None = None  # bounds(values, solid_bounds, scales); value None = runtime
    needs:  tuple | Callable = ()   # block names, or needs(n_solids) -> tuple
    derive: Callable | None = None

@dataclass(frozen=True)
class TransformOp:
    sig:    tuple
    inv:    str
    post:   str = ""
    fwd:    str | None = None
    affine: Callable | None = None  # affine(values, scales) -> (m, t, kmin, kmax), all known
    py_fwd: Callable | None = None  # py_fwd(values, scales, v) -> v, base units
    bounds: Callable | None = None  # bounds(b, values, scales); None result = unbounded
    needs:  tuple = ()


# ═════════════════════════ WGSL blocks ═════════════════════════
BLOCKS = {
"rot_xyz": """fn onyx_rot_xyz(a: vec3f) -> mat3x3f {     // radians; X, then Y, then Z
    let c = cos(a);
    let s = sin(a);
    let rx = mat3x3f(1.0, 0.0, 0.0,   0.0, c.x, s.x,   0.0, -s.x, c.x);
    let ry = mat3x3f(c.y, 0.0, -s.y,  0.0, 1.0, 0.0,   s.y, 0.0, c.y);
    let rz = mat3x3f(c.z, s.z, 0.0,  -s.z, c.z, 0.0,   0.0, 0.0, 1.0);
    return rz * ry * rx;
}
""",
"min_abs3": """fn onyx_min_abs3(s: vec3f) -> f32 {
    let a = abs(s);
    return min(a.x, min(a.y, a.z));
}
""",
}


def smax_block(n: int) -> str:
    """Port of the variadic spherical smooth max. Values are shifted by the
    maximum so that s2/k - mu^2 does not lose f32 precision far from the origin."""
    return f"""fn onyx_smax_{n}(xs: array<f32, {n}>, j: f32) -> f32 {{
    var x = xs;
    for (var i = 1u; i < {n}u; i++) {{          // insertion sort, descending
        let v = x[i];
        var k = i;
        while (k > 0u && x[k - 1u] < v) {{
            x[k] = x[k - 1u];
            k--;
        }}
        x[k] = v;
    }}
    let top = x[0];
    if (j <= 0.0) {{ return top; }}
    var s1 = 0.0;
    var s2 = 0.0;
    var lam = -j;
    for (var k = 1u; k <= {n}u; k++) {{
        let v = x[k - 1u] - top;
        s1 += v;
        s2 += v * v;
        let fk = f32(k);
        let mu = s1 / fk;
        let disc = j * j / fk - max(s2 / fk - mu * mu, 0.0);
        if (disc < 0.0) {{ break; }}
        lam = mu - sqrt(disc);
        if (k == {n}u || x[k] - top <= lam) {{ break; }}
    }}
    return top + lam + j;
}}
"""


def block(name: str) -> str:
    if name.startswith("smax_"):
        return smax_block(int(name[5:]))
    return BLOCKS[name]


# ═════════════════════════ numbers and vectors ═════════════════════════
ARITH = {
    "+": (lambda a, b: a + b, "((${in_0})+(${in_1}))"),
    "-": (lambda a, b: a - b, "((${in_0})-(${in_1}))"),
    "*": (lambda a, b: a * b, "((${in_0})*(${in_1}))"),
    "/": (lambda a, b: a / b, "((${in_0})/(${in_1}))"),
    "%": (lambda a, b: a - b * math.floor(a / b),
          "((${in_0})-(${in_1})*floor((${in_0})/(${in_1})))"),
    "^": (math.pow, "pow(${in_0},${in_1})"),
}


def nf(sig, ret, py, wgsl, fold=False):
    return NumFunc(tuple(sig), ret, py, wgsl, fold)


N, V = "N", "V"

NUMBER_FUNCS = {
    "pi":    [nf((), N, lambda u: math.pi, "3.141592653589793")],
    "e":     [nf((), N, lambda u: math.e, "2.718281828459045")],
    "phi":   [nf((), N, lambda u: (1 + math.sqrt(5)) / 2, "1.618033988749895")],
    "rho":   [nf((), N, lambda u: 1.324717957244746, "1.324717957244746")],

    "abs":   [nf((N,), N, lambda u, x: abs(x), "abs(${in_0})")],
    "sign":  [nf((N,), N, lambda u, x: float((x > 0) - (x < 0)), "sign(${in_0})")],
    "sqrt":  [nf((N,), N, lambda u, x: math.sqrt(x), "sqrt(${in_0})")],
    "cbrt":  [nf((N,), N, lambda u, x: math.copysign(abs(x) ** (1 / 3), x),
                 "(sign(${in_0})*pow(abs(${in_0}),1.0/3.0))")],
    "exp":   [nf((N,), N, lambda u, x: math.exp(x), "exp(${in_0})")],
    "log":   [nf((N,), N, lambda u, x: math.log(x), "log(${in_0})"),
              nf((N, N), N, lambda u, x, b: math.log(x, b), "(log(${in_0})/log(${in_1}))")],
    "log2":  [nf((N,), N, lambda u, x: math.log2(x), "log2(${in_0})")],
    "floor": [nf((N,), N, lambda u, x: float(math.floor(x)), "floor(${in_0})")],
    "ceil":  [nf((N,), N, lambda u, x: float(math.ceil(x)), "ceil(${in_0})")],
    "round": [nf((N,), N, lambda u, x: float(math.floor(x + 0.5)), "floor((${in_0})+0.5)")],
    "min":   [nf((N, "N*"), N, lambda u, *xs: min(xs), "min(${in_0},${in_1})", fold=True)],
    "max":   [nf((N, "N*"), N, lambda u, *xs: max(xs), "max(${in_0},${in_1})", fold=True)],
    "pow":   [nf((N, N), N, lambda u, a, b: math.pow(a, b), "pow(${in_0},${in_1})")],

    "sin":   [nf((N,), N, lambda u, x: math.sin(x * u.angle), "sin((${in_0})*${unit_angle})")],
    "cos":   [nf((N,), N, lambda u, x: math.cos(x * u.angle), "cos((${in_0})*${unit_angle})")],
    "tan":   [nf((N,), N, lambda u, x: math.tan(x * u.angle), "tan((${in_0})*${unit_angle})")],
    "asin":  [nf((N,), N, lambda u, x: math.asin(x) / u.angle, "(asin(${in_0})/${unit_angle})")],
    "acos":  [nf((N,), N, lambda u, x: math.acos(x) / u.angle, "(acos(${in_0})/${unit_angle})")],
    "atan":  [nf((N,), N, lambda u, x: math.atan(x) / u.angle, "(atan(${in_0})/${unit_angle})")],
    "atan2": [nf((N, N), N, lambda u, y, x: math.atan2(y, x) / u.angle,
                 "(atan2(${in_0},${in_1})/${unit_angle})")],

    "length":    [nf((V,), N, lambda u, v: math.hypot(*v), "length(${in_0})")],
    "distance":  [nf((V, V), N, lambda u, a, b: math.dist(a, b), "distance(${in_0},${in_1})")],
    "dot":       [nf((V, V), N, lambda u, a, b: sum(x * y for x, y in zip(a, b)),
                     "dot(${in_0},${in_1})")],
    "cross":     [nf((V, V), V, lambda u, a, b: (a[1] * b[2] - a[2] * b[1],
                                                 a[2] * b[0] - a[0] * b[2],
                                                 a[0] * b[1] - a[1] * b[0]),
                     "cross(${in_0},${in_1})")],
    "normalize": [nf((V,), V, lambda u, v: tuple(x / math.hypot(*v) for x in v),
                     "normalize(${in_0})")],
    "x":         [nf((V,), N, lambda u, v: v[0], "(${in_0}).x")],
    "y":         [nf((V,), N, lambda u, v: v[1], "(${in_0}).y")],
    "z":         [nf((V,), N, lambda u, v: v[2], "(${in_0}).z")],
}


# ═════════════════════════════ solids ═════════════════════════════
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
    # smooth_union = -smax(-d…); smooth_subtract = smax(d0, -d1, …)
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


def _revolve_partial_bounds(v, b, u):
    return _axial_bounds(b[0], v, u)

SOLIDS = {
    # ── primitives: Z up, half sizes ──
    "sphere": SolidOp((("N+", "radius"),), _body(
        "let r = ${in_0} * ${unit_length};",
        "return length(p) - r;"),
        lambda v, b, u: None if v[0] is None else _origin(_len(v[0], u))),

    "cube": SolidOp((("N+", "size"),), _body(
        "let q = abs(p) - vec3f(${in_0} * ${unit_length});",
        _BOX),
        lambda v, b, u: None if v[0] is None else _origin(_len(v[0], u) * math.sqrt(3))),

    "box": SolidOp((("V+", "size"),), _body(
        "let q = abs(p) - ${in_0} * ${unit_length};",
        _BOX),
        lambda v, b, u: None if v[0] is None else _origin(math.hypot(*v[0]) * u.length)),

    "cylinder": SolidOp((("N+", "radius"), ("N+", "height")), _body(
        "let d = abs(vec2f(length(p.xy), p.z)) - vec2f(${in_0}, ${in_1}) * ${unit_length};",
        "return min(max(d.x, d.y), 0.0) + length(max(d, vec2f(0.0)));"),
        lambda v, b, u: None if None in v else _origin(math.hypot(*v) * u.length)),

    "torus": SolidOp((("N+", "ring radius"), ("N+", "tube radius")), _body(
        "let q = vec2f(length(p.xy) - ${in_0} * ${unit_length}, p.z);",
        "return length(q) - ${in_1} * ${unit_length};"),
        lambda v, b, u: None if None in v else _origin((v[0] + v[1]) * u.length)),

    "capsule": SolidOp((("V", "start"), ("V", "end"), ("N+", "radius")), _body(
        "let a = ${in_0} * ${unit_length};",
        "let ba = ${in_1} * ${unit_length} - a;",
        "let pa = p - a;",
        "let h = clamp(dot(pa, ba) / max(dot(ba, ba), 1e-30), 0.0, 1.0);",
        "return length(pa - ba * h) - ${in_2} * ${unit_length};"),
        _capsule_bounds),

    "plane": SolidOp((("Vn", "normal"), ("N", "offset")), _body(   # solid on the -normal side
        "return dot(p, normalize(${in_0})) - ${in_1} * ${unit_length};")),

    # ── booleans ──
    "union":     SolidOp(_SOLIDS2, _boolean("union"),     lambda v, b, u: merge_all(b)),
    "intersect": SolidOp(_SOLIDS2, _boolean("intersect"), lambda v, b, u: smallest(b)),
    "subtract":  SolidOp(_SOLIDS2, _boolean("subtract"),  lambda v, b, u: b[0]),

    "smooth_union":     SolidOp(_SMOOTH, _smooth("union"),
                                lambda v, b, u: _grow(merge_all(b), _len(v[0], u)), _smooth_needs),
    "smooth_intersect": SolidOp(_SMOOTH, _smooth("intersect"),
                                lambda v, b, u: smallest(b), _smooth_needs),
    "smooth_subtract":  SolidOp(_SMOOTH, _smooth("subtract"),
                                lambda v, b, u: b[0], _smooth_needs),

    # ── general SDF → SDF ──
    "invert": SolidOp((("S", "solid"),), "return -${f_0}(p);"),

    "expand": SolidOp((("S", "solid"), ("N", "distance")),
        "return ${f_0}(p) - ${in_0} * ${unit_length};",
        lambda v, b, u: None if v[0] is None else _grow(b[0], max(_len(v[0], u), 0.0))),

    "shell": SolidOp((("S", "solid"), ("N+", "thickness")),     # half-thickness
        "return abs(${f_0}(p)) - ${in_0} * ${unit_length};",
        lambda v, b, u: _grow(b[0], _len(v[0], u))),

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
        _revolve_partial_bounds),

    "helix": SolidOp((("S", "profile"), ("N!0", "pitch"), ("N+", "height")), _body(
        *_HELIX,
        "return max(d, abs(p.z) - ${in_1} * ${unit_length});"),
        _helix_bounds, derive=_helix_rmin),

    "helix_infinite": SolidOp((("S", "profile"), ("N!0", "pitch")), _body(
        *_HELIX,
        "return d;"),
        derive=_helix_rmin),
}


# ═════════════════════════════ transforms ═════════════════════════════
def _isometry_bounds(b, v, u):
    """Any isometry that fixes the origin keeps the sphere inside |c| + r."""
    return None if b is None else _origin(math.hypot(*b[0]) + b[1])


def _mirror_bounds(b, v, u):
    if b is None:
        return None
    if v[0] is None:
        return _isometry_bounds(b, v, u)
    return merge_all([b, (mat_vec(reflection(v[0]), b[0]), b[1])])


def _axial_bounds(b, v, u):
    """Maps that keep z and distance from the Z axis (twist, revolve)."""
    if b is None:
        return None
    (cx, cy, cz), r = b
    return ((0.0, 0.0, cz), r + math.hypot(cx, cy))


def _twist_fwd(v, u, p):
    a = v[0] * u.angle / u.length * p[2]
    c, s = math.cos(a), math.sin(a)
    return (c * p[0] - s * p[1], s * p[0] + c * p[1], p[2])


TRANSFORMS = {
    # ── affine: folded to one matrix when the arguments are known ──
    "translate": TransformOp((("V", "offset"),),
        inv="q = q - ${in_0} * ${unit_length};",
        fwd="v = v + ${in_0} * ${unit_length};",
        affine=lambda v, u: (IDENTITY, tuple(x * u.length for x in v[0]), 1.0, 1.0)),

    "rotate": TransformOp((("V", "angles"),),
        inv="q = transpose(onyx_rot_xyz(${in_0} * ${unit_angle})) * q;",
        fwd="v = onyx_rot_xyz(${in_0} * ${unit_angle}) * v;",
        affine=lambda v, u: (rotation(*(x * u.angle for x in v[0])), ZERO, 1.0, 1.0),
        bounds=_isometry_bounds,
        needs=("rot_xyz",)),

    "scale": TransformOp((("VN!0", "factor"),),
        inv="q = q / ${in_0};",
        post="d = d * onyx_min_abs3(${in_0});",
        fwd="v = v * ${in_0};",
        affine=lambda v, u: (tuple(tuple(v[0][i] if i == j else 0.0 for j in range(3))
                                   for i in range(3)), ZERO,
                             min(abs(x) for x in v[0]), max(abs(x) for x in v[0])),
        needs=("min_abs3",)),

    "reflect": TransformOp((("Vn", "normal"),),
        inv="let ${s}n = normalize(${in_0});\nq = q - 2.0 * dot(q, ${s}n) * ${s}n;",
        fwd="let ${s}n = normalize(${in_0});\nv = v - 2.0 * dot(v, ${s}n) * ${s}n;",
        affine=lambda v, u: (reflection(v[0]), ZERO, 1.0, 1.0),
        bounds=_isometry_bounds),

    # ── warps ──
    "twist": TransformOp((("N", "rate"),),           # angle per length, about Z
        inv="\n".join([
            "let ${s}k = ${in_0} * ${unit_angle} / ${unit_length};",
            "let ${s}a = ${s}k * q.z;",
            "let ${s}c = cos(${s}a);",
            "let ${s}n = sin(${s}a);",
            "q = vec3f(${s}c * q.x + ${s}n * q.y, -${s}n * q.x + ${s}c * q.y, q.z);",
            "let ${s}r = length(q.xy);"]),
        post="\n".join([                              # safe step: s * L(r + s) <= |d|
            "let ${s}b = 1.0 + abs(${s}k) * ${s}r;",
            "d = sign(d) * 2.0 * abs(d) / (${s}b + sqrt(${s}b * ${s}b + 4.0 * abs(${s}k) * abs(d)));"]),
        fwd="\n".join([
            "let ${s}a = ${in_0} * ${unit_angle} / ${unit_length} * v.z;",
            "let ${s}c = cos(${s}a);",
            "let ${s}n = sin(${s}a);",
            "v = vec3f(${s}c * v.x - ${s}n * v.y, ${s}n * v.x + ${s}c * v.y, v.z);"]),
        py_fwd=_twist_fwd,
        bounds=_axial_bounds),

    "mirror": TransformOp((("Vn", "normal"),),       # keep the +normal side, copy it over
        inv="let ${s}n = normalize(${in_0});\nq = q - 2.0 * min(dot(q, ${s}n), 0.0) * ${s}n;",
        bounds=_mirror_bounds),

    "repeat": TransformOp((("V+", "period"),),
        inv="let ${s}c = ${in_0} * ${unit_length};\nq = q - ${s}c * round(q / ${s}c);"),

    "revolve_full": TransformOp((),                       # child's XZ profile (x >= 0) about Z
        inv="q = vec3f(length(q.xy), 0.0, q.z);",
        bounds=_axial_bounds),

    "extrude_infinite": TransformOp((),              # child's z = 0 slice, along Z forever
        inv="q = vec3f(q.xy, 0.0);"),
}