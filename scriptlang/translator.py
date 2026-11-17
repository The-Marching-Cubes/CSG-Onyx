"""Turns an Onyx script into WGSL for the viewport.

    result = translate(source)
    result.wgsl     # defines fn map(p: vec3f) -> f32, give it to ViewportWidget.set_sdf
    result.bounds   # (center, radius) bounding sphere of what's shown, or None
    result.shown    # how many solids are drawn

Pipeline: parse -> add_references (SSA, each line refers to earlier lines by
index) -> evaluate each line in order. Numbers, vectors and transforms are
worked out here in Python. Solids become WGSL functions, one per solid, that
call the functions of the solids they're built from.

Language reference
------------------
Values: numbers, vectors {x, y, z}, solids, transforms.
Math: + - * / % ^, works on numbers and vectors (vectors are per component).

Directives (apply to the lines after them):
    > set unit length cm;      m (default), cm, mm, km, in, ft, yd, mi, mil, ...
    > set unit angle deg;      rad (default), deg, mrad, arcmin, arcsec, ...

Primitives, all centered on the origin, Z is up. Sizes are radii/half sizes,
so cube(1) goes from -1 to 1:
    sphere(r)
    cube(r)
    box({x, y, z})             half size along each axis
    cylinder(r, h)             along Z, from -h to h
    torus(R, r)                around Z, ring radius R, tube radius r

Booleans:
    union(a, b, ...)           intersect(a, b, ...)        subtract(a, b, ...)
    smooth_union(a, b, k)      smooth_intersect(a, b, k)   smooth_subtract(a, b, k)
    invert(a)                  expand(a, d)   (d < 0 shrinks)

Transforms:
    translate({x, y, z})       rotate({x, y, z})   (about X, then Y, then Z)
    scale(s) / scale({x, y, z})
    transform(t1, t2, ...)     t1 is applied first
    apply(t, solid)

What gets drawn: every solid that isn't used to build another solid.
show(a) draws a anyway, hide(a) never draws it.

Number functions: pi() e() phi() rho() abs sign sqrt cbrt exp log log2
floor ceil round min max pow sin cos tan asin acos atan atan2.
Trig takes and returns the current angle unit.
"""

import difflib
import math
from dataclasses import dataclass

import parser as ps
import tokenizer as tk
import translator_helpers as th

# so callers can catch everything translate() raises from one place
ParseError = ps.ParseError
LexerError = tk.LexerError


class TranslateError(Exception):
    def __init__(self, msg, line=None):
        super().__init__(msg)
        self.msg = msg
        self.line = line

    def __str__(self):
        if self.line is None:
            return self.msg
        return f"line {self.line}: {self.msg}"


# ---- values -------------------------------------------------------------

@dataclass(frozen=True)
class Solid:
    fn: str          # name of the WGSL function for this solid
    bounds: tuple    # ((cx, cy, cz), radius), or None if it's infinite


@dataclass(frozen=True)
class Transform:
    m: tuple         # 3x3 matrix rows, world = m * local + t
    t: tuple
    kmin: float      # smallest and largest stretch the matrix can do
    kmax: float


@dataclass
class Result:
    wgsl: str
    shown: int
    bounds: tuple


def type_name(v):
    if isinstance(v, float):
        return "number"
    if isinstance(v, tuple):
        return "vector"
    if isinstance(v, Solid):
        return "solid"
    if isinstance(v, Transform):
        return "transform"
    return "nothing"


# ---- small vector/matrix helpers ----------------------------------------

IDENTITY = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))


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


def merge_bounds(bounds):
    """Smallest-ish sphere containing all the given spheres."""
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


def wgsl_float(x):
    if not math.isfinite(x) or abs(x) > 3.0e38:
        raise ValueError(f"number out of range: {x}")
    s = repr(float(x))
    return s if ("." in s or "e" in s) else s + ".0"


def wgsl_vec(v):
    return "vec3f(" + ", ".join(wgsl_float(x) for x in v) + ")"


def wgsl_mat(m):
    # WGSL matrices are built column by column
    cols = [m[r][c] for c in range(3) for r in range(3)]
    return "mat3x3f(" + ", ".join(wgsl_float(x) for x in cols) + ")"


# Distance functions for the primitives, always included in the output.
PRIMITIVES_WGSL = """
fn onyx_sphere(p: vec3f, r: f32) -> f32 {
    return length(p) - r;
}

fn onyx_box(p: vec3f, b: vec3f) -> f32 {
    let q = abs(p) - b;
    return length(max(q, vec3f(0.0))) + min(max(q.x, max(q.y, q.z)), 0.0);
}

fn onyx_cylinder(p: vec3f, r: f32, h: f32) -> f32 {
    let d = abs(vec2f(length(p.xy), p.z)) - vec2f(r, h);
    return min(max(d.x, d.y), 0.0) + length(max(d, vec2f(0.0)));
}

fn onyx_torus(p: vec3f, big_r: f32, r: f32) -> f32 {
    let q = vec2f(length(p.xy) - big_r, p.z);
    return length(q) - r;
}
"""


# ---- the translator ------------------------------------------------------

class Translator:
    def __init__(self, source):
        self.source = source
        self.units = {"length": "m", "angle": "rad"}
        self.functions = []      # WGSL source of each solid function
        self.candidates = []     # solids that might get drawn, in order
        self.consumed = set()    # fn names used to build other solids
        self.forced = {}         # fn name -> True (show) / False (hide)
        self.line = None

    # -- errors

    def error(self, msg):
        return TranslateError(msg, self.line)

    # -- units

    @property
    def length_scale(self):
        return th.unitconversions["length"][self.units["length"]]

    @property
    def angle_scale(self):
        return th.unitconversions["angle"][self.units["angle"]]

    # -- entry point

    def run(self):
        ast, positions = ps.parse_with_positions(self.source)
        try:
            lines = th.add_references(ast)
        except th.UndefinedVariable as e:
            line = tk.getlinecol(self.source, positions[e.line_index])[0]
            raise TranslateError(f"unknown variable {e.name!r}", line) from None

        values = {}
        for i in range(len(ast)):
            self.line = tk.getlinecol(self.source, positions[i])[0]
            node = lines[i]
            if node[0] == "directive":
                self.directive(node[1:])
                values[i] = None
                continue
            value = self.eval(node[1], values)
            values[i] = value
            if isinstance(value, Solid):
                self.candidates.append(value)
        return self.finish()

    def finish(self):
        shown, seen = [], set()
        for solid in self.candidates:
            if solid.fn in seen:
                continue
            seen.add(solid.fn)
            forced = self.forced.get(solid.fn)
            if forced is True or (forced is None and solid.fn not in self.consumed):
                shown.append(solid)

        if shown:
            body = f"{shown[0].fn}(p)"
            for solid in shown[1:]:
                body = f"min({body}, {solid.fn}(p))"
        else:
            body = "1e10"   # nothing to draw
        map_fn = f"fn map(p: vec3f) -> f32 {{\n    return {body};\n}}\n"

        wgsl = PRIMITIVES_WGSL + "\n" + "\n".join(self.functions) + "\n" + map_fn
        return Result(wgsl=wgsl, shown=len(shown),
                      bounds=merge_bounds([s.bounds for s in shown]))

    # -- directives

    def directive(self, parts):
        if len(parts) == 4 and parts[0] == "set" and parts[1] == "unit":
            dim, unit = parts[2], parts[3]
            if dim not in th.unitconversions:
                raise self.error(f"unknown unit type {dim!r}, use "
                                 + " or ".join(th.unitconversions))
            if unit not in th.unitconversions[dim]:
                raise self.error(f"unknown {dim} unit {unit!r}, options are "
                                 + ", ".join(th.unitconversions[dim]))
            self.units[dim] = unit
            return
        raise self.error("unknown directive '> " + " ".join(parts)
                         + "', expected something like '> set unit length mm'")

    # -- expressions

    def eval(self, node, values):
        kind = node[0]
        if kind == "num":
            return node[1]
        if kind == "var":
            return values[node[1]]
        if kind == "vec":
            items = [self.eval(n, values) for n in node[1]]
            for item in items:
                if not isinstance(item, float):
                    raise self.error(f"vectors can only hold numbers, got a {type_name(item)}")
            return tuple(items)
        if kind == "un":
            v = self.eval(node[2], values)
            return self.arith(node[1], 0.0, v) if node[1] == "-" else self.arith("+", 0.0, v)
        if kind == "bin":
            return self.arith(node[1], self.eval(node[2], values), self.eval(node[3], values))
        if kind == "call":
            return self.call(node[1], node[2], values)
        raise self.error(f"can't evaluate {kind!r}")

    def arith(self, op, a, b):
        if isinstance(a, float) and isinstance(b, float):
            return self.arith_num(op, a, b)
        if isinstance(a, (float, tuple)) and isinstance(b, (float, tuple)):
            if isinstance(a, tuple) and isinstance(b, tuple) and len(a) != len(b):
                raise self.error(f"can't {op} vectors of different sizes "
                                 f"({len(a)} and {len(b)})")
            n = len(a) if isinstance(a, tuple) else len(b)
            av = a if isinstance(a, tuple) else (a,) * n
            bv = b if isinstance(b, tuple) else (b,) * n
            return tuple(self.arith_num(op, x, y) for x, y in zip(av, bv))
        hint = ""
        if isinstance(a, Solid) or isinstance(b, Solid):
            hint = ", use union/subtract/intersect for solids"
        raise self.error(f"can't use {op!r} on a {type_name(a)} and a {type_name(b)}{hint}")

    def arith_num(self, op, a, b):
        try:
            if op == "+":
                return a + b
            if op == "-":
                return a - b
            if op == "*":
                return a * b
            if op == "/":
                return a / b
            if op == "%":
                return a - b * math.floor(a / b)
            if op == "^":
                r = math.pow(a, b)
                return r
        except ZeroDivisionError:
            raise self.error("division by zero") from None
        except (OverflowError, ValueError):
            raise self.error(f"{a:g} {op} {b:g} has no real answer") from None
        raise self.error(f"unknown operator {op!r}")

    # -- calls

    def call(self, name, arg_nodes, values):
        if name in ("show", "hide"):
            for n in arg_nodes:
                v = self.eval(n, values)
                if not isinstance(v, Solid):
                    raise self.error(f"{name}() takes solids, got a {type_name(v)}")
                self.forced[v.fn] = (name == "show")
                if name == "show":
                    self.candidates.append(v)
            return None

        handler = BUILTINS.get(name)
        if handler is None:
            close = difflib.get_close_matches(name, list(BUILTINS) + ["show", "hide"], n=1)
            hint = f", did you mean {close[0]}()?" if close else ""
            raise self.error(f"unknown function {name}(){hint}")
        args = [self.eval(n, values) for n in arg_nodes]
        return handler(self, name, args)

    # -- argument checking

    def expect_count(self, name, args, lo, hi=None):
        hi = lo if hi is None else hi
        if lo <= len(args) <= (hi if hi >= 0 else len(args)):
            return
        if hi < 0:
            want = f"at least {lo}"
        elif lo == hi:
            want = str(lo)
        else:
            want = f"{lo} to {hi}"
        s = "" if want == "1" else "s"
        raise self.error(f"{name}() takes {want} argument{s}, got {len(args)}")

    def num(self, name, v, what="argument"):
        if not isinstance(v, float):
            raise self.error(f"{name}() {what} should be a number, got a {type_name(v)}")
        return v

    def vec3(self, name, v, what="argument", allow_number=False):
        if allow_number and isinstance(v, float):
            return (v, v, v)
        if not isinstance(v, tuple) or len(v) != 3:
            got = f"a {len(v)} item vector" if isinstance(v, tuple) else f"a {type_name(v)}"
            raise self.error(f"{name}() {what} should be a vector {{x, y, z}}, got {got}")
        return v

    def solid(self, name, v, what="argument"):
        if not isinstance(v, Solid):
            raise self.error(f"{name}() {what} should be a solid, got a {type_name(v)}")
        return v

    def length(self, name, v, what="size", positive=True):
        x = self.num(name, v, what) * self.length_scale
        if positive and x <= 0:
            raise self.error(f"{name}() {what} has to be bigger than 0")
        return x

    # -- making solids

    def new_solid(self, body, bounds, inputs=()):
        """Add a WGSL function for a solid. `body` is the code inside it."""
        for s in inputs:
            self.consumed.add(s.fn)
        fn = f"solid_{len(self.functions)}"
        self.functions.append(f"fn {fn}(p: vec3f) -> f32 {{\n{body}\n}}\n")
        return Solid(fn, bounds)

    def f(self, x):
        try:
            return wgsl_float(x)
        except ValueError as e:
            raise self.error(str(e)) from None


# ---- builtins ------------------------------------------------------------

def b_sphere(t, name, args):
    t.expect_count(name, args, 1)
    r = t.length(name, args[0], "radius")
    return t.new_solid(f"    return onyx_sphere(p, {t.f(r)});", ((0.0, 0.0, 0.0), r))


def b_cube(t, name, args):
    t.expect_count(name, args, 1)
    r = t.length(name, args[0])
    return t.new_solid(f"    return onyx_box(p, vec3f({t.f(r)}));",
                       ((0.0, 0.0, 0.0), r * math.sqrt(3)))


def b_box(t, name, args):
    t.expect_count(name, args, 1)
    v = t.vec3(name, args[0], "size")
    h = tuple(t.length(name, x, "size") for x in v)
    return t.new_solid(f"    return onyx_box(p, {wgsl_vec(h)});",
                       ((0.0, 0.0, 0.0), math.hypot(*h)))


def b_cylinder(t, name, args):
    t.expect_count(name, args, 2)
    r = t.length(name, args[0], "radius")
    h = t.length(name, args[1], "height")
    return t.new_solid(f"    return onyx_cylinder(p, {t.f(r)}, {t.f(h)});",
                       ((0.0, 0.0, 0.0), math.hypot(r, h)))


def b_torus(t, name, args):
    t.expect_count(name, args, 2)
    big_r = t.length(name, args[0], "ring radius")
    r = t.length(name, args[1], "tube radius")
    return t.new_solid(f"    return onyx_torus(p, {t.f(big_r)}, {t.f(r)});",
                       ((0.0, 0.0, 0.0), big_r + r))


def combine(t, template, solids, extra=()):
    """Body that evaluates each input once and folds them with a template."""
    lines = [f"    let d{i} = {s.fn}(p);" for i, s in enumerate(solids)]
    expr = "d0"
    for i in range(1, len(solids)):
        expr = th.substitute(template, [expr, f"d{i}", *extra], {})
    lines.append(f"    return {expr};")
    return "\n".join(lines)


def b_boolean(t, name, args):
    t.expect_count(name, args, 2, -1)
    solids = [t.solid(name, a) for a in args]
    if name == "union":
        bounds = merge_bounds([s.bounds for s in solids]) if all(s.bounds for s in solids) else None
    elif name == "intersect":
        finite = [s.bounds for s in solids if s.bounds]
        bounds = min(finite, key=lambda b: b[1]) if finite else None
    else:  # subtract keeps the first one
        bounds = solids[0].bounds
    template = th.d_basic[name][1]
    return t.new_solid(combine(t, template, solids), bounds, solids)


def b_smooth(t, name, args):
    t.expect_count(name, args, 3)
    a = t.solid(name, args[0], "first argument")
    b = t.solid(name, args[1], "second argument")
    k = t.length(name, args[2], "smoothing radius", positive=False)
    if k < 0:
        raise t.error(f"{name}() smoothing radius can't be negative")
    if name == "smooth_union":
        template = th.d_basic["smooth_union"][1]
        bounds = merge_bounds([a.bounds, b.bounds]) if a.bounds and b.bounds else None
        if bounds:
            bounds = (bounds[0], bounds[1] + k)
        body = combine(t, template, [a, b], [t.f(k)])
    else:
        template = th.d_basic["smooth_intersect"][1]
        if name == "smooth_intersect":
            finite = [s.bounds for s in (a, b) if s.bounds]
            bounds = min(finite, key=lambda x: x[1]) if finite else None
            body = combine(t, template, [a, b], [t.f(k)])
        else:  # smooth_subtract = smooth intersect with the inside-out second solid
            bounds = a.bounds
            expr = th.substitute(template, ["d0", "d1", t.f(k)], {})
            body = f"    let d0 = {a.fn}(p);\n    let d1 = -{b.fn}(p);\n    return {expr};"
    return t.new_solid(body, bounds, [a, b])


def b_invert(t, name, args):
    t.expect_count(name, args, 1)
    s = t.solid(name, args[0])
    expr = th.substitute(th.d_basic["invert"][1], ["d0"], {})
    return t.new_solid(f"    let d0 = {s.fn}(p);\n    return {expr};", None, [s])


def b_expand(t, name, args):
    t.expect_count(name, args, 2)
    s = t.solid(name, args[0], "first argument")
    d = t.length(name, args[1], "distance", positive=False)
    expr = th.substitute(th.d_basic["expand"][1], ["d0", t.f(-d)], {})
    bounds = (s.bounds[0], s.bounds[1] + max(d, 0.0)) if s.bounds else None
    return t.new_solid(f"    let d0 = {s.fn}(p);\n    return {expr};", bounds, [s])


def b_translate(t, name, args):
    t.expect_count(name, args, 1)
    v = t.vec3(name, args[0], "offset")
    s = t.length_scale
    return Transform(IDENTITY, tuple(x * s for x in v), 1.0, 1.0)


def b_rotate(t, name, args):
    t.expect_count(name, args, 1)
    v = t.vec3(name, args[0], "angles")
    a = t.angle_scale
    return Transform(rotation(v[0] * a, v[1] * a, v[2] * a), (0.0, 0.0, 0.0), 1.0, 1.0)


def b_scale(t, name, args):
    t.expect_count(name, args, 1)
    v = t.vec3(name, args[0], "factor", allow_number=True)
    if any(x == 0 for x in v):
        raise t.error("scale() can't scale by 0")
    m = ((v[0], 0.0, 0.0), (0.0, v[1], 0.0), (0.0, 0.0, v[2]))
    k = [abs(x) for x in v]
    return Transform(m, (0.0, 0.0, 0.0), min(k), max(k))


def b_transform(t, name, args):
    t.expect_count(name, args, 1, -1)
    out = Transform(IDENTITY, (0.0, 0.0, 0.0), 1.0, 1.0)
    for i, a in enumerate(args):
        if not isinstance(a, Transform):
            raise t.error(f"transform() argument {i + 1} should be a transform "
                          f"like rotate() or translate(), got a {type_name(a)}")
        # apply `out` first, then `a`
        m = mat_mul(a.m, out.m)
        tr = tuple(x + y for x, y in zip(mat_vec(a.m, out.t), a.t))
        out = Transform(m, tr, out.kmin * a.kmin, out.kmax * a.kmax)
    return out


def b_apply(t, name, args):
    if len(args) != 2:
        raise t.error(f"apply() takes a transform and a solid, got {len(args)} argument"
                      + ("" if len(args) == 1 else "s"))
    tr, s = args
    if not isinstance(tr, Transform):
        raise t.error(f"apply() first argument should be a transform, got a {type_name(tr)}")
    s = t.solid(name, s, "second argument")
    inv = mat_inverse(tr.m)
    body = (f"    let q = {wgsl_mat(inv)} * (p - {wgsl_vec(tr.t)});\n"
            f"    return {s.fn}(q) * {t.f(tr.kmin)};")
    bounds = None
    if s.bounds:
        c, r = s.bounds
        center = tuple(x + y for x, y in zip(mat_vec(tr.m, c), tr.t))
        bounds = (center, r * tr.kmax)
    return t.new_solid(body, bounds, [s])


def number_fn(fn, lo, hi=None, angle_in=False, angle_out=False):
    def handler(t, name, args):
        t.expect_count(name, args, lo, hi)
        xs = [t.num(name, a) for a in args]
        if angle_in:
            xs = [x * t.angle_scale for x in xs]
        try:
            r = fn(*xs)
        except (ValueError, OverflowError, ZeroDivisionError):
            raise t.error(f"{name}() has no real answer for "
                          + ", ".join(f"{x:g}" for x in xs)) from None
        if isinstance(r, complex):
            raise t.error(f"{name}() has no real answer here")
        r = float(r)
        if angle_out:
            r /= t.angle_scale
        return r
    return handler


def _log(x, base=math.e):
    return math.log(x, base)


def _round(x):
    return float(math.floor(x + 0.5))


BUILTINS = {
    "sphere": b_sphere,
    "cube": b_cube,
    "box": b_box,
    "cylinder": b_cylinder,
    "torus": b_torus,

    "union": b_boolean,
    "intersect": b_boolean,
    "subtract": b_boolean,
    "smooth_union": b_smooth,
    "smooth_intersect": b_smooth,
    "smooth_subtract": b_smooth,
    "invert": b_invert,
    "expand": b_expand,

    "translate": b_translate,
    "rotate": b_rotate,
    "scale": b_scale,
    "transform": b_transform,
    "apply": b_apply,

    "pi": number_fn(lambda: math.pi, 0),
    "e": number_fn(lambda: math.e, 0),
    "phi": number_fn(lambda: (1 + math.sqrt(5)) / 2, 0),
    "rho": number_fn(lambda: 1.3247179572447460, 0),
    "abs": number_fn(abs, 1),
    "sign": number_fn(lambda x: float((x > 0) - (x < 0)), 1),
    "sqrt": number_fn(math.sqrt, 1),
    "cbrt": number_fn(lambda x: math.copysign(abs(x) ** (1 / 3), x), 1),
    "exp": number_fn(math.exp, 1),
    "log": number_fn(_log, 1, 2),
    "log2": number_fn(math.log2, 1),
    "floor": number_fn(math.floor, 1),
    "ceil": number_fn(math.ceil, 1),
    "round": number_fn(_round, 1),
    "min": number_fn(lambda *xs: min(xs), 1, -1),
    "max": number_fn(lambda *xs: max(xs), 1, -1),
    "pow": number_fn(math.pow, 2),
    "sin": number_fn(math.sin, 1, angle_in=True),
    "cos": number_fn(math.cos, 1, angle_in=True),
    "tan": number_fn(math.tan, 1, angle_in=True),
    "asin": number_fn(math.asin, 1, angle_out=True),
    "acos": number_fn(math.acos, 1, angle_out=True),
    "atan": number_fn(math.atan, 1, angle_out=True),
    "atan2": number_fn(math.atan2, 2, angle_out=True),
}


def translate(source):
    """Script text -> Result. Raises ParseError, LexerError or TranslateError."""
    return Translator(source).run()
