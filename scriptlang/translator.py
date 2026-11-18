"""Turns an Onyx script into WGSL for the viewport.

    result = translate(source)
    result.wgsl       # defines fn map(p: vec3f) -> f32, give it to ViewportWidget.set_sdf
    result.bounds     # (center, radius) around the finite shown solids, or None
    result.unbounded  # True if a shown solid has no bounding sphere (plane, repeat, ...)
    result.shown      # how many solids are drawn

Pipeline: parse -> add_references (SSA) -> evaluate each line in order.
Numbers, vectors and transforms are worked out in Python when their inputs are
known. Values that come from sample() or normal() are only known on the GPU;
anything computed from them becomes a WGSL function too. Solids become WGSL
functions that call the functions of the solids they are built from.

Language reference
------------------
Values: numbers, vectors {x, y, z}, solids, transforms.
Math: + - * / % ^ on numbers and vectors (vectors are per component).

Directives (apply to the lines after them):
    > set unit length cm;      m (default), cm, mm, km, in, ft, yd, mi, mil, ...
    > set unit angle deg;      rad (default), deg, mrad, arcmin, arcsec, grad, turn

Primitives, centered on the origin, Z up, half sizes (cube(1) spans -1..1):
    sphere(r)  cube(r)  box({x, y, z})  cylinder(r, h)  torus(R, r)
    capsule(a, b, r)
    plane(normal, offset)      unbounded; solid on the side away from normal

Booleans (two or more solids):
    union(a, b, ...)   intersect(a, b, ...)   subtract(a, b, ...)
    smooth_union(k, a, b, ...)   smooth_intersect(k, ...)   smooth_subtract(k, ...)

Solid operations:
    invert(a)   expand(a, d)   shell(a, t)
    extrude(a, h)              a's z = 0 slice, from -h to h
    revolve(a, angle)          a's XZ profile (x >= 0) about Z, from +X counterclockwise
    helix(a, pitch, h)         a's XZ profile swept along a helix about Z, z from -h to h;
                               one tooth in |z| <= pitch/2, negative pitch = left-handed
    helix_infinite(a, pitch)
    
Transforms (all of them are values; transform() joins them, first one first):
    translate(v)   rotate({x, y, z})   scale(s or v)   reflect(normal)
    twist(rate)                angle per length, about Z
    mirror(normal)  repeat(period)  revolve_full()  extrude_infinite()
    transform(t1, t2, ...)
    apply(t, solid)            moved solid
    apply(t, vector)           moved point (only point maps: not mirror,
                               repeat, revolve, extrude_infinite)
    apply(t, t2)               same as transform(t2, t)

Measuring (results are known only on the GPU):
    sample(solid, point)       signed distance, current length unit
    normal(solid, point)       unit surface normal

What gets drawn: every solid that is not used to build another solid.
Sampling does not count as use. show(a) draws a anyway, hide(a) never draws it.

Number functions: pi() e() phi() rho() abs sign sqrt cbrt exp log log2 floor
ceil round min max pow sin cos tan asin acos atan atan2.
Vector functions: length distance dot cross normalize x y z.
Trig takes and returns the current angle unit.
"""

import difflib
import math
import re
from dataclasses import dataclass

import parser as ps
import tokenizer as tk
import translator_helpers as th
from translator_helpers import wgsl_float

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
class Num:
    value: float | None     # None: only known on the GPU
    expr: str               # WGSL expression (a literal when value is known)


@dataclass(frozen=True)
class Vec:
    value: tuple | None
    expr: str


@dataclass(frozen=True)
class Solid:
    fn: str                 # name of the WGSL function for this solid
    bounds: tuple | None    # ((cx, cy, cz), r) in base units; None = unbounded / unknown


@dataclass(frozen=True)
class Affine:
    m: tuple                # world = m * local + t, base units
    t: tuple
    kmin: float
    kmax: float


@dataclass(frozen=True)
class Warp:
    name: str
    op: th.TransformOp
    vals: tuple             # Python values, None where only known on the GPU
    exprs: tuple            # WGSL expressions
    units: tuple            # units at the call site


@dataclass(frozen=True)
class Transform:
    segments: tuple         # first applied first


@dataclass
class Result:
    wgsl: str
    shown: int
    bounds: tuple | None
    unbounded: bool


def type_name(v):
    if isinstance(v, Num):
        return "number"
    if isinstance(v, Vec):
        return "vector"
    if isinstance(v, Solid):
        return "solid"
    if isinstance(v, Transform):
        return "transform"
    return "nothing"


def wgsl_vec(v):
    return "vec3f(" + ", ".join(wgsl_float(x) for x in v) + ")"


def wgsl_mat(m):
    # WGSL matrices are built column by column
    return "mat3x3f(" + ", ".join(wgsl_float(m[r][c]) for c in range(3) for r in range(3)) + ")"


def _kind(item):
    return item if isinstance(item, str) else item[0]


def expand_sig(sig, n):
    """Spell out a signature with a trailing '*' for n arguments, or None."""
    if sig and _kind(sig[-1]).endswith("*"):
        fixed, rep = list(sig[:-1]), sig[-1]
        if n < len(fixed):
            return None
        rep = rep[:-1] if isinstance(rep, str) else (rep[0][:-1], rep[1])
        return fixed + [rep] * (n - len(fixed))
    return list(sig) if len(sig) == n else None


def describe(kind):
    word = {"N": "number", "V": "vector"}[kind.rstrip("*")]
    return f"{word}, ..." if kind.endswith("*") else word


def compose(segs, s):
    """Append segment s, applied after segs; neighbouring affine segments merge."""
    if segs and isinstance(segs[-1], Affine) and isinstance(s, Affine):
        a = segs.pop()
        m = th.mat_mul(s.m, a.m)
        t = tuple(x + y for x, y in zip(th.mat_vec(s.m, a.t), s.t))
        segs.append(Affine(m, t, a.kmin * s.kmin, a.kmax * s.kmax))
    else:
        segs.append(s)


_VALUE_CALL = re.compile(r"^value_\d+\(\)$")


# ---- the translator ------------------------------------------------------

class Translator:
    def __init__(self, source):
        self.source = source
        self.units = {"length": "m", "angle": "rad"}
        self.functions = []      # WGSL source of every solid and value function
        self.needs = {}          # helper blocks, in first-use order
        self.candidates = []
        self.consumed = set()
        self.forced = {}
        self.line = None

    # -- errors

    def error(self, msg):
        return TranslateError(msg, self.line)

    @property
    def u(self):
        return th.scales(self.units)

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
            value = self.materialize(self.eval(node[1], values))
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
            body = "1e10"
        map_fn = f"fn map(p: vec3f) -> f32 {{\n    return {body};\n}}\n"

        parts = [th.block(n) for n in self.needs] + self.functions + [map_fn]
        bounds = [s.bounds for s in shown]
        return Result(wgsl="\n".join(parts), shown=len(shown),
                      bounds=th.merge_finite(bounds),
                      unbounded=any(b is None for b in bounds))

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

    # -- making values

    def const_num(self, x):
        try:
            return Num(float(x), wgsl_float(x))
        except ValueError as e:
            raise self.error(str(e)) from None

    def const_vec(self, v):
        try:
            v = tuple(float(x) for x in v)
            return Vec(v, wgsl_vec(v))
        except ValueError as e:
            raise self.error(str(e)) from None

    def new_function(self, prefix, params, ret, lines):
        name = f"{prefix}_{len(self.functions)}"
        body = "".join(f"    {l}\n" for l in lines)
        self.functions.append(f"fn {name}({params}) -> {ret} {{\n{body}}}\n")
        return name

    def new_solid(self, lines, bounds, inputs=()):
        for s in inputs:
            self.consumed.add(s.fn)
        return Solid(self.new_function("solid", "p: vec3f", "f32", lines), bounds)

    def new_value(self, kind, lines):
        ret = "f32" if kind is Num else "vec3f"
        return kind(None, f"{self.new_function('value', '', ret, lines)}()")

    def materialize(self, v):
        """Give a runtime number/vector its own function, so later uses share it."""
        if isinstance(v, (Num, Vec)) and v.value is None and not _VALUE_CALL.match(v.expr):
            return self.new_value(type(v), [f"return {v.expr};"])
        return v

    # -- expressions

    def eval(self, node, values):
        kind = node[0]
        if kind == "num":
            return self.const_num(node[1])
        if kind == "var":
            return values[node[1]]
        if kind == "vec":
            items = [self.eval(n, values) for n in node[1]]
            for item in items:
                if not isinstance(item, Num):
                    raise self.error(f"vectors can only hold numbers, got a {type_name(item)}")
            if len(items) != 3:
                raise self.error(f"vectors need 3 numbers {{x, y, z}}, got {len(items)}")
            if all(x.value is not None for x in items):
                return self.const_vec([x.value for x in items])
            return Vec(None, "vec3f(" + ", ".join(x.expr for x in items) + ")")
        if kind == "un":
            v = self.eval(node[2], values)
            if not isinstance(v, (Num, Vec)):
                hint = ", use invert() for solids" if isinstance(v, Solid) else ""
                raise self.error(f"can't use {node[1]!r} on a {type_name(v)}{hint}")
            if node[1] == "+":
                return v
            if v.value is None:
                return type(v)(None, f"(-({v.expr}))")
            if isinstance(v, Num):
                return self.const_num(-v.value)
            return self.const_vec([-x for x in v.value])
        if kind == "bin":
            return self.arith(node[1], self.eval(node[2], values), self.eval(node[3], values))
        if kind == "call":
            return self.call(node[1], node[2], values)
        raise self.error(f"can't evaluate {kind!r}")

    def arith(self, op, a, b):
        if not (isinstance(a, (Num, Vec)) and isinstance(b, (Num, Vec))):
            hint = ""
            if isinstance(a, Solid) or isinstance(b, Solid):
                hint = ", use union/subtract/intersect for solids"
            raise self.error(f"can't use {op!r} on a {type_name(a)} and a {type_name(b)}{hint}")
        if op not in th.ARITH:
            raise self.error(f"unknown operator {op!r}")
        py, tpl = th.ARITH[op]
        is_vec = isinstance(a, Vec) or isinstance(b, Vec)

        if a.value is not None and b.value is not None:
            if not is_vec:
                return self.const_num(self.arith_num(op, py, a.value, b.value))
            av = a.value if isinstance(a, Vec) else (a.value,) * 3
            bv = b.value if isinstance(b, Vec) else (b.value,) * 3
            return self.const_vec([self.arith_num(op, py, x, y) for x, y in zip(av, bv)])

        ae = a.expr if isinstance(a, Vec) or not is_vec else f"vec3f({a.expr})"
        be = b.expr if isinstance(b, Vec) or not is_vec else f"vec3f({b.expr})"
        return (Vec if is_vec else Num)(None, th.substitute(tpl, [ae, be], self.units))

    def arith_num(self, op, py, a, b):
        try:
            return py(a, b)
        except ZeroDivisionError:
            raise self.error("division by zero") from None
        except (OverflowError, ValueError):
            raise self.error(f"{a:g} {op} {b:g} has no real answer") from None

    # -- calls

    def call(self, name, arg_nodes, values):
        if name in ("show", "hide"):
            last = None
            for n in arg_nodes:
                v = self.eval(n, values)
                if not isinstance(v, Solid):
                    raise self.error(f"{name}() takes solids, got a {type_name(v)}")
                self.forced[v.fn] = (name == "show")
                if name == "show":
                    self.candidates.append(v)
                last = v
            return last

        args = [self.eval(n, values) for n in arg_nodes]
        if name in SPECIAL:
            return SPECIAL[name](self, name, args)
        if name in th.NUMBER_FUNCS:
            return self.number_call(name, args)
        if name in th.SOLIDS:
            return self.solid_call(name, args)
        if name in th.TRANSFORMS:
            return self.transform_call(name, args)

        known = [*SPECIAL, *th.NUMBER_FUNCS, *th.SOLIDS, *th.TRANSFORMS, "show", "hide"]
        close = difflib.get_close_matches(name, known, n=1)
        hint = f", did you mean {close[0]}()?" if close else ""
        raise self.error(f"unknown function {name}(){hint}")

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

    def solid(self, name, v, what="argument"):
        if not isinstance(v, Solid):
            raise self.error(f"{name}() {what} should be a solid, got a {type_name(v)}")
        return v

    def check_arg(self, name, kind, label, v):
        if kind == "S":
            return self.solid(name, v, label)

        if kind.startswith("N"):
            if not isinstance(v, Num):
                raise self.error(f"{name}() {label} should be a number, got a {type_name(v)}")
            if v.value is not None:
                if kind == "N+" and v.value <= 0:
                    raise self.error(f"{name}() {label} has to be bigger than 0")
                if kind == "N0" and v.value < 0:
                    raise self.error(f"{name}() {label} can't be negative")
                if kind == "N!0" and v.value == 0:
                    raise self.error(f"{name}() {label} can't be 0")
            return v

        if kind.startswith("VN") and isinstance(v, Num):
            v = (self.const_vec((v.value,) * 3) if v.value is not None
                 else Vec(None, f"vec3f({v.expr})"))
        if not isinstance(v, Vec):
            raise self.error(f"{name}() {label} should be a vector {{x, y, z}}, "
                             f"got a {type_name(v)}")
        if v.value is not None:
            if kind == "V+" and min(v.value) <= 0:
                raise self.error(f"{name}() {label} has to be bigger than 0 on every axis")
            if kind == "Vn" and not any(v.value):
                raise self.error(f"{name}() {label} can't be {{0, 0, 0}}")
            if kind == "VN!0" and 0.0 in v.value:
                raise self.error(f"{name}() {label} can't be 0 on any axis")
        return v

    def check_args(self, name, sig, args):
        full = expand_sig(sig, len(args))
        if full is None:
            star = bool(sig) and _kind(sig[-1]).endswith("*")
            self.expect_count(name, args, len(sig) - star, -1 if star else len(sig))
        return [self.check_arg(name, kind, label, a) for (kind, label), a in zip(full, args)]

    # -- table-driven calls

    def number_call(self, name, args):
        for f in th.NUMBER_FUNCS[name]:
            sig = expand_sig(f.sig, len(args))
            if sig is not None and all(isinstance(a, Num if k == "N" else Vec)
                                       for k, a in zip(sig, args)):
                break
        else:
            usage = " or ".join(f"{name}({', '.join(describe(k) for k in f.sig)})"
                                for f in th.NUMBER_FUNCS[name])
            got = ", ".join(type_name(a) for a in args) or "nothing"
            raise self.error(f"use {usage}, got {name}({got})")

        if all(a.value is not None for a in args):
            try:
                r = f.py(self.u, *[a.value for a in args])
            except (ValueError, OverflowError, ZeroDivisionError):
                raise self.error(f"{name}() has no real answer for these arguments") from None
            if isinstance(r, complex):
                raise self.error(f"{name}() has no real answer here")
            return self.const_num(r) if f.ret == "N" else self.const_vec(r)

        exprs = [a.expr for a in args]
        if f.fold:
            e = exprs[0]
            for x in exprs[1:]:
                e = th.substitute(f.wgsl, [e, x], self.units)
        else:
            e = th.substitute(f.wgsl, exprs, self.units)
        return (Num if f.ret == "N" else Vec)(None, e)

    def solid_call(self, name, args):
        op = th.SOLIDS[name]
        vals = self.check_args(name, op.sig, args)
        solids = [v for v in vals if isinstance(v, Solid)]
        data = [v for v in vals if not isinstance(v, Solid)]
        n = len(solids)

        tpl = op.body(n) if callable(op.body) else op.body
        needs = op.needs(n) if callable(op.needs) else op.needs
        self.needs.update(dict.fromkeys(needs))

        lines = [f"let i{k} = {d.expr};" for k, d in enumerate(data)]
        extra = op.derive([d.value for d in data], [s.bounds for s in solids], self.u) \
            if op.derive else {}
        body = th.substitute(tpl, [f"i{k}" for k in range(len(data))], self.units,
                             **{f"f_{k}": s.fn for k, s in enumerate(solids)}, **extra)
        bounds = (op.bounds([d.value for d in data], [s.bounds for s in solids], self.u)
                  if op.bounds else None)
        return self.new_solid(lines + body.splitlines(), bounds, solids)

    def transform_call(self, name, args):
        op = th.TRANSFORMS[name]
        vals = self.check_args(name, op.sig, args)
        known = tuple(v.value for v in vals)
        if op.affine and all(x is not None for x in known):
            return Transform((Affine(*op.affine(known, self.u)),))
        self.needs.update(dict.fromkeys(op.needs))
        return Transform((Warp(name, op, known, tuple(v.expr for v in vals),
                               tuple(self.units.items())),))

    # -- applying transforms

    def warp_lines(self, j, seg, src):
        pre = f"t{j}_"
        args = [f"{pre}i{k}" for k in range(len(seg.exprs))]
        return th.substitute(src, args, dict(seg.units), s=pre).splitlines()

    def warp_inputs(self, segs):
        return [f"let t{j}_i{k} = {e};"
                for j, s in enumerate(segs) if isinstance(s, Warp)
                for k, e in enumerate(s.exprs)]

    def apply_solid(self, tr, x):
        segs = tr.segments
        if not segs:
            return x
        lines = ["var q = p;"] + self.warp_inputs(segs)
        for j in reversed(range(len(segs))):           # undo the last step first
            s = segs[j]
            if isinstance(s, Affine):
                if s.m == th.IDENTITY:
                    lines.append(f"q = q - {wgsl_vec(s.t)};")
                else:
                    lines.append(f"q = {wgsl_mat(th.mat_inverse(s.m))} * (q - {wgsl_vec(s.t)});")
            else:
                lines += self.warp_lines(j, s, s.op.inv)
        lines.append(f"var d = {x.fn}(q);")
        for j, s in enumerate(segs):                   # correct d from the inside out
            if isinstance(s, Affine):
                if s.kmin != 1.0:
                    lines.append(f"d = d * {wgsl_float(s.kmin)};")
            elif s.op.post:
                lines += self.warp_lines(j, s, s.op.post)
        lines.append("return d;")

        bounds = x.bounds
        for s in segs:
            bounds = self.map_bounds(s, bounds)
        return self.new_solid(lines, bounds, [x])

    def map_bounds(self, s, b):
        if b is None:
            return None
        if isinstance(s, Affine):
            c = tuple(x + y for x, y in zip(th.mat_vec(s.m, b[0]), s.t))
            return (c, b[1] * s.kmax)
        if s.op.bounds is None:
            return None
        return s.op.bounds(b, s.vals, th.scales(dict(s.units)))

    def apply_vec(self, tr, v):
        segs = tr.segments
        for s in segs:
            if isinstance(s, Warp) and s.op.fwd is None:
                raise self.error(f"{s.name}() is not a point map, so apply() "
                                 f"can't move a vector with it")
        L = self.u.length

        foldable = v.value is not None and all(
            isinstance(s, Affine) or (s.op.py_fwd and None not in s.vals) for s in segs)
        if foldable:
            p = tuple(c * L for c in v.value)
            for s in segs:
                if isinstance(s, Affine):
                    p = tuple(x + y for x, y in zip(th.mat_vec(s.m, p), s.t))
                else:
                    p = s.op.py_fwd(s.vals, th.scales(dict(s.units)), p)
            return self.const_vec([c / L for c in p])

        lines = [f"var v = ({v.expr}) * {wgsl_float(L)};"] + self.warp_inputs(segs)
        for j, s in enumerate(segs):
            if isinstance(s, Affine):
                lines.append(f"v = {wgsl_mat(s.m)} * v + {wgsl_vec(s.t)};")
            else:
                lines += self.warp_lines(j, s, s.op.fwd)
        lines.append(f"return v / {wgsl_float(L)};")
        return self.new_value(Vec, lines)


# ---- builtins that are not table-driven ----------------------------------

def b_transform(t, name, args):
    segs = []
    for i, a in enumerate(args):
        if not isinstance(a, Transform):
            raise t.error(f"transform() argument {i + 1} should be a transform "
                          f"like rotate() or translate(), got a {type_name(a)}")
        for s in a.segments:
            compose(segs, s)
    return Transform(tuple(segs))


def b_apply(t, name, args):
    if len(args) != 2:
        raise t.error(f"apply() takes a transform and a solid, vector or transform, "
                      f"got {len(args)} argument" + ("" if len(args) == 1 else "s"))
    tr, x = args
    if not isinstance(tr, Transform):
        raise t.error(f"apply() first argument should be a transform, got a {type_name(tr)}")
    if isinstance(x, Transform):
        return b_transform(t, name, [x, tr])
    if isinstance(x, Solid):
        return t.apply_solid(tr, x)
    if isinstance(x, Vec):
        return t.apply_vec(tr, x)
    raise t.error(f"apply() second argument should be a solid, vector or transform, "
                  f"got a {type_name(x)}")


def b_sample(t, name, args):
    t.expect_count(name, args, 2)
    s = t.solid(name, args[0], "first argument")
    p = t.check_arg(name, "V", "point", args[1])
    L = wgsl_float(t.u.length)
    return Num(None, f"({s.fn}(({p.expr}) * {L}) / {L})")


def b_normal(t, name, args):
    t.expect_count(name, args, 2)
    s = t.solid(name, args[0], "first argument")
    p = t.check_arg(name, "V", "point", args[1])
    L = t.u.length
    f = s.fn
    return t.new_value(Vec, [
        f"let q = ({p.expr}) * {wgsl_float(L)};",
        f"let h = {wgsl_float(1e-4 * L)};",
        "let k = vec2f(1.0, -1.0);",
        f"return normalize(k.xyy * {f}(q + k.xyy * h) + k.yyx * {f}(q + k.yyx * h)"
        f" + k.yxy * {f}(q + k.yxy * h) + k.xxx * {f}(q + k.xxx * h));",
    ])


SPECIAL = {
    "transform": b_transform,
    "apply": b_apply,
    "sample": b_sample,
    "normal": b_normal,
}

# ---- names, for other modules (syntax highlighting, completion) ----------
def _math_kind(name):
    return "constant" if all(not f.sig for f in th.NUMBER_FUNCS[name]) else "math"


BUILTINS = {
    **{n: _math_kind(n) for n in th.NUMBER_FUNCS},   # pi … / sin, length, …
    **{n: "solid" for n in th.SOLIDS},                # primitives, booleans, extrude, …
    **{n: "transform" for n in th.TRANSFORMS},        # translate, twist, revolve, …
    **{n: "special" for n in SPECIAL},                # transform, apply, sample, normal
    "show": "special",
    "hide": "special",
}

def translate(source):
    """Script text -> Result. Raises ParseError, LexerError or TranslateError."""
    return Translator(source).run()