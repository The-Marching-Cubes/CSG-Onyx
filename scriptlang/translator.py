"""Turns an Onyx script into WGSL for the viewport and the mesher.

    result = translate(source)
    result.wgsl       # defines fn map(p: vec3f) -> f32 (meters)
    result.bounds     # (center, radius) around the finite shown solids, or None
    result.unbounded  # True if a shown solid has no bounding sphere (plane, repeat, ...)
    result.shown      # how many solids are drawn

Pipeline: parse -> add_references (SSA) -> evaluate each line in order.
Numbers, vectors and transforms are worked out in Python when their inputs are
known. Values that come from sample() or normal() are only known on the GPU;
anything computed from them becomes a WGSL function too. Solids become WGSL
functions that call the functions of the solids they are built from.

The language itself is described in docs/LANGUAGE.md.
"""

import difflib
import re

from . import parser as ps
from . import tokenizer as tk
from .applying import Applying
from .errors import TranslateError
from .library import ARITH, NUMBER_FUNCS, SOLIDS, TRANSFORMS
from .signatures import ArgChecks, describe, expand_sig
from .specials import SPECIAL
from .ssa import UndefinedVariable, add_references
from .units import DEFAULT_UNITS, scales, unitconversions
from .geometry import merge_finite
from .values import Affine, Num, Result, Solid, Transform, Vec, Warp, type_name
from .wgsl import block, substitute, wgsl_float, wgsl_vec

__all__ = ["translate", "Translator", "BUILTINS", "TranslateError"]

_VALUE_CALL = re.compile(r"^value_\d+\(\)$")


class Translator(ArgChecks, Applying):
    def __init__(self, source):
        self.source = source
        self.units = dict(DEFAULT_UNITS)
        self.functions = []      # WGSL source of every solid and value function
        self.needs = {}          # helper blocks, in first-use order
        self.candidates = []
        self.consumed = set()
        self.forced = {}
        self.line = None

    def error(self, msg):
        return TranslateError(msg, self.line)

    @property
    def u(self):
        return scales(self.units)

    # -- entry point

    def run(self):
        ast, positions = ps.parse_with_positions(self.source)
        try:
            lines = add_references(ast)
        except UndefinedVariable as e:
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

        parts = [block(n) for n in self.needs] + self.functions + [map_fn]
        bounds = [s.bounds for s in shown]
        return Result(wgsl="\n".join(parts), shown=len(shown),
                      bounds=merge_finite(bounds),
                      unbounded=any(b is None for b in bounds),
                      length_unit=self.units["length"],
                      angle_unit=self.units["angle"])

    # -- directives

    def directive(self, parts):
        if len(parts) == 4 and parts[0] == "set" and parts[1] == "unit":
            dim, unit = parts[2], parts[3]
            if dim not in unitconversions:
                raise self.error(f"unknown unit type {dim!r}, use "
                                 + " or ".join(unitconversions))
            if unit not in unitconversions[dim]:
                raise self.error(f"unknown {dim} unit {unit!r}, options are "
                                 + ", ".join(unitconversions[dim]))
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
        if op not in ARITH:
            raise self.error(f"unknown operator {op!r}")
        py, tpl = ARITH[op]
        is_vec = isinstance(a, Vec) or isinstance(b, Vec)

        if a.value is not None and b.value is not None:
            if not is_vec:
                return self.const_num(self.arith_num(op, py, a.value, b.value))
            av = a.value if isinstance(a, Vec) else (a.value,) * 3
            bv = b.value if isinstance(b, Vec) else (b.value,) * 3
            return self.const_vec([self.arith_num(op, py, x, y) for x, y in zip(av, bv)])

        ae = a.expr if isinstance(a, Vec) or not is_vec else f"vec3f({a.expr})"
        be = b.expr if isinstance(b, Vec) or not is_vec else f"vec3f({b.expr})"
        return (Vec if is_vec else Num)(None, substitute(tpl, [ae, be], self.units))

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
        if name in NUMBER_FUNCS:
            return self.number_call(name, args)
        if name in SOLIDS:
            return self.solid_call(name, args)
        if name in TRANSFORMS:
            return self.transform_call(name, args)

        close = difflib.get_close_matches(name, list(BUILTINS), n=1)
        hint = f", did you mean {close[0]}()?" if close else ""
        raise self.error(f"unknown function {name}(){hint}")

    # -- table-driven calls

    def number_call(self, name, args):
        for f in NUMBER_FUNCS[name]:
            sig = expand_sig(f.sig, len(args))
            if sig is not None and all(isinstance(a, Num if k == "N" else Vec)
                                       for k, a in zip(sig, args)):
                break
        else:
            usage = " or ".join(f"{name}({', '.join(describe(k) for k in f.sig)})"
                                for f in NUMBER_FUNCS[name])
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
                e = substitute(f.wgsl, [e, x], self.units)
        else:
            e = substitute(f.wgsl, exprs, self.units)
        return (Num if f.ret == "N" else Vec)(None, e)

    def solid_call(self, name, args):
        op = SOLIDS[name]
        vals = self.check_args(name, op.sig, args)
        solids = [v for v in vals if isinstance(v, Solid)]
        data = [v for v in vals if not isinstance(v, Solid)]
        n = len(solids)

        tpl = op.body(n) if callable(op.body) else op.body
        needs = op.needs(n) if callable(op.needs) else op.needs
        self.needs.update(dict.fromkeys(needs))

        lines = [f"let i{k} = {d.expr};" for k, d in enumerate(data)]
        values = [d.value for d in data]
        child_bounds = [s.bounds for s in solids]
        extra = op.derive(values, child_bounds, self.u) if op.derive else {}
        body = substitute(tpl, [f"i{k}" for k in range(len(data))], self.units,
                          **{f"f_{k}": s.fn for k, s in enumerate(solids)}, **extra)
        bounds = op.bounds(values, child_bounds, self.u) if op.bounds else None
        return self.new_solid(lines + body.splitlines(), bounds, solids)

    def transform_call(self, name, args):
        op = TRANSFORMS[name]
        vals = self.check_args(name, op.sig, args)
        known = tuple(v.value for v in vals)
        if op.affine and all(x is not None for x in known):
            return Transform((Affine(*op.affine(known, self.u)),))
        self.needs.update(dict.fromkeys(op.needs))
        return Transform((Warp(name, op, known, tuple(v.expr for v in vals),
                               tuple(self.units.items())),))


# ---- names, for other modules (syntax highlighting, completion) ----------

def _math_kind(name):
    return "constant" if all(not f.sig for f in NUMBER_FUNCS[name]) else "math"


BUILTINS = {
    **{n: _math_kind(n) for n in NUMBER_FUNCS},   # pi ... / sin, length, ...
    **{n: "solid" for n in SOLIDS},               # primitives, booleans, extrude, ...
    **{n: "transform" for n in TRANSFORMS},       # translate, twist, revolve, ...
    **{n: "special" for n in SPECIAL},            # transform, apply, sample, normal
    "show": "special",
    "hide": "special",
}


def translate(source):
    """Script text -> Result. Raises LexerError, ParseError or TranslateError
    (all subclasses of ScriptError)."""
    return Translator(source).run()
