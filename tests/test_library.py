"""Built-in tables, WGSL helpers, units, SSA and Python geometry."""
import math
import unittest
from string import Template

from scriptlang import geometry as geo
from scriptlang import parser as ps
from scriptlang import ssa
from scriptlang.library import ARITH, NUMBER_FUNCS, SOLIDS, TRANSFORMS
from scriptlang.signatures import expand_sig
from scriptlang.units import Scales, unitconversions
from scriptlang.wgsl import BLOCKS, block, substitute, wgsl_float, wgsl_mat, wgsl_vec

from . import gpu

UNITS = {"length": "mm", "angle": "deg"}


def placeholders(template):
    return {m.group("named") or m.group("braced")
            for m in Template.pattern.finditer(template) if m.group("named") or m.group("braced")}


class SubstituteTests(unittest.TestCase):
    def test_args(self):
        self.assertEqual(substitute("min(${in_0},${in_1})", ["a", "b"], {}), "min(a,b)")

    def test_units(self):
        self.assertEqual(substitute("${in_0}*${unit_length}", ["x"], {"length": "cm"}), "x*0.01")

    def test_extra_names(self):
        self.assertEqual(substitute("${f_0}(p)", [], {}, f_0="solid_3"), "solid_3(p)")

    def test_missing_name_raises(self):
        with self.assertRaises(KeyError):
            substitute("${in_1}", ["a"], {})


class WgslLiteralTests(unittest.TestCase):
    def test_floats(self):
        self.assertEqual(wgsl_float(1.0), "1.0")
        self.assertEqual(wgsl_float(3), "3.0")
        self.assertEqual(wgsl_float(1e-05), "1e-05")
        for bad in (float("inf"), float("nan"), 1e39):
            with self.assertRaises(ValueError):
                wgsl_float(bad)

    def test_vec_and_mat(self):
        self.assertEqual(wgsl_vec((1, 2, 3)), "vec3f(1.0, 2.0, 3.0)")
        # column major: first column is (m00, m10, m20)
        m = ((1, 2, 3), (4, 5, 6), (7, 8, 9))
        self.assertEqual(wgsl_mat(m),
                         "mat3x3f(1.0, 4.0, 7.0, 2.0, 5.0, 8.0, 3.0, 6.0, 9.0)")


class UnitConversionTests(unittest.TestCase):
    def test_lengths_are_relative_to_meters(self):
        lengths = unitconversions["length"]
        self.assertEqual(lengths["m"], 1)
        self.assertAlmostEqual(lengths["in"] * 12, lengths["ft"])
        self.assertAlmostEqual(lengths["ft"] * 3, lengths["yd"])
        self.assertAlmostEqual(lengths["mm"] * 1000, 1)
        self.assertAlmostEqual(lengths["mil"] * 1000, lengths["in"])

    def test_angles_are_relative_to_radians(self):
        angles = unitconversions["angle"]
        self.assertAlmostEqual(angles["deg"] * 180, math.pi)
        self.assertAlmostEqual(angles["arcmin"] * 60, angles["deg"])
        self.assertAlmostEqual(angles["turn"], 2 * math.pi)


def sample_value(kind):
    return "N" if kind.rstrip("*").startswith("N") else "V"


class NumberFunctionTests(unittest.TestCase):
    def test_signatures_are_tuples(self):
        # ("N") is just the string "N", it has to be ("N",)
        for name, overloads in NUMBER_FUNCS.items():
            for f in overloads:
                with self.subTest(name=name):
                    self.assertIsInstance(f.sig, tuple)
                    self.assertIn(f.ret, ("N", "V"))

    def test_placeholders_match_arity(self):
        for name, overloads in NUMBER_FUNCS.items():
            for f in overloads:
                with self.subTest(name=name, sig=f.sig):
                    n = 2 if f.fold else len(f.sig)
                    out = substitute(f.wgsl, [f"a{i}" for i in range(n)], UNITS)
                    self.assertNotIn("$", out)
                    self.assertEqual(out.count("("), out.count(")"))

    def test_python_side_runs(self):
        u = Scales(0.001, math.pi / 180)
        for name, overloads in NUMBER_FUNCS.items():
            for f in overloads:
                sig = expand_sig(f.sig, max(len(f.sig), 1)) if f.sig else []
                args = [0.5 if sample_value(k) == "N" else (0.3, 0.4, 0.5) for k in sig]
                with self.subTest(name=name, sig=f.sig):
                    f.py(u, *args)

    def test_arith_templates(self):
        for op, (py, tpl) in ARITH.items():
            with self.subTest(op=op):
                self.assertNotIn("$", substitute(tpl, ["a", "b"], {}))

    @gpu.needs_gpu
    def test_templates_compile_as_wgsl(self):
        for name, overloads in NUMBER_FUNCS.items():
            for f in overloads:
                with self.subTest(name=name, sig=f.sig):
                    kinds = [sample_value(k) for k in (expand_sig(f.sig, 2) if f.fold else f.sig)]
                    args = [f"a{i}" for i in range(len(kinds))]
                    params = ", ".join(f"{a}: {'f32' if k == 'N' else 'vec3f'}"
                                       for a, k in zip(args, kinds))
                    ret = "f32" if f.ret == "N" else "vec3f"
                    body = substitute(f.wgsl, args, UNITS)
                    gpu.compile_wgsl(f"fn t({params}) -> {ret} {{ return {body}; }}")

    @gpu.needs_gpu
    def test_negated_argument_still_compiles(self):
        # subtract used to produce max(a,--b) which WGSL reads as a decrement
        body = substitute(ARITH["-"][1], ["a", "-b"], {})
        gpu.compile_wgsl(f"fn t(a: f32, b: f32) -> f32 {{ return {body}; }}")


def solid_function(name, op, n_solids):
    """A WGSL module with one SolidOp body, fed dummy inputs. n_solids only
    matters for variadic ops (booleans)."""
    full = list(op.sig)
    if full and full[-1][0].endswith("*"):
        fixed = sum(1 for k, _ in full[:-1] if k == "S")
        full = expand_sig(op.sig, len(full) - 1 + max(n_solids - fixed, 0))
    data = [k for k, _ in full if not k.startswith("S")]
    n = sum(1 for k, _ in full if k.startswith("S"))
    tpl = op.body(n) if callable(op.body) else op.body
    needs = op.needs(n) if callable(op.needs) else op.needs
    lets = [f"let i{k} = {'1.0' if kind.startswith('N') else 'vec3f(1.0, 0.5, 0.25)'};"
            for k, kind in enumerate(data)]
    extra = op.derive([1.0] * len(data), [None] * n, Scales(1, 1)) if op.derive else {}
    body = substitute(tpl, [f"i{k}" for k in range(len(data))], UNITS,
                      **{f"f_{k}": "child" for k in range(n)}, **extra)
    lines = "\n    ".join(lets + body.splitlines())
    return ("".join(block(b) for b in needs)
            + "fn child(p: vec3f) -> f32 { return length(p) - 1.0; }\n"
            + f"fn solid(p: vec3f) -> f32 {{\n    {lines}\n}}\n")


class SolidTableTests(unittest.TestCase):
    def test_signatures(self):
        for name, op in SOLIDS.items():
            with self.subTest(name=name):
                self.assertIsInstance(op.sig, tuple)
                for kind, label in op.sig:
                    self.assertIsInstance(label, str)
                    self.assertTrue(kind.rstrip("*") in
                                    {"N", "N+", "N0", "N!0", "V", "V+", "Vn", "VN", "VN!0", "S"})

    def test_bodies_fill_every_placeholder(self):
        for name, op in SOLIDS.items():
            for n in (2, 3) if any(k.endswith("*") for k, _ in op.sig) else (None,):
                with self.subTest(name=name, n=n):
                    self.assertNotIn("$", solid_function(name, op, n or 0))

    @gpu.needs_gpu
    def test_bodies_compile(self):
        for name, op in SOLIDS.items():
            for n in (2, 3, 5) if any(k.endswith("*") for k, _ in op.sig) else (0,):
                with self.subTest(name=name, n=n):
                    gpu.compile_wgsl(solid_function(name, op, n))


class TransformTableTests(unittest.TestCase):
    def wrap(self, op, src, var):
        args = [f"t_i{k}" for k in range(len(op.sig))]
        lets = [f"let t_i{k} = {'1.0' if kind.startswith('N') else 'vec3f(1.0, 0.5, 0.25)'};"
                for k, (kind, _) in enumerate(op.sig)]
        body = substitute(src, args, UNITS, s="t_")
        decl = {"q": "var q = p; var d = 0.0;", "d": "var q = p; var d = 1.0;",
                "v": "var v = p;"}[var]
        ret = "q.x + d" if var in "qd" else "v.x"
        return ("".join(block(b) for b in op.needs) + "fn t(p: vec3f) -> f32 {\n"
                + decl + "\n" + "\n".join(lets) + "\n" + body + f"\nreturn {ret};\n}}\n")

    def test_placeholders_filled(self):
        for name, op in TRANSFORMS.items():
            for src in (op.inv, op.post, op.fwd):
                if src:
                    with self.subTest(name=name):
                        self.assertNotIn("$", self.wrap(op, src, "q"))

    def test_affine_ops_have_python_matrices(self):
        u = Scales(1.0, 1.0)
        for name, op in TRANSFORMS.items():
            if op.affine:
                vals = tuple((0.5,) * 3 for _ in op.sig)
                m, t, kmin, kmax = op.affine(vals, u)
                with self.subTest(name=name):
                    self.assertEqual(len(m), 3)
                    self.assertLessEqual(kmin, kmax)

    @gpu.needs_gpu
    def test_templates_compile(self):
        for name, op in TRANSFORMS.items():
            with self.subTest(name=name):
                inv_post = op.inv + ("\n" + op.post if op.post else "")
                gpu.compile_wgsl(self.wrap(op, inv_post, "q"))
                if op.fwd:
                    gpu.compile_wgsl(self.wrap(op, op.fwd, "v"))

    @gpu.needs_gpu
    def test_blocks_compile(self):
        for name in [*BLOCKS, "smax_3", "smax_7"]:
            with self.subTest(name=name):
                gpu.compile_wgsl(block(name))


class ReferenceTests(unittest.TestCase):
    def test_variables_become_line_references(self):
        out = ssa.add_references(ps.parse("a = 1; b = a + 2; a;"))
        self.assertEqual(out[0], ("expr", ("num", 1.0)))
        self.assertEqual(out[1], ("expr", ("bin", "+", ("var", 0), ("num", 2.0))))
        self.assertEqual(out[2], ("expr", ("var", 0)))

    def test_reassignment_points_at_latest(self):
        out = ssa.add_references(ps.parse("a = 1; a = a + 1; a;"))
        self.assertEqual(out[1], ("expr", ("bin", "+", ("var", 0), ("num", 1.0))))
        self.assertEqual(out[2], ("expr", ("var", 1)))

    def test_directives_pass_through(self):
        out = ssa.add_references(ps.parse("> set unit length cm;"))
        self.assertEqual(out[0], ("directive", "set", "unit", "length", "cm"))

    def test_undefined_variable(self):
        with self.assertRaises(ssa.UndefinedVariable) as ctx:
            ssa.add_references(ps.parse("a = 1;\nb = c;"))
        self.assertEqual(ctx.exception.name, "c")
        self.assertEqual(ctx.exception.line_index, 1)

    def test_use_before_assignment(self):
        with self.assertRaises(ssa.UndefinedVariable):
            ssa.add_references(ps.parse("b = a; a = 1;"))


class GeometryTests(unittest.TestCase):
    def test_inverse(self):
        m = geo.mat_mul(geo.rotation(0.3, -1.2, 2.0), ((2, 0, 0), (0, 3, 0), (0, 0, 0.5)))
        ident = geo.mat_mul(m, geo.mat_inverse(m))
        for i in range(3):
            for j in range(3):
                self.assertAlmostEqual(ident[i][j], 1.0 if i == j else 0.0)

    def test_rotation_order(self):
        # X first, then Z: {0,1,0} -> {0,0,1} -> stays (Z rotation keeps the z axis)
        v = geo.mat_vec(geo.rotation(math.pi / 2, 0, math.pi / 2), (0, 1, 0))
        for a, b in zip(v, (0, 0, 1)):
            self.assertAlmostEqual(a, b)

    def test_reflection(self):
        self.assertEqual(geo.mat_vec(geo.reflection((0, 0, 2)), (1, 2, 3)), (1.0, 2.0, -3.0))

    def test_merge(self):
        self.assertIsNone(geo.merge_finite([None]))
        self.assertIsNone(geo.merge_all([((0, 0, 0), 1), None]))
        c, r = geo.merge_finite([((-1, 0, 0), 1), ((1, 0, 0), 1)])
        self.assertAlmostEqual(r, 2)
        self.assertEqual(geo.merge_finite([((0, 0, 0), 5), ((1, 0, 0), 1)]), ((0, 0, 0), 5))


if __name__ == "__main__":
    unittest.main()
