import math
import unittest

import translator_helpers as th
import parser as ps

from . import gpu


class SubstituteTests(unittest.TestCase):
    def test_args(self):
        self.assertEqual(th.substitute("min(${in_0},${in_1})", ["a", "b"], {}),
                         "min(a,b)")

    def test_units(self):
        out = th.substitute("${in_0}*${unit_length}", ["x"], {"length": "cm"})
        self.assertEqual(out, "x*0.01")


class UnitConversionTests(unittest.TestCase):
    def test_lengths_are_relative_to_meters(self):
        lengths = th.unitconversions["length"]
        self.assertEqual(lengths["m"], 1)
        self.assertAlmostEqual(lengths["in"] * 12, lengths["ft"])
        self.assertAlmostEqual(lengths["ft"] * 3, lengths["yd"])
        self.assertAlmostEqual(lengths["mm"] * 1000, 1)

    def test_angles_are_relative_to_radians(self):
        angles = th.unitconversions["angle"]
        self.assertAlmostEqual(angles["deg"] * 180, math.pi)
        self.assertAlmostEqual(angles["arcmin"] * 60, angles["deg"])


ALL_TEMPLATES = {**th.d_basic, **th.f_binops,
                 **{"unary " + k: v for k, v in th.f_unops.items()},
                 **th.f_funcs}


class TemplateTests(unittest.TestCase):
    def test_signatures_are_tuples(self):
        # ("F") is just the string "F", it has to be ("F",)
        for name, ((params, ret), _) in ALL_TEMPLATES.items():
            with self.subTest(name=name):
                self.assertIsInstance(params, tuple)
                self.assertIn(ret, ("D", "F"))

    def test_placeholders_match_arity(self):
        for name, ((params, _), template) in ALL_TEMPLATES.items():
            with self.subTest(name=name):
                args = [f"a{i}" for i in range(len(params))]
                out = th.substitute(template, args, {})
                self.assertNotIn("$", out)

    def test_parens_balanced(self):
        for name, ((params, _), template) in ALL_TEMPLATES.items():
            with self.subTest(name=name):
                self.assertEqual(template.count("("), template.count(")"))

    @unittest.skipIf(gpu.device() is None, "no GPU adapter")
    def test_templates_compile_as_wgsl(self):
        for name, ((params, _), template) in ALL_TEMPLATES.items():
            with self.subTest(name=name):
                args = [f"a{i}" for i in range(len(params))]
                sig = ", ".join(f"{a}: f32" for a in args)
                body = th.substitute(template, args, {})
                gpu.compile_wgsl(f"fn t({sig}) -> f32 {{ return {body}; }}")

    @unittest.skipIf(gpu.device() is None, "no GPU adapter")
    def test_negated_argument_still_compiles(self):
        # subtract used to produce max(a,--b) which WGSL reads as a decrement
        body = th.substitute(th.d_basic["subtract"][1], ["a", "-b"], {})
        gpu.compile_wgsl(f"fn t(a: f32, b: f32) -> f32 {{ return {body}; }}")


class ReferenceTests(unittest.TestCase):
    def test_variables_become_line_references(self):
        ast = ps.parse("a = 1; b = a + 2; a;")
        out = th.add_references(ast)
        self.assertEqual(out[0], ("expr", ("num", 1.0)))
        self.assertEqual(out[1], ("expr", ("bin", "+", ("var", 0), ("num", 2.0))))
        self.assertEqual(out[2], ("expr", ("var", 0)))

    def test_reassignment_points_at_latest(self):
        out = th.add_references(ps.parse("a = 1; a = a + 1; a;"))
        self.assertEqual(out[1], ("expr", ("bin", "+", ("var", 0), ("num", 1.0))))
        self.assertEqual(out[2], ("expr", ("var", 1)))

    def test_directives_pass_through(self):
        out = th.add_references(ps.parse("> set unit length cm;"))
        self.assertEqual(out[0], ("directive", "set", "unit", "length", "cm"))

    def test_undefined_variable(self):
        with self.assertRaises(th.UndefinedVariable) as ctx:
            th.add_references(ps.parse("a = 1;\nb = c;"))
        self.assertEqual(ctx.exception.name, "c")
        self.assertEqual(ctx.exception.line_index, 1)

    def test_use_before_assignment(self):
        with self.assertRaises(th.UndefinedVariable):
            th.add_references(ps.parse("b = a; a = 1;"))


if __name__ == "__main__":
    unittest.main()
