import math
import unittest

import parser as ps
import translator as tr
import translator_helpers as th
from translator import TranslateError

from . import gpu


def run(src):
    return tr.translate(src)


class ValueTests(unittest.TestCase):
    """Numbers and vectors are worked out in Python, check the math."""

    def eval(self, expr, prefix=""):
        src = prefix + f"\n__x = {expr};"
        t = tr.Translator(src)
        ast, _ = ps.parse_with_positions(src)
        lines = th.add_references(ast)
        values = {}
        for i in range(len(ast)):
            node = lines[i]
            if node[0] == "directive":
                t.directive(node[1:])
                values[i] = None
            else:
                values[i] = t.eval(node[1], values)
        return values[len(ast) - 1]

    def test_arithmetic(self):
        self.assertEqual(self.eval("1 + 2 * 3"), 7.0)
        self.assertEqual(self.eval("2 ^ 3 ^ 2"), 512.0)
        self.assertEqual(self.eval("-2 ^ 2"), -4.0)
        self.assertEqual(self.eval("7 % 3"), 1.0)
        self.assertEqual(self.eval("-1 % 3"), 2.0)   # floor mod like GLSL

    def test_vectors(self):
        self.assertEqual(self.eval("{1, 2, 3} * 2"), (2.0, 4.0, 6.0))
        self.assertEqual(self.eval("{1, 2, 3} + {1, 1, 1}"), (2.0, 3.0, 4.0))
        self.assertEqual(self.eval("-{1, 2, 3}"), (-1.0, -2.0, -3.0))

    def test_variables(self):
        self.assertEqual(self.eval("a * b", "a = 2; b = a + 1;"), 6.0)

    def test_functions(self):
        self.assertAlmostEqual(self.eval("pi()"), math.pi)
        self.assertAlmostEqual(self.eval("sqrt(3) / 2"), math.sqrt(3) / 2)
        self.assertAlmostEqual(self.eval("cbrt(-8)"), -2.0)
        self.assertAlmostEqual(self.eval("log(8, 2)"), 3.0)
        self.assertAlmostEqual(self.eval("log(e())"), 1.0)
        self.assertEqual(self.eval("min(3, 1, 2)"), 1.0)
        self.assertEqual(self.eval("max(4)"), 4.0)
        self.assertEqual(self.eval("round(2.5)"), 3.0)

    def test_trig_uses_angle_unit(self):
        self.assertAlmostEqual(self.eval("sin(pi() / 2)"), 1.0)
        self.assertAlmostEqual(self.eval("sin(90)", "> set unit angle deg;"), 1.0)
        self.assertAlmostEqual(self.eval("atan2(1, 1)", "> set unit angle deg;"), 45.0)


class ErrorTests(unittest.TestCase):
    def error(self, src):
        with self.assertRaises(TranslateError) as ctx:
            run(src)
        return ctx.exception

    def test_line_numbers(self):
        e = self.error("a = sphere(1);\n\nb = cube(1);\nunion(a, 5);")
        self.assertEqual(e.line, 4)
        self.assertTrue(str(e).startswith("line 4: "))

    def test_unknown_function_suggests(self):
        self.assertIn("did you mean sphere()", str(self.error("sphear(1);")))

    def test_unknown_variable(self):
        e = self.error("a = 1;\nsphere(b);")
        self.assertEqual(e.line, 2)
        self.assertIn("'b'", str(e))

    def test_wrong_arg_count(self):
        self.assertIn("takes 1 argument, got 2", str(self.error("sphere(1, 2);")))
        self.assertIn("takes 2 arguments", str(self.error("cylinder(1);")))
        self.assertIn("at least 2", str(self.error("union(sphere(1));")))
        self.assertIn("1 to 2", str(self.error("x = log(1, 2, 3);")))

    def test_wrong_types(self):
        self.assertIn("should be a solid", str(self.error("union(sphere(1), 2);")))
        self.assertIn("should be a vector", str(self.error("translate(1);")))
        self.assertIn("use union", str(self.error("sphere(1) + sphere(2);")))
        self.assertIn("only hold numbers", str(self.error("{sphere(1)};")))
        self.assertIn("should be a transform", str(self.error("transform(sphere(1));")))
        self.assertIn("takes solids", str(self.error("show(1);")))

    def test_bad_sizes(self):
        self.error("sphere(0);")
        self.error("cube(-1);")
        self.error("scale(0);")
        self.error("box({1, 2});")
        self.error("smooth_union(sphere(1), cube(1), -1);")

    def test_math_errors(self):
        self.assertIn("division by zero", str(self.error("x = 1 / 0;")))
        self.error("x = sqrt(-1);")
        self.error("x = (-8) ^ 0.5;")
        self.error("sphere(10 ^ 300 * 10 ^ 300);")

    def test_bad_directives(self):
        self.assertIn("options are", str(self.error("> set unit length furlong;")))
        self.error("> set unit time s;")
        self.error("> make it nice;")

    def test_apply_without_solid(self):
        # the example script at the bottom of parser.py has apply(t2) with no solid
        e = self.error(ps.s0)
        self.assertIn("apply()", str(e))
        self.assertEqual(e.line, ps.s0.count("\n", 0, ps.s0.index("b2 = apply")) + 1)

    def test_parse_errors_pass_through(self):
        with self.assertRaises(ps.ParseError):
            run("sphere(1)")


class VisibilityTests(unittest.TestCase):
    def test_nothing(self):
        r = run("x = 1;")
        self.assertEqual(r.shown, 0)
        self.assertIsNone(r.bounds)

    def test_unused_solids_are_shown(self):
        self.assertEqual(run("a = sphere(1); b = cube(1);").shown, 2)

    def test_used_solids_are_hidden(self):
        self.assertEqual(run("a = sphere(1); b = cube(1); c = union(a, b);").shown, 1)

    def test_show_and_hide(self):
        src = "a = sphere(1); b = cube(1); c = union(a, b);"
        self.assertEqual(run(src + "show(a);").shown, 2)
        self.assertEqual(run(src + "hide(c);").shown, 0)
        self.assertEqual(run(src + "show(a); hide(a);").shown, 1)
        self.assertEqual(run(src + "hide(a); show(a);").shown, 2)

    def test_show_inline(self):
        self.assertEqual(run("show(sphere(1));").shown, 1)

    def test_alias_shown_once(self):
        self.assertEqual(run("a = sphere(1); b = a;").shown, 1)


class BoundsTests(unittest.TestCase):
    def assertBounds(self, src, center, radius):
        c, r = run(src).bounds
        for x, y in zip(c, center):
            self.assertAlmostEqual(x, y)
        self.assertAlmostEqual(r, radius)

    def test_primitives(self):
        self.assertBounds("sphere(2);", (0, 0, 0), 2)
        self.assertBounds("cube(1);", (0, 0, 0), math.sqrt(3))
        self.assertBounds("cylinder(3, 4);", (0, 0, 0), 5)
        self.assertBounds("torus(2, 0.5);", (0, 0, 0), 2.5)

    def test_units(self):
        self.assertBounds("> set unit length mm; sphere(5);", (0, 0, 0), 0.005)
        self.assertBounds("> set unit length in; sphere(1);", (0, 0, 0), 0.0254)

    def test_unit_applies_to_later_lines_only(self):
        self.assertBounds("a = sphere(1); > set unit length cm; b = sphere(1);"
                          "c = apply(translate({100, 0, 0}), b);",
                          (0.005, 0, 0), 1.005)   # 1 m sphere + 1 cm sphere 1 m away

    def test_translate(self):
        self.assertBounds("apply(translate({1, 2, 3}), sphere(1));", (1, 2, 3), 1)

    def test_rotate(self):
        # rotating {1,0,0} by 90 degrees about Z lands on {0,1,0}
        self.assertBounds("> set unit angle deg;"
                          "apply(rotate({0, 0, 90}), apply(translate({1, 0, 0}), sphere(1)));",
                          (0, 1, 0), 1)

    def test_transform_order(self):
        # translate then rotate vs rotate then translate
        self.assertBounds("> set unit angle deg;"
                          "apply(transform(translate({1, 0, 0}), rotate({0, 0, 90})), sphere(1));",
                          (0, 1, 0), 1)
        self.assertBounds("> set unit angle deg;"
                          "apply(transform(rotate({0, 0, 90}), translate({1, 0, 0})), sphere(1));",
                          (1, 0, 0), 1)

    def test_scale(self):
        self.assertBounds("apply(scale({1, 1, 3}), sphere(1));", (0, 0, 0), 3)
        self.assertBounds("apply(transform(translate({1, 0, 0}), scale(2)), sphere(1));",
                          (2, 0, 0), 2)

    def test_booleans(self):
        self.assertBounds("subtract(sphere(2), sphere(1));", (0, 0, 0), 2)
        self.assertBounds("intersect(sphere(2), sphere(1));", (0, 0, 0), 1)
        self.assertBounds("union(apply(translate({-1, 0, 0}), sphere(1)),"
                          "      apply(translate({1, 0, 0}), sphere(1)));", (0, 0, 0), 2)
        self.assertBounds("expand(sphere(1), 0.5);", (0, 0, 0), 1.5)

    def test_invert_has_no_bounds(self):
        self.assertIsNone(run("invert(sphere(1));").bounds)


class MatrixTests(unittest.TestCase):
    def test_inverse(self):
        m = tr.mat_mul(tr.rotation(0.3, -1.2, 2.0), ((2, 0, 0), (0, 3, 0), (0, 0, 0.5)))
        ident = tr.mat_mul(m, tr.mat_inverse(m))
        for i in range(3):
            for j in range(3):
                self.assertAlmostEqual(ident[i][j], 1.0 if i == j else 0.0)

    def test_wgsl_float(self):
        self.assertEqual(tr.wgsl_float(1.0), "1.0")
        self.assertEqual(tr.wgsl_float(3), "3.0")
        self.assertEqual(tr.wgsl_float(1e-05), "1e-05")
        with self.assertRaises(ValueError):
            tr.wgsl_float(float("inf"))


SCRIPTS = {
    "primitives": "sphere(1); cube(1); box({1, 2, 3}); cylinder(1, 2); torus(2, 0.5);",
    "booleans": """
        a = sphere(1.2); b = cube(1);
        union(a, b, sphere(2)); intersect(a, b); subtract(a, b, cube(0.5));
        smooth_union(a, b, 0.2); smooth_intersect(a, b, 0.2); smooth_subtract(a, b, 0.2);
        invert(a); expand(b, 0.1); expand(b, -0.1);
    """,
    "transforms": """
        > set unit angle deg;
        t = transform(rotate({45, 10, 0}), scale({1, 2, 0.5}), translate({1, -1, 2}));
        apply(t, cube(1)); apply(scale(-1), sphere(1));
    """,
    "units": "> set unit length mm; > set unit angle deg; apply(rotate({0, 90, 0}), cylinder(5, 20));",
    "empty": "",
    "numbers only": "x = 5;",
    "tiny numbers": "> set unit length mil; sphere(0.001);",
    "deep nesting": "a = sphere(1);" + "".join(
        f"a = smooth_union(a, apply(translate({{{i}, 0, 0}}), sphere(1)), 0.3);" for i in range(20)),
}


@unittest.skipIf(gpu.device() is None, "no GPU adapter")
class WgslTests(unittest.TestCase):
    """The output has to compile as a full viewport shader."""

    def test_scripts_compile(self):
        from viewport.shaders import build_shader
        for name, src in SCRIPTS.items():
            with self.subTest(name=name):
                gpu.compile_wgsl(build_shader(run(src).wgsl))

    def test_deep_nesting_doesnt_blow_up(self):
        # each solid is its own function so reuse doesn't duplicate code
        wgsl = run(SCRIPTS["deep nesting"]).wgsl
        self.assertLess(len(wgsl), 20000)


if __name__ == "__main__":
    unittest.main()
