import unittest

from scriptlang import parser as ps
from scriptlang import tokenizer as tk
from scriptlang.errors import ScriptError


def num(x):
    return ("num", float(x))


def var(x):
    return ("var", x)


class ParserTests(unittest.TestCase):
    def expr(self, src):
        """Parse a single expression statement and return the expression."""
        (stmt,) = ps.parse(src + ";")
        self.assertEqual(stmt[0], "expr")
        return stmt[1]

    def test_empty_program(self):
        self.assertEqual(ps.parse(""), [])
        self.assertEqual(ps.parse("# just a comment\n"), [])

    def test_assignment(self):
        self.assertEqual(ps.parse("a = 1;"), [("assign", "a", num(1))])

    def test_expression_statement(self):
        self.assertEqual(ps.parse("cube(1);"),
                         [("expr", ("call", "cube", [num(1)]))])

    def test_multiple_statements_on_one_line(self):
        self.assertEqual(len(ps.parse("a = 1; b = 2; a;")), 3)

    def test_precedence(self):
        self.assertEqual(self.expr("1 + 2 * 3"),
                         ("bin", "+", num(1), ("bin", "*", num(2), num(3))))
        self.assertEqual(self.expr("(1 + 2) * 3"),
                         ("bin", "*", ("bin", "+", num(1), num(2)), num(3)))

    def test_left_associative(self):
        self.assertEqual(self.expr("8 - 4 - 2"),
                         ("bin", "-", ("bin", "-", num(8), num(4)), num(2)))
        self.assertEqual(self.expr("8 / 4 / 2"),
                         ("bin", "/", ("bin", "/", num(8), num(4)), num(2)))

    def test_modulo(self):
        self.assertEqual(self.expr("7 % 3"), ("bin", "%", num(7), num(3)))

    def test_power_right_associative(self):
        self.assertEqual(self.expr("2 ^ 3 ^ 2"),
                         ("bin", "^", num(2), ("bin", "^", num(3), num(2))))

    def test_power_binds_tighter_than_unary_minus(self):
        self.assertEqual(self.expr("-2 ^ 2"),
                         ("un", "-", ("bin", "^", num(2), num(2))))

    def test_unary(self):
        self.assertEqual(self.expr("--x"), ("un", "-", ("un", "-", var("x"))))
        self.assertEqual(self.expr("+x"), ("un", "+", var("x")))

    def test_calls(self):
        self.assertEqual(self.expr("pi()"), ("call", "pi", []))
        self.assertEqual(self.expr("f(a, 1 + 2)"),
                         ("call", "f", [var("a"), ("bin", "+", num(1), num(2))]))
        self.assertEqual(self.expr("f(g(x))"),
                         ("call", "f", [("call", "g", [var("x")])]))

    def test_vectors(self):
        self.assertEqual(self.expr("{1, 2, 3}"), ("vec", [num(1), num(2), num(3)]))
        self.assertEqual(self.expr("{}"), ("vec", []))
        self.assertEqual(self.expr("{x, -1, {2}}"),
                         ("vec", [var("x"), ("un", "-", num(1)), ("vec", [num(2)])]))

    def test_directive(self):
        self.assertEqual(ps.parse("> set unit length cm;"),
                         [("directive", "set", "unit", "length", "cm")])

    def test_example_script_parses(self):
        ast = ps.parse(ps.EXAMPLE_SCRIPT)
        self.assertGreater(len(ast), 10)

    def test_positions(self):
        src = "a = 1;\n  b = 2;"
        ast, positions = ps.parse_with_positions(src)
        self.assertEqual(len(ast), 2)
        self.assertEqual(positions, [0, 9])


class ParserErrorTests(unittest.TestCase):
    def error(self, src):
        with self.assertRaises((ps.ParseError, tk.LexerError)) as ctx:
            ps.parse(src)
        return ctx.exception

    def test_missing_semicolon(self):
        e = self.error("a = 1")
        self.assertIn("';'", str(e))

    def test_missing_semicolon_reports_line(self):
        e = self.error("a = 1;\nb = 2;\nc = (3 + ;\n")
        self.assertEqual(e.line, 3)
        self.assertTrue(str(e).startswith("line 3, col "))

    def test_unclosed_paren(self):
        self.error("f(1, 2;")

    def test_unclosed_vector(self):
        self.error("{1, 2;")

    def test_trailing_comma(self):
        self.error("f(1,);")

    def test_dangling_operator(self):
        self.error("1 + ;")

    def test_unterminated_directive(self):
        e = self.error("> set unit length cm")
        self.assertIn("unterminated directive", str(e))

    def test_lexer_errors_get_line_numbers(self):
        e = self.error("a = 1;\nb = @;")
        self.assertIsInstance(e, tk.LexerError)
        self.assertEqual((e.line, e.col), (2, 5))

    def test_assign_to_non_name(self):
        self.error("1 = 2;")

    def test_errors_share_a_base_class(self):
        self.assertIsInstance(self.error("a = 1"), ScriptError)
        self.assertIsInstance(self.error("a = @;"), ScriptError)

    def test_error_message_has_column(self):
        self.assertEqual(str(self.error("a = 1")), "line 1, col 6: expected ';', got 'eof'")


if __name__ == "__main__":
    unittest.main()
