import unittest

from scriptlang import tokenizer as tk
from scriptlang.errors import ScriptError


def kinds(src):
    return [t[0] for t in tk.tokenize(src)]


def lexemes(src):
    return [t[2] for t in tk.tokenize(src)]


class TokenizerTests(unittest.TestCase):
    def test_empty(self):
        self.assertEqual(kinds(""), [])
        self.assertEqual(kinds("   \n\t  "), [])

    def test_numbers(self):
        self.assertEqual(lexemes("1 5.123 .6 2. 1e3 2.5E-4 7e+2"),
                         ["1", "5.123", ".6", "2.", "1e3", "2.5E-4", "7e+2"])
        self.assertEqual(kinds("1 .5 3e2"), ["number"] * 3)

    def test_identifiers(self):
        self.assertEqual(kinds("a _b c3 smooth_union"), ["id"] * 4)
        # a number directly followed by letters splits into two tokens
        self.assertEqual(kinds("3abc"), ["number", "id"])

    def test_operators_and_grouping(self):
        self.assertEqual(kinds("()[]{}<>,+-*/^%=;"),
                         list("()[]{}<>,+-*/^%=;"))

    def test_repeated_semicolons_are_one_token(self):
        self.assertEqual(lexemes("a;;;"), ["a", ";;;"])

    def test_positions(self):
        toks = list(tk.tokenize("a = 12;"))
        self.assertEqual([t[1] for t in toks], [0, 2, 4, 6])

    def test_line_comment(self):
        self.assertEqual(kinds("a # comment ; ( )\nb"), ["id", "id"])

    def test_block_comment(self):
        self.assertEqual(kinds("a #> one\n two ; <# b"), ["id", "id"])

    def test_unterminated_block_comment_runs_to_end(self):
        self.assertEqual(kinds("a #> never closed\nb c"), ["id"])

    def test_windows_line_endings(self):
        self.assertEqual(kinds("a = 1;\r\nb = 2;\r\n"),
                         ["id", "=", "number", ";", "id", "=", "number", ";"])

    def test_bad_character(self):
        for bad in ["@", "a $ b", "."]:
            with self.subTest(bad=bad):
                with self.assertRaises(tk.LexerError):
                    list(tk.tokenize(bad))

    def test_bad_character_position(self):
        with self.assertRaises(tk.LexerError) as ctx:
            list(tk.tokenize("ab @"))
        self.assertEqual(ctx.exception.pos, 3)
        self.assertIn("'@'", str(ctx.exception))

    def test_lexer_error_is_a_script_error(self):
        with self.assertRaises(ScriptError):
            list(tk.tokenize("#> fine <# @"))

    def test_block_comment_then_code(self):
        self.assertEqual(kinds("#> a\n b <# x #> c <# y"), ["id", "id"])

    def test_long_input_is_linear(self):
        # used to slice the string for every token (quadratic)
        src = "a = 1;\n" * 20000
        self.assertEqual(len(list(tk.tokenize(src))), 80000)

    def test_getlinecol(self):
        s = "ab\ncd\nef"
        self.assertEqual(tk.getlinecol(s, 0), (1, 1))
        self.assertEqual(tk.getlinecol(s, 4), (2, 2))
        self.assertEqual(tk.getlinecol(s, 6), (3, 1))


if __name__ == "__main__":
    unittest.main()
