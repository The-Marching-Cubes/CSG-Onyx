"""Syntax highlighting, driven by the tokenizer's own token table."""

import re

from PySide6.QtGui import QColor, QFont, QSyntaxHighlighter, QTextCharFormat

from scriptlang import BUILTINS
from scriptlang import tokenizer


def make_format(color, italic=False, bold=False):
    fmt = QTextCharFormat()
    fmt.setForeground(QColor(color))
    fmt.setFontItalic(italic)
    if bold:
        fmt.setFontWeight(QFont.Weight.Bold)
    return fmt


class ScriptHighlighter(QSyntaxHighlighter):
    IN_BLOCK_COMMENT = 1
    BLOCK_COMMENT = "_block comment"

    def __init__(self, document):
        super().__init__(document)
        tokens = tokenizer.tokens
        self.names = [name for name, _ in tokens]
        self.master = re.compile("|".join(
            f"(?P<t{i}>{pattern})" for i, (_, pattern) in enumerate(tokens)))

        self.commands = set(BUILTINS)          # includes show / hide

        f_comment = make_format("#7F848E", italic=True)
        f_operator = make_format("#CCCCCC")
        self.formats = {
            "_block comment": f_comment,
            "_line comment": f_comment,
            "number": make_format("#B5CEA8"),
            "id": make_format("#9CDCFE"),
            ">": make_format("#C678DD", bold=True),        # directives
            **{op: f_operator for op in ["+", "-", "*", "/", "^", "%", "=", ";", ",", "<"]},
            **{p: make_format("#FFD700") for p in ["(", ")"]},
            **{b: make_format("#36BD9B") for b in ["{", "}"]},
        }
        self.command_format = make_format("#4FC1FF", bold=True)
        self.error_format = make_format("#FF5555", bold=True)

    def format_for(self, name, lexeme):
        if name == "id" and lexeme in self.commands:
            return self.command_format
        return self.formats.get(name)

    def highlightBlock(self, text):
        self.setCurrentBlockState(0)
        pos = 0

        # Continue a block comment from the previous line
        if self.previousBlockState() == self.IN_BLOCK_COMMENT:
            comment_fmt = self.formats[self.BLOCK_COMMENT]
            end = text.find("<#")
            if end == -1:
                self.setFormat(0, len(text), comment_fmt)
                self.setCurrentBlockState(self.IN_BLOCK_COMMENT)
                return
            pos = end + 2
            self.setFormat(0, pos, comment_fmt)

        while pos < len(text):
            m = self.master.match(text, pos)
            if m is None or m.end() == pos:
                self.setFormat(pos, 1, self.error_format)     # no token matches here
                pos += 1
                continue

            name = self.names[int(m.lastgroup[1:])]
            lexeme = m.group()
            fmt = self.format_for(name, lexeme)
            if fmt is not None:
                self.setFormat(pos, len(lexeme), fmt)
            if name == self.BLOCK_COMMENT and not lexeme.endswith("<#"):
                self.setCurrentBlockState(self.IN_BLOCK_COMMENT)
            pos = m.end()
