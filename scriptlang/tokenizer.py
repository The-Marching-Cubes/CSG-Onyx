"""Splits script text into (kind, offset, lexeme) tokens."""

import regex as re

from .errors import LexerError

__all__ = ["tokens", "tokenize", "getlinecol", "LexerError"]

# Names that start with "_" are matched but not yielded.
tokens = [
    # Ignore whitespace and comments
    ("_ws", r"[ \t\r\n]+"),
    ("_block comment", r"#>(?:(?!<#)[\s\S])*(<#|\Z)"),
    ("_line comment", r"#[^\r\n]*"),

    # Grouping
    ("(", r"\("),
    (")", r"\)"),
    ("[", r"\["),
    ("]", r"\]"),
    ("{", r"\{"),
    ("}", r"\}"),
    ("<", r"<"),
    (">", r">"),
    (",", r","),

    # Operations
    ("+", r"\+"),
    ("-", r"-"),
    ("*", r"\*"),
    ("/", r"/"),
    ("^", r"\^"),
    ("%", r"%"),
    ("=", r"="),
    (";", r"[;]+"),

    # Objects
    ("id", r"[a-zA-Z_][a-zA-Z_0-9]*"),
    ("number", r"(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?"),
]

_COMPILED = [(name, re.compile(expr)) for name, expr in tokens]


def getlinecol(s: str, p: int):
    """1-based (line, column) of offset p in s."""
    line = s.count("\n", 0, p) + 1
    l_nl = s.rfind("\n", 0, p)
    col = p - l_nl
    return (line, col)


def tokenize(s: str):
    """Yield (kind, offset, lexeme). Raises LexerError on an unknown character."""
    p = 0
    while p < len(s):
        for name, pattern in _COMPILED:
            k = pattern.match(s, p)
            if k is not None and k.end() > p:
                if name[0] != "_":
                    yield (name, p, k.group())
                p = k.end()
                break
        else:
            raise LexerError(f"unexpected character {s[p]!r}", p)
