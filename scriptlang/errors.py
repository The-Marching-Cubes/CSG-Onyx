"""Errors raised while turning a script into WGSL.

All of them derive from ScriptError, so callers can catch one type:

    try:
        result = translate(source)
    except ScriptError as error:
        print(error)          # "line 3, col 7: expected ';', got 'eof'"
"""


class ScriptError(Exception):
    """Base class. `line` and `col` are 1-based and may be None."""

    def __init__(self, msg, pos=None, line=None, col=None):
        super().__init__(msg)
        self.msg = msg
        self.pos = pos          # character offset into the source, if known
        self.line = line
        self.col = col

    def __str__(self):
        if self.line is None:
            return self.msg
        if self.col is None:
            return f"line {self.line}: {self.msg}"
        return f"line {self.line}, col {self.col}: {self.msg}"


class LexerError(ScriptError):
    """A character that does not start any token."""

    def __init__(self, msg, pos):
        super().__init__(msg, pos)


class ParseError(ScriptError):
    """Tokens that do not fit the grammar."""

    def __init__(self, msg, pos):
        super().__init__(msg, pos)


class TranslateError(ScriptError):
    """A script that parses but can't be evaluated (types, arguments, units...)."""

    def __init__(self, msg, line=None):
        super().__init__(msg, line=line)
