"""CSG:Onyx script language: text -> WGSL signed distance function.

    from scriptlang import translate, ScriptError
    result = translate("> set unit length mm; sphere(5);")
    result.wgsl   # defines fn map(p: vec3f) -> f32, in meters
"""

from .errors import LexerError, ParseError, ScriptError, TranslateError
from .translator import BUILTINS, Translator, translate
from .values import Result

__all__ = ["translate", "Translator", "Result", "BUILTINS",
           "ScriptError", "LexerError", "ParseError", "TranslateError"]
