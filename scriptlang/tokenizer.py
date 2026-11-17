import regex as re

tokens = [
    # Ignore whitespace and comments
    ("_ws",r"[ \t\r\n]+")
    ,("_block comment",r"#>(?:(?!<#)[\s\S])*(<#|\Z)")
    ,("_line comment",r"#[^\r\n]*")

    # Grouping
    ,("(",r"\(")
    ,(")",r"\)")
    ,("[",r"\[")
    ,("]",r"\]")
    ,("{",r"\{")
    ,("}",r"\}")
    ,("<",r"<")
    ,(">",r">")
    ,(",",r",")

    # Operations
    ,("+",r"\+")
    ,("-",r"-")
    ,("*",r"\*")
    ,("/",r"/")
    ,("^",r"\^")
    ,("%",r"%")
    ,("=",r"=")
    ,(";",r"[;]+")

    # Objects
    ,("id",r"[a-zA-Z_][a-zA-Z_0-9]*")
    ,("number",r"(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")
]

def getlinecol(s:str,p):
    line = s.count("\n",0,p)+1
    l_nl = s.rfind("\n",0,p)
    col = p-l_nl
    return (line,col)

class LexerError(Exception):
    def __init__(self, msg, pos):
        super().__init__(msg, pos)
        self.msg = msg
        self.pos = pos
        self.line = None
        self.col = None

    def __str__(self):
        if self.line is None:
            return self.msg
        return f"line {self.line}, col {self.col}: {self.msg}"

def tokenize(s:str):
    p = 0
    while (len(s)-p > 0):
        for name,expr in tokens:
            k = re.match("^"+expr,s[p:])
            if k is not None:
                if name[0] != "_":
                    yield (name,p,s[p:p+k.end()])
                p += k.end()
                break
        else:
            # No token found at position.
            raise LexerError(f"unexpected character {s[p]!r}", p)





if __name__ == "__main__":

    # token soup
    s0 = """
    test
    5.123
    .6
    # comment
    #>
        Block Comment
    <#
    1 + 1
    1 * 1 
    (1,3)
    [var,five]
    """

    for token in tokenize(s0):
        pass
    print("S0 Passed")

    s1 = """
    .
    """
    try:
        for token in tokenize(s1):
            pass
    except LexerError as a:
        print("S1 Passed")





