import regex as re

tokens = [
    # Grouping
    ("(",r"\(")
    ,(")",r"\)")
    ,("[",r"\[")
    ,("]",r"\]")
    ,(",",r",")

    # Operations
    ,("+",r"\+")
    ,("-",r"-")
    ,("*",r"\*")
    ,("/",r"/")
    ,("^",r"\^")
    ,("=",r"=")
    ,("line",r"[\n]+")

    # Objects
    ,("id",r"[a-zA-Z_][a-zA-Z_0-9]*")
    ,("number",r"([0-9]*(\.[0-9]+))|([0-9])")

    # Ignore whitespace and comments
    ,("_ws",r"[ \t]+")
    ,("_line comment",r"(#[^>])[^\r\n]*(\n|$)")
    ,("_block comment",r"#>[^(<#)]*<#")
]

def tokenize(s:str):
    p = 0

    while (len(s)-p > 0):
        for name,expr in tokens:
            k = re.match("^"+expr,s[p:])
            if k is not None:
                if name[0] != "_":
                    yield (name,s[p:p+k.end()])
                p += k.end()
                break
        else:
            # No token found at position.
            raise ValueError(p)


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
        print(token)




