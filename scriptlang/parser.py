"""LL parser for Onyx scripts. Produces a list of statement tuples.

Grammar
-------
    program     = { statement } ;

    statement   = directive
                | assignment
                | expr_stmt ;

    directive   = ">" { token } ";" ;
    assignment  = IDENT "=" expr ";" ;
    expr_stmt   = expr ";" ;

    expr        = additive ;
    additive    = term { ( "+" | "-" ) term } ;
    term        = unary { ( "*" | "/" | "%" ) unary } ;
    unary       = [ "-" | "+" ] power ;
    power       = primary [ "^" unary ] ;      (* right associative *)

    primary     = NUMBER
                | call
                | IDENT
                | vector
                | "(" expr ")" ;

    call        = IDENT "(" [ args ] ")" ;
    args        = expr { "," expr } ;
    vector      = "{" [ args ] "}" ;

Nodes
-----
    ("assign", name, expr)   ("expr", expr)   ("directive", word, ...)
    ("num", float)  ("var", name)  ("vec", [expr])  ("call", name, [expr])
    ("un", op, expr)  ("bin", op, left, right)
"""

from . import tokenizer as tk
from .errors import LexerError, ParseError

__all__ = ["Parser", "parse", "parse_with_positions", "ParseError", "EXAMPLE_SCRIPT"]


class Parser:
    def __init__(self, text):
        self.gen = tk.tokenize(text)
        self.buf = []
        self.end = len(text)
        self.i = 0
        self.positions = []     # start offset of each statement

    # utilities
    def peek(self, k=0):
        j = self.i + k
        while len(self.buf) <= j:
            try:
                self.buf.append(next(self.gen))
            except StopIteration:
                return ("eof", self.end, "")
        return self.buf[j]

    def at(self, name, k=0):
        return self.peek(k)[0] == name

    def eat(self, name):
        t = self.peek()
        if t[0] != name:
            raise ParseError(f"expected {name!r}, got {t[0]!r}", t[1])
        self.i += 1
        return t

    # broadest things
    def program(self):
        out = []
        while not self.at("eof"):
            self.positions.append(self.peek()[1])
            out.append(self.statement())
        return out

    def statement(self):
        if self.at(">"):
            return self.directive()
        if self.at("id") and self.at("=", 1):
            name = self.eat("id")[2]
            self.eat("=")
            e = self.expr()
            self.eat(";")
            return ("assign", name, e)
        e = self.expr()
        self.eat(";")
        return ("expr", e)

    def directive(self):
        self.eat(">")
        parts = []
        while not self.at(";"):
            if self.at("eof"):
                raise ParseError("unterminated directive", self.end)
            parts.append(self.peek()[2])
            self.i += 1
        self.eat(";")
        return ("directive", *parts)

    # expressions
    def expr(self):
        return self.additive()

    def additive(self):
        left = self.term()
        while self.at("+") or self.at("-"):
            op = self.eat(self.peek()[0])[0]
            left = ("bin", op, left, self.term())
        return left

    def term(self):
        left = self.unary()
        while self.at("*") or self.at("/") or self.at("%"):
            op = self.eat(self.peek()[0])[0]
            left = ("bin", op, left, self.unary())
        return left

    def unary(self):
        if self.at("-") or self.at("+"):
            op = self.eat(self.peek()[0])[0]
            return ("un", op, self.unary())
        return self.power()

    def power(self):
        base = self.primary()
        if self.at("^"):
            self.eat("^")
            return ("bin", "^", base, self.unary())   # right associative
        return base

    def primary(self):
        t = self.peek()
        if t[0] == "number":
            self.i += 1
            return ("num", float(t[2]))
        if t[0] == "id":
            if self.at("(", 1):
                self.i += 1
                self.eat("(")
                args = self.args(")")
                self.eat(")")
                return ("call", t[2], args)
            self.i += 1
            return ("var", t[2])
        if t[0] == "{":
            self.eat("{")
            items = self.args("}")
            self.eat("}")
            return ("vec", items)
        if t[0] == "(":
            self.eat("(")
            e = self.expr()
            self.eat(")")
            return e
        raise ParseError(f"unexpected {t[0]!r}", t[1])

    def args(self, closer):
        items = []
        if self.at(closer):
            return items
        items.append(self.expr())
        while self.at(","):
            self.eat(",")
            items.append(self.expr())
        return items


def parse_with_positions(text):
    """Parse a script. Returns (statements, start offset of each statement).

    Lexer and parse errors get .line and .col filled in so they print as
    "line 3, col 7: expected ';', got 'eof'".
    """
    p = Parser(text)
    try:
        return p.program(), p.positions
    except (ParseError, LexerError) as error:
        error.line, error.col = tk.getlinecol(text, error.pos)
        raise


def parse(text):
    return parse_with_positions(text)[0]


# A tour of the syntax. It parses, but does not translate: the apply(t2)
# calls near the end have no solid to move (the tests rely on that).
EXAMPLE_SCRIPT = """
# Example script:

> set unit length cm;   # Sets globals, such as desired units.
> set unit angle deg;

a = cube(1);            # Creates a cube of half size 1, at the origin
b = sphere(1.2);
c = intersect(a,b);     # Boolean intersection
union(a,b);             # This line creates a solid, but doesn't assign it to a variable
show(a);                # Manually includes a in the rendering, as it
                        # would have been culled after c was created

t1 = transform(         # defines a geometric transformation
    rotate({45,0,0}),
    translate({1,1,1})
    );

c2 = apply(t1,c);       # geometric transformation is applied to create a new solid

#>
Block comments still work
<#

# floats and math operations.
x = sqrt(3)/2;
y = pi();
z = y^2;

H = {x,y,z};    # vector format

t2 = transform(
    scale(H)
    );

b2 = apply(t2); c3 = apply(t2);     # Multiple statements on a line

hide(c3);           # Manually ignores c3 solid from rendering
"""


if __name__ == "__main__":
    print(parse(EXAMPLE_SCRIPT))
