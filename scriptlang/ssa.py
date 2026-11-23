"""Rewrites variable names into references to the line that last assigned them.

    a = 1;  a = a + 1;  a;
becomes
    {0: ("expr", 1), 1: ("expr", ("bin", "+", ("var", 0), 1)), 2: ("expr", ("var", 1))}
"""

__all__ = ["UndefinedVariable", "add_references", "update_references"]


class UndefinedVariable(Exception):
    def __init__(self, name, line_index):
        super().__init__(f"unknown variable {name!r}")
        self.name = name
        self.line_index = line_index


def update_references(node: tuple, context: dict):
    match node[0]:
        case "num":
            return node
        case "vec":
            return ("vec", [update_references(n, context) for n in node[1]])
        case "var":
            return ("var", context[node[1]])
        case "expr":
            return ("expr", update_references(node[1], context))
        case "bin":
            return ("bin", node[1], update_references(node[2], context),
                    update_references(node[3], context))
        case "un":
            return ("un", node[1], update_references(node[2], context))
        case "call":
            return ("call", node[1], [update_references(n, context) for n in node[2]])
        case "assign":
            raise SyntaxError("assignment inside an expression")
        case _:
            raise ValueError(f"unknown node {node!r}")


def add_references(ast: list) -> dict:
    """Statement index -> statement with ("var", line index) references."""
    ast_out = {}
    context = {}
    for i, line in enumerate(ast):
        try:
            match line[0]:
                case "directive":
                    ast_out[i] = line
                case "assign":
                    ast_out[i] = ("expr", update_references(line[2], context))
                    context[line[1]] = i
                case _:
                    ast_out[i] = update_references(line, context)
        except KeyError as missing:
            raise UndefinedVariable(missing.args[0], i) from None
    return ast_out
