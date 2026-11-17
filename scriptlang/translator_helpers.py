import parser
import math
from string import Template

def substitute(string:str,args:list,units:dict):
    t = Template(string)

    arg_replacements = {f"in_{i}":value for i,value in enumerate(args)}
    unit_replacements = {f"unit_{dim}" : unitconversions[dim][unit] for dim, unit in units.items()}

    return t.substitute({**arg_replacements,**unit_replacements}) 

# Default
# length:   meter
# angle:    radian
unitconversions = {
    "length":
    {
        # Metric
        "km":   1000,
        "m":    1,
        "cm":   0.01,
        "mm":   0.001,

        # US
        "in":   0.0254,
        "ft":   0.3048,
        "yd":   0.9144,
        "mi":   1609.344,
        "mil":  1/39370.1,

        "ly":   9460730472580800,
        "lns":  0.299792458,
    },
    "angle":
    {
        "rad":      1,
        "mrad":     0.001,
        "urad":     0.000001,

        "deg":      math.pi/180,
        "arcmin":   math.pi/180/60,
        "arcsec":   math.pi/180/60/60,

    },
    
    
}

# Inlinable [Dist,*Args → Dist]
d_basic = {
    "union"             : ((("D","D"),"D"),
                       "min(${in_0},${in_1})"),

    "intersect"         : ((("D","D"),"D"),
                       "max(${in_0},${in_1})"),

    "subtract"          : ((("D","D"),"D"),
                       "max(${in_0},-(${in_1}))"),

    "smooth_union"      : ((("D","D","F"),"D"),
                       "select(.5*((${in_0})+(${in_1})-2.*(${in_2})+sqrt(max(2.*(${in_2})*(${in_2})-((${in_0})-(${in_1}))*((${in_0})-(${in_1})),0.))),min(${in_0},${in_1}),abs((${in_0})-(${in_1}))>=(${in_2}))"),

    "smooth_intersect"  : ((("D","D","F"),"D"),
                       "select(.5*((${in_0})+(${in_1})+2.*(${in_2})-sqrt(max(2.*(${in_2})*(${in_2})-((${in_0})-(${in_1}))*((${in_0})-(${in_1})),0.))),max(${in_0},${in_1}),abs((${in_0})-(${in_1}))>=(${in_2}))"),

    "invert"            : ((("D",),"D"),
                       "(-${in_0})"),

    "expand"            : ((("D","F"),"D"),
                       "((${in_0})+(${in_1}))"),

    
}

# Floating-point Binops [F,F → F]
f_binops = {
    "+"     : ((("F","F"),"F"),
               "((${in_0})+(${in_1}))"),

    "-"     : ((("F","F"),"F"),
               "((${in_0})-(${in_1}))"),

    "*"     : ((("F","F"),"F"),
               "((${in_0})*(${in_1}))"),

    "/"     : ((("F","F"),"F"),
               "((${in_0})/(${in_1}))"),

    "%"     : ((("F","F"),"F"),
               "((${in_0})-(${in_1})*floor((${in_0})/(${in_1})))"),

    "^"     : ((("F","F"),"F"),
               "pow(${in_0},${in_1})"),
}

# Floating-point [F → F]
f_unops = {
    "+"     : ((("F",),"F"),
               "(${in_0})"),

    "-"     : ((("F",),"F"),
               "(-(${in_0}))"),

}

f_funcs = {
    "pi"    : (((),"F"),
                "(3.1415926535)"),
    "e"     : (((),"F"),
                "(2.7182818285)"),
    "phi"   : (((),"F"),
                "(1.6180339887)"),
    "rho"   : (((),"F"),
                "(1.3247179572)"),

    "abs"   : ((("F",),"F"),
                "abs(${in_0})"),
    "sign"  : ((("F",),"F"),
                "sign(${in_0})"),
    "sqrt"  : ((("F",),"F"),
                "sqrt(${in_0})"),
    "cbrt"  : ((("F",),"F"),
                "(sign(${in_0})*pow(abs(${in_0}),1./3.))"),
    "log2"  : ((("F",),"F"),
                "log2(${in_0})"),
    "log"   : ((("F","F"),"F"),
                "(log(${in_0})/log(${in_1}))"),
    
}

# Conversion to SSA

def update_references(node:tuple,context:dict):
    match node[0]:
        case "num":
            return node
        case "vec":
            return ("vec",[update_references(n,context) for n in node[1]])
        case "var":
            return ("var",context[node[1]])
        case "expr":
            return ("expr",update_references(node[1],context))
        case "bin":
            return ("bin",node[1],update_references(node[2],context),update_references(node[3],context))
        case "un":
            return ("un",node[1],update_references(node[2],context))
        case "call":
            return ("call",node[1],[update_references(n,context) for n in node[2]])
        case "assign":
            raise Exception()
        case _:
            pass

class UndefinedVariable(Exception):
    def __init__(self, name, line_index):
        super().__init__(f"unknown variable {name!r}")
        self.name = name
        self.line_index = line_index

def add_references(ast:list):
    ast_out = {}

    context = {}
    for i,line in enumerate(ast):
        try:
            match line[0]:
                case "directive":
                    ast_out[i]=line
                case "assign":
                    ast_out[i] = ("expr",update_references(line[2],context))
                    context[line[1]] = i
                case _:
                    ast_out[i] = update_references(line,context)
        except KeyError as missing:
            raise UndefinedVariable(missing.args[0], i) from None
    return ast_out
