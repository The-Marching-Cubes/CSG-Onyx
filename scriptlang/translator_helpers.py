from string import Template

def substitute(string:str,args:list):
    t = Template(string)
    return t.substitute({f"in_{i}":value for i,value in enumerate(args)})

# Inlinable [Dist,*Args → Dist]
d_basic = {
    "union"             : ((("D","D"),"D"),
                       "min(${in_0},${in_1})"),

    "intersect"         : ((("D","D"),"D"),
                       "max(${in_0},${in_1})"),

    "subtract"          : ((("D","D"),"D"),
                       "max(${in_0},-${in_1})"),

    "smooth_union"      : ((("D","D","F"),"D"),
                       "(abs((${in_0})-(${in_1}))>=(${in_2})?min(${in_0},${in_1}):.5*((${in_0})+(${in_1})-2.*(${in_2})+sqrt(2.*(${in_2})*(${in_2})-((${in_0})-(${in_1}))*((${in_0})-(${in_1})))))"),

    "smooth_intersect"  : ((("D","D","F"),"D"),
                       "(abs((${in_0})-(${in_1}))>=(${in_2})?max(${in_0},${in_1}):.5*((${in_0})+(${in_1})+2.*(${in_2})-sqrt(2.*(${in_2})*(${in_2})-((${in_0})-(${in_1}))*((${in_0})-(${in_1})))))"),

    "invert"            : ((("D"),"D"),
                       "(-${in_0})"),

    "expand"            : ((("D","F"),"D"),
                       "((${in_0})+(${in_1}))"),

    
}

# Floating-point Binops [F,*F → F]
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
               "((${in_0})^(${in_1}))"),

    "^"     : ((("F","F"),"F"),
               "pow((${in_0}),(${in_1}))"),
}

# Floating-point [F → F]
f_unops = {
    "+"     : ((("F"),"F"),
               "+(${in_0})"),

    "-"     : ((("F"),"F"),
               "-(${in_0})"),

}

