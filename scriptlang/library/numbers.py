"""Arithmetic operators and number/vector functions."""

import math

from ..specs import NumFunc

ARITH = {
    "+": (lambda a, b: a + b, "((${in_0})+(${in_1}))"),
    "-": (lambda a, b: a - b, "((${in_0})-(${in_1}))"),
    "*": (lambda a, b: a * b, "((${in_0})*(${in_1}))"),
    "/": (lambda a, b: a / b, "((${in_0})/(${in_1}))"),
    "%": (lambda a, b: a - b * math.floor(a / b),
          "((${in_0})-(${in_1})*floor((${in_0})/(${in_1})))"),
    "^": (math.pow, "pow(${in_0},${in_1})"),
}


def nf(sig, ret, py, wgsl, fold=False):
    return NumFunc(tuple(sig), ret, py, wgsl, fold)


N, V = "N", "V"

NUMBER_FUNCS = {
    "pi":    [nf((), N, lambda u: math.pi, "3.141592653589793")],
    "e":     [nf((), N, lambda u: math.e, "2.718281828459045")],
    "phi":   [nf((), N, lambda u: (1 + math.sqrt(5)) / 2, "1.618033988749895")],
    "rho":   [nf((), N, lambda u: 1.324717957244746, "1.324717957244746")],

    "abs":   [nf((N,), N, lambda u, x: abs(x), "abs(${in_0})")],
    "sign":  [nf((N,), N, lambda u, x: float((x > 0) - (x < 0)), "sign(${in_0})")],
    "sqrt":  [nf((N,), N, lambda u, x: math.sqrt(x), "sqrt(${in_0})")],
    "cbrt":  [nf((N,), N, lambda u, x: math.copysign(abs(x) ** (1 / 3), x),
                 "(sign(${in_0})*pow(abs(${in_0}),1.0/3.0))")],
    "exp":   [nf((N,), N, lambda u, x: math.exp(x), "exp(${in_0})")],
    "log":   [nf((N,), N, lambda u, x: math.log(x), "log(${in_0})"),
              nf((N, N), N, lambda u, x, b: math.log(x, b), "(log(${in_0})/log(${in_1}))")],
    "log2":  [nf((N,), N, lambda u, x: math.log2(x), "log2(${in_0})")],
    "floor": [nf((N,), N, lambda u, x: float(math.floor(x)), "floor(${in_0})")],
    "ceil":  [nf((N,), N, lambda u, x: float(math.ceil(x)), "ceil(${in_0})")],
    "round": [nf((N,), N, lambda u, x: float(math.floor(x + 0.5)), "floor((${in_0})+0.5)")],
    "min":   [nf((N, "N*"), N, lambda u, *xs: min(xs), "min(${in_0},${in_1})", fold=True)],
    "max":   [nf((N, "N*"), N, lambda u, *xs: max(xs), "max(${in_0},${in_1})", fold=True)],
    "pow":   [nf((N, N), N, lambda u, a, b: math.pow(a, b), "pow(${in_0},${in_1})")],

    "sin":   [nf((N,), N, lambda u, x: math.sin(x * u.angle), "sin((${in_0})*${unit_angle})")],
    "cos":   [nf((N,), N, lambda u, x: math.cos(x * u.angle), "cos((${in_0})*${unit_angle})")],
    "tan":   [nf((N,), N, lambda u, x: math.tan(x * u.angle), "tan((${in_0})*${unit_angle})")],
    "asin":  [nf((N,), N, lambda u, x: math.asin(x) / u.angle, "(asin(${in_0})/${unit_angle})")],
    "acos":  [nf((N,), N, lambda u, x: math.acos(x) / u.angle, "(acos(${in_0})/${unit_angle})")],
    "atan":  [nf((N,), N, lambda u, x: math.atan(x) / u.angle, "(atan(${in_0})/${unit_angle})")],
    "atan2": [nf((N, N), N, lambda u, y, x: math.atan2(y, x) / u.angle,
                 "(atan2(${in_0},${in_1})/${unit_angle})")],

    "length":    [nf((V,), N, lambda u, v: math.hypot(*v), "length(${in_0})")],
    "distance":  [nf((V, V), N, lambda u, a, b: math.dist(a, b), "distance(${in_0},${in_1})")],
    "dot":       [nf((V, V), N, lambda u, a, b: sum(x * y for x, y in zip(a, b)),
                     "dot(${in_0},${in_1})")],
    "cross":     [nf((V, V), V, lambda u, a, b: (a[1] * b[2] - a[2] * b[1],
                                                 a[2] * b[0] - a[0] * b[2],
                                                 a[0] * b[1] - a[1] * b[0]),
                     "cross(${in_0},${in_1})")],
    "normalize": [nf((V,), V, lambda u, v: tuple(x / math.hypot(*v) for x in v),
                     "normalize(${in_0})")],
    "x":         [nf((V,), N, lambda u, v: v[0], "(${in_0}).x")],
    "y":         [nf((V,), N, lambda u, v: v[1], "(${in_0}).y")],
    "z":         [nf((V,), N, lambda u, v: v[2], "(${in_0}).z")],
}
