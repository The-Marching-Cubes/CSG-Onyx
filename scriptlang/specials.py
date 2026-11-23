"""Built-ins that don't fit the tables: transform, apply, sample, normal."""

from .values import Num, Solid, Transform, Vec, compose, type_name
from .wgsl import wgsl_float


def b_transform(t, name, args):
    segs = []
    for i, a in enumerate(args):
        if not isinstance(a, Transform):
            raise t.error(f"transform() argument {i + 1} should be a transform "
                          f"like rotate() or translate(), got a {type_name(a)}")
        for s in a.segments:
            compose(segs, s)
    return Transform(tuple(segs))


def b_apply(t, name, args):
    if len(args) != 2:
        raise t.error(f"apply() takes a transform and a solid, vector or transform, "
                      f"got {len(args)} argument" + ("" if len(args) == 1 else "s"))
    tr, x = args
    if not isinstance(tr, Transform):
        raise t.error(f"apply() first argument should be a transform, got a {type_name(tr)}")
    if isinstance(x, Transform):
        return b_transform(t, name, [x, tr])
    if isinstance(x, Solid):
        return t.apply_solid(tr, x)
    if isinstance(x, Vec):
        return t.apply_vec(tr, x)
    raise t.error(f"apply() second argument should be a solid, vector or transform, "
                  f"got a {type_name(x)}")


def b_sample(t, name, args):
    t.expect_count(name, args, 2)
    s = t.solid(name, args[0], "first argument")
    p = t.check_arg(name, "V", "point", args[1])
    L = wgsl_float(t.u.length)
    return Num(None, f"({s.fn}(({p.expr}) * {L}) / {L})")


def b_normal(t, name, args):
    t.expect_count(name, args, 2)
    s = t.solid(name, args[0], "first argument")
    p = t.check_arg(name, "V", "point", args[1])
    L = t.u.length
    f = s.fn
    return t.new_value(Vec, [
        f"let q = ({p.expr}) * {wgsl_float(L)};",
        f"let h = {wgsl_float(1e-4 * L)};",
        "let k = vec2f(1.0, -1.0);",
        f"return normalize(k.xyy * {f}(q + k.xyy * h) + k.yyx * {f}(q + k.yyx * h)"
        f" + k.yxy * {f}(q + k.yxy * h) + k.xxx * {f}(q + k.xxx * h));",
    ])


SPECIAL = {
    "transform": b_transform,
    "apply": b_apply,
    "sample": b_sample,
    "normal": b_normal,
}
