"""Transforms: affine ones fold to a matrix, warps become WGSL."""

import math

from ..geometry import (IDENTITY, ZERO, axial_bounds, isometry_bounds, mat_vec, merge_all,
                        reflection, rotation)
from ..specs import TransformOp


def _mirror_bounds(b, v, u):
    if b is None:
        return None
    if v[0] is None:
        return isometry_bounds(b)
    return merge_all([b, (mat_vec(reflection(v[0]), b[0]), b[1])])


def _twist_fwd(v, u, p):
    a = v[0] * u.angle / u.length * p[2]
    c, s = math.cos(a), math.sin(a)
    return (c * p[0] - s * p[1], s * p[0] + c * p[1], p[2])


TRANSFORMS = {
    # -- affine: folded to one matrix when the arguments are known --
    "translate": TransformOp((("V", "offset"),),
        inv="q = q - ${in_0} * ${unit_length};",
        fwd="v = v + ${in_0} * ${unit_length};",
        affine=lambda v, u: (IDENTITY, tuple(x * u.length for x in v[0]), 1.0, 1.0)),

    "rotate": TransformOp((("V", "angles"),),
        inv="q = transpose(onyx_rot_xyz(${in_0} * ${unit_angle})) * q;",
        fwd="v = onyx_rot_xyz(${in_0} * ${unit_angle}) * v;",
        affine=lambda v, u: (rotation(*(x * u.angle for x in v[0])), ZERO, 1.0, 1.0),
        bounds=isometry_bounds,
        needs=("rot_xyz",)),

    "scale": TransformOp((("VN!0", "factor"),),
        inv="q = q / ${in_0};",
        post="d = d * onyx_min_abs3(${in_0});",
        fwd="v = v * ${in_0};",
        affine=lambda v, u: (tuple(tuple(v[0][i] if i == j else 0.0 for j in range(3))
                                   for i in range(3)), ZERO,
                             min(abs(x) for x in v[0]), max(abs(x) for x in v[0])),
        needs=("min_abs3",)),

    "reflect": TransformOp((("Vn", "normal"),),
        inv="let ${s}n = normalize(${in_0});\nq = q - 2.0 * dot(q, ${s}n) * ${s}n;",
        fwd="let ${s}n = normalize(${in_0});\nv = v - 2.0 * dot(v, ${s}n) * ${s}n;",
        affine=lambda v, u: (reflection(v[0]), ZERO, 1.0, 1.0),
        bounds=isometry_bounds),

    # -- warps --
    "twist": TransformOp((("N", "rate"),),           # angle per length, about Z
        inv="\n".join([
            "let ${s}k = ${in_0} * ${unit_angle} / ${unit_length};",
            "let ${s}a = ${s}k * q.z;",
            "let ${s}c = cos(${s}a);",
            "let ${s}n = sin(${s}a);",
            "q = vec3f(${s}c * q.x + ${s}n * q.y, -${s}n * q.x + ${s}c * q.y, q.z);",
            "let ${s}r = length(q.xy);"]),
        post="\n".join([                              # safe step: s * L(r + s) <= |d|
            "let ${s}b = 1.0 + abs(${s}k) * ${s}r;",
            "d = sign(d) * 2.0 * abs(d) / (${s}b + sqrt(${s}b * ${s}b + 4.0 * abs(${s}k) * abs(d)));"]),
        fwd="\n".join([
            "let ${s}a = ${in_0} * ${unit_angle} / ${unit_length} * v.z;",
            "let ${s}c = cos(${s}a);",
            "let ${s}n = sin(${s}a);",
            "v = vec3f(${s}c * v.x - ${s}n * v.y, ${s}n * v.x + ${s}c * v.y, v.z);"]),
        py_fwd=_twist_fwd,
        bounds=axial_bounds),

    "mirror": TransformOp((("Vn", "normal"),),       # keep the +normal side, copy it over
        inv="let ${s}n = normalize(${in_0});\nq = q - 2.0 * min(dot(q, ${s}n), 0.0) * ${s}n;",
        bounds=_mirror_bounds),

    "repeat": TransformOp((("V+", "period"),),
        inv="let ${s}c = ${in_0} * ${unit_length};\nq = q - ${s}c * round(q / ${s}c);"),

    "revolve_full": TransformOp((),                  # child's XZ profile (x >= 0) about Z
        inv="q = vec3f(length(q.xy), 0.0, q.z);",
        bounds=axial_bounds),

    "extrude_infinite": TransformOp((),              # child's z = 0 slice, along Z forever
        inv="q = vec3f(q.xy, 0.0);"),
}
