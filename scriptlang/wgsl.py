"""Small WGSL code-generation helpers and shared helper functions (blocks)."""

import math
from string import Template

from .units import unitconversions

__all__ = ["wgsl_float", "wgsl_vec", "wgsl_mat", "substitute", "BLOCKS", "block"]


def wgsl_float(x) -> str:
    x = float(x)
    if not math.isfinite(x) or abs(x) > 3.0e38:
        raise ValueError(f"number out of range: {x}")
    s = repr(x)
    return s if ("." in s or "e" in s) else s + ".0"


def wgsl_vec(v) -> str:
    return "vec3f(" + ", ".join(wgsl_float(x) for x in v) + ")"


def wgsl_mat(m) -> str:
    # WGSL matrices are built column by column
    return "mat3x3f(" + ", ".join(wgsl_float(m[r][c]) for c in range(3) for r in range(3)) + ")"


def substitute(string: str, args: list, units: dict, **extra) -> str:
    """Fill ${in_k}, ${unit_length}, ${unit_angle} and any extra names."""
    t = Template(string)
    arg_replacements = {f"in_{i}": value for i, value in enumerate(args)}
    unit_replacements = {f"unit_{dim}": wgsl_float(unitconversions[dim][unit])
                         for dim, unit in units.items()}
    return t.substitute({**arg_replacements, **unit_replacements, **extra})


# ---- helper functions emitted once, when an operation needs them ----------

BLOCKS = {
"rot_xyz": """fn onyx_rot_xyz(a: vec3f) -> mat3x3f {     // radians; X, then Y, then Z
    let c = cos(a);
    let s = sin(a);
    let rx = mat3x3f(1.0, 0.0, 0.0,   0.0, c.x, s.x,   0.0, -s.x, c.x);
    let ry = mat3x3f(c.y, 0.0, -s.y,  0.0, 1.0, 0.0,   s.y, 0.0, c.y);
    let rz = mat3x3f(c.z, s.z, 0.0,  -s.z, c.z, 0.0,   0.0, 0.0, 1.0);
    return rz * ry * rx;
}
""",
"min_abs3": """fn onyx_min_abs3(s: vec3f) -> f32 {
    let a = abs(s);
    return min(a.x, min(a.y, a.z));
}
""",
}


def smax_block(n: int) -> str:
    """Port of the variadic spherical smooth max. Values are shifted by the
    maximum so that s2/k - mu^2 does not lose f32 precision far from the origin."""
    return f"""fn onyx_smax_{n}(xs: array<f32, {n}>, j: f32) -> f32 {{
    var x = xs;
    for (var i = 1u; i < {n}u; i++) {{          // insertion sort, descending
        let v = x[i];
        var k = i;
        while (k > 0u && x[k - 1u] < v) {{
            x[k] = x[k - 1u];
            k--;
        }}
        x[k] = v;
    }}
    let top = x[0];
    if (j <= 0.0) {{ return top; }}
    var s1 = 0.0;
    var s2 = 0.0;
    var lam = -j;
    for (var k = 1u; k <= {n}u; k++) {{
        let v = x[k - 1u] - top;
        s1 += v;
        s2 += v * v;
        let fk = f32(k);
        let mu = s1 / fk;
        let disc = j * j / fk - max(s2 / fk - mu * mu, 0.0);
        if (disc < 0.0) {{ break; }}
        lam = mu - sqrt(disc);
        if (k == {n}u || x[k] - top <= lam) {{ break; }}
    }}
    return top + lam + j;
}}
"""


def block(name: str) -> str:
    if name.startswith("smax_"):
        return smax_block(int(name[5:]))
    return BLOCKS[name]
