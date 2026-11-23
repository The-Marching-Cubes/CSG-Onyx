"""Records that describe a built-in function. The tables live in scriptlang.library.

Argument kinds
    N number   N+ > 0   N0 >= 0   N!0 != 0
    V vector   V+ every axis > 0   Vn not {0,0,0}
    VN vector, or number used on all axes   VN!0 same, no axis 0
    S solid    "*" suffix on the last kind: repeat it 0+ times

Templates
    all          ${in_k}  k-th non-solid argument, user units
                 ${unit_length}, ${unit_angle}
    SolidOp      body of fn solid_N(p: vec3f) -> f32
                 every ${in_k} is first bound as `let iK = ...;`
                 ${f_k}   name of the k-th solid's function, call as ${f_k}(point)
                 Do not name body locals iK or dK.
    TransformOp  inv   statements, world -> local, edit q (vec3f, base units)
                 post  statements, local -> outer distance, edit d (f32)
                 fwd   statements, local -> world, edit v (vec3f, base units);
                       None = not a point map (apply to a vector is an error)
                 ${s}  unique prefix per use; name locals ${s}x.
                       inv and post share scope.
"""

from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class NumFunc:
    sig:  tuple
    ret:  str                       # "N" or "V"
    py:   Callable                  # py(scales, *args) in user units
    wgsl: str
    fold: bool = False              # variadic: apply wgsl pairwise


@dataclass(frozen=True)
class SolidOp:
    sig:    tuple                   # ((kind, label), ...)
    body:   str | Callable          # str, or body(n_solids) -> str
    bounds: Callable | None = None  # bounds(values, solid_bounds, scales); value None = runtime
    needs:  tuple | Callable = ()   # block names, or needs(n_solids) -> tuple
    derive: Callable | None = None  # derive(values, solid_bounds, scales) -> extra template names


@dataclass(frozen=True)
class TransformOp:
    sig:    tuple
    inv:    str
    post:   str = ""
    fwd:    str | None = None
    affine: Callable | None = None  # affine(values, scales) -> (m, t, kmin, kmax), all known
    py_fwd: Callable | None = None  # py_fwd(values, scales, v) -> v, base units
    bounds: Callable | None = None  # bounds(b, values, scales); None result = unbounded
    needs:  tuple = ()
