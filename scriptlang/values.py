"""Values a script line can evaluate to, plus the translation result."""

from dataclasses import dataclass

from . import geometry as geo
from .specs import TransformOp


@dataclass(frozen=True)
class Num:
    value: float | None     # None: only known on the GPU
    expr: str               # WGSL expression (a literal when value is known)


@dataclass(frozen=True)
class Vec:
    value: tuple | None
    expr: str


@dataclass(frozen=True)
class Solid:
    fn: str                 # name of the WGSL function for this solid
    bounds: tuple | None    # ((cx, cy, cz), r) in base units; None = unbounded / unknown


@dataclass(frozen=True)
class Affine:
    m: tuple                # world = m * local + t, base units
    t: tuple
    kmin: float
    kmax: float


@dataclass(frozen=True)
class Warp:
    name: str
    op: TransformOp
    vals: tuple             # Python values, None where only known on the GPU
    exprs: tuple            # WGSL expressions
    units: tuple            # units at the call site


@dataclass(frozen=True)
class Transform:
    segments: tuple         # first applied first


@dataclass
class Result:
    wgsl: str               # defines fn map(p: vec3f) -> f32, distances in meters
    shown: int              # how many solids are drawn
    bounds: tuple | None    # (center, radius) around the finite shown solids, meters
    unbounded: bool         # a shown solid has no bounding sphere (plane, repeat, ...)
    length_unit: str = "m"  # length unit in effect at the end of the script
    angle_unit: str = "rad"


def type_name(v):
    if isinstance(v, Num):
        return "number"
    if isinstance(v, Vec):
        return "vector"
    if isinstance(v, Solid):
        return "solid"
    if isinstance(v, Transform):
        return "transform"
    return "nothing"


def compose(segs, s):
    """Append segment s, applied after segs; neighbouring affine segments merge."""
    if segs and isinstance(segs[-1], Affine) and isinstance(s, Affine):
        a = segs.pop()
        m = geo.mat_mul(s.m, a.m)
        t = tuple(x + y for x, y in zip(geo.mat_vec(s.m, a.t), s.t))
        segs.append(Affine(m, t, a.kmin * s.kmin, a.kmax * s.kmax))
    else:
        segs.append(s)
