"""apply(transform, solid | vector): emits the WGSL that moves a solid or point."""

from . import geometry as geo
from .units import scales
from .values import Affine, Vec, Warp
from .wgsl import substitute, wgsl_float, wgsl_mat, wgsl_vec


class Applying:
    """Mixin for Translator. Needs self.error, self.u, self.new_solid,
    self.new_value and self.const_vec."""

    def warp_lines(self, j, seg, src):
        pre = f"t{j}_"
        args = [f"{pre}i{k}" for k in range(len(seg.exprs))]
        return substitute(src, args, dict(seg.units), s=pre).splitlines()

    def warp_inputs(self, segs):
        return [f"let t{j}_i{k} = {e};"
                for j, s in enumerate(segs) if isinstance(s, Warp)
                for k, e in enumerate(s.exprs)]

    def apply_solid(self, tr, x):
        segs = tr.segments
        if not segs:
            return x
        lines = ["var q = p;"] + self.warp_inputs(segs)
        for j in reversed(range(len(segs))):           # undo the last step first
            s = segs[j]
            if isinstance(s, Affine):
                if s.m == geo.IDENTITY:
                    lines.append(f"q = q - {wgsl_vec(s.t)};")
                else:
                    lines.append(f"q = {wgsl_mat(geo.mat_inverse(s.m))} * (q - {wgsl_vec(s.t)});")
            else:
                lines += self.warp_lines(j, s, s.op.inv)
        lines.append(f"var d = {x.fn}(q);")
        for j, s in enumerate(segs):                   # correct d from the inside out
            if isinstance(s, Affine):
                if s.kmin != 1.0:
                    lines.append(f"d = d * {wgsl_float(s.kmin)};")
            elif s.op.post:
                lines += self.warp_lines(j, s, s.op.post)

        bounds = x.bounds
        for s in segs:
            bounds = self.map_bounds(s, bounds)

        # Warp corrections keep d safe by shrinking it, and far from the part
        # (twist: by ~1 + rate * radius) it flattens out, so octree culling and
        # raymarching can't skip empty space. The solid lies inside its bounding
        # sphere, so the sphere's distance is also a lower bound; the max of the
        # two keeps the sign and restores real distances far away.
        if bounds is not None and any(isinstance(s, Warp) for s in segs):
            c, r = bounds
            r *= 1.0 + 1e-5             # tight bounds touch the part; stay clear of f32 rounding
            lines.append(f"d = max(d, length(p - {wgsl_vec(c)}) - {wgsl_float(r)});")
        lines.append("return d;")
        return self.new_solid(lines, bounds, [x])

    def map_bounds(self, s, b):
        if b is None:
            return None
        if isinstance(s, Affine):
            c = tuple(x + y for x, y in zip(geo.mat_vec(s.m, b[0]), s.t))
            return (c, b[1] * s.kmax)
        if s.op.bounds is None:
            return None
        return s.op.bounds(b, s.vals, scales(dict(s.units)))

    def apply_vec(self, tr, v):
        segs = tr.segments
        for s in segs:
            if isinstance(s, Warp) and s.op.fwd is None:
                raise self.error(f"{s.name}() is not a point map, so apply() "
                                 f"can't move a vector with it")
        L = self.u.length

        foldable = v.value is not None and all(
            isinstance(s, Affine) or (s.op.py_fwd and None not in s.vals) for s in segs)
        if foldable:
            p = tuple(c * L for c in v.value)
            for s in segs:
                if isinstance(s, Affine):
                    p = tuple(x + y for x, y in zip(geo.mat_vec(s.m, p), s.t))
                else:
                    p = s.op.py_fwd(s.vals, scales(dict(s.units)), p)
            return self.const_vec([c / L for c in p])

        lines = [f"var v = ({v.expr}) * {wgsl_float(L)};"] + self.warp_inputs(segs)
        for j, s in enumerate(segs):
            if isinstance(s, Affine):
                lines.append(f"v = {wgsl_mat(s.m)} * v + {wgsl_vec(s.t)};")
            else:
                lines += self.warp_lines(j, s, s.op.fwd)
        lines.append(f"return v / {wgsl_float(L)};")
        return self.new_value(Vec, lines)
