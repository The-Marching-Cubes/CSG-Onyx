# CSG:Onyx script language

```
> set unit length mm;
body = intersect(cube(10), sphere(13.5));
hole = cylinder(5.5, 20);
subtract(body, hole);
```

Every statement ends with `;`. `#` starts a line comment, `#> ... <#` is a block comment.

## Values

Numbers, vectors `{x, y, z}`, solids and transforms.
Math: `+ - * / % ^` on numbers and vectors (vectors work per component).
`%` is floor modulo (`-1 % 3` is `2`), `^` is right associative.

## Directives

They apply to the lines after them.

| Directive | Options |
|---|---|
| `> set unit length cm;` | `m` (default), `cm`, `mm`, `km`, `in`, `ft`, `yd`, `mi`, `mil`, `ly`, `lns` |
| `> set unit angle deg;` | `rad` (default), `deg`, `mrad`, `urad`, `arcmin`, `arcsec`, `grad`, `turn` |

## Primitives

Centered on the origin, Z up, half sizes (`cube(1)` spans -1..1).

| Call | Notes |
|---|---|
| `sphere(r)` `cube(r)` `box({x, y, z})` | |
| `cylinder(r, h)` | about Z, from -h to h |
| `torus(R, r)` | ring in the XY plane |
| `capsule(a, b, r)` | segment from point a to point b |
| `plane(normal, offset)` | unbounded; solid on the side away from the normal |

## Booleans

Two or more solids.

| Call | Notes |
|---|---|
| `union(a, b, ...)` `intersect(a, b, ...)` `subtract(a, b, ...)` | `subtract` removes b, c, ... from a |
| `smooth_union(k, a, b, ...)` `smooth_intersect(k, ...)` `smooth_subtract(k, ...)` | k = smoothing radius, comes first |

## Solid operations

| Call | Notes |
|---|---|
| `invert(a)` | inside out |
| `expand(a, d)` | grow by d (shrink if negative) |
| `shell(a, t)` | hollow wall of half thickness t |
| `extrude(a, h)` | a's z = 0 slice, from -h to h |
| `revolve(a, angle)` | a's XZ profile (x >= 0) about Z, from +X counterclockwise |
| `helix(a, pitch, h)` | a's XZ profile swept along a helix about Z, z from -h to h; one tooth in \|z\| <= pitch/2, negative pitch = left-handed |
| `helix_infinite(a, pitch)` | same, unbounded in z |

## Transforms

All of them are values; `transform()` joins them, first one first.

| Call | Notes |
|---|---|
| `translate(v)` `rotate({x, y, z})` `scale(s or v)` `reflect(normal)` | rotate: X, then Y, then Z |
| `twist(rate)` | angle per length, about Z |
| `mirror(normal)` | keep the +normal side, copy it to the other |
| `repeat(period)` | infinite grid |
| `revolve_full()` `extrude_infinite()` | |
| `transform(t1, t2, ...)` | |
| `apply(t, solid)` | moved solid |
| `apply(t, vector)` | moved point (point maps only: not mirror, repeat, revolve_full, extrude_infinite) |
| `apply(t, t2)` | same as `transform(t2, t)` |

## Measuring

Results are known only on the GPU.

| Call | Notes |
|---|---|
| `sample(solid, point)` | signed distance, current length unit |
| `normal(solid, point)` | unit surface normal |

## What gets drawn

Every solid that is not used to build another solid. Sampling does not count as use.
`show(a)` draws `a` anyway, `hide(a)` never draws it.

## Functions

Numbers: `pi() e() phi() rho() abs sign sqrt cbrt exp log log2 floor ceil round min max pow
sin cos tan asin acos atan atan2`. Trig takes and returns the current angle unit.

Vectors: `length distance dot cross normalize x y z`.
