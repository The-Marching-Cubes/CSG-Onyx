"""WGSL raymarching shader for the viewport.

The scene is supplied as WGSL source that defines

    fn map(p: vec3f) -> f32

returning the signed distance from point `p` to the model surface.
This is the contract between the script translator and the renderer:
the translator emits `map`, and the viewport raymarches it.
"""

# Uniform layout (must match ViewportWidget._write_uniforms):
#   cam_pos   : xyz = camera position,  w = tan(fov / 2)
#   cam_fwd   : xyz = forward,          w = aspect (width / height)
#   cam_right : xyz = right,            w = camera distance to target
#   cam_up    : xyz = up,               w = unused
#   res       : x = width px, y = height px, z = far distance, w = flags
UNIFORM_SIZE = 5 * 16

FLAG_GRID = 1   # draw ground grid + axes
FLAG_SRGB = 2   # output surface is *-srgb, so skip manual gamma

_PRELUDE = """
struct Uniforms {
    cam_pos:   vec4f,
    cam_fwd:   vec4f,
    cam_right: vec4f,
    cam_up:    vec4f,
    res:       vec4f,
};
@group(0) @binding(0) var<uniform> u: Uniforms;
"""

_RENDERER = """
struct VOut {
    @builtin(position) pos: vec4f,
    @location(0) ndc: vec2f,
};

@vertex
fn vs_main(@builtin(vertex_index) i: u32) -> VOut {
    // One triangle that covers the whole screen.
    var pts = array<vec2f, 3>(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));
    var o: VOut;
    o.pos = vec4f(pts[i], 0.0, 1.0);
    o.ndc = pts[i];
    return o;
}

const MAX_STEPS: i32 = 256;

// Returns distance along the ray to the surface, or -1 on a miss.
fn march(ro: vec3f, rd: vec3f, far: f32) -> f32 {
    var t = 0.0;
    for (var i = 0; i < MAX_STEPS; i++) {
        let d = map(ro + rd * t);
        if (abs(d) < 0.0002 * t + 1e-5) {
            return t;
        }
        t += d;
        if (t > far || t < 0.0) {
            break;
        }
    }
    return -1.0;
}

fn calc_normal(p: vec3f, t: f32) -> vec3f {
    // Tetrahedron technique: 4 map() samples instead of 6.
    let h = max(0.0005 * t, 1e-5);
    let k = vec2f(1.0, -1.0);
    return normalize(
        k.xyy * map(p + k.xyy * h) +
        k.yyx * map(p + k.yyx * h) +
        k.yxy * map(p + k.yxy * h) +
        k.xxx * map(p + k.xxx * h));
}

fn ambient_occlusion(p: vec3f, n: vec3f, scale: f32) -> f32 {
    var occ = 0.0;
    var w = 1.0;
    for (var i = 1; i <= 5; i++) {
        let h = scale * 0.03 * f32(i);
        occ += w * (h - map(p + n * h));
        w *= 0.7;
    }
    return clamp(1.0 - 2.5 * occ / scale, 0.0, 1.0);
}

fn shade(p: vec3f, n: vec3f, rd: vec3f, t: f32) -> vec3f {
    // All colors in this shader are linear; gamma is applied at the end.
    let base = vec3f(0.50, 0.46, 0.41);

    // Key light follows the camera a bit (upper-left), plus a fixed fill from below.
    let key_dir = normalize(-u.cam_fwd.xyz + 0.9 * u.cam_up.xyz - 0.5 * u.cam_right.xyz);
    let key = max(dot(n, key_dir), 0.0);
    let fill = max(dot(n, normalize(vec3f(0.3, 0.6, -0.4))), 0.0) * 0.15;

    // Hemisphere ambient: sky above, warm ground below.
    let sky = mix(vec3f(0.05, 0.045, 0.04), vec3f(0.16, 0.19, 0.25), n.z * 0.5 + 0.5);
    let ao = ambient_occlusion(p, n, max(u.cam_right.w * 0.15, 0.05));

    let half_v = normalize(key_dir - rd);
    let spec = pow(max(dot(n, half_v), 0.0), 48.0) * 0.25;
    let rim = pow(1.0 - max(dot(n, -rd), 0.0), 3.0) * 0.12;

    return base * (key * 0.85 + fill) + base * sky * ao + vec3f(spec + rim);
}

fn background(rd: vec3f) -> vec3f {
    let k = clamp(rd.z * 0.5 + 0.5, 0.0, 1.0);
    // Roughly #1E2227 at the horizon to #2C323C overhead (matches the editor theme).
    return mix(vec3f(0.013, 0.016, 0.020), vec3f(0.025, 0.031, 0.045), k);
}

// Antialiased line mask: `dist` = distance to line in world units, `w` = half width.
fn line_mask(dist: f32, w: f32, px: f32) -> f32 {
    return 1.0 - smoothstep(w, w + px, dist);
}

@fragment
fn fs_main(v: VOut) -> @location(0) vec4f {
    let aspect = u.cam_fwd.w;
    let tan_half = u.cam_pos.w;
    let ro = u.cam_pos.xyz;
    let rd = normalize(u.cam_fwd.xyz
        + v.ndc.x * aspect * tan_half * u.cam_right.xyz
        + v.ndc.y * tan_half * u.cam_up.xyz);
    let far = u.res.z;
    let flags = u32(u.res.w);
    // World-space size of one pixel at distance 1.
    let px_angle = 2.0 * tan_half / u.res.y;

    var col = background(rd);
    let t = march(ro, rd, far);
    var hit_t = far;
    if (t > 0.0) {
        hit_t = t;
        let p = ro + rd * t;
        col = shade(p, calc_normal(p, t), rd, t);
    }

    if ((flags & 1u) != 0u) {
        let cam_dist = u.cam_right.w;
        // Grid spacing adapts to zoom: powers of 10 relative to camera distance.
        let spacing = pow(10.0, floor(log(cam_dist * 0.5) / log(10.0)));

        // Ground plane z = 0
        if (abs(rd.z) > 1e-6) {
            let tp = -ro.z / rd.z;
            if (tp > 0.0 && tp < hit_t) {
                let gp = ro + rd * tp;
                let px = px_angle * tp / max(abs(rd.z), 0.15);
                let minor = abs(fract(gp.xy / spacing + 0.5) - 0.5) * spacing;
                let major = abs(fract(gp.xy / (spacing * 10.0) + 0.5) - 0.5) * spacing * 10.0;
                let m_minor = line_mask(min(minor.x, minor.y), 0.0, px);
                let m_major = line_mask(min(major.x, major.y), 0.0, px * 1.5);
                let fade = exp(-tp / (cam_dist * 6.0));

                var g = vec4f(0.10, 0.11, 0.13, max(m_minor * 0.5, m_major * 0.9) * fade);
                let ax = line_mask(abs(gp.y), 0.0, px * 1.5);   // X axis
                let ay = line_mask(abs(gp.x), 0.0, px * 1.5);   // Y axis
                if (ax > 0.0) { g = vec4f(0.60, 0.07, 0.07, max(g.a, ax * 0.9 * fade)); }
                if (ay > 0.0) { g = vec4f(0.12, 0.45, 0.08, max(g.a, ay * 0.9 * fade)); }
                col = mix(col, g.rgb, g.a);
            }
        }

        // Z axis: closest approach between the view ray and the line x = y = 0.
        let w0 = ro;
        let b = rd.z;
        let denom = 1.0 - b * b;
        if (denom > 1e-6) {
            let tr = (b * w0.z - dot(rd, w0)) / denom;      // along ray
            let sz = w0.z + tr * b;                          // along z axis
            if (tr > 0.0 && tr < hit_t && sz > 0.0) {
                let d = length(ro + rd * tr - vec3f(0.0, 0.0, sz));
                let mz = line_mask(d, 0.0, px_angle * tr * 1.5) * exp(-tr / (cam_dist * 6.0));
                col = mix(col, vec3f(0.08, 0.22, 0.75), mz * 0.9);
            }
        }
    }

    if ((flags & 2u) == 0u) {
        col = pow(max(col, vec3f(0.0)), vec3f(1.0 / 2.2));
    }
    return vec4f(col, 1.0);
}
"""

# Shown until a script provides its own map(): a little CSG sampler.
DEMO_SDF = """
fn sd_box(p: vec3f, b: vec3f) -> f32 {
    let q = abs(p) - b;
    return length(max(q, vec3f(0.0))) + min(max(q.x, max(q.y, q.z)), 0.0);
}

fn sd_sphere(p: vec3f, r: f32) -> f32 {
    return length(p) - r;
}

fn sd_cylinder_z(p: vec3f, r: f32, h: f32) -> f32 {
    let d = abs(vec2f(length(p.xy), p.z)) - vec2f(r, h);
    return min(max(d.x, d.y), 0.0) + length(max(d, vec2f(0.0)));
}

fn map(p: vec3f) -> f32 {
    // Box intersected with a sphere, minus three cylinders (classic CSG example).
    let c = p - vec3f(0.0, 0.0, 1.0);
    let rounded = max(sd_box(c, vec3f(1.0)), sd_sphere(c, 1.35));
    let holes = min(sd_cylinder_z(c, 0.55, 2.0),
                min(sd_cylinder_z(c.yzx, 0.55, 2.0),
                    sd_cylinder_z(c.zxy, 0.55, 2.0)));
    return max(rounded, -holes);
}
"""


def build_shader(sdf_source: str) -> str:
    """Combine a user-supplied `map()` with the renderer into one WGSL module."""
    return _PRELUDE + "\n" + sdf_source + "\n" + _RENDERER
