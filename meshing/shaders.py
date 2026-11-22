"""WGSL compute shaders for the mesher. Each is appended to the script's
`fn map(p: vec3f) -> f32` (meters), so all names here start with mc_.

Lattice
-------
The export region is a cube with center C and half size H. Octree level L
splits it into 2^L cells per axis; a cell has integer coords ijk in
[0, 2^L) and edge length s_L = 2H / 2^L. Its center is

    C + (2 * ijk - (2^L - 1)) * s_L / 2

The integer part is done first, so points near C stay exact in f32 even
when H is huge (1 km) and cells are tiny.

The finest level D holds voxels of size h. Bricks are cells at level D - 3,
so one brick is 8^3 voxels and 9^3 samples. A voxel lattice point g in
[0, 2^D] is stored centered, s = g - 2^(D-1), and sits at C + s * h.
"""

from .mc_table import STRIDE

BRICK = 8                       # voxels per brick edge
BRICK_LEVELS = 3                # log2(BRICK)
SAMPLES = BRICK + 1
WORKGROUP = 64

# Uniform layouts (std140-style): see the struct in each shader.
DESCEND_PARAMS = "3f f i I I f I 3I"   # center, child_size, child_offset, count, capacity, margin, first, pad
BRICK_PARAMS = "3f f i I I I"       # center, voxel, lattice_offset, brick_offset, brick_count, capacity
NORMAL_PARAMS = "3f f I I I I"      # center, eps, count, pad...

_DISPATCH_INDEX = f"""
fn mc_linear(gid: vec3u, nwg: vec3u) -> u32 {{
    return gid.x + gid.y * nwg.x * {WORKGROUP}u;
}}
"""

DESCEND = _DISPATCH_INDEX + f"""
struct McDescend {{
    center: vec3f,
    child_size: f32,       // edge length of a child cell, meters
    child_offset: i32,     // 2^(L+1) - 1 for the child level
    count: u32,            // parent cells in mc_cells_in
    capacity: u32,         // room in mc_cells_out
    margin: f32,           // >= 1, widens the keep test for SDFs that overshoot
    first: u32,            // first parent of this dispatch
    pad0: u32,
    pad1: u32,
    pad2: u32,
}};
@group(0) @binding(0) var<uniform> mc_p: McDescend;
@group(0) @binding(1) var<storage, read> mc_cells_in: array<vec4u>;
@group(0) @binding(2) var<storage, read_write> mc_cells_out: array<vec4u>;
@group(0) @binding(3) var<storage, read_write> mc_counter: array<atomic<u32>, 4>;

// One invocation per child: keep it if the surface can pass through it.
// For an SDF that never overestimates distance, |d(center)| > radius means
// the whole cell is on one side of the surface.
@compute @workgroup_size({WORKGROUP})
fn mc_descend(@builtin(global_invocation_id) gid: vec3u,
              @builtin(num_workgroups) nwg: vec3u) {{
    let id = mc_linear(gid, nwg);
    if ((id >> 3u) >= mc_p.count) {{ return; }}
    let parent = mc_p.first + (id >> 3u);
    let k = id & 7u;
    let c = mc_cells_in[parent].xyz * 2u + vec3u(k & 1u, (k >> 1u) & 1u, (k >> 2u) & 1u);
    let m = vec3i(c * 2u) - vec3i(mc_p.child_offset);
    let center = mc_p.center + vec3f(m) * (0.5 * mc_p.child_size);
    let d = map(center);
    if (abs(d) <= mc_p.child_size * 0.8660254 * mc_p.margin) {{
        let slot = atomicAdd(&mc_counter[0], 1u);
        if (slot < mc_p.capacity) {{
            mc_cells_out[slot] = vec4u(c, 0u);
        }}
    }}
}}
"""

BRICKS = f"""
const MC_B: u32 = {BRICK}u;
const MC_S: u32 = {SAMPLES}u;
const MC_STRIDE: u32 = {STRIDE}u;

struct McBricks {{
    center: vec3f,
    voxel: f32,            // voxel edge length, meters
    lattice_offset: i32,   // 2^(D-1)
    brick_offset: u32,     // first brick of this dispatch in mc_bricks
    brick_count: u32,      // bricks in this dispatch
    capacity: u32,         // room in mc_out, in vertex records
}};
@group(0) @binding(0) var<uniform> mc_p: McBricks;
@group(0) @binding(1) var<storage, read> mc_bricks: array<vec4u>;
@group(0) @binding(2) var<storage, read_write> mc_out: array<vec4u>;
@group(0) @binding(3) var<storage, read_write> mc_counter: array<atomic<u32>, 4>;
@group(0) @binding(4) var<storage, read> mc_table: array<i32>;

var<workgroup> mc_vals: array<f32, {SAMPLES ** 3}>;

// One workgroup per brick. Samples go to workgroup memory once, then each
// invocation runs Marching Cubes on a few voxels. A triangle vertex is written
// as (lattice x, y, z of the edge's lower end, axis << 30 | t * (2^24 - 1)),
// which names the edge exactly so the CPU can weld shared vertices.
@compute @workgroup_size({WORKGROUP})
fn mc_mesh_bricks(@builtin(workgroup_id) wid: vec3u,
                  @builtin(num_workgroups) nwg: vec3u,
                  @builtin(local_invocation_index) li: u32) {{
    let b = wid.x + wid.y * nwg.x;
    if (b >= mc_p.brick_count) {{ return; }}
    let base = vec3i(mc_bricks[mc_p.brick_offset + b].xyz * MC_B) - vec3i(mc_p.lattice_offset);

    for (var i = li; i < MC_S * MC_S * MC_S; i += {WORKGROUP}u) {{
        let o = vec3i(vec3u(i % MC_S, (i / MC_S) % MC_S, i / (MC_S * MC_S)));
        mc_vals[i] = map(mc_p.center + vec3f(base + o) * mc_p.voxel);
    }}
    workgroupBarrier();

    for (var v = li; v < MC_B * MC_B * MC_B; v += {WORKGROUP}u) {{
        let cell = vec3u(v % MC_B, (v / MC_B) % MC_B, v / (MC_B * MC_B));
        var d: array<f32, 8>;
        var index = 0u;
        for (var k = 0u; k < 8u; k++) {{
            let o = cell + vec3u(k & 1u, (k >> 1u) & 1u, k >> 2u);
            d[k] = mc_vals[o.x + o.y * MC_S + o.z * MC_S * MC_S];
            if (d[k] < 0.0) {{ index |= 1u << k; }}
        }}
        if (index == 0u || index == 255u) {{ continue; }}

        let row = index * MC_STRIDE;
        let n = u32(mc_table[row]);
        let slot = atomicAdd(&mc_counter[0], n);
        if (slot + n > mc_p.capacity) {{ continue; }}   // CPU sees the count and retries smaller
        let origin = base + vec3i(cell);
        for (var j = 0u; j < n; j++) {{
            let code = u32(mc_table[row + 1u + j]);
            let a = code & 7u;
            let axis = code >> 3u;
            let da = d[a];
            let db = d[a | (1u << axis)];
            var t = da / (da - db);
            t = select(0.5, clamp(t, 0.0, 1.0), t == t);   // NaN -> middle
            let q = origin + vec3i(vec3u(a & 1u, (a >> 1u) & 1u, a >> 2u));
            let w = (axis << 30u) | min(u32(t * 16777215.0 + 0.5), 16777215u);   // f32 holds 24 bits
            mc_out[slot + j] = vec4u(bitcast<vec3u>(q), w);
        }}
    }}
}}
"""

NORMALS = _DISPATCH_INDEX + f"""
struct McNormals {{
    center: vec3f,
    eps: f32,
    count: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
}};
@group(0) @binding(0) var<uniform> mc_p: McNormals;
@group(0) @binding(1) var<storage, read> mc_points: array<vec4f>;    // relative to center
@group(0) @binding(2) var<storage, read_write> mc_normals: array<vec4f>;

@compute @workgroup_size({WORKGROUP})
fn mc_normals_main(@builtin(global_invocation_id) gid: vec3u,
                   @builtin(num_workgroups) nwg: vec3u) {{
    let i = mc_linear(gid, nwg);
    if (i >= mc_p.count) {{ return; }}
    let p = mc_p.center + mc_points[i].xyz;
    let h = mc_p.eps;
    let k = vec2f(1.0, -1.0);
    let g = k.xyy * map(p + k.xyy * h) + k.yyx * map(p + k.yyx * h)
          + k.yxy * map(p + k.yxy * h) + k.xxx * map(p + k.xxx * h);
    let len = length(g);
    mc_normals[i] = vec4f(select(vec3f(0.0, 0.0, 1.0), g / len, len > 0.0 && len == len), 0.0);
}}
"""


def module(sdf_wgsl: str, stage: str) -> str:
    return sdf_wgsl + "\n" + {"descend": DESCEND, "bricks": BRICKS, "normals": NORMALS}[stage]
