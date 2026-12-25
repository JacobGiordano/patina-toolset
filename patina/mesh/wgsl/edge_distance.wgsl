// Edge-distance bake (patina/mesh/edges.py, docs/mesh-bake.md).
//
// One invocation per atlas texel. A covered texel measures the 3D distance from its `position` to every
// sharp-edge segment of its own part whose two face normals are both within `max_angle` of the texel's
// `normal_ws` (cos test on both normals, so an inner lip edge cannot reach an outer face through a
// shared side normal), and whose direction makes at least `min_axis_angle` with that normal (an edge that
// runs along the normal pierces the texel's surface; it can only touch that surface at an end point, where the
// surface's own edges are as near, so it is skipped: this stops the outer edges of a thin shell reaching its
// inner faces). The nearest convex and the nearest concave distance are written, in metres, capped at
// `max_distance`. Gutter texels get 0 in both maps.
//
// Segments are found through a uniform 3D grid built on the host: each segment is listed in every cell its
// bounding box, grown by max_distance, touches, so a texel only reads the list of its own cell and the result
// equals the brute-force minimum (no segment within max_distance is missed).

struct Params {
    origin: vec4<f32>,      // grid origin (xyz), cell size (w)
    dims: vec4<u32>,        // cells in x, y, z; segment count
    lim: vec4<f32>,         // max_distance, cos(max_angle), cos(min_axis_angle), 0
    size: vec4<u32>,        // atlas width, height, 0, 0
};

struct Seg {
    a: vec4<f32>,           // endpoint 0 (xyz), part + 1 (w, exact small integer)
    b: vec4<f32>,           // endpoint 1 (xyz), 1 convex / 0 concave (w)
    n1: vec4<f32>,          // face normal 1
    n2: vec4<f32>,          // face normal 2
};

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> segs: array<Seg>;
@group(0) @binding(2) var<storage, read> cell_start: array<u32>;   // ncells + 1 offsets into cell_items
@group(0) @binding(3) var<storage, read> cell_items: array<u32>;
@group(0) @binding(4) var t_position: texture_2d<f32>;
@group(0) @binding(5) var t_normal: texture_2d<f32>;
@group(0) @binding(6) var t_part: texture_2d<u32>;
@group(0) @binding(7) var t_coverage: texture_2d<f32>;
@group(0) @binding(8) var out_convex: texture_storage_2d<r32float, write>;
@group(0) @binding(9) var out_concave: texture_storage_2d<r32float, write>;

fn seg_dist(p: vec3<f32>, a: vec3<f32>, b: vec3<f32>) -> f32 {
    let ab = b - a;
    let l2 = dot(ab, ab);
    var t = 0.0;
    if (l2 > 0.0) {
        t = clamp(dot(p - a, ab) / l2, 0.0, 1.0);
    }
    return length(p - (a + t * ab));
}

@compute @workgroup_size(8, 8)
fn edge_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P.size.x || gid.y >= P.size.y) {
        return;
    }
    let q = vec2<i32>(gid.xy);
    if (textureLoad(t_coverage, q, 0).x == 0.0) {
        textureStore(out_convex, q, vec4<f32>(0.0));
        textureStore(out_concave, q, vec4<f32>(0.0));
        return;
    }
    let p = textureLoad(t_position, q, 0).xyz;
    let n = textureLoad(t_normal, q, 0).xyz;
    let part = f32(textureLoad(t_part, q, 0).x);
    let maxd = P.lim.x;
    let cos_lim = P.lim.y;
    var best_cvx = maxd;
    var best_ccv = maxd;
    let rel = (p - P.origin.xyz) / P.origin.w;
    let hi = vec3<i32>(P.dims.xyz) - vec3<i32>(1);
    let c = clamp(vec3<i32>(floor(rel)), vec3<i32>(0), hi);
    let cell = (u32(c.z) * P.dims.y + u32(c.y)) * P.dims.x + u32(c.x);
    let s0 = cell_start[cell];
    let s1 = cell_start[cell + 1u];
    for (var k = s0; k < s1; k = k + 1u) {
        let s = segs[cell_items[k]];
        if (s.a.w != part) {
            continue;
        }
        if (dot(n, s.n1.xyz) < cos_lim || dot(n, s.n2.xyz) < cos_lim) {
            continue;
        }
        let ab = s.b.xyz - s.a.xyz;
        let len = length(ab);
        if (len > 0.0 && abs(dot(n, ab)) > P.lim.z * len) {
            continue;
        }
        let d = seg_dist(p, s.a.xyz, s.b.xyz);
        if (s.b.w > 0.5) {
            best_cvx = min(best_cvx, d);
        } else {
            best_ccv = min(best_ccv, d);
        }
    }
    textureStore(out_convex, q, vec4<f32>(best_cvx, 0.0, 0.0, 0.0));
    textureStore(out_concave, q, vec4<f32>(best_ccv, 0.0, 0.0, 0.0));
}
