// What the shape looks like round a place (patina/shape/bake.py). World: metres, +Z up.

struct At { p: vec3<f32>, n: u32 };                                   // n: the direction it looks, packed

fn packed(n: vec3<f32>) -> u32 {
    let q = n / (abs(n.x) + abs(n.y) + abs(n.z));
    let o = select(q.xy, (1.0 - abs(q.yx)) * select(vec2<f32>(-1.0), vec2<f32>(1.0), q.xy >= vec2<f32>(0.0)), q.z < 0.0);
    return pack2x16snorm(o);
}
fn unpacked(u: u32) -> vec3<f32> {
    let o = unpack2x16snorm(u);
    let z = 1.0 - abs(o.x) - abs(o.y);
    let q = select(o, (1.0 - abs(o.yx)) * select(vec2<f32>(-1.0), vec2<f32>(1.0), o >= vec2<f32>(0.0)), z < 0.0);
    return normalize(vec3<f32>(q, z));
}

// ------------------------------------------------------------------ edges and hollows
// Samples lie evenly on every surface. Round a place, their directions spread apart over an edge and lean together in a hollow: that spread, over all
// samples closer than `near`, is what counts. A plane gives 0, whatever lies under it; a round edge gives as much as a sharp one, when it is small against `near`.
struct Near { reach: f32, buckets: u32, count: u32, first: u32 };
@group(0) @binding(0) var<uniform> k: Near;
@group(0) @binding(1) var<storage, read> at: array<At>;
@group(0) @binding(2) var<storage, read> samples: array<At>;          // sorted by bucket
@group(0) @binding(3) var<storage, read> start: array<u32>;           // of each bucket, one more at the end
@group(0) @binding(4) var<storage, read_write> bend: array<vec2<f32>>;                                                               // edge, hollow

fn bucket(c: vec3<i32>) -> u32 { return (u32(c.x) * 73856093u ^ u32(c.y) * 19349663u ^ u32(c.z) * 83492791u) % k.buckets; }

@compute @workgroup_size(64) fn bends(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x + id.y * 65535u * 64u;
    if (i >= k.count) { return; }
    let p = at[i].p;
    let n = unpacked(at[i].n);
    let c = vec3<i32>(floor(p / k.reach));
    var up = 0.0;
    var down = 0.0;
    var all = 1e-6;
    for (var z = -1; z <= 1; z += 1) { for (var y = -1; y <= 1; y += 1) { for (var x = -1; x <= 1; x += 1) {
        let e = c + vec3<i32>(x, y, z);
        let b = bucket(e);
        for (var j = start[b]; j < start[b + 1u]; j += 1u) {
            let q = samples[j].p;
            if (any(abs(q / k.reach - vec3<f32>(e) - 0.5) > vec3<f32>(0.501))) { continue; }                                         // of another cell with the same number; loose, as a flat side may lie on the border of its cells
            let d = q - p;
            let l = length(d);
            if (l >= k.reach || l < k.reach * 0.01) { continue; }
            let m = unpacked(samples[j].n);
            let same = dot(m, n);
            let w = (1.0 - l * l / (k.reach * k.reach)) * smoothstep(-0.8, -0.45, same);                                             // the back of a thin sheet, or the wall opposite, is no edge
            let s = dot(m - n, d) / l * smoothstep(0.995, 0.96, same);                                                               // slow bends (under 6 to 16 degrees) do not count
            up += w * max(s, 0.0);
            down += w * max(-s, 0.0);
            all += w;
        }
    } } }
    bend[i] = vec2<f32>(up, down) / all;
}

// ------------------------------------------------------------------ how open it is, and how much of the sky it sees
struct Look { m: mat4x4<f32>, to: vec4<f32>, num: vec4<u32> };        // to.w: size of a texel in metres; num: places, side of the picture
@group(0) @binding(0) var<uniform> look: Look;
@vertex fn vs(@location(0) p: vec3<f32>) -> @builtin(position) vec4<f32> { return look.m * vec4<f32>(p, 1.0); }

@group(0) @binding(1) var<storage, read> here: array<At>;
@group(0) @binding(2) var depth: texture_depth_2d;
@group(0) @binding(3) var<storage, read_write> open: array<vec4<f32>>;                                                               // seen, all of it; the same from above only

@compute @workgroup_size(64) fn opens(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x + id.y * 65535u * 64u;
    if (i >= look.num.x) { return; }
    let n = unpacked(here[i].n);
    let c = dot(n, look.to.xyz);
    let above = max(look.to.z, 0.0);
    let fall = above * above * above;                                 // dust and rain come from above, not from the horizon
    if (c <= 0.0) { open[i] += vec4<f32>(0.0, 0.0, 0.0, fall); return; }
    let q = look.m * vec4<f32>(here[i].p + (n * 1.2 + look.to.xyz * 1.2) * look.to.w, 1.0);
    let side = f32(look.num.y);
    let t = vec2<f32>(q.x * 0.5 + 0.5, 0.5 - q.y * 0.5) * side - 0.5;
    let f = fract(t);
    let a = vec2<i32>(floor(t));
    let last = i32(look.num.y) - 1;
    var s = 0.0;
    for (var v = 0; v < 2; v += 1) { for (var u = 0; u < 2; u += 1) {
        let z = textureLoad(depth, clamp(a + vec2<i32>(u, v), vec2<i32>(0), vec2<i32>(last)), 0);
        s += select(0.0, 1.0, q.z <= z) * abs(f32(1 - u) - f.x) * abs(f32(1 - v) - f.y);
    } }
    open[i] += vec4<f32>(s * c, c, s * c * fall, fall);
}
