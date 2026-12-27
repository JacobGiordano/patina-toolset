// Path-traced view straight down on a tile, or from a low angle (relief.py), for judging materials (patina/preview/compare.py): a sun with a soft edge and a sky, both
// found by rays that march through the height field, and light that bounces from stone to stone. No ao map and no ambient
// term: what lies deep is dark because little light gets there, as in RTX Remix. BSDF and light tables: openpbr.wgsl, in front.
//   tA = albedo (linear), roughness    tB = normal (y down), height in TEXELS above the lowest point    tC = metallic, the highest point within 8 texels, within 32
// One dispatch adds `spp` paths per pixel to acc (rgb sum, count); the host divides, tone maps and encodes.

struct Params {
    size: vec4<u32>,     // tile n, crop width, first pass index, paths per pixel in this dispatch
    crop: vec4<u32>,     // crop x, y, bounces, rows of the picture
    sun: vec4<f32>,      // direction to the sun, its irradiance
    sky: vec4<f32>,      // sky radiance, highest point (texels), sun's angular radius, 0
    eye: vec4<f32>,      // direction to the viewer; w = 1: not straight above
};
@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var tA: texture_2d<f32>;
@group(0) @binding(2) var tB: texture_2d<f32>;
@group(0) @binding(3) var tC: texture_2d<f32>;
@group(0) @binding(4) var tBrdf: texture_2d<f32>;
@group(0) @binding(5) var<storage, read_write> acc: array<vec4<f32>>;

var<private> state: u32;
fn rnd() -> f32 {                                 // PCG
    state = state * 747796405u + 2891336453u;
    let w = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return f32(((w >> 22u) ^ w) >> 8u) / 16777216.0;
}

// Clear daylight: brighter and whiter towards the horizon. Mean radiance over the hemisphere (cosine-weighted) = P.sky.x.
fn sky(d: vec3<f32>) -> vec3<f32> {
    return P.sky.x * 1.1364 * mix(vec3<f32>(1.30, 1.34, 1.40), vec3<f32>(0.62, 0.72, 0.95), sqrt(max(d.z, 0.0)));     // mean 0.2 x first + 0.8 x second
}

fn height(p: vec2<f32>) -> f32 {                  // bilinear, wrapped; p in texels
    let q = p - 0.5;
    let f = floor(q);
    let t = q - f;
    let n = i32(P.size.x);
    let a = vec2<i32>(op_wrap(i32(f.x), n), op_wrap(i32(f.y), n));
    let b = vec2<i32>(op_wrap(a.x + 1, n), op_wrap(a.y + 1, n));
    return mix(mix(textureLoad(tB, a, 0).w, textureLoad(tB, vec2<i32>(b.x, a.y), 0).w, t.x),
               mix(textureLoad(tB, vec2<i32>(a.x, b.y), 0).w, textureLoad(tB, b, 0).w, t.x), t.y);
}

// First crossing with the height field, or -1 when the ray leaves the highest point. Steps are about a texel, so nothing thin is
// passed over; where the ray stays above everything within 8 or 32 texels it goes that far at once.
fn march(o: vec3<f32>, d: vec3<f32>) -> f32 {
    let fine = 0.6 + 0.6 * rnd();
    let across = max(length(d.xy), 0.05);
    let n = i32(P.size.x);
    var t = 0.0;
    var s = fine;
    for (var i = 0; i < 2048; i++) {
        let next = t + s;
        let p = o + d * next;
        if (p.z > P.sky.y) { return -1.0; }
        if (p.z < height(p.xy)) {
            var lo = t;
            var hi = next;
            for (var k = 0; k < 5; k++) {
                let m = 0.5 * (lo + hi);
                let q = o + d * m;
                if (q.z < height(q.xy)) { hi = m; } else { lo = m; }
            }
            return lo;
        }
        t = next;
        let top = textureLoad(tC, vec2<i32>(op_wrap(i32(floor(p.x)), n), op_wrap(i32(floor(p.y)), n)), 0).yz;     // highest within 8, 32
        s = fine / max(across, 0.3);
        if (p.z + min(d.z, 0.0) * 32.0 / across > top.y) { s = 32.0 / across; }
        else if (p.z + min(d.z, 0.0) * 8.0 / across > top.x) { s = 8.0 / across; }
    }
    return t;
}

fn frame(n: vec3<f32>, a: vec3<f32>) -> vec3<f32> {
    let s = select(-1.0, 1.0, n.z >= 0.0);
    let k = -1.0 / (s + n.z);
    let b = n.x * n.y * k;
    return a.x * vec3<f32>(1.0 + s * n.x * n.x * k, s * b, -s * n.x) + a.y * vec3<f32>(b, s + n.y * n.y * k, -n.y) + a.z * n;
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = P.size.y;
    if (gid.x >= w || gid.y >= P.crop.w) { return; }
    let N = i32(P.size.x);
    let index = gid.y * w + gid.x;
    state = (index * 1973u + P.size.z * 9277u + 26699u) | 1u;
    for (var i = 0; i < 3; i++) { _ = rnd(); }
    var sum = vec3<f32>(0.0);
    for (var path = 0u; path < P.size.w; path++) {
        let px = vec2<f32>(P.crop.xy + gid.xy) + vec2<f32>(rnd(), rnd());
        var pos = vec3<f32>(px, 0.0);
        var v = vec3<f32>(0.0, 0.0, 1.0);
        if (P.eye.w > 0.0) {                                                // the middle of the relief lies in the middle of the picture
            v = P.eye.xyz;
            let q = vec3<f32>(px.x, f32(P.crop.y) + (px.y - f32(P.crop.y)) / v.z, 0.5 * P.sky.y);
            let o = q + v * (0.5 * P.sky.y / v.z);
            pos = o - v * max(march(o, -v), 0.0);
        } else { pos.z = height(px); }
        var thr = vec3<f32>(1.0);
        for (var bounce = 0u; bounce <= P.crop.z; bounce++) {
            let c = vec2<i32>(op_wrap(i32(floor(pos.x)), N), op_wrap(i32(floor(pos.y)), N));
            let a = textureLoad(tA, c, 0);
            let metal = textureLoad(tC, c, 0).r;
            let rough = clamp(a.w, 0.05, 1.0);
            var n = normalize(textureLoad(tB, c, 0).xyz);
            let nv = dot(n, v);
            if (nv < 0.05) { n = normalize(n + v * (0.05 - nv)); }          // a mapped normal must not face away from its viewer
            let lut = op_lut(tBrdf, max(dot(n, v), 1e-4), rough);
            let at = pos + vec3<f32>(0.0, 0.0, 0.05) + v * 0.05;
            // the sun, a disc
            let r = sqrt(rnd()) * P.sky.z;
            let ph = 2.0 * OP_PI * rnd();
            let l = normalize(frame(P.sun.xyz, vec3<f32>(r * cos(ph), r * sin(ph), 1.0)));
            let f = op_direct(a.rgb, metal, rough, lut, n, v, l);
            if (max(f.x, max(f.y, f.z)) > 0.0 && march(at, l) < 0.0) { sum += thr * f * P.sun.w * vec3<f32>(1.04, 1.0, 0.94); }
            // on to the sky or the next stone: one of the two lobes, weighed by both
            let ps = clamp(0.25 + 0.65 * metal, 0.0, 1.0);
            var d: vec3<f32>;
            let u = rnd();
            let ang = 2.0 * OP_PI * rnd();
            let a2 = pow(max(rough * rough, 4e-4), 2.0);
            if (rnd() < ps) {
                let ch = sqrt((1.0 - u) / (1.0 + (a2 - 1.0) * u));
                let sh = sqrt(max(1.0 - ch * ch, 0.0));
                d = reflect(-v, frame(n, vec3<f32>(sh * cos(ang), sh * sin(ang), ch)));
            } else {
                d = frame(n, vec3<f32>(sqrt(u) * cos(ang), sqrt(u) * sin(ang), sqrt(1.0 - u)));
            }
            let nd = dot(n, d);
            if (nd <= 1e-4) { break; }
            let h = normalize(v + d);
            let nh = max(dot(n, h), 0.0);
            let q = nh * nh * (a2 - 1.0) + 1.0;
            let pdf = ps * a2 / (OP_PI * q * q) * nh / max(4.0 * dot(v, h), 1e-4) + (1.0 - ps) * nd / OP_PI;
            thr = thr * op_direct(a.rgb, metal, rough, lut, n, v, d) / max(pdf, 1e-6);
            let t = march(at, d);
            if (t < 0.0) {
                if (d.z > 0.0) { sum += thr * sky(d); }
                break;
            }
            if (max(thr.x, max(thr.y, thr.z)) < 0.01) { break; }
            pos = at + d * t;
            v = -d;
        }
    }
    acc[index] += vec4<f32>(sum, f32(P.size.w));
}
