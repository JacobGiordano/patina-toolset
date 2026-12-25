// patina shared helpers of the atlas (wrap=False) kernels (internals 4.4).
// A kernel file includes it with the line
//     // #include "lib/atlas.wgsl"
// Like every lib file it cannot name ctx, params or bindings: callers pass the island_id texture.
// Rules: coordinates outside the atlas are never read (no wrap); a tap counts only when its island
// equals the centre texel's island (normalised convolution). Island 0 is the gutter.
// numpy twin: patina/tex/reference/atlas.py (same tap order and arithmetic).

// Island of texel q, 0 outside the atlas.
fn atlas_isl(isl: texture_2d<u32>, q: vec2<i32>, n: vec2<i32>) -> u32 {
    if (q.x < 0 || q.y < 0 || q.x >= n.x || q.y >= n.y) {
        return 0u;
    }
    return textureLoad(isl, q, 0).r;
}

// Bilinear weights of the four taps of sample_off at integer texel p plus offset o (texels), in the
// order (q, q + (1, 0), q + (0, 1), q + (1, 1)) with q = p + floor(o); a tap off island own gets 0.
// The weights of the kept taps are the bilinear ones (not renormalised: callers divide by their
// sum, atlas_wsum).
fn atlas_taps(isl: texture_2d<u32>, p: vec2<i32>, o: vec2<f32>, n: vec2<i32>, own: u32) -> vec4<f32> {
    let f = floor(o);
    let w = o - f;
    let q = p + vec2<i32>(f);
    var r = vec4<f32>((1.0 - w.x) * (1.0 - w.y), w.x * (1.0 - w.y), (1.0 - w.x) * w.y, w.x * w.y);
    if (atlas_isl(isl, q, n) != own) { r.x = 0.0; }
    if (atlas_isl(isl, q + vec2<i32>(1, 0), n) != own) { r.y = 0.0; }
    if (atlas_isl(isl, q + vec2<i32>(0, 1), n) != own) { r.z = 0.0; }
    if (atlas_isl(isl, q + vec2<i32>(1, 1), n) != own) { r.w = 0.0; }
    return r;
}

fn atlas_wsum(w: vec4<f32>) -> f32 {
    return w.x + w.y + w.z + w.w;
}

// Sum of the taps of t weighted by w (from atlas_taps for the same p and o); taps with weight 0 are
// not read, so a tap outside the atlas is never loaded.
fn atlas_tap_sum(t: texture_2d<f32>, p: vec2<i32>, o: vec2<f32>, w: vec4<f32>) -> vec4<f32> {
    let q = p + vec2<i32>(floor(o));
    var v = vec4<f32>(0.0);
    if (w.x > 0.0) { v = v + w.x * textureLoad(t, q, 0); }
    if (w.y > 0.0) { v = v + w.y * textureLoad(t, q + vec2<i32>(1, 0), 0); }
    if (w.z > 0.0) { v = v + w.z * textureLoad(t, q + vec2<i32>(0, 1), 0); }
    if (w.w > 0.0) { v = v + w.w * textureLoad(t, q + vec2<i32>(1, 1), 0); }
    return v;
}

// Normalised island-restricted bilinear sample; fallback when no tap lies on own.
fn atlas_sample(t: texture_2d<f32>, isl: texture_2d<u32>, p: vec2<i32>, o: vec2<f32>,
                n: vec2<i32>, own: u32, fallback: vec4<f32>) -> vec4<f32> {
    let w = atlas_taps(isl, p, o, n, own);
    let ws = atlas_wsum(w);
    if (ws <= 0.0) {
        return fallback;
    }
    return atlas_tap_sum(t, p, o, w) * (1.0 / ws);
}

// Squared distance between two texels, not wrapped.
fn atlas_d2(p: vec2<i32>, c: vec2<i32>) -> i32 {
    let d = p - c;
    return d.x * d.x + d.y * d.y;
}
