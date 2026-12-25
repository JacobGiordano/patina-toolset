// hist_block: 256-bin histogram of one 16 x 16 block of src over [min, max] (from mm, 1 x 1),
// all data channels pooled. ctx.size = number of blocks; the block's 256 counts go to its own
// 16 x 16 square of dst (bin b at (b % 16, b / 16)). No atomics: one invocation per block,
// a private histogram (internals 3.1). Mirror: histogram() in patina/tex/reference/histogram.py.

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let n = vec2<i32>(textureDimensions(src));
    let m = textureLoad(mm, vec2<i32>(0, 0), 0);
    let spread = m.y - m.x;
    var scale = 0.0;
    if (spread > 0.0) {
        scale = 256.0 / spread;
    }
    var hist: array<u32, 256>;
    for (var k = 0u; k < 256u; k++) {
        hist[k] = 0u;
    }
    let base = vec2<i32>(gid.xy) * 16;
    for (var j = 0; j < 16; j++) {
        for (var i = 0; i < 16; i++) {
            let q = base + vec2<i32>(i, j);
            if (q.x < n.x && q.y < n.y) {
                let v = textureLoad(src, q, 0);
                for (var c = 0u; c < src_channels; c++) {
                    let b = min(u32(floor((v[c] - m.x) * scale)), 255u);
                    hist[b] = hist[b] + 1u;
                }
            }
        }
    }
    for (var k = 0u; k < 256u; k++) {
        let t = base + vec2<i32>(i32(k % 16u), i32(k / 16u));
        textureStore(out_dst, t, vec4<u32>(hist[k], 0u, 0u, 0u));
    }
}
