// colonies cover, per 16 x 16 block: 256 integer bins, 0..253 count G = A / B (the outline level
// at which the texel would just be inside) over [-0.5, 1.5], bin 254 the density sum in 1/64
// (64 per texel without density). With a gate (porosity's grain field), texels in a gap count
// as never inside. ctx.size = number of blocks; the block's bins go to its own
// 16 x 16 square of dst (bin b at (b % 16, b / 16)), summed by hist_reduce. No atomics.
// Mirror: cover_histogram() in patina/tex/reference/colonies.py.

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let n = vec2<i32>(textureDimensions(a));
    var hist: array<u32, 256>;
    for (var k = 0u; k < 256u; k++) {
        hist[k] = 0u;
    }
    let base = vec2<i32>(gid.xy) * 16;
    var dsum = 0u;
    for (var j = 0; j < 16; j++) {
        for (var i = 0; i < 16; i++) {
            let q = base + vec2<i32>(i, j);
            if (q.x < n.x && q.y < n.y) {
                let B = textureLoad(aux, q, 0).x;
                var G = -0.5;
                if (B > 1e-4) {
                    G = textureLoad(a, q, 0).r / max(B, 1e-4);
                }
                if (params.has_gate == 1u && textureLoad(gate, q, 0).r <= 0.0) {
                    G = -0.5;                  // in a gap between porosity's grains
                }
                G = clamp(G, -0.5, 1.5);
                let b = min(u32(floor((G + 0.5) * 127.0)), 253u);
                hist[b] = hist[b] + 1u;
                if (params.has_density == 1u) {
                    dsum = dsum + u32(floor(clamp(textureLoad(density, q, 0).r, 0.0, 1.0) * 64.0 + 0.5));
                } else {
                    dsum = dsum + 64u;
                }
            }
        }
    }
    hist[254] = dsum;
    for (var k = 0u; k < 256u; k++) {
        let t = base + vec2<i32>(i32(k % 16u), i32(k / 16u));
        textureStore(out_dst, t, vec4<u32>(hist[k], 0u, 0u, 0u));
    }
}
