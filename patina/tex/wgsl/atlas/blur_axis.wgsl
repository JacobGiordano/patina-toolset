// atlas_blur_axis: one pass of the atlas Gaussian along params.axis ((1,0) or (0,1)).
// Normalised convolution: only taps on the centre texel's island count, the sum is divided by
// their weight. Gutter texels (island 0) pass the input through. Taps in `table`.
// Mirror: atlas_blur in patina/tex/reference/atlas.py.
// #include "lib/atlas.wgsl"

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let n = vec2<i32>(ctx.size);
    let p = vec2<i32>(gid.xy);
    let own = textureLoad(island_id, p, 0).r;
    if (own == 0u) {
        store_dst(p, textureLoad(src, p, 0));
        return;
    }
    var acc = vec4<f32>(0.0);
    var wsum = 0.0;
    for (var k = -params.radius; k <= params.radius; k++) {
        let q = p + params.axis * k;
        if (atlas_isl(island_id, q, n) == own) {
            let w = table[u32(k + params.radius)];
            acc += w * textureLoad(src, q, 0);
            wsum += w;
        }
    }
    store_dst(p, acc * (1.0 / wsum));
}
