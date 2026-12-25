// atlas_slope_grad: gradient of `src` per metre (+x right, +y down the image): central
// differences where both neighbours lie on the texel's island, one-sided where one does, 0
// where none does. Mirror: atlas_grad in patina/tex/reference/atlas.py.
// #include "lib/atlas.wgsl"

fn agrad(p: vec2<i32>, e: vec2<i32>, n: vec2<i32>, own: u32, h0: f32) -> f32 {
    let a = atlas_isl(island_id, p + e, n) == own;
    let b = atlas_isl(island_id, p - e, n) == own;
    if (a && b) {
        return (textureLoad(src, p + e, 0).r - textureLoad(src, p - e, 0).r) * 0.5;
    }
    if (a) {
        return textureLoad(src, p + e, 0).r - h0;
    }
    if (b) {
        return h0 - textureLoad(src, p - e, 0).r;
    }
    return 0.0;
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let n = vec2<i32>(ctx.size);
    let p = vec2<i32>(gid.xy);
    let own = textureLoad(island_id, p, 0).r;
    var g = vec2<f32>(0.0);
    if (own != 0u) {
        let h0 = textureLoad(src, p, 0).r;
        g = vec2<f32>(agrad(p, vec2<i32>(1, 0), n, own, h0), agrad(p, vec2<i32>(0, 1), n, own, h0))
            * ctx.texel_density;
    }
    textureStore(out_dst, p, vec4<f32>(g, 0.0, 0.0));
}
