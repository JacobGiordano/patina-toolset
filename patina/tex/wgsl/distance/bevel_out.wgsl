// bevel_out: height from the distance to the nearest texel outside the mask.
// t = clamp((d - 0.5) / width, 0, 1) with d in texels (the mask edge lies half a
// texel from the outside texel centre); profile 0 linear, 1 smooth, 2 round
// (quarter circle). Mask with no outside texel: 1 everywhere.
// See patina/tex/reference/jfa.py (bevel).

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let n = vec2<i32>(ctx.size);
    let p = vec2<i32>(gid.xy);
    let c = textureLoad(seeds, p, 0).xy;
    var t = 1.0;
    if (c.x >= 0.0) {
        let w = max(params.width, 1e-6);
        t = clamp((sqrt(f32(seed_d2(p, vec2<i32>(c), n))) - 0.5) / w, 0.0, 1.0);
    }
    var v = t;
    if (params.profile == 1u) {
        v = t * t * (3.0 - 2.0 * t);
    } else if (params.profile == 2u) {
        v = sqrt(t * (2.0 - t));
    }
    textureStore(out_out, p, gray4(v));
}
