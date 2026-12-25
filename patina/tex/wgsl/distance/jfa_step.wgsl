// jfa_step: one jump-flooding pass with params.step. Looks at the 3 x 3 texels
// p + (dx, dy) * step (rows outer, columns inner, own texel included) and keeps the
// nearest seed (strictly smaller squared periodic distance wins; ties keep the
// earlier one). See patina/tex/reference/jfa.py.

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let n = vec2<i32>(ctx.size);
    let p = vec2<i32>(gid.xy);
    var best = 2147483647;
    var bs = vec2<f32>(-1.0, -1.0);
    for (var dy = -1; dy <= 1; dy++) {
        for (var dx = -1; dx <= 1; dx++) {
            let c = load_wrapped(src, p + vec2<i32>(dx, dy) * params.step, n).xy;
            if (c.x >= 0.0) {
                let d2 = seed_d2(p, vec2<i32>(c), n);
                if (d2 < best) {
                    best = d2;
                    bs = c;
                }
            }
        }
    }
    textureStore(out_dst, p, vec4<f32>(bs, 0.0, 0.0));
}
