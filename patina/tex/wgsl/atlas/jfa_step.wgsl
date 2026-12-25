// atlas_jfa_step: one jump-flooding pass, not wrapped (taps outside the atlas are skipped).
// same_island 1: a candidate seed counts only when it lies on the texel's own island (distance
// within an island); 0: any seed (gutter fill). Rows outer, columns inner, own texel included;
// strictly smaller squared distance wins. Mirror: atlas_jfa in patina/tex/reference/atlas.py.
// #include "lib/atlas.wgsl"

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let n = vec2<i32>(ctx.size);
    let p = vec2<i32>(gid.xy);
    let own = textureLoad(island_id, p, 0).r;
    var best = 2147483647;
    var bs = vec2<f32>(-1.0, -1.0);
    for (var dy = -1; dy <= 1; dy++) {
        for (var dx = -1; dx <= 1; dx++) {
            let q = p + vec2<i32>(dx, dy) * params.step;
            if (q.x < 0 || q.y < 0 || q.x >= n.x || q.y >= n.y) { continue; }
            let c = textureLoad(src, q, 0).xy;
            if (c.x >= 0.0) {
                let ci = vec2<i32>(c);
                if (params.same_island == 1u && textureLoad(island_id, ci, 0).r != own) { continue; }
                let d2 = atlas_d2(p, ci);
                if (d2 < best) {
                    best = d2;
                    bs = c;
                }
            }
        }
    }
    textureStore(out_dst, p, vec4<f32>(bs, 0.0, 0.0));
}
