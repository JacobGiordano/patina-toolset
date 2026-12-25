// atlas_bevel_out: bevel_out (distance/bevel_out.wgsl) on the atlas: the distance to the nearest
// texel of the same island outside the mask, not wrapped. Island edges are not mask edges (a UV cut
// is no edge of the surface). No outside texel on the island: 1. Gutter: 0.
// Mirror: atlas_bevel in patina/tex/reference/atlas.py.

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let p = vec2<i32>(gid.xy);
    let c = textureLoad(seeds, p, 0).xy;
    var t = 1.0;
    if (c.x >= 0.0) {
        let w = max(params.width, 1e-6);
        let e = p - vec2<i32>(c);
        t = clamp((sqrt(f32(e.x * e.x + e.y * e.y)) - 0.5) / w, 0.0, 1.0);
    }
    var v = t;
    if (params.profile == 1u) {
        v = t * t * (3.0 - 2.0 * t);
    } else if (params.profile == 2u) {
        v = sqrt(t * (2.0 - t));
    }
    if (textureLoad(island_id, p, 0).r == 0u) {
        v = 0.0;
    }
    textureStore(out_out, p, gray4(v));
}
