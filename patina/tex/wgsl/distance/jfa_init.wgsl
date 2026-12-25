// jfa_init: seed coordinates. seed_off 0 ("on"): seeds where mask >= 0.5;
// seed_off 1 ("off"): seeds where mask < 0.5. Non-seeds get (-1, -1).
// Coordinates are stored as floats (exact below 2^24). See patina/tex/reference/jfa.py.

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let p = vec2<i32>(gid.xy);
    let m = textureLoad(mask, p, 0).r;
    var is_seed = m >= 0.5;
    if (params.seed_off == 1u) {
        is_seed = !(m >= 0.5);
    }
    var s = vec2<f32>(-1.0, -1.0);
    if (is_seed) {
        s = vec2<f32>(p);
    }
    textureStore(out_dst, p, vec4<f32>(s, 0.0, 0.0));
}
