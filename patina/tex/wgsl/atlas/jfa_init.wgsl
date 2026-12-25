// atlas_jfa_init: seeds for the atlas jump flood. mode 0: mask >= 0.5 on a covered texel;
// mode 1: mask < 0.5 on a covered texel.
// Non-seeds (-1, -1). Mirror: atlas_jfa in patina/tex/reference/atlas.py.

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let p = vec2<i32>(gid.xy);
    let covered = textureLoad(island_id, p, 0).r != 0u;
    let m = textureLoad(mask, p, 0).r;
    var is_seed = covered && m >= 0.5;
    if (params.mode == 1u) {
        is_seed = covered && !(m >= 0.5);
    }
    var s = vec2<f32>(-1.0, -1.0);
    if (is_seed) {
        s = vec2<f32>(p);
    }
    textureStore(out_dst, p, vec4<f32>(s, 0.0, 0.0));
}
