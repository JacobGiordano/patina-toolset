// jfa_distance: distance to the nearest seed in tile widths. No seed anywhere:
// sqrt(0.5), the farthest a point can be on a periodic tile.
// See patina/tex/reference/jfa.py (distance).

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let n = vec2<i32>(ctx.size);
    let p = vec2<i32>(gid.xy);
    let c = textureLoad(seeds, p, 0).xy;
    var d = 0.70710677;
    if (c.x >= 0.0) {
        d = sqrt(f32(seed_d2(p, vec2<i32>(c), n))) / f32(n.x);
    }
    textureStore(out_out, p, gray4(d));
}
