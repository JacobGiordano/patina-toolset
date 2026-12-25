// stack_hnorm: (h - lo) / (hi - lo) with (lo, hi) from a 1 x 1 Vec2 (the height range);
// 0 when the height is flat. Mirror: stack_hnorm() in patina/tex/reference/stack.py.

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let p = vec2<i32>(gid.xy);
    let r = textureLoad(mm, vec2<i32>(0, 0), 0).xy;
    let d = r.y - r.x;
    var v = 0.0;
    if (d > 0.0) { v = clamp((textureLoad(h, p, 0).r - r.x) / d, 0.0, 1.0); }
    textureStore(out_dst, p, gray4(v));
}
