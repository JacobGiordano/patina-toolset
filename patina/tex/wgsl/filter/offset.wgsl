// offset: wrapped shift of the whole tile by params.shift (fractions of the tile).
// Content moves by +shift: out(p) = x(p - shift * size), read bilinearly.
// Mirror: patina/tex/reference/offset.py.

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let n = vec2<i32>(ctx.size);
    let p = vec2<i32>(gid.xy);
    let o = -params.shift * vec2<f32>(ctx.size);
    store_out(p, sample_off_periodic(x, p, o, n));
}
