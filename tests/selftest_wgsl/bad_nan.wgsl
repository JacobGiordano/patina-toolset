// TEST ONLY: finite input in [0, 1], NaN output (square root of a negative number).
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let n = vec2<i32>(ctx.size);
    let p = vec2<i32>(gid.xy);
    let v = load_wrapped(x, p, n).r;
    textureStore(out_out, p, gray4(sqrt(-1.0 - v)));
}
