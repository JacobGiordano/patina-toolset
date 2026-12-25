// TEST ONLY: a box blur that clamps at the border instead of wrapping.
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let n = vec2<i32>(ctx.size);
    let p = vec2<i32>(gid.xy);
    var acc = 0.0;
    for (var k = -params.radius; k <= params.radius; k++) {
        acc += load_clamped(x, p + vec2<i32>(k, 0), n).r;
    }
    textureStore(out_out, p, gray4(acc / f32(2 * params.radius + 1)));
}
