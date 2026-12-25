// slope_grad: central-difference gradient of `src` in tile units (+x right, +y down).
// See patina/tex/reference/slope_blur.py (slope_grad).

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let n = vec2<i32>(ctx.size);
    let p = vec2<i32>(gid.xy);
    let half_n = 0.5 * f32(n.x);
    let gx = (load_wrapped(src, p + vec2<i32>(1, 0), n).r - load_wrapped(src, p + vec2<i32>(-1, 0), n).r) * half_n;
    let gy = (load_wrapped(src, p + vec2<i32>(0, 1), n).r - load_wrapped(src, p + vec2<i32>(0, -1), n).r) * half_n;
    textureStore(out_dst, p, vec4<f32>(gx, gy, 0.0, 0.0));
}
