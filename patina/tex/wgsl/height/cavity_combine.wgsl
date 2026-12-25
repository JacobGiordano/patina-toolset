// cavity_combine: out = clamp(1 - strength * max(b - h, 0)), b = blur(h, radius).
// See patina/tex/reference/blurred.py.

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let p = vec2<i32>(gid.xy);
    let c = max(textureLoad(b, p, 0).r - textureLoad(h, p, 0).r, 0.0);
    textureStore(out_dst, p, gray4(clamp(1.0 - params.strength * c, 0.0, 1.0)));
}
