// grayscale: Rec. 709 luminance of linear RGB (common.wgsl luminance()).
// Mirror: grayscale() in patina/tex/reference/colour.py.

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let p = vec2<i32>(gid.xy);
    textureStore(out_out, p, gray4(luminance(textureLoad(x, p, 0).rgb)));
}
