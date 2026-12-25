// stack_hrange: height normalised to a fixed range, material(height_range=(lo, hi)):
// clamp((h - lo) / (hi - lo), 0, 1). The compiler and the expansion guarantee hi > lo.
// Mirror: stack_hrange() in patina/tex/reference/stack.py.

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let p = vec2<i32>(gid.xy);
    let d = max(params.hi - params.lo, 1e-12);
    let v = clamp((textureLoad(h, p, 0).r - params.lo) / d, 0.0, 1.0);
    textureStore(out_out, p, gray4(v));
}
