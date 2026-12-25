// stack_occlude: a * (1 - clamp(b, 0, 1)); what is left of a layer's coverage a under a later
// layer of coverage b (layer statistics). Mirror: stack_occlude() in patina/tex/reference/stack.py.

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let p = vec2<i32>(gid.xy);
    let va = textureLoad(a, p, 0).r;
    let vb = clamp(textureLoad(b, p, 0).r, 0.0, 1.0);
    textureStore(out_out, p, gray4(va * (1.0 - vb)));
}
