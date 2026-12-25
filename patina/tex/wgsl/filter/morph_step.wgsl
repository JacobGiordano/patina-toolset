// morph_step: next level of the horizontal sparse table.
// dst(x) = op(src(x), src(x + step)): if src(x) is the min/max over [x, x + step),
// dst(x) is the min/max over [x, x + 2 step). Wrapped. See patina/tex/reference/morph.py.
// #include "lib/morph.wgsl"

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let n = vec2<i32>(ctx.size);
    let p = vec2<i32>(gid.xy);
    let a = textureLoad(src, p, 0);
    let b = load_wrapped(src, p + vec2<i32>(params.step, 0), n);
    store_dst(p, morph_op(a, b, params.op));
}
