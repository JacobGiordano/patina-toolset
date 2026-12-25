// stack_mix: one channel of a layer over the stack: below + alpha * weight * (c - below), with
// c = top (mode 0, normal) or below * top (mode 1, multiply: stains and tints).
// Polymorphic (Gray or Color). Mirror: stack_mix() in patina/tex/reference/stack.py.

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let p = vec2<i32>(gid.xy);
    let b = fetch_below(p);
    var t = fetch_top(p);
    if (params.mode == 1u) {
        t = b * t;
    }
    let a = textureLoad(alpha, p, 0).r * params.weight;
    store_out(p, b + a * (t - b));
}
