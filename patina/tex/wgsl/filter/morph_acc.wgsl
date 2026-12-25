// morph_acc: min/max over the disc rows whose window uses sparse-table level k.
// tk(x) = op over [x, x + span); table rows (dy, w, 0, 0): the row window
// [x - w, x + w] is covered exactly by tk(x - w) and tk(x + w - span + 1).
// has_prev = 1: also combine with prev (the rows of earlier levels).
// See patina/tex/reference/morph.py (morph_groups).
// #include "lib/morph.wgsl"

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let n = vec2<i32>(ctx.size);
    let p = vec2<i32>(gid.xy);
    let count = arrayLength(&table);
    var acc = textureLoad(tk, p, 0);   // replaced by the first row below
    for (var i = 0u; i < count; i++) {
        let e = table[i];
        let dy = i32(e.x);
        let w = i32(e.y);
        let a = load_wrapped(tk, p + vec2<i32>(-w, dy), n);
        let b = load_wrapped(tk, p + vec2<i32>(w - params.span + 1, dy), n);
        let v = morph_op(a, b, params.op);
        if (i == 0u) {
            acc = v;
        } else {
            acc = morph_op(acc, v, params.op);
        }
    }
    if (params.has_prev == 1u) {
        acc = morph_op(acc, textureLoad(prev, p, 0), params.op);
    }
    store_dst(p, acc);
}
