// mirror: params.axis 0 = x, 1 = y, 2 = both; params.mode 0 = half, 1 = flip.
// half: one half of the tile is reflected onto the other, so the result is
// symmetric and still wraps (the reflected half meets the source half at the
// centre line and at the tile border). flip: the whole tile is flipped.
// params.other_half (half mode): keep the right / bottom half as the source.
// Mirror: patina/tex/reference/mirror.py.

fn mirror_index(i: i32, n: i32, mode: u32, other: u32) -> i32 {
    if (mode == 1u) {
        return n - 1 - i;
    }
    if (other == 1u) {
        return select(n - 1 - i, i, i >= n / 2);
    }
    return select(n - 1 - i, i, i < n / 2);
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let n = vec2<i32>(ctx.size);
    let p = vec2<i32>(gid.xy);
    var s = p;
    if (params.axis == 0u || params.axis == 2u) {
        s.x = mirror_index(p.x, n.x, params.mode, params.other_half);
    }
    if (params.axis == 1u || params.axis == 2u) {
        s.y = mirror_index(p.y, n.y, params.mode, params.other_half);
    }
    store_out(p, load_wrapped(x, s, n));
}
