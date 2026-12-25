// rotate90: params.turns quarter turns clockwise (as seen on screen, y down).
// Square tiles only. Mirror: patina/tex/reference/rotate90.py.

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let n = vec2<i32>(ctx.size);
    let p = vec2<i32>(gid.xy);
    let m = n.x - 1;
    let t = wrap_coord(params.turns, 4);
    var s = p;
    if (t == 1) {
        s = vec2<i32>(p.y, m - p.x);
    } else if (t == 2) {
        s = vec2<i32>(m - p.x, m - p.y);
    } else if (t == 3) {
        s = vec2<i32>(m - p.y, p.x);
    }
    store_out(p, load_wrapped(x, s, n));
}
