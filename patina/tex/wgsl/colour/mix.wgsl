// mix: a * (1 - t) + b * t per channel (t is Gray). Polymorphic (a, b Gray or Color -> the wider).
// Mirror: mix() in patina/tex/reference/colour.py.

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let p = vec2<i32>(gid.xy);
    let t = fetch_t(p).x;
    store_out(p, fetch_a(p) * (1.0 - t) + fetch_b(p) * t);
}
