// mod: floor modulo, x - by * floor(x / by), per channel (0 <= out < by, also for negative x).
// Polymorphic (Numeric -> Like(x)). Mirror: mod() in patina/tex/reference/arith.py.

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let p = vec2<i32>(gid.xy);
    let v = fetch_x(p);
    let m = params.by;
    store_out(p, v - m * floor(v / m));
}
