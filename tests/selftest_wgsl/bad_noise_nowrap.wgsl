// TEST ONLY: value noise whose lattice does not wrap (no % freq).
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let s = hash_seed(ctx.seed, params.seed);
    let u = (f32(gid.x) + 0.5) * f32(params.freq) / f32(ctx.size.x);
    let v = (f32(gid.y) + 0.5) * f32(params.freq) / f32(ctx.size.y);
    let i = vec2<u32>(u32(floor(u)), u32(floor(v)));
    let t = vec2<f32>(fade_cubic(fract(u)), fade_cubic(fract(v)));
    let a = u01(hash2(s, i.x, i.y));
    let b = u01(hash2(s, i.x + 1u, i.y));
    let c = u01(hash2(s, i.x, i.y + 1u));
    let d = u01(hash2(s, i.x + 1u, i.y + 1u));
    textureStore(out_out, vec2<i32>(gid.xy), gray4(mix(mix(a, b, t.x), mix(c, d, t.x), t.y)));
}
