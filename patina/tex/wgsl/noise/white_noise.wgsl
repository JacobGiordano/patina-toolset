// white_noise: one independent uniform random value per cell of a
// cells x cells grid, nearest lookup (no interpolation).
// Mirror: patina/tex/reference/white_noise.py.

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let c = u32(params.cells);
    let s = hash_seed(ctx.seed, params.seed);
    let u = (f32(gid.x) + 0.5) * f32(c) / f32(ctx.size.x);
    let v = (f32(gid.y) + 0.5) * f32(c) / f32(ctx.size.y);
    let ix = u32(floor(u)) % c;
    let iy = u32(floor(v)) % c;
    textureStore(out_out, vec2<i32>(gid.xy), gray4(u01(hash2(s, ix, iy))));
}
