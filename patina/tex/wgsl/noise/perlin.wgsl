// perlin: periodic 2D gradient noise on an integer lattice (freq cells per tile).
// Mirror: patina/tex/reference/perlin.py. Output 0.5 + n / sqrt(2), in [0, 1].
// Version 2: the lattice is shifted by a per-stream sub-cell offset
// (noise_lattice_offset), so perlin nodes at related frequencies do not share
// lattice lines and the tile border is not a lattice line.
// The lattice stays axis-aligned (only fbm uses the tilted one).
// #include "lib/noise.wgsl"

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let f = u32(params.freq);
    let s = hash_seed(ctx.seed, params.seed);
    // Lattice coordinates of the texel centre (internals 3.2).
    let o = noise_lattice_offset(s);
    let c = vec2<f32>(
        (f32(gid.x) + 0.5) * f32(f) / f32(ctx.size.x) + o.x,
        (f32(gid.y) + 0.5) * f32(f) / f32(ctx.size.y) + o.y);
    let n = noise_perlin_at(s, c, f);
    textureStore(out_out, vec2<i32>(gid.xy), gray4(0.5 + n * 0.70710678));
}
