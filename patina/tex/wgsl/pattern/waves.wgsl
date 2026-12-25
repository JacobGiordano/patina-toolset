// waves: straight periodic waves along an integer wave vector (kernel of the waves node).
// Mirror: patina/tex/reference/waves.py. The host snaps angle + cycles to params.k and
// computes the edge width (params.edge, cycles) so GPU and numpy see the same numbers.
// #include "lib/pattern.wgsl"

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let n = vec2<i32>(ctx.size);
    let a = exact_phase(params.k.x, i32(gid.x), n.x);
    let b = exact_phase(params.k.y, i32(gid.y), n.y);
    let t = (a + b) + params.phase;
    textureStore(out_out, vec2<i32>(gid.xy), gray4(wave_shape(t, params.shape, params.edge)));
}
