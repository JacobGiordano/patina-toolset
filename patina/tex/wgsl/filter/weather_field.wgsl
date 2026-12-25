// weather, pass 2: sources of the runs and the fields that are cut at a quantile later.
// geo from weather_geo, lv = the 70 % and 98 % quantiles of |h - b2|. Mirror: field() in patina/tex/reference/weather.py.
// #include "lib/fractal.wgsl"

// 0..1: how much a texel lies at the back of a deep opening: far behind the wall's front (its middle height), here and a little further
// down. Mirror: pit().
fn wt_pit(p: vec2<i32>) -> f32 {
    let n = vec2<i32>(ctx.size);
    let low = min(textureLoad(b1, wrap_coord2_p2(p + vec2<i32>(0, 4 * params.step), n), 0).r, textureLoad(b1, wrap_coord2_p2(p + vec2<i32>(0, 2 * params.step), n), 0).r);
    return fr_smooth(0.20, 0.50, (textureLoad(mid, vec2<i32>(0, 0), 0).x - low) / max(textureLoad(lv, vec2<i32>(0, 0), 0).y, 1e-6));
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let p = vec2<i32>(gid.xy);
    let uv = texel_uv(gid.xy, ctx.size);
    let g = textureLoad(geo, p, 0);
    let l = textureLoad(lv, vec2<i32>(0, 0), 0);
    let q = max(l.x, 1e-6);
    let W = f32(ctx.size.x);
    let s = hash_seed(ctx.seed, params.seed);
    // a ledge stands out against the small relief round it. Rain that drips off the head of a deep opening does not reach its back
    let ledge = fr_smooth(0.33, 0.68, g.z / (g.z + q)) * (1.0 - wt_pit(p));
    let start = fr_smooth(-0.22, 0.25, fr_noise(hash_seed(s, 1u), uv, max(params.f_run / 6, 2), 4, 0.8, W));
    // columns: their own length, in bundles; and a broad stain that soaks in below the ledge
    let col = vec2<f32>(uv.x, 0.0);
    let c = clamp(0.5 + 1.1 * fr_noise(hash_seed(s, 2u), col, max(params.f_run / 4, 2), 4, 0.95, W), 0.0, 1.0);
    let damp = clamp(0.33 + 2.6 * fr_noise(hash_seed(s, 12u), col, max(params.f_run / 16, 3), 5, 0.6, W), 0.02, 1.0);
    let reach = params.length * 0.8;
    textureStore(out_dst, p, vec4<f32>(ledge * start, 1.0 / max(reach * (0.15 + 1.7 * c * c), 0.5),
                                       ledge * damp, 1.0 / max(reach * (0.08 + 0.55 * damp), 0.5)));
}
