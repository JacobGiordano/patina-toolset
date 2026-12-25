// weather, last pass: cut the fields at their quantiles (gl: grime's, wl: worn's low and high value).
// Mirror: weather() in patina/tex/reference/weather.py.
// #include "lib/fractal.wgsl"

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let p = vec2<i32>(gid.xy);
    let f = textureLoad(src, p, 0);
    let a = textureLoad(gl, vec2<i32>(0, 0), 0).xy;
    let b = textureLoad(wl, vec2<i32>(0, 0), 0).xy;
    var grime = 0.0;
    var worn = 0.0;
    if (params.amount > 0.0) { grime = fr_smooth(a.x, max(a.y, a.x + 1e-4), f.x); }
    if (params.wear > 0.0) { worn = fr_smooth(b.x, max(b.y, b.x + 1e-4), f.y); }
    textureStore(out_grime, p, gray4(grime));
    textureStore(out_worn, p, gray4(worn));
    textureStore(out_runs, p, gray4(f.z));
    textureStore(out_drift, p, gray4(f.w));
}
