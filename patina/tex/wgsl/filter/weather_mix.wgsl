// weather, pass 3: the fields whose brightest parts become grime (r) and worn places (g); b = runs, a = drift.
// Mirror: blend() in patina/tex/reference/weather.py.
// #include "lib/fractal.wgsl"

const RING = array<vec2<i32>, 12>(vec2<i32>(2, 0), vec2<i32>(-2, 0), vec2<i32>(0, 2), vec2<i32>(0, -2), vec2<i32>(2, 2), vec2<i32>(-2, 2),
                                  vec2<i32>(2, -2), vec2<i32>(-2, -2), vec2<i32>(4, 0), vec2<i32>(-4, 0), vec2<i32>(0, 4), vec2<i32>(0, -4));     // half steps

// as in weather_field.wgsl
fn wt_pit(p: vec2<i32>) -> f32 {
    let n = vec2<i32>(ctx.size);
    let low = min(textureLoad(b1, wrap_coord2_p2(p + vec2<i32>(0, 4 * params.step), n), 0).r, textureLoad(b1, wrap_coord2_p2(p + vec2<i32>(0, 2 * params.step), n), 0).r);
    return fr_smooth(0.20, 0.50, (textureLoad(mid, vec2<i32>(0, 0), 0).x - low) / max(textureLoad(lv, vec2<i32>(0, 0), 0).y, 1e-6));
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let p = vec2<i32>(gid.xy);
    let n = vec2<i32>(ctx.size);
    let uv = texel_uv(gid.xy, ctx.size);
    let g = textureLoad(geo, p, 0);
    let q = max(textureLoad(lv, vec2<i32>(0, 0), 0).x, 1e-6);
    let s = hash_seed(ctx.seed, params.seed);
    let hollow = g.x / (abs(g.x) + q);                          // -1 on edges and bumps, 1 in cracks and pits
    let low = g.y / (abs(g.y) + q);
    var own = 0.5;
    if (params.has_id != 0u) {
        // a unit's own share of the dirt ends before its border: the joint between two units is one piece of mortar
        let ident = textureLoad(id, p, 0).r;
        var same = 0.0;
        for (var k = 0; k < 12; k++) {
            let o = RING[k] * params.step / 2;
            same += select(0.0, 1.0 / 12.0, textureLoad(id, wrap_coord2_p2(p + o, n), 0).r == ident);
        }
        own = 0.5 + (u01(hash2(hash_seed(s, 9u), ident, 0u)) - 0.5) * fr_smooth(0.55, 1.0, same);
    }
    // broad patches with torn borders: the coordinates of the big noise are pushed by the small one
    let push = vec2<f32>(fr_noise(hash_seed(s, 3u), uv, 6, 5, 0.62, f32(ctx.size.x)), fr_noise(hash_seed(s, 4u), uv, 6, 5, 0.62, f32(ctx.size.x)));
    let patch_ = fr_noise(hash_seed(s, 5u), uv + 0.10 * push, 2, 9, 0.66, f32(ctx.size.x));
    let speck = fr_noise(hash_seed(s, 6u), uv, 48, 4, 0.8, f32(ctx.size.x));
    let stretch = fr_noise2(hash_seed(s, 7u), uv, vec2<i32>(24, 3), 5, 0.7, f32(ctx.size.x));
    // the runs wander a little and thin out in stretches
    let sway = params.sway * fr_noise2(hash_seed(s, 8u), uv, vec2<i32>(max(params.f_run / 6, 3), 9), 5, 0.6, f32(ctx.size.x));
    let sx = f32(p.x) + sway;
    let x0 = i32(floor(sx));
    let fx = sx - floor(sx);
    let wet = mix(textureLoad(fall, vec2<i32>(wrap_coord(x0, n.x), p.y), 0).rb,
                  textureLoad(fall, vec2<i32>(wrap_coord(x0 + 1, n.x), p.y), 0).rb, fx);
    let streak = wet.x * clamp(0.75 + 0.9 * stretch + 0.5 * speck, 0.0, 1.0);
    let wash = wet.y * clamp(0.50 + 1.1 * stretch + 0.7 * speck, 0.0, 1.0);
    let runs = clamp((streak + 0.7 * wash * (1.0 - streak)) * (1.0 - 0.85 * wt_pit(p)), 0.0, 1.0);
    // no joint is dirty all along and no edge rubbed all along: both come in patches of their own
    let here = fr_smooth(-0.14, 0.18, fr_noise(hash_seed(s, 13u), uv, 4, 5, 0.6, f32(ctx.size.x)));
    let there = fr_smooth(-0.14, 0.18, fr_noise(hash_seed(s, 14u), uv, 5, 5, 0.6, f32(ctx.size.x)));
    let dirt = 1.3 * patch_ + params.settle * (0.55 * hollow + 0.35 * low) * (0.15 + 0.85 * here) + 0.30 * (own - 0.5) + 0.25 * runs + 0.22 * speck
               + 0.10 * stretch;
    let rub = -(0.75 * hollow + 0.5 * low) * (0.10 + 0.90 * there) + 1.5 * fr_noise(hash_seed(s, 10u), uv, 6, 7, 0.7, f32(ctx.size.x))
              + 0.25 * speck + 0.35 * there;
    let drift = clamp(0.5 + 1.0 * fr_noise(hash_seed(s, 11u), uv + 0.06 * push, 2, 6, 0.55, f32(ctx.size.x)) + 0.12 * stretch, 0.0, 1.0);
    textureStore(out_dst, p, vec4<f32>(dirt, rub, runs, drift));
}
