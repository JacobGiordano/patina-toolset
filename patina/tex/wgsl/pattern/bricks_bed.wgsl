// bricks, pass 3: the mortar between them, and everything that comes out. Mirror: patina/tex/reference/bricks.py.
// #include "lib/detail.wgsl"

// sand, packed: x = height of the grain here (about -0.5..0.5), y = its own number 0..1. Finer than the texels it fades out
fn sand_at(key: u32, uv: vec2<f32>, n: i32, W: f32) -> vec2<f32> {
    let seen = clamp(1.6 - 2.0 * f32(n) / W, 0.0, 1.0);
    if (seen <= 0.0) { return vec2<f32>(0.0, 0.5); }
    let x = uv * f32(n); let i = vec2<i32>(floor(x)); let f = x - floor(x);
    var top = -1.0; var own = 0.5;
    for (var gy = -1; gy <= 1; gy++) { for (var gx = -1; gx <= 1; gx++) {
        let h = hash2(key, u32(wrap_coord(i.x + gx, n)), u32(wrap_coord(i.y + gy, n)));
        let d = f - vec2<f32>(f32(gx) + u01(hash2(h, 0u, 0u)), f32(gy) + u01(hash2(h, 1u, 0u)));
        let big = u01(hash2(h, 2u, 0u));
        let z = 0.35 + 0.65 * big - dot(d, d) * (2.6 - 1.4 * big);
        if (z > top) { top = z; own = u01(hash2(h, 3u, 0u)); }
    } }
    return vec2<f32>(seen * (max(top, -0.2) - 0.45), mix(0.5, own, seen));
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let p = vec2<i32>(gid.xy);
    let uv = texel_uv(gid.xy, ctx.size);
    let W = f32(ctx.size.x);
    let U = params.size / 7.0;
    let s = hash_seed(hash_seed(ctx.seed, params.seed), 31u);
    let a = textureLoad(src, p, 0);
    let m = textureLoad(more, p, 0);
    let g = textureLoad(grain, p, 0);
    let w = textureLoad(wide, p, 0);
    let t = textureLoad(tight, p, 0);
    let f = params.f;                                              // courses per tile width, about: noise in cells of a course
    // what a whole stretch of wall has in common: more mortar on it here, darker there
    let area = fr_noise(hash_seed(s, 10u), uv, max(f / 7, 1), 3, 0.6, W);
    let slow = fr_noise(hash_seed(s, 1u), uv, max(f / 2, 2), 3, 0.5, W);
    let mid = fr_noise(hash_seed(s, 2u), uv, f * 2, 5, 0.6, W);
    let lump = fr_noise(hash_seed(s, 3u), uv, f * 9, 6, 0.75, W);
    let g1 = sand_at(hash_seed(s, 4u), uv, f * 46, W);             // 2 mm
    let g2 = sand_at(hash_seed(s, 9u), uv, f * 95, W);             // 1 mm
    let bare = fr_smooth(-0.25, 0.45, slow + mid + 0.6 * lump);         // here the sand is washed free, there the cement skin still covers it
    let sand = (0.012 + 0.05 * bare) * g1.x + 0.03 * g2.x + 0.11 * lump;
    let hole = dt_holes(hash_seed(s, 5u), uv, f * 11, 0.03 + 0.25 * params.aged, W);
    // it clings to the bricks and sinks towards the middle of the joint, struck hollow by a tool; time has worked on it
    let out_ = max(-a.g, 0.0);
    let sink = fr_smooth(-0.25, 0.55, out_ + 0.10 * mid);
    let lip = clamp(2.0 * w.r, 0.0, 1.0);                          // 1 beside a brick, less in the middle of the joint
    var bed = -params.recess * mix(0.45, 1.0, sink) - (1.0 - lip * lip) * (0.08 + 0.45 * params.hollow) + (0.15 + 0.35 * params.aged) * (slow + 0.5 * area) + (0.10 + 0.35 * params.aged) * mid + sand;
    // smeared over the arris: where the trowel left it, more on some stretches of the wall than on others
    let over = fr_smooth(0.62 - 0.75 * params.smear, 0.80 - 0.60 * params.smear, 0.5 + 0.8 * fr_noise(hash_seed(s, 6u), uv, f, 6, 0.6, W) + 0.35 * mid + 0.7 * area);
    let reach = 1.0 - fr_smooth(0.0, 0.30 + 2.6 * params.smear, max(a.g, 0.0) + (0.25 + 1.2 * params.smear) * (mid + 0.5 * lump));
    let skim = over * reach * step(0.001, params.smear);
    bed = mix(bed, max(bed, t.g + 0.10 * skim + 0.8 * sand), skim * step(-0.4, a.g));
    // the joint ends at the brick, however far that one lies back; where a piece was missing when it was laid, the joint fills the gap
    bed -= 3.0 * fr_smooth(0.05, 0.6 + 0.4 * a.a, a.g + 0.15 * mid) * (1.0 - fr_smooth(0.0, 0.4, skim)) * (1.0 - g.a);
    // where the brick ends and the mortar begins, before holes are dug: a hole in the joint shows mortar, not brick
    let k = 0.7 / U + 0.05;
    let stone = fr_smooth(-k, k, a.r - bed) * (1.0 - fr_smooth(0.35, 0.7, out_));
    bed -= 0.45 * hole.x;
    // shrunk away from the brick: a thin dark gap
    let loose = fr_smooth(0.22, 0.34, fr_noise(hash_seed(s, 7u), uv, f, 4, 0.55, W) + 0.30 * params.aged - 0.12) * exp(-pow((a.g + 0.05) / max(0.06, 0.8 / U), 2.0)) * (1.0 - skim);
    bed -= 0.35 * loose;
    let soft = 0.10;
    let q = max(soft - abs(a.r - bed), 0.0) / soft;
    let height = max(a.r, bed) + 0.25 * soft * q * q;
    let hollow = clamp(0.55 * (a.r - t.g) + 0.22 * (a.r - w.g), -0.30, 0.16) * fr_smooth(0.0, 0.5, a.g);
    let clay = clamp(a.b * (1.0 + hollow) - 0.5 + 0.10 * area, 0.0, 1.0);
    let rim = exp(-out_ / 0.22) * (1.0 - skim);
    let lime = clamp(0.5 + 0.10 * area + 0.10 * slow + 0.16 * mid + 0.20 * lump + (0.04 + 0.12 * bare) * g1.x + 0.10 * (g1.y - 0.5) * (0.3 + bare) + 0.07 * (g2.y - 0.5) + 0.06 * g2.x - 0.13 * hole.y - 0.4 * loose - 0.10 * rim, 0.0, 1.0);
    // dust and lime on the bricks: at their borders, in what lies deep, in patches
    let near = exp(-max(a.g, 0.0) / (0.30 + 1.2 * params.smear));
    let field = -0.02 + 0.45 * params.smear + 0.12 * params.aged + 0.85 * fr_noise(hash_seed(s, 8u), uv, f, 9, 0.72, W) + 0.35 * area + (0.30 + 0.35 * params.smear) * near + 0.34 * m.a - 1.8 * hollow;
    let film = clamp(0.85 * fr_smooth(0.44, 0.60, field) + 0.15 * fr_smooth(0.1, 0.7, field), 0.0, 1.0);
    let id = textureLoad(number, p, 0).r;
    textureStore(out_height, p, gray4(height / 7.0));
    textureStore(out_id, p, vec4<u32>(select(0u, id, stone > 0.5), 0u, 0u, 0u));
    textureStore(out_piece, p, vec4<u32>(id, 0u, 0u, 0u));
    textureStore(out_brick, p, gray4(stone));
    textureStore(out_tone, p, gray4(mix(lime, clay, stone)));
    textureStore(out_core, p, gray4(m.r));
    textureStore(out_band, p, gray4(m.g));
    textureStore(out_spots, p, gray4(m.b));
    textureStore(out_holes, p, gray4(mix(max(hole.y, clamp(loose, 0.0, 1.0)), m.a, stone)));
    textureStore(out_chip, p, gray4(a.a * stone));
    textureStore(out_film, p, gray4(film));
    textureStore(out_mottle, p, gray4(mix(clamp(0.5 + 0.8 * mid, 0.0, 1.0), g.r, stone)));
    textureStore(out_speck, p, gray4(mix(g1.y, g.g, stone)));
}
