// bricks, pass 3: the mortar between them, and everything that comes out. Mirror: patina/tex/reference/bricks.py.
// #include "lib/detail.wgsl"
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
    let w = textureLoad(wide, p, 0);
    let t = textureLoad(tight, p, 0);
    let f = params.f;                                              // courses per tile width, about: noise in cells of a course
    // the joint was struck hollow by a tool, and time has worked on it: fuller here, washed out there
    let slow = fr_noise(hash_seed(s, 1u), uv, max(f / 2, 2), 3, 0.5, W);
    let mid = fr_noise(hash_seed(s, 2u), uv, f * 2, 4, 0.55, W);
    let sand = fr_noise(hash_seed(s, 3u), uv, f * 14, 5, 0.85, W);
    let grain = dt_bumps(hash_seed(s, 4u), uv, f * 22, 0.55, W);
    let hole = dt_holes(hash_seed(s, 5u), uv, f * 5, 0.03 + 0.22 * params.aged, W);
    let lip = clamp(2.0 * w.r, 0.0, 1.0);                          // 1 beside a brick, less in the middle of the joint
    var bed = -params.recess - (1.0 - lip * lip) * (0.12 + 0.45 * params.hollow) + (0.25 + 0.5 * params.aged) * slow + (0.10 + 0.30 * params.aged) * mid
              + 0.035 * sand + 0.10 * grain.x * 7.0 / 22.0 * 3.0 - 0.9 * hole.x;
    // smeared over the arris: where the trowel left it
    let over = fr_smooth(0.62 - 0.75 * params.smear, 0.80 - 0.60 * params.smear, 0.5 + 0.9 * fr_noise(hash_seed(s, 6u), uv, f, 6, 0.58, W) + 0.35 * mid);
    let reach = 1.0 - fr_smooth(0.0, 0.35 + 2.4 * params.smear, max(a.g, 0.0) + 0.35 * mid);
    let skim = over * reach * step(0.001, params.smear);
    bed = mix(bed, max(bed, t.g + 0.02 + 0.07 * skim + 0.03 * sand), skim * step(-0.4, a.g));
    // the joint ends at the brick, however far that one lies back; what broke off its rim fills with mortar
    bed -= 3.0 * fr_smooth(0.02, 0.45 + 0.5 * a.a, a.g + 0.12 * mid) * (1.0 - skim) * (1.0 - 0.75 * a.a * step(a.g, 0.9));
    // shrunk away from the brick: a thin dark gap
    let loose = fr_smooth(0.22, 0.34, fr_noise(hash_seed(s, 7u), uv, f, 4, 0.55, W) + 0.30 * params.aged - 0.12) * exp(-pow((a.g + 0.05) / max(0.06, 0.8 / U), 2.0)) * (1.0 - skim);
    bed -= 0.5 * loose;
    let k = 0.7 / U + 0.02;
    let stone = fr_smooth(-k, k, a.r - bed + 0.0) * (1.0 - step(a.g, -0.5));
    let height = max(a.r, bed);
    let hollow = clamp(0.55 * (a.r - t.g) + 0.22 * (a.r - w.g), -0.30, 0.16) * fr_smooth(0.0, 0.5, a.g);
    let clay = clamp(a.b * (1.0 + hollow) - 0.5, 0.0, 1.0);
    let lime = clamp(0.5 + 0.10 * slow + 0.16 * mid + 0.30 * sand + 0.25 * (grain.y - 0.25) - 0.35 * hole.y - 0.6 * loose, 0.0, 1.0);
    let film = clamp(fr_smooth(0.15, 0.75, 0.42 + 0.8 * fr_noise(hash_seed(s, 8u), uv, f, 7, 0.62, W) + 0.30 * exp(-max(a.g, 0.0) / 0.5) - 0.6 * (hollow * 2.0 + 0.1)), 0.0, 1.0);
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
}
