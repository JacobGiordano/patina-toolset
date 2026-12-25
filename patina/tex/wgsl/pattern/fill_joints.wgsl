// fill_joints, main pass: mortar as a rough surface of its own; where it is higher than the stones it shows. Mirror and full description:
// patina/tex/reference/fill_joints.py. Lengths in u = size / 11, heights in size / 176. dst: height of both, height of the mortar alone,
// shade of the mortar, stone (0..1); more: film, holes.
// #include "lib/detail.wgsl"

const G: f32 = 2.1;

// Sand: domes of every size on a jittered lattice of n x n cells. x = height in cells, y = its own number.
fn fj_sand(key: u32, x: vec2<f32>, n: i32) -> vec2<f32> {
    let i = vec2<i32>(floor(x));
    let f = x - floor(x);
    var best = vec2<f32>(0.0, 0.5);
    for (var gy = -1; gy <= 1; gy++) {
        for (var gx = -1; gx <= 1; gx++) {
            let h = hash2(key, u32(wrap_coord(i.x + gx, n)), u32(wrap_coord(i.y + gy, n)));
            let r = 0.25 + 0.55 * u01(hash2(h, 2u, 0u)) * u01(hash2(h, 6u, 0u));
            let d = f - vec2<f32>(f32(gx) + u01(hash2(h, 0u, 0u)), f32(gy) + u01(hash2(h, 1u, 0u)));
            let q = 1.0 - dot(d, d) / (r * r);
            if (q <= 0.0) { continue; }
            let z = sqrt(q) * r * 1.4;
            if (z > best.x) { best = vec2<f32>(z, u01(hash2(h, 5u, 0u))); }
        }
    }
    return best;
}

// Shrinkage cracks: distance between the nearest two points of a jittered lattice, a net.
fn fj_net(key: u32, x: vec2<f32>, n: i32) -> f32 {
    let i = vec2<i32>(floor(x));
    let f = x - floor(x);
    var d1 = 9.0;
    var d2 = 9.0;
    for (var gy = -1; gy <= 1; gy++) {
        for (var gx = -1; gx <= 1; gx++) {
            let h = hash2(key, u32(wrap_coord(i.x + gx, n)), u32(wrap_coord(i.y + gy, n)));
            let r = length(f - vec2<f32>(f32(gx) + u01(hash2(h, 0u, 0u)), f32(gy) + u01(hash2(h, 1u, 0u))));
            if (r < d1) { d2 = d1; d1 = r; } else { d2 = min(d2, r); }
        }
    }
    return d2 - d1;
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let p = vec2<i32>(gid.xy);
    let n = vec2<i32>(ctx.size);
    let uv = texel_uv(gid.xy, ctx.size);
    let W = f32(ctx.size.x);
    let U = params.size / 11.0;
    let f = params.f;                                  // cells of 16 u per tile
    let s = hash_seed(ctx.seed, params.seed);
    let stone = 176.0 * textureLoad(stones, p, 0).r;
    let round = 176.0 * textureLoad(soft, p, 0).r;
    // texels to the outline of the nearest stone, in u, above 0 on the stone
    let q = vec2<i32>(textureLoad(near, p, 0).rg);
    var bd = -40.0;
    if (q.x >= 0) {
        let away = sqrt(f32(seed_d2(p, q, n)));
        bd = select(0.5 - away, away + 0.5, textureLoad(pieces, p, 0).r != 0u) / U;
    }
    let w1 = G * fr_noise(hash_seed(s, 1u), uv, f * 2, 3, 0.5, W);
    let w2 = G * fr_noise(hash_seed(s, 2u), uv, f * 2, 3, 0.5, W);
    let w3 = G * fr_noise(hash_seed(s, 3u), uv, f * 10, 4, 0.6, W);
    let w4 = G * fr_noise(hash_seed(s, 4u), uv, f * 10, 4, 0.6, W);
    let ml = G * fr_noise(hash_seed(s, 5u), uv, f, 3, 0.5, W);
    let mt = G * fr_noise(hash_seed(s, 6u), uv, f * 3, 4, 0.5, W);
    let mf = G * fr_noise(hash_seed(s, 7u), uv, f * 8, 6, 0.62, W);
    let trowel = G * fr_noise2(hash_seed(s, 8u), uv, vec2<i32>(f * 3, f * 9), 5, 0.6, W);
    let mg = dt_pink(hash_seed(s, 9u), uv, params.grains, W);
    // here the skin is gone and the sand shows, there it is trowelled smooth
    let bare = params.sandy * 2.0 * fr_smooth(-0.35, 0.45, G * fr_noise(hash_seed(s, 10u), uv, f * 2, 4, 0.5, W) + 0.3 * mf);
    let jig = vec2<f32>(fr_noise(hash_seed(s, 11u), uv, params.grains * 2, 2, 0.5, W), fr_noise(hash_seed(s, 12u), uv, params.grains * 2, 2, 0.5, W));
    let g1 = fj_sand(hash_seed(s, 13u), uv * f32(params.grains) + 0.5 * jig, params.grains);
    let m2 = i32(f32(params.grains) * 2.7);
    let g2 = fj_sand(hash_seed(s, 14u), uv * f32(m2) + 0.5 * jig, m2);
    // hair cracks: a net, open in some stretches, closed in most
    let nc = f * 2;
    let net = fj_net(hash_seed(s, 15u), uv * f32(nc) + vec2<f32>(0.16 * w1 + 0.06 * w3, 0.16 * w2 + 0.06 * w4), nc);
    let crack = max(0.0, 1.0 - net * (38.0 + 26.0 * w4)) * fr_smooth(0.75 - 0.95 * params.cracks, 1.15 - 0.95 * params.cracks, 1.5 * fr_noise(hash_seed(s, 16u), uv, max(i32(f32(f) * 1.25), 1), 2, 0.5, W) + 0.35);
    let pit = fr_smooth(0.42, 0.75, G * fr_noise(hash_seed(s, 17u), uv, i32(f32(f) * 24.0), 3, 0.5, W)) * (0.35 + 0.65 * min(bare, 1.0));
    let gs = 0.4 * params.coarse;                      // height of a grain as large as its cell

    var bed = params.level + 7.0 * ml + 5.0 * mt + (2.2 + 2.0 * bare) * mf + 2.5 * trowel + gs * (bare * g1.x + (0.3 + 0.35 * bare) * g2.x) + 1.3 * mg - 5.0 * crack - 6.0 * pit;
    // it shrank away from the stones here and was pressed up against them there; on a stone it thins out
    let along = w1 + 0.7 * mt;
    let gone = fr_smooth(0.0, 0.6, along - 0.5 + 0.4 * params.shrunk) ;
    bed = bed - (3.5 * (0.4 + w3) + 16.0 * params.shrunk * gone) * exp(-max(0.0, -bd) / 1.3);
    bed = bed - 16.0 * params.sag * (1.0 - exp(-max(0.0, -bd) / 1.4)) * (1.0 + 0.5 * w2);      // it hangs hollow between two stones
    let lap = fr_smooth(0.0, 0.6, 1.7 * params.smear - 0.9 - along + 0.35 * mf);
    bed = bed - 9.0 * clamp(bd - 0.8 - 2.5 * lap, 0.0, 6.0);
    // smeared over the edge: a coat that fills the hollows of the stone and leaves its points bare
    bed = max(bed, round + 4.0 + 2.0 * mf + 0.8 * mg - 4.5 * max(bd, 0.0) - 40.0 * (1.0 - lap));
    let on = fr_smooth(-1.2, 1.2, stone - bed + 1.5 * w3);
    let height = max(stone, bed);
    var shade = 0.965 + 0.15 * mt + 0.16 * ml + 0.17 * mf + 0.13 * trowel - 0.22 * pit - 0.30 * crack - 0.05 * bare + 0.12 * mg
              + bare * 0.28 * (g1.y - 0.6) * fr_smooth(0.05, 0.2, g1.x) + (0.16 + 0.1 * bare) * (g2.y - 0.5) * fr_smooth(0.05, 0.2, g2.x);
    if (g1.y > 0.90) { shade = shade * (1.0 - 0.32 * fr_smooth(0.15, 0.27, g1.x) * (0.5 + 0.5 * fr_smooth(-0.3, 0.3, mf))); }     // a few dark stones among the sand
    let film = fr_smooth(0.25, 0.95, 0.75 * G * fr_noise(hash_seed(s, 18u), uv, i32(f32(f) * 5.33), 6, 0.62, W) + 0.45 * exp(-max(0.0, bd) / 2.5) - 0.03 * (stone - 24.0) - 0.35 + 0.7 * params.film);
    textureStore(out_dst, p, vec4<f32>(height, bed, shade, on));
    textureStore(out_more, p, vec4<f32>(film * params.film * 1.2, max(crack, pit), bd, 0.0));
}
