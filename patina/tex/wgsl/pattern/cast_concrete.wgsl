// cast_concrete: concrete as it comes out of the form: blow holes, tie holes, joints between two pours, skin that is lost in patches.
// Mirror and full description: patina/tex/reference/cast_concrete.py. Lengths in u = size / 15 (2 mm if size is 3 cm), heights in size / 15.
// #include "lib/detail.wgsl"

fn draw(h: u32, k: u32) -> f32 {
    return u01(hash2(h, k, 0u));
}

// Cells per tile for features c u long.
fn cells(c: f32) -> i32 {
    return clamp(i32(f32(ctx.size.x) * 15.0 / (params.size * c) + 0.5), 2, 4096);
}

// Noise along x alone, standard deviation about 1.
fn along(key: u32, x: f32, c: f32, W: f32) -> f32 {
    return 4.7 * fr_noise2(key, vec2<f32>(x, 0.37), vec2<i32>(max(cells(c), 3), 1), 1, 1.0, W);
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let p = vec2<i32>(gid.xy);
    let n = vec2<i32>(ctx.size);
    let uv = texel_uv(gid.xy, ctx.size);
    let W = f32(n.x);
    let H = f32(n.y);
    let U = params.size / 15.0;                        // texels per u
    let at = vec2<f32>(p) + 0.5;
    let s = hash_seed(ctx.seed, params.seed);
    // noises with a standard deviation of about 1
    let cloud = 7.2 * fr_noise(hash_seed(s, 1u), uv, cells(500.0), 3, 0.5, W);
    let mid = 7.9 * fr_noise(hash_seed(s, 2u), uv, cells(95.0), 5, 0.52, W);
    let fine = 8.8 * fr_noise(hash_seed(s, 3u), uv, cells(15.0), 4, 0.7, W);
    let pix = 6.5 * fr_noise(hash_seed(s, 4u), uv, cells(3.0), 2, 1.0, W);
    let e1 = 7.2 * fr_noise(hash_seed(s, 5u), uv, cells(24.0), 3, 0.5, W);
    let e2 = 7.2 * fr_noise(hash_seed(s, 6u), uv, cells(24.0), 3, 0.5, W);
    let zone = 8.2 * fr_noise(hash_seed(s, 7u), uv, cells(300.0), 5, 0.55, W);
    let sand = params.sandy * 2.0 * fr_smooth(0.1, 1.5, zone + 0.35 * fine - 0.4 + 0.6 * params.sandy);       // the skin is gone, the sand shows
    let grains = 6.5 * fr_noise(hash_seed(s, 8u), uv, cells(4.5), 2, 0.7, W);
    let ply = fr_smooth(-0.2, 1.8, 7.2 * fr_noise(hash_seed(s, 9u), uv, cells(300.0), 3, 0.5, W));
    let grain = 4.7 * fr_noise2(hash_seed(s, 10u), uv, vec2<i32>(cells(5.0), cells(300.0)), 1, 1.0, W);

    var h = 1.5 * params.uneven * cloud + 0.4 * params.uneven * mid + params.rough * (0.13 * fine + 0.07 * pix) + 0.04 * grain * ply
          + params.rough * sand * (1.6 * fr_smooth(0.8, 2.2, grains) - 0.7 - 0.8 * max(fine, -1.0) - 0.6 * abs(pix));
    var hole = 0.0;                                    // depth
    var dirt = 0.0;
    var tie = 0.0;
    var drip = 0.0;

    // joints between two pours: a hairline that opens and crumbles in places; the pour above stands a little proud
    var close = 0.0;
    var broke = 0.0;
    var upper = 0.0;
    if (params.joints > 0) {
        let gap = H / f32(params.joints);
        let jm = along(hash_seed(s, 21u), uv.x, 45.0, W);
        let jf = along(hash_seed(s, 22u), uv.x, 10.0, W);
        let line = (params.joint_at - floor(params.joint_at * f32(params.joints)) / f32(params.joints)) * H + U * (1.6 * along(hash_seed(s, 23u), uv.x, 160.0, W) + 0.8 * jf + 0.56 * e2);
        let turns = (at.y - line) / gap;
        let t = turns - floor(turns);                  // 0 below a joint, 1 above the next one
        let y = select(t, t - 1.0, t > 0.5) * gap / U;
        broke = params.crumbled * 1.6 * fr_smooth(0.5, 1.3, along(hash_seed(s, 24u), uv.x, 260.0, W) + 0.4 * jm);
        if (params.has_broken == 1u) { broke = textureLoad(broken, p, 0).r; }
        let w = clamp(0.75 + 0.9 * clamp(jm, -1.2, 2.0) + broke * (7.5 + 3.0 * jm + 1.9 * e1 + 1.4 * mid + 1.6 * fine), 0.0, 24.0);
        let w1 = max(w, max(0.1, 0.8 / U));             // thinner than a texel: drawn a texel wide and as much fainter
        let w2 = max(w, max(0.6, 0.6 / U));
        hole = min(w / w1, 1.0) * pow(clamp(1.0 - abs(y) / w1, 0.0, 1.0), 0.6) * (1.6 + 0.75 * w) * (1.0 + 0.3 * min(broke, 1.0) * clamp(fine, -1.5, 1.5)) * fr_smooth(0.2, 0.8, w);
        dirt = max(w, 0.6) / w2 * (1.0 - fr_smooth(0.55, 1.25, abs(y) / w2)) * (0.30 + 0.70 * fr_smooth(0.0, 0.5, broke)) * fr_smooth(0.3, 1.4, w);
        drip = 0.6 * min(broke, 1.0) * (1.0 - fr_smooth(0.5, 1.0, abs(y) / w2)) * fr_smooth(-0.6, 1.4, along(hash_seed(s, 25u), uv.x, 30.0, W));
        let over = 1.0 - fr_smooth(-1.5, 1.5, y);
        upper = select(t + (1.0 - t) * over, t * over, y < 0.0);
        h = h + 1.1 * upper - 1.3 * exp(-abs(y + 4.0) / 9.0) * fr_smooth(0.4, 1.6, e1 + 0.8 * jm);
        h = h + 0.8 * exp(-max(y, 0.0) / 30.0) * fr_smooth(-1.5, 1.5, y) * fr_smooth(0.6, 1.6, mid);       // grout that leaked out
        close = 1.6 * exp(-abs(y) / 60.0) + 22.0 * broke * exp(-abs(y) / 15.0);
    }

    // blow holes: many small ones, few large ones, in swarms
    var dens = 0.08 * params.holes * exp(0.9 * 7.2 * fr_noise(hash_seed(s, 30u), uv, cells(300.0), 3, 0.5, W) * params.patchy * 2.0 - 0.4) * (1.0 + close);
    if (params.has_density == 1u) { dens = dens * 2.0 * textureLoad(density, p, 0).r; }
    var big = 7.5 * U;                                 // radius of the largest of this size, texels
    var m = clamp(i32(W / (4.0 * big) + 0.5), 3, 4096);
    for (var o = 0; o < 8; o++) {
        if (big < 0.6 || m > 4096) { break; }
        let k = hash_seed(s, u32(31 + o));
        let x = uv * f32(m);
        let i = vec2<i32>(floor(x));
        for (var gy = -1; gy <= 1; gy++) {
            for (var gx = -1; gx <= 1; gx++) {
                let c = hash2(k, u32(wrap_coord(i.x + gx, m)), u32(wrap_coord(i.y + gy, m)));
                let there = 1.0 - draw(c, 0u) / max(dens, 1e-6);
                if (there <= 0.0) { continue; }
                let r = big * exp2(-draw(c, 1u)) * min(1.0, sqrt(there / 0.2));       // where they get rarer they shrink, none is cut off
                let d = (x - vec2<f32>(i + vec2<i32>(gx, gy)) - vec2<f32>(draw(c, 2u), draw(c, 3u))) * W / f32(m);
                if (dot(d, d) > 4.0 * r * r) { continue; }
                let a = 3.1415927 * draw(c, 4u);
                let q = vec2<f32>(cos(a) * d.x + sin(a) * d.y, (cos(a) * d.y - sin(a) * d.x) / (0.65 + 0.35 * draw(c, 5u)));
                let e = length(q) / r + 0.2 * e1;
                hole = max(hole, sqrt(max(1.0 - e * e, 0.0)) * r / U * (0.5 + 0.45 * draw(c, 6u)));
                dirt = max(dirt, (1.0 - fr_smooth(0.2, 1.0, e)) * min(1.0, 0.35 + 0.09 * r / U) * (0.5 + 0.5 * draw(c, 7u)));
            }
        }
        big = big * 0.5;
        m = m * 2;
    }

    // tie holes: a cone with the hole of the tube in it, its rim chipped
    let T = 0.5 * params.tie_size / 15.5;              // texels per u of a tie hole
    if (T > 0.0) {
        for (var i = 0; i < i32(arrayLength(&table)); i++) {
            let c = hash2(hash_seed(s, 41u), u32(i), 0u);
            let mid_of = table[i].xy * vec2<f32>(n) + 0.12 * params.tie_size * (vec2<f32>(draw(c, 0u), draw(c, 1u)) - 0.5);
            let d = vec2<f32>(fmod_floor(at.x - mid_of.x + 0.5 * W, W) - 0.5 * W, fmod_floor(at.y - mid_of.y + 0.5 * H, H) - 0.5 * H) / T;
            if (dot(d, d) > 900.0) { continue; }
            let r = 14.7 + 1.6 * draw(c, 2u);
            let a = length(d) + 0.56 * e1 + 0.4 * mid;
            let chip = (1.0 - fr_smooth(0.0, 6.0, a - r - 3.0 * clamp(e2, -1.0, 1.5))) * fr_smooth(-0.2, 1.2, e2) * 2.2;
            var deep = chip;
            let b = length(d - 3.0 * (vec2<f32>(draw(c, 3u), draw(c, 4u)) - 0.5)) + 0.24 * e1;
            if (a < r) { deep = max(chip, clamp((r - a) / 4.0, 0.0, 1.0) * 15.0 + fine * clamp(r - 4.0 - a, 0.0, 1.0) + clamp((5.5 - b) / 1.5, 0.0, 1.0) * 12.0); }
            hole = max(hole, deep * T / U);
            tie = max(tie, 1.0 - fr_smooth(r - 4.0, r + 1.0, a));
            dirt = max(dirt, max((1.0 - fr_smooth(r - 4.0, r + 1.0, a)) * (0.68 + 0.12 * clamp(mid, -1.0, 1.0) + 0.08 * fine), 1.0 - fr_smooth(4.5, 6.5, b)));
            drip = max(drip, (1.0 - fr_smooth(0.2 * r, r, length(d))) * draw(c, 5u));
        }
    }

    // the skin: calm on most of the wall, clouded in some places only, with a drying mark here and there
    let cloudy = params.cloudy * 2.0;
    let where_ = fr_smooth(0.1, 1.3, 7.2 * fr_noise(hash_seed(s, 51u), uv, cells(420.0), 2, 0.5, W) + 0.3 * mid);
    let mark = 7.5 * fr_noise(hash_seed(s, 52u), uv, cells(250.0), 6, 0.52, W);
    let speck = 7.2 * fr_noise(hash_seed(s, 53u), uv, cells(9.0), 2, 0.5, W);
    let v = 3.2 * fine + 2.8 * pix + cloudy * (2.0 * cloud + where_ * (3.4 * mid + 2.0 * e1) + 4.5 * fr_smooth(1.0, 1.2, mark + 0.08 * fine) - 4.5 * fr_smooth(1.2, 1.4, 0.08 * fine - mark))
          + 1.3 * grain * ply + 1.6 * upper - 24.0 * fr_smooth(2.1, 3.2, speck) + sand * (5.5 * fr_smooth(1.2, 2.2, grains) - 4.5);
    textureStore(out_height, p, gray4((h - hole) / 15.0));
    textureStore(out_tone, p, gray4(clamp(0.5 + 0.0135 * v, 0.0, 1.0)));
    textureStore(out_holes, p, gray4(clamp(dirt, 0.0, 1.0)));
    textureStore(out_ties, p, gray4(tie));
    textureStore(out_drips, p, gray4(drip));
    textureStore(out_sand, p, gray4(clamp(sand, 0.0, 1.0)));
}
