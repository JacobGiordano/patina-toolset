// crack_open, last pass: the crack, the crumbs that break out of its edges, side cracks and a net of hairlines. bent: x = texels to the
// nearest line, y = how wide that opens. Mirror and full description: patina/tex/reference/crack_open.py.
// #include "lib/fractal.wgsl"

fn co_point(key: u32, c: vec2<i32>, n: i32) -> vec2<f32> {
    let h = hash2(key, u32(wrap_coord(c.x, n)), u32(wrap_coord(c.y, n)));
    return vec2<f32>(c) + 0.5 + 0.86 * (vec2<f32>(u01(h), u01(lowbias32(h))) - 0.5);
}

// The nearest border between pieces at x (cells) that is a crack: x = cells to it, y = a number of its own, z = the piece.
fn co_net(key: u32, x: vec2<f32>, n: i32, share: f32) -> vec3<f32> {
    let c = vec2<i32>(floor(x));
    var best = 1e9;
    var mine = vec2<i32>(0);
    var at = vec2<f32>(0.0);
    for (var gy = -1; gy <= 1; gy++) {
        for (var gx = -1; gx <= 1; gx++) {
            let q = co_point(key, c + vec2<i32>(gx, gy), n);
            let d = dot(q - x, q - x);
            if (d < best) { best = d; at = q; mine = c + vec2<i32>(gx, gy); }
        }
    }
    let a = u32(wrap_coord(mine.y, n) * n + wrap_coord(mine.x, n));
    var o = vec3<f32>(9.0, 0.0, f32(a));
    for (var gy = -2; gy <= 2; gy++) {
        for (var gx = -2; gx <= 2; gx++) {
            if (gx == 0 && gy == 0) { continue; }
            let k = mine + vec2<i32>(gx, gy);
            let q = co_point(key, k, n);
            let e = q - at;
            let d = dot(0.5 * (at + q) - x, e) / max(length(e), 1e-6);
            if (d >= o.x) { continue; }
            let b = u32(wrap_coord(k.y, n) * n + wrap_coord(k.x, n));
            let u = u01(hash3(key, min(a, b), max(a, b), 7u));
            if (u < share) { o.x = d; o.y = u / share; }
        }
    }
    return o;
}

// How deep a crumb of about ``size`` texels has broken out here, 0 = it still holds. Whole crumbs, never a part of one.
fn co_crumb(key: u32, uv: vec2<f32>, size: f32, eager: f32, W: f32) -> f32 {
    let n = clamp(i32(W / size + 0.5), 4, 2048);
    let x = uv * f32(n) + 0.55 * vec2<f32>(fr_noise(hash_seed(key, 1u), uv, n, 6, 0.65, W), fr_noise(hash_seed(key, 2u), uv, n, 6, 0.65, W));
    let c = vec2<i32>(floor(x));
    var best = 1e9;
    var at = vec2<f32>(0.0);
    var own = 0u;
    for (var gy = -1; gy <= 1; gy++) {
        for (var gx = -1; gx <= 1; gx++) {
            let q = co_point(key, c + vec2<i32>(gx, gy), n);
            let d = dot(q - x, q - x);
            if (d < best) { best = d; at = q; own = hash3(key, u32(wrap_coord(c.x + gx, n)), u32(wrap_coord(c.y + gy, n)), 3u); }
        }
    }
    let near = load_wrapped(bent, vec2<i32>(floor(at / f32(n) * vec2<f32>(ctx.size))), vec2<i32>(ctx.size)).xy;
    let u = u01(own);
    let far = size * near.y * (0.15 + 1.9 * eager * u * u);
    if (near.x - 0.5 - 0.5 * params.width * near.y >= far) { return 0.0; }
    let a = 6.2831853 * u01(hash2(own, 1u, 0u));
    let slant = cos(a) * (x.x - at.x) + sin(a) * (x.y - at.y);
    return clamp(0.25 + 0.55 * u01(hash2(own, 2u, 0u)) + 0.7 * slant, 0.08, 1.0);
}

// A line hw texels wide to each side, d texels away: one thinner than a texel is as much fainter.
fn co_line(d: f32, hw: f32) -> f32 {
    return clamp(max(hw, 0.5) + 0.5 - d, 0.0, 1.0) * clamp(2.0 * hw, 0.0, 1.0);
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let p = vec2<i32>(gid.xy);
    let n = vec2<i32>(ctx.size);
    let uv = texel_uv(gid.xy, ctx.size);
    let W = f32(ctx.size.x);
    let key = hash_seed(ctx.seed, params.seed);
    let k = 2.0 * params.rough;
    let a = textureLoad(bent, p, 0).xy;
    // bending squeezes and stretches the distance: near the crack its slope says by how much
    let g = 0.5 * vec2<f32>(load_wrapped(bent, p + vec2<i32>(1, 0), n).x - load_wrapped(bent, p - vec2<i32>(1, 0), n).x,
                            load_wrapped(bent, p + vec2<i32>(0, 1), n).x - load_wrapped(bent, p - vec2<i32>(0, 1), n).x);
    let d0 = max(a.x - 0.5, 0.0) / (1.0 + (clamp(length(g), 0.4, 2.0) - 1.0) * clamp(2.0 - a.x / (2.0 * params.width + 2.0), 0.0, 1.0));
    let gape = max(1.0 + 2.6 * k * fr_noise(hash_seed(key, 3u), uv, clamp(i32(0.06 * W / max(params.width, 1.0)), 6, 256), 6, 0.7, W), 0.12);      // it opens and closes
    let hw = 0.5 * params.width * a.y * gape;
    var open = co_line(d0, hw);
    var deep = open * clamp(0.35 + 0.65 * (hw + 0.5 - d0) / max(0.35 * params.width, 0.5), 0.0, 1.0);
    let worn = fr_noise(hash_seed(key, 4u), uv, 24, 5, 0.65, W);
    var chip = 0.0;
    if (params.crumb > 0.5 && k > 0.0 && a.y > 0.0) {
        let eager = k * max(0.4 + 1.6 * worn, 0.0);
        chip = max(co_crumb(hash_seed(key, 7u), uv, params.crumb, eager, W), 0.6 * co_crumb(hash_seed(key, 8u), uv, max(0.4 * params.crumb, 1.0), eager, W));
    }
    // side cracks and, between them, a net of hairlines that ends at them; both die out with the distance
    var dist = d0 - hw;
    var tired = params.web;
    if (params.has_where == 1u) { tired = tired * clamp(textureLoad(where_, p, 0).r, 0.0, 1.0); }
    if (tired > 0.0) {
        let n1 = clamp(i32(0.62 * W / params.reach + 0.5), 3, 128);
        let n2 = 3 * n1;
        let far = a.x / params.reach;
        let gate = clamp(1.15 - far * (2.0 - 1.1 * tired) + 1.5 * worn - 0.9 * (1.0 - tired), 0.0, 1.0);
        let kink = vec2<f32>(fr_noise(hash_seed(key, 9u), uv, 2 * n1, 7, 0.52, W), fr_noise(hash_seed(key, 10u), uv, 2 * n1, 7, 0.52, W)) * (0.18 + 0.54 * params.crooked);
        let one = co_net(hash_seed(key, 11u), uv * f32(n1) + kink, n1, 0.62);
        let two = co_net(hash_seed(hash_seed(key, 12u), u32(one.z)), uv * f32(n2) + 2.2 * kink, n2, 0.15 + 0.4 * tired);
        let w1 = 0.5 * params.width * (0.35 + 0.75 * one.y) * gate * gape;
        let w2 = 0.5 * params.width * (0.25 + 0.50 * two.y) * clamp(1.6 * gate - 0.6, 0.0, 1.0) * gape;
        let d1 = one.x * W / f32(n1);
        let d2 = two.x * W / f32(n2);
        let side = max(co_line(d1, w1), co_line(d2, w2));
        open = max(open, side);
        deep = max(deep, 0.6 * side);
        dist = min(dist, min(d1, d2) + 0.5 * params.reach * (1.0 - gate) / max(gate, 1e-3));
    }
    dist = max(dist, 0.0);
    // what lies beside a crack is loose: first what stands right at its edge, in patches farther out
    let edge = params.crumb + params.width;
    let loose = clamp((0.95 * exp(-dist / (0.7 * edge + 0.5)) + 0.45 * exp(-dist / (3.0 * edge + 0.5)) * clamp(0.3 + 3.0 * worn, 0.0, 1.0)) * min(k, 1.5), 0.0, 1.0) * clamp(a.y * 4.0, 0.0, 1.0);
    let grit = fr_noise(hash_seed(key, 13u), uv, clamp(i32(W / max(params.crumb, 4.0)), 4, 512), 7, 0.75, W);
    let top = 0.85 - 0.04 * exp(-dist / (0.6 * edge + 0.5));
    let bed = top - 0.28 * chip * (0.8 + 1.2 * k * grit);
    let bottom = clamp(0.10 + 0.5 * k * grit, 0.0, 0.4);
    textureStore(out_open, p, gray4(open));
    textureStore(out_chip, p, gray4(chip));
    textureStore(out_gone, p, gray4(max(min(2.5 * open, 1.0), 0.5 * loose)));
    textureStore(out_height, p, gray4(clamp(bed + (min(bottom, bed) - bed) * deep, 0.0, 1.0)));
    textureStore(out_dist, p, gray4(clamp(dist / W, 0.0, 0.5)));
}
