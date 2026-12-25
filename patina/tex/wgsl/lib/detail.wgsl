// Small features of mineral surfaces, shared by masonry and fine_detail: round holes, bumps, hairline cracks and noise that is
// as strong at every size.
// Mirror: patina/tex/reference/detail.py.
// #include "lib/fractal.wgsl"

// Torn holes of every size, most of them small: one candidate per cell of an n x n lattice, there if its number is below share
// (0..1). None is round: lobes and bays, some long, the floor deeper on one side. x = depth in cells, y = 0..1 mask.
fn dt_holes(key: u32, uv: vec2<f32>, n: i32, share: f32, W: f32) -> vec2<f32> {
    if (share <= 0.0) { return vec2<f32>(0.0); }
    let bend = vec2<f32>(fr_noise(hash_seed(key, 91u), uv, n * 2, 5, 0.55, W), fr_noise(hash_seed(key, 92u), uv, n * 2, 5, 0.55, W));
    let x = uv * f32(n) + 0.35 * bend;
    let i = vec2<i32>(floor(x));
    let f = x - floor(x);
    var out = vec2<f32>(0.0);
    for (var gy = -1; gy <= 1; gy++) {
        for (var gx = -1; gx <= 1; gx++) {
            let h = hash2(key, u32(wrap_coord(i.x + gx, n)), u32(wrap_coord(i.y + gy, n)));
            if (u01(hash2(h, 3u, 0u)) >= share) { continue; }
            let c = u01(hash2(h, 2u, 0u));
            let rad = 0.08 + 0.38 * c * c * c * c;
            let d = vec2<f32>(f32(gx) + u01(hash2(h, 0u, 0u)) - f.x, f32(gy) + u01(hash2(h, 1u, 0u)) - f.y);
            let turn = 3.1415927 * u01(hash2(h, 4u, 0u));
            let long = u01(hash2(h, 5u, 0u));
            let p = vec2<f32>((cos(turn) * d.x + sin(turn) * d.y) / (1.0 + 0.9 * long * long), cos(turn) * d.y - sin(turn) * d.x);
            let r = length(p);
            if (r >= 1.48 * rad) { continue; }
            var ph = 0.0;
            if (r > 0.0) { ph = atan2(p.y, p.x); }
            ph += 6.2831853 * u01(hash2(h, 6u, 0u));
            let lobes = 1.0 + 0.22 * sin(2.0 * ph + 1.0) + 0.16 * sin(3.0 * ph) + 0.10 * sin(5.0 * ph + 2.0);
            let t = clamp((1.0 - r / (rad * lobes)) * 2.2, 0.0, 1.0);
            out = max(out, vec2<f32>(t * (0.7 + 0.3 * clamp(p.x / rad, -1.0, 1.0)) * rad, clamp(t * 2.0, 0.0, 1.0)));
        }
    }
    return out;
}

// How much of an edge has broken away, 0..1: the surface falls into angular pieces (nearest of one jittered point per cell, n x n
// cells), and each has lost its own amount, most of them little, more on one side than on the other. Taken off a distance to an
// edge it leaves corners and slanted breaks, as in brick and stone, where a smooth noise leaves round bites.
fn dt_flakes(key: u32, uv: vec2<f32>, n: i32, rare: f32, W: f32) -> f32 {
    let bend = vec2<f32>(fr_noise(hash_seed(key, 91u), uv, n * 2, 4, 0.6, W), fr_noise(hash_seed(key, 92u), uv, n * 2, 4, 0.6, W));
    let x = uv * f32(n) + 0.30 * bend;
    let i = vec2<i32>(floor(x));
    let f = x - floor(x);
    var near = 1e9;
    var at = vec2<f32>(0.0);
    var own = 0u;
    for (var gy = -1; gy <= 1; gy++) {
        for (var gx = -1; gx <= 1; gx++) {
            let h = hash2(key, u32(wrap_coord(i.x + gx, n)), u32(wrap_coord(i.y + gy, n)));
            let d = f - vec2<f32>(f32(gx) + 0.1 + 0.8 * u01(hash2(h, 0u, 0u)), f32(gy) + 0.1 + 0.8 * u01(hash2(h, 1u, 0u)));
            if (dot(d, d) < near) { near = dot(d, d); at = d; own = h; }
        }
    }
    let ang = 6.2831853 * u01(hash2(own, 2u, 0u));
    let lost = pow(max(u01(hash2(own, 3u, 0u)), 1e-6), rare);
    return clamp(lost * (1.0 + (0.8 + 2.4 * u01(hash2(own, 4u, 0u))) * (cos(ang) * at.x + sin(ang) * at.y)), 0.0, 1.0);
}

struct DtPiece { loose: f32, own: u32 }

// The surface falls into crooked angular pieces (nearest of one jittered point per cell, n.x x n.y cells): loose = a value of the piece's
// own, larger on one side than on the other, about 0..1; own = its hash.
fn dt_piece(key: u32, uv: vec2<f32>, n: vec2<i32>, W: f32) -> DtPiece {
    let bend = vec2<f32>(fr_noise2(hash_seed(key, 91u), uv, n * 2, 6, 0.62, W), fr_noise2(hash_seed(key, 92u), uv, n * 2, 6, 0.62, W));
    let x = uv * vec2<f32>(n) + 0.42 * bend;
    let i = vec2<i32>(floor(x));
    let f = x - floor(x);
    var near = 1e9;
    var at = vec2<f32>(0.0);
    var own = 0u;
    for (var gy = -1; gy <= 1; gy++) {
        for (var gx = -1; gx <= 1; gx++) {
            let h = hash2(key, u32(wrap_coord(i.x + gx, n.x)), u32(wrap_coord(i.y + gy, n.y)));
            let d = f - vec2<f32>(f32(gx) + 0.1 + 0.8 * u01(hash2(h, 0u, 0u)), f32(gy) + 0.1 + 0.8 * u01(hash2(h, 1u, 0u)));
            if (dot(d, d) < near) { near = dot(d, d); at = d; own = h; }
        }
    }
    let ang = 6.2831853 * u01(hash2(own, 2u, 0u));
    return DtPiece(u01(hash2(own, 3u, 0u)) + 0.7 * (cos(ang) * at.x + sin(ang) * at.y), own);
}

// Lumps of every size, most of them small: sand grains, blisters, small stones. As dt_holes, but domes with a soft foot, none
// of them round; one smaller than a texel is drawn a texel wide and as much fainter. x = height in cells, y = 0..1 mask, strong
// on some, faint on others.
fn dt_bumps(key: u32, uv: vec2<f32>, n: i32, share: f32, W: f32) -> vec2<f32> {
    let bend = vec2<f32>(fr_noise(hash_seed(key, 91u), uv, n * 2, 2, 0.5, W), fr_noise(hash_seed(key, 92u), uv, n * 2, 2, 0.5, W));
    let x = uv * f32(n) + 0.2 * bend;
    let i = vec2<i32>(floor(x));
    let f = x - floor(x);
    var out = vec2<f32>(0.0);
    for (var gy = -1; gy <= 1; gy++) {
        for (var gx = -1; gx <= 1; gx++) {
            let h = hash2(key, u32(wrap_coord(i.x + gx, n)), u32(wrap_coord(i.y + gy, n)));
            if (u01(hash2(h, 3u, 0u)) >= share) { continue; }
            let c = u01(hash2(h, 2u, 0u));
            let real = 0.12 + 0.40 * c * c * c;
            let rad = max(real, f32(n) / W);
            let faint = (real / rad) * (real / rad);
            let d = vec2<f32>(f32(gx) + u01(hash2(h, 0u, 0u)) - f.x, f32(gy) + u01(hash2(h, 1u, 0u)) - f.y);
            let turn = 6.2831853 * u01(hash2(h, 5u, 0u));
            let long = u01(hash2(h, 6u, 0u));
            let q = vec2<f32>((cos(turn) * d.x + sin(turn) * d.y) / (1.0 + 0.7 * long), cos(turn) * d.y - sin(turn) * d.x);
            var ph = 0.0;
            if (dot(q, q) > 0.0) { ph = atan2(q.y, q.x) + turn; }
            let reach = rad * (1.0 + 0.16 * sin(2.0 * ph + 1.0) + 0.13 * sin(3.0 * ph) + 0.08 * sin(5.0 * ph + 2.0));
            let t = max(1.0 - dot(q, q) / (reach * reach), 0.0);
            out = max(out, faint * vec2<f32>(t * t * (2.0 - t) * real, clamp(t * 1.8, 0.0, 1.0) * (0.35 + 0.65 * u01(hash2(h, 4u, 0u)))));
        }
    }
    return out;
}

// A broken line through random points, about +-0.5: n straight pieces over t = 0..1, each broken again and again down to the texel
// (cell texels are 1). h: hash per crack, c: which of its lines.
fn dt_kink(h: u32, c: u32, t: f32, n: i32, cell: f32) -> f32 {
    var out = 0.0;
    var a = 1.0;
    for (var o = 0; o < 6; o++) {
        let m = n << u32(o);
        if (f32(m) > 0.5 * cell) { break; }
        let k = hash2(h, c + u32(o), 0u);
        let x = t * f32(m);
        let i = floor(x);
        let p = u01(hash2(k, u32(i32(i)), 5u));
        let q = u01(hash2(k, u32(i32(i) + 1), 5u));
        out = out + a * (p + (q - p) * (x - i) - 0.5);
        a = a * 0.55;
    }
    return out;
}

const DT_BEND: f32 = 0.22;     // how far a crack strays from its straight line, cells

// One line of a crack from its start: at = the texel from there (cells), run = its length, start = the bend at its start.
fn dt_line(h: u32, c: u32, at: vec2<f32>, ang: f32, run: f32, start: f32, width: f32, cell: f32) -> f32 {
    let t = cos(ang) * at.x + sin(ang) * at.y;
    let v = cos(ang) * at.y - sin(ang) * at.x;
    if (t <= 0.0 || t >= run || abs(v) > 3.0 * DT_BEND + width / cell) { return 0.0; }
    let z = dt_kink(h, c, t, 5, cell);
    let g = DT_BEND * (dt_kink(h, c, t + 1.0 / cell, 5, cell) - z) * cell;
    let d = abs(v - DT_BEND * (z - start)) / sqrt(1.0 + min(g * g, 9.0)) * cell;
    let q = clamp(t / run, 0.0, 1.0);
    let w = width * sqrt(1.0 - q) * min(q * 8.0 + 0.3, 1.0) * (1.0 + 1.1 * dt_kink(h, c + 50u, t, 9, cell));
    if (w <= 0.0) { return 0.0; }
    let thin = min(w, 1.0);
    return clamp(0.5 * w + 0.5 - d, 0.0, 1.0) * 4.0 * thin / ((thin + 1.0) * (thin + 1.0));
}

// Hairline cracks: one candidate per cell of an n x n lattice, there if its number is below share. Each starts blunt, runs on with
// kinks for up to a cell, thins out to nothing, and two of three fork. width in texels at the widest. Thinner than a texel: as much
// fainter as it is thinner.
fn dt_hairline(key: u32, uv: vec2<f32>, cells: i32, share: f32, width: f32, W: f32) -> f32 {
    if (share <= 0.0) { return 0.0; }
    let n = max(cells, 3);                                     // with fewer cells a crack would meet itself over the border
    let x = uv * f32(n);
    let i = vec2<i32>(floor(x));
    let f = x - floor(x);
    let cell = W / f32(n);
    var best = 0.0;
    for (var gy = -1; gy <= 1; gy++) {
        for (var gx = -1; gx <= 1; gx++) {
            let h = hash2(key, u32(wrap_coord(i.x + gx, n)), u32(wrap_coord(i.y + gy, n)));
            if (u01(hash2(h, 0u, 0u)) >= share) { continue; }
            let o = f - vec2<f32>(f32(gx), f32(gy)) - vec2<f32>(u01(hash2(h, 1u, 0u)), u01(hash2(h, 2u, 0u)));
            let ang = 6.2831853 * u01(hash2(h, 3u, 0u));
            let l = u01(hash2(h, 4u, 0u));
            let run = 0.35 + 0.5 * l * l;
            let wide = width * (0.45 + 0.9 * u01(hash2(h, 40u, 0u)));
            best = max(best, dt_line(h, 10u, o, ang, run, 0.0, wide, cell));
            if (u01(hash2(h, 9u, 0u)) >= 0.65) { continue; }
            let at = run * (0.25 + 0.4 * u01(hash2(h, 5u, 0u)));
            let off = DT_BEND * dt_kink(h, 10u, at, 5, cell);
            let o2 = o - vec2<f32>(cos(ang) * at - sin(ang) * off, sin(ang) * at + cos(ang) * off);
            let ang2 = ang + select(1.0, -1.0, u01(hash2(h, 6u, 0u)) < 0.5) * (0.45 + 0.6 * u01(hash2(h, 7u, 0u)));
            best = max(best, dt_line(h, 30u, o2, ang2, (run - at) * (0.3 + 0.6 * u01(hash2(h, 8u, 0u))), dt_kink(h, 30u, 0.0, 5, cell), 0.7 * wide, cell));
        }
    }
    return best;
}

// Gradient noise with the same weight in every octave from f cells per tile down to the texel; around 0.
fn dt_pink(key: u32, uv: vec2<f32>, f: i32, W: f32) -> f32 {
    var out = 0.0;
    for (var o = 0; o < 14; o++) {
        let n = f << u32(o);
        let w = clamp(2.0 - f32(n) / W * 2.0, 0.0, 1.0);
        if (w <= 0.0) { break; }
        out = out + w * fr_octave(hash_seed(key, u32(o)), uv, n, o);
    }
    return out;
}
