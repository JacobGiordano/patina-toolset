// patina shared noise helpers. A node file includes them with the line
//     // #include "lib/noise.wgsl"
// numpy twins: patina/tex/reference/{perlin,value_noise,worley,fbm,warp}.py.
// Used by perlin, value_noise, worley, fbm, aniso_noise and warp.

// Per-stream sub-cell shift of the lattice, in cells, in [0, 1)^2.
fn noise_lattice_offset(s: u32) -> vec2<f32> {
    let so = hash_seed(s, 0x0ff5e7u);
    return vec2<f32>(u01(hash2(so, 0u, 0u)), u01(hash2(so, 1u, 0u)));
}

// ---- perlin (axis-aligned lattice)

fn noise_perlin_grad(s: u32, ix: u32, iy: u32) -> vec2<f32> {
    let a = u01(hash2(s, ix, iy)) * 6.2831853;
    return vec2<f32>(cos(a), sin(a));
}

// Raw perlin (about [-0.71, 0.71]) at lattice coordinates c (>= 0), period f cells.
fn noise_perlin_at(s: u32, c: vec2<f32>, f: u32) -> f32 {
    let ic = floor(c);
    let fx = c.x - ic.x;
    let fy = c.y - ic.y;
    let x0 = u32(ic.x) % f;
    let y0 = u32(ic.y) % f;
    let x1 = (x0 + 1u) % f;
    let y1 = (y0 + 1u) % f;
    let n00 = dot(noise_perlin_grad(s, x0, y0), vec2<f32>(fx, fy));
    let n10 = dot(noise_perlin_grad(s, x1, y0), vec2<f32>(fx - 1.0, fy));
    let n01 = dot(noise_perlin_grad(s, x0, y1), vec2<f32>(fx, fy - 1.0));
    let n11 = dot(noise_perlin_grad(s, x1, y1), vec2<f32>(fx - 1.0, fy - 1.0));
    let sx = fade_quintic(fx);
    let sy = fade_quintic(fy);
    return mix(mix(n00, n10, sx), mix(n01, n11, sx), sy);
}

// ---- value noise (axis-aligned lattice)

// Uniform cubic B-spline weights of the 4 lattice values around fraction t.
fn noise_bspline_w(t: f32) -> vec4<f32> {
    let sixth = 1.0 / 6.0;
    let t2 = t * t;
    let t3 = t2 * t;
    let u = 1.0 - t;
    return vec4<f32>(
        u * u * u * sixth,
        (3.0 * t3 - 6.0 * t2 + 4.0) * sixth,
        ((-3.0 * t3 + 3.0 * t2) + (3.0 * t + 1.0)) * sixth,
        t3 * sixth);
}

fn noise_value_bspline(s: u32, c: vec2<f32>, f: vec2<u32>) -> f32 {
    let ic = floor(c);
    let wx = noise_bspline_w(c.x - ic.x);
    let wy = noise_bspline_w(c.y - ic.y);
    let p = vec2<i32>(ic);
    let fi = vec2<i32>(f);
    var acc = 0.0;
    for (var j = 0; j < 4; j++) {
        let yj = u32(wrap_coord(p.y + j - 1, fi.y));
        var row = 0.0;
        for (var i = 0; i < 4; i++) {
            let xi = u32(wrap_coord(p.x + i - 1, fi.x));
            row = row + wx[i] * u01(hash2(s, xi, yj));
        }
        acc = acc + wy[j] * row;
    }
    return acc;
}

// Value noise at lattice coordinates c (>= 0), periods f.x, f.y cells.
// interp: 0 smooth (cubic B-spline), 1 linear, 2 quintic.
fn noise_value_at(s: u32, c: vec2<f32>, f: vec2<u32>, interp: u32) -> f32 {
    if (interp == 0u) {
        return noise_value_bspline(s, c, f);
    }
    let ic = floor(c);
    var t = c - ic;
    let x0 = u32(ic.x) % f.x;
    let y0 = u32(ic.y) % f.y;
    let x1 = (x0 + 1u) % f.x;
    let y1 = (y0 + 1u) % f.y;
    if (interp == 2u) {
        t = vec2<f32>(fade_quintic(t.x), fade_quintic(t.y));
    }
    let v00 = u01(hash2(s, x0, y0));
    let v10 = u01(hash2(s, x1, y0));
    let v01 = u01(hash2(s, x0, y1));
    let v11 = u01(hash2(s, x1, y1));
    let top = v00 + (v10 - v00) * t.x;
    let bot = v01 + (v11 - v01) * t.x;
    return top + (bot - top) * t.y;
}

// ---- worley

// metric: 0 euclid, 1 manhattan (* 0.75), 2 chebyshev: the 0.75 brings manhattan's f1
// 99.9th percentile at jitter 1 to euclid's (about 0.95); see reference/worley.py.
fn noise_metric(d: vec2<f32>, metric: u32) -> f32 {
    if (metric == 0u) {
        return sqrt(d.x * d.x + d.y * d.y);
    }
    if (metric == 1u) {
        return (abs(d.x) + abs(d.y)) * 0.75;
    }
    return max(abs(d.x), abs(d.y));
}

// Returns (f1, f2, id) at lattice coordinates c (>= 0), period f cells.
fn noise_worley_at(s: u32, c: vec2<f32>, f: i32, jitter: f32, metric: u32) -> vec3<f32> {
    let ic = floor(c);
    let fr = c - ic;
    let ci = vec2<i32>(ic);
    var f1 = 1e9;
    var f2 = 1e9;
    var id = 0.0;
    for (var dy = -2; dy <= 2; dy++) {
        for (var dx = -2; dx <= 2; dx++) {
            let wx = u32(wrap_coord(ci.x + dx, f));
            let wy = u32(wrap_coord(ci.y + dy, f));
            let h = hash2(s, wx, wy);
            let jx = u01(h);
            let jy = u01(lowbias32(h));
            let px = f32(dx) + 0.5 + jitter * (jx - 0.5);
            let py = f32(dy) + 0.5 + jitter * (jy - 0.5);
            let d = noise_metric(vec2<f32>(px - fr.x, py - fr.y), metric);
            if (d < f1) {
                f2 = f1;
                f1 = d;
                id = u01(hash3(s, wx, wy, 0x1du));
            } else if (d < f2) {
                f2 = d;
            }
        }
    }
    return vec3<f32>(f1, f2, id);
}

// ---- octave sums

// Band-limit weight of octave k with fk * density cells over n texels (octave 0: 1).
// fbm passes its basis density (2.236068 on the tilted lattice, 1 for worley); warp passes 1.
fn noise_octave_weight(k: u32, fk: u32, n: u32, density: f32) -> f32 {
    if (k == 0u) {
        return 1.0;
    }
    return clamp(1.5 - f32(fk) * density / f32(n), 0.0, 1.0);
}

// ---- rotated ("tilted") lattice, fbm only (the perlin node keeps the axis-aligned one)

// Tilted lattice coords (see tilted_coords in patina/tex/reference/fbm.py):
// M = [[2, 1], [-1, 2]] on even octaves, its transpose on odd ones.
fn noise_tilted(k: u32, gid: vec2<u32>, size: vec2<u32>, fk: u32, o: vec2<f32>) -> vec2<f32> {
    let u = (f32(gid.x) + 0.5) * f32(fk) / f32(size.x) + 0.0;
    let v = (f32(gid.y) + 0.5) * f32(fk) / f32(size.y) + 0.0;
    let f = f32(fk);
    if (k % 2u == 0u) {
        return vec2<f32>((2.0 * u + v) + o.x, ((2.0 * v - u) + f) + o.y);
    }
    return vec2<f32>(((2.0 * u - v) + f) + o.x, (u + 2.0 * v) + o.y);
}

fn noise_floordiv(q: i32, d: i32) -> i32 {
    if (q >= 0) {
        return q / d;
    }
    return -((-q + d - 1) / d);
}

// Canonical class of lattice point p modulo the period lattice of a tilted
// octave (see tilted_key in patina/tex/reference/fbm.py), as hash input.
fn noise_tilted_key(p: vec2<i32>, fk: i32, k: u32) -> vec2<u32> {
    let d = 5 * fk;
    var i2: i32;
    var j2: i32;
    if (k % 2u == 0u) {
        let a = noise_floordiv(2 * p.x - p.y, d);
        let b = noise_floordiv(p.x + 2 * p.y, d);
        i2 = p.x - a * 2 * fk - b * fk;
        j2 = p.y + a * fk - b * 2 * fk;
    } else {
        let a = noise_floordiv(2 * p.x + p.y, d);
        let b = noise_floordiv(2 * p.y - p.x, d);
        i2 = p.x - a * 2 * fk + b * fk;
        j2 = p.y - a * fk - b * 2 * fk;
    }
    return vec2<u32>(bitcast<u32>(i2), bitcast<u32>(j2));
}

fn noise_tilted_hash(s: u32, p: vec2<i32>, fk: i32, k: u32) -> u32 {
    let key = noise_tilted_key(p, fk, k);
    return hash2(s, key.x, key.y);
}

// floordiv(q + e, d) from q0 = floordiv(q, d) and r0 = q - q0 * d (in [0, d)), for |e| < d.
fn noise_fd_step(q0: i32, r0: i32, e: i32, d: i32) -> i32 {
    let r = r0 + e;
    return q0 + select(0, 1, r >= d) - select(0, 1, r < 0);
}

fn noise_tilted_key_ab(p: vec2<i32>, fk: i32, k: u32, a: i32, b: i32) -> vec2<u32> {
    var i2: i32;
    var j2: i32;
    if (k % 2u == 0u) {
        i2 = p.x - a * 2 * fk - b * fk;
        j2 = p.y + a * fk - b * 2 * fk;
    } else {
        i2 = p.x - a * 2 * fk + b * fk;
        j2 = p.y - a * fk - b * 2 * fk;
    }
    return vec2<u32>(bitcast<u32>(i2), bitcast<u32>(j2));
}

// The hashes of noise_tilted_hash at the four cell corners p, p + (1, 0), p + (0, 1),
// p + (1, 1), with two integer divisions instead of eight: the corners' dividends differ from
// p's by -1..3 and d = 5 fk >= 5, so each quotient moves by at most one (exact).
fn noise_tilted_hash4(s: u32, p: vec2<i32>, fk: i32, k: u32) -> vec4<u32> {
    let d = 5 * fk;
    let even = k % 2u == 0u;
    let qa = select(2 * p.x + p.y, 2 * p.x - p.y, even);
    let qb = select(2 * p.y - p.x, p.x + 2 * p.y, even);
    let a0 = noise_floordiv(qa, d);
    let b0 = noise_floordiv(qb, d);
    let ra = qa - a0 * d;
    let rb = qb - b0 * d;
    // dividend steps of (1, 0), (0, 1), (1, 1): even (+2, +1), (-1, +2), (+1, +3);
    // odd (+2, -1), (+1, +2), (+3, +1)
    let ea = select(vec3<i32>(2, 1, 3), vec3<i32>(2, -1, 1), even);
    let eb = select(vec3<i32>(-1, 2, 1), vec3<i32>(1, 2, 3), even);
    let k00 = noise_tilted_key_ab(p, fk, k, a0, b0);
    let k10 = noise_tilted_key_ab(p + vec2<i32>(1, 0), fk, k,
                                  noise_fd_step(a0, ra, ea.x, d), noise_fd_step(b0, rb, eb.x, d));
    let k01 = noise_tilted_key_ab(p + vec2<i32>(0, 1), fk, k,
                                  noise_fd_step(a0, ra, ea.y, d), noise_fd_step(b0, rb, eb.y, d));
    let k11 = noise_tilted_key_ab(p + vec2<i32>(1, 1), fk, k,
                                  noise_fd_step(a0, ra, ea.z, d), noise_fd_step(b0, rb, eb.z, d));
    return vec4<u32>(hash2(s, k00.x, k00.y), hash2(s, k10.x, k10.y),
                     hash2(s, k01.x, k01.y), hash2(s, k11.x, k11.y));
}

// perlin on the tilted lattice of octave k (raw, about [-0.71, 0.71]).
fn noise_perlin_tilted(s: u32, c: vec2<f32>, fk: u32, k: u32) -> f32 {
    let ic = floor(c);
    let fx = c.x - ic.x;
    let fy = c.y - ic.y;
    let p = vec2<i32>(ic);
    let f = i32(fk);
    let h = noise_tilted_hash4(s, p, f, k);
    let a00 = u01(h.x) * 6.2831853;
    let a10 = u01(h.y) * 6.2831853;
    let a01 = u01(h.z) * 6.2831853;
    let a11 = u01(h.w) * 6.2831853;
    let n00 = dot(vec2<f32>(cos(a00), sin(a00)), vec2<f32>(fx, fy));
    let n10 = dot(vec2<f32>(cos(a10), sin(a10)), vec2<f32>(fx - 1.0, fy));
    let n01 = dot(vec2<f32>(cos(a01), sin(a01)), vec2<f32>(fx, fy - 1.0));
    let n11 = dot(vec2<f32>(cos(a11), sin(a11)), vec2<f32>(fx - 1.0, fy - 1.0));
    let sx = fade_quintic(fx);
    let sy = fade_quintic(fy);
    return mix(mix(n00, n10, sx), mix(n01, n11, sx), sy);
}

// Smooth (cubic) value noise on the tilted lattice of octave k.
fn noise_value_tilted(s: u32, c: vec2<f32>, fk: u32, k: u32) -> f32 {
    let ic = floor(c);
    let t = vec2<f32>(fade_cubic(c.x - ic.x), fade_cubic(c.y - ic.y));
    let p = vec2<i32>(ic);
    let f = i32(fk);
    let h = noise_tilted_hash4(s, p, f, k);
    let v00 = u01(h.x);
    let v10 = u01(h.y);
    let v01 = u01(h.z);
    let v11 = u01(h.w);
    let top = v00 + (v10 - v00) * t.x;
    let bot = v01 + (v11 - v01) * t.x;
    return top + (bot - top) * t.y;
}
