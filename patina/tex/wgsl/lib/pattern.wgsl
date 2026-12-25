// patina shared pattern helpers: exact wave phases, wave shapes, the smooth periodic distance and
// two signed-distance shapes. A node file includes them with the line
//     // #include "lib/pattern.wgsl"
// Used by waves, rings, interference, gradient, shape and scatter. numpy twins in
// patina/tex/reference/{waves,rings,gradient,shape}.py. frac1 and fmod_floor are in common.wgsl.

// Exact phase (cycles) of texel centre i for k cycles over n texels: (k(2i+1) mod 2n) / 2n.
fn exact_phase(k: i32, i: i32, n: i32) -> f32 {
    return f32(wrap_coord(k * (2 * i + 1), 2 * n)) / f32(2 * n);
}

// Shared wave shapes; t in cycles, w = edge width in cycles (saw, square).
// 0 sine, 1 triangle, 2 saw, 3 square. Features sit at 1/8 + k/4 cycles.
fn wave_shape(t: f32, shape: u32, w: f32) -> f32 {
    let s = frac1(t + 0.125);
    if (shape == 0u) {
        return 0.5 + 0.5 * sin(6.2831853 * s);
    }
    if (shape == 1u) {
        return 1.0 - 2.0 * abs(frac1(s + 0.25) - 0.5);
    }
    if (shape == 3u) {
        let q = frac1(s + 0.25) - 0.5;
        return clamp(0.5 + (0.25 - abs(q)) / w, 0.0, 1.0);
    }
    let h = 0.5 * w;
    let a = s - h;
    let b = s + h;
    if (s < h) {
        return (-(a * a * 0.5 + a) + b * b * 0.5) / w;
    }
    if (s > 1.0 - h) {
        let bm = b - 1.0;
        return ((1.0 - a * a) * 0.5 + bm * bm * 0.5) / w;
    }
    return s;
}

// Periodic distance (tile units) from c to uv: exactly Euclidean while each axis offset
// (wrapped) is <= 0.3, then rounded off C1 to be flat at the tile border.
fn periodic_sq(d: f32) -> f32 {
    let w = abs(d - floor(d + 0.5));
    let e = 0.5 - w;
    return select(0.15 - 1.5 * e * e, w * w, w <= 0.3);
}

fn periodic_rho(uv: vec2<f32>, c: vec2<f32>) -> f32 {
    return sqrt(periodic_sq(uv.x - c.x) + periodic_sq(uv.y - c.y));
}

// SDFs after Inigo Quilez (MIT), in the caller's units.
// Box with half extents b.
fn sd_box(p: vec2<f32>, b: vec2<f32>) -> f32 {
    let dx = abs(p.x) - b.x;
    let dy = abs(p.y) - b.y;
    let ox = max(dx, 0.0);
    let oy = max(dy, 0.0);
    return sqrt(ox * ox + oy * oy) + min(max(dx, dy), 0.0);
}

// n-pointed star, circumradius rad; m = 2 is the regular polygon, larger m thinner spikes.
fn sd_star(p: vec2<f32>, rad: f32, n: i32, m: f32) -> f32 {
    let an = 3.14159265 / f32(n);
    let en = 3.14159265 / m;
    let acx = cos(an);
    let acy = sin(an);
    let ecx = cos(en);
    let ecy = sin(en);
    let ax = abs(p.x);
    let ay = p.y;
    let bn = fmod_floor(atan2(ax, ay), 2.0 * an) - an;
    let ln = sqrt(ax * ax + ay * ay);
    var qx = ln * cos(bn);
    var qy = ln * abs(sin(bn));
    qx = qx - rad * acx;
    qy = qy - rad * acy;
    let k = clamp(-(qx * ecx + qy * ecy), 0.0, rad * acy / ecy);
    qx = qx + ecx * k;
    qy = qy + ecy * k;
    return sqrt(qx * qx + qy * qy) * sign(qx);
}
