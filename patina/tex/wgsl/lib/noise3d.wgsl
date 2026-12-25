// patina 3D noise helpers (fbm3d, worley3d). Not periodic: evaluated on the atlas's
// position map (metres), so the pattern is continuous across UV cuts.
// A node file includes it with the line
//     // #include "lib/noise3d.wgsl"
// numpy twin: patina/tex/reference/noise3d.py (same operation order).

fn n3_fade(t: vec3<f32>) -> vec3<f32> {
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
}

// Ken Perlin's improved-noise gradient: 12 edge directions of a cube (16 cases).
fn n3_grad(h: u32, d: vec3<f32>) -> f32 {
    let k = (h >> 8u) & 15u;
    let u = select(d.y, d.x, k < 8u);
    var v = d.z;
    if (k < 4u) {
        v = d.y;
    } else if (k == 12u || k == 14u) {
        v = d.x;
    }
    return select(-u, u, (k & 1u) == 0u) + select(-v, v, (k & 2u) == 0u);
}

fn n3_corner(s: u32, i: vec3<i32>, o: vec3<i32>, f: vec3<f32>) -> f32 {
    let c = i + o;
    let h = hash3(s, bitcast<u32>(c.x), bitcast<u32>(c.y), bitcast<u32>(c.z));
    return n3_grad(h, f - vec3<f32>(o));
}

// Gradient noise at p (lattice units), about -1..1.
fn noise3_perlin(s: u32, p: vec3<f32>) -> f32 {
    let fl = floor(p);
    let i = vec3<i32>(fl);
    let f = p - fl;
    let w = n3_fade(f);
    let x00 = mix(n3_corner(s, i, vec3<i32>(0, 0, 0), f), n3_corner(s, i, vec3<i32>(1, 0, 0), f), w.x);
    let x10 = mix(n3_corner(s, i, vec3<i32>(0, 1, 0), f), n3_corner(s, i, vec3<i32>(1, 1, 0), f), w.x);
    let x01 = mix(n3_corner(s, i, vec3<i32>(0, 0, 1), f), n3_corner(s, i, vec3<i32>(1, 0, 1), f), w.x);
    let x11 = mix(n3_corner(s, i, vec3<i32>(0, 1, 1), f), n3_corner(s, i, vec3<i32>(1, 1, 1), f), w.x);
    return mix(mix(x00, x10, w.y), mix(x01, x11, w.y), w.z);
}

// Per-octave lattice offset in [0, 16)^3, so octaves do not share lattice points.
fn n3_offset(sk: u32) -> vec3<f32> {
    return vec3<f32>(u01(hash2(sk, 1u, 0u)), u01(hash2(sk, 2u, 0u)), u01(hash2(sk, 3u, 0u))) * 16.0;
}

// Band-limit weight of octave k at c cycles per texel (octave 0: 1): full below 0.25, gone at 0.75.
fn n3_octave_weight(k: u32, c: f32) -> f32 {
    if (k == 0u) {
        return 1.0;
    }
    return clamp(1.5 - 2.0 * c, 0.0, 1.0);
}

// Texels per position unit: the atlas density, or the tile width when tiling (property tests).
fn n3_texels_per_unit(wrap: u32, density: f32, size: u32) -> f32 {
    if (wrap == 0u && density > 0.0) {
        return density;
    }
    return f32(size);
}
