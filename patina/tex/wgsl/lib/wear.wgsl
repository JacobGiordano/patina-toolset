// Wear on the edges and faces of laid pieces (tiles, hex, ashlar). Mirror and description:
// patina/tex/reference/wear.py.
// #include "lib/fractal.wgsl"

// key: the piece's own; at: position inside the piece (-0.5..0.5); d, corner: texels to the nearest border and along that
// border to the next corner; size: the piece's smaller side (texels); k: 2 x wear. Returns (texels to the piece's
// border, smaller where material is gone; bevel in texels; share of the height the face has lost).
fn wr_piece(key: u32, uv: vec2<f32>, at: vec2<f32>, d: f32, corner: f32, size: f32, bevel: f32, k: f32, W: f32) -> vec3<f32> {
    let loss = k * 0.012 * size / (1.0 + 3.0 * size / W);                   // a slab does not lose in proportion
    let n = i32(clamp(floor(2.5 * W / size + 0.5), 3.0, 256.0));
    // the edge stays a straight line with grit in it; what is missing broke off in single places, with whole edge between them
    let grit = fr_noise(hash_seed(key, 1u), uv, min(10 * n, 512), 5, 0.62, W);
    let tip = 1.0 - fr_smooth(0.0, 0.16 * size, corner);
    let bite = clamp(6.0 * (fr_noise(hash_seed(key, 2u), uv, n, 8, 0.5, W) + 0.09 * tip - 0.24 + 0.05 * min(k, 2.0) + 0.10 * u01(hash2(key, 7u, 0u))), 0.0, 1.0);
    let rim = 1.0 - fr_smooth(0.0, 15.0 * loss + 1.0, d);
    var o: vec3<f32>;
    o.x = d - loss * (0.35 + 0.9 * grit + 10.0 * bite * rim + 1.2 * tip * tip * rim);
    let blunt = fr_noise(hash_seed(key, 3u), uv, n, 5, 0.6, W);
    o.y = bevel * (1.0 + 0.25 * min(k, 1.0) * blunt) + 0.5 * loss * (0.5 + 0.5 * blunt) + 2.5 * loss * bite * rim;
    let a = 6.2831853 * u01(hash2(key, 4u, 0u));
    let tilt = at.x * cos(a) + at.y * sin(a);
    o.z = k * (0.05 * (0.7 + tilt) + 0.10 * (0.5 + fr_noise(hash_seed(key, 5u), uv, n, 4, 0.5, W))
                  + 0.04 * (0.5 + fr_noise(hash_seed(key, 6u), uv, 8 * n, 7, 0.8, W)));
    return o;
}
