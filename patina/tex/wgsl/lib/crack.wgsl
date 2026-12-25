// How a crack breaks, shared by fractures and crack_line: a centre line crooked down to the texel, two walls that differ
// from each other, stretches that open and close, lips broken out here and there. Mirror: patina/tex/reference/crack.py.
// #include "lib/fractal.wgsl"

// Pieces per tile that the lips break into: each about 3 crack widths long (width in texels, W texels across).
fn ck_pieces(width: f32, W: f32) -> i32 {
    return clamp(i32(W / (3.0 * max(width, 0.01)) + 0.5), 4, 512);
}

// Offset of the centre line, about +-0.3 on each axis, f bends per tile and finer.
fn ck_bend(key: u32, uv: vec2<f32>, f: i32, W: f32) -> vec2<f32> {
    return vec2<f32>(fr_noise(hash_seed(key, 71u), uv, f, 9, 0.48, W), fr_noise(hash_seed(key, 72u), uv, f, 9, 0.48, W));
}

// Factor on the width: the crack opens and closes along its way.
fn ck_open(key: u32, uv: vec2<f32>, f: i32, k: f32, W: f32) -> f32 {
    return max(1.0 + 1.6 * k * fr_noise(hash_seed(key, 73u), uv, f, 5, 0.6, W), 0.2);
}

// One wall (its own key): x = factor on the half width, y = 0..1 how far the lip has broken out.
fn ck_wall(key: u32, uv: vec2<f32>, pieces: i32, k: f32, W: f32) -> vec2<f32> {
    let edge = fr_noise(hash_seed(key, 74u), uv, pieces, 7, 0.62, W);
    let lip = fr_noise(hash_seed(key, 75u), uv, max(pieces / 2, 2), 6, 0.55, W);
    return vec2<f32>(max(1.0 + 0.9 * k * edge, 0.2), min(k, 1.5) * fr_smooth(0.08, 0.22, lip));
}

// V groove: 1 at the centre line, 0 at the half width; under a texel it stays a texel wide and gets fainter.
fn ck_groove(d: f32, hw: f32) -> f32 {
    return min(hw, 1.0) * clamp(1.0 - d / max(hw, 1.0), 0.0, 1.0);
}

// The groove (d and hw in texels) with a wall from ck_wall: steep to the bottom, shallow where the lip is gone.
fn ck_broken(d: f32, hw: f32, wall: vec2<f32>) -> f32 {
    return max(ck_groove(d, hw * wall.x), 0.5 * min(wall.y, 1.0) * ck_groove(d, hw * (wall.x + 1.6 * wall.y)));
}

// Factor on the depth: loose grit and broken faces on the walls.
fn ck_grit(key: u32, uv: vec2<f32>, pieces: i32, k: f32, W: f32) -> f32 {
    return 1.0 + 0.7 * k * fr_noise(hash_seed(key, 76u), uv, pieces * 2, 8, 0.7, W);
}
