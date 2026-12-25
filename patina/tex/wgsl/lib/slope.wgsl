// Slope of a height field per texel, +x right, +y down: the plain central difference. Reads the binding ``height``.
// Why no smoothing across and no wider filter: see slope() in patina/tex/reference/normal_from_height.py (the mirror).

fn height_slope(p: vec2<i32>, n: vec2<i32>) -> vec2<f32> {
    return vec2<f32>(load_wrapped(height, p + vec2<i32>(1, 0), n).r - load_wrapped(height, p - vec2<i32>(1, 0), n).r,
                     load_wrapped(height, p + vec2<i32>(0, 1), n).r - load_wrapped(height, p - vec2<i32>(0, 1), n).r) * 0.5;
}
