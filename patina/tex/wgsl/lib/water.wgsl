// Shared by the two passes of water_stains. Mirror: patina/tex/reference/water_stains.py.
// #include "lib/detail.wgsl"

// What a column of the wall is like: x = how much farther than the others water runs there, y = 0..1, a heavy run.
fn wt_column(s: u32, x: f32, f: i32, uneven: f32, W: f32) -> vec2<f32> {
    let at = vec2<f32>(x, 0.37);
    let a = 4.7 * fr_noise2(hash_seed(s, 1u), at, vec2<i32>(f, 1), 1, 1.0, W);
    let b = 4.7 * fr_noise2(hash_seed(s, 2u), at, vec2<i32>(f * 4, 1), 1, 1.0, W);
    let heavy = fr_smooth(0.9, 2.0, 4.7 * fr_noise2(hash_seed(s, 3u), at, vec2<i32>(f * 2, 1), 1, 1.0, W));
    return vec2<f32>(exp(uneven * (0.55 * a + 0.35 * b)) * (1.0 + 0.6 * uneven * heavy), heavy);
}
