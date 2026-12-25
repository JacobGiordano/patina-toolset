// Fractal gradient noise for kernels that build a whole material (masonry, recess, weather, fine_detail). Mirror:
// patina/tex/reference/fractal.py.
// #include "lib/noise.wgsl"

fn fr_smooth(lo: f32, hi: f32, x: f32) -> f32 {
    let t = clamp((x - lo) / (hi - lo), 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

// Gradient noise at c (cells, may be negative), n cells per tile on each axis.
fn fr_perlin(s: u32, c: vec2<f32>, n: vec2<i32>) -> f32 {
    let ic = floor(c);
    let f = c - ic;
    let x0 = wrap_coord(i32(ic.x), n.x);
    let y0 = wrap_coord(i32(ic.y), n.y);
    let x1 = wrap_coord(x0 + 1, n.x);
    let y1 = wrap_coord(y0 + 1, n.y);
    let a = dot(noise_perlin_grad(s, u32(x0), u32(y0)), f);
    let b = dot(noise_perlin_grad(s, u32(x1), u32(y0)), vec2<f32>(f.x - 1.0, f.y));
    let e = dot(noise_perlin_grad(s, u32(x0), u32(y1)), vec2<f32>(f.x, f.y - 1.0));
    let d = dot(noise_perlin_grad(s, u32(x1), u32(y1)), vec2<f32>(f.x - 1.0, f.y - 1.0));
    let tx = fade_quintic(f.x);
    let top = a + (b - a) * tx;
    let bot = e + (d - e) * tx;
    return top + (bot - top) * fade_quintic(f.y);
}

// Octave o with n cells per tile. As fr_perlin, but on a grid turned by 27 degrees, the other way in every second octave: a grid along
// the axes shows as a weave of fine horizontal and vertical lines. The turned grid still repeats with the tile.
fn fr_octave(s: u32, uv: vec2<f32>, n: i32, o: i32) -> f32 {
    if (n < 2) { return fr_perlin(s, uv * f32(n) + 0.5 * f32(o + 1) * 0.618, vec2<i32>(n, n)); }
    let fk = max(i32(floor(f32(n) / 2.236068 + 0.5)), 1);
    let q = uv * f32(fk);
    let c = select(vec2<f32>(2.0 * q.x - q.y + f32(fk), q.x + 2.0 * q.y), vec2<f32>(2.0 * q.x + q.y, 2.0 * q.y - q.x + f32(fk)), o % 2 == 0);
    return noise_perlin_tilted(s, c + noise_lattice_offset(s), u32(fk), u32(o));
}

// Fractal gradient noise around 0, f cells per tile on each axis; octaves finer than the texels (W across) fade out.
fn fr_noise2(key: u32, uv: vec2<f32>, f: vec2<i32>, octaves: i32, gain: f32, W: f32) -> f32 {
    var out = 0.0;
    var amp = 1.0;
    var total = 0.0;
    for (var o = 0; o < octaves; o++) {
        let n = f << vec2<u32>(u32(o));
        let w = clamp(2.0 - f32(max(n.x, n.y)) / W * 2.0, 0.0, 1.0);
        if (w > 0.0) {
            let k = hash_seed(key, u32(o));
            var v = 0.0;
            if (n.x == n.y) { v = fr_octave(k, uv, n.x, o); } else { v = fr_perlin(k, uv * vec2<f32>(n) + 0.5 * f32(o + 1) * 0.618, n); }
            out = out + amp * w * v;
        }
        total = total + amp;
        amp = amp * gain;
    }
    return out / total;
}

fn fr_noise(key: u32, uv: vec2<f32>, f: i32, octaves: i32, gain: f32, W: f32) -> f32 {
    return fr_noise2(key, uv, vec2<i32>(f, f), octaves, gain, W);
}
