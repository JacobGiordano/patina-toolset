// folded: a sheet that was folded up and spread out again. The host let it settle (table: heights and worn ridges as spline coefficients
// on a grid, then the first folds, then the later ones, strip by strip). Here: the smooth surface, the sharp lines, the rubbed threads.
// Mirror and full description: patina/tex/reference/folded.py. Lengths in tile widths.
// #include "lib/fractal.wgsl"

const KNOTS: i32 = 16;
const HEAD: u32 = 4u;
const COLS: u32 = 36u;

// The spline whose n x n coefficients start at first.
fn surface(first: u32, uv: vec2<f32>) -> f32 {
    let n = params.cells;
    let x = uv * f32(n) - 0.5;
    let i = floor(x);
    let a = noise_bspline_w(x.x - i.x);
    let b = noise_bspline_w(x.y - i.y);
    var out = 0.0;
    for (var q = 0; q < 4; q++) {
        let j = first + u32(wrap_coord(i32(i.y) + q - 1, n) * n);
        var row = 0.0;
        for (var p = 0; p < 4; p++) { row += a[p] * table[j + u32(wrap_coord(i32(i.x) + p - 1, n))]; }
        out += b[q] * row;
    }
    return out;
}

// The smooth line through about KNOTS values along t; wrap: it goes on over the border.
fn knots(first: u32, t: f32, wrap: bool) -> f32 {
    let x = t * f32(KNOTS) - 0.5;
    let i = floor(x);
    let a = noise_bspline_w(x - i);
    var out = 0.0;
    for (var q = 0; q < 4; q++) {
        let k = i32(i) + q - 1;
        out += a[q] * table[first + u32(select(clamp(k, 0, KNOTS - 1), wrap_coord(k, KNOTS), wrap))];
    }
    return out;
}

// (what a crease adds to the height, its worn line) at distance d from it, t along it.
fn crease(at: u32, d: f32, t: f32, wrap: bool, wide: f32) -> vec2<f32> {
    var x = max(1.0 - abs(d) / (2.2 * params.blur), 0.0);
    x = x * x;
    let e = d / wide;
    return vec2<f32>(knots(at + HEAD + u32(KNOTS), t, wrap) * x * x, table[at + 2u] * (params.wide / wide) * exp(-e * e));
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let uv = texel_uv(gid.xy, ctx.size);
    let W = f32(ctx.size.x);
    let grid = u32(params.cells * params.cells);
    let wide = max(params.wide, 0.6 / W);
    var z = surface(0u, uv);
    var worn = surface(grid, uv);
    for (var j = 0u; j < params.rows; j++) {
        let at = 2u * grid + j * COLS;
        var d = uv.y - table[at] - knots(at + HEAD, uv.x, true);
        d = d - floor(d + 0.5);
        let a = crease(at, d, uv.x, true, wide);
        z += a.x;
        worn = max(worn, a.y);
        let next = table[2u * grid + ((j + 1u) % params.rows) * COLS] + select(0.0, 1.0, j == params.rows - 1u);
        let e = uv.y - table[at];
        let t = (e - floor(e)) / (next - table[at]);
        if (t >= 1.0) { continue; }                                  // not in this strip
        let ends = fr_smooth(0.0, 3.0 * params.blur, min(t, 1.0 - t) * (next - table[at]));      // where it meets the first folds its tip runs out
        for (var i = 0u; i < 2u * params.columns; i++) {
            let on = 2u * grid + (params.rows + j * 2u * params.columns + i) * COLS;
            if (table[on + 2u] <= 0.0) { continue; }
            var c = uv.x - table[on] - (table[on + 1u] - table[on]) * t - knots(on + HEAD, t, false);
            c = c - floor(c + 0.5);
            let b = crease(on, c, t, false, wide);
            z += b.x * ends;
            worn = max(worn, b.y);
        }
    }
    // the rub breaks up: it takes the high threads first
    let s = hash_seed(ctx.seed, params.seed);
    let rub = clamp(0.85 + 2.2 * fr_noise(hash_seed(s, 950u), uv, params.rub, 9, 0.8, W), 0.0, 1.0);
    let p = vec2<i32>(gid.xy);
    textureStore(out_height, p, gray4(clamp(0.5 + z / params.unit, 0.0, 1.0)));
    textureStore(out_crease, p, gray4(clamp(worn * rub, 0.0, 1.0)));
}
