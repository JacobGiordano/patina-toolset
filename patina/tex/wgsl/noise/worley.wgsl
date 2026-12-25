// worley: periodic cellular (Voronoi) noise. One feature point per lattice
// cell (scale cells per tile), jittered; f1/f2 = nearest / second-nearest
// distance over the 5 x 5 cells around the texel, id = hash of the nearest
// point's cell, edge = f2 - f1, border = straight-line distance to the cell's
// polygon outline (second pass). Mirror: patina/tex/reference/worley.py.
// #include "lib/fractal.wgsl"

fn worley_point(s: u32, ci: vec2<i32>, dx: i32, dy: i32, f: vec2<i32>, jitter: f32) -> vec2<f32> {
    let wx = u32(wrap_coord(ci.x + dx, f.x));
    let wy = u32(wrap_coord(ci.y + dy, f.y));
    let h = hash2(s, wx, wy);
    let jx = u01(h);
    let jy = u01(lowbias32(h));
    return vec2<f32>(f32(dx) + 0.5 + jitter * (jx - 0.5), f32(dy) + 0.5 + jitter * (jy - 0.5));
}

// Distance from fr (texel inside its cell) to the outline of the cell whose point is nearest
// under `metric`: the smallest distance to the perpendicular bisectors between that point and
// every other point (exact for euclid; for the other metrics the cell is the metric's, the outline
// is the straight-edged euclid polygon around the same point).
// axy: 1 across and 1 / r along for stretched cells (the true distance, in widths across).
fn worley_border(s: u32, c: vec2<f32>, f: vec2<i32>, jitter: f32, metric: u32, axy: vec2<f32>,
                 stretched: bool) -> f32 {
    let ic = floor(c);
    let fr = c - ic;
    let ci = vec2<i32>(ic);
    var f1 = 1e9;
    var p1 = vec2<f32>(0.0, 0.0);
    var k1 = 0;
    for (var dy = -2; dy <= 2; dy++) {
        for (var dx = -2; dx <= 2; dx++) {
            let p = worley_point(s, ci, dx, dy, f, jitter);
            let d = noise_metric(vec2<f32>(p.x - fr.x, p.y - fr.y), metric);
            if (d < f1) {
                f1 = d;
                p1 = p;
                k1 = (dy + 2) * 5 + (dx + 2);
            }
        }
    }
    var b = 1e9;
    for (var dy = -2; dy <= 2; dy++) {
        for (var dx = -2; dx <= 2; dx++) {
            if ((dy + 2) * 5 + (dx + 2) == k1) { continue; }
            let p = worley_point(s, ci, dx, dy, f, jitter);
            let e = vec2<f32>(p.x - p1.x, p.y - p1.y);
            let l = sqrt(e.x * e.x + e.y * e.y);
            if (l < 1e-6) { continue; }
            var ls = l;
            if (stretched) {
                let se = vec2<f32>(e.x * axy.x, e.y * axy.y);
                ls = sqrt(se.x * se.x + se.y * se.y);
            }
            let m = vec2<f32>(0.5 * (p1.x + p.x) - fr.x, 0.5 * (p1.y + p.y) - fr.y);
            let t = (m.x * e.x + m.y * e.y) / ls;
            b = min(b, t);
        }
    }
    return clamp(b, 0.0, 1.0);
}

// (f1, f2, id) like noise_worley_at (lib/noise.wgsl) with its own period per axis (stretched cells).
fn worley_at2(s: u32, c: vec2<f32>, f: vec2<i32>, jitter: f32, metric: u32) -> vec3<f32> {
    let ic = floor(c);
    let fr = c - ic;
    let ci = vec2<i32>(ic);
    var f1 = 1e9;
    var f2 = 1e9;
    var id = 0.0;
    for (var dy = -2; dy <= 2; dy++) {
        for (var dx = -2; dx <= 2; dx++) {
            let wx = u32(wrap_coord(ci.x + dx, f.x));
            let wy = u32(wrap_coord(ci.y + dy, f.y));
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

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let f = params.scale;
    let s = hash_seed(ctx.seed, params.seed);
    let o = noise_lattice_offset(s);
    // stretched cells: scale across, round(scale / stretch) (at least 1) along the axis
    let n_along = max(1, i32(round(f32(f) / f32(max(params.stretch, 1)))));
    var fv = vec2<i32>(f, f);
    var axy = vec2<f32>(1.0, 1.0);
    if (params.along == 0u) {
        fv.y = n_along;
    } else {
        fv.x = n_along;
    }
    let stretched = fv.x != fv.y;
    if (stretched) {
        let inv = 1.0 / (f32(max(fv.x, fv.y)) / f32(min(fv.x, fv.y)));
        if (fv.y < fv.x) { axy.y = inv; } else { axy.x = inv; }
    }
    var c = vec2<f32>(
        (f32(gid.x) + 0.5) * f32(fv.x) / f32(ctx.size.x) + o.x,
        (f32(gid.y) + 0.5) * f32(fv.y) / f32(ctx.size.y) + o.y);
    if (params.bend > 0.0) {
        // crooked borders: the whole diagram read through a noise of the size of its cells
        let uv = texel_uv(gid.xy, ctx.size);
        let W = f32(ctx.size.x);
        let d = 0.9 * params.bend * vec2<f32>(fr_noise(hash_seed(s, 61u), uv, f, 7, 0.55, W), fr_noise(hash_seed(s, 62u), uv, f, 7, 0.55, W));
        // may leave the tile: the cell indices wrap
        c = c + d * vec2<f32>(fv) / f32(f);
    }
    var r: vec3<f32>;
    if (stretched) {
        r = worley_at2(s, c, fv, params.jitter, params.metric);
    } else {
        r = noise_worley_at(s, c, f, params.jitter, params.metric);
    }
    let p = vec2<i32>(gid.xy);
    textureStore(out_f1, p, gray4(r.x));
    textureStore(out_f2, p, gray4(r.y));
    textureStore(out_id, p, gray4(r.z));
    textureStore(out_edge, p, gray4(r.y - r.x));
    textureStore(out_border, p, gray4(worley_border(s, c, fv, params.jitter, params.metric, axy, stretched)));
}
