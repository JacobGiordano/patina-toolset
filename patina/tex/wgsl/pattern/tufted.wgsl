// tufted: a padded cover held down by buttons. Mirror and full description: patina/tex/reference/tufted.py.
// Positions in tile widths, y down; params.button and params.cord arrive in texels.
// #include "lib/fractal.wgsl"

const CREASES: i32 = 6;
const PULL: f32 = 0.2;

struct Spot { p: vec2<f32>, z: f32, key: u32 };

fn rnd(key: u32, n: u32) -> f32 {
    return u01(hash2(key, n, 0u));
}

// Uneven all along a line, -0.5..0.5
fn along(key: u32, x: f32) -> f32 {
    let i = floor(x);
    let a = u01(hash2(key, u32(i32(i) + 4096), 7u));
    let b = u01(hash2(key, u32(i32(i) + 4097), 7u));
    return a + (b - a) * fr_smooth(0.0, 1.0, x - i) - 0.5;
}

// Button (i, j), counted on over the borders.
fn spot(seed: u32, i: i32, j: i32, n: vec2<i32>, aspect: f32) -> Spot {
    let key = hash2(seed, u32(wrap_coord(i, n.x)), u32(wrap_coord(j, n.y)));
    let shift = select(0.5, 0.25 + 0.5 * f32(j & 1), params.pattern == 0u);
    let u = params.uneven * select(1.0, 0.45, params.cord > 0.0);                                  // a cord is laid along a line
    let x = (f32(i) + shift + 0.16 * u * (rnd(key, 1u) - 0.5)) / f32(n.x);
    let y = (f32(j) + 0.5 + 0.16 * u * (rnd(key, 2u) - 0.5)) / f32(n.y) * aspect;
    return Spot(vec2<f32>(x, y), 1.0 - 0.35 * params.uneven * rnd(key, 3u), key);
}

fn sink(r: f32, core: f32, fade: f32, reach: f32) -> f32 {
    let e2 = (r / core) * (r / core);
    return pow(1.0 + e2 * e2, -0.25 * fade) * fr_smooth(reach, 0.5 * reach, r);
}

// The dent at a place between regular buttons, measured from one of them.
fn regular(at: vec2<f32>, cell: vec2<f32>, core: f32, fade: f32, reach: f32) -> f32 {
    var sum = 0.0;
    for (var j = -2; j <= 2; j++) {
        for (var i = -2; i <= 2; i++) {
            let shift = select(0.0, 0.5 * f32(j & 1), params.pattern == 0u);
            sum += sink(length(at - vec2<f32>(f32(i) + shift, f32(j)) * cell), core, fade, reach);
        }
    }
    return sum;
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let uv = texel_uv(gid.xy, ctx.size);
    let W = f32(ctx.size.x);
    let aspect = f32(ctx.size.y) / W;
    let at = vec2<f32>(uv.x, uv.y * aspect);
    let diamond = params.pattern == 0u;
    let n = vec2<i32>(params.count.x, select(params.count.y, params.count.y + (params.count.y & 1), diamond));
    let cell = vec2<f32>(1.0, aspect) / vec2<f32>(n);
    let P = sqrt(cell.x * cell.y);
    let reach = 2.1 * min(cell.x, cell.y);
    let S = min(0.5 * params.button / W, 0.35 * min(cell.x, cell.y));                             // what fits
    let core = max(S, 0.08 * P);
    let c = min(0.5 * params.cord / W, 0.15 * min(cell.x, cell.y));
    let fade = 2.2 - 1.6 * params.plump;
    let seed = hash_seed(ctx.seed, params.seed);
    let sway = fr_noise(hash_seed(seed, 901u), uv, 2 * max(n.x, n.y), 3, 0.4, W);
    let lump = fr_noise(hash_seed(seed, 902u), uv, max(n.x, n.y), 5, 0.5, W);
    let home = vec2<i32>(floor(uv * vec2<f32>(n)));
    var dent = 0.0;
    var tuck = 0.0;
    var fine = 0.0;
    var round = 0.0;
    var fold = 0.0;
    var line = 0.0;
    var rub = 0.0;
    var pull = vec2<f32>(0.0);
    var near = 1e6;
    var spun = vec2<f32>(0.0);
    for (var dj = -2; dj <= 2; dj++) {
        for (var di = -2; di <= 2; di++) {
            let i = home.x + di;
            let j = home.y + dj;
            let a = spot(seed, i, j, n, aspect);
            let q = at - a.p;
            let r = length(q);
            let win = fr_smooth(reach, 0.5 * reach, r);
            dent += a.z * sink(r, core, fade, reach);
            pull += q * 0.6 * exp(-r / (0.3 * P)) * win;
            let phase = 6.2831853 * rnd(a.key, 4u);
            let oval = r * (1.0 + 0.09 * params.uneven * ((q.x * q.x - q.y * q.y) * cos(phase) + 2.0 * q.x * q.y * sin(phase)) / max(r * r, 1e-12));
            if (oval < near) {
                near = oval;
                let turn = 3.0 * params.uneven * (rnd(a.key, 5u) - 0.5);
                spun = vec2<f32>(q.x * (cos(turn) - 1.0) - q.y * sin(turn), q.x * sin(turn) + q.y * (cos(turn) - 1.0));
            }
            let low = 0.6 + 0.4 * q.y / max(r, 1e-6);
            rub = max(rub, low * exp(-max(r - core, 0.0) / (0.5 * core)));
            // short straight creases, wherever the cloth had to go
            for (var k = 0; k < CREASES + 4; k++) {
                let h = hash2(a.key, u32(10 + k), 1u);
                var turn = (f32(k) + rnd(h, 1u)) / f32(CREASES) * 6.2831853;
                var much = rnd(h, 2u) * rnd(h, 2u);
                if (k >= CREASES) {                                                          // to the next button in the row; up and down
                    if (!diamond) { break; }
                    let row = k < CREASES + 2;
                    turn = select(1.5707963, 0.0, row) + f32(k & 1) * 3.1415927 + select(0.9, 0.12, row) * (rnd(h, 1u) - 0.5);
                    much = select(0.8, 0.4, row) * rnd(h, 2u) + select(0.4, 0.6, row);
                }
                let dir = vec2<f32>(cos(turn), sin(turn));
                let s = dot(q, dir);
                let wide = select(0.022, 0.034, k >= CREASES);
                let d = abs(q.x * dir.y - q.y * dir.x + 0.8 * (rnd(h, 4u) - 0.5) * s * s / P + 0.02 * P * sway) / (wide * P * (0.5 + max(s, 0.0) / (0.3 * P)));
                fine += much * exp(-max(s - core, 0.0) / ((0.08 + 0.22 * rnd(h, 3u)) * P)) * fr_smooth(0.8 * core, 1.6 * core, s) * (exp(-0.7 * d * d) - 0.35 * exp(-d * d / 9.0)) * win;
            }
            // the tucks, or the cord, to the two buttons below (diamond) or to the right and below (square)
            for (var k = 0; k < 2; k++) {
                let odd = j & 1;
                let to = select(select(vec2<i32>(i + 1, j), vec2<i32>(i, j + 1), k == 1), vec2<i32>(i + odd - k, j + 1), diamond);
                let b = spot(seed, to.x, to.y, n, aspect);
                let v = b.p - a.p;
                let L = length(v);
                let dir = v / L;
                let t = dot(q, dir) / L;
                if (t <= 0.0 || t >= 1.0) { continue; }
                let h = hash2(a.key, u32(k), 2u);
                let bow = (select(0.0, 0.04, diamond) + select(0.05, 0.12, diamond) * (rnd(h, 1u) - 0.5) * params.uneven) * L * 4.0 * t * (1.0 - t);
                let side = select(1.0, -1.0, dir.x < -0.2);
                let d = (q.y * dir.x - q.x * dir.y) * side + bow + select(0.04, 0.012, c > 0.0) * params.uneven * P * sway;   // < 0: the upper cloth
                let ends = min(t, 1.0 - t) * L;
                let deep = (0.3 + 0.7 * exp(-max(ends - core, 0.0) / (0.22 * P))) * mix(1.0, 0.4 + 1.2 * rnd(h, 2u), params.uneven);
                if (c > 0.0) {
                    // The cord is sewn in under one panel and on top of the other: a narrow slit on the high side, a step down on the low
                    // side. It gets thinner where it runs in under a button, and the stitches pucker the cloth beside it.
                    let high = d * select(-1.0, 1.0, rnd(h, 3u) < 0.5) > 0.0;
                    let s = t * L;
                    let pucker = fr_smooth(0.7, 2.0, 0.5 * c * W) * along(hash2(h, 7u, 0u), 2.0 * s / c + 0.4 * abs(d) / c);
                    let slim = select(1.0, mix(0.6, 1.0, fr_smooth(0.0, 0.2 * P, ends - S)), S > 0.0);
                    let thick = c * slim * (1.0 + 0.1 * params.uneven * along(hash2(h, 8u, 0u), 0.15 * s / c) + 0.1 * pucker);
                    let far = max(abs(d) - thick, 0.0);
                    let x = d / thick;
                    if (abs(x) < 1.0) { pull += 0.05 * dir * select(1.0, 0.0, round > 0.0); }                      // another strip of leather
                    round = max(round, sqrt(max(1.0 - x * x, 0.0)));
                    let w = 0.2 * c;
                    let wide = max(w, 0.7 / W);
                    let edge = w / wide * exp(-(far / wide) * (far / wide));
                    line = max(line, edge * select(0.6, 1.0, high));
                    let fit = fr_smooth(0.3 * S, S + 0.1 * P, ends);
                    let drop = 0.16 * mix(0.8, 0.3 + 1.1 * rnd(h, 4u), params.uneven) * exp(-far / (mix(0.05, 0.02 + 0.08 * rnd(h, 5u), params.uneven) * P));
                    let press = select(drop, 0.09 * edge + 0.03 * exp(-far / (0.8 * c)), high) + 0.03 * pucker * exp(-far / (1.4 * c));
                    fold = max(fold, fit * press);
                } else {
                    let lip = (d + 0.035 * P) / (0.022 * P);
                    tuck = max(tuck, deep * (select(exp(-d / (0.035 * P)), exp(d / (0.012 * P)), d < 0.0) - 0.22 * exp(-lip * lip)));
                    let w = 0.006 * P;
                    let wide = max(w, 0.7 / W);
                    line = max(line, params.pleat * deep * w / wide * exp(-(d / wide) * (d / wide)));
                    rub = max(rub, 0.7 * params.pleat * deep * exp(-lip * lip));
                    pull += vec2<f32>(-dir.y, dir.x) * side * select(1.0, -1.0, d < 0.0) * 0.05 * P * params.pleat * exp(-abs(d) / (0.12 * P)) * fr_smooth(0.0, 0.1 * P, ends);
                }
            }
        }
    }
    let broken = clamp(0.6 + 2.4 * fr_noise(hash_seed(seed, 903u), uv, 6 * max(n.x, n.y), 8, 0.75, W), 0.0, 1.0);
    let out = select(1.0, fr_smooth(0.95 * S, 1.3 * S, near), S > 0.0);                           // not under the button
    let top = regular(select(0.5 * cell, vec2<f32>(0.5 * cell.x, max(0.5 * (cell.y - 0.25 * cell.x * cell.x / cell.y), 0.0)), diamond), cell, core, fade, reach);
    let depth = regular(vec2<f32>(0.0), cell, core, fade, reach) - top;
    let sag = (dent - top) / depth;
    let bare = select(1.0, 0.0, round > 0.0);
    var h = -sag - out * (0.3 * params.pleat * tuck + bare * (0.35 * params.wrinkle * fine + fold)) + 0.10 * params.uneven * lump;
    if (round > 0.0) { h += select(1.0, fr_smooth(0.8 * S, 1.02 * S, near), S > 0.0) * (0.11 * round - 0.045); }
    var button = 0.0;
    if (S > 0.0) {
        let x = near / S;
        button = fr_smooth(S + 0.6 / W, S - 0.6 / W, near);
        let gap = broken * exp(-max(near - S, 0.0) / (0.2 * S));
        h = mix(h - 0.07 * gap, -sag + 0.12 - 0.36 * params.sunk + 0.16 * pow(max(1.0 - x * x, 0.0), 0.7), button);
        let e = (near - S) / (0.06 * S);
        line = max(line * out, 0.7 * broken * exp(-e * e) * (1.0 - button));
        rub = rub * out;
    }
    rub = max(rub, 0.8 * round * out);
    let p = vec2<i32>(gid.xy);
    textureStore(out_height, p, gray4(clamp(0.92 + h / 1.2, 0.0, 1.0)));
    textureStore(out_button, p, gray4(button));
    textureStore(out_cord, p, gray4(select(0.0, 1.0, round > 0.0) * out * (1.0 - button)));
    textureStore(out_line, p, gray4(clamp(line, 0.0, 1.0)));
    textureStore(out_rub, p, gray4(clamp(rub * broken, 0.0, 1.0) * (1.0 - button)));
    textureStore(out_pull, p, vec4<f32>(clamp(mix(pull, spun, button) / PULL, vec2<f32>(-1.0), vec2<f32>(1.0)), 0.0, 0.0));
}
