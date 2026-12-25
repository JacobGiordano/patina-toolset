// trickle, pass 1 (walk): one invocation per lane walks along the flow and writes, per (lane, t),
// D = texels below the source's last row (0 inside the source, -1 where no run reaches) and the
// run's length Lr. Mirror and full description: walk() in patina/tex/reference/trickle.py.
// The lane helpers (tr_*) are the same in trickle_draw.wgsl (each kernel file is compiled on its own).

fn tr_smooth(f: f32) -> f32 {
    return f * f * (3.0 - 2.0 * f);
}

fn tr_vn1(s: u32, k: u32, tf: f32, cells: u32) -> f32 {
    let x = tf * f32(cells);
    let i = floor(x);
    let f = x - i;
    let ii = u32(i32(i));
    let a = u01(hash2(s, k, ii % cells));
    let b = u01(hash2(s, k, (ii + 1u) % cells));
    return a + (b - a) * tr_smooth(f);
}

fn tr_vn2(s: u32, uf: f32, tf: f32, nu: u32, nt: u32) -> f32 {
    let x = uf * f32(nu);
    let y = tf * f32(nt);
    let ix = floor(x);
    let iy = floor(y);
    let fx = tr_smooth(x - ix);
    let fy = tr_smooth(y - iy);
    let x0 = u32(i32(ix)) % nu;
    let x1 = (u32(i32(ix)) + 1u) % nu;
    let y0 = u32(i32(iy)) % nt;
    let y1 = (u32(i32(iy)) + 1u) % nt;
    let a = u01(hash2(s, x0, y0));
    let b = u01(hash2(s, x1, y0));
    let c = u01(hash2(s, x0, y1));
    let d = u01(hash2(s, x1, y1));
    let top = a + (b - a) * fx;
    let bot = c + (d - c) * fx;
    return top + (bot - top) * fy;
}

// random number i of lane k; e = 0: one for the lane, tr_key(): one for each run it sends
fn tr_lane_rand(s: u32, i: u32, k: u32, e: u32) -> f32 {
    return u01(hash2(hash_seed(s, i), k, e));
}

// rough: which stretch of the lane (16 per tile, shifted per lane) a run leaving at tf belongs to
fn tr_key(s: u32, k: u32, tf: f32) -> u32 {
    if (params.rough <= 0.0) { return 0u; }
    return u32(floor(tf * 16.0 + tr_lane_rand(s, 12u, k, 0u))) + 1u;
}

fn tr_centre(s: u32, k: u32, tf: f32) -> f32 {
    let n = u32(params.n_lanes);
    let jit = (tr_lane_rand(s, 2u, k, 0u) - 0.5) * 0.7;
    let uf = (f32(k) + 0.5) / f32(n);
    let shared_m = tr_vn2(hash_seed(s, 6u), uf, tf, max(n / 3u, 1u), 4u);
    let own = tr_vn1(hash_seed(s, 7u), k, tf, 32u);
    var m = 0.65 * (2.0 * shared_m - 1.0) + 0.35 * (2.0 * own - 1.0);
    if (params.rough > 0.0) {
        m = m + params.rough * 0.4 * (2.0 * tr_vn1(hash_seed(s, 13u), k, tf, 110u) - 1.0);
    }
    let base = params.lane_w * ((f32(k) + 0.5) + jit);
    return base + params.meander * m;
}

fn tr_vertical() -> bool {
    return params.direction < 2u;
}

// image texel of across index a and along index t (both already wrapped or clamped)
fn tr_img(a: i32, t: i32, nt: i32) -> vec2<i32> {
    if (params.direction == 0u) {
        return vec2<i32>(a, t);
    }
    if (params.direction == 1u) {
        return vec2<i32>(a, (nt - 1) - t);
    }
    if (params.direction == 2u) {
        return vec2<i32>(t, a);
    }
    return vec2<i32>((nt - 1) - t, a);
}

fn tr_wrap_a(i: i32, na: i32) -> i32 {
    if (tr_vertical()) {
        return wrap_coord(i, na);
    }
    return wrap_coord_y(i, na);
}

fn tr_wrap_t(t: i32, nt: i32) -> i32 {
    if (tr_vertical()) {
        return wrap_coord_y(t, nt);
    }
    return wrap_coord(t, nt);
}

fn tr_across(img: texture_2d<f32>, c: f32, t: i32, na: i32, nt: i32) -> f32 {
    let x = c - 0.5;
    let i0f = floor(x);
    let fw = x - i0f;
    let i0 = i32(i0f);
    let tt = tr_wrap_t(t, nt);
    let va = textureLoad(img, tr_img(tr_wrap_a(i0, na), tt, nt), 0).r;
    let vb = textureLoad(img, tr_img(tr_wrap_a(i0 + 1, na), tt, nt), 0).r;
    return va + (vb - va) * fw;
}

// is along-row t of lane k inside the source (the same read as the walk's)
fn tr_inside(k: u32, t: i32, na: i32, nt: i32) -> bool {
    let tm = wrap_coord(t, nt);
    let tf = (f32(tm) + 0.5) / f32(nt);
    let c = tr_centre(params.seed_hash, k, tf);
    return tr_across(source, c, t, na, nt) > 0.5;
}

// start="along": (cell index, rows from the cell's first row to tm, cell length) of row tm
fn tr_cell(tm: u32, shift: u32, ncell: u32, ntu: u32) -> vec3<u32> {
    let tsh = (tm + shift) % ntu;
    let c = (tsh * ncell) / ntu;
    let st = (c * ntu + ncell - 1u) / ncell;
    let en = ((c + 1u) * ntu + ncell - 1u) / ncell;
    return vec3<u32>(c, tsh - st, en - st);
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let k = gid.x;
    let dims = vec2<i32>(textureDimensions(source));
    var na = dims.x;
    var nt = dims.y;
    if (!tr_vertical()) {
        na = dims.y;
        nt = dims.x;
    }
    let s = params.seed_hash;
    // a strip material (tile="x") clamps y instead of wrapping: runs down/up start at the edge
    let strip = wrap_coord_y(-1, 2) == 0;
    var t0 = -nt;
    if (strip && tr_vertical()) {
        t0 = 0;
    }
    var te = -1;
    var have = false;
    var lr = 0.0;
    // start="along": one possible start per lane and cell (cells shifted per lane), on a random
    // row of the cell inside the source, kept with chance per cell
    let along = params.start == 1u;
    let bounded = strip && tr_vertical();
    let ntu = u32(nt);
    let ncell = u32(params.ncell);
    let shift = min(u32(floor(tr_lane_rand(s, 9u, k, 0u) * f32(nt))), ntu - 1u);
    var cell_end = t0;
    var start_row = t0 - 1;
    for (var t = t0; t < nt; t++) {
        let tm = wrap_coord(t, nt);
        let tf = (f32(tm) + 0.5) / f32(nt);
        let c = tr_centre(s, k, tf);
        if (along && t >= cell_end) {
            let cc = tr_cell(u32(tm), shift, ncell, ntu);
            let cs = t - i32(cc.y);
            cell_end = cs + i32(cc.z);
            start_row = t0 - 1;
            var cnt = 0u;
            for (var r = cs; r < cell_end; r++) {
                if (bounded && (r < 0 || r >= nt)) { continue; }
                if (tr_inside(k, r, na, nt)) { cnt += 1u; }
            }
            if (cnt > 0u && u01(hash2(hash_seed(s, 10u), k, cc.x)) < params.chance) {
                let j = min(u32(floor(u01(hash2(hash_seed(s, 11u), k, cc.x)) * f32(cnt))), cnt - 1u);
                var seen = 0u;
                for (var r = cs; r < cell_end; r++) {
                    if (bounded && (r < 0 || r >= nt)) { continue; }
                    if (tr_inside(k, r, na, nt)) {
                        if (seen == j) {
                            start_row = r;
                            break;
                        }
                        seen += 1u;
                    }
                }
            }
        }
        var v = 0.0;
        if (!along) {
            v = tr_across(source, c, t, na, nt);
        }
        let e = tr_key(s, k, tf);
        let wet = !along && (v > 0.5);
        var ins = wet && tr_lane_rand(s, 1u, k, e) < params.chance;
        if (ins && params.rough > 0.0) { ins = !(bounded && t + 1 >= nt) && !tr_inside(k, t + 1, na, nt); }   // only the last row of a source
        let lv = clamp(tr_lane_rand(s, 5u, k, e) + 0.6 * (tr_vn1(hash_seed(s, 5u), k, tf, 3u) - 0.5), 0.0, 1.0);
        let lf = 1.0 - 0.85 * params.variation * lv;
        var lb = 1.0;
        if (params.has_length_by == 1u) {
            lb = clamp(tr_across(length_by, c, t, na, nt), 0.0, 1.0);
        }
        let lnew = max(params.length * lf * lb, 1.0);
        if (along) {
            if (t == start_row) {
                te = t;
                lr = lnew;
                have = true;
            }
            let Da = f32(t - te);
            let runa = have && (Da <= lr);
            var oda = -1.0;
            var ola = 0.0;
            if (runa) {
                oda = Da;
                ola = lr;
            }
            if (t >= 0) {
                textureStore(out_table, vec2<i32>(i32(k), t), vec4<f32>(oda, ola, 0.0, 0.0));
            }
            continue;
        }
        if (ins) {
            te = t;
            lr = lnew;
            have = true;
            if (params.rough > 0.0) {   // it ends where the next edge below sends a run of its own, instead of being cut off there
                var here = false;
                for (var r = t + 1; f32(r - t) < lnew; r++) {
                    if (bounded && r + 1 >= nt) { break; }
                    let below = tr_inside(k, r + 1, na, nt);
                    let last = here && !below;
                    here = below;
                    if (last) {
                        let rf = (f32(wrap_coord(r, nt)) + 0.5) / f32(nt);
                        if (tr_lane_rand(s, 1u, k, tr_key(s, k, rf)) < params.chance) {
                            lr = f32(r - t);
                            break;
                        }
                    }
                }
            }
        }
        let D = f32(t - te);
        let run = have && (D <= lr);
        var od = -1.0;
        if (run) {
            od = D;
        }
        if (ins) {
            od = 0.0;
        }
        var ol = 0.0;
        if (run || ins) {
            ol = lr;
        }
        if (t >= 0) {
            textureStore(out_table, vec2<i32>(i32(k), t), vec4<f32>(od, ol, 0.0, 0.0));
        }
    }
}
