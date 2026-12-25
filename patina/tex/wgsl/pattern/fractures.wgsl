// fractures: crack networks or long fractures with branching secondaries.
// Mirror and full description: patina/tex/reference/fractures.py.
// table (lines mode): one row per fracture (kx, ky, phase, pieces along it), drawn on the host.
// #include "lib/noise.wgsl"
// #include "lib/crack.wgsl"

const JIT: f32 = 0.85;
const BRANCH_DEPTH: f32 = 0.7;
const DIST_MAX: f32 = 0.5;
const BRANCH_KEEP: f32 = 0.75;
const FD_H: f32 = 0.00048828125;   // 1 / 2048
const SEC_BASE: u32 = 2097152u;    // 1 << 21: crack_id of secondary cracks starts above every main one

// crk_voronoi's result: distances to the nearest edge and the nearest kept edge (cells), the
// nearest cell's key, the keys of the cells across those edges, and the offset from the nearest
// cell's point (cells); groove = the depth of the kept edges around the cell.
struct CrkVor {
    d: vec2<f32>,
    ki: u32,
    ja: u32,
    jk: u32,
    off: vec2<f32>,
    groove: f32,
}

fn wrap01(u: f32) -> f32 {
    return u - floor(u);
}

// Band-limited perlin sum in about [-1, 1] at uv in [0, 1).
fn crk_noise(s: u32, uv: vec2<f32>, f0: u32, octaves: u32, gain: f32) -> f32 {
    let n = ctx.size.x;
    var acc = 0.0;
    var tot = 0.0;
    var a = 1.0;
    for (var k = 0u; k < octaves; k = k + 1u) {
        let fk = f0 << k;
        let wk = noise_octave_weight(k, fk, n, 1.0);
        let sk = hash_seed(s, k);
        let o = noise_lattice_offset(sk);
        let c = vec2<f32>(uv.x * f32(fk) + o.x, uv.y * f32(fk) + o.y);
        acc = acc + (a * wk) * noise_perlin_at(sk, c, fk);
        tot = tot + a * wk;
        a = a * gain;
    }
    return acc / tot * 1.41421356;
}

// Distances to the nearest edge and the nearest kept edge of a jittered Voronoi with S cells
// per tile, at cell coordinates c, in cells, with the keys around them (CrkVor). An edge between
// cells a and b is kept when u01(hash3(s, min, max, 21)) < keep. hw: half width of the cracks (texels); with k > 0
// every edge gets a width of its own and every cell a broken wall of its own (lib/crack.wgsl).
fn crk_voronoi(s: u32, uv: vec2<f32>, c: vec2<f32>, S: i32, keep: f32, hw: f32, pieces: i32, k: f32) -> CrkVor {
    let ic = vec2<i32>(floor(c));
    var px: array<f32, 25>;
    var py: array<f32, 25>;
    var d2: array<f32, 25>;
    var key: array<u32, 25>;
    var best = 3.0e38;
    var bi = 0u;
    var m = 0u;
    for (var dy = -2; dy <= 2; dy = dy + 1) {
        for (var dx = -2; dx <= 2; dx = dx + 1) {
            let ix = ic.x + dx;
            let iy = ic.y + dy;
            let wx = u32(wrap_coord(ix, S));
            let wy = u32(wrap_coord(iy, S));
            let jx = u01(hash3(s, wx, wy, 0u));
            let jy = u01(hash3(s, wx, wy, 1u));
            let ptx = f32(ix) + 0.5 + JIT * (jx - 0.5);
            let pty = f32(iy) + 0.5 + JIT * (jy - 0.5);
            let ex = c.x - ptx;
            let ey = c.y - pty;
            let dd = ex * ex + ey * ey;
            px[m] = ptx;
            py[m] = pty;
            d2[m] = dd;
            key[m] = wy * u32(S) + wx;
            if (dd < best) {
                best = dd;
                bi = m;
            }
            m = m + 1u;
        }
    }
    var dall = 1000.0;
    var dkept = 1000.0;
    let pix = px[bi];
    let piy = py[bi];
    let ki = key[bi];
    var ja = ki;
    var jk = ki;
    var groove = 0.0;
    var wall = vec2<f32>(1.0, 0.0);
    if (k > 0.0) { wall = ck_wall(hash_seed(s, 31u + ki), uv, pieces, k, f32(ctx.size.x)); }
    for (var j = 0u; j < 25u; j = j + 1u) {
        if (j == bi) {
            continue;
        }
        let qx = px[j] - pix;
        let qy = py[j] - piy;
        let ln = sqrt(qx * qx + qy * qy);
        let bd = (d2[j] - best) / (2.0 * max(ln, 1e-6));
        if (bd < dall) {
            dall = bd;
            ja = key[j];
        }
        let lo = min(ki, key[j]);
        let hi = max(ki, key[j]);
        if (u01(hash3(s, lo, hi, 21u)) < keep) {
            let wide = 1.0 + min(k, 1.0) * (1.2 * u01(hash3(s, lo, hi, 22u)) - 0.6);
            groove = max(groove, ck_broken(bd / f32(S) * f32(ctx.size.x), hw * wide, wall));
            if (bd < dkept) {
                dkept = bd;
                jk = key[j];
            }
        }
    }
    return CrkVor(vec2<f32>(dall, dkept), ki, ja, jk, vec2<f32>(c.x - pix, c.y - piy), groove);
}

fn crk_line_n(amp: f32, sn: u32, x: f32, y: f32) -> f32 {
    return amp * crk_noise(sn, vec2<f32>(wrap01(x), wrap01(y)), 2u, 5u, 0.6);
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let p = vec2<i32>(gid.xy);
    let n = f32(ctx.size.x);
    let uv = vec2<f32>((f32(gid.x) + 0.5) / f32(ctx.size.x), (f32(gid.y) + 0.5) / f32(ctx.size.y));
    let s = hash_seed(ctx.seed, params.seed);
    let wig = params.wiggle;
    let k_rough = 2.0 * params.rough;
    let pieces = ck_pieces(params.width, n);
    var dmain = DIST_MAX;
    var plate = 1u;
    var crack = 1u;
    var puv = vec2<f32>(0.0, 0.0);
    var wf0 = 8u;
    var rf0 = 4u;
    if (params.mode == 0u) { wf0 = u32(4 * params.scale); }
    var hw_main = 0.5 * params.width * (1.0 - params.width_var * (0.5 + 0.5 * crk_noise(hash_seed(s, 6u), uv, wf0, 2u, 0.5)));
    var q = uv;                                                    // the crooked centre lines
    if (k_rough > 0.0) {
        let f = select(32, 4 * params.scale, params.mode == 0u);
        q = uv + k_rough * select(0.012, 0.16 / f32(params.scale), params.mode == 0u) * ck_bend(s, uv, f, n);
        hw_main = hw_main * ck_open(s, uv, i32(wf0) / 2, k_rough, n);
    }
    var depth = 0.0;
    if (params.mode == 0u) {
        let S = params.scale;
        let a = 0.25 * wig / f32(S);
        let wx = crk_noise(hash_seed(s, 1u), uv, u32(2 * S), 2u, 0.5) * a;
        let wy = crk_noise(hash_seed(s, 2u), uv, u32(2 * S), 2u, 0.5) * a;
        let r = crk_voronoi(hash_seed(s, 3u), uv, vec2<f32>((q.x + wx) * f32(S), (q.y + wy) * f32(S)), S, 1.0, hw_main, pieces, k_rough);
        depth = r.groove;
        dmain = r.d.x / f32(S);
        plate = r.ki + 1u;
        crack = 1u + min(r.ki, r.ja) * u32(S * S) + max(r.ki, r.ja);
        puv = r.off;
        rf0 = u32(max(S, 2));
    } else {
        let amp0 = 0.12 * wig;
        for (var k = 0; k < params.count; k = k + 1) {
            let row = table[k];
            let sn = hash_seed(hash_seed(s, u32(100 + k)), 7u);
            let amp = amp0 * sqrt(row.x * row.x + row.y * row.y);
            // g = kx u + ky v + phase + amp noise; the gradient of the linear part is exact (kx, ky),
            // only the small noise term is differenced (a difference of g itself, about 3 in size,
            // over 2 FD_H turned its last-bit rounding into 1e-4 of the distance, enough to flip the
            // nearer fracture and its crack_id between devices where two are nearly equally far)
            let g0 = row.x * q.x + row.y * q.y + row.z + crk_line_n(amp, sn, q.x, q.y);
            let gx = row.x + (crk_line_n(amp, sn, q.x + FD_H, q.y)
                              - crk_line_n(amp, sn, q.x - FD_H, q.y)) / (2.0 * FD_H);
            let gy = row.y + (crk_line_n(amp, sn, q.x, q.y + FD_H)
                              - crk_line_n(amp, sn, q.x, q.y - FD_H)) / (2.0 * FD_H);
            let gl = max(sqrt(gx * gx + gy * gy), 0.2);
            let side = g0 - floor(g0 + 0.5);
            let d = abs(side) / gl;
            var wall = vec2<f32>(1.0, 0.0);
            var wide = 1.0;
            if (k_rough > 0.0) {
                wall = ck_wall(hash_seed(sn, select(31u, 32u, side < 0.0)), uv, pieces, k_rough, n);
                wide = 1.0 + min(k_rough, 1.0) * (0.8 * u01(hash2(sn, 2u, 0u)) - 0.4);
            }
            depth = max(depth, ck_broken(d * n, hw_main * wide, wall));
            // crack_id: fracture k, piece along it (a quarter of the tile long, whole pieces per tile)
            let al = -row.y * q.x + row.x * q.y;
            let m = u32(row.w);
            let piece = u32(floor((al - floor(al)) * f32(m))) % m;
            if (d < dmain) {
                dmain = d;
                crack = 1u + 16u * u32(k) + piece;
            }
        }
    }
    var dist = dmain;
    if (params.branches > 0.0) {
        let D = params.detail;
        let a2 = 0.15 * wig / f32(D);
        let vx = crk_noise(hash_seed(s, 4u), uv, u32(2 * D), 2u, 0.5) * a2;
        let vy = crk_noise(hash_seed(s, 5u), uv, u32(2 * D), 2u, 0.5) * a2;
        // regions with and without secondary cracks; their width tapers to nothing at the border
        let rn = crk_noise(hash_seed(s, 9u), uv, rf0, 2u, 0.5);
        let rt = clamp((0.5 + 0.5 * rn + (params.branches - 0.5) - 0.35) / 0.3, 0.0, 1.0);
        let region = rt * rt * (3.0 - 2.0 * rt);
        let r2 = crk_voronoi(hash_seed(s, 8u), uv, vec2<f32>((q.x + vx) * f32(D), (q.y + vy) * f32(D)), D, BRANCH_KEEP,
                             hw_main * params.branch_width * region, 2 * pieces, k_rough);
        let dsec = r2.d.y / f32(D);
        var fade = 1.0;
        if (params.mode == 1u) {
            let reach = max(params.reach / n, 1e-6);
            let t = clamp(dmain / reach, 0.0, 1.0);
            fade = 1.0 - t * t * (3.0 - 2.0 * t);
        }
        let sec = BRANCH_DEPTH * fade * r2.groove;
        depth = max(depth, sec);
        let dse = dsec / max(fade * region, 1e-3);
        if (dse < dist) {
            crack = SEC_BASE + 1u + min(r2.ki, r2.jk) * u32(D * D) + max(r2.ki, r2.jk);
        }
        dist = min(dist, dse);
    }
    dist = clamp(dist, 0.0, DIST_MAX);
    if (k_rough > 0.0) { depth = clamp(depth * ck_grit(s, uv, pieces, k_rough, n), 0.0, 1.0); }
    if (params.has_mask == 1u) {
        depth = depth * clamp(textureLoad(mask, p, 0).r, 0.0, 1.0);
    }
    textureStore(out_depth, p, gray4(depth));
    textureStore(out_dist, p, gray4(dist));
    textureStore(out_id, p, vec4<u32>(plate, 0u, 0u, 0u));
    textureStore(out_crack_id, p, vec4<u32>(crack, 0u, 0u, 0u));
    textureStore(out_uv, p, vec4<f32>(puv, 0.0, 0.0));
}
