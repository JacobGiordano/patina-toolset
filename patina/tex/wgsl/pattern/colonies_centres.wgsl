// colonies, pre-pass with density bound: one invocation per colony cell, packed by level (level L
// is the block of its cells, n0 * 2^L each way divided by the stretch along its axis, starting at
// the row after the blocks of the levels above). Places the cell's centre in
// proportion to density: 16 x 16 jittered sub-samples on the 1/256-cell lattice, each reads the
// density texel under it, and an exponential race (keys from the host table) picks one (integer
// texel picks, products and compares). Then decides whether the colony is kept from the cell's
// mean density and how much of its footprint (64 sunflower points from the table) survives
// follow. Writes
// (qx, qy, kept 0/1, 1). Mirror: colony_centres() in patina/tex/reference/colonies.py.

const CC_DISC: u32 = 64u;

// density texel under global 1/256-cell coordinates g of a level with span = cells * 256
fn cc_dens(g: vec2<i32>, span: vec2<i32>, dims: vec2<u32>) -> f32 {
    let gx = u32(wrap_coord(g.x, span.x));
    let gy = u32(wrap_coord(g.y, span.y));
    let tx = (gx * dims.x) / u32(span.x);
    let ty = (gy * dims.y) / u32(span.y);
    return clamp(textureLoad(density, vec2<i32>(i32(tx), i32(ty)), 0).r, 0.0, 1.0);
}

// cells across and down of level L: n0 * 2^L, divided by the stretch along its axis
fn cc_cells(n0: u32, L: u32) -> vec2<u32> {
    let nL = n0 << L;
    let short = max(1u, nL / u32(params.div));
    if (params.axis == 0u) {
        return vec2<u32>(short, nL);
    }
    return vec2<u32>(nL, short);
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let p = vec2<i32>(gid.xy);
    let n0 = u32(params.n0);
    var L = 0u;
    var y0 = 0u;
    var found = false;
    for (var l = 0u; l < u32(params.levels); l++) {
        let nl = cc_cells(n0, l);
        if (!found && gid.y >= y0 && gid.y < y0 + nl.y) {
            L = l;
            found = true;
        }
        if (!found) {
            y0 = y0 + nl.y;
        }
    }
    let nL = n0 << L;
    let nc = cc_cells(n0, L);
    if (!found || gid.x >= nc.x) {
        textureStore(out_centres, p, vec4<f32>(0.0, 0.0, 0.0, 1.0));
        return;
    }
    let cx = gid.x;
    let cy = gid.y - y0;
    let dims = vec2<u32>(textureDimensions(density));
    let span = vec2<i32>(nc * 256u);
    let g0 = vec2<i32>(i32(cx * 256u), i32(cy * 256u));
    let sL = hash_seed(params.seed_hash, 0x51u + L);
    let sc = hash_seed(sL, 0xC5u);
    let hh = hash3(sL, cx, cy, 0u);
    var bx = hh >> 24u;
    var by = lowbias32(hh) >> 24u;
    var bd = 0.0;
    var be = 1.0;
    var tot = 0.0;
    for (var j = 0u; j < 256u; j++) {
        let hj = hash3(sc, cx, cy, j);
        let px = (j % 16u) * 16u + (hj & 15u);
        let py = (j / 16u) * 16u + ((hj >> 4u) & 15u);
        let e = table[(hj >> 8u) & 255u];
        let d = cc_dens(g0 + vec2<i32>(i32(px), i32(py)), span, dims);
        tot = tot + d;
        if (d * be > bd * e) {
            bd = d;
            be = e;
            bx = px;
            by = py;
        }
    }
    // footprint: the centre and CC_DISC points within the colony's covered radius
    let RL = params.size * (1.0 / f32(1u << L));
    let rad = (RL * (0.5 + 0.5 * u01(hash3(sL, cx, cy, 2u)))) * params.reach;
    let ri = i32(floor((params.spread * rad) * f32(nL * 256u)));
    let gc = g0 + vec2<i32>(i32(bx), i32(by));
    // footprint points that survive follow: f (1 - d) < 1 - r (the centre: r = 0)
    var n = 0u;
    if (params.follow * (1.0 - bd) < 1.0) {
        n = 1u;
    }
    for (var k = 0u; k < CC_DISC; k++) {
        let o = vec2<i32>(i32(table[256u + 3u * k]), i32(table[257u + 3u * k]));
        let off = (vec2<i32>(ri) * (o + vec2<i32>(1024))) / vec2<i32>(1024) - vec2<i32>(ri);
        let d = cc_dens(gc + off, span, dims);
        if (params.follow * (1.0 - d) < table[258u + 3u * k]) {
            n = n + 1u;
        }
    }
    let m_c = tot * (1.0 / 256.0);
    let keep_r = u01(hash3(sL, cx, cy, 1u));
    var kept = 0.0;
    if (keep_r * f32(n) < (params.keep * m_c) * 65.0) {
        kept = 1.0;
    }
    textureStore(out_centres, p, vec4<f32>(f32(bx), f32(by), kept, 1.0));
}
