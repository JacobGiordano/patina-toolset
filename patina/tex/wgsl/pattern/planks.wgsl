// planks: rows of long boards, with random or stepped end joints (or none) and boards of one or of
// varied widths. Mirror: patina/tex/reference/planks.py (layout notes there).
// Worked out for horizontal boards; params.transpose = 1 swaps x and y (boards standing up), count
// then arrives swapped: count = (boards along a row, rows). gap and bevel in texels.
// #include "lib/fractal.wgsl"

const TAU: f32 = 6.2831853;

// Border k of a row of slots sits at k + 0.5 + border_off(k) (slot units). The offset is kept apart
// from k + 0.5 so distances to a border are (exact texel-centre offset) - (offset): one rounding of a
// value below 1, instead of the rounding of k + 0.5 + offset (a whole ulp of k, which fma contraction
// moves differently per device and the bevel magnifies by the slot width in texels).
fn border_off(s: u32, k: i32, n: i32, row: u32, spread: f32) -> f32 {
    let hh = u01(hash2(s, u32(wrap_coord(k, n)), row));
    return (hh - 0.5) * spread;
}

struct Slot {
    i: i32,        // which slot, 0 .. n - 1
    lo: f32,       // distance to its lower border, slot units
    hi: f32,       // distance to its upper border, slot units
    span: f32,     // its size, slot units (lo + hi)
};

// The slot that holds x (slot units, exact), n slots per tile, borders moved by up to spread / 2.
fn find_slot(x: f32, n: i32, s: u32, row: u32, spread: f32) -> Slot {
    let k0 = i32(floor(x));
    let c0 = x - (f32(k0) + 0.5);              // exact, in [-0.5, 0.5)
    let e0 = border_off(s, k0, n, row, spread);
    if (c0 >= e0) {
        let e1 = border_off(s, k0 + 1, n, row, spread);
        return Slot(wrap_coord(k0 + 1, n), c0 - e0, (1.0 - c0) + e1, 1.0 + (e1 - e0));
    }
    let em = border_off(s, k0 - 1, n, row, spread);
    return Slot(wrap_coord(k0, n), (c0 + 1.0) - em, e0 - c0, 1.0 + (e0 - em));
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    var gxy = gid.xy;
    if (params.transpose == 1u) { gxy = gid.yx; }
    let uv = texel_uv(gxy, ctx.size);
    let cx = params.count.x;
    let cy = params.count.y;
    let sw = f32(ctx.size.x) / f32(cx);
    let sh = f32(ctx.size.y) / f32(cy);
    let s = hash_seed(ctx.seed, params.seed);

    // which row, and where across the board
    var j = 0;
    var fy = 0.0;
    var dy = 0.0;
    var sides = vec2<f32>(0.0);                // texels to the board's lower and upper side
    var ends = vec2<f32>(1e9);                 // and to its two ends
    if (params.width_var > 0.0) {
        let r = find_slot(uv.y * f32(cy), cy, hash_seed(s, 5u), 0u, params.width_var);
        j = r.i;
        fy = r.lo / r.span;
        dy = min(r.lo, r.hi) * sh;
        sides = vec2<f32>(r.lo, r.hi) * sh;
    } else {
        let yr = uv.y * f32(cy) + 0.5;
        let jr = floor(yr);
        fy = yr - jr;
        j = wrap_coord(i32(jr), cy);
        dy = min(fy, 1.0 - fy) * sh;
        sides = vec2<f32>(fy, 1.0 - fy) * sh;
    }

    // which board of the row, and where along it
    var i = 0;
    var fx = uv.x;
    var d = dy;
    var hm = 0.5 * (1.0 - params.width_var) * sh;
    if (params.joints == 1u) {
        // stagger: row j starts (j x step) mod 1024 / 1024 of a board later; whole 1/1024 steps keep
        // the coordinate exact
        let shift = f32((u32(j) * params.stagger_step) % 1024u) / 1024.0;
        let b = find_slot(uv.x * f32(cx) - shift, cx, hash_seed(s, 1u), u32(j), params.length_var);
        i = b.i;
        fx = b.lo / b.span;
        d = min(min(b.lo, b.hi) * sw, dy);
        ends = vec2<f32>(b.lo, b.hi) * sw;
        hm = 0.5 * min((1.0 - params.length_var) * sw, (1.0 - params.width_var) * sh);
    }

    let g = 0.5 * params.gap;
    // wear: a board only ever loses wood, so its borders and id stay where they are (planks.py, "wear")
    let kw = 2.0 * params.wear;
    let W = f32(ctx.size.x);
    let key = hash2(hash_seed(s, 9u), u32(i), u32(j));
    var bevel = params.bevel;
    var face = 0.0;
    if (kw > 0.0) {
        let loss = kw * 0.012 * sh;                                           // texels
        let fc = clamp(cy * 9, 8, 256);                                       // slivers per tile, across
        let sliver = fr_smooth(0.07, 0.2, fr_noise2(hash_seed(key, 1u), uv, vec2<i32>(max(fc / 14, 1), fc), 6, 0.6, W));
        let run = vec2<f32>(fr_noise(hash_seed(key, 2u), vec2<f32>(uv.x, 0.37), 5, 9, 0.6, W),
                            fr_noise(hash_seed(key, 3u), vec2<f32>(uv.x, 0.37), 5, 9, 0.6, W));
        let side = sides - loss * max(0.35 + 1.6 * run, vec2<f32>(0.0));
        let cut = vec2<f32>(fr_noise(hash_seed(key, 4u), vec2<f32>(0.37, uv.y), 2 * fc, 7, 0.75, W),
                            fr_noise(hash_seed(key, 5u), vec2<f32>(0.37, uv.y), 2 * fc, 7, 0.75, W));
        let skew = (fy - 0.5) * 2.0 * (vec2<f32>(u01(hash2(key, 6u, 0u)), u01(hash2(key, 7u, 0u))) - 0.5);
        let end = ends - loss * max(0.5 + 1.4 * cut + skew, vec2<f32>(0.0));
        d = min(min(side.x, side.y), min(end.x, end.y)) - 2.2 * loss * sliver * (1.0 - fr_smooth(0.0, 9.0 * loss + 1.0, d));
        let blunt = fr_noise2(hash_seed(key, 8u), uv, vec2<i32>(max(fc / 9, 1), max(fc / 6, 1)), 5, 0.6, W);
        bevel = max(bevel * (1.0 + 2.4 * min(kw, 1.0) * blunt), 0.3 * bevel) + 0.5 * loss * (0.5 + blunt);
        // the face: cupped across, twisted, uneven
        let x = 2.0 * fy - 1.0;
        let cup = 2.0 * u01(hash2(key, 9u, 0u)) - 1.0;
        let twist = 2.0 * u01(hash2(key, 10u, 0u)) - 1.0;
        face = kw * (0.10 * abs(cup) * select(1.0 - x * x, x * x, cup > 0.0) + 0.04 * (1.0 + twist * x * sin(TAU * (uv.x + u01(hash2(key, 11u, 0u)))))
                     + 0.10 * (0.5 + fr_noise2(hash_seed(key, 12u), uv, vec2<i32>(3, max(2 * cy, 3)), 4, 0.5, W)));
    }
    let din = d - g;
    let be = max(min(max(bevel, 1.0), hm - g), 1e-4);
    let k = clamp(din / be, 0.0, 1.0);
    let prof = k * k * (3.0 - 2.0 * k);
    let top = 1.0 - params.height_var * u01(hash2(s, u32(i), u32(j)));
    // gap: how much of this texel lies in the trench, |distance to the border| < g
    var gap = clamp(min(g, d + 0.5) - max(-g, d - 0.5), 0.0, 1.0);
    if (kw > 0.0) { gap = clamp(g + 0.5 - d, 0.0, 1.0); }

    let p = vec2<i32>(gid.xy);
    var id = u32(1 + j * cx + i);
    var tuv = vec2<f32>(fx, fy);
    if (params.transpose == 1u) {
        id = u32(1 + i * cy + j);              // i counts down the board, j is the column
        tuv = tuv.yx;
    }
    textureStore(out_height, p, gray4(prof * top * (1.0 - face)));
    textureStore(out_id, p, vec4<u32>(id, 0u, 0u, 0u));
    textureStore(out_edge, p, gray4(1.0 - prof));
    textureStore(out_gap, p, gray4(gap));
    textureStore(out_uv, p, vec4<f32>(tuv, 0.0, 0.0));
    textureStore(out_parity, p, gray4(f32(u32(i + j) % 2u)));
}
