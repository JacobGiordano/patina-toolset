// recess: openings (windows, arches, niches, doors, panels) at listed places, none like the next.
// Mirror and full description: patina/tex/reference/recess.py. table = the centres in fractions of a cell;
// size, reveal, surround, sill and stones arrive in texels.
// #include "lib/fractal.wgsl"

fn rc_draw(key: u32, c: u32) -> f32 {
    return u01(hash2(key, c, 91u));
}

// Which of n pieces the place t (0..n) lies in. Cuts are off by up to loose / 2; a ring has no ends.
fn rc_cut(key: u32, j: i32, n: i32, loose: f32, ring: bool) -> f32 {
    if (!ring && (j <= 0 || j >= n)) { return f32(j); }
    return f32(j) + loose * (u01(hash2(key, u32(wrap_coord(j, n)), 92u)) - 0.5);
}

fn rc_piece(key: u32, t: f32, n: i32, loose: f32, ring: bool) -> u32 {
    var k = clamp(i32(floor(t)), 0, n - 1);
    if (t < rc_cut(key, k, n, loose, ring)) { k -= 1; } else if (t >= rc_cut(key, k + 1, n, loose, ring)) { k += 1; }
    return u32(select(clamp(k, 0, n - 1), wrap_coord(k, n), ring));
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let uv = texel_uv(gid.xy, ctx.size);
    let P = uv * vec2<f32>(ctx.size);
    let s = hash_seed(ctx.seed, params.seed);
    let cell = vec2<f32>(ctx.size) / vec2<f32>(params.repeat);
    let big = 1e6;
    var best = big;
    var id = 0u;
    var loc = vec2<f32>(0.0);
    var frame = 0.0;
    var sill = 0.0;
    var block = 0u;
    var scale = 1.0;
    let loose = min(1.4 * params.uneven, 0.75);
    // a band or a pillar across the whole tile meets itself at the border: no tilt, no lean, exactly one tile long
    let across = params.size.x >= f32(ctx.size.x);
    let down = params.size.y >= f32(ctx.size.y);
    for (var i = 0; i < params.count; i++) {
        let q = P - vec2<f32>(table[2u * u32(i)], table[2u * u32(i) + 1u]) * cell;
        let k = floor(q / cell + 0.5);
        var o = q - k * cell;                              // from the nearest copy's middle
        let kx = wrap_coord(i32(k.x), params.repeat.x);
        let ky = wrap_coord(i32(k.y), params.repeat.y);
        let me = 1u + u32(i) + u32(params.count) * u32(ky * params.repeat.x + kx);
        let key = hash_seed(s, me);
        let un = params.uneven;
        // built by hand: every copy its own size, place, lean and sides
        var a = 0.5 * params.size.x * (1.0 + 0.16 * un * (rc_draw(key, 0u) - 0.5));
        var b = 0.5 * params.size.y * (1.0 + 0.10 * un * (rc_draw(key, 1u) - 0.5));
        if (across) { a = 0.5 * f32(ctx.size.x); }
        if (down) { b = 0.5 * f32(ctx.size.y); }
        let small = min(a, b);
        o -= 0.12 * un * small * (vec2<f32>(rc_draw(key, 2u), rc_draw(key, 3u)) - 0.5);
        let turn = select(0.05 * un * (rc_draw(key, 4u) - 0.5), 0.0, across || down);
        o = vec2<f32>(o.x + turn * o.y, o.y - turn * o.x);
        let fq = max(i32(round(1.2 * f32(ctx.size.x) / small)), 1);
        let nk = hash_seed(key, 7u);
        let wob = vec2<f32>(fr_noise(nk, uv, min(fq, 256), 5, 0.62, f32(ctx.size.x)), fr_noise(hash_seed(nk, 1u), uv, min(fq, 256), 5, 0.62, f32(ctx.size.x)));
        o += 0.30 * un * small * wob;
        let ty = o.y / b;                                  // -1 at the head, 1 at the foot
        let lean = select(0.10 * un * ty, 0.0, down);
        let left = a * (1.0 + lean * (rc_draw(key, 5u) - 0.5));
        let right = a * (1.0 + lean * (rc_draw(key, 6u) - 0.5));
        var side = max(-o.x - left, o.x - right);
        var foot = o.y - b;
        var head = -b - o.y;
        if (across) { side = -big; }
        if (down) { foot = -big; head = -big; }
        if (params.shape == 1u && params.rise > 0.0) {             // arched head
            let r = min(params.rise * a, 1.9 * b);
            let R = (a * a + r * r) / (2.0 * r);
            let cy = -b + R;
            let spring = -b + r;
            if (o.y < spring) {
                let c = vec2<f32>(o.x, o.y - cy);
                head = length(c) - R;
                side = min(side, max(head, 0.0));
            }
        }
        // the cut stones round it: which side this is, which stone, how much wider or narrower the frame is there
        var sec = 0u;
        var piece = 0u;
        var wide = 1.0;
        if (params.stones > 0.0) {
            let L = params.stones;
            var top = -b;
            if (params.shape == 1u && params.rise > 0.0) { top = -b + min(params.rise * a, 1.9 * b); }
            if (params.surround <= 0.0) {                          // no frame: the part itself is a stack of stones, as a pillar is
                let up = b >= a;
                let len = select(a, b, up);
                let ring = select(across, down, up);
                let at = select(o.x, o.y, up) / len * 0.5 + 0.5;
                let n = clamp(i32(round(2.0 * len / L)), 1, 250);
                sec = 6u;
                piece = rc_piece(hash_seed(key, 106u), select(clamp(at, 0.0, 1.0), at - floor(at), ring) * f32(n), n, loose, ring);
            } else if (params.shape == 2u) {                       // a ring of wedges
                let e = o / vec2<f32>(a, b);
                let n = clamp(i32(round(3.1415927 * (a + b) / L)), 4, 250);
                sec = 5u;
                piece = rc_piece(hash_seed(key, 105u), (atan2(e.x, -e.y) / 6.2831853 + 0.5) * f32(n), n, loose, true);
                wide = 0.95 + 0.2 * u01(hash2(key, piece, 105u));
            } else if (o.y > b) {                                  // the sill, or the stones under it
                let e = a + max(0.8 * params.sill, 1.7 * params.surround);
                let n = clamp(i32(round(2.0 * e / (2.2 * L))), 1, 250);
                sec = 4u;
                piece = rc_piece(hash_seed(key, 104u), (clamp(o.x / e, -1.0, 1.0) * 0.5 + 0.5) * f32(n), n, loose, false);
            } else if (o.y < top && params.shape == 1u) {          // wedges of the arch, one of them on top in the middle
                let r = min(params.rise * a, 1.9 * b);
                let R = (a * a + r * r) / (2.0 * r);
                let c = vec2<f32>(o.x, o.y - (-b + R));
                let half_turn = asin(min(a / R, 1.0));
                let n = clamp(2 * i32(floor(R * half_turn / (0.5 * L))) + 1, 3, 249);
                sec = 3u;
                piece = rc_piece(hash_seed(key, 103u), clamp(atan2(c.x, -c.y) / half_turn * 0.5 + 0.5, 0.0, 1.0) * f32(n), n, 0.6 * loose, false);
                wide = 0.95 + 0.2 * u01(hash2(key, piece, 103u));
                if (piece == u32(n / 2)) { wide = 1.3; }
            } else if (o.y < top) {                                // the lintel
                let e = a + 1.7 * params.surround;
                let n = 2 * i32(floor(e / (2.6 * L))) + 1;
                sec = 2u;
                piece = rc_piece(hash_seed(key, 102u), (clamp(o.x / e, -1.0, 1.0) * 0.5 + 0.5) * f32(min(n, 249)), min(n, 249), loose, false);
                wide = 1.25;
            } else {                                               // the sides: long and short stones by turns
                let n = clamp(i32(round((b - top) / L)), 1, 250);
                sec = select(1u, 0u, o.x < 0.0);
                piece = rc_piece(hash_seed(key, 100u + sec), (o.y - top) / (b - top) * f32(n), n, loose, false);
                wide = 0.8 + 0.2 * u01(hash2(key, piece, 100u + sec)) + (0.3 + 0.5 * u01(hash2(key, piece, 110u + sec))) * f32((piece + sec) & 1u);
            }
        }
        var d = max(side, max(head, foot));
        if (params.shape == 0u || params.shape == 1u) {            // true distance outside the lower corners
            let c = max(vec2<f32>(side, foot), vec2<f32>(0.0));
            if (c.x > 0.0 && c.y > 0.0) { d = length(c); }
        }
        if (params.shape == 2u) {                                  // round
            let e = o / vec2<f32>(a, b);
            d = (length(e) - 1.0) * small;
        }
        if (d < best) {
            best = d;
            id = me;
            scale = small;
            block = 0u;
            if (params.stones > 0.0) { block = (me * 8u + sec) * 256u + piece + 1u; }     // the stones go on round the corner, down the side walls
            loc = vec2<f32>(clamp(0.5 + 0.5 * o.x / a, 0.0, 1.0), clamp(0.5 + 0.5 * ty, 0.0, 1.0));
        }
        if (params.surround > 0.0) {
            let out_edge = params.surround * wide * (1.0 + 0.5 * un * wob.x);
            var here = clamp(0.5 + out_edge - d, 0.0, 1.0);
            let under = params.stones > 0.0 && params.sill > 0.0 && params.shape != 2u && o.y > b;     // the sill lies there
            if (under) { here = 0.0; }
            frame = max(frame, here);
        }
        if (params.sill > 0.0) {
            let low = select(b, b + params.surround, params.shape == 2u && params.stones > 0.0);         // under the ring
            let y = abs(o.y - low - 0.5 * params.sill) - 0.5 * params.sill;
            let x = abs(o.x) - a - max(0.8 * params.sill, select(0.0, 1.55 * params.surround, params.stones > 0.0 && params.shape != 2u));
            let here = clamp(0.5 - max(x, y), 0.0, 1.0);
            sill = max(sill, here);
        }
    }
    let p = vec2<i32>(gid.xy);
    let reveal = max(params.reveal, 1.0);
    // the arris is broken, not drawn: bites, chips and stretches rubbed round. They come off the wall round an opening, off the part
    // itself where it stands out, and leave the other end of the slope alone
    let W = f32(ctx.size.x);
    let c = 0.08 * scale;
    let f = clamp(i32(round(W / (2.5 * c))), 1, 256);
    let km = hash_seed(hash_seed(s, 8u), id);
    let along = fr_smooth(-0.10, 0.25, fr_noise(hash_seed(km, 1u), uv, max(f / 4, 1), 2, 0.55, W));
    let chip = max(fr_noise(hash_seed(km, 2u), uv, max(f / 2, 1), 4, 0.55, W) - (0.36 - 0.24 * params.wear), 0.0);
    let loss = min(4.0 * params.wear, 1.0) * c * max((0.08 + (0.35 + 0.85 * along) * 2.6 * params.wear) * abs(fr_noise(hash_seed(km, 3u), uv, f, 5, 0.55, W))
               - (0.06 + 0.26 * params.wear) * fr_noise(hash_seed(km, 4u), uv, f, 8, 0.7, W) + 9.0 * chip, 0.0);
    let drawn = best;
    // every stone was set by hand, none quite in line with the next, and turned a little
    if (params.stones > 0.0) {
        let kb = hash2(km, block, 5u);
        best += params.uneven * c * (1.6 * (u01(hash2(kb, 0u, 0u)) - 0.5) + 0.8 * fr_noise(kb, uv, max(f / 4, 1), 2, 0.4, W));
    }
    let t0 = clamp(-best / reveal, 0.0, 1.0);
    let raised = params.raised == 1u;
    if (raised) { best += loss * t0; } else { best -= loss * (1.0 - t0); }
    let inside = clamp(0.5 - best, 0.0, 1.0);
    let soft = params.wear * (0.03 + 0.45 * along) * min(c / reveal, 1.0) + 1e-4;
    var t = -best / reveal;
    if (raised) { t = 1.0 - t; }
    t = select(select(t, (t + soft) * (t + soft) / (4.0 * soft), t < soft), 0.0, t < -soft);
    if (raised) { t = 1.0 - t; }
    let depth = clamp(t, 0.0, 1.0);
    textureStore(out_depth, p, gray4(depth));
    textureStore(out_mask, p, gray4(inside));
    textureStore(out_surround, p, gray4(frame * (1.0 - sill) * (1.0 - inside)));
    textureStore(out_sill, p, gray4(sill * (1.0 - inside)));
    textureStore(out_block, p, vec4<u32>(select(0u, block, (max(frame, sill) > 0.0 || min(best, drawn) < 0.5) && (best > -1.3 * reveal || params.surround <= 0.0)), 0u, 0u, 0u));
    textureStore(out_id, p, vec4<u32>(select(0u, id, inside > 0.0), 0u, 0u, 0u));
    textureStore(out_uv, p, vec4<f32>(select(vec2<f32>(0.0), loc, inside > 0.0), 0.0, 0.0));
}
