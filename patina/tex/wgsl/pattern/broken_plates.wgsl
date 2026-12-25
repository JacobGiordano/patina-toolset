// broken_plates: one size of flakes, laid on what the larger sizes left (one pass per size, from large to small). Mirror and full description:
// patina/tex/reference/broken_plates.py. Lengths in tile widths; heights in thicknesses of the largest flakes.
// #include "lib/fractal.wgsl"

const TAU: f32 = 6.2831853;

fn draw(h: u32, c: u32) -> f32 {
    return u01(hash2(h, c, 0u));
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let p = vec2<i32>(gid.xy);
    let uv = texel_uv(gid.xy, ctx.size);
    let W = f32(ctx.size.x);
    let was = textureLoad(state, p, 0);         // height; lip, + 2 in a hollow; room: how far to the border of the plate on top; slit
    let under = textureLoad(ident, p, 0).r;
    let below = textureLoad(depth, p, 0).rg;    // how thick the plate on top is here (a hollow goes no deeper); how far to the next plate that stands on it
    let stock = below.x;
    let r = params.radius;
    let n = params.cells;
    let nf = f32(n);
    let f = params.waves;
    let s = hash_seed(ctx.seed, params.seed);
    let ks = hash_seed(s, 10u + params.level);
    // nothing is ruled: space bends at the size of the flakes and frays below it
    let bend = vec2<f32>(fr_noise(hash_seed(ks, 80u), uv, 2 * f, 2, 0.5, W), fr_noise(hash_seed(ks, 81u), uv, 2 * f, 2, 0.5, W));
    let fray = vec2<f32>(fr_noise(hash_seed(ks, 82u), uv, 8 * f, 7, 0.5, W), fr_noise(hash_seed(ks, 83u), uv, 8 * f, 7, 0.5, W));
    let at = uv + r * (0.80 * bend + 0.40 * params.ragged * fray);
    let edge = fr_noise(hash_seed(ks, 84u), uv, 3 * f, 4, 0.55, W);           // a border is crisp here and worn down there
    let swell = fr_noise(hash_seed(ks, 85u), uv, f, 4, 0.5, W);
    let thin = fr_smooth(0.0, max(2.0 / W, 0.15 * r), was.z);                  // what lies on a plate thins out where that ends
    let keep = fr_smooth(0.0, 2.0 / W, below.y);
    let cell = vec2<i32>(floor(at * nf));
    let blunt = 0.10 + 0.4 * params.worn;                                      // corners break off
    var up = 0.0;
    var down = 0.0;
    var slit = 0.0;
    var up_id = 0u;
    var down_id = 0u;
    var up_lip = 0.0;
    var down_lip = 0.0;
    var up_next = 0.0;           // the second highest: where the two meet, one plate ends as well
    var down_next = 0.0;
    var up_room = 0.0;
    var down_room = 0.0;
    var room = was.z;
    var outer = below.y;
    let last = select(1, 0, n < 3);                                            // two cells per tile: the one on the right is the one on the left
    for (var gy = -1; gy <= last; gy++) {
        for (var gx = -1; gx <= last; gx++) {
            let c = vec2<i32>(wrap_coord(cell.x + gx, n), wrap_coord(cell.y + gy, n));
            for (var k = 0u; k < params.tries; k++) {
                let h = hash2(hash_seed(ks, 200u + k), u32(c.x), u32(c.y));
                let centre = (vec2<f32>(c) + vec2<f32>(draw(h, 0u), draw(h, 1u))) / nf;
                var d = at - centre;
                d = d - floor(d + 0.5);
                let a = params.angle + params.stray * TAU * (draw(h, 2u) - 0.5);
                let own = r * (0.65 + 0.35 * draw(h, 3u));
                let e = params.long * (0.8 + 0.2 * draw(h, 5u));
                let q = vec2<f32>((d.x * cos(a) - d.y * sin(a)) / own * e, (d.y * cos(a) + d.x * sin(a)) / own / e);     // x: towards the lip
                if (dot(q, q) >= 1.44) { continue; }
                // where they gather: broad patches; the largest lie everywhere
                let many = params.share * mix(1.0, 1.7 * fr_smooth(-0.12, 0.16, fr_noise(hash_seed(s, 7u), centre, 3, 4, 0.55, W)), select(0.0, params.patchy, params.level > 0u));
                if (draw(h, 9u) >= many) { continue; }
                let there = min(vec2<i32>(centre * vec2<f32>(ctx.size)), vec2<i32>(ctx.size) - 1);
                let scar = draw(h, 8u) < params.scars;
                if (!scar && textureLoad(ident, there, 0).r != under) { continue; } // it lies on one plate, not across the border of two; a break runs on
                var inside = 9.0;                                                  // a broken outline: straight runs at any angle
                for (var j = 0u; j < 7u; j++) {
                    let th = TAU / 7.0 * (f32(j) + 0.7 * (draw(h, 20u + j) - 0.5));
                    let line = 0.72 + 0.33 * draw(h, 30u + j) - q.x * cos(th) - q.y * sin(th);
                    let near = max(blunt - abs(inside - line), 0.0) / blunt;
                    inside = min(inside, line) - near * near * blunt * 0.25;
                }
                let crisp = draw(h, 6u);
                let steep = (1.2 + 14.0 * crisp * crisp) * (1.0 - 0.8 * params.worn) * clamp(1.0 + 3.5 * edge, 0.2, 2.5);
                let drop = min(steep, own * W / (1.5 * e));                       // a break is a texel wide or more
                let rise = 1.0 - params.tilt * (0.5 - 0.5 * clamp(q.x / 0.85, -1.0, 1.0));
                let top = rise * (1.0 + 0.8 * swell);
                let side = drop * inside;
                let num = params.first + u32(c.y * n + c.x) * params.tries + k;
                let t = select(thin, keep, scar) * params.thick * (0.45 + 0.75 * draw(h, 7u));
                if (inside <= 0.0) {                                              // the slit under a crisp lip
                    room = min(room, -inside * own);
                    if (!scar) { outer = min(outer, -inside * own); slit = max(slit, t * rise * fr_smooth(3.0, 9.0, steep) * min(0.05 * own * W, 1.0) * fr_smooth(0.0, 1.5, -inside * own * W) * (1.0 - fr_smooth(0.0, 0.05, -inside))); }
                    continue;
                }
                let m = 0.02 + 0.5 * params.worn;                                 // rounded over the more it is worn
                let g = max(m - abs(top - side), 0.0) / m;
                let z = t * max(min(top, side) - g * g * m * 0.25, 0.0);
                if (z <= 0.0) {                                                   // the tail, run out to nothing: a border as well
                    room = 0.0;
                    if (!scar) { outer = 0.0; }
                    continue;
                }
                let lip = fr_smooth(0.0, 0.25, top - side);
                if (scar) {
                    if (z > down) { down_next = down; down = z; down_id = num; down_lip = lip; down_room = inside * own; } else { down_next = max(down_next, z); }
                } else if (z > up) { up_next = up; up = z; up_id = num; up_lip = lip; up_room = inside * own; } else { up_next = max(up_next, z); }
            }
        }
    }
    var out = vec4<f32>(was.xy, room, was.w);
    down = min(down, 0.9 * stock);
    slit = slit * (1.0 - fr_smooth(0.0, 0.08 * params.thick, up));             // none where the plate that breaks off is itself covered
    var id = under;
    var rest = stock;
    if (up > 0.0) {
        let open = 1.0 - fr_smooth(0.0, 0.3 * params.thick, up);              // over a hollow: its edge goes down into it
        out = vec4<f32>(was.x + up - open * (down + 0.35 * slit), up_lip, min(was.z, min(up_room, (up - up_next) / params.thick * r)), 0.0);
        id = up_id;
        rest = up;
        outer = 1.0;
    } else {
        if (down > 0.0) {
            out = vec4<f32>(was.x - down, 2.0 + down_lip, min(room, min(down_room, (down - down_next) / params.thick * r)), was.w);
            id = down_id;
            rest = stock - down;
        }
        out.x = out.x - 0.35 * slit;
        out.w = max(out.w, min(slit * 3.0, 1.0));
    }
    textureStore(out_next, p, out);
    textureStore(out_number, p, vec4<u32>(id, 0u, 0u, 0u));
    textureStore(out_rest, p, vec4<f32>(rest, outer, 0.0, 0.0));
}
