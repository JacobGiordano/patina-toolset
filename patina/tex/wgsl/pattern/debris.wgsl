// debris: one size of sticks and chips, laid on what is there (one pass per size). Mirror and full description:
// patina/tex/reference/debris.py. Lengths and heights in tile widths.
// #include "lib/fractal.wgsl"

const TAU: f32 = 6.2831853;

fn draw(h: u32, c: u32) -> f32 {
    return u01(hash2(h, c, 0u));
}

fn corner(k: u32, x: f32, y: f32) -> f32 {
    return u01(hash2(k, bitcast<u32>(i32(x)), bitcast<u32>(i32(y))));
}

fn grainy(k: u32, x: f32, y: f32) -> f32 {              // smooth random numbers in the piece's own frame, 0..1
    let cx = floor(x);
    let cy = floor(y);
    let u = (x - cx) * (x - cx) * (3.0 - 2.0 * (x - cx));
    let v = (y - cy) * (y - cy) * (3.0 - 2.0 * (y - cy));
    let a = corner(k, cx, cy);
    let b = corner(k, cx + 1.0, cy);
    let c = corner(k, cx, cy + 1.0);
    let d = corner(k, cx + 1.0, cy + 1.0);
    return (a + (b - a) * u) * (1.0 - v) + (c + (d - c) * u) * v;
}

// a strand of fibres is broken into lengths of its own: a random shade for this length, and one that says if it is still there
fn length_of(k: u32, strand: f32, long: f32, run: f32, ragged: f32) -> vec2<f32> {
    let t = (long + ragged) / (run * (0.5 + corner(k, strand, 0.0))) + 40.0 + 9.0 * corner(k, strand, 1.0);
    return vec2<f32>(corner(k + 1u, strand, floor(t)), corner(k + 2u, strand, floor(t)));
}

// strands side by side, count to a half width: shade 0..1, broken away 0..1, the gap between two of them 0..1
fn strands(k: u32, sway: f32, long: f32, count: f32, run: f32, lost: f32, px: f32) -> vec3<f32> {
    let x = count * sway + 50.0 + 1.1 * (grainy(k, 0.7 * count * sway + 30.0, 0.24 * long + 60.0) - 0.5) + 0.35 * (grainy(k + 1u, count * sway + 30.0, 1.3 * long + 60.0) - 0.5);
    let strand = floor(x);
    let f = x - strand;
    let soft = clamp(1.4 * count / px, 0.05, 0.5);                      // borders at least two texels wide
    let ragged = 1.6 / count * grainy(k + 2u, 4.0 * x, 0.8 * long + 60.0);
    let here = length_of(k + 3u, strand, long, run, ragged);
    let next = length_of(k + 3u, strand + select(-1.0, 1.0, f > 0.5), long, run, ragged);
    let own = 1.0 - 0.5 * (1.0 - fr_smooth(0.0, soft, min(f, 1.0 - f)));
    return vec3<f32>(mix(next.x, here.x, own), mix(select(0.0, 1.0, next.y < lost), select(0.0, 1.0, here.y < lost), own), 2.0 * (1.0 - own) * min(1.0, 0.15 / soft));
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let p = vec2<i32>(gid.xy);
    let uv = texel_uv(gid.xy, ctx.size);
    let full = vec2<f32>(ctx.size);
    let W = full.x;
    let r = params.radius;
    let n = params.cells;
    let nf = f32(n);
    let s0 = hash_seed(ctx.seed, params.seed);
    let ks = hash_seed(s0, 10u + params.level);
    var now = textureLoad(state, p, 0);                 // height, along, across, grain
    var also = textureLoad(more, p, 0);                 // crack, end, large, tint
    var id = textureLoad(ident, p, 0).r;
    let under = now.x;
    var top = -1e9;
    let cell = vec2<i32>(floor(uv * nf));
    let last = select(1, 0, n < 3);                     // two cells per tile: the one on the right is the one on the left
    for (var gy = -1; gy <= last; gy++) {
        for (var gx = -1; gx <= last; gx++) {
            let c = vec2<i32>(wrap_coord(cell.x + gx, n), wrap_coord(cell.y + gy, n));
            for (var k = 0u; k < params.tries; k++) {
                let h = hash2(hash_seed(ks, 200u + k), u32(c.x), u32(c.y));
                let centre = (vec2<f32>(c) + vec2<f32>(draw(h, 0u), draw(h, 1u))) / nf;
                var d = uv - centre;
                let turns = floor(d + 0.5);
                d = d - turns;
                let chip = draw(h, 4u) < params.chips;
                let l = r * (0.55 + 0.45 * draw(h, 3u)) * select(1.0, 0.45, chip);
                if (dot(d, d) >= 1.25 * l * l) { continue; }
                let a = params.angle + params.stray * 0.5 * TAU * (draw(h, 2u) - 0.5);
                let dir = vec2<f32>(cos(a), -sin(a));
                let perp = vec2<f32>(sin(a), cos(a));
                let q = dot(d, dir) / l;                // -1 .. 1 along the piece
                if (abs(q) >= 1.0) { continue; }
                let b1 = l * params.bend * (draw(h, 7u) - 0.5) * select(0.5, 1.4, draw(h, 12u) < 0.25);
                let b2 = l * params.bend * 0.30 * (draw(h, 8u) - 0.5);
                let slim = draw(h, 5u);
                let w = select(l * params.wide * (0.45 + 1.1 * slim * slim), l * (0.22 + 0.45 * slim), chip);
                let y = dot(d, perp) - b1 * (1.0 - q * q) - b2 * sin(4.0 * q);
                if (abs(y) >= 1.25 * w) { continue; }
                let kn = hash2(h, 77u, 1u);
                let slab = min(w, 0.75 * r * params.wide);        // fibres are as fine in a broad chip as in a stick
                let fine = w / slab;
                let long = q * l / slab;                // along, in half widths of a stick
                // both sides wander on their own; one end is thinner
                let side = select(3u, 4u, y >= 0.0);
                let taper = 0.55 * draw(h, 9u) * (0.5 + 0.5 * q);
                var ww = w * (1.0 - taper) * (0.72 + 0.30 * grainy(kn + side, 0.35 * long + 90.0, 0.5) + 0.14 * grainy(kn + side, 1.7 * long + 90.0, 7.5));
                // slivers split off the sides: broken off short at one end, running out along the fibres at the other
                let px = slab * W;
                let hurt = params.chipped * clamp(px / 3.0 - 0.5, 0.0, 1.0);
                let run = 0.28 * long + 40.0 + 7.0 * draw(h, 20u + side) + 0.35 * grainy(kn + 20u + side, 4.0 * y / slab + 60.0, 0.5);
                let part = floor(run);
                if (corner(kn + 24u + side, part, 1.0) < 0.6 * hurt) { ww *= 1.0 - (0.12 + 0.5 * corner(kn + 24u + side, part, 2.0)) * (1.0 - run + part); }
                let s = y / ww;
                if (abs(s) >= 1.0) { continue; }
                // torn ends: slanting, in splinters
                let slant = 1.4 * (vec2<f32>(draw(h, 13u), draw(h, 14u)) - 0.5);
                let jag = vec2<f32>(0.9 * grainy(kn + 5u, 2.2 * s + 9.0, 0.5) + 0.7 * grainy(kn + 5u, 7.0 * s + 29.0, 1.5),
                                    0.9 * grainy(kn + 6u, 2.2 * s + 9.0, 0.5) + 0.7 * grainy(kn + 6u, 7.0 * s + 29.0, 1.5));
                let cut = w * (0.15 + params.torn * select(1.0, 0.45, chip) * jag + 0.6 * abs(slant) + 0.6 * slant * s);
                let to_end = min((1.0 - q) * l - cut.x, (1.0 + q) * l - cut.y);
                if (to_end <= 0.0) { continue; }
                // where they gather
                let many = params.share * mix(1.0, 1.9 * fr_smooth(-0.14, 0.14, fr_noise(hash_seed(s0, 7u), centre, 3, 4, 0.55, W)), params.patchy);
                var room = 1.0;
                if (params.has_density == 1u) {
                    room = textureLoad(density, min(vec2<i32>(stamp_home(centre * full, turns, full)), vec2<i32>(ctx.size) - 1), 0).r;
                }
                if (draw(h, 10u) >= many * room) { continue; }
                // it lies on the high places under its axis, and bridges the hollows
                var z = array<f32, 9>();
                var mean = 0.0;
                var lean = 0.0;
                for (var i = 0; i < 9; i++) {
                    let t = 0.23 * (f32(i) - 4.0);
                    let at = centre + dir * t * l + perp * (b1 * (1.0 - t * t) + b2 * sin(4.0 * t));
                    z[i] = textureLoad(state, wrap_coord2(vec2<i32>(floor(at * full)), vec2<i32>(ctx.size)), 0).x;
                    mean += z[i] / 9.0;
                    lean += z[i] * t / 3.174;            // 3.174 = the sum of t * t
                }
                lean = clamp(lean, -0.25 * l, 0.25 * l);
                var first = -1e9;                       // the third highest of the nine is what carries it
                var second = -1e9;
                var third = -1e9;
                for (var i = 0; i < 9; i++) {
                    let o = z[i] - mean - lean * 0.23 * (f32(i) - 4.0);
                    if (o > first) { third = second; second = first; first = o; } else if (o > second) { third = second; second = o; } else if (o > third) { third = o; }
                }
                let flat = draw(h, 6u) < params.split;
                let thick = w * select(0.85 + 0.3 * draw(h, 11u), 0.30 + 0.35 * draw(h, 11u), flat) * select(1.0, 0.55 + 0.45 * slab / w, chip) * select(1.0, slab / w, chip);
                let bed = mean + third + lean * q - 0.3 * slab + 0.9 * thick * draw(h, 15u);
                // fibres run along the piece, each octave only as far as a texel can show it
                let sway = fine * s + 0.22 * (grainy(kn + 7u, 0.12 * long + 60.0, 0.5) - 0.5);
                let s1 = strands(kn + 60u, sway, long, 1.6, 4.0, 0.30 * params.chipped, px);
                let s2 = strands(kn + 70u, sway, long, 5.5, 2.2, 0.22 * params.chipped, px);
                let much = min(params.chipped * 3.0, 1.0);
                let seen1 = clamp(px / 3.5 - 0.5, 0.0, 1.0);
                let seen2 = clamp(px / 11.0 - 0.5, 0.0, 1.0);
                let on1 = much * seen1;
                let on2 = much * seen2;
                let f1 = grainy(kn + 8u, 2.5 * sway + 40.0, (0.07 + 0.25 * hurt) * long + 60.0) - 0.5;
                let f2 = (grainy(kn + 9u, 7.0 * sway + 90.0, (0.12 + 0.3 * hurt) * long + 60.0) - 0.5) * clamp(px / 7.0 - 0.5, 0.0, 1.0);
                let f3 = (grainy(kn + 10u, 19.0 * sway + 250.0, 0.22 * long + 60.0) - 0.5) * clamp(px / 19.0 - 0.5, 0.0, 1.0);
                let f4 = (grainy(kn + 11u, 47.0 * sway + 600.0, 0.5 * long + 60.0) - 0.5) * clamp(px / 47.0 - 0.5, 0.0, 1.0);
                let fibre = clamp(0.5 + 0.55 * f1 + 0.50 * f2 + 0.40 * f3 + 0.30 * f4 + 0.30 * on1 * (s1.x - 0.5) + 0.45 * on2 * (s2.x - 0.5) - 0.10 * on2 * s2.z, 0.0, 1.0);
                // drying cracks: long, a texel wide or more, open in one stretch and shut in the next; where it is widened to be seen at all it is fainter
                let split = abs(grainy(kn + 12u, 0.9 * sway + 15.0, 0.05 * long + 60.0) - 0.5);
                let open = fr_smooth(0.45, 0.62, grainy(kn + 13u, 0.11 * long + 60.0, 0.9 * sway + 15.0));
                var crack = (1.0 - fr_smooth(0.0, max(0.03, 1.3 / px), split)) * (max(0.03, 0.7 / px) / max(0.03, 1.3 / px)) * open * clamp(px / 4.0 - 0.5, 0.0, 1.0);
                // flakes lifted out of its face along the fibres: the wood under them is fresh, what is left beside them curls up a little
                var gone = 0.0;
                var lip = 0.0;
                let sharp = max(0.03, 4.0 / px);                   // an edge is never thinner than two texels
                let edge = 1.0 - 0.46 * hurt - 0.5 * sharp;          // as large at every resolution
                let shown = clamp(px / 6.0 - 0.7, 0.0, 1.0);
                let flaked = min(hurt * 8.0, 1.0) * shown;
                for (var j = 0u; j < 2u; j++) {
                    let jf = f32(j);
                    let g = grainy(kn + 40u + j, (1.3 + 1.1 * jf) * sway + 33.0, (0.10 + 0.07 * jf) * long + 60.0) + 0.24 * (fibre - 0.5) + 0.14 * abs(q);
                    let m = fr_smooth(edge, edge + sharp, g);
                    gone += 0.5 * m;
                    lip = max(lip, fr_smooth(edge - max(0.08, 4.0 / px), edge, g) * (1.0 - m));
                }
                gone = gone * flaked + (1.0 - shown) * max(0.43 * params.chipped - 0.09, 0.0);       // too thin to show flakes: the average
                lip *= flaked;
                // weathering changes along the piece: blotches as long as a few widths, streaks along the fibres, one end older than the other
                let tint = clamp(0.5 + 0.75 * (grainy(kn + 50u, 0.33 * long + 60.0, 0.45 * s + 5.0) - 0.5) + 0.55 * (grainy(kn + 51u, 0.09 * long + 60.0, 3.2 * sway + 45.0) - 0.5)
                                 + 0.35 * (draw(h, 30u) - 0.5) * q + 0.3 * (grainy(kn + 52u, 1.3 * long + 90.0, 1.4 * sway + 25.0) - 0.5), 0.0, 1.0);
                // too thin to show single strands: the average of them
                let broken = much * max(mix(0.30 * params.chipped, s1.y, seen1), 0.6 * mix(0.22 * params.chipped, s2.y, seen2));
                gone = max(gone, 0.5 * broken);
                crack = max(crack, 0.55 * on1 * s1.z * open);
                let rim = clamp(to_end / (0.30 * slab), 0.0, 1.0);
                let blunt = 1.0 - (1.0 - rim) * (1.0 - rim);
                var body = sqrt(max(1.0 - s * s, 0.0));
                if (flat || chip) {
                    body = min(1.0, (1.0 - abs(s)) * 4.0 * fine) * (1.0 + 0.5 * (draw(h, 16u) - 0.5) * s);
                } else {
                    let turned = select(-1.0, 1.0, draw(h, 18u) < 0.5);
                    let facet = 1.0 - 0.5 * draw(h, 17u) * (0.5 + 0.5 * s * turned);                       // not lathe-turned: a flatter side
                    body = min(body, facet);
                }
                let tall = bed + thick * body * (0.35 + 0.65 * blunt) + min(slab, thick) * select(1.0, 0.45, chip) * (0.24 * (fibre - 0.5) - 0.35 * crack - 0.55 * gone + 0.16 * lip + 0.22 * on1 * (s1.x - 0.5) + 0.12 * on2 * (s2.x - 0.5)) * blunt;
                if (tall <= under || tall <= top) { continue; }
                top = tall;
                id = params.first + u32(c.y * n + c.x) * params.tries + k;
                now = vec4<f32>(tall, 0.5 + 0.5 * q, 0.5 + 0.5 * s, fibre);
                also = vec4<f32>(crack, max(1.0 - fr_smooth(0.0, 0.5 * slab, to_end), 0.85 * min(gone * 2.0, 1.0)), l / params.size, tint);
            }
        }
    }
    textureStore(out_next, p, now);
    textureStore(out_rest, p, also);
    textureStore(out_number, p, vec4<u32>(id, 0u, 0u, 0u));
}
