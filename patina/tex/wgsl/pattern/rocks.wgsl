// rocks: broken stones of every size, lying as they fell. The stones were placed on the host (table: one row (cells per side,
// first cell, layer radius, first id) per layer, then one row per cell: radius (0 = no stone), how high it rests on others, its lean).
// Mirror and full description: patina/tex/reference/rocks.py. Lengths in tile widths.
// #include "lib/fractal.wgsl"

const TAU: f32 = 6.2831853;
const REACH2: f32 = 3.0625;
// how far a stone is from a cut solid: space bent at its own size, frayed below it, edges broken away, faces curved, edges chipped
const BEND: f32 = 0.30;
const FRAY: f32 = 0.05;
const BREAK: f32 = 0.025;
const CURVE: f32 = 0.20;
const CHIP: f32 = 0.10;
const HACKLE: f32 = 0.75;     // the small crests of split stone
const TALL: f32 = -0.38;       // small stones are taller for their size

fn draw(h: u32, c: u32) -> f32 {
    return u01(hash2(h, c, 0u));
}

fn smin(a: f32, b: f32, k: f32) -> f32 {
    let h = max(k - abs(a - b), 0.0) / k;
    return min(a, b) - h * h * k * 0.25;
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let p = vec2<i32>(gid.xy);
    let uv = texel_uv(gid.xy, ctx.size);
    let W = f32(ctx.size.x);
    let s = hash_seed(ctx.seed, params.seed);
    let size = params.size / W;
    let smallest = min(params.smallest, params.size) / W;
    let chunky = 0.15 + 0.60 * params.chunky;
    let rough = 0.30 * params.rough;
    let blunt = 0.03 + 0.6 * params.rounding;
    let worn = fr_smooth(0.0, 0.8, params.rounding);          // slanting all round, and no lower for it
    let kg = hash_seed(s, 900u);
    let grit = i32(floor(0.5 / smallest + 0.5));
    var best = size * 0.07 * fr_noise(kg, uv, 3, 6, 0.5, W) + smallest * 0.5 + smallest * 1.1 * fr_noise(hash_seed(s, 902u), uv, grit, 6, 0.65, W);
    var ident = 0u;
    var facet = 0u;
    var radius = 0.0;
    var local = vec2<f32>(0.5);
    for (var k = 0u; k < params.layers; k++) {
        let head = table[k];
        let n = i32(head.x);
        let nf = head.x;
        let ks = hash_seed(s, 10u + k);
        // nothing is ruled: the space bends at the size of the stones and frays below it; edges are sharp here, broken there
        let bend = vec2<f32>(fr_noise(hash_seed(ks, 80u), uv, n * 2, 2, 0.5, W), fr_noise(hash_seed(ks, 81u), uv, n * 2, 2, 0.5, W));
        let fray = vec2<f32>(fr_noise(hash_seed(ks, 82u), uv, n * 6, 5, 0.6, W), fr_noise(hash_seed(ks, 83u), uv, n * 6, 5, 0.6, W));
        let at = uv + head.z * (BEND * bend + FRAY * params.rough * fray);
        let melt = blunt + BREAK * fr_smooth(-0.08, 0.22, fr_noise(hash_seed(ks, 84u), uv, n * 3, 3, 0.5, W));
        let cell = vec2<i32>(floor(at * nf));
        for (var gy = -1; gy <= 1; gy++) {
            for (var gx = -1; gx <= 1; gx++) {
                let c = vec2<i32>(wrap_coord(cell.x + gx, n), wrap_coord(cell.y + gy, n));
                let i = u32(head.y) + u32(c.y * n + c.x);
                let stone = table[params.layers + i];
                let r = stone.x;
                if (r <= 0.0) { continue; }
                let h = hash2(ks, u32(c.x), u32(c.y));
                let centre = (vec2<f32>(c) + vec2<f32>(draw(h, 0u), draw(h, 1u))) / nf;
                var d = at - centre;
                let turns = floor(d + 0.5);
                d = (d - turns) / r;
                if (dot(d, d) >= REACH2) { continue; }
                if (params.has_density == 1u) {
                    let there = min(vec2<i32>(stamp_home(centre * vec2<f32>(ctx.size), turns, vec2<f32>(ctx.size))), vec2<i32>(ctx.size) - 1);
                    if (draw(h, 9u) >= textureLoad(density, there, 0).r) { continue; }
                }
                let a = TAU * draw(h, 4u);
                let el = sqrt(1.0 + 1.3 * draw(h, 5u) * draw(h, 5u));
                let q = vec2<f32>((d.x * cos(a) + d.y * sin(a)) / el, (d.y * cos(a) - d.x * sin(a)) * el);
                var sides = 0.0;                                // broken off steeply, a few of them slanting
                var face = 0u;
                var lowest = 1e9;
                for (var j = 0u; j < 7u; j++) {
                    let th = TAU / 7.0 * (f32(j) + 0.85 * (draw(h, 20u + j) - 0.5));
                    let o = draw(h, 40u + j);
                    let steep = mix(select(4.0 + 10.0 * o, 0.7 + 4.0 * o, o < 0.15), 1.4 + 0.8 * o, worn);
                    let t = q.y * cos(th) - q.x * sin(th);       // faces bulge or are hollow
                    let z = steep * (0.92 + 0.16 * worn + 0.26 * draw(h, 30u + j) - q.x * cos(th) - q.y * sin(th) - (CURVE * draw(h, 90u + j) - 0.3 * CURVE) * t * t) - 0.04;
                    if (j == 0u) { sides = z; } else { sides = smin(sides, z, melt); }
                    if (z < lowest) { lowest = z; face = j; }
                }
                let low = size * 0.07 * fr_noise(kg, centre, 3, 6, 0.5, W) + chunky * 1.45 * stone.y;
                if (low + r * (sides + 0.85 * rough) <= best) { continue; }
                let rel = r / size;
                let tilt = (0.45 - 0.12 * rel) * draw(h, 80u);
                let ta = TAU * draw(h, 81u);
                let slope = tilt * vec2<f32>(cos(ta), sin(ta)) + 0.5 * vec2<f32>(stone.z * cos(a) + stone.w * sin(a), stone.w * cos(a) - stone.z * sin(a));
                let lift = 0.20 * (0.55 + 0.9 * draw(h, 6u)) + 0.78 * sqrt(dot(slope, slope)) + 0.45 * worn;
                let lean = dot(q, slope);
                let turn = draw(h, 82u);
                let tall = chunky * 1.45 * pow(rel, TALL);
                var top = 0.0;
                for (var j = 0u; j < 5u; j++) {                    // a calm face, and steeper ones that cut it off
                    let th = TAU * (turn + (f32(j) + 0.8 * (draw(h, 50u + j) - 0.5)) / 5.0);
                    let o = draw(h, 60u + j);
                    let m = select(0.22 + 0.80 * o * o, 0.04 + 0.14 * o, j == 0u);
                    let ridge = select(0.04 + 0.56 * draw(h, 110u + j), 0.0, j == 0u);
                    let z = lift + m * ridge - lean - m * (q.x * cos(th) + q.y * sin(th)) - (1.4 * CURVE * draw(h, 100u + j) - 0.45 * CURVE) * dot(q, q);
                    if (j == 0u) { top = z; } else { top = smin(top, z, melt); }
                    if (z * tall < lowest) { lowest = z * tall; face = 7u + j; }
                }
                top = top * tall;
                var z = smin(sides, top, melt);
                let arris = max(1.0 - abs(sides - top) / 0.4, 0.0);
                if (low + r * (z + 0.85 * rough) <= best) { continue; }
                // its own surface: grain at every size and shallow layered breaks
                let num = u32(head.w) + 1u + u32(c.y * n + c.x);
                let key = hash_seed(hash_seed(s, 5u), num);
                let n1 = fr_noise(key, uv, n, 10, 0.55, W);
                let n2 = fr_noise(hash_seed(key, 1u), uv, n * 2, 7, 0.55, W);
                let n3 = fr_noise(hash_seed(key, 2u), uv, n * 4, 8, 0.62, W);
                z = low + r * (z + rough * (n1 - 0.17 * fr_smooth(0.0, 0.10, n2 - 0.05) - 0.17 * fr_smooth(0.0, 0.08, n1 - 0.08) - CHIP * arris * fr_smooth(-0.02, 0.10, n2)
                    + HACKLE * (0.25 + 0.75 * draw(h, 83u)) * (0.10 - abs(n3))));
                if (z > best) {
                    best = z;
                    ident = num;
                    facet = num * 16u + face;
                    radius = r;
                    local = 0.5 + 0.3 * q;
                }
            }
        }
    }
    let there = ident > 0u;
    let rel = clamp(1.0 - log(size / max(radius, 1e-9)) / max(log(size / smallest), 1e-3), 0.0, 1.0);
    textureStore(out_height, p, gray4(clamp(0.25 + best / size, 0.0, 1.0)));
    textureStore(out_id, p, vec4<u32>(ident, 0u, 0u, 0u));
    textureStore(out_face, p, vec4<u32>(facet, 0u, 0u, 0u));
    textureStore(out_ground, p, gray4(select(1.0, 0.0, there)));
    textureStore(out_large, p, gray4(select(0.0, rel, there)));
    textureStore(out_uv, p, vec4<f32>(clamp(local, vec2<f32>(0.0), vec2<f32>(1.0)), 0.0, 0.0));
}
