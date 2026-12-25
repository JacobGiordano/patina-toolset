// palette: a few colours laid over a surface, each where its own field is the highest. table: (head start, r, g, b) per colour.
// Mirror and full description: patina/tex/reference/palette.py.
// #include "lib/noise.wgsl"
// #include "lib/fractal.wgsl"

const TONE: f32 = 0.5;         // a grain is up to a quarter lighter or darker than its colour
const BEND: f32 = 0.35;        // how crooked the grains are, in grains
const UNEVEN: f32 = 1.1;       // how much the softness of the borders changes over the surface

// Fractal noise at the place uv, down to finest cells per tile. As noise_tilted, but at any point.
fn field(key: u32, octaves: u32, gain: f32, uv: vec2<f32>, finest: u32) -> f32 {
    var total = 0.0;
    var amp = 1.0;
    for (var o = 0u; o < octaves; o++) {
        let f = params.cells << o;
        let w = noise_octave_weight(o, f, finest, 2.236068);
        if (w <= 0.0) { break; }
        let sk = hash_seed(key, o);
        let q = uv * f32(f);
        let at = select(vec2<f32>(2.0 * q.x - q.y + f32(f), q.x + 2.0 * q.y), vec2<f32>(2.0 * q.x + q.y, 2.0 * q.y - q.x + f32(f)), o % 2u == 0u);
        total += amp * w * noise_perlin_tilted(sk, at + noise_lattice_offset(sk), f, o);
        amp *= gain;
    }
    return total;
}

// The grain the texel lies in: one jittered point per cell, n x n cells. Two numbers 0..1 and its centre (tile
// coordinates). Big grains reach further than small ones, which makes their borders round, and a noise bends them.
fn grain_draw(key: u32, uv: vec2<f32>, n: i32) -> vec4<f32> {
    let W = f32(ctx.size.x);
    let x = uv * f32(n) + BEND * vec2<f32>(fr_noise(hash_seed(key, 91u), uv, n * 2, 2, 0.5, W), fr_noise(hash_seed(key, 92u), uv, n * 2, 2, 0.5, W));
    let i = vec2<i32>(floor(x));
    let f = x - floor(x);
    var near = 1e9;
    var out = vec4<f32>(0.0);
    for (var gy = -2; gy <= 2; gy++) {
        for (var gx = -2; gx <= 2; gx++) {
            let h = hash2(key, u32(wrap_coord(i.x + gx, n)), u32(wrap_coord(i.y + gy, n)));
            let d = vec2<f32>(f32(gx) + u01(hash2(h, 0u, 0u)) - f.x, f32(gy) + u01(hash2(h, 1u, 0u)) - f.y);
            let reach = 0.55 + 0.9 * u01(hash2(h, 4u, 0u));
            let far = dot(d, d) / (reach * reach);
            if (far < near) {
                near = far;
                let c = (x + d) / f32(n);
                out = vec4<f32>(u01(hash2(h, 2u, 0u)), u01(hash2(h, 3u, 0u)), c - floor(c));
            }
        }
    }
    return out;
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let p = vec2<i32>(gid.xy);
    let n = arrayLength(&table);
    let s = hash_seed(ctx.seed, params.seed);
    var ident = 0u;
    var pieces = 0.0;
    if (params.has_id == 1u) {
        ident = textureLoad(id, p, 0).r;
        pieces = params.pieces;
    }
    let gain = params.gain;
    let norm = params.norm;
    var uv = (vec2<f32>(gid.xy) + 0.5) / vec2<f32>(ctx.size);
    var finest = ctx.size.x;
    var grain = vec4<f32>(0.0);
    if (params.single > 0.0) {
        grain = grain_draw(hash2(hash_seed(s, 51u), ident, 3u), uv, i32(params.grains));
        if (params.single >= 1.0) {          // one place, and so one colour, per grain
            uv = grain.zw;
            finest = params.grains;
        }
    }
    var score: array<f32, 16>;
    var best = -1e9;
    var pick = 0u;
    for (var k = 0u; k < n; k++) {
        let key = hash2(hash_seed(s, k), ident, 3u);
        let total = field(key, 13u, gain, uv, finest);
        let liking = 2.0 * (u01(hash2(key, 91u, 0u)) + u01(hash2(key, 92u, 0u)) + u01(hash2(key, 93u, 0u)) - 1.5);
        score[k] = table[k].x + sqrt(1.0 - pieces) * norm * total + sqrt(pieces) * liking;
        if (score[k] > best) {
            best = score[k];
            pick = k + 1u;
        }
    }
    let soft = (0.04 + 0.60 * params.blend) * exp(UNEVEN * sqrt(1.0 - pieces) * norm * field(hash2(hash_seed(s, 50u), ident, 3u), 4u, gain, uv, finest));
    var colour = vec3<f32>(0.0);
    var sum = 0.0;
    for (var k = 0u; k < n; k++) {
        score[k] = exp((score[k] - best) / soft);
        colour += score[k] * table[k].yzw;
        sum += score[k];
    }
    colour /= sum;
    if (params.single > 0.0) {
        let draw = sum * grain.x;
        var own = n - 1u;
        var upto = 0.0;
        var one = table[0u].yzw;
        for (var k = 0u; k + 1u < n; k++) {
            upto += score[k];
            if (upto > draw && own == n - 1u) { own = k; }
            one += (table[k + 1u].yzw - table[k].yzw) * clamp((draw - upto) / (0.05 * sum) + 0.5, 0.0, 1.0);      // not a hard step: a rounding error must not flip a grain
        }
        colour += params.single * params.speckle * (one * (1.0 + TONE * (grain.y - 0.5)) - colour);
        if (params.single * params.speckle >= 0.5) { pick = own + 1u; }
    }
    textureStore(out_color, p, vec4<f32>(colour, 1.0));
    textureStore(out_pick, p, vec4<u32>(pick, 0u, 0u, 0u));
}
