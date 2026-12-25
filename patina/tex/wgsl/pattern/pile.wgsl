// pile: carpet, plush, towel, fleece, artificial turf, strand by strand. Mirror and full description: patina/tex/reference/pile.py.
// Positions in cells, one tuft each. The highest strand over a texel is the one that is seen; loose fibres mix with the next ones.
// #include "lib/fractal.wgsl"

fn rnd(key: u32, n: u32) -> f32 {
    return u01(hash2(key, n, 0u));
}

// Two at once, for the many strands.
fn pair(key: u32, n: u32) -> vec2<f32> {
    let h = hash2(key, n, 0u);
    return vec2<f32>(f32(h & 0xffffu), f32(h >> 16u)) / 65536.0;
}

// Short fibres side by side: x counts the fibres, y runs along them, each starts and ends at its own place. -0.5..0.5
fn thread(key: u32, x: f32, y: f32, n: u32) -> f32 {
    let i = floor(x);
    var v = 0.0;
    for (var o = 0; o < 2; o++) {
        let k = hash2(key, u32(i32(i) + 4096 + o), n);
        let at = y + 4096.0 + u01(k);
        let j = floor(at);
        let a = u01(hash2(k, u32(j), 1u));
        let b = u01(hash2(k, u32(j) + 1u, 1u));
        let w = fr_smooth(0.0, 1.0, x - i);
        v += (a + (b - a) * fr_smooth(0.0, 1.0, at - j)) * select(1.0 - w, w, o == 1);
    }
    return v - 0.5;
}

// Where the pile stands up in clumps (high) and parts (low); k clumps per tile, drawn out along the way the tufts lie.
fn clumps(s: u32, at: vec2<f32>, k: vec2<i32>, way: vec2<f32>) -> f32 {
    var v = 0.0;
    for (var o = -2; o <= 2; o++) {
        let q = at + 0.45 * f32(o) * way;
        v += 0.35 * (fr_perlin(s, q, k) + 0.4 * fr_perlin(hash_seed(s, 1u), q * 2.0, k * 2));
    }
    return v;
}

// How high a strand stands along its way: a cut one goes up to its tip, a loop comes down again.
fn rise(s: f32, loops: bool) -> f32 {
    return select(0.5 + 0.5 * pow(s, 0.8), 0.5 + 0.5 * sin(3.1415927 * s), loops);
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let uv = texel_uv(gid.xy, ctx.size);
    let W = f32(ctx.size.x);
    let n = vec2<i32>(params.count, max(i32(floor(f32(params.count) * f32(ctx.size.y) / W + 0.5)), 1));
    let N = vec2<f32>(n);
    let loops = params.kind == 1u;
    let seed = hash_seed(ctx.seed, params.seed);
    let c = uv * N + 0.2 * params.splay * vec2<f32>(fr_noise(hash_seed(seed, 901u), uv, 2 * n.x, 3, 0.45, W), fr_noise(hash_seed(seed, 902u), uv, 2 * n.x, 3, 0.45, W));
    let heading = params.angle * 0.017453293;
    let way = vec2<f32>(cos(heading), -sin(heading));
    let k = max(vec2<i32>(floor(N / 10.0 + 0.5)), vec2<i32>(1, 1));
    let skey = hash_seed(seed, 903u);
    let home = vec2<i32>(floor(c));
    let texel = min(N.x / W, 0.5);
    let count = f32(params.fibres);
    let hard = mix(60.0, 11.0, params.splay);                                                      // loose fibres mix with the next ones:
    let felt = mix(60.0, 7.0, params.splay);                                                       // in height more than in colour
    var best = -9.0;
    var weight = 0.0;
    var mass = 0.0;
    var high = 0.0;
    var tone = 0.0;
    var id = 0u;
    for (var dj = -2; dj <= 2; dj++) {
        for (var di = -2; di <= 2; di++) {
            let i = home.x + di;
            let j = home.y + dj;
            let wi = wrap_coord(i, n.x);
            let wj = wrap_coord(j, n.y);
            let key = hash2(seed, u32(wi), u32(wj));
            let root = vec2<f32>(f32(i), f32(j)) + 0.5 + 0.8 * vec2<f32>(rnd(key, 1u) - 0.5, rnd(key, 2u) - 0.5);
            let at = root / N * vec2<f32>(k);
            let f = clumps(skey, at, k, way);
            let slope = vec2<f32>(clumps(skey, at + vec2<f32>(0.1, 0.0), k, way) - f, clumps(skey, at + vec2<f32>(0.0, 0.1), k, way) - f) * 10.0;
            let turn = heading + 6.2831853 * params.stray * (rnd(key, 3u) - 0.5);
            let reach = select(1.1 * params.lean * (0.6 + 0.8 * rnd(key, 4u)), 0.9, loops);
            var L = reach * vec2<f32>(cos(turn), -sin(turn)) + 0.5 * params.clump * slope;
            L = L * min(1.0, 1.05 / max(length(L), 1e-6));
            let q = c - root + select(vec2<f32>(0.0), 0.5 * L, loops);
            let R = select(0.6, 0.34, loops) * (1.0 + 0.3 * params.uneven * (rnd(key, 5u) - 0.5));
            let s = clamp(dot(q, L) / max(dot(L, L), 1e-6), 0.0, 1.0);
            let d = length(q - L * s) / R;
            if (d >= 2.0) { continue; }
            let tall = 1.0 - 0.4 * params.uneven * rnd(key, 6u) + 0.6 * params.clump * f;
            let shade = 0.35 * params.uneven * (rnd(key, 8u) - 0.5);
            let me = u32(wj * n.x + wi) + 1u;
            // the dense inside of the tuft: what is seen between its strands
            let flank = q - L * s;
            let deep = fr_smooth(0.7, 2.0, 0.08 * R / texel) * thread(key, 12.0 * (flank.x * way.y - flank.y * way.x) / R + 32.0, 3.0 * s, 9u);
            let inside = tall * rise(s, loops) + 0.3 * (1.0 - d * d) - 0.3 + 0.08 * deep;
            let base = exp(hard * (inside - 1.2));
            weight += base;
            let under = exp(felt * (inside - 1.2));
            mass += under;
            high += under * inside;
            tone += base * (0.12 + 0.2 * s + 0.5 * deep + shade);
            if (inside > best) { best = inside; id = me; }
            for (var e = 0u; e < u32(params.fibres); e++) {
                let kf = hash2(key, 64u + e, 5u);
                let u0 = pair(kf, 1u);
                let u1 = pair(kf, 2u);
                let u2 = pair(kf, 3u);
                let u3 = pair(kf, 4u);
                let a = 6.2831853 * u0.x;
                let r = sqrt(u0.y);
                let o = 0.45 * r * R * vec2<f32>(cos(a), sin(a));
                let b = a + 2.5 * params.twist;
                let tip = r * R * (0.75 + 0.5 * params.splay * u1.x) * vec2<f32>(cos(b), sin(b));
                let D = select(L * (0.75 + 0.4 * u1.y) + tip - o, L, loops);
                let v = q - select(o, vec2<f32>(0.0), loops);
                let long = max(length(D), 1e-3);
                let dir = D / long;
                let t = clamp(dot(v, dir) / long, 0.0, 1.0);
                // a loop is spun yarn, its strands wind round it; a cut strand bends its own way and is crimped
                let wind = a + 9.0 * params.twist * t;
                let bow = select(params.splay * (1.6 * long * (u2.x - 0.5) * t * (1.0 - t) + 0.05 * sin(6.2831853 * (1.5 * long * t + u2.y))), 0.7 * r * R * cos(wind), loops);
                let off = v - D * t - bow * vec2<f32>(-dir.y, dir.x);
                let thick = 0.8 * R / sqrt(count) * select((1.0 - 0.5 * t * t * t) * (1.0 - 0.3 * min(long, 1.0)), 1.0, loops);
                let w = max(thick, 0.6 * texel);                                                   // drawn a texel wide at least, but no higher
                let x = length(off) / w;
                let edge = 0.15 + 0.35 * params.splay + 0.5 * texel / w;
                let cover = fr_smooth(1.0 + edge, 1.0 - edge, x);
                if (cover <= 0.0) { continue; }
                let across = dot(off, vec2<f32>(-dir.y, dir.x)) / w;
                let hair = fr_smooth(0.7, 2.0, 0.7 * w / texel) * thread(kf, 1.5 * across + 8.0, 3.0 * long * t, 7u);
                let round = sqrt(max(1.0 - x * x, 0.0));
                let lift = select(0.3 * (1.0 - r * r) - 0.1 * u3.x, 0.7 * r * R * sin(wind), loops);
                let z = tall * rise(t, loops) + lift + (1.0 - 0.7 * params.splay) * thick * round + 0.3 * thick * hair;
                let part = cover * exp(hard * (z - 1.2));
                weight += part;
                let body = cover * exp(felt * (z - 1.2));
                mass += body;
                high += body * z;
                tone += part * (0.25 + 0.35 * t + 0.5 * (u3.y - 0.5) + 0.15 * round + 0.6 * hair + shade);
                if (cover > 0.5 && z > best) { best = z; id = me; }
            }
        }
    }
    let h = high / max(mass, 1e-30) / 1.6;
    let p = vec2<i32>(gid.xy);
    textureStore(out_height, p, gray4(clamp(h, 0.0, 1.0)));
    textureStore(out_id, p, vec4<u32>(id, 0u, 0u, 0u));
    textureStore(out_tone, p, gray4(clamp(tone / max(weight, 1e-30), 0.0, 1.0)));
    textureStore(out_gap, p, gray4(fr_smooth(0.62, 0.3, h)));
}
