// aggregate, one pass per size of stone, the largest first: a stone goes where there is still room between those that lie there, and
// shrinks to fit. State: x = texels to the outline of the nearest stone (inside below 0), y = to the next one, z = how high its broken
// face stands here (texels over the binder), w = its radius, below 0 where it has fallen out.
// Mirror and full description: patina/tex/reference/aggregate.py.
// #include "lib/fractal.wgsl"

const AG_FAR: f32 = 1e4;

struct Stone { d: f32, at: vec2<f32>, r: f32, h: u32, cell: vec2<i32>, side: f32 }

// Outline and broken sides of stone h at q (texels from its middle): x = texels to the outline, y = how high its slanted sides reach.
fn ag_shape(h: u32, q0: vec2<f32>, r: f32) -> vec2<f32> {
    let turn = 6.2831853 * u01(hash2(h, 4u, 0u));
    let long = 1.0 + 0.42 * u01(hash2(h, 5u, 0u));
    let cs = cos(turn);
    let sn = sin(turn);
    let q = vec2<f32>((cs * q0.x + sn * q0.y) / long, (cs * q0.y - sn * q0.x) * long);
    let len = length(q);
    let ball = len - 0.86 * r;
    if (len > 1.5 * r) { return vec2<f32>(ball, -1.0); }
    let k = 5u + hash2(h, 6u, 0u) % 3u;
    var d = -AG_FAR;
    var side = AG_FAR;
    for (var m = 0u; m < k; m++) {
        let a = 6.2831853 * (f32(m) + 0.75 * u01(hash2(h, 10u + m, 0u))) / f32(k);
        let e = cos(a) * q.x + sin(a) * q.y - r * (0.66 + 0.34 * u01(hash2(h, 20u + m, 0u)));
        d = max(d, e);
        side = min(side, -e * 0.6 * exp(3.4 * u01(hash2(h, 30u + m, 0u))));
    }
    let dome = 1.15 * r * (1.0 - clamp(len / (0.86 * r), 0.0, 1.0));
    return vec2<f32>(ball + (d - ball) * params.angular, dome + (side - dome) * params.angular);
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let p = vec2<i32>(gid.xy);
    let uv = texel_uv(gid.xy, ctx.size);
    let W = f32(ctx.size.x);
    let size = vec2<f32>(ctx.size);
    let n = params.cells;
    let key = hash_seed(hash_seed(ctx.seed, params.seed), 100u + params.level);
    // no edge is ruled: space is bent at the size of the stone and below
    let f = clamp(n / 2, 2, 1024);
    let bend = params.radius * (0.25 + 0.6 * params.rough) * vec2<f32>(fr_noise(hash_seed(key, 1u), uv, f, 5, 0.55, W), fr_noise(hash_seed(key, 2u), uv, f, 5, 0.55, W));
    let P = uv * size + bend;
    let cell = size / f32(n);
    let ci = vec2<i32>(floor(P / cell));
    var one = Stone(AG_FAR, vec2<f32>(0.0), 0.0, 0u, vec2<i32>(0), 0.0);
    var next = AG_FAR;
    for (var gy = -1; gy <= 1; gy++) {
        for (var gx = -1; gx <= 1; gx++) {
            let c = ci + vec2<i32>(gx, gy);
            let w = vec2<i32>(wrap_coord(c.x, n), wrap_coord(c.y, n));
            let h = hash2(key, u32(w.x), u32(w.y));
            if (u01(hash2(h, 0u, 0u)) >= params.share) { continue; }
            let mid = (vec2<f32>(c) + 0.08 + 0.84 * vec2<f32>(u01(hash2(h, 1u, 0u)), u01(hash2(h, 2u, 0u)))) * cell;
            let room = bilinear_wrap_texel(state, mid - 0.5).x;
            let r = min(params.radius * (0.72 + 0.28 * u01(hash2(h, 3u, 0u))), 1.05 * room);
            if (r < 0.55 * params.radius) { continue; }
            let s = ag_shape(h, P - mid, r);
            if (s.x < one.d) {
                next = one.d;
                one = Stone(s.x, mid, r, h, w, s.y);
            } else { next = min(next, s.x); }
        }
    }
    let old = textureLoad(state, p, 0);
    if (one.d >= old.x) {
        textureStore(out_next, p, vec4<f32>(old.x, min(old.y, one.d), old.zw));
        textureStore(out_number, p, textureLoad(ident, p, 0));
        return;
    }
    let h = one.h;
    let there = vec2<i32>(floor(one.at));
    var stand = params.proud;
    if (params.has_expose == 1u) { stand = stand * clamp(load_wrapped(expose, there, vec2<i32>(ctx.size)).r, 0.0, 1.0); }
    // its top: one calm face that leans its own way, cut off by one or two steeper ones
    let q = (P - one.at) / one.r;
    let a = 6.2831853 * u01(hash2(h, 40u, 0u));
    let lie = stand * (0.10 + 0.75 * u01(hash2(h, 41u, 0u)));
    var z = lie + 0.55 * stand * u01(hash2(h, 42u, 0u)) * (cos(a) * q.x + sin(a) * q.y);
    for (var m = 0u; m < 2u; m++) {
        let b = 6.2831853 * u01(hash2(h, 43u + m, 0u));
        let steep = 0.5 + 1.3 * u01(hash2(h, 45u + m, 0u));
        z = min(z, lie + stand * steep * (0.05 + 0.7 * u01(hash2(h, 47u + m, 0u)) - cos(b) * q.x - sin(b) * q.y));
    }
    z = lie + (z - lie) * params.angular;
    z = min(z * one.r, one.side);
    z = z + 0.22 * params.rough * one.r * fr_noise(hash_seed(h, 3u), uv, clamp(i32(W / params.radius), 2, 1024), 5, 0.7, W);
    var out_r = one.r;
    if (params.has_gone == 1u) {
        let g = load_wrapped(gone, there, vec2<i32>(ctx.size)).r;
        if (g > 0.03 + 0.85 * u01(hash2(h, 50u, 0u))) { out_r = -one.r; }
    }
    textureStore(out_next, p, vec4<f32>(one.d, min(old.x, next), z, out_r));
    textureStore(out_number, p, vec4<u32>(params.first + u32(one.cell.y * n + one.cell.x), 0u, 0u, 0u));
}
