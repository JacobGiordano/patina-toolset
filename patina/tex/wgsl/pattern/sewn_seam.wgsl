// sewn_seam: cloth or leather sewn together along straight seams. Mirror and full description: patina/tex/reference/sewn_seam.py.
// Lengths in params arrive in texels.
// #include "lib/fractal.wgsl"

const CLOTH: f32 = 0.4;

fn bell(x: f32) -> f32 {
    return exp(-(x * x));
}

// A line of half width w at distance d: thinner than a texel it gets fainter, not wider.
fn line(d: f32, w: f32) -> f32 {
    let wide = max(w, 0.7);
    return w / wide * bell(d / wide);
}

// Noise along a line (s: 0..1 along it), L texels long.
fn along(key: u32, stream: u32, s: f32, f: i32, octaves: i32, gain: f32, L: f32) -> f32 {
    return fr_noise(hash_seed(key, stream), vec2<f32>(s, 0.37), max(f, 1), octaves, gain, L);
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let uv = texel_uv(gid.xy, ctx.size);
    let size = vec2<f32>(ctx.size);
    let down = params.direction == 1u;
    let s = select(uv.x, uv.y, down);
    let L = select(size.x, size.y, down);
    let A = select(size.y, size.x, down);
    let m = params.count;
    let rough = params.rough;
    let q = (select(uv.y, uv.x, down) - params.at) * f32(m);
    let k = floor(q + 0.5);
    let d0 = (q - k) / f32(m) * A;
    let num = wrap_coord(i32(k), m);
    let key = hash2(hash_seed(ctx.seed, params.seed), u32(num), 1u);
    let hw0 = 0.5 * params.width;
    let tr = 0.5 * params.thread;
    let d = d0 - rough * hw0 * 0.9 * along(key, 1u, s, 3, 5, 0.5, L);
    let hw = hw0 * (1.0 + rough * 0.35 * along(key, 2u, s, 5, 4, 0.6, L));
    let side = abs(d);
    let fray = rough * 0.10 * hw0 * along(key, 3u, s, i32(1.5 * L / hw0), 5, 0.6, L);              // no edge is a ruled line
    let soft = max(0.10 * hw0, 1.0);
    let away = 0.5 * A / f32(m);
    let window = fr_smooth(away, 0.8 * away, abs(d0));
    let cut = hw + fray;
    let fine = 0.12 * hw;
    var band = 0.0;
    var crease = 0.0;
    var z = CLOTH;
    if (params.kind == 0u) {                                                                 // lap
        band = (0.7 * fr_smooth(-1.4 * hw, -0.8 * hw, d) + 0.3 * fr_smooth(-0.2 * hw, 0.02 * hw, d + fray)) * fr_smooth(cut + soft, cut - soft, d);
        crease = line(d - cut, fine);
        z += 0.36 * band;
    } else if (params.kind == 1u) {                                                          // felled
        band = fr_smooth(-cut - 2.0 * soft, -cut + soft, d) * fr_smooth(cut + soft, cut - soft, d);
        crease = max(line(d - cut, fine), 0.6 * line(d + cut, fine));
        z += 0.3 * band;
    } else if (params.kind == 2u) {                                                          // piping: the cloth dives down beside the cord
        band = sqrt(clamp(1.0 - d * d / (hw * hw), 0.0, 1.0));
        crease = line(side - hw, 0.18 * hw);
        z += 0.45 * band - 0.25 * bell((side - hw) / (0.45 * hw)) * (1.0 - band);
    } else {                                                                                 // butt
        crease = line(d - fray, fine);
        z -= 0.35 * bell(d / (0.45 * hw));
    }
    // the thread gathers the cloth
    let n = max(i32(round(L / params.stitch)), 1);
    if (params.rows > 0) {
        let lie = along(key, 4u, s, max(n / 7, 1), 3, 0.6, L) + 0.6 * along(key, 5u, s, max(n / 3, 1), 2, 0.5, L) * bell(d / (1.3 * hw));
        z += 1.1 * params.pucker * lie * exp(-max(side - 0.6 * hw, 0.0) / (1.4 * hw)) * window;
    }
    var thread = 0.0;
    var holes = 0.0;
    var top = 0.0;
    var pull = 0.0;
    let thick = max(tr, 0.6);
    let faint = min(tr / 0.6, 1.0);
    let shown = clamp(tr / 1.5 - 1.0, 0.0, 1.0);                                              // plies and fibres of threads wide enough
    let tufts = max(i32(round(1.6 * params.stitch / params.thread)), 1);
    for (var j = 0; j < params.rows; j++) {
        var place = (f32(j) - 0.5 * f32(params.rows - 1)) * 1.3 / f32(max(params.rows - 1, 1));
        if (params.kind == 2u) { place = select(-1.5, 1.5, (j & 1) == 0) * (1.0 + 0.45 * f32(j / 2)); }
        let rk = hash2(key, u32(j), 2u);
        let x = d - place * hw - rough * 0.14 * hw0 * along(rk, 6u, s, 8, 4, 0.5, L);
        let t = s * f32(n) + u01(rk);
        let i = floor(t);
        let f = t - i;
        let hk = hash2(rk, u32(wrap_coord(i32(i), n)), 3u);
        let r = vec3<f32>(u01(hash2(hk, 1u, 0u)), u01(hash2(hk, 2u, 0u)), u01(hash2(hk, 3u, 0u)));
        let reach = 0.43 - rough * 0.07 * r.x;                                                // half the stitch, of the step
        let a = (f - 0.5 - rough * 0.06 * (r.y - 0.5)) / reach;
        let lean = 0.16 + rough * 0.30 * (r.z - 0.5);
        // it narrows where it dives into the cloth; loose fibres blur its outline
        let slim = 0.62 + 0.38 * fr_smooth(1.0, 0.5, abs(a));
        let wool = shown * fr_perlin(hash2(rk, 8u, 0u), vec2<f32>(t * f32(tufts), 0.7 * x / thick), vec2<i32>(n * tufts, 64));
        let b = (x - lean * (f - 0.5) * params.stitch) / (thick * slim) * (1.0 + 0.45 * wool);
        let mid = (i + 0.5 - u01(rk)) / f32(n);
        let gone = 1.4 * params.worn * clamp(0.5 + 2.2 * along(rk, 7u, mid - floor(mid), 9, 3, 0.6, L), 0.0, 1.0);
        let there = select(1.0, 0.0, u01(hash2(hk, 4u, 0u)) < gone);                          // torn out: the holes stay
        let body = sqrt(clamp(1.0 - b * b, 0.0, 1.0)) * faint * fr_smooth(1.0, 0.80, abs(a)) * there;
        // two plies, laid round each other
        let turn = f * params.stitch / (1.9 * params.thread) + 0.32 * asin(clamp(b, -1.0, 1.0)) + r.x;
        let e = 2.0 * (turn - floor(turn)) - 1.0;
        let strand = fr_perlin(hash2(hk, 5u, 0u), vec2<f32>(5.0 * turn, 0.35 * f * params.stitch / thick), vec2<i32>(4096, 64));
        let ply = 1.0 - shown * (0.42 * (1.0 - sqrt(max(1.0 - e * e, 0.0))) + 0.35 * max(-strand, 0.0));
        let hole = bell(min(f, 1.0 - f) * params.stitch / (0.9 * thick)) * bell(x / (0.9 * thick)) * faint;
        thread = max(thread, fr_smooth(0.0, 0.5, body));
        top = max(top, body * ply * (1.0 - 0.75 * a * a * abs(a)));
        holes = max(holes, hole);
        pull = max(pull, bell(x / (1.6 * tr + 0.16 * hw)) * (0.45 + 0.55 * there * (1.0 - 0.7 * abs(2.0 * f - 1.0))));
    }
    z = z - 0.16 * (0.3 + 0.7 * params.pucker) * pull - 0.12 * holes * (1.0 - thread) + 0.25 * top;
    let beyond = select(0, 1, d > select(0.0, cut, params.kind < 2u));
    let p = vec2<i32>(gid.xy);
    textureStore(out_height, p, gray4(clamp(z, 0.0, 1.0)));
    textureStore(out_thread, p, gray4(thread));
    textureStore(out_band, p, gray4(clamp(band, 0.0, 1.0)));
    textureStore(out_line, p, gray4(clamp(max(crease, holes) * (1.0 - thread), 0.0, 1.0)));
    textureStore(out_id, p, vec4<u32>(u32(1 + wrap_coord(num + beyond, m)), 0u, 0u, 0u));
}
