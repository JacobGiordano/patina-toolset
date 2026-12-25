// atlas_smear: smear on the atlas (filter/smear.wgsl): the tail stops at the island's edge (a
// sample with no tap on the centre's island ends it). Mirror: atlas_smear in
// patina/tex/reference/atlas.py.
// #include "lib/atlas.wgsl"

fn smear_weight(s: f32) -> f32 {
    if (params.falloff == 0.0) {
        return 1.0;
    }
    let b = 1.0 - s;
    if (b <= 0.0) {
        return 0.0;
    }
    return pow(b, params.falloff);
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let n = vec2<i32>(ctx.size);
    let p = vec2<i32>(gid.xy);
    let own = textureLoad(island_id, p, 0).r;
    var acc = fetch_x(p);
    if (own == 0u) {
        store_out(p, acc);
        return;
    }
    let steps = clamp(i32(ceil(params.length)), 1, 256);
    let a = params.angle * 0.017453292;
    let d = vec2<f32>(cos(a), sin(a));
    if (params.has_length_by == 1u && params.length_at == 1u) {
        // length read at the mark (filter/smear.wgsl): each tail fades to 0 at its own length
        let st = params.length / f32(steps);
        var ws_ = 1.0;
        for (var k = 1; k <= steps; k++) {
            let t = f32(k) * st;
            let o = d * (-t);
            let wt = atlas_taps(island_id, p, o, n, own);
            let ws = atlas_wsum(wt);
            if (ws <= 0.0) { break; }
            let lm = params.length * clamp(atlas_tap_sum(length_by, p, o, wt).r * (1.0 / ws), 0.0, 1.0);
            var w = 0.0;
            if (t < lm) {
                w = smear_weight(t / lm);
            }
            let v = atlas_tap_sum(x, p, o, wt) * (1.0 / ws);
            if (params.mode == 0u) {
                acc = max(acc, v * w);
            } else {
                acc = acc + v * w;
                ws_ = ws_ + w;
            }
        }
        if (params.mode == 1u) {
            acc = acc / ws_;
        }
        store_out(p, acc);
        return;
    }
    var L = params.length;
    if (params.has_length_by == 1u) {
        L = L * clamp(textureLoad(length_by, p, 0).r, 0.0, 1.0);
    }
    let stp = L / f32(steps);
    var wsum = 1.0;
    for (var k = 1; k <= steps; k++) {
        let s = f32(k) / f32(steps);
        let w = smear_weight(s);
        let o = d * (-(f32(k) * stp));
        let wt = atlas_taps(island_id, p, o, n, own);
        let ws = atlas_wsum(wt);
        if (ws <= 0.0) { break; }
        let v = atlas_tap_sum(x, p, o, wt) * (1.0 / ws);
        if (params.mode == 0u) {
            acc = max(acc, v * w);
        } else {
            acc = acc + v * w;
            wsum = wsum + w;
        }
    }
    if (params.mode == 1u) {
        acc = acc / wsum;
    }
    store_out(p, acc);
}
