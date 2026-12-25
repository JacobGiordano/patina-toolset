// colonies, split mode (cover, porosity, cushions): once the outline level t0 is known (from
// params, or the 1 x 1 level of the cover passes), H = A - t0 B and Hs = As - t0 B, the radial
// position (1 - F) / ((1 - t0) B), porosity's granules and the cushion's height tone.
// Cover with porosity runs it twice: stage 1 writes only the grain field S (to h) for the first
// level; the cover level is then measured again counting kept grains only, and the final run
// reads S back (has_gran).
// Mirror: colonies_apply() in patina/tex/reference/colonies.py.
// #include "lib/grain.wgsl"

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let p = vec2<i32>(gid.xy);
    var t0 = params.t0;
    if (params.has_level == 1u) {
        t0 = textureLoad(level, vec2<i32>(0, 0), 0).r;
    }
    let ab = textureLoad(aux, p, 0);
    let B = ab.x;
    let best = ab.y;
    let F = ab.z;
    var H = textureLoad(a, p, 0).r - t0 * B;
    let Hs = textureLoad(a_s, p, 0).r - t0 * B;
    let radial = clamp((1.0 - F) / max((1.0 - t0) * B, 1e-6), 0.0, 1.0);
    let inter = textureLoad(interior, p, 0).r;
    if (params.has_gran == 1u) {
        // cover with porosity: the grains of the first level estimate (stage 1 of this pass)
        H = min(H, textureLoad(gran, p, 0).r);
    } else if (params.porosity > 0.0) {
        // the interior's worley cells become granules that open towards the outline
        let W = ctx.size.x;
        let n_tex = min(W, ctx.size.y);
        let ng = u32(params.ng);
        let wgt = clamp(0.5 * (f32(n_tex) / f32(ng)) - 1.0, 0.0, 1.0);
        let u = (f32(gid.x) + 0.5) / f32(W);
        let v = (f32(gid.y) + 0.5) / f32(ctx.size.y);
        let si = hash_seed(params.seed_hash, 0x1A7u);
        let o = noise_lattice_offset(si);
        var c = vec2<f32>(u * f32(ng) + o.x, v * f32(ng) + o.y);
        if (params.rough > 0.0) {
            c = c + gr_bend(si, vec2<f32>(u, v), i32(ng), 2.0 * params.rough, f32(n_tex));   // the interior's crooked grains
        }
        let r = noise_worley_at(si, c, i32(ng), 0.9, 0u);
        let g = params.porosity * (0.25 + 0.75 * radial);
        var rg = 0.75 - 0.45 * g;
        if (params.rough > 0.0) {
            rg = rg * (1.0 + min(params.rough, 0.5) * (fract(r.z * 61.0) - 0.5) * 1.2);       // big and small ones
        }
        var S = -0.5;
        if (r.z >= g) {
            S = rg - r.x;
        }
        // grains under 4 texels fade to their mean: inside where over half the area is kept
        let E = (1.0 - g) * min(1.0, 3.1415927 * rg * rg);
        S = wgt * S + (1.0 - wgt) * (E - 0.5);
        if (params.stage == 1u) {
            H = S;                         // stage 1: only the grain field, for the second level
        } else {
            H = min(H, S);
        }
    }
    var tone = inter;
    if (params.form == 2u) {
        let own = clamp((1.0 - best) / max((1.0 - t0) * B, 1e-6), 0.0, 1.0);   // each colony's own
        let dome = sqrt(max(1.0 - own * own, 0.0));
        let shape = dome * (0.35 + 0.65 * inter);
        tone = (shape - 0.6) / 0.4;          // patch_edge's tone is 0.6 + 0.4 x
    }
    textureStore(out_h, p, gray4(H));
    textureStore(out_h_s, p, gray4(Hs));
    textureStore(out_radial, p, gray4(radial));
    textureStore(out_tone, p, gray4(tone));
}
