// patch_edge (colonies and seep, last pass): an anti-aliased hard mask, a rim and a height
// from a signed field H (0 on the outline, positive inside) and its smooth twin Hs (without the
// fine edge octaves). Central differences give the slope g in texels; the mask edge is one
// texel wide at every size, D = Hs / g(Hs) is the distance inside in texels.
// feather (share of the colony radius, colonies only; 0 = off, seep passes 0) thins the mask there.
// Mirror: patch_edge() in patina/tex/reference/colonies.py.

fn pe_slope(t: texture_2d<f32>, p: vec2<i32>, n: vec2<i32>) -> f32 {
    let gx = (load_wrapped(t, p + vec2<i32>(1, 0), n).r - load_wrapped(t, p + vec2<i32>(-1, 0), n).r) * 0.5;
    let gy = (load_wrapped(t, p + vec2<i32>(0, 1), n).r - load_wrapped(t, p + vec2<i32>(0, -1), n).r) * 0.5;
    return max(sqrt(gx * gx + gy * gy), 1e-6);
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let n = vec2<i32>(ctx.size);
    let p = vec2<i32>(gid.xy);
    let h = textureLoad(field, p, 0).r;
    let mask = clamp(0.5 + h / pe_slope(field, p, n), 0.0, 1.0);
    let D = max(textureLoad(field_s, p, 0).r, 0.0) / pe_slope(field_s, p, n);
    let r = clamp(D / max(params.rim, 1e-3), 0.0, 1.0);
    let q = 1.0 - r;
    var tone = 1.0;
    if (params.has_interior == 1u) {
        tone = 0.6 + 0.4 * textureLoad(interior, p, 0).r;
    }
    let sm = r * r * (3.0 - 2.0 * r);
    var mk = mask;
    if (params.feather > 0.0) {
        // colonies(feather=): a powdery margin inside the outline, over the outer `feather` share of
        // each colony's radius (t = (1 - radial) / feather: 0 at the outline, 1 at the margin's inner
        // end). The interior's grains (g) lead or lag the ramp by up to 0.4 at the outline (none at the
        // inner end), so bright grains reach out to the edge and dark gaps reach in.
        var g = 0.5;
        if (params.has_interior == 1u) {
            g = textureLoad(interior, p, 0).r;
        }
        let t = clamp((1.0 - textureLoad(radial, p, 0).r) / params.feather, 0.0, 1.0);
        let k = clamp(t + 0.8 * (g - 0.5) * (1.0 - t), 0.0, 1.0);
        mk = mask * (k * k * (3.0 - 2.0 * k));
    }
    textureStore(out_mask, p, gray4(mk));
    textureStore(out_rim, p, gray4(mask * (q * q)));
    textureStore(out_height, p, gray4(mask * sm * tone));
}
