// scratches3d: hairline scratches and scuff bundles on a mesh, from its position (metres) and
// world normal. Cubes of edge params.cell hold a few strokes each; a texel looks at the 27 cubes
// around it, keeps the strokes whose centre lies within about half a cube of its tangent plane, and
// measures its offset from them in that plane. Nothing depends on the UV layout, so the pattern
// runs across UV cuts. Mirror and the full description: patina/tex/reference/scratches3d.py.

fn s3_r(h: u32, k: u32) -> f32 {
    return u01(lowbias32(h ^ k));
}

fn s3_smooth(a: f32, b: f32, x: f32) -> f32 {
    let t = clamp((x - a) / (b - a), 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

// One hairline at local offsets (px along, py across), metres.
fn s3_hairline(px: f32, py: f32, hl: f32, hw: f32, depth: f32, hb: u32) -> f32 {
    let t = px / hl;
    if (!(t >= -1.0 && t <= 1.0)) {
        return 0.0;
    }
    // flat in the middle, fading over the last fifth or so: 1 - t^4 (taper: 1 - u^4 from the start)
    let tt = t * t;
    let es = 1.0 - tt * tt;
    let u = (t + 1.0) * 0.5;
    let uu = u * u;
    let env = es + ((1.0 - uu * uu) - es) * params.taper;
    // the width stays: a scratch fades out in strength, not into a spindle
    var e = clamp(1.0 - abs(py) / hw, 0.0, 1.0);
    if (params.breakup > 0.0) {
        let sx = (px + hl) / (hl * 0.25);
        let f = floor(sx);
        let fr = sx - f;
        let k0 = u32(max(f, 0.0));
        let a = u01(hash2(hb, k0, 9u));
        let b = u01(hash2(hb, k0 + 1u, 9u));
        let nz = a + (b - a) * fr;
        e = e * (1.0 - params.breakup * s3_smooth(0.4, 0.7, nz));
    }
    return depth * env * e;
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let p = vec2<i32>(gid.xy);
    let pos = textureLoad(position, p, 0).xyz;
    var nrm = textureLoad(normal, p, 0).xyz;
    let nl = sqrt(dot(nrm, nrm));
    if (nl > 1e-6) {
        nrm = nrm / nl;
    } else {
        nrm = vec3<f32>(0.0, 0.0, 1.0);
    }
    let s = params.seed_hash;
    let s2 = hash2(s, 0x5C3A7E11u, 1u);
    let cell = params.cell;
    let inv = params.inv_cell;
    let nfl = floor(params.lam);
    let base_n = u32(nfl);
    let frac = params.lam - nfl;
    let reach2 = params.reach * params.reach;
    let dvec = params.dir.xyz;
    let dd = dot(nrm, dvec);
    let dt = dvec - nrm * dd;
    let dtl = sqrt(dot(dt, dt));
    var g = 1.0;
    if (params.has_dir == 1u) {
        g = 1.0 - s3_smooth(0.2, 0.5, dtl);
    }
    let dtn = dt / max(dtl, 1e-12);
    var alt = vec3<f32>(0.0, 1.0, 0.0);
    if (abs(nrm.x) < 0.9) {
        alt = vec3<f32>(1.0, 0.0, 0.0);
    }
    var perp = cross(nrm, alt);
    perp = perp / sqrt(dot(perp, perp));

    let fl = floor(pos * inv);
    let ci = vec3<i32>(fl);
    var best = 0.0;
    var bid = 0.0;
    for (var dz = -1; dz <= 1; dz++) {
        for (var dy = -1; dy <= 1; dy++) {
            for (var dx = -1; dx <= 1; dx++) {
                let c = ci + vec3<i32>(dx, dy, dz);
                let h = hash3(s, bitcast<u32>(c.x), bitcast<u32>(c.y), bitcast<u32>(c.z));
                var cnt = base_n;
                if (u01(lowbias32(h ^ 0x2F6B4C1Du)) < frac) {
                    cnt = cnt + 1u;
                }
                for (var j = 0u; j < cnt; j++) {
                    let hk = hash2(s2, h, j);
                    let cen = (vec3<f32>(c) + vec3<f32>(s3_r(hk, 0x68E31DA4u), s3_r(hk, 0xB5297A4Du),
                                                        s3_r(hk, 0x1B56C4E9u))) * cell;
                    let e = cen - pos;
                    let dn = dot(e, nrm);
                    let w = 1.0 - s3_smooth(0.4, 0.6, abs(dn) * inv);
                    let et = e - nrm * dn;
                    if (!(w > 0.0) || !(dot(et, et) <= reach2)) {
                        continue;
                    }
                    let rv = vec3<f32>(s3_r(hk, 0x3C6EF372u), s3_r(hk, 0xA54FF53Au),
                                       s3_r(hk, 0x510E527Fu)) * 2.0 - 1.0;
                    let rt = rv - nrm * dot(nrm, rv);
                    let rtl = sqrt(dot(rt, rt));
                    let rtn = rt / max(rtl, 1e-12);
                    let b0 = dtn * (1.0 - g) + rtn * g;
                    let bl = sqrt(dot(b0, b0));
                    var tv = perp;
                    if (bl > 1e-6) {
                        tv = b0 / bl;
                    }
                    let th = (s3_r(hk, 0x9B05688Cu) - 0.5) * params.spread;
                    tv = tv * cos(th) + cross(nrm, tv) * sin(th);
                    let bv = cross(nrm, tv);
                    let x = -dot(et, tv);
                    let y = -dot(et, bv);
                    let ln = params.len_lo + (params.len_hi - params.len_lo) * s3_r(hk, 0x1F83D9ABu);
                    let sid = u01(hk);
                    for (var b = 0u; b < u32(params.bundle); b++) {
                        let hb = hash2(hk, b, 3u);
                        var across = 0.0;
                        var along = 0.0;
                        var lf = 1.0;
                        var fa = 0.0;
                        if (params.bundle > 1) {
                            across = (s3_r(hb, 0x5BE0CD19u) - 0.5) * params.bundle_width;
                            along = (s3_r(hb, 0x6A09E667u) - 0.5) * 0.3 * ln;
                            lf = 0.7 + 0.3 * s3_r(hb, 0xBB67AE85u);
                            fa = (2.0 * s3_r(hb, 0xC1059ED8u) - 1.0) * params.fan;
                        }
                        let xr = x - along;
                        let yr = y - across;
                        let cf = cos(fa);
                        let sf = sin(fa);
                        let px = cf * xr + sf * yr;
                        let py = -sf * xr + cf * yr;
                        let hl = 0.5 * ln * lf;
                        let hw = 0.5 * params.width * (0.6 + 0.4 * s3_r(hb, 0x367CD507u));
                        var dep = params.depth_lo + (params.depth_hi - params.depth_lo) * s3_r(hb, 0x3070DD17u);
                        let hle = min(max(hl, params.texel), hl + params.cap);
                        let hwe = min(max(hw, params.texel), hw + params.cap);
                        dep = dep * (hw / hwe) * (hl / hle) * w;
                        let v = s3_hairline(px, py, hle, hwe, dep, hash2(hb, 7u, 0u) >> 8u);
                        if (v > best) {
                            best = v;
                            bid = sid;
                        }
                    }
                }
            }
        }
    }
    textureStore(out_out, p, gray4(best));
    textureStore(out_id, p, gray4(bid));
}
