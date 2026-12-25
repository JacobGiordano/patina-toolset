// curvature_combine: d = ((h - b0) + (h - b1) * 2 + (h - b2) * 4) / 3 with
// b_i = blur(h, radius / 2^i); k = strength * d. Outputs convex = clamp(k),
// concave = clamp(-k), signed = clamp(0.5 + 0.5 k). See patina/tex/reference/blurred.py.

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let p = vec2<i32>(gid.xy);
    let hv = textureLoad(h, p, 0).r;
    let d = ((hv - textureLoad(b0, p, 0).r) + (hv - textureLoad(b1, p, 0).r) * 2.0
             + (hv - textureLoad(b2, p, 0).r) * 4.0) * (1.0 / 3.0);
    let k = params.strength * d;
    textureStore(out_convex, p, gray4(clamp(k, 0.0, 1.0)));
    textureStore(out_concave, p, gray4(clamp(-k, 0.0, 1.0)));
    textureStore(out_signed, p, gray4(clamp(0.5 + 0.5 * k, 0.0, 1.0)));
}
