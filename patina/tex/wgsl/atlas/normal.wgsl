// atlas_normal: tangent-space normal of an atlas height (metres), in the frame the Remix runtime
// builds per triangle (genTangSpace, internals 9). Per covered texel:
//   Hu, Hv   height differences per texel along x and y (down the image): central where both
//            neighbours lie on the texel's island, one-sided where one does, 0 where none does;
//   Pu, Pv   dP/dx and dP/dy of the texel's triangle (metres per texel; frame_t, frame_b, exact
//            per triangle from its UVs, so they equal the runtime's raw tangent and bitangent up
//            to a positive factor);
//   g        the world-space height gradient in the triangle's plane: g = a Pu + b Pv with
//            [Pu.Pu Pu.Pv; Pu.Pv Pv.Pv] (a, b) = (Hu, Hv);
//   T, B     genTangSpace: T = normalize(Pu - N (N.Pu)), B = sign(dot(N x T, Pv)) (N x T), with N
//            the interpolated normal (normal_ws); a mirrored island gets B = -(N x T);
//   n        normalize(-g.T, -g.B, 1): DirectX convention, +y down the image (internals 10.3).
// Gutter and degenerate frames: (0, 0, 1). Mirror: atlas_normal in patina/tex/reference/atlas.py.
// #include "lib/atlas.wgsl"

fn hdiff(p: vec2<i32>, e: vec2<i32>, n: vec2<i32>, own: u32, h0: f32) -> f32 {
    let a = atlas_isl(island_id, p + e, n) == own;
    let b = atlas_isl(island_id, p - e, n) == own;
    if (a && b) {
        return (textureLoad(height, p + e, 0).r - textureLoad(height, p - e, 0).r) * 0.5;
    }
    if (a) {
        return textureLoad(height, p + e, 0).r - h0;
    }
    if (b) {
        return h0 - textureLoad(height, p - e, 0).r;
    }
    return 0.0;
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let n = vec2<i32>(ctx.size);
    let p = vec2<i32>(gid.xy);
    let own = textureLoad(island_id, p, 0).r;
    var res = vec3<f32>(0.0, 0.0, 1.0);
    let pu = textureLoad(frame_t, p, 0).xyz;
    let pv = textureLoad(frame_b, p, 0).xyz;
    let nw = textureLoad(normal_ws, p, 0).xyz;
    let ln = dot(nw, nw);
    let a = dot(pu, pu);
    let b = dot(pu, pv);
    let c = dot(pv, pv);
    let det = a * c - b * b;
    if (own != 0u && ln > 0.0 && det > 1e-12 * a * c) {
        let h0 = textureLoad(height, p, 0).r;
        let hu = hdiff(p, vec2<i32>(1, 0), n, own, h0);
        let hv = hdiff(p, vec2<i32>(0, 1), n, own, h0);
        let al = (c * hu - b * hv) / det;
        let be = (a * hv - b * hu) / det;
        let g = al * pu + be * pv;
        let nn = nw * (1.0 / sqrt(ln));
        let t0 = pu - nn * dot(nn, pu);
        let lt = dot(t0, t0);
        if (lt > 0.0) {
            let t = t0 * (1.0 / sqrt(lt));
            let bc = cross(nn, t);
            var s = 1.0;
            if (dot(bc, pv) < 0.0) {
                s = -1.0;
            }
            let bb = bc * s;
            let v = vec3<f32>(-dot(g, t), -dot(g, bb), 1.0);
            res = v * (1.0 / sqrt(dot(v, v)));
        }
    }
    textureStore(out_out, p, vec4<f32>(res, 0.0));
}
