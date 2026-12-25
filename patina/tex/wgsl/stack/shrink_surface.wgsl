// shrink_surface: factor x factor texels of a material as one (lib/surface.wgsl says which map is averaged how).
// ctx.size is the size of the output. Mirror: node_shrink_surface() in patina/tex/reference/surface.py.
// #include "lib/surface.wgsl"

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let k = i32(params.factor);
    let p = vec2<i32>(gid.xy);
    var s = SurfaceSum(vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0));
    for (var j = 0; j < k; j++) {
        for (var i = 0; i < k; i++) {
            let q = p * k + vec2<i32>(i, j);
            let t = surface_sum(textureLoad(albedo, q, 0).rgb, textureLoad(opacity, q, 0).r, textureLoad(normal, q, 0).xyz,
                                textureLoad(roughness, q, 0).r, textureLoad(metallic, q, 0).r);
            s.a += t.a;
            s.b += t.b;
            s.c += t.c;
        }
    }
    let n = f32(k * k);
    let m = surface_maps(SurfaceSum(s.a / n, s.b / n, s.c / n));
    textureStore(out_albedo, p, vec4<f32>(m.albedo, 1.0));
    textureStore(out_opacity, p, gray4(m.opacity));
    textureStore(out_normal, p, vec4<f32>(m.normal, 0.0));
    textureStore(out_roughness, p, gray4(m.roughness));
    textureStore(out_metallic, p, gray4(m.metallic));
}
