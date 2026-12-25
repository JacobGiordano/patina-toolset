// Several texels of a surface as one: what a smaller mip level, or a supersampled texel, stores so that it reflects like the texels
// it replaces. Averaging each map on its own does not: bumps lost from the normals turn gloss into a mirror, and metal spots fade.
//   albedo     mean
//   metallic   weighted by brightness: metal and paint in one texel then reflect together what they did apart (colour of the
//              highlight included), and (1 - metallic) * albedo stays the light the paint scatters
//   normal     mean direction
//   roughness  mean, each texel weighted by how much it mirrors (F0), plus the bumps the mean normal lost: with a = roughness^2 and
//              L = length of the mean normal, a'^2 = a^2 + (1 - a) (1 - L^2). For gloss this adds twice the variance of the slopes
//              (LEAN mapping); a matte surface scatters about as before, so little is added. The factor (1 - a) is measured, against
//              surfaces shaded in full and then shrunk (tests/test_known_answers.py).
// All weighted by opacity. The sums are plain means, so level after level gives the same as all texels at once.
// Mirror: patina/tex/reference/surface.py (same operation order).

const SURF_F0: f32 = 0.04;
const SURF_EPS: f32 = 1e-3;     // black metal and fully transparent texels still count a little

struct SurfaceSum {
    a: vec4<f32>,               // albedo rgb, opacity (+ eps)
    b: vec4<f32>,               // normal, brightness of the metal part
    c: vec4<f32>,               // normal weighted by F0, roughness weighted by F0
};

fn surface_sum(albedo: vec3<f32>, opacity: f32, normal: vec3<f32>, roughness: f32, metallic: f32) -> SurfaceSum {
    let o = clamp(opacity, 0.0, 1.0) + SURF_EPS;
    let m = clamp(metallic, 0.0, 1.0) * (dot(albedo, vec3<f32>(0.2126, 0.7152, 0.0722)) + SURF_EPS);
    let w = o * (SURF_F0 + m);
    var s: SurfaceSum;
    s.a = vec4<f32>(albedo * o, o);
    s.b = vec4<f32>(normal * o, m * o);
    s.c = vec4<f32>(normal * w, roughness * w);
    return s;
}

struct SurfaceMaps {
    albedo: vec3<f32>,
    opacity: f32,
    normal: vec3<f32>,
    roughness: f32,
    metallic: f32,
};

// s: the mean of surface_sum over the texels.
fn surface_maps(s: SurfaceSum) -> SurfaceMaps {
    let o = s.a.w;
    let w = SURF_F0 * o + s.b.w;
    var r: SurfaceMaps;
    r.albedo = s.a.xyz / o;
    r.opacity = clamp(o - SURF_EPS, 0.0, 1.0);
    r.metallic = clamp(s.b.w / (dot(s.a.xyz, vec3<f32>(0.2126, 0.7152, 0.0722)) + SURF_EPS * o), 0.0, 1.0);
    let l = length(s.b.xyz);
    r.normal = vec3<f32>(0.0, 0.0, 1.0);
    if (l > 1e-12) { r.normal = s.b.xyz / l; }
    let rough = clamp(s.c.w / w, 0.0, 1.0);
    let n = s.c.xyz / w;
    let lost = clamp(1.0 - dot(n, n), 0.0, 1.0);
    r.roughness = rough;
    if (lost > 1e-6) {          // level ground keeps its roughness to the bit
        let a = rough * rough;
        r.roughness = sqrt(sqrt(clamp(a * a + (1.0 - a) * lost, 0.0, 1.0)));
    }
    return r;
}
