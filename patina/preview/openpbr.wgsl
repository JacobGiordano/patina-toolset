// The one BSDF of every lit preview (sheet, turntable, mesh views, scan comparisons): OpenPBR Surface 1.1, the part a texture
// set can drive. base_color = albedo, base_metalness = metallic, specular_roughness = roughness, specular_ior = 1.5, all
// weights 1, no coat, fuzz, film, transmission or subsurface.
//   metal       GGX with F82-tint Fresnel; with specular_color = white (no map for it) that is Schlick from base_color
//   dielectric  GGX with the exact Fresnel term over a rough diffuse base (EON: energy-preserving Oren-Nayar, Portsmouth, Kutz
//               and Hill 2025), which gets the energy the specular lobe leaves over (OpenPBR's albedo scaling)
//   both        light that bounces several times between the microfacets is added back (Turquin 2019), so a white surface in
//               white light is white at every roughness
// base_diffuse_roughness has no map either: DIFFUSE_ROUGHNESS x roughness, like diffuseRoughnessScale in the runtime; 0 = Lambert.
// Mirror and energy test: patina/preview/openpbr.py, tests/test_openpbr.py. No bindings here: textures are passed in.
// lut: rgb = GGX directional albedo split for Schlick (scale, bias), and with the dielectric Fresnel term (ior 1.5).

const OP_PI: f32 = 3.14159265;
const OP_IOR: f32 = 1.5;
const OP_F0: f32 = 0.04;                    // ((ior - 1) / (ior + 1))^2
const DIFFUSE_ROUGHNESS: f32 = 1.0;
const FON_1: f32 = 0.28779341;              // 1/2 - 2 / (3 pi)
const FON_2: f32 = 0.07248821;              // 2/3 - 28 / (15 pi)

fn op_fresnel(mu: f32) -> f32 {
    let t = sqrt(max(1.0 - (1.0 - mu * mu) / (OP_IOR * OP_IOR), 0.0));
    let s = (mu - OP_IOR * t) / (mu + OP_IOR * t);
    let p = (OP_IOR * mu - t) / (OP_IOR * mu + t);
    return 0.5 * (s * s + p * p);
}

// Directional albedo of the Fujii Oren-Nayar lobe at albedo 1.
fn op_fon_albedo(mu: f32, r: f32) -> f32 {
    let c = 1.0 - mu;
    let g = c * (0.0571085289 + c * (0.491881867 + c * (-0.332181442 + c * 0.0714429953)));
    return (1.0 + r * g) / (1.0 + FON_1 * r);
}

fn op_eon_ms(rho: vec3<f32>, r: f32) -> vec3<f32> {
    let avg = (1.0 + FON_2 * r) / (1.0 + FON_1 * r);
    return rho * rho * avg / (vec3<f32>(1.0) - rho * (1.0 - avg));
}

fn op_eon(rho: vec3<f32>, r: f32, ndl: f32, ndv: f32, ldv: f32) -> vec3<f32> {
    let s = ldv - ndl * ndv;
    let st = select(s, s / max(max(ndl, ndv), 1e-6), s > 0.0);
    let single = rho * (1.0 + r * st) / (1.0 + FON_1 * r);
    let avg = (1.0 + FON_2 * r) / (1.0 + FON_1 * r);
    let multi = op_eon_ms(rho, r) * max(1.0 - op_fon_albedo(ndv, r), 1e-7) * max(1.0 - op_fon_albedo(ndl, r), 1e-7) / max(1.0 - avg, 1e-7);
    return (single + multi) / OP_PI;
}

fn op_eon_albedo(rho: vec3<f32>, r: f32, ndv: f32) -> vec3<f32> {
    let e = op_fon_albedo(ndv, r);
    return rho * e + op_eon_ms(rho, r) * (1.0 - e);
}

// Share of the light the first bounce loses inside the microfacets, over what it returns.
fn op_lost(lut: vec3<f32>) -> f32 {
    let e = clamp(lut.x + lut.y, 1e-3, 1.0);
    return (1.0 - e) / e;
}

// BSDF x cosine for one light direction.
fn op_direct(base: vec3<f32>, metal: f32, rough: f32, lut: vec3<f32>, n: vec3<f32>, v: vec3<f32>, l: vec3<f32>) -> vec3<f32> {
    let ndl = dot(n, l);
    if (ndl <= 0.0) { return vec3<f32>(0.0); }
    let ndv = max(dot(n, v), 1e-4);
    let h = normalize(v + l);
    let ndh = max(dot(n, h), 0.0);
    let vdh = clamp(dot(v, h), 0.0, 1.0);
    let a = max(rough * rough, 4e-4);
    let a2 = a * a;
    let dd = ndh * ndh * (a2 - 1.0) + 1.0;
    // GGX x height-correlated Smith
    let dg = a2 / (OP_PI * dd * dd) * 0.5 / max(ndl * sqrt(ndv * ndv * (1.0 - a2) + a2) + ndv * sqrt(ndl * ndl * (1.0 - a2) + a2), 1e-6);
    let lost = op_lost(lut);
    let f_metal = base + (vec3<f32>(1.0) - base) * pow(1.0 - vdh, 5.0);
    let f_diel = 1.0 + OP_F0 * lost;
    let mt = dg * f_metal * (vec3<f32>(1.0) + base * lost);
    let di = vec3<f32>(dg * op_fresnel(vdh) * f_diel) + max(1.0 - lut.z * f_diel, 0.0) * op_eon(base, rough * DIFFUSE_ROUGHNESS, ndl, ndv, dot(l, v));
    return mix(di, mt, metal) * ndl;
}

// The same surface under an environment: env_spec = its prefiltered GGX radiance in the mirror direction, env_diff = irradiance / pi.
fn op_ambient(base: vec3<f32>, metal: f32, rough: f32, lut: vec3<f32>, ndv: f32, env_spec: vec3<f32>, env_diff: vec3<f32>,
              spec_ao: f32, diff_ao: vec3<f32>) -> vec3<f32> {
    let lost = op_lost(lut);
    let once = base * lut.x + vec3<f32>(lut.y);
    let mt = (once * env_spec + once * base * lost * env_diff) * spec_ao;
    let di = lut.z * (env_spec + OP_F0 * lost * env_diff) * spec_ao
           + max(1.0 - lut.z * (1.0 + OP_F0 * lost), 0.0) * op_eon_albedo(base, rough * DIFFUSE_ROUGHNESS, ndv) * env_diff * diff_ao;
    return mix(di, mt, metal);
}

// ---------------------------------------------------------------- the light tables (patina/preview/hdri.py)

fn op_wrap(p: i32, n: i32) -> i32 {
    let neg = p < 0;                          // signed % is wrong on the NVIDIA driver (internals 3.2)
    let q = select(u32(p), u32(-(p + 1)), neg) % u32(n);
    return i32(select(q, u32(n) - 1u - q, neg));
}

fn op_lut(t: texture_2d<f32>, ndv: f32, rough: f32) -> vec3<f32> {
    let n = i32(textureDimensions(t).x);
    let tc = vec2<f32>(clamp(ndv, 0.0, 1.0), clamp(rough, 0.0, 1.0)) * f32(n - 1);
    let f = floor(tc);
    let fr = tc - f;
    let a = vec2<i32>(f);
    let b = min(a + 1, vec2<i32>(n - 1));
    return mix(mix(textureLoad(t, a, 0).rgb, textureLoad(t, vec2<i32>(b.x, a.y), 0).rgb, fr.x),
               mix(textureLoad(t, vec2<i32>(a.x, b.y), 0).rgb, textureLoad(t, b, 0).rgb, fr.x), fr.y);
}

// Prefiltered equirectangular environment: 6 levels of 128 x 64 stacked downwards (0..4 GGX by roughness, 5 = irradiance / pi).
// y down, so up is -y.
fn op_env_level(t: texture_2d<f32>, d: vec3<f32>, level: i32) -> vec3<f32> {
    let dir = normalize(d);
    let tc = vec2<f32>((atan2(dir.x, dir.z) / (2.0 * OP_PI) + 0.5) * 128.0 - 0.5, acos(clamp(-dir.y, -1.0, 1.0)) / OP_PI * 64.0 - 0.5);
    let f = floor(tc);
    let fr = tc - f;
    let x0 = op_wrap(i32(f.x), 128);
    let x1 = op_wrap(x0 + 1, 128);
    let y0 = clamp(i32(f.y), 0, 63);
    let y1 = clamp(y0 + 1, 0, 63);
    let o = level * 64;
    return mix(mix(textureLoad(t, vec2<i32>(x0, o + y0), 0).rgb, textureLoad(t, vec2<i32>(x1, o + y0), 0).rgb, fr.x),
               mix(textureLoad(t, vec2<i32>(x0, o + y1), 0).rgb, textureLoad(t, vec2<i32>(x1, o + y1), 0).rgb, fr.x), fr.y);
}

fn op_env_spec(t: texture_2d<f32>, d: vec3<f32>, rough: f32) -> vec3<f32> {
    let lv = clamp(rough * 4.0, 0.0, 4.0);
    let i = i32(floor(lv));
    return mix(op_env_level(t, d, i), op_env_level(t, d, min(i + 1, 4)), lv - f32(i));
}
