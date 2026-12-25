// Texture sheet panels (patina/preview/gpu.py). One dispatch per panel, writing into one
// rgba8unorm sheet texture at the panel's origin.
//
// Coordinates follow internals 3.2: x right, y DOWN, uv (0,0) = top-left. Tangent space is
// T = +x (image right), B = +y (image down), N = +z (towards the viewer); the material's normal
// is in that frame (DirectX convention). World space for the lit views uses the same axes, so
// a light "from the upper left" has negative x and negative y.
//
// Inputs (rgba32float, sampled with manual wrapped bilinear, no hardware filtering):
//   tA = albedo.rgb (linear), roughness      tB = normal.xyz, height (normalised 0..1)
//   tC = metallic, ao, opacity, 0            tD = emissive.rgb (linear), 0
//   tEnv = 128 x (64 * 6) prefiltered GGX IBL atlas (0..4 specular, 5 SH diffuse irradiance)
//   tBrdf = 64 x 64 GGX directional albedo (rgb, see openpbr.wgsl, which gpu.py puts in front of this file)

struct Params {
    a: vec4<u32>,     // mode, chan, tex_size, panel size (px)
    b: vec4<u32>,     // origin x, origin y, supersampling (1 or 2), tiles (1 or 2)
    light: vec4<f32>, // direction TO the light (xyz, normalised on the host), intensity
    c: vec4<f32>,     // depth (tile widths per height unit), exposure, lo, hi
    d: vec4<f32>,     // shadows on (1/0), ambient, border (1 a strip: the tiled view repeats across only, 2 an atlas), spin (rad)
};

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var tA: texture_2d<f32>;
@group(0) @binding(2) var tB: texture_2d<f32>;
@group(0) @binding(3) var tC: texture_2d<f32>;
@group(0) @binding(4) var tD: texture_2d<f32>;
@group(0) @binding(5) var outImg: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(6) var tEnv: texture_2d<f32>;
@group(0) @binding(7) var tBrdf: texture_2d<f32>;

const PI: f32 = 3.14159265;

// Signed % on a negative dividend is wrong on the NVIDIA driver (internals 3.2): same as wrap_coord.
fn wrapi(p: i32, n: i32) -> i32 {
    let neg = p < 0;
    let un = u32(n);
    let q = select(u32(p), u32(-(p + 1)), neg) % un;
    return i32(select(q, un - 1u - q, neg));
}

// the top and bottom of a strip, and all four sides of an atlas, end there: no shadow or slope from the other side
fn side(p: i32, n: i32, ends: bool) -> i32 {
    return select(wrapi(p, n), clamp(p, 0, n - 1), ends);
}

fn bil(t: texture_2d<f32>, uv: vec2<f32>) -> vec4<f32> {
    let n = i32(P.a.z);
    let tc = uv * f32(n) - vec2<f32>(0.5);
    let f = floor(tc);
    let fr = tc - f;
    let x0 = side(i32(f.x), n, P.d.z > 1.5);
    let y0 = side(i32(f.y), n, P.d.z > 0.5);
    let x1 = side(i32(f.x) + 1, n, P.d.z > 1.5);
    let y1 = side(i32(f.y) + 1, n, P.d.z > 0.5);
    let v00 = textureLoad(t, vec2<i32>(x0, y0), 0);
    let v10 = textureLoad(t, vec2<i32>(x1, y0), 0);
    let v01 = textureLoad(t, vec2<i32>(x0, y1), 0);
    let v11 = textureLoad(t, vec2<i32>(x1, y1), 0);
    return mix(mix(v00, v10, fr.x), mix(v01, v11, fr.x), fr.y);
}

struct Surf {
    albedo: vec3<f32>,
    rough: f32,
    n: vec3<f32>,
    h: f32,
    metal: f32,
    ao: f32,
    opacity: f32,
    emit: vec3<f32>,
};

fn surf(uv: vec2<f32>) -> Surf {
    let a = bil(tA, uv);
    let b = bil(tB, uv);
    let c = bil(tC, uv);
    let d = bil(tD, uv);
    var s: Surf;
    s.albedo = clamp(a.rgb, vec3<f32>(0.0), vec3<f32>(1.0));
    s.rough = clamp(a.w, 0.02, 1.0);
    let nl = length(b.xyz);
    s.n = select(vec3<f32>(0.0, 0.0, 1.0), b.xyz / nl, nl > 1e-6);
    s.h = b.w;
    s.metal = clamp(c.x, 0.0, 1.0);
    s.ao = clamp(c.y, 0.0, 1.0);
    s.opacity = clamp(c.z, 0.0, 1.0);
    s.emit = max(d.rgb, vec3<f32>(0.0));
    return s;
}

// ---------------------------------------------------------------- shading (the BSDF itself: openpbr.wgsl)

// Jiminez multi-bounce AO (preserves rich colour saturation inside deep crevices).
fn multi_bounce_ao(ao: f32, albedo: vec3<f32>) -> vec3<f32> {
    let a = 2.0404 * albedo - vec3<f32>(0.3324);
    let b = -4.7951 * albedo + vec3<f32>(0.6417);
    let c = 2.7552 * albedo + vec3<f32>(0.6903);
    let v = ((ao * a + b) * ao + c) * ao;
    return clamp(max(vec3<f32>(ao), v), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn direct(s: Surf, n: vec3<f32>, v: vec3<f32>, l: vec3<f32>, radiance: vec3<f32>) -> vec3<f32> {
    return op_direct(s.albedo, s.metal, s.rough, op_lut(tBrdf, max(dot(n, v), 1e-4), s.rough), n, v, l) * radiance;
}

// The environment, with the ao map: many bounces for the diffuse part, a cone in the mirror direction for the specular part.
fn ambient(s: Surf, n: vec3<f32>, v: vec3<f32>, k: f32) -> vec3<f32> {
    let ndv = max(dot(n, v), 1e-4);
    let spec_ao = clamp(pow(ndv + s.ao, exp2(-16.0 * s.rough - 1.0)) - 1.0 + s.ao, 0.0, 1.0);
    return k * op_ambient(s.albedo, s.metal, s.rough, op_lut(tBrdf, ndv, s.rough), ndv, op_env_spec(tEnv, reflect(-v, n), s.rough),
                          op_env_level(tEnv, n, 5), spec_ao, multi_bounce_ao(s.ao, s.albedo));
}

fn checker(p: vec2<f32>) -> vec3<f32> {
    let q = vec2<i32>(floor(p * 16.0));
    let odd = ((q.x + q.y) & 1) != 0;
    return select(vec3<f32>(0.14), vec3<f32>(0.22), odd);
}

// Quadratic fine-to-coarse heightfield shadow on a plane (captures both 1-texel micro-shadows and macro cast shadows).
fn plane_shadow(uv: vec2<f32>, h0: f32, l: vec3<f32>) -> f32 {
    let depth = P.c.x;
    if (P.d.x < 0.5 || depth <= 0.0) { return 1.0; }
    let lxy = length(l.xy);
    if (lxy < 1e-4) { return 1.0; }
    let dir = l.xy / lxy;
    let rise = l.z / lxy;
    let maxd = min((1.0 - h0) * depth / max(rise, 1e-4), 2.0);     // where the ray leaves the highest point
    if (maxd <= 0.0) { return 1.0; }
    let steps = i32(clamp(ceil(128.0 * maxd), 32.0, 256.0));        // the last step stays as fine for a long shadow as for a short one
    let soft = max(max(rise, 0.12) * 0.9 / f32(P.a.z), depth * 0.015);
    var vis = 1.0;
    for (var i = 1; i <= steps; i = i + 1) {
        let u = f32(i) / f32(steps);
        let t = maxd * u * u;
        let hs = bil(tB, uv + dir * t).w * depth;
        let ray = h0 * depth + rise * t;
        vis = min(vis, clamp(1.0 - (hs - ray) / soft, 0.0, 1.0));
        if (vis <= 0.01) { break; }
    }
    return vis;
}

// Stephen Hill's ACES RRT+ODT matrix fit (preserves deep saturated reds without salmon shift).
fn aces(color: vec3<f32>) -> vec3<f32> {
    let v = max(color, vec3<f32>(0.0));
    let m1 = mat3x3<f32>(
        vec3<f32>(0.59719, 0.07600, 0.02840),
        vec3<f32>(0.35458, 0.90834, 0.13383),
        vec3<f32>(0.04823, 0.01566, 0.83777)
    );
    let m2 = mat3x3<f32>(
        vec3<f32>(1.60475, -0.10208, -0.00327),
        vec3<f32>(-0.53108, 1.10813, -0.07276),
        vec3<f32>(-0.07367, -0.00605, 1.07602)
    );
    let a = m1 * v;
    let b = (a * (a + 0.0245786) - 0.000090537) / (a * (0.983729 * a + 0.4329510) + 0.238081);
    return clamp(m2 * b, vec3<f32>(0.0), vec3<f32>(1.0));
}

fn to_srgb(x: vec3<f32>) -> vec3<f32> {
    let c = clamp(x, vec3<f32>(0.0), vec3<f32>(1.0));
    let lo = c * 12.92;
    let hi = 1.055 * pow(c, vec3<f32>(1.0 / 2.4)) - 0.055;
    return select(hi, lo, c <= vec3<f32>(0.0031308));
}

// ---------------------------------------------------------------- panel modes

fn lit_plane(uv: vec2<f32>) -> vec3<f32> {
    let s = surf(uv);
    let v = vec3<f32>(0.0, 0.0, 1.0);
    let l = P.light.xyz;
    let sh = plane_shadow(uv, s.h, l);
    let key_col = vec3<f32>(1.0, 0.98, 0.95) * P.light.w;
    var c = direct(s, s.n, v, l, key_col) * sh;                    // ao dims the surroundings' light only: this one has real shadows
    c += ambient(s, s.n, v, P.d.y);
    c += s.emit;
    c = c * P.c.y;
    if (s.opacity < 0.999) {
        c = mix(checker(uv), c, s.opacity);
    }
    return c;
}

fn sphere_uv(N: vec3<f32>, spin: f32) -> vec2<f32> {
    let phi = atan2(N.x, N.z) + spin;
    let rep = f32(max(P.b.w, 1u));
    // u: 2 * rep repeats around (square texels at the equator), v: 0 at top pole (N.y = -1) -> rep at bottom
    return vec2<f32>((phi / (2.0 * PI) * 2.0 + 0.5) * rep, acos(clamp(-N.y, -1.0, 1.0)) / PI * rep);
}

// True 3D ray-marched shadow against the displaced sphere shell (captures micro-shadows + cast shadows).
fn sphere_shadow(hit_p: vec3<f32>, N: vec3<f32>, l: vec3<f32>, r_in: f32, disp: f32) -> f32 {
    if (P.d.x < 0.5 || disp <= 1e-4) { return 1.0; }
    let ndl = dot(N, l);
    if (ndl <= 0.01) { return 0.0; }
    let r = length(hit_p);
    let r_out = r_in + disp;
    let max_t = sqrt(max(r * r * (ndl * ndl - 1.0) + r_out * r_out, 0.0)) - r * ndl;     // where the ray leaves the highest point
    let steps = i32(clamp(ceil(96.0 * max_t), 32.0, 128.0));
    let bias = max(disp * 0.04, 0.0008);
    let start_p = hit_p + N * bias;
    var vis = 1.0;
    for (var i = 1; i <= steps; i = i + 1) {
        let u = f32(i) / f32(steps);
        let t = max_t * u * u;
        let pos = start_p + l * t;
        let rad = length(pos);
        if (rad > r_out + 0.002) { break; }
        let h = bil(tB, sphere_uv(pos / rad, P.d.w)).w;
        let clearance = rad - (r_in + h * disp);
        // Angular penumbra estimator: sharper near the surface, softer further away
        vis = min(vis, clamp(10.0 * clearance / max(t, 1e-4) + 0.5, 0.0, 1.0));
        if (vis <= 0.01) { break; }
    }
    return vis;
}

fn sphere(p: vec2<f32>) -> vec4<f32> {
    // True 3D ray-marched height displacement on a sphere (p in -1..1, y down).
    // Relief in its true proportion: a tile is PI * r_in wide here. A deep one gets a smaller ball, so that all of it fits the panel.
    let relief = max(P.c.x, 0.0) * PI / f32(max(P.b.w, 1u));
    let r_in = min(0.82, 0.96 / (1.0 + relief));
    let disp = relief * r_in;
    let r_out = r_in + disp;
    let r2 = dot(p, p);
    if (r2 > r_out * r_out) {
        return vec4<f32>(0.0, 0.0, 0.0, 0.0);
    }
    var hit_p = vec3<f32>(0.0);
    if (disp <= 1e-4) {
        hit_p = vec3<f32>(p.x, p.y, sqrt(max(r_in * r_in - r2, 0.0)));
    } else {
        let z_start = sqrt(max(r_out * r_out - r2, 0.0));
        let hits_core = r2 < r_in * r_in;
        let z_end = select(-z_start, sqrt(max(r_in * r_in - r2, 0.0)), hits_core);
        let steps = i32(clamp(ceil(340.0 * disp), 48.0, 192.0));
        var prev_z = z_start;
        var hit = false;
        var cur_z = z_start;
        for (var i = 1; i <= steps; i = i + 1) {
            cur_z = mix(z_start, z_end, f32(i) / f32(steps));
            let pos = vec3<f32>(p.x, p.y, cur_z);
            let rad = length(pos);
            let h = bil(tB, sphere_uv(pos / rad, P.d.w)).w;
            if (rad <= r_in + h * disp) {
                hit = true;
                break;
            }
            prev_z = cur_z;
        }
        if (!hit) {
            if (!hits_core) {
                return vec4<f32>(0.0, 0.0, 0.0, 0.0);
            }
            cur_z = z_end;
        } else {
            var lo = prev_z;
            var hi = cur_z;
            for (var b = 0; b < 6; b = b + 1) {
                let mid = 0.5 * (lo + hi);
                let pos = vec3<f32>(p.x, p.y, mid);
                let rad = length(pos);
                let h = bil(tB, sphere_uv(pos / rad, P.d.w)).w;
                if (rad <= r_in + h * disp) {
                    hi = mid;
                } else {
                    lo = mid;
                }
            }
            cur_z = hi;
        }
        hit_p = vec3<f32>(p.x, p.y, cur_z);
    }
    let N = normalize(hit_p);
    let phi_geom = atan2(N.x, N.z);
    let st = max(length(vec2<f32>(N.x, N.z)), 1e-5);
    let uv = sphere_uv(N, P.d.w);
    let T = vec3<f32>(cos(phi_geom), 0.0, -sin(phi_geom));
    let B = vec3<f32>(sin(phi_geom) * (-N.y), st, cos(phi_geom) * (-N.y));
    let v = vec3<f32>(0.0, 0.0, 1.0);
    let s = surf(uv);
    let n = normalize(T * s.n.x + B * s.n.y + N * s.n.z);
    let l = P.light.xyz;
    let horizon = smoothstep(0.0, 0.16, dot(N, l));
    let sh = sphere_shadow(hit_p, N, l, r_in, disp);
    let key_col = vec3<f32>(1.0, 0.98, 0.95) * P.light.w;
    var c = direct(s, n, v, l, key_col) * sh * horizon;
    c += ambient(s, n, v, P.d.y);
    c += s.emit;
    c = c * P.c.y;
    if (s.opacity < 0.999) {
        c = mix(checker(p * 0.5 + vec2<f32>(0.5)), c, s.opacity);
    }
    return vec4<f32>(c, 1.0);
}

fn heat(x: f32) -> vec3<f32> {
    let t = clamp(x, 0.0, 1.0);
    let c0 = vec3<f32>(0.0, 0.0, 0.02);
    let c1 = vec3<f32>(0.35, 0.05, 0.45);
    let c2 = vec3<f32>(0.95, 0.40, 0.10);
    let c3 = vec3<f32>(1.0, 0.95, 0.55);
    if (t < 0.33) { return mix(c0, c1, t / 0.33); }
    if (t < 0.66) { return mix(c1, c2, (t - 0.33) / 0.33); }
    return mix(c2, c3, (t - 0.66) / 0.34);
}

fn norm01(x: f32) -> f32 {
    let lo = P.c.z;
    let hi = P.c.w;
    return select(0.0, (x - lo) / (hi - lo), hi > lo);
}

fn channel(uv: vec2<f32>) -> vec3<f32> {
    let chan = P.a.y;
    switch chan {
        case 0u: { return to_srgb(bil(tA, uv).rgb); }
        case 1u: {
            let n = bil(tB, uv).xyz;
            return clamp(n * 0.5 + vec3<f32>(0.5), vec3<f32>(0.0), vec3<f32>(1.0));
        }
        case 2u: { return vec3<f32>(clamp(bil(tA, uv).w, 0.0, 1.0)); }
        case 3u: { return vec3<f32>(clamp(bil(tC, uv).x, 0.0, 1.0)); }
        case 4u: { return vec3<f32>(clamp(norm01(bil(tB, uv).w), 0.0, 1.0)); }
        case 5u: { return vec3<f32>(clamp(bil(tC, uv).y, 0.0, 1.0)); }
        case 6u: { return to_srgb(bil(tD, uv).rgb); }
        case 7u: { return vec3<f32>(clamp(norm01(bil(tA, uv).x), 0.0, 1.0)); }
        case 8u: { return to_srgb(bil(tA, uv).rgb); }
        case 9u: {
            return clamp(bil(tA, uv).rgb * 0.5 + vec3<f32>(0.5), vec3<f32>(0.0), vec3<f32>(1.0));
        }
        case 10u: { return heat(norm01(bil(tA, uv).x)); }
        case 12u: { return vec3<f32>(clamp(bil(tC, uv).z, 0.0, 1.0)); }
        default: { return clamp(bil(tA, uv).rgb, vec3<f32>(0.0), vec3<f32>(1.0)); }
    }
}

fn nearest(uv: vec2<f32>) -> vec4<f32> {
    let n = i32(P.a.z);
    let p = vec2<i32>(wrapi(i32(floor(uv.x * f32(n))), n), wrapi(i32(floor(uv.y * f32(n))), n));
    return textureLoad(tA, p, 0);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let panel = P.a.w;
    if (gid.x >= panel || gid.y >= panel) { return; }
    let mode = P.a.x;
    let ss = max(P.b.z, 1u);
    let tiles = f32(max(P.b.w, 1u));
    var acc = vec3<f32>(0.0);
    var alpha = 1.0;
    for (var j = 0u; j < ss; j = j + 1u) {
        for (var i = 0u; i < ss; i = i + 1u) {
            let px = (vec2<f32>(f32(gid.x), f32(gid.y)) +
                      (vec2<f32>(f32(i), f32(j)) + vec2<f32>(0.5)) / f32(ss)) / f32(panel);
            var uv = px * tiles;
            if (P.d.z > 0.5 && tiles > 1.0) {
                uv.y = uv.y - 0.5 * (tiles - 1.0);
                if (uv.y < 0.0 || uv.y >= 1.0) {
                    acc += vec3<f32>(0.0941, 0.0941, 0.102);
                    continue;
                }
            }
            if (mode == 0u) {
                acc += to_srgb(aces(lit_plane(uv)));
            } else if (mode == 1u) {
                let r = sphere(px * 2.0 - vec2<f32>(1.0));
                acc += select(r.rgb, to_srgb(aces(r.rgb)), r.w > 0.5);
            } else if (mode == 2u) {
                acc += channel(uv);
            } else {
                acc += clamp(nearest(uv).rgb, vec3<f32>(0.0), vec3<f32>(1.0));
            }
        }
    }
    let c = acc / f32(ss * ss);
    textureStore(outImg, vec2<i32>(i32(P.b.x + gid.x), i32(P.b.y + gid.y)), vec4<f32>(c, alpha));
}
