// 3D contact sheet of a mesh (patina/preview/mesh3d.py, docs/mesh-bake.md). A plain render pipeline:
// non-indexed triangles (every corner carries its barycentric corner, for the wire overlay), a depth
// buffer, 4x MSAA. One draw per object per view; `U.mode.x` picks the shading.
//
// World space is patina's: metres, right-handed, +Z up. Colours are computed in linear light and
// written as sRGB-encoded bytes (the target is rgba8unorm).

struct U {
    view_proj: mat4x4<f32>,
    cam: vec4<f32>,        // camera position (xyz); w = 1 for orthographic views
    key: vec4<f32>,        // direction TO the key light (xyz), intensity
    fill: vec4<f32>,       // direction TO the fill light (xyz), intensity
    base: vec4<f32>,       // base colour (linear rgb), alpha
    mode: vec4<u32>,       // shading mode, wire overlay (0/1), lit (0/1), uv-space vertices (0/1)
    extra: vec4<f32>,      // checker cells across the atlas, wire strength, grid minor step (m), grid major step (m)
    grid_u: vec4<f32>,     // grid plane axes (unit vectors) for MODE_GRID
    grid_v: vec4<f32>,     // w = 1: back faces are caps (a mesh cut open by a close-up)
};

const MODE_CLAY: u32 = 0u;
const MODE_NORMALS: u32 = 1u;
const MODE_CHECKER: u32 = 2u;
const MODE_IDS: u32 = 3u;
const MODE_TEXTURED: u32 = 4u;
const MODE_GRID: u32 = 5u;
const MODE_GHOST_FILL: u32 = 6u;
const MODE_WIRE_ONLY: u32 = 7u;
const MODE_UV_ISLANDS: u32 = 8u;
const MODE_MATERIAL: u32 = 9u;
const MODE_MATERIAL_NORMALS: u32 = 10u;
const PI: f32 = 3.14159265;

@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var tex: texture_2d<f32>;
@group(0) @binding(2) var samp: sampler;
@group(0) @binding(3) var tex_n: texture_2d<f32>;      // material normal: tangent xyz * 0.5 + 0.5 (DX, +y down)
@group(0) @binding(4) var tex_orm: texture_2d<f32>;    // material roughness, metallic, ao

struct VIn {
    @location(0) pos: vec3<f32>,
    @location(1) nrm: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) bary: vec3<f32>,
    @location(4) ids: vec4<f32>,      // part + 1, material + 1, island, unused
    @location(5) rawt: vec3<f32>,     // the triangle's dP/du (unit)
    @location(6) rawb: vec3<f32>,     // the triangle's dP/dv', v' = 1 - v (unit)
};

struct VOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) world: vec3<f32>,
    @location(1) nrm: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) bary: vec3<f32>,
    @location(4) @interpolate(flat) ids: vec4<f32>,
    @location(5) @interpolate(flat) rawt: vec3<f32>,
    @location(6) @interpolate(flat) rawb: vec3<f32>,
};

@vertex
fn vs_main(v: VIn) -> VOut {
    var o: VOut;
    if (u.mode.w == 1u) {
        // UV layout: the atlas square fills the viewport; v up (USD convention), so v = 1 is the top
        o.clip = vec4<f32>(v.uv.x * 2.0 - 1.0, v.uv.y * 2.0 - 1.0, 0.5, 1.0);
    } else {
        o.clip = u.view_proj * vec4<f32>(v.pos, 1.0);
    }
    o.world = v.pos;
    o.nrm = v.nrm;
    o.uv = v.uv;
    o.bary = v.bary;
    o.ids = v.ids;
    o.rawt = v.rawt;
    o.rawb = v.rawb;
    return o;
}

fn to_srgb(c: vec3<f32>) -> vec3<f32> {
    let x = clamp(c, vec3<f32>(0.0), vec3<f32>(1.0));
    let lo = x * 12.92;
    let hi = 1.055 * pow(x, vec3<f32>(1.0 / 2.4)) - 0.055;
    return select(hi, lo, x <= vec3<f32>(0.0031308));
}

fn hash_colour(id: u32) -> vec3<f32> {
    // same hash as patina.preview.gpu.id_colours (sRGB bytes), turned to linear
    let h = (id * 2654435761u) & 0xFFFFFFu;
    let s = vec3<f32>(f32((h >> 16u) & 255u), f32((h >> 8u) & 255u), f32(h & 255u)) / 255.0;
    return pow(s, vec3<f32>(2.2));
}

fn shade(albedo: vec3<f32>, n_in: vec3<f32>, view_dir: vec3<f32>) -> vec3<f32> {
    var n = normalize(n_in);
    if (dot(n, view_dir) < 0.0) {
        n = -n;   // back faces (open meshes) are lit like front faces
    }
    let kd = max(dot(n, u.key.xyz), 0.0) * u.key.w;
    let fd = max(dot(n, u.fill.xyz), 0.0) * u.fill.w;
    let hemi = mix(0.05, 0.20, n.z * 0.5 + 0.5);          // ground below, sky above
    let rim = pow(1.0 - max(dot(n, view_dir), 0.0), 3.0) * 0.12;
    return albedo * (kd + fd + hemi) + vec3<f32>(rim);
}

// The runtime's tangent frame (genTangSpace, internals 9): T = dP/du orthogonalised against the
// interpolated normal, B = sign(dot(N x T, dP/dv')) * normalize(N x T); normal = T x + B y + N z.
fn decode_normal(nt: vec3<f32>, n_in: vec3<f32>, rawt: vec3<f32>, rawb: vec3<f32>) -> vec3<f32> {
    let N = normalize(n_in);
    let t0 = rawt - N * dot(N, rawt);
    if (dot(t0, t0) < 1e-12) {
        return N;
    }
    let T = normalize(t0);
    let c = normalize(cross(N, T));
    let B = select(c, -c, dot(c, rawb) < 0.0);
    return normalize(T * nt.x + B * nt.y + N * nt.z);
}

fn ggx_light(l: vec3<f32>, intensity: f32, n: vec3<f32>, v: vec3<f32>, diff: vec3<f32>, f0: vec3<f32>,
             rough: f32) -> vec3<f32> {
    let ndl = max(dot(n, l), 0.0);
    if (ndl <= 0.0) {
        return vec3<f32>(0.0);
    }
    let ndv = max(dot(n, v), 1e-3);
    let h = normalize(l + v);
    let ndh = max(dot(n, h), 0.0);
    let a = max(rough * rough, 0.002);
    let a2 = a * a;
    let dd = ndh * ndh * (a2 - 1.0) + 1.0;
    let D = a2 / (PI * dd * dd);
    let k = a * 0.5;
    let G = (ndl / (ndl * (1.0 - k) + k)) * (ndv / (ndv * (1.0 - k) + k));
    let F = f0 + (vec3<f32>(1.0) - f0) * pow(1.0 - max(dot(h, v), 0.0), 5.0);
    let spec = D * G * F / (4.0 * ndl * ndv);
    return intensity * ndl * (diff + spec * PI);
}

fn shade_material(albedo: vec3<f32>, rough: f32, metal: f32, ao: f32, n: vec3<f32>, v: vec3<f32>) -> vec3<f32> {
    let f0 = mix(vec3<f32>(0.04), albedo, metal);
    let diff = albedo * (1.0 - metal);
    var col = ggx_light(u.key.xyz, u.key.w, n, v, diff, f0, rough)
            + ggx_light(u.fill.xyz, u.fill.w, n, v, diff, f0, rough);
    let hemi = mix(0.05, 0.20, n.z * 0.5 + 0.5);
    col = col + hemi * ao * (diff + f0 * (1.0 - 0.6 * rough) * 2.0);
    return col;
}

fn wire_factor(b: vec3<f32>) -> f32 {
    let w = fwidth(b);
    let a = smoothstep(vec3<f32>(0.0), w * 1.1, b);
    return 1.0 - min(a.x, min(a.y, a.z));
}

fn grid_line(c: f32, step: f32) -> f32 {
    let t = c / step;
    let d = abs(t - round(t));
    let w = fwidth(t);
    return 1.0 - smoothstep(0.0, w * 1.2, d);
}

const CAP: vec3<f32> = vec3<f32>(0.17, 0.165, 0.155);   // linear; the inside of a cut, flat and neutral

@fragment
fn fs_main(i: VOut, @builtin(front_facing) front: bool) -> @location(0) vec4<f32> {
    var view_dir: vec3<f32>;
    if (u.cam.w > 0.5) {
        view_dir = normalize(u.cam.xyz);               // orthographic: cam holds the direction to the viewer
    } else {
        view_dir = normalize(u.cam.xyz - i.world);
    }
    let mode = u.mode.x;
    var col = vec3<f32>(0.0);
    var alpha = u.base.w;
    if (mode == MODE_GRID) {
        let a = dot(i.world, u.grid_u.xyz);
        let b = dot(i.world, u.grid_v.xyz);
        let minor = max(grid_line(a, u.extra.z), grid_line(b, u.extra.z));
        let major = max(grid_line(a, u.extra.w), grid_line(b, u.extra.w));
        let axis = max(grid_line(a, 1.0e6), grid_line(b, 1.0e6));
        col = u.base.rgb + vec3<f32>(0.035) * minor + vec3<f32>(0.10) * major;
        col = mix(col, vec3<f32>(0.30, 0.30, 0.34), axis * 0.8);
        return vec4<f32>(to_srgb(col), 1.0);
    }
    if (mode == MODE_WIRE_ONLY) {
        let e = wire_factor(i.bary);
        if (e < 0.05) {
            discard;
        }
        return vec4<f32>(to_srgb(u.base.rgb), e * u.base.w);
    }
    if (u.grid_v.w > 0.5 && !front) {
        // the inside of a mesh cut open at a close-up box: a flat neutral cap, not unlit black
        return vec4<f32>(to_srgb(CAP), 1.0);
    }
    var albedo = u.base.rgb;
    if (mode == MODE_MATERIAL || mode == MODE_MATERIAL_NORMALS) {
        let st = vec2<f32>(i.uv.x, 1.0 - i.uv.y);                                // texture row 0 = v 1 (top)
        let a = textureSample(tex, samp, st).rgb;
        let nt = textureSample(tex_n, samp, st).xyz * 2.0 - vec3<f32>(1.0);
        let orm = textureSample(tex_orm, samp, st).xyz;
        let n = decode_normal(nt, i.nrm, i.rawt, i.rawb);
        if (mode == MODE_MATERIAL_NORMALS) {
            return vec4<f32>(n * 0.5 + 0.5, 1.0);   // stored values, like MODE_NORMALS
        }
        return vec4<f32>(to_srgb(shade_material(a, orm.x, orm.y, orm.z, n, view_dir)), 1.0);
    }
    if (mode == MODE_NORMALS) {
        col = normalize(i.nrm) * 0.5 + 0.5;
        // shown as stored values (no lighting, no sRGB curve): n * 0.5 + 0.5
        let e = wire_factor(i.bary) * f32(u.mode.y) * u.extra.y;
        return vec4<f32>(mix(col, vec3<f32>(0.0), e), 1.0);
    } else if (mode == MODE_CHECKER) {
        let c = floor(i.uv * u.extra.x);
        let odd = (i32(c.x) + i32(c.y)) & 1;
        let tint = vec3<f32>(0.35 + 0.65 * i.uv.x, 0.35 + 0.65 * i.uv.y, 0.55);
        albedo = select(tint * 0.85, vec3<f32>(0.08), odd == 1);
    } else if (mode == MODE_IDS || mode == MODE_UV_ISLANDS) {
        let k = select(u32(i.ids.x + 0.5), u32(i.ids.z + 0.5), mode == MODE_UV_ISLANDS);
        albedo = hash_colour(k) * 0.9 + 0.05;
    } else if (mode == MODE_TEXTURED) {
        let t = textureSample(tex, samp, vec2<f32>(i.uv.x, 1.0 - i.uv.y));   // texture row 0 = v 1 (top)
        albedo = t.rgb;
    }
    if (mode == MODE_UV_ISLANDS) {
        col = albedo * 0.55;
    } else if (u.mode.z == 1u) {
        col = shade(albedo, i.nrm, view_dir);
    } else {
        col = albedo;
    }
    if (u.mode.y == 1u) {
        let e = wire_factor(i.bary) * u.extra.y;
        col = mix(col, vec3<f32>(0.02, 0.02, 0.025), e);
    }
    return vec4<f32>(to_srgb(col), alpha);
}
