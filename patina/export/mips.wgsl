// Export mips and 8-bit packing (patina/export/mips.py). Sizes are powers of two, so every
// downsample is an exact 2 x 2 box and needs no wrapping; no signed % anywhere.
//
// Entry points:
//   gather     the full-size surface maps, a strip of rows at a time -> the sums of level 1 (lib/surface.wgsl, put in
//              front of this file: which map is averaged how).
//   resolve    the sums of one level -> its albedo + opacity, normal, roughness and metallic.
//   down_rgba  rgba32float level -> next level. mode 0: box average of RGBA (linear values; also the sums).
//              mode 1: normals: average XYZ, renormalise (a zero sum gives (0, 0, 1)).
//   down_r     r32float level -> next level, box average.
//   pack_rgba  rgba32float level -> r32uint, one texel per u32 (bytes R, G, B, A).
//              mode 0: linear RGBA.  mode 1: sRGB-encoded RGB, linear A.
//              mode 2: octahedral normal in R, G (B 0, A 255).  mode 3: tangent normal 0.5 + 0.5 n.
//              flip_y != 0 negates the normal's y before encoding (modes 2, 3).
//   pack_r     r32float level -> r32uint, four texels per u32 (texel x = 4 i + k in byte k).
//
// Quantisation is round(clamp(v, 0, 1) * 255), written out by hand so every device gives the
// same bytes (textureStore to rgba8unorm leaves the rounding to the driver).

struct Params {
    mode: u32,
    flip_y: u32,
    src_w: u32,
    src_h: u32,
};

@group(0) @binding(0) var<uniform> params: Params;

fn q8(v: f32) -> u32 {
    return u32(floor(clamp(v, 0.0, 1.0) * 255.0 + 0.5));
}

fn pack4(v: vec4<f32>) -> u32 {
    return q8(v.x) | (q8(v.y) << 8u) | (q8(v.z) << 16u) | (q8(v.w) << 24u);
}

fn to_srgb(c: f32) -> f32 {
    let x = clamp(c, 0.0, 1.0);
    if (x <= 0.0031308) {
        return x * 12.92;
    }
    return 1.055 * pow(x, 1.0 / 2.4) - 0.055;
}

fn unit_normal(v: vec3<f32>) -> vec3<f32> {
    let l = length(v);
    if (l < 1e-12) {
        return vec3<f32>(0.0, 0.0, 1.0);
    }
    return v / l;
}

// Hemisphere octahedral encode, the inverse of the runtime's decode (internals section 9):
// q = n / (|x| + |y| + z), p = (q.x + q.y, q.x - q.y), stored p * 0.5 + 0.5.
fn octa(n_in: vec3<f32>) -> vec2<f32> {
    let n = vec3<f32>(n_in.xy, max(n_in.z, 0.0));
    let s = abs(n.x) + abs(n.y) + n.z;
    var q = vec2<f32>(0.0, 0.0);
    if (s > 0.0) {
        q = n.xy / s;
    }
    let p = vec2<f32>(q.x + q.y, q.x - q.y);
    return p * 0.5 + vec2<f32>(0.5, 0.5);
}

// ---------------------------------------------------------------- downsample

@group(0) @binding(1) var src_rgba: texture_2d<f32>;
@group(0) @binding(2) var dst_rgba: texture_storage_2d<rgba32float, write>;

@compute @workgroup_size(8, 8)
fn down_rgba(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dw = max(params.src_w / 2u, 1u);
    let dh = max(params.src_h / 2u, 1u);
    if (gid.x >= dw || gid.y >= dh) { return; }
    let x0 = min(gid.x * 2u, params.src_w - 1u);
    let y0 = min(gid.y * 2u, params.src_h - 1u);
    let x1 = min(x0 + 1u, params.src_w - 1u);
    let y1 = min(y0 + 1u, params.src_h - 1u);
    let a = textureLoad(src_rgba, vec2<i32>(i32(x0), i32(y0)), 0);
    let b = textureLoad(src_rgba, vec2<i32>(i32(x1), i32(y0)), 0);
    let c = textureLoad(src_rgba, vec2<i32>(i32(x0), i32(y1)), 0);
    let d = textureLoad(src_rgba, vec2<i32>(i32(x1), i32(y1)), 0);
    var m = (a + b + c + d) * 0.25;
    if (params.mode == 1u) {
        m = vec4<f32>(unit_normal(m.xyz), 0.0);
    }
    textureStore(dst_rgba, vec2<i32>(gid.xy), m);
}

@group(0) @binding(3) var src_r: texture_2d<f32>;
@group(0) @binding(4) var dst_r: texture_storage_2d<r32float, write>;

@compute @workgroup_size(8, 8)
fn down_r(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dw = max(params.src_w / 2u, 1u);
    let dh = max(params.src_h / 2u, 1u);
    if (gid.x >= dw || gid.y >= dh) { return; }
    let x0 = min(gid.x * 2u, params.src_w - 1u);
    let y0 = min(gid.y * 2u, params.src_h - 1u);
    let x1 = min(x0 + 1u, params.src_w - 1u);
    let y1 = min(y0 + 1u, params.src_h - 1u);
    let s = textureLoad(src_r, vec2<i32>(i32(x0), i32(y0)), 0).r
          + textureLoad(src_r, vec2<i32>(i32(x1), i32(y0)), 0).r
          + textureLoad(src_r, vec2<i32>(i32(x0), i32(y1)), 0).r
          + textureLoad(src_r, vec2<i32>(i32(x1), i32(y1)), 0).r;
    textureStore(dst_r, vec2<i32>(gid.xy), vec4<f32>(s * 0.25, 0.0, 0.0, 1.0));
}

// ---------------------------------------------------------------- 8-bit packing

@group(0) @binding(5) var dst_u: texture_storage_2d<r32uint, write>;

@compute @workgroup_size(8, 8)
fn pack_rgba(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.src_w || gid.y >= params.src_h) { return; }
    let v = textureLoad(src_rgba, vec2<i32>(gid.xy), 0);
    var o = v;
    if (params.mode == 1u) {
        o = vec4<f32>(to_srgb(v.x), to_srgb(v.y), to_srgb(v.z), v.w);
    } else if (params.mode >= 2u) {
        var n = unit_normal(v.xyz);
        if (params.flip_y != 0u) {
            n.y = -n.y;
        }
        if (params.mode == 2u) {
            o = vec4<f32>(octa(n), 0.0, 1.0);
        } else {
            o = vec4<f32>(n * 0.5 + vec3<f32>(0.5, 0.5, 0.5), 1.0);
        }
    }
    textureStore(dst_u, vec2<i32>(gid.xy), vec4<u32>(pack4(o), 0u, 0u, 0u));
}

@compute @workgroup_size(8, 8)
fn pack_r(@builtin(global_invocation_id) gid: vec3<u32>) {
    let ow = (params.src_w + 3u) / 4u;
    if (gid.x >= ow || gid.y >= params.src_h) { return; }
    var word = 0u;
    for (var k = 0u; k < 4u; k = k + 1u) {
        let x = gid.x * 4u + k;
        if (x < params.src_w) {
            word = word | (q8(textureLoad(src_r, vec2<i32>(i32(x), i32(gid.y)), 0).r) << (8u * k));
        }
    }
    textureStore(dst_u, vec2<i32>(gid.xy), vec4<u32>(word, 0u, 0u, 0u));
}

// ---------------------------------------------------------------- the surface maps together

@group(0) @binding(6) var in_albedo: texture_2d<f32>;
@group(0) @binding(7) var in_normal: texture_2d<f32>;
@group(0) @binding(8) var in_rough: texture_2d<f32>;
@group(0) @binding(9) var in_metal: texture_2d<f32>;
@group(0) @binding(10) var sum_a: texture_storage_2d<rgba32float, write>;
@group(0) @binding(11) var sum_b: texture_storage_2d<rgba32float, write>;
@group(0) @binding(12) var sum_c: texture_storage_2d<rgba32float, write>;

// src_w x src_h: the strip; mode: the row of level 1 it starts at.
@compute @workgroup_size(8, 8)
fn gather(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.src_w / 2u || gid.y >= params.src_h / 2u) { return; }
    var a = vec4<f32>(0.0);
    var b = vec4<f32>(0.0);
    var c = vec4<f32>(0.0);
    for (var k = 0u; k < 4u; k = k + 1u) {
        let p = vec2<i32>(i32(gid.x * 2u + (k & 1u)), i32(gid.y * 2u + (k >> 1u)));
        let al = textureLoad(in_albedo, p, 0);
        let s = surface_sum(al.xyz, al.w, unit_normal(textureLoad(in_normal, p, 0).xyz), textureLoad(in_rough, p, 0).r,
                            textureLoad(in_metal, p, 0).r);
        a = a + s.a;
        b = b + s.b;
        c = c + s.c;
    }
    let q = vec2<i32>(i32(gid.x), i32(gid.y + params.mode));
    textureStore(sum_a, q, a * 0.25);
    textureStore(sum_b, q, b * 0.25);
    textureStore(sum_c, q, c * 0.25);
}

@group(0) @binding(13) var in_a: texture_2d<f32>;
@group(0) @binding(14) var in_b: texture_2d<f32>;
@group(0) @binding(15) var in_c: texture_2d<f32>;
@group(0) @binding(16) var dst_albedo: texture_storage_2d<rgba32float, write>;
@group(0) @binding(17) var dst_normal: texture_storage_2d<rgba32float, write>;
@group(0) @binding(18) var dst_rough: texture_storage_2d<r32float, write>;
@group(0) @binding(19) var dst_metal: texture_storage_2d<r32float, write>;

@compute @workgroup_size(8, 8)
fn resolve(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.src_w || gid.y >= params.src_h) { return; }
    let p = vec2<i32>(gid.xy);
    let m = surface_maps(SurfaceSum(textureLoad(in_a, p, 0), textureLoad(in_b, p, 0), textureLoad(in_c, p, 0)));
    textureStore(dst_albedo, p, vec4<f32>(m.albedo, m.opacity));
    textureStore(dst_normal, p, vec4<f32>(m.normal, 0.0));
    textureStore(dst_rough, p, vec4<f32>(m.roughness, 0.0, 0.0, 1.0));
    textureStore(dst_metal, p, vec4<f32>(m.metallic, 0.0, 0.0, 1.0));
}
