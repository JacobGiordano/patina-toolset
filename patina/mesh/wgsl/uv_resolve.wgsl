// Pass 2 of the UV-space raster (uv_common.wgsl is prepended).

@group(0) @binding(3) var<storage, read> owner_r: array<u32>;
@group(0) @binding(4) var<storage, read> counts_r: array<u32>;
@group(0) @binding(5) var<storage, read> verts: array<vec4<f32>>;   // [2v] = position, [2v+1] = normal

@group(1) @binding(0) var out_position: texture_storage_2d<rgba32float, write>;
@group(1) @binding(1) var out_normal: texture_storage_2d<rgba32float, write>;
@group(1) @binding(2) var out_part: texture_storage_2d<r32uint, write>;
@group(1) @binding(3) var out_material: texture_storage_2d<r32uint, write>;
@group(1) @binding(4) var out_island: texture_storage_2d<r32uint, write>;
@group(1) @binding(5) var out_coverage: texture_storage_2d<r32float, write>;
@group(1) @binding(6) var out_triangle: texture_storage_2d<r32uint, write>;
@group(1) @binding(7) var out_count: texture_storage_2d<r32uint, write>;

@compute @workgroup_size(8, 8)
fn resolve_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P.size.x || gid.y >= P.size.y) {
        return;
    }
    let q = vec2<i32>(gid.xy);
    let idx = gid.y * P.size.x + gid.x;
    let o = owner_r[idx];
    textureStore(out_count, q, vec4<u32>(counts_r[idx], 0u, 0u, 0u));
    if (o == 0u) {
        textureStore(out_position, q, vec4<f32>(0.0));
        textureStore(out_normal, q, vec4<f32>(0.0));
        textureStore(out_part, q, vec4<u32>(0u));
        textureStore(out_material, q, vec4<u32>(0u));
        textureStore(out_island, q, vec4<u32>(0u));
        textureStore(out_coverage, q, vec4<f32>(0.0));
        textureStore(out_triangle, q, vec4<u32>(0u));
        return;
    }
    let t = o - 1u;
    let tri = tris[2u * t];
    let ids = tris[2u * t + 1u];
    // barycentric weights in f32 from the snapped coordinates (exact in f32: below 2^24)
    let inv = 1.0 / f32(FRAC);
    let a = vec2<f32>(uvs[tri.x]) * inv;
    let b = vec2<f32>(uvs[tri.y]) * inv;
    let c = vec2<f32>(uvs[tri.z]) * inv;
    let p = vec2<f32>(f32(gid.x) + 0.5, f32(gid.y) + 0.5);
    let w0 = (c.x - b.x) * (p.y - b.y) - (c.y - b.y) * (p.x - b.x);
    let w1 = (a.x - c.x) * (p.y - c.y) - (a.y - c.y) * (p.x - c.x);
    let w2 = (b.x - a.x) * (p.y - a.y) - (b.y - a.y) * (p.x - a.x);
    let s = w0 + w1 + w2;
    var l = vec3<f32>(1.0 / 3.0);
    if (s != 0.0) {
        l = vec3<f32>(w0, w1, w2) / s;
    }
    let pos = l.x * verts[2u * tri.x].xyz + l.y * verts[2u * tri.y].xyz + l.z * verts[2u * tri.z].xyz;
    var n = l.x * verts[2u * tri.x + 1u].xyz + l.y * verts[2u * tri.y + 1u].xyz + l.z * verts[2u * tri.z + 1u].xyz;
    let ln = length(n);
    if (ln > 0.0) {
        n = n / ln;
    } else {
        n = verts[2u * tri.x + 1u].xyz;
    }
    textureStore(out_position, q, vec4<f32>(pos, 0.0));
    textureStore(out_normal, q, vec4<f32>(n, 0.0));
    textureStore(out_part, q, vec4<u32>(ids.x, 0u, 0u, 0u));
    textureStore(out_material, q, vec4<u32>(ids.y, 0u, 0u, 0u));
    textureStore(out_island, q, vec4<u32>(ids.z, 0u, 0u, 0u));
    textureStore(out_coverage, q, vec4<f32>(1.0, 0.0, 0.0, 0.0));
    textureStore(out_triangle, q, vec4<u32>(o, 0u, 0u, 0u));
}
