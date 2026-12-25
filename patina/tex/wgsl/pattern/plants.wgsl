// plants: small plants seen from above. The host grew them out of curved parts and sorted these into a grid (table: two cells a
// row (start, length, start, length); the lists of parts, four a row; the parts, six rows each).
// Mirror and full description: patina/tex/reference/plants.py. Lengths in tile widths.

fn curve(q1: vec2<f32>, q2: vec2<f32>, t: f32) -> vec2<f32> {
    return 2.0 * t * (1.0 - t) * q1 + t * t * q2;
}

fn along(q1: vec2<f32>, q2: vec2<f32>, t: f32) -> vec2<f32> {
    return 2.0 * (1.0 - 2.0 * t) * q1 + 2.0 * t * q2;
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let p = vec2<i32>(gid.xy);
    let uv = texel_uv(gid.xy, ctx.size);
    let g = params.cells;
    let c = min(vec2<u32>(uv * f32(g)), vec2<u32>(g - 1u));
    let cell = c.y * g + c.x;
    let row = table[cell / 2u];
    let head = select(row.xy, row.zw, cell % 2u == 1u);
    var rank = 0.0;                 // a part that covers half the texel or more counts by its height, the others by how much they cover
    var height = 0.0;
    var leaf = 1.0;                 // the share of the texel that every part leaves open
    var stem = 1.0;
    var hit = 0u;
    var kind = 0.0;
    var local = vec2<f32>(0.0);
    var tip = 0.0;
    var dry = 0.0;
    var plant = 0u;
    let texel = 1.0 / f32(ctx.size.x);
    for (var k = u32(head.x); k < u32(head.x + head.y); k++) {
        let at = params.parts + 6u * u32(table[params.list + k / 4u][k % 4u]);
        let a = table[at];
        let b = table[at + 1u];
        var d = uv - a.xy;
        let turns = floor(d + 0.5);
        d = d - turns;
        let q1 = a.zw;
        let q2 = b.xy;
        var t = clamp(dot(d, q2) / max(dot(q2, q2), 1e-12), 0.0, 1.0);
        for (var i = 0; i < 3; i++) {                               // nearest point of the curve
            let T = along(q1, q2, t);
            t = clamp(t - dot(curve(q1, q2, t) - d, T) / max(dot(T, T), 1e-12), 0.0, 1.0);
        }
        let e = d - curve(q1, q2, t);
        let foot = 0.55 + 0.45 * min(4.0 * t, 1.0);
        var half = 1.0;
        if (b.w == 1.0) {
            half = foot * (1.0 - t * t * t);
        } else if (b.w == 2.0) {
            let x = t * sqrt(t);                                    // leaves are widest past the middle
            half = sqrt(max(4.0 * x * (1.0 - x), 0.0)) + 0.10 * (1.0 - t);
        } else if (b.w == 3.0) {
            half = foot;
        }
        half = max(b.z * half, 1e-9);
        let wide = half / texel;
        var cover = clamp(0.5 + wide - sqrt(dot(e, e)) / texel, 0.0, 1.0);
        if (wide < 0.5) { cover *= 2.0 * wide / ((0.5 + wide) * (0.5 + wide)); }          // so that the area stays right
        if (cover <= 0.004) { continue; }
        let o = table[at + 4u];
        if (params.has_density == 1u) {
            let full = vec2<f32>(ctx.size);
            let there = min(vec2<i32>(stamp_home(o.xy * full, turns + floor(a.xy - o.xy + 0.5), full)), vec2<i32>(ctx.size) - 1);   // the root
            if (o.z >= textureLoad(density, there, 0).r) { continue; }
        }
        if (b.w == 0.0) { stem *= 1.0 - cover; } else { leaf *= 1.0 - cover; }
        let T = along(q1, q2, t);
        let v = clamp((T.x * e.y - T.y * e.x) / sqrt(max(dot(T, T), 1e-12)) / half, -1.0, 1.0);
        let zs = table[at + 2u];
        let m = table[at + 3u];
        let z = (1.0 - t) * (1.0 - t) * zs.x + 2.0 * t * (1.0 - t) * zs.y + t * t * zs.z;
        var profile = zs.w * v + m.x * (abs(v) - 0.35 * v * v);
        if (b.w == 0.0) { profile = m.x * sqrt(max(1.0 - v * v, 0.0)); }
        let r = select(cover, 2.0 + z + profile, cover >= 0.5);
        if (r <= rank) { continue; }
        rank = r;
        let low = max(z, 0.0);                                      // pressed flat: see the mirror
        height = 0.5 * low / (1.0 + low / (6.0 * params.unit)) + 0.8 * profile;
        hit = u32(m.y);
        plant = u32(m.z);
        kind = b.w;
        local = vec2<f32>(t, 0.5 + 0.5 * v);
        tip = m.w + (o.w - m.w) * t;
        let old = table[at + 5u];
        dry = old.x + (old.y - old.x) * t;
    }
    leaf = 1.0 - leaf;
    stem = 1.0 - stem;
    if (kind == 0.0) { leaf = min(leaf, 1.0 - stem); } else { stem = min(stem, 1.0 - leaf); }
    textureStore(out_height, p, gray4(clamp(height, 0.0, 1.0)));
    textureStore(out_leaf, p, gray4(leaf));
    textureStore(out_stem, p, gray4(stem));
    textureStore(out_id, p, vec4<u32>(hit, 0u, 0u, 0u));
    textureStore(out_plant, p, vec4<u32>(plant, 0u, 0u, 0u));
    textureStore(out_uv, p, vec4<f32>(local, 0.0, 0.0));
    textureStore(out_tip, p, gray4(tip));
    textureStore(out_dry, p, gray4(dry));
}
