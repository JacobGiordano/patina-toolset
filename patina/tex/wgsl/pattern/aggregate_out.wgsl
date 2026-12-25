// aggregate, last pass: the binder between the stones, the sockets of lost ones and open cracks. Mirror: patina/tex/reference/aggregate.py.
// #include "lib/fractal.wgsl"

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let p = vec2<i32>(gid.xy);
    let uv = texel_uv(gid.xy, ctx.size);
    let W = f32(ctx.size.x);
    let s = textureLoad(state, p, 0);
    let key = hash_seed(ctx.seed, params.seed);
    var stand = params.proud;
    if (params.has_expose == 1u) { stand = stand * clamp(textureLoad(expose, p, 0).r, 0.0, 1.0); }
    var g = 0.0;
    if (params.has_gone == 1u) { g = clamp(textureLoad(gone, p, 0).r, 0.0, 1.0); }
    let r = abs(s.w);
    let kept = s.w > 0.0;
    // stones that touch keep a thin seam between them
    let d = max(s.x, 0.06 * r + 0.15 - 0.5 * (s.y - s.x));
    let cover = clamp(0.5 - d, 0.0, 1.0);
    // the binder: sand and bitumen, cement, resin
    let grain = fr_noise(hash_seed(key, 5u), uv, clamp(i32(1.2 * W / params.smallest), 2, 1024), 4, 0.8, W);
    let lump = fr_noise(hash_seed(key, 6u), uv, clamp(i32(0.35 * W / params.size), 2, 1024), 4, 0.6, W);
    let fine = min(params.smallest, 0.5 * params.size);
    var b = fine * (0.15 + 0.85 * params.rough) * (0.9 * grain + 0.5 * lump * stand);
    var h = b;
    var stone = 0.0;
    var hole = 0.0;
    if (kept) {
        let rise = (s.z - lump * 0.35 * stand * r) / (0.10 * r + 0.25);          // where the binder lies over the stone's low side it hides it
        stone = cover * clamp(1.0 + rise, 0.0, 1.0);
        h = b + (s.z - b) * stone;
    } else if (r > 0.0) {
        let bowl = fr_smooth(0.35, -0.75 * r, d + 0.5 * r * grain);
        hole = bowl * 0.65;
        h = b - bowl * params.depth * r * (1.1 + 0.5 * lump);
    }
    // an open crack: the binder goes first, so a hairline runs round the stones; one that holds stands in it until it is right in the middle
    // (silt: loose grit on its floor, more in some places than in others)
    let silt = fr_noise(hash_seed(key, 7u), uv, clamp(i32(0.12 * W / params.size), 2, 1024), 6, 0.72, W);
    let part = fr_smooth(0.30 + 0.45 * stone, 0.65 + 0.30 * stone, g + 0.4 * silt * (1.0 - stone));
    let floor_ = -params.depth * params.size * clamp(0.85 - 1.7 * silt, 0.3, 1.2);
    h = h + (floor_ - h) * part;
    hole = max(hole, part * clamp(0.9 - 1.3 * silt, 0.45, 1.0));
    stone = stone * (1.0 - part);
    textureStore(out_height, p, gray4(clamp(0.6 + 0.5 * h / params.size, 0.0, 1.0)));
    textureStore(out_stone, p, gray4(stone));
    textureStore(out_hole, p, gray4(hole));
    textureStore(out_id, p, vec4<u32>(select(0u, textureLoad(ident, p, 0).r, kept && stone > 0.0), 0u, 0u, 0u));
}
