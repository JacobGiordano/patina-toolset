// atlas_morph: min (op 0) or max (op 1) over the disc dx^2 + dy^2 <= r^2 (params.r2, texels
// squared; params.radius = ceil(r)), taps on the centre's island only. Gutter passes through.
// Mirror: atlas_morph in patina/tex/reference/atlas.py.
// #include "lib/atlas.wgsl"

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let n = vec2<i32>(ctx.size);
    let p = vec2<i32>(gid.xy);
    let own = textureLoad(island_id, p, 0).r;
    var acc = textureLoad(src, p, 0);
    if (own == 0u) {
        store_dst(p, acc);
        return;
    }
    for (var dy = -params.radius; dy <= params.radius; dy++) {
        for (var dx = -params.radius; dx <= params.radius; dx++) {
            if (f32(dx * dx + dy * dy) > params.r2) { continue; }
            let q = p + vec2<i32>(dx, dy);
            if (atlas_isl(island_id, q, n) == own) {
                let v = textureLoad(src, q, 0);
                if (params.op == 1u) { acc = max(acc, v); } else { acc = min(acc, v); }
            }
        }
    }
    store_dst(p, acc);
}
