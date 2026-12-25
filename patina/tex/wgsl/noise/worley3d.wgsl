// worley3d: 3D cellular noise of a position field (metres). scale = cells per metre; one jittered
// point per cell, the 27 cells around the position are searched. f1, f2 = distances to the nearest
// and second nearest point in cell widths, edge = f2 - f1, id = a random gray per nearest cell.
// Not periodic. Mirror: patina/tex/reference/noise3d.py (worley3d).
// #include "lib/noise3d.wgsl"

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let p = vec2<i32>(gid.xy);
    let q = textureLoad(position, p, 0).xyz * params.scale;
    let s = hash_seed(ctx.seed, params.seed);
    let fl = floor(q);
    let i = vec3<i32>(fl);
    var d1 = 1e9;
    var d2 = 1e9;
    var id = 0u;
    for (var dz = -1; dz <= 1; dz++) {
        for (var dy = -1; dy <= 1; dy++) {
            for (var dx = -1; dx <= 1; dx++) {
                let c = i + vec3<i32>(dx, dy, dz);
                let h = hash3(s, bitcast<u32>(c.x), bitcast<u32>(c.y), bitcast<u32>(c.z));
                let j = vec3<f32>(u01(lowbias32(h ^ 0x68e31da4u)), u01(lowbias32(h ^ 0xb5297a4du)),
                                  u01(lowbias32(h ^ 0x1b56c4e9u)));
                let pt = vec3<f32>(c) + 0.5 + (j - 0.5) * params.jitter;
                let e = pt - q;
                let d = sqrt(dot(e, e));
                if (d < d1) {
                    d2 = d1;
                    d1 = d;
                    id = h;
                } else if (d < d2) {
                    d2 = d;
                }
            }
        }
    }
    textureStore(out_f1, p, gray4(d1));
    textureStore(out_f2, p, gray4(d2));
    textureStore(out_edge, p, gray4(d2 - d1));
    textureStore(out_id, p, gray4(u01(id)));
}
