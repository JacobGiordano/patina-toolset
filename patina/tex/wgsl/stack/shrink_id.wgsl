// shrink_id: the id most of the factor x factor texels have, the first in reading order when several do. Ids are never averaged.
// ctx.size is the size of the output. Mirror: node_shrink_id() in patina/tex/reference/surface.py.

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let k = i32(params.factor);
    let p = vec2<i32>(gid.xy);
    var best = 0u;
    var most = 0;
    for (var a = 0; a < k * k; a++) {
        let id = textureLoad(x, p * k + vec2<i32>(a % k, a / k), 0).r;
        var n = 0;
        for (var b = a; b < k * k; b++) {
            if (textureLoad(x, p * k + vec2<i32>(b % k, b / k), 0).r == id) { n++; }
        }
        if (n > most) {
            most = n;
            best = id;
        }
    }
    textureStore(out_out, p, vec4<u32>(best, 0u, 0u, 0u));
}
