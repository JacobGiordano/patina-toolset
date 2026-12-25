// stack_sum_reduce: 2 x 2 sums of stack_sum_block records; ctx.size = output size (ceil(n / 2)).
// Mirror: stack_stats() in patina/tex/reference/stack.py.

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let n = vec2<i32>(textureDimensions(src));
    var s = vec4<f32>(0.0);
    for (var j = 0; j < 2; j++) {
        for (var i = 0; i < 2; i++) {
            let q = vec2<i32>(gid.xy) * 2 + vec2<i32>(i, j);
            if (q.x < n.x && q.y < n.y) {
                s += textureLoad(src, q, 0);
            }
        }
    }
    textureStore(out_dst, vec2<i32>(gid.xy), s);
}
