// stack_sum_block: per 16 x 16 block, the sums of mask, alpha and visible, and the count of texels
// with alpha above 0.5 -> (sum, sum, sum, count).
// ctx.size = number of blocks. Mirror: stack_stats() in patina/tex/reference/stack.py.

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let n = vec2<i32>(textureDimensions(alpha));
    let base = vec2<i32>(gid.xy) * 16;
    var s = vec3<f32>(0.0);
    var cnt = 0.0;
    for (var j = 0; j < 16; j++) {
        for (var i = 0; i < 16; i++) {
            let q = base + vec2<i32>(i, j);
            if (q.x < n.x && q.y < n.y) {
                let a = textureLoad(alpha, q, 0).r;
                s += vec3<f32>(textureLoad(mask, q, 0).r, a, textureLoad(visible, q, 0).r);
                cnt += select(0.0, 1.0, a > 0.5);
            }
        }
    }
    textureStore(out_dst, vec2<i32>(gid.xy), vec4<f32>(s, cnt));
}
