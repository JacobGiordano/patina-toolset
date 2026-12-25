// hist_reduce: sums the histograms of 2 x 2 neighbouring blocks. ctx.size = output texels
// (16 x the output block count); texel (block * 16 + bin) = sum of the children's same bin.
// Mirror: histogram() in patina/tex/reference/histogram.py (the sum is exact).

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let nb = vec2<i32>(textureDimensions(src)) / 16;
    let p = vec2<i32>(gid.xy);
    let block = p / 16;
    let inner = p % 16;
    var s = 0u;
    for (var j = 0; j < 2; j++) {
        for (var i = 0; i < 2; i++) {
            let child = block * 2 + vec2<i32>(i, j);
            if (child.x < nb.x && child.y < nb.y) {
                s = s + textureLoad(src, child * 16 + inner, 0).r;
            }
        }
    }
    textureStore(out_dst, p, vec4<u32>(s, 0u, 0u, 0u));
}
