// crack_open, first pass: the drawn lines as seeds for the distance field, and how wide each is to open (the largest value round a
// texel, so that the soft edge of a line counts like its middle). Mirror: patina/tex/reference/crack_open.py.
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let p = vec2<i32>(gid.xy);
    let n = vec2<i32>(ctx.size);
    var top = 0.0;
    for (var dy = -2; dy <= 2; dy++) {
        for (var dx = -2; dx <= 2; dx++) { top = max(top, load_wrapped(line, p + vec2<i32>(dx, dy), n).r); }
    }
    top = clamp(top, 0.0, 1.0);
    let v = textureLoad(line, p, 0).r;
    textureStore(out_wide, p, gray4(top));
    textureStore(out_dst, p, vec4<f32>(select(vec2<f32>(-1.0), vec2<f32>(p), v >= 0.08 && v >= 0.5 * top), 0.0, 0.0));
}
