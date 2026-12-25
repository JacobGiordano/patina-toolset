// weather, pass 1: what the height says at each texel. Mirror: geo() in patina/tex/reference/weather.py.
// b1, b2 = the height blurred over scale and 5 x scale. dst = (small hollows, broad hollows, overhang above, |h - b2|),
// all in height units.

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let p = vec2<i32>(gid.xy);
    let n = vec2<i32>(ctx.size);
    let h = textureLoad(height, p, 0).r;
    let l = textureLoad(b1, p, 0).r;
    let g = textureLoad(b2, p, 0).r;
    // a ledge: the ground stays back below it. A joint does not count: the next brick comes as far forward as the one above
    let above = textureLoad(b1, wrap_coord2_p2(p - vec2<i32>(0, params.step), n), 0).r;
    let below = max(textureLoad(b1, wrap_coord2_p2(p + vec2<i32>(0, 2 * params.step), n), 0).r, textureLoad(b1, wrap_coord2_p2(p + vec2<i32>(0, 4 * params.step), n), 0).r);
    textureStore(out_dst, p, vec4<f32>(l - h, g - l, max(above - max(l, below), 0.0), abs(h - g)));
}
