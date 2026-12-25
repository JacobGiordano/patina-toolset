// peel_off, pass 3: gone where the field lies above its quantile lv, with a border one texel wide. Mirror: patina/tex/reference/peel_off.py.

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let p = vec2<i32>(gid.xy);
    let n = vec2<i32>(ctx.size);
    let f = textureLoad(src, p, 0).r;
    let g = 0.5 * vec2<f32>(load_wrapped(src, p + vec2<i32>(1, 0), n).r - load_wrapped(src, p - vec2<i32>(1, 0), n).r,
                            load_wrapped(src, p + vec2<i32>(0, 1), n).r - load_wrapped(src, p - vec2<i32>(0, 1), n).r);
    let cut = textureLoad(lv, vec2<i32>(0, 0), 0).x;
    textureStore(out_dst, p, gray4(select(0.0, clamp((f - cut) / max(length(g), 1e-4) + 0.5, 0.0, 1.0), params.amount > 0.0)));
}
