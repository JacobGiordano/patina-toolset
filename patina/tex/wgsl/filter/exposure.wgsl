// exposure: one round of wear. What stands above its surroundings (blurred) wears down, in proportion to how far it
// stands out and to how soft it is (channel b of soft). Mirror: the loop
// "2 exposure" in patina/tex/reference/masonry.py.

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let p = vec2<i32>(gid.xy);
    let h = textureLoad(height, p, 0).r;
    let out = h - params.strength * textureLoad(soft, p, 0).b * max(h - textureLoad(around, p, 0).r, 0.0);
    textureStore(out_dst, p, gray4(out));
}
