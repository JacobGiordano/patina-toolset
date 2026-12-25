// stone_faces: pieces too small to be a stone (slivers and stray texels that some layouts leave) are given to the nearest real one.
// smallest, narrowest: the longer and the shorter side a piece must have, texels.
// step 0: dst = 1 on every texel that may stay. step 1: tidy = the ids without the crumbs. Mirror: patina/tex/reference/stone_faces.py.

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let p = vec2<i32>(gid.xy);
    let b = textureLoad(reach, p, 0);
    let me = textureLoad(pieces, p, 0).r;
    let keep = me == 0u || (max(b.x + b.z, b.y + b.w) + 1.0 >= params.smallest && min(b.x + b.z, b.y + b.w) + 1.0 >= params.narrowest);
    let q = vec2<i32>(textureLoad(near, p, 0).rg);
    textureStore(out_dst, p, gray4(select(0.0, 1.0, keep)));
    textureStore(out_tidy, p, vec4<u32>(select(textureLoad(pieces, max(q, vec2<i32>(0)), 0).r, me, keep || q.x < 0), 0u, 0u, 0u));
}
