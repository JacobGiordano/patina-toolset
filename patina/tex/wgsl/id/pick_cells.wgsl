// pick_cells: 1 on the chosen cells of a grid, 0 elsewhere. table[id] is 1 for a picked id (built on
// the host: listed cells, then `count` random ones); ids past the table (and 0) give 0.
// Mirror: patina/tex/reference/pick_cells.py.

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let p = vec2<i32>(gid.xy);
    let k = textureLoad(id, p, 0).r;
    var m = 0.0;
    if (k < arrayLength(&table)) {
        m = table[k];
    }
    textureStore(out_mask, p, gray4(m));
}
