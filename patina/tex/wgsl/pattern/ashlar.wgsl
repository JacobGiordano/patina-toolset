// ashlar: stone blocks in courses of different heights, blocks of different lengths in each course.
// Mirror: patina/tex/reference/ashlar.py. gap, bevel and corner arrive in texels.
// table[0..count.y] = course borders in tile fractions down the tile (table[0] = 0, table[count.y] = 1),
// built on the host from the seeds (course_var). Courses start at the image's top edge.
// Each course: count.x blocks on average; block k ends at k + 0.5 + offset (slot units, as planks), the
// course shifted by row_offset x (odd course - 1/2) slots. size_var / corner / wear as in tiles.
// #include "lib/wear.wgsl"

fn ash_off(sb: u32, k: i32, cx: i32, j: i32, lv: f32) -> f32 {
    let hh = u01(hash2(sb, u32(wrap_coord(k, cx)), u32(j)));
    return (hh - 0.5) * lv;
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let W = f32(ctx.size.x);
    let H = f32(ctx.size.y);
    let uv = texel_uv(gid.xy, ctx.size);
    let cx = params.count.x;
    let cy = params.count.y;
    let s = hash_seed(ctx.seed, params.seed);
    // which course: the last border at or above this texel (exact compares on the texel centre)
    var j = 0;
    for (var k = 1; k < cy; k = k + 1) {
        if (uv.y >= table[k]) { j = k; }
    }
    let b0 = table[j];
    let b1 = table[j + 1];
    let fy = (uv.y - b0) / (b1 - b0);
    let sw = W / f32(cx);
    let sh = H * (b1 - b0);
    let lv = params.length_var;
    let sb = hash_seed(s, 1u);
    let xp = uv.x * f32(cx) - params.row_offset * (f32(j & 1) - 0.5);
    let k0 = i32(floor(xp));
    let c0 = xp - (f32(k0) + 0.5);
    let e0 = ash_off(sb, k0, cx, j, lv);
    var board = k0;
    var dl = 0.0;
    var dr = 0.0;
    var span = 0.0;
    if (c0 >= e0) {
        board = k0 + 1;
        let e1 = ash_off(sb, k0 + 1, cx, j, lv);
        dl = c0 - e0;
        dr = (1.0 - c0) + e1;
        span = 1.0 + (e1 - e0);
    } else {
        let em = ash_off(sb, k0 - 1, cx, j, lv);
        dl = (c0 + 1.0) - em;
        dr = e0 - c0;
        span = 1.0 + (e0 - em);
    }
    let i = wrap_coord(board, cx);
    let fx = dl / span;
    var dx = min(dl, dr) * sw;
    var dy = min(fy, 1.0 - fy) * sh;
    var hm = 0.5 * min((1.0 - lv) * sw, sh);
    if (params.size_var > 0.0) {
        let sv = hash_seed(s, 3u);
        let mx = 0.5 * params.size_var * sw;
        let my = 0.5 * params.size_var * sh;
        let al = mx * u01(hash3(sv, u32(i), u32(j), 0u));
        let ar = mx * u01(hash3(sv, u32(i), u32(j), 1u));
        let at = my * u01(hash3(sv, u32(i), u32(j), 2u));
        let ab = my * u01(hash3(sv, u32(i), u32(j), 3u));
        dx = min(dl * sw - al, dr * sw - ar);
        dy = min(fy * sh - at, (1.0 - fy) * sh - ab);
        hm = 0.5 * min((1.0 - lv) * sw - al - ar, sh - at - ab);
    }
    var d = min(dx, dy);
    let g = 0.5 * params.gap;
    if (params.corner > 0.0) {
        let rc = min(params.corner, max(hm - g, 0.0)) + g;
        let q = vec2<f32>(rc - dx, rc - dy);
        if (q.x > 0.0 && q.y > 0.0) {
            d = rc - length(q);
        }
    }
    var worn = vec3<f32>(d, params.bevel, 0.0);
    if (params.wear > 0.0) {
        worn = wr_piece(hash2(hash_seed(s, 9u), u32(i), u32(j)), uv, vec2<f32>(fx, fy) - 0.5, d, max(dx, dy), min(span * sw, sh),
                        params.bevel, 2.0 * params.wear, W);
    }
    let din = worn.x - g;
    let be = max(min(max(worn.y, 1.0), hm - g), 1e-4);
    let kk = clamp(din / be, 0.0, 1.0);
    let prof = kk * kk * (3.0 - 2.0 * kk);
    let top = 1.0 - params.height_var * u01(hash2(s, u32(i), u32(j)));
    let p = vec2<i32>(gid.xy);
    textureStore(out_height, p, gray4(prof * top * (1.0 - worn.z)));
    textureStore(out_id, p, vec4<u32>(u32(1 + j * cx + i), 0u, 0u, 0u));
    textureStore(out_edge, p, gray4(1.0 - prof));
    textureStore(out_uv, p, vec4<f32>(fx, fy, 0.0, 0.0));
    textureStore(out_parity, p, gray4(f32(u32(i + j) % 2u)));
}
