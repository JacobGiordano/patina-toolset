// tiles: shared kernel of the tiles and hex nodes.
// Mirror: patina/tex/reference/tiles.py (layout notes there).
// params.arrangement: 0 rect, 1 hex. gap and bevel in texels.
// params.origin (rect only): 0.5 = borders half a cell in from the image edge (the default),
// 0 = tiles(align="edge"), cell borders on the image edge.
// params.row_jitter, size_var, corner (rect only, 0 elsewhere): random shift per row (cells), random
// inset of each tile side (up to size_var x half a cell), rounded tile corners (radius, texels).
// params.wear: worn edges and faces, lib/wear.wgsl (0 = exact).
// #include "lib/wear.wgsl"

const PITCH: f32 = 0.8660254;

struct TileHit {
    i: i32,
    j: i32,
    d: f32,        // distance to the nearest tile border, texels
    e: f32,        // distance along that border to the next corner, texels
    hm: f32,       // largest inner half-size, texels (bevel cap)
    uv: vec2<f32>,
};

fn tile_rect(u: f32, v: f32, cx: i32, cy: i32, W: f32, H: f32, s: u32) -> TileHit {
    let yr = v * f32(cy) + params.origin;
    let jr = floor(yr);
    let fy = yr - jr;
    let j = wrap_coord(i32(jr), cy);
    let sw = W / f32(cx);
    let sh = H / f32(cy);
    let r = params.row_offset;
    var o = params.origin - 0.5 * r + r * f32(j & 1);
    if (params.row_jitter > 0.0) {
        o = o + params.row_jitter * (u01(hash2(hash_seed(s, 2u), u32(j), 0u)) - 0.5);
    }
    let xr = u * f32(cx) - o;
    let ir = floor(xr);
    let fx = xr - ir;
    let i = wrap_coord(i32(ir), cx);
    var dx = min(fx, 1.0 - fx) * sw;
    var dy = min(fy, 1.0 - fy) * sh;
    var hm = 0.5 * min(sw, sh);
    if (params.size_var > 0.0) {
        // each side moves in by its own random share of half a cell: smaller, off-centre tiles
        let sv = hash_seed(s, 3u);
        let mx = 0.5 * params.size_var * sw;
        let my = 0.5 * params.size_var * sh;
        let al = mx * u01(hash3(sv, u32(i), u32(j), 0u));
        let ar = mx * u01(hash3(sv, u32(i), u32(j), 1u));
        let at = my * u01(hash3(sv, u32(i), u32(j), 2u));
        let ab = my * u01(hash3(sv, u32(i), u32(j), 3u));
        dx = min(fx * sw - al, (1.0 - fx) * sw - ar);
        dy = min(fy * sh - at, (1.0 - fy) * sh - ab);
        hm = 0.5 * min(sw - al - ar, sh - at - ab);
    }
    var d = min(dx, dy);
    if (params.corner > 0.0) {
        // rounded face corners: a circle of radius rc around the point rc in from both face edges
        let g = 0.5 * params.gap;
        let rc = min(params.corner, max(hm - g, 0.0)) + g;
        let q = vec2<f32>(rc - dx, rc - dy);
        if (q.x > 0.0 && q.y > 0.0) {
            d = rc - length(q);
        }
    }
    return TileHit(i, j, d, max(dx, dy), hm, vec2<f32>(fx, fy));
}

// Hexagon cell choice in integers, so ties (texels exactly on a hexagon edge or vertex) resolve the
// same on every device: positions are exact rationals of the texel centre, X = u * cx = Xn / (2n)
// and rowf = v * cye = Rn / (2n), with n the (square, power-of-two) tile size. The two candidate
// rows j0 and j0 + 1 are compared by 8N x max(|dxc|, |dxc| / 2 + 3/4 |drow|) (PITCH^2 = 3/4), and
// the lower row wins a tie. Distances and uv are then float maths of the exact offsets.
fn tile_hex(x: i32, y: i32, n: i32, cx: i32, cy: i32) -> TileHit {
    let cye = cy + (cy & 1);
    let N = 2 * n;
    let Xn = (2 * x + 1) * cx;
    let Rn = (2 * y + 1) * cye;
    let j0 = Rn / N;                               // both non-negative: floor
    var bm = 0;
    var bi = 0;
    var bj = 0;
    var bdx = 0;
    var bdr = 0;
    for (var dj = 0; dj < 2; dj = dj + 1) {
        let jj = j0 + dj;
        let drn = Rn - jj * N;                     // rowf - jj = drn / N, in (-N, N)
        let xo4 = 4 * Xn - (1 + 2 * (jj & 1)) * N; // (X - off) x 4N, off = 1/4 or 3/4
        let num = xo4 + 2 * N;                     // (X - off + 1/2) x 4N, > -4N
        let ii = select(num / (4 * N), -1, num < 0);
        let dxn = xo4 - ii * 4 * N;                // dxc = dxn / 4N, in [-2N, 2N)
        let a = abs(dxn);
        let met = max(2 * a, a + 6 * abs(drn));
        if (dj == 0 || met < bm) {
            bm = met;
            bi = ii;
            bj = jj;
            bdx = dxn;
            bdr = drn;
        }
    }
    let sx = f32(n) / f32(cx);
    let sy = f32(n) / (f32(cye) * PITCH);
    let bdxf = f32(bdx) / f32(4 * N);
    let bdyf = (f32(bdr) / f32(N)) * PITCH;
    let a = abs(bdxf);
    let b = abs(bdyf);
    let f2 = 1.0 / sqrt((0.5 / sx) * (0.5 / sx) + (PITCH / sy) * (PITCH / sy));
    let d1 = (0.5 - a) * sx;
    let d2 = (0.5 - (0.5 * a + PITCH * b)) * f2;
    return TileHit(wrap_coord(bi, cx), wrap_coord(bj, cye), min(d1, d2), max(d1, d2), 0.5 * min(sx, f2),
                   vec2<f32>(0.5 + bdxf, 0.5 + bdyf * PITCH));
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let W = f32(ctx.size.x);
    let H = f32(ctx.size.y);
    // tiles(column_offset=): the row layout with x and y swapped (square textures); count arrives swapped
    var gxy = gid.xy;
    if (params.transpose == 1u) { gxy = gid.yx; }
    let uv = texel_uv(gxy, ctx.size);
    let cx = params.count.x;
    let cy = params.count.y;
    let s = hash_seed(ctx.seed, params.seed);
    var t: TileHit;
    if (params.arrangement == 0u) {
        t = tile_rect(uv.x, uv.y, cx, cy, W, H, s);
    } else {
        t = tile_hex(i32(gid.x), i32(gid.y), i32(ctx.size.x), cx, cy);
    }
    let g = 0.5 * params.gap;
    var worn = vec3<f32>(t.d, params.bevel, 0.0);
    if (params.wear > 0.0) {
        worn = wr_piece(hash2(hash_seed(s, 9u), u32(t.i), u32(t.j)), uv, t.uv - 0.5, t.d, t.e, 2.0 * t.hm, params.bevel,
                        2.0 * params.wear, W);
    }
    let din = worn.x - g;
    let be = max(min(max(worn.y, 1.0), t.hm - g), 1e-4);
    let k = clamp(din / be, 0.0, 1.0);
    let prof = k * k * (3.0 - 2.0 * k);
    let top = 1.0 - params.height_var * u01(hash2(s, u32(t.i), u32(t.j)));
    let p = vec2<i32>(gid.xy);
    textureStore(out_height, p, gray4(prof * top * (1.0 - worn.z)));
    var id = u32(1 + t.j * cx + t.i);
    var tuv = t.uv;
    if (params.transpose == 1u) {
        id = u32(1 + t.i * cy + t.j);   // t.i is the row, t.j the column; count[0] = cy here
        tuv = t.uv.yx;
    }
    textureStore(out_id, p, vec4<u32>(id, 0u, 0u, 0u));
    textureStore(out_edge, p, gray4(1.0 - prof));
    textureStore(out_uv, p, vec4<f32>(tuv, 0.0, 0.0));
    textureStore(out_parity, p, gray4(f32(u32(t.i + t.j) % 2u)));
}
