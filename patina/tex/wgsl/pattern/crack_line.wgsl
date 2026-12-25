// crack_line: one crack between two points, or one in each of K chosen grid cells, drawn from the host
// table (row 0: nx, ny, K, S; rows 1..nx*ny: slot per cell; then per slot S segments of two rows:
// (ax, ay, bx, by) in cell coordinates and (wa, wb, along_a, along_b)).
// Mirror and full description: patina/tex/reference/crack_line.py.
// #include "lib/crack.wgsl"

const DIST_MAX: f32 = 0.5;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let p = vec2<i32>(gid.xy);
    let w = f32(ctx.size.x);
    let head = table[0];
    let nx = i32(head.x);
    let ny = i32(head.y);
    let S = i32(head.w);
    let wrap = nx == 1 && ny == 1;
    var origin = 0.0;
    if (!wrap && params.align == 0u) { origin = 0.5; }   // align: center (like tiles), edge
    let uv = texel_uv(gid.xy, ctx.size);
    let gx = uv.x * f32(nx) - origin;
    let gy = uv.y * f32(ny) - origin;
    let fx = floor(gx);
    let fy = floor(gy);
    let q = vec2<f32>(gx - fx, gy - fy);
    let cx = wrap_coord(i32(fx), nx);
    let cy = wrap_coord(i32(fy), ny);
    let cell = cy * nx + cx;
    let slot = i32(table[1 + cell].x);

    var depth = 0.0;
    var dist = DIST_MAX;
    var along = 0.0;
    var id = 0u;
    if (slot >= 0) {
        id = u32(cell) + 1u;
        // a strip (material(tile="x")) clamps y: the crack wraps across only
        let strip = wrap_coord_y(-1, 2) == 0;
        var oy0 = 0;
        var oy1 = 0;
        var ox0 = 0;
        var ox1 = 0;
        if (wrap) {
            ox0 = -1;
            ox1 = 1;
            if (!strip) {
                oy0 = -1;
                oy1 = 1;
            }
        }
        let sc = vec2<f32>(1.0 / f32(nx), 1.0 / f32(ny));
        let k = 2.0 * params.rough;
        let key = hash_seed(hash_seed(ctx.seed, params.seed), u32(177 + slot));
        let pieces = ck_pieces(params.width, w);
        var qb = q;                                                // the crooked centre line
        var hwm = 0.5 * params.width;
        var wall_a = vec2<f32>(1.0, 0.0);
        var wall_b = vec2<f32>(1.0, 0.0);
        if (k > 0.0) {
            let run = max(length((params.end - params.start) * sc), 0.02);
            let f = clamp(i32(16.0 / run + 0.5), 8, 512);
            qb = q + k * run * (0.008 + 0.028 * params.wiggle) * ck_bend(key, uv, f, w) / sc;
            hwm = hwm * ck_open(key, uv, max(f / 4, 2), k, w);
            wall_a = ck_wall(hash_seed(key, 1u), uv, pieces, k, w);
            wall_b = ck_wall(hash_seed(key, 2u), uv, pieces, k, w);
        }
        let base = 1 + nx * ny + 2 * slot * S;
        var dis = 1.0e30;
        for (var j = 0; j < S; j = j + 1) {
            let r0 = table[base + 2 * j];
            let r1 = table[base + 2 * j + 1];
            for (var oy = oy0; oy <= oy1; oy = oy + 1) {
                for (var ox = ox0; ox <= ox1; ox = ox + 1) {
                    let a = vec2<f32>(r0.x + f32(ox), r0.y + f32(oy));
                    let b = vec2<f32>(r0.z + f32(ox), r0.w + f32(oy));
                    let e = (b - a) * sc;
                    let v = (qb - a) * sc;
                    let ee = e.x * e.x + e.y * e.y;
                    let t = clamp((v.x * e.x + v.y * e.y) / max(ee, 1e-12), 0.0, 1.0);
                    let dd = v - t * e;
                    let d = sqrt(dd.x * dd.x + dd.y * dd.y);
                    var wf = r1.x + (r1.y - r1.x) * t;
                    let left = (e.x * dd.y - e.y * dd.x) >= 0.0;
                    if (params.spall > 0.0) {
                        let side_b = select(2u, 1u, left);
                        let cs = hash_seed(hash_seed(ctx.seed, params.seed), u32(77 + slot));
                        let pos_s = (f32(j) + t) * 3.0;
                        let pi0 = u32(floor(pos_s));
                        let pfr = pos_s - floor(pos_s);
                        let c0 = u01(hash3(cs, side_b, pi0, 1u));
                        let c1 = u01(hash3(cs, side_b, pi0 + 1u, 1u));
                        let ch = c0 + (c1 - c0) * pfr;
                        wf = wf * max(0.25, 1.0 + params.spall * (ch * 1.6 - 0.55));
                    }
                    let la = r1.z + (r1.w - r1.z) * t;
                    let val = ck_broken(d * w, hwm * wf, select(wall_b, wall_a, left));
                    if (val > depth) {
                        depth = val;
                        along = la;
                    }
                    dis = min(dis, d);
                }
            }
        }
        dist = min(dis, DIST_MAX);
        if (k > 0.0) { depth = clamp(depth * ck_grit(key, uv, pieces, k, w), 0.0, 1.0); }
    }
    textureStore(out_depth, p, gray4(depth));
    textureStore(out_dist, p, gray4(dist));
    textureStore(out_along, p, gray4(along));
    textureStore(out_id, p, vec4<u32>(id, 0u, 0u, 0u));
}
