// layout: parts at exact places, one laid over the other in the order of the list.
// Mirror and full description: patina/tex/reference/layout.py. table: row 0 = number of parts; 4 rows a part
// (kind, first row, rows, number) (level, up, bevel, cross-section) (colour as a number, -1 = cut, dots, shift x, y) (box round it); then the geometry. Texels.

const CAP: f32 = 0.93;
const CAP0: f32 = 0.36755952;

struct Hit { d: f32, across: f32, uv: vec2<f32>, piece: f32 };

fn ly_box(b: vec4<f32>, P: vec2<f32>) -> Hit {
    let far = max(max(b.x - P.x, P.x - b.z), max(b.y - P.y, P.y - b.w));
    let size = b.zw - b.xy;
    var uv = (P - b.xy) / max(size, vec2<f32>(1e-3));
    if (size.x < size.y) { uv = uv.yx; }
    return Hit(far, uv.y * 2.0 - 1.0, uv, 0.0);
}

fn ly_segments(a: u32, n: u32, P: vec2<f32>) -> Hit {
    var h = Hit(1e9, 0.0, vec2<f32>(0.0), 0.0);
    for (var k = 0u; k < n; k += 3u) {
        let g = table[a + k];
        let r = table[a + k + 1u];
        let e = table[a + k + 2u];
        let ln = max(length(g.zw - g.xy), 1e-6);
        let t = (g.zw - g.xy) / ln;
        let q = P - g.xy;
        let u = dot(q, t);
        let v = -q.x * t.y + q.y * t.x;
        let f = clamp(u / ln, 0.0, 1.0);
        let half = r.x + (r.y - r.x) * f;
        var d = abs(v) - half;
        // an inner corner is no edge: the two pieces share its mitre line
        if (e.z > 0.5) { d = max(d, -u); } else if (u < v * e.x) { continue; }
        if (e.w > 0.5) { d = max(d, u - ln); } else if (u > ln - v * e.y) { continue; }
        if (d < h.d) { h = Hit(d, v / half, vec2<f32>(r.z + (r.w - r.z) * f, 0.5 + 0.5 * v / half), 0.0); }
    }
    return h;
}

fn ly_poly(a: u32, n: u32, P: vec2<f32>) -> Hit {
    var best = 1e18;
    var inside = false;
    var lo = vec2<f32>(1e9);
    var hi = vec2<f32>(-1e9);
    for (var k = 0u; k < n; k++) {
        let g = table[a + k];
        lo = min(lo, g.xy);
        hi = max(hi, g.xy);
        let e = g.zw - g.xy;
        let q = P - g.xy;
        let o = q - e * clamp(dot(q, e) / max(dot(e, e), 1e-9), 0.0, 1.0);
        best = min(best, dot(o, o));
        if (((P.y >= g.y) != (P.y >= g.w)) && ((e.x * q.y - e.y * q.x > 0.0) == (g.w > g.y))) { inside = !inside; }
    }
    let uv = (P - lo) / max(hi - lo, vec2<f32>(1e-3));
    return Hit(sqrt(best) * select(1.0, -1.0, inside), uv.y * 2.0 - 1.0, uv, 0.0);
}

fn ly_dots(a: u32, P: vec2<f32>) -> Hit {
    let g = table[a];
    let c = table[a + 1u];
    let e = g.zw - g.xy;
    let k = floor(clamp(dot(P - g.xy, e) / max(dot(e, e), 1e-9), 0.0, 1.0) * (c.x - 1.0) + 0.5);
    let q = P - (g.xy + e * (k / max(c.x - 1.0, 1.0)));
    let r = length(q);
    return Hit(r - c.y, r / c.y, 0.5 + 0.5 * q / c.y, k);
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let P = vec2<f32>(gid.xy) + 0.5;
    var height = 0.0;
    var mask = 0.0;
    var edge = 0.0;
    var dots = 0.0;
    var id = 0u;
    var uv = vec2<f32>(0.0);
    var paint = vec3<f32>(1.0);
    let rim = max(params.rim, 1.0);
    let count = u32(table[0].x);
    for (var i = 0u; i < count; i++) {
        let bb = table[4u + 4u * i];
        if (P.x < bb.x - 1.0 || P.y < bb.y - 1.0 || P.x > bb.z + 1.0 || P.y > bb.w + 1.0) { continue; }
        let a = table[1u + 4u * i];
        let b = table[2u + 4u * i];
        let c = table[3u + 4u * i];
        let Q = P - c.zw;
        let first = u32(a.y);
        var h: Hit;
        switch (u32(a.x)) {
            case 0u: { h = ly_box(table[first], Q); }
            case 1u: { h = ly_segments(first, u32(a.z), Q); }
            case 2u: { h = ly_poly(first, u32(a.z), Q); }
            default: { h = ly_dots(first, Q); }
        }
        let cover = clamp(0.5 - h.d, 0.0, 1.0);
        if (cover <= 0.0) { continue; }
        let cuts = c.x < 0.0;
        let rgb = select(u32(max(c.x, 0.0)), 0xffffffu, cuts);
        let v = vec3<f32>(vec3<u32>(rgb >> 16u, (rgb >> 8u) & 255u, rgb & 255u)) / 255.0;
        if (cover > 0.02) { paint = select(pow((v + 0.055) / 1.055, vec3<f32>(2.4)), v / 12.92, v <= vec3<f32>(0.04045)); }
        var top = select(b.x, height + b.x, b.y > 0.5);
        if (b.w < 0.5) {
            if (b.z > 0.0) {
                let q = clamp(1.0 + h.d / b.z, 0.0, 1.0);
                top -= (top - height) * q * q / 3.0;             // the edge is broken, not sharp as a knife
            }
        } else {
            let q = clamp(abs(h.across), 0.0, 1.0);
            var f = sqrt(max(1.0 - q * q, 0.0));
            if (b.w > 1.5) { f = (sqrt(max(1.0 - (CAP * q) * (CAP * q), 0.0)) - CAP0) / (1.0 - CAP0); }
            top = height + (top - height) * f;
        }
        height += (clamp(top, 0.0, 1.0) - height) * cover;
        mask = select(mask + (1.0 - mask) * cover, mask * (1.0 - cover), cuts);
        edge += (clamp(1.0 + h.d / rim, 0.0, 1.0) - edge) * cover;
        dots += (c.y - dots) * cover;
        if (cover >= 0.4995) {                                       // an outline through the middle of a texel: the part has it
            id = select(1u + u32(a.w) + u32(h.piece), 0u, cuts);
            uv = clamp(h.uv, vec2<f32>(0.0), vec2<f32>(1.0));
        }
    }
    let p = vec2<i32>(gid.xy);
    textureStore(out_height, p, vec4<f32>(height, 0.0, 0.0, 1.0));
    textureStore(out_mask, p, vec4<f32>(mask, 0.0, 0.0, 1.0));
    textureStore(out_id, p, vec4<u32>(id, 0u, 0u, 0u));
    textureStore(out_edge, p, vec4<f32>(edge * mask, 0.0, 0.0, 1.0));
    textureStore(out_dots, p, vec4<f32>(dots, 0.0, 0.0, 1.0));
    textureStore(out_uv, p, vec4<f32>(uv, 0.0, 0.0));
    textureStore(out_color, p, vec4<f32>(paint, 1.0));
}
