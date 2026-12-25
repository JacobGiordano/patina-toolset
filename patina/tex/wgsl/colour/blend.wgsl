// blend: image-editor blend modes, per channel. a = base, b = top; the result goes over the base
// with k = opacity * mask: base * (1 - k) + blended * k. Polymorphic (Gray or Color -> the wider).
// Modes (index = Enum order): 0 normal, 1 add, 2 subtract, 3 multiply, 4 screen, 5 overlay,
// 6 soft_light (W3C compositing formula), 7 min, 8 max, 9 difference.
// Mirror: blend() in patina/tex/reference/colour.py.

fn soft_d(a: f32) -> f32 {
    if (a <= 0.25) {
        return ((16.0 * a - 12.0) * a + 4.0) * a;
    }
    return sqrt(max(a, 0.0));
}

fn blend1(a: f32, b: f32) -> f32 {
    switch params.mode {
        case 0u: { return b; }
        case 1u: { return a + b; }
        case 2u: { return a - b; }
        case 3u: { return a * b; }
        case 4u: { return 1.0 - (1.0 - a) * (1.0 - b); }
        case 5u: {
            if (a <= 0.5) { return 2.0 * a * b; }
            return 1.0 - 2.0 * (1.0 - a) * (1.0 - b);
        }
        case 6u: {
            if (b <= 0.5) { return a - (1.0 - 2.0 * b) * a * (1.0 - a); }
            return a + (2.0 * b - 1.0) * (soft_d(a) - a);
        }
        case 7u: { return min(a, b); }
        case 8u: { return max(a, b); }
        default: { return abs(a - b); }
    }
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let p = vec2<i32>(gid.xy);
    let a = fetch_base(p);
    let b = fetch_top(p);
    var k = params.opacity;
    if (params.has_mask == 1u) {
        k = k * fetch_mask(p).x;
    }
    let f = vec4<f32>(blend1(a.x, b.x), blend1(a.y, b.y), blend1(a.z, b.z), 1.0);
    store_out(p, a * (1.0 - k) + f * k);
}
