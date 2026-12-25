// hsv: hue shift, saturation and value multipliers. Perceptual on purpose: linear -> sRGB, HSV
// adjust, -> linear (srgb helpers from common.wgsl). Hue in turns, wraps; saturation clamped to 0..1.
// Mirror: hsv() in patina/tex/reference/colour.py.

fn rgb_to_hsv(c: vec3<f32>) -> vec3<f32> {
    let mx = max(c.r, max(c.g, c.b));
    let mn = min(c.r, min(c.g, c.b));
    let d = mx - mn;
    var h = 0.0;
    if (d > 0.0) {
        if (mx == c.r) {
            h = (c.g - c.b) / d;
        } else if (mx == c.g) {
            h = (c.b - c.r) / d + 2.0;
        } else {
            h = (c.r - c.g) / d + 4.0;
        }
        h = h / 6.0;
        h = h - floor(h);
    }
    var s = 0.0;
    if (mx > 0.0) {
        s = d / mx;
    }
    return vec3<f32>(h, s, mx);
}

fn hsv_to_rgb(c: vec3<f32>) -> vec3<f32> {
    let k = vec3<f32>(1.0, 2.0 / 3.0, 1.0 / 3.0);
    let q = c.x + k;
    let f = abs((q - floor(q)) * 6.0 - 3.0) - 1.0;
    let w = clamp(f, vec3<f32>(0.0), vec3<f32>(1.0));
    return c.z * (vec3<f32>(1.0) * (1.0 - c.y) + w * c.y);
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let p = vec2<i32>(gid.xy);
    let lin = textureLoad(x, p, 0).rgb;
    var h = rgb_to_hsv(linear_to_srgb(lin));
    let hh = h.x + params.hue;
    h = vec3<f32>(hh - floor(hh), clamp(h.y * params.saturation, 0.0, 1.0), h.z * params.value);
    textureStore(out_out, p, vec4<f32>(srgb_to_linear(hsv_to_rgb(h)), 1.0));
}
