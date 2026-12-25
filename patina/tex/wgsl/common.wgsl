// patina common WGSL helpers. Concatenated in front of every node shader
// (after rng.wgsl, before the generated Ctx/Params/bindings), so these
// functions cannot reference ctx, params or any binding: pass them in.
// Conventions: docs/internals.md section 3.2 (texel (0,0) top-left, y down,
// texel centres at +0.5).

// Periodic integer coordinate in [0, n) (floor modulo; n > 0).
// Only unsigned % on non-negative operands: signed % with a negative dividend
// gives wrong results on the NVIDIA Vulkan driver (RTX 5080, 2026-12: -1 % 6 = 3,
// as if unsigned), while i32 division is right. A negative p maps through
// n - 1 - ((-p - 1) % n), which is exact for every i32 (no overflow at i32 min).
// Do not write ((p % n) + n) % n in node shaders: call this.
fn wrap_coord(p: i32, n: i32) -> i32 {
    let neg = p < 0;
    let un = u32(n);
    let q = select(u32(p), u32(-(p + 1)), neg) % un;
    return i32(select(q, un - 1u - q, neg));
}

fn wrap_coord2(p: vec2<i32>, n: vec2<i32>) -> vec2<i32> {
    return vec2<i32>(wrap_coord(p.x, n.x), wrap_coord_y(p.y, n.y));
}

// ---- y axis (begin) ----
// The y axis of every 2D neighbourhood helper below (wrap_coord2, wrap_coord2_p2, load_wrapped,
// bilinear_wrap*, sample_off*, seed_d2) goes through these three functions. A strip material
// (material(tile="x"): wraps across, not down) gets the block between the begin/end markers
// replaced by common_clamp_y.wgsl (patina.core.registry), so its filters clamp at the top and
// bottom edge instead of wrapping. Generators keep their own periodic maths. Integer only, so the
// tiling path computes exactly what it did before the split.
fn wrap_coord_y(p: i32, n: i32) -> i32 {
    return wrap_coord(p, n);
}

fn wrap_coord_y_p2(p: i32, n: i32) -> i32 {
    return p & (n - 1);
}

fn wrap_delta_y(d: i32, n: i32) -> i32 {
    return wrap_delta(d, n);
}

fn stamp_home_y(y: f32, moved: f32, n: f32) -> f32 {
    return y;
}
// ---- y axis (end) ----

fn stamp_home_x(x: f32, moved: f32, n: f32) -> f32 {
    return x;
}

// Where the copy of a stamp asks for its density: at the stamp itself, since the tile repeats. In a strip or an atlas nothing
// lies beyond the border, and a copy that reaches in from there (moved = by how many tiles) asks the texel at the border it
// comes in over: grass that ends half way down does not reach round to the bottom, gravel that fills the picture has no bare rim.
fn stamp_home(at: vec2<f32>, moved: vec2<f32>, n: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(stamp_home_x(at.x, moved.x, n.x), stamp_home_y(at.y, moved.y, n.y));
}

// Periodic on both axes whatever the material's tile mode: transforms that re-index a periodic
// field (offset, repeat) rather than filter it.
fn load_periodic(t: texture_2d<f32>, p: vec2<i32>, n: vec2<i32>) -> vec4<f32> {
    return textureLoad(t, vec2<i32>(wrap_coord(p.x, n.x), wrap_coord(p.y, n.y)), 0);
}

// sample_off with periodic taps on both axes (offset); the same arithmetic as sample_off.
fn sample_off_periodic(t: texture_2d<f32>, p: vec2<i32>, o: vec2<f32>, n: vec2<i32>) -> vec4<f32> {
    let f = floor(o);
    let w = o - f;
    let q = p + vec2<i32>(f);
    let a = load_periodic(t, q, n);
    let b = load_periodic(t, q + vec2<i32>(1, 0), n);
    let c = load_periodic(t, q + vec2<i32>(0, 1), n);
    let d = load_periodic(t, q + vec2<i32>(1, 1), n);
    let top = a + (b - a) * w.x;
    let bot = c + (d - c) * w.x;
    return top + (bot - top) * w.y;
}

// wrap_coord2 for a power-of-two n only: p & (n - 1) equals the floor modulo for every i32 p
// (two's complement) without the integer division. Opt-in per kernel, for kernels whose sizes are
// always powers of two (render-size fields): changing wrap_coord itself moves the NVIDIA driver's
// code generation of unrelated kernels by an ulp.
fn wrap_coord2_p2(p: vec2<i32>, n: vec2<i32>) -> vec2<i32> {
    return vec2<i32>(p.x & (n.x - 1), wrap_coord_y_p2(p.y, n.y));
}

fn clamp_coord2(p: vec2<i32>, n: vec2<i32>) -> vec2<i32> {
    return clamp(p, vec2<i32>(0), n - vec2<i32>(1));
}

// textureLoad with periodic wrap. n = texture size (use vec2<i32>(ctx.size)
// for full-size fields; textureDimensions(t) for fields of another size).
fn load_wrapped(t: texture_2d<f32>, p: vec2<i32>, n: vec2<i32>) -> vec4<f32> {
    return textureLoad(t, wrap_coord2(p, n), 0);
}

fn load_clamped(t: texture_2d<f32>, p: vec2<i32>, n: vec2<i32>) -> vec4<f32> {
    return textureLoad(t, clamp_coord2(p, n), 0);
}

fn load_wrapped_u(t: texture_2d<u32>, p: vec2<i32>, n: vec2<i32>) -> vec4<u32> {
    return textureLoad(t, wrap_coord2(p, n), 0);
}

// Manual bilinear sampling (the only sampling path, internals 3.1/3.2).
// uv in normalised image coordinates; t = uv * size - 0.5; taps floor(t), +1.
fn bilinear_wrap(t: texture_2d<f32>, uv: vec2<f32>) -> vec4<f32> {
    let n = vec2<i32>(textureDimensions(t));
    let c = uv * vec2<f32>(n) - 0.5;
    let f = floor(c);
    let w = c - f;
    let p = vec2<i32>(f);
    let a = load_wrapped(t, p, n);
    let b = load_wrapped(t, p + vec2<i32>(1, 0), n);
    let d = load_wrapped(t, p + vec2<i32>(0, 1), n);
    let e = load_wrapped(t, p + vec2<i32>(1, 1), n);
    return mix(mix(a, b, w.x), mix(d, e, w.x), w.y);
}

// Wrapped bilinear sample at continuous texel coordinates c (texel centres at integer c), for any
// texture size: bilinear_wrap(t, uv) without the uv -> texel step (warp).
fn bilinear_wrap_texel(t: texture_2d<f32>, c: vec2<f32>) -> vec4<f32> {
    let n = vec2<i32>(textureDimensions(t));
    let f = floor(c);
    let w = c - f;
    let p = vec2<i32>(f);
    let a = load_wrapped(t, p, n);
    let b = load_wrapped(t, p + vec2<i32>(1, 0), n);
    let d = load_wrapped(t, p + vec2<i32>(0, 1), n);
    let e = load_wrapped(t, p + vec2<i32>(1, 1), n);
    return mix(mix(a, b, w.x), mix(d, e, w.x), w.y);
}

// Bilinear read at integer texel p plus a float offset o (texels), wrapped; n = texture size.
// The same taps as bilinear_wrap_texel(t, vec2<f32>(p) + o), but the offset is split from p
// (exact for large p) and the lerps are written out as a + (b - a) * w, which rounds differently
// from mix: keep both (numpy twin: sample_off in patina/tex/reference/spatial.py).
fn sample_off(t: texture_2d<f32>, p: vec2<i32>, o: vec2<f32>, n: vec2<i32>) -> vec4<f32> {
    let f = floor(o);
    let w = o - f;
    let q = p + vec2<i32>(f);
    let a = load_wrapped(t, q, n);
    let b = load_wrapped(t, q + vec2<i32>(1, 0), n);
    let c = load_wrapped(t, q + vec2<i32>(0, 1), n);
    let d = load_wrapped(t, q + vec2<i32>(1, 1), n);
    let top = a + (b - a) * w.x;
    let bot = c + (d - c) * w.x;
    return top + (bot - top) * w.y;
}

// sample_off for a power-of-two n (wrap_coord2_p2): the same taps and the same arithmetic.
fn sample_off_p2(t: texture_2d<f32>, p: vec2<i32>, o: vec2<f32>, n: vec2<i32>) -> vec4<f32> {
    let f = floor(o);
    let w = o - f;
    let q = p + vec2<i32>(f);
    let a = textureLoad(t, wrap_coord2_p2(q, n), 0);
    let b = textureLoad(t, wrap_coord2_p2(q + vec2<i32>(1, 0), n), 0);
    let c = textureLoad(t, wrap_coord2_p2(q + vec2<i32>(0, 1), n), 0);
    let d = textureLoad(t, wrap_coord2_p2(q + vec2<i32>(1, 1), n), 0);
    let top = a + (b - a) * w.x;
    let bot = c + (d - c) * w.x;
    return top + (bot - top) * w.y;
}

fn bilinear_clamp(t: texture_2d<f32>, uv: vec2<f32>) -> vec4<f32> {
    let n = vec2<i32>(textureDimensions(t));
    let c = uv * vec2<f32>(n) - 0.5;
    let f = floor(c);
    let w = c - f;
    let p = vec2<i32>(f);
    let a = load_clamped(t, p, n);
    let b = load_clamped(t, p + vec2<i32>(1, 0), n);
    let d = load_clamped(t, p + vec2<i32>(0, 1), n);
    let e = load_clamped(t, p + vec2<i32>(1, 1), n);
    return mix(mix(a, b, w.x), mix(d, e, w.x), w.y);
}

// Signed periodic difference of integer coordinates, in (-n/2, n/2]
// (numpy twin: wrap_delta in patina/tex/reference/spatial.py).
fn wrap_delta(d: i32, n: i32) -> i32 {
    let m = wrap_coord(d, n);
    return select(m, m - n, m > n / 2);
}

// Squared periodic distance from texel p to texel c (integer, exact; the JFA seed distance).
fn seed_d2(p: vec2<i32>, c: vec2<i32>, n: vec2<i32>) -> i32 {
    let dx = wrap_delta(p.x - c.x, n.x);
    let dy = wrap_delta_y(p.y - c.y, n.y);
    return dx * dx + dy * dy;
}

// Fractional part, x - floor(x), in [0, 1).
fn frac1(x: f32) -> f32 {
    return x - floor(x);
}

// Floor modulo for floats: x - y * floor(x / y), the sign of y.
fn fmod_floor(x: f32, y: f32) -> f32 {
    return x - y * floor(x / y);
}

// Normalised coordinate of the centre of texel gid (internals 3.2).
fn texel_uv(gid: vec2<u32>, size: vec2<u32>) -> vec2<f32> {
    return (vec2<f32>(gid) + 0.5) / vec2<f32>(size);
}

// Smoothstep-style fades used by lattice noises.
fn fade_cubic(t: f32) -> f32 {
    return t * t * (3.0 - 2.0 * t);
}

fn fade_quintic(t: f32) -> f32 {
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
}

// Colour helpers. Fields are linear RGB; these exist for nodes that
// work in a perceptual space on purpose (hue shifts, contrast).
fn srgb_to_linear(c: vec3<f32>) -> vec3<f32> {
    let lo = c / 12.92;
    let hi = pow((max(c, vec3<f32>(0.0)) + 0.055) / 1.055, vec3<f32>(2.4));
    return select(hi, lo, c <= vec3<f32>(0.04045));
}

fn linear_to_srgb(c: vec3<f32>) -> vec3<f32> {
    let lo = c * 12.92;
    let hi = 1.055 * pow(max(c, vec3<f32>(0.0)), vec3<f32>(1.0 / 2.4)) - 0.055;
    return select(hi, lo, c <= vec3<f32>(0.0031308));
}

// Rec. 709 luminance of linear RGB.
fn luminance(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
}

// Writes a scalar to a Gray (r32float) output: A = 1, G/B ignored.
fn gray4(v: f32) -> vec4<f32> {
    return vec4<f32>(v, 0.0, 0.0, 1.0);
}
