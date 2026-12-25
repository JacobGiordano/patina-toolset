// triplanar_sample: one channel of a tiling material projected along the three world axes and
// blended by |normal|^sharpness. tile: the tiling material's channel at its own size
// (wrapped bilinear); position (metres) and normal: the mesh's maps. scale = metres per tile.
// Face planes: x -> (y, -z), y -> (x, -z), z -> (x, -y), so "up" in the world is up in the image
// on walls. A point op in the output's texel grid: atlas islands need no special form.
// Mirror: patina/tex/reference/atlas.py (triplanar_sample).

fn tp_sample(t: texture_2d<f32>, c: vec2<f32>) -> vec4<f32> {
    let n = vec2<i32>(textureDimensions(t));
    let f = floor(c);
    let w = c - f;
    let q = vec2<i32>(f);
    let a = load_wrapped(t, q, n);
    let b = load_wrapped(t, q + vec2<i32>(1, 0), n);
    let d = load_wrapped(t, q + vec2<i32>(0, 1), n);
    let e = load_wrapped(t, q + vec2<i32>(1, 1), n);
    let top = a + (b - a) * w.x;
    let bot = d + (e - d) * w.x;
    return top + (bot - top) * w.y;
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let p = vec2<i32>(gid.xy);
    let pos = textureLoad(position, p, 0).xyz;
    let nrm = textureLoad(normal, p, 0).xyz;
    // weights relative to the largest axis, so the sum stays >= 1 for any sharpness
    let a = abs(nrm);
    let m = max(max(a.x, a.y), max(a.z, 1e-20));
    var w = pow(max(a / m, vec3<f32>(1e-8)), vec3<f32>(params.sharpness));
    if (m <= 1e-20) { w = vec3<f32>(1.0); }   // no normal (gutter): even blend
    w = w / (w.x + w.y + w.z);
    let dims = vec2<f32>(textureDimensions(tile));
    let k = dims / params.scale;
    let cx = vec2<f32>(pos.y, -pos.z) * k - 0.5;
    let cy = vec2<f32>(pos.x, -pos.z) * k - 0.5;
    let cz = vec2<f32>(pos.x, -pos.y) * k - 0.5;
    let v = w.x * tp_sample(tile, cx) + w.y * tp_sample(tile, cy) + w.z * tp_sample(tile, cz);
    store_out(p, v);
}
