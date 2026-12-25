// ramp: gray -> colour through gradient stops. table: one vec4 (pos, r, g, b) per stop, linear RGB,
// positions not decreasing. Outside the first/last stop: that stop's colour. interpolation: 0 linear,
// 1 smooth (t*t*(3-2t)), 2 constant (each stop's colour up to the next stop).
// Mirror: ramp() in patina/tex/reference/colour.py.

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let p = vec2<i32>(gid.xy);
    let v = textureLoad(x, p, 0).r;
    let n = arrayLength(&table);
    var c = table[0u].yzw;
    if (v >= table[n - 1u].x) {
        c = table[n - 1u].yzw;
    } else if (v > table[0u].x) {
        var i = 0u;
        for (var k = 1u; k < n; k++) {
            if (v >= table[k].x) { i = k; }
        }
        let s0 = table[i];
        let s1 = table[i + 1u];
        var t = clamp((v - s0.x) / max(s1.x - s0.x, 1e-6), 0.0, 1.0);
        if (params.interpolation == 1u) {
            t = t * t * (3.0 - 2.0 * t);
        } else if (params.interpolation == 2u) {
            t = 0.0;
        }
        c = s0.yzw * (1.0 - t) + s1.yzw * t;
    }
    textureStore(out_out, p, vec4<f32>(c, 1.0));
}
