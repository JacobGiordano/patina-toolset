// patina shared helper of the erode/dilate kernels (morph_step, morph_acc, morph_ring).
// A node file includes it with the line
//     // #include "lib/morph.wgsl"

// op 0 = min (erode), 1 = max (dilate), per channel.
fn morph_op(a: vec4<f32>, b: vec4<f32>, op: u32) -> vec4<f32> {
    if (op == 1u) {
        return max(a, b);
    }
    return min(a, b);
}
