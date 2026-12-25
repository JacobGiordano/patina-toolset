// shape: one wrapped signed-distance shape (disc, rectangle, rounded_rect, polygon, star,
// ellipse, lozenge).
// Mirror: patina/tex/reference/shape.py. SDFs after Inigo Quilez (MIT), in texels
// (sd_box, sd_star in lib/pattern.wgsl).
// #include "lib/pattern.wgsl"

// Approximate signed distance to an ellipse with half axes h (sd_ellipse in the reference).
fn sh_ellipse(p: vec2<f32>, h0: vec2<f32>) -> f32 {
    let h = max(h0, vec2<f32>(1e-3));
    let a = p / h;
    let k0 = sqrt(a.x * a.x + a.y * a.y);
    let b = p / (h * h);
    let k1 = max(sqrt(b.x * b.x + b.y * b.y), 1e-6);
    return max(k0 * (k0 - 1.0) / k1, -min(h.x, h.y));
}

// Rhombus with half diagonals h, corners rounded (sd_lozenge in the reference).
fn sh_lozenge(p: vec2<f32>, h0: vec2<f32>, roundness: f32) -> f32 {
    let h = max(h0, vec2<f32>(1e-3));
    let rr = roundness * min(h.x, h.y) * 0.5;
    let bx = max(h.x - rr, 1e-3);
    let by = max(h.y - rr, 1e-3);
    let qx = abs(p.x);
    let qy = abs(p.y);
    let t = clamp(((bx - 2.0 * qx) * bx - (by - 2.0 * qy) * by) / (bx * bx + by * by), -1.0, 1.0);
    let dx = qx - 0.5 * bx * (1.0 - t);
    let dy = qy - 0.5 * by * (1.0 + t);
    let d = sqrt(dx * dx + dy * dy);
    return d * sign((qx * by + qy * bx) - bx * by) - rr;
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let W = f32(ctx.size.x);
    let H = f32(ctx.size.y);
    var x = (f32(gid.x) + 0.5) - params.center.x * W;
    var y = (f32(gid.y) + 0.5) - params.center.y * H;
    x = x - W * floor(x / W + 0.5);
    y = y - H * floor(y / H + 0.5);
    let a = params.rotation * 0.017453292;
    let c = cos(a);
    let s = sin(a);
    let p = vec2<f32>(c * x + s * y, -s * x + c * y);
    let sx = params.size.x * W;
    let sy = params.size.y * W;
    let hx = 0.5 * sx;
    let hy = 0.5 * sy;
    var d = 0.0;
    if (params.shape == 0u) {
        d = sqrt(p.x * p.x + p.y * p.y) - hx;
    } else if (params.shape == 1u) {
        d = sd_box(p, vec2<f32>(hx, hy));
    } else if (params.shape == 2u) {
        let rr = params.roundness * min(hx, hy);
        d = sd_box(p, vec2<f32>(hx - rr, hy - rr)) - rr;
    } else if (params.shape == 5u) {
        d = sh_ellipse(p, vec2<f32>(hx, hy));
    } else if (params.shape == 6u) {
        d = sh_lozenge(p, vec2<f32>(hx, hy), params.roundness);
    } else if (params.shape == 3u) {
        d = sd_star(vec2<f32>(p.x, -p.y), hx, params.sides, 2.0);  // corner up
    } else {
        let m = 2.0 + params.star_depth * 0.85 * f32(params.sides - 2);
        d = sd_star(vec2<f32>(p.x, -p.y), hx, params.sides, m);
    }
    let fw = max(params.softness, 1.0);
    let q = vec2<i32>(gid.xy);
    textureStore(out_mask, q, gray4(clamp(0.5 - d / fw, 0.0, 1.0)));
    textureStore(out_sdf, q, gray4(d / W));
}
