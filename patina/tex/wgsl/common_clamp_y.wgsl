// ---- y axis (begin) ----
// Strip materials (material(tile="x")): replaces the y-axis block of common.wgsl. Neighbourhood
// reads clamp to the top and bottom row (the strip's edge continues), and distances along y are
// plain differences (nothing is near across the top/bottom edge).
fn wrap_coord_y(p: i32, n: i32) -> i32 {
    return clamp(p, 0, n - 1);
}

fn wrap_coord_y_p2(p: i32, n: i32) -> i32 {
    return clamp(p, 0, n - 1);
}

fn wrap_delta_y(d: i32, n: i32) -> i32 {
    return d;
}

fn stamp_home_y(y: f32, moved: f32, n: f32) -> f32 {
    return select(y, select(0.5, n - 0.5, moved > 0.0), moved != 0.0);
}
// ---- y axis (end) ----
