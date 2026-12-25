// patina RNG: counter-based lowbias32 hash (Chris Wellons' constants).
// Results depend only on (seed, node_seed, lattice coordinates), never on
// evaluation order or resolution. Mirrored bit-exactly by
// patina/tex/reference/rng.py; tests/test_uniform_layout.py checks the match on lavapipe.

fn lowbias32(v: u32) -> u32 {
    var x = v;
    x ^= x >> 16u;
    x *= 0x7feb352du;
    x ^= x >> 15u;
    x *= 0x846ca68bu;
    x ^= x >> 16u;
    return x;
}

// Hash of a seed pair and a 2D integer lattice point.
fn hash_seed(seed: u32, node_seed: u32) -> u32 {
    return lowbias32(seed ^ lowbias32(node_seed + 0x9e3779b9u));
}

fn hash2(s: u32, x: u32, y: u32) -> u32 {
    return lowbias32(lowbias32(s ^ x) ^ (y * 0x85ebca6bu));
}

fn hash3(s: u32, x: u32, y: u32, z: u32) -> u32 {
    return lowbias32(hash2(s, x, y) ^ (z * 0xc2b2ae35u));
}

// Top 24 bits to [0, 1). Exact in f32, so bit-identical on every device.
fn u01(h: u32) -> f32 {
    return f32(h >> 8u) * (1.0 / 16777216.0);
}
