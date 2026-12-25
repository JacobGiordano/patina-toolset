"""Shared WGSL helpers (patina/tex/wgsl/common.wgsl) on the session device, against Python.

The property harness renders power-of-two sizes and mostly power-of-two counts, where a broken
modulo hides (2^32 - 1 is 3 mod 4). This test runs the helpers on raw integers, so a driver that
gets a helper wrong fails here directly. Found on the RTX 5080: signed % of a negative value.
"""

import numpy as np
import wgpu

from patina.core.registry import WGSL_DIR

P = list(range(-70, 71)) + [-(2**31), -(2**31) + 1, 2**31 - 1, -1000003, 999983]
N = [1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 61, 64, 100, 4096]


def _run(device, body: str, n_out: int, data: np.ndarray) -> np.ndarray:
    code = "\n".join([
        (WGSL_DIR / "common.wgsl").read_text(),
        "@group(0) @binding(0) var<storage, read> inp: array<i32>;",
        "@group(0) @binding(1) var<storage, read_write> outp: array<i32>;",
        "@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) g: vec3<u32>) {",
        f"  let k = g.x; if (k >= {len(data) // 2}u) {{ return; }}",
        "  let p = inp[2u * k]; let n = inp[2u * k + 1u];",
        body,
        "}"])
    B = wgpu.BufferUsage
    ib = device.create_buffer_with_data(data=np.ascontiguousarray(data, np.int32).tobytes(), usage=B.STORAGE)
    ob = device.create_buffer(size=4 * n_out * (len(data) // 2), usage=B.STORAGE | B.COPY_SRC)
    pipe = device.create_compute_pipeline(
        layout="auto", compute={"module": device.create_shader_module(code=code), "entry_point": "main"})
    bg = device.create_bind_group(layout=pipe.get_bind_group_layout(0), entries=[
        {"binding": 0, "resource": {"buffer": ib}}, {"binding": 1, "resource": {"buffer": ob}}])
    enc = device.create_command_encoder()
    cp = enc.begin_compute_pass()
    cp.set_pipeline(pipe)
    cp.set_bind_group(0, bg)
    cp.dispatch_workgroups(-(-(len(data) // 2) // 64))
    cp.end()
    device.queue.submit([enc.finish()])
    return np.frombuffer(device.queue.read_buffer(ob), dtype=np.int32).reshape(-1, n_out)


def test_wrap_coord_is_floor_modulo(gpu_device):
    pairs = np.array([(p, n) for n in N for p in P], dtype=np.int64)
    got = _run(gpu_device, """
  outp[3u * k] = wrap_coord(p, n);
  let w = wrap_coord2(vec2<i32>(p, -p - 1), vec2<i32>(n, n));
  outp[3u * k + 1u] = w.x;
  outp[3u * k + 2u] = w.y;""", 3, pairs.ravel().astype(np.int32))
    want = pairs[:, 0] % pairs[:, 1]
    want2 = (-pairs[:, 0] - 1) % pairs[:, 1]
    bad = np.flatnonzero((got[:, 0] != want) | (got[:, 1] != want) | (got[:, 2] != want2))
    assert bad.size == 0, [(int(pairs[i, 0]), int(pairs[i, 1]), got[i].tolist(), int(want[i]))
                           for i in bad[:10]]


def test_tilted_hash4_matches_four_single_hashes(gpu_device):
    """lib/noise.wgsl: noise_tilted_hash4 (two divisions) equals noise_tilted_hash at the four
    corners, for negative and positive lattice points, every octave parity, small and large fk."""
    rng = np.random.default_rng(11)
    recs = []
    for fk in (1, 2, 3, 4, 7, 8, 64, 1024, 4096):
        for k in (0, 1, 2, 5):
            for px, py in [(x, y) for x in range(-12, 13, 3) for y in range(-12, 13, 4)] + \
                    [tuple(int(v) for v in rng.integers(-40 * fk, 40 * fk, 2)) for _ in range(40)]:
                recs.append((px, py, fk, k))
    data = np.array(recs, dtype=np.int32)
    code = "\n".join([
        (WGSL_DIR / "rng.wgsl").read_text(), (WGSL_DIR / "common.wgsl").read_text(),
        (WGSL_DIR / "lib" / "noise.wgsl").read_text(),
        "@group(0) @binding(0) var<storage, read> inp: array<i32>;",
        "@group(0) @binding(1) var<storage, read_write> outp: array<u32>;",
        "@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) g: vec3<u32>) {",
        f"  let i = g.x; if (i >= {len(recs)}u) {{ return; }}",
        "  let p = vec2<i32>(inp[4u * i], inp[4u * i + 1u]); let f = inp[4u * i + 2u];",
        "  let k = u32(inp[4u * i + 3u]); let s = 12345u;",
        "  let h = noise_tilted_hash4(s, p, f, k);",
        "  outp[8u * i] = h.x; outp[8u * i + 1u] = h.y; outp[8u * i + 2u] = h.z; outp[8u * i + 3u] = h.w;",
        "  outp[8u * i + 4u] = noise_tilted_hash(s, p, f, k);",
        "  outp[8u * i + 5u] = noise_tilted_hash(s, p + vec2<i32>(1, 0), f, k);",
        "  outp[8u * i + 6u] = noise_tilted_hash(s, p + vec2<i32>(0, 1), f, k);",
        "  outp[8u * i + 7u] = noise_tilted_hash(s, p + vec2<i32>(1, 1), f, k);",
        "}"])
    B = wgpu.BufferUsage
    dev = gpu_device
    ib = dev.create_buffer_with_data(data=data.tobytes(), usage=B.STORAGE)
    ob = dev.create_buffer(size=32 * len(recs), usage=B.STORAGE | B.COPY_SRC)
    pipe = dev.create_compute_pipeline(
        layout="auto", compute={"module": dev.create_shader_module(code=code), "entry_point": "main"})
    bg = dev.create_bind_group(layout=pipe.get_bind_group_layout(0), entries=[
        {"binding": 0, "resource": {"buffer": ib}}, {"binding": 1, "resource": {"buffer": ob}}])
    enc = dev.create_command_encoder()
    cp = enc.begin_compute_pass()
    cp.set_pipeline(pipe)
    cp.set_bind_group(0, bg)
    cp.dispatch_workgroups(-(-len(recs) // 64))
    cp.end()
    dev.queue.submit([enc.finish()])
    got = np.frombuffer(dev.queue.read_buffer(ob), dtype=np.uint32).reshape(-1, 8)
    bad = np.flatnonzero((got[:, :4] != got[:, 4:]).any(axis=1))
    assert bad.size == 0, [recs[i] for i in bad[:10]]
