"""The preview's BSDF (patina/preview/openpbr.wgsl): no energy gained or lost, and the shader is its reference."""

import numpy as np
import pytest

from patina.preview import openpbr as O
from patina.preview.hdri import build_brdf_lut


def hemisphere(n):
    """Cosine-distributed directions; a mean of f / pi-weighted values integrates over the hemisphere."""
    i = np.arange(n) + 0.5
    r, a = np.sqrt(i / n), i * np.pi * (3 - np.sqrt(5))
    return np.stack([r * np.cos(a), r * np.sin(a), np.sqrt(1 - r * r)], -1)


def furnace(base, metal, rough, ndv, n=200000):
    """Light returned towards the viewer by a surface in a uniform white environment: GGX half vectors for the specular lobe,
    the cosine for the diffuse one, combined with the balance heuristic."""
    v = np.array([np.sqrt(1 - ndv * ndv), 0, ndv])
    N = np.array([0.0, 0.0, 1.0])
    a2 = max(rough * rough, 4e-4) ** 2
    i = np.arange(n) + 0.5
    phi, xi = i * np.pi * (3 - np.sqrt(5)), i / n
    ch = np.sqrt((1 - xi) / (1 + (a2 - 1) * xi))
    sh = np.sqrt(1 - ch * ch)
    h = np.stack([sh * np.cos(phi), sh * np.sin(phi), ch], -1)
    ls = 2 * (h @ v)[:, None] * h - v
    lut = O.lookup(build_brdf_lut(), np.array(ndv), np.array(rough))

    def pdfs(l):  # noqa: E741
        hh = l + v
        hh = hh / np.maximum(np.linalg.norm(hh, axis=-1, keepdims=True), 1e-9)
        d = a2 / (np.pi * (hh[:, 2] ** 2 * (a2 - 1) + 1) ** 2)
        return np.maximum(l[:, 2], 0) / np.pi, d * hh[:, 2] / np.maximum(4 * (hh @ v), 1e-9)

    out = 0.0
    for l in (ls, hemisphere(n)):  # noqa: E741
        pc, pg = pdfs(l)
        f = O.direct(np.full((n, 3), base), np.full(n, metal), np.full(n, rough), np.broadcast_to(lut, (n, 3)), N, v, l)[:, 0]
        ok = l[:, 2] > 1e-6
        out += np.where(ok, f / np.maximum(pc + pg, 1e-9), 0).mean()
    return out


@pytest.mark.parametrize("metal", [0.0, 1.0])
@pytest.mark.parametrize("rough", [0.15, 0.4, 0.7, 1.0])
@pytest.mark.parametrize("ndv", [0.2, 0.6, 0.98])
def test_white_furnace(metal, rough, ndv):
    assert furnace(1.0, metal, rough, ndv) == pytest.approx(1.0, abs=0.012)


def test_never_brighter_than_the_light():
    for rough in (0.2, 0.6, 1.0):
        for base in (0.0, 0.3, 0.8):
            assert furnace(base, 0.0, rough, 0.5, 40000) < 1.0


def test_rough_diffuse_is_flatter_than_lambert():
    """What the rough diffuse lobe is for: towards the rim, lit from behind the viewer, stone stays bright."""
    lit = lambda r, mu: O.eon(0.3, r, mu, mu, 1.0) * mu  # noqa: E731
    assert lit(1.0, 0.3) / lit(1.0, 1.0) > 1.3 * lit(0.0, 0.3) / lit(0.0, 1.0)


def test_shader_is_the_reference(gpu_device):
    import wgpu

    rng, k = np.random.default_rng(3), 4096
    unit = lambda x: x / np.linalg.norm(x, axis=-1, keepdims=True)  # noqa: E731
    n = unit(rng.normal(size=(k, 3)) * [0.4, 0.4, 0.2] + [0, 0, 1])
    v, l = (unit(rng.normal(size=(k, 3)) + [0, 0, 1.5]) for _ in range(2))  # noqa: E741
    base, metal, rough = rng.random((k, 3)), rng.random(k), 0.08 + 0.92 * rng.random(k)
    lut = build_brdf_lut()
    data = np.zeros((k, 16), np.float32)
    data[:, 0:3], data[:, 3], data[:, 4:7], data[:, 7], data[:, 8:11], data[:, 12:15] = base, metal, n, rough, v, l
    code = O.source() + """
struct Row { a: vec4<f32>, b: vec4<f32>, c: vec4<f32>, d: vec4<f32> };
@group(0) @binding(0) var<storage, read> rows: array<Row>;
@group(0) @binding(1) var<storage, read_write> res: array<vec4<f32>>;
@group(0) @binding(2) var lut: texture_2d<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let r = rows[id.x];
    let e = op_lut(lut, max(dot(r.b.xyz, r.c.xyz), 1e-4), r.b.w);
    res[id.x] = vec4<f32>(op_direct(r.a.xyz, r.a.w, r.b.w, e, r.b.xyz, r.c.xyz, r.d.xyz), 0.0);
}"""
    d, B, T = gpu_device, wgpu.BufferUsage, wgpu.TextureUsage
    src = d.create_buffer_with_data(data=data.tobytes(), usage=B.STORAGE)
    dst = d.create_buffer(size=k * 16, usage=B.STORAGE | B.COPY_SRC)
    s = lut.shape[0]
    tex = d.create_texture(size=(s, s, 1), format="rgba32float", usage=T.TEXTURE_BINDING | T.COPY_DST)
    d.queue.write_texture({"texture": tex}, np.concatenate([lut, lut[..., :1]], -1).astype(np.float32).tobytes(), {"offset": 0, "bytes_per_row": 16 * s}, (s, s, 1))
    pipe = d.create_compute_pipeline(layout="auto", compute={"module": d.create_shader_module(code=code), "entry_point": "main"})
    bg = d.create_bind_group(layout=pipe.get_bind_group_layout(0), entries=[
        {"binding": 0, "resource": {"buffer": src}}, {"binding": 1, "resource": {"buffer": dst}}, {"binding": 2, "resource": tex.create_view()}])
    enc = d.create_command_encoder()
    cp = enc.begin_compute_pass()
    cp.set_pipeline(pipe)
    cp.set_bind_group(0, bg)
    cp.dispatch_workgroups(k // 64)
    cp.end()
    d.queue.submit([enc.finish()])
    got = np.frombuffer(d.queue.read_buffer(dst), np.float32).reshape(k, 4)[:, :3]
    want = O.direct(base, metal, rough, O.lookup(lut, np.maximum((n * v).sum(-1), 1e-4), rough), n, v, l)
    assert (want > 0).any(1).mean() > 0.5
    np.testing.assert_allclose(got, want, rtol=4e-3, atol=2e-4)
