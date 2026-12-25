import pytest

from patina.core import uniforms
from patina.testing.probe import probe_uniform_layout


def test_ctx_layout():
    members, size = uniforms.layout(uniforms.CTX_FIELDS)
    assert {n: o for n, _, o in members} == {
        "size": 0, "seed": 8, "wrap": 12, "texel_density": 16,
        "has_coverage": 20, "has_island_id": 24}
    assert size == 32


def test_alignment_rules():
    members, size = uniforms.layout([("a", "f32"), ("b", "vec2<f32>"), ("c", "f32"), ("d", "vec4<f32>")])
    assert [o for _, _, o in members] == [0, 8, 16, 32]
    assert size == 48


def test_vec3_rejected():
    with pytest.raises(ValueError, match="not allowed"):
        uniforms.layout([("n", "vec3<f32>")])


def test_gpu_echo_matches_packer(gpu_device):
    r = probe_uniform_layout(gpu_device)
    assert r["wgpu_log"] == []
    assert r["echo_match"], r
