"""W274: white_noise cells 2 to 16 texels wide at the render size, read without a blur."""

import pytest

from patina.core.explain import blocky_white_noise
from patina.lang.interp import compile_recipe


def doc_of(body: str) -> dict:
    r = compile_recipe(body + 'material(base=surface(albedo="#808080", height=g))\n')
    assert r.ok
    return r.ir


@pytest.mark.parametrize("cells,size,warn", [(256, 1024, True), (256, 512, False), (512, 1024, False),
                                             (32, 1024, False), (64, 1024, True), (100, 1024, True)])
def test_blocks_between_2_and_16_texels_warn(cells, size, warn):
    doc = doc_of(f"g = white_noise(cells={cells}, seed=1)\n")
    w = blocky_white_noise(doc, size)
    assert bool(w) == warn
    if warn:
        assert w[0]["code"] == "W274" and f"cells={size}" in w[0]["hint"] and ".blur(" in w[0]["hint"]
        assert w[0]["data"]["texels_per_cell"] == pytest.approx(size / cells, rel=1e-3)


def test_blurred_noise_is_not_reported_unless_also_read_raw():
    soft = doc_of("g = white_noise(cells=256, seed=1).blur(0.002)\n")
    assert blocky_white_noise(soft, 1024) == []
    both = doc_of("w = white_noise(cells=256, seed=1)\ng = w.blur(0.002) + 0.2 * w\n")
    assert [d["code"] for d in blocky_white_noise(both, 1024)] == ["W274"]


def test_stats_reports_w274(tmp_path, gpu_device):
    from patina.cli import _evaluate, load

    f = tmp_path / "r.pat"
    f.write_text('g = white_noise(cells=64, seed=1)\nmaterial(base=surface(albedo="#808080", height=g))\n')
    doc, _, _ = load(str(f))
    res = _evaluate(doc, ["height"], 256, False)
    w = [d for d in res.warnings if d["code"] == "W274"]
    assert len(w) == 1 and "4 texels wide at 256 px" in w[0]["message"]
