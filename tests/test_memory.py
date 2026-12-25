"""Where the fields of an evaluation live (patina/core/memory.py): counted by hand on small graphs, and on real recipes that a
render squeezed into the smallest possible budget gives the very same values."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from patina.core import memory
from patina.core.memory import Step, TooLarge, schedule, simulate

ROOT = Path(__file__).resolve().parents[1]


def _graph(n=6):
    """n values made first, then added up one by one: document order holds all of them, a good order two and the sum."""
    steps = [Step(f"v{i}", (), {f"v{i}": 1}) for i in range(n)]
    total = "v0"
    for i in range(1, n):
        steps.append(Step(f"s{i}", (total, f"v{i}"), {f"s{i}": 1}))
        total = f"s{i}"
    return steps, [total]


def test_peak_counted_by_hand():
    steps, keep = _graph(6)
    r = simulate(steps, keep)
    assert r.peak == 7            # six values and the first sum
    assert r.largest == 3         # two in, one out
    assert not r.evict and not r.load and r.order == [s.id for s in steps]


def test_a_better_order_needs_no_copies():
    steps, keep = _graph(6)
    r = schedule(steps, keep, 3)
    assert r.peak == 3 and r.moved == 0 and r.order != [s.id for s in steps]
    made = set()
    by = {s.id: s for s in steps}
    for i in r.order:             # still a valid order
        assert set(by[i].reads) <= made
        made |= set(by[i].makes)


def test_document_order_stays_when_it_fits():
    steps, keep = _graph(6)
    assert schedule(steps, keep, 7).order == [s.id for s in steps]


def test_waiting_field_goes_to_main_memory_and_back():
    # a is read first and last, and b in between needs the whole budget: nothing but moving a out can work
    steps = [Step("a", (), {"a": 2}), Step("b0", ("a",), {"b0": 1}), Step("b", ("b0",), {"b": 2}, temps=1), Step("c", ("a", "b"), {"c": 0})]
    r = schedule(steps, ["c"], 4)
    assert r.peak == 4 and r.moved == 4 and r.host == 2
    out = [i for i in r.order if "a" in r.evict.get(i, ())]
    back = [i for i in r.order if "a" in r.load.get(i, ())]
    assert len(out) == len(back) == 1 and r.order.index(out[0]) < r.order.index(back[0])


def test_finished_outputs_leave_first():
    steps = [Step("o", (), {"o": 1}), Step("x", (), {"x": 1}), Step("y", ("x",), {"y": 1}), Step("z", ("x", "y"), {"z": 1})]
    r = simulate(steps, ["o", "z"], 3)
    assert [k for ks in r.evict.values() for k in ks] == ["o"]
    assert r.moved == 1           # out once, never back: it is an output
    assert r.host == 2            # both outputs end up there


def test_a_step_that_cannot_fit_is_named():
    steps = [Step("a", (), {"a": 2}), Step("big", ("a",), {"b": 2}, temps=3), Step("c", ("b",), {"c": 1})]
    assert schedule(steps, ["c"], 7).peak == 7
    with pytest.raises(TooLarge) as e:
        schedule(steps, ["c"], 6)
    assert e.value.step == "big" and e.value.need == 7


def _pool():
    from patina.core.evaluator import get_evaluator

    return get_evaluator()[0]


def _tight(ev, doc, budget, **k):
    base = ev.pool.budget
    ev.pool.trim(0)
    ev.pool.budget = budget
    ev.pool.used_peak = 0
    try:
        return ev.evaluate(doc, **k), ev.pool.used_peak
    finally:
        ev.pool.budget = base


@pytest.mark.parametrize("name", ["hammered_copper", "old_asphalt_road", "terrazzo"])
def test_the_smallest_budget_gives_the_same_values(name):
    from patina.cli import load

    doc = load(str(ROOT / "presets" / f"{name}.pat"), require_material=True)[0]
    ev = _pool()
    full = ev.evaluate(doc, size=(128, 128))
    m = full.stats["memory"]
    assert m["moved"] == 0
    tight, used = _tight(ev, doc, m["largest_step"], size=(128, 128))
    t = tight.stats["memory"]
    assert used == t["peak"] <= m["largest_step"] < m["peak"] and t["moved"] > 0      # the plan is what happens
    assert list(tight.fields) == list(full.fields)
    for k, v in full.fields.items():
        np.testing.assert_array_equal(tight.fields[k], v, err_msg=k)


def test_too_large_is_refused_before_any_work(monkeypatch):
    from patina.core.evaluator import EvaluationError
    from patina.lang import compile_recipe

    doc = compile_recipe("a = fbm(freq=4)\nb = blur(a, sigma=0.01)\nc = mix(ramp(a, [(0, \"#102030\"), (1, \"#a0b0c0\")]), ramp(b, [(0, \"#202020\"), (1, \"#ffffff\")]), b)\n", "<t>", require_material=False).ir
    ev = _pool()
    out = [list(doc["names"])[-1]]
    need = ev.evaluate(doc, size=(256, 256), outputs=out).stats["memory"]["largest_step"]
    monkeypatch.setattr(type(ev.pool), "acquire", lambda *a: pytest.fail("a texture was made"))
    with pytest.raises(EvaluationError) as e:
        _tight(ev, doc, need - 1, size=(256, 256), outputs=out)
    d = e.value.diagnostics[0]
    assert d["code"] == "E505" and d["node"] and d["data"]["needed"] == need and d["data"]["fits"] == 128
    assert "render at 128 px" in d["hint"]


def test_main_memory_is_checked_too(monkeypatch):
    from patina.core.evaluator import EvaluationError
    from patina.lang import compile_recipe

    doc = compile_recipe("a = fbm(freq=4)\n", "<t>", require_material=False).ir
    monkeypatch.setattr(memory, "free_ram", lambda: 1 << 30)
    ev = _pool()
    assert ev.evaluate(doc, size=(64, 64), outputs=["a"]).fields
    monkeypatch.setattr(memory, "schedule", lambda *a: memory.Schedule([], host=2 << 30))
    with pytest.raises(EvaluationError) as e:
        ev.evaluate(doc, size=(64, 64), outputs=["a"])
    assert e.value.diagnostics[0]["code"] == "E505" and "main memory" in e.value.diagnostics[0]["message"]


def test_a_full_card_is_known_by_its_message():
    from patina.core.evaluator import _full

    assert _full("In wgpuDeviceCreateTexture\n  Not enough memory left.") and _full("Out of memory") and not _full("the binding size is too large")


def test_a_full_card_means_a_smaller_budget_not_a_failure(monkeypatch):
    import wgpu

    from patina.cli import load

    doc = load(str(ROOT / "presets" / "rocky_ground.pat"), require_material=True)[0]
    ev = _pool()
    full = ev.evaluate(doc, size=(128, 128))
    limit = full.stats["memory"]["largest_step"] * 2
    pool, real = ev.pool, type(ev.pool).acquire

    def acquire(self, ftype, size):
        if self.bytes - self.free_bytes + self.nbytes(ftype, size) > limit:
            raise wgpu.GPUOutOfMemoryError("out of memory")
        return real(self, ftype, size)

    monkeypatch.setattr(type(pool), "acquire", acquire)
    base = pool.budget
    res = ev.evaluate(doc, size=(128, 128))
    assert res.stats["memory"]["budget"] <= limit and pool.budget == base
    for k, v in full.fields.items():
        np.testing.assert_array_equal(res.fields[k], v, err_msg=k)
