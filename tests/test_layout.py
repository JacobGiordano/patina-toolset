"""layout: parts at exact places. What the generated node tests cannot say: exact outlines, order, joints, rows, wrap, error messages."""

import numpy as np
import pytest

from patina.core.registry import get_registry
from patina.lang.interp import compile_recipe
from patina.tex.reference.layout import EXAMPLES, LayoutError, layout, read, table
from patina.testing import properties as P

D = get_registry().lookup("layout")


def draw(parts, n=256, **kw):
    ctx = P._ctx((n, n), decl=D)
    return layout(ctx, {}, D.kernel_values(D.full_params({"parts": parts, **kw}), ctx))


def test_a_box_covers_exactly_its_texels():
    m = draw("box 10 20 50 90 h=0.5")["mask"]
    want = np.zeros((256, 256), np.float32)
    want[20:90, 10:50] = 1
    assert np.array_equal(m, want)


def test_units_scale_and_part_texels_are_shared():
    m = draw("box 1 0 2.5 4 h=0.5", units=8.0)["mask"]
    assert m.sum() == 1.5 * 32 * 4 * 32
    assert abs(draw("box 10 10 20.25 20 h=0.5")["mask"].sum() - 102.5) < 1e-3


def test_later_parts_lie_on_top_and_cut_opens():
    o = draw("box 0 0 100 100 h=0.6 e=0\nbox 20 20 60 60 h=0.3 e=0\ncut box 70 70 90 90")
    assert o["height"][10, 10] == pytest.approx(0.6) and o["height"][40, 40] == pytest.approx(0.3)
    assert o["mask"][80, 80] == 0 and o["id"][80, 80] == 0 and o["height"][80, 80] == 0
    assert len(np.unique(o["id"])) == 3


@pytest.mark.parametrize("line", ["bar 40 200 128 40 210 200 w=30 h=0.5 e=2", "curve 30 200 60 90 150 60 230 150 w=30 h=0.5 e=2",
                                  "bar 40 200 128 40 210 200 w=8 o=9 h=0.5 e=2"])
def test_corners_and_curves_have_no_cracks(line):
    o = draw(line, n=512, rim=0.01)                                                # edge reaches 5 texels in, the broken edge 4
    inside = o["mask"] > 0
    filled = inside.copy()                                                         # a crack is outside texels enclosed on both sides, one or two wide
    for ax in (0, 1):
        for k in (1, 2):
            filled |= np.roll(inside, k, ax) & np.roll(inside, -k, ax)
    assert (filled & ~inside).sum() < 40                                            # only at the notch of a sharp corner
    core = o["edge"] == 0
    assert np.ptp(o["height"][inside & core]) < 1e-6                                # and no seam in the middle of the bar


def test_a_row_sets_every_rivet_at_its_place():
    o = draw("box 0 0 256 40 h=0.3\nrow 8 20 248 20 step=16 r=3")
    assert len(np.unique(o["id"][:40])) == 1 + 16
    at = o["dots"][20, 8:249:16]
    assert at.min() == 1 and o["dots"][20, 16::16].max() == 0
    assert len(np.unique(draw("row 8 20 248 20 n=5 r=3")["id"])) == 1 + 5
    a, b = draw("row 8 20 100 20 step=9 r=3")["mask"], draw("disc 8 20 r=3\ndisc 17 20 r=3")["mask"]
    assert np.array_equal(a[:, :20], b[:, :20])


def test_wrap():
    line = "box -10 30 20 60 h=0.5"
    assert draw(line)["mask"][40, 250] == 0
    assert draw(line, wrap="x")["mask"][40, 250] == 1
    assert draw("disc 0 0 r=20 h=0.5", wrap="both")["mask"][250, 250] == 1


def test_copies():
    a = draw("box 10 0 12 40 h=0.4 copies=6 dx=8")
    b = draw("\n".join(f"box {10 + 8 * i} 0 {12 + 8 * i} 40 h=0.4" for i in range(6)))
    assert all(np.array_equal(a[k], b[k]) for k in a)


@pytest.mark.parametrize("text, says", [
    ("plate 0 0 1 1", "starts with a kind"), ("box 0 0 1", "takes 4 numbers"), ("bar 0 0 9 9 h=0.4", "needs w="), ("row 0 0 9 9 r=1", "either n="),
    ("box 0 0 9 9 z=3", "no option 'z'"), ("box 0 0 9 9 h=3", "outside -1 to 1"), ("box 0 0 9 9 h=0.1 up=0.2", "not both"), ("", "no parts"),
    ("box 0 0 9 x", "takes a number"), ("box 0 0 9 9 copies=3", "needs dx="), ("box 0 0 9 9 p=oval", "no cross-section")])
def test_errors_say_the_line_and_what_to_write(text, says):
    with pytest.raises(LayoutError, match=says) as e:
        read("\n# a comment\n" + text if text else text)
    assert e.value.line == (3 if text else 1)
    r = compile_recipe(f'g = layout(parts="""{text}""")\nmaterial(base=surface(albedo="#808080", roughness=0.5, metallic=0, height=g.height))', "x.pat")
    assert [d.code for d in r.diagnostics] == ["E205"] and says in r.diagnostics[0].message


def test_the_examples_in_the_hints_are_right():
    assert len(read("\n".join(EXAMPLES.values()))) == len(EXAMPLES)
    assert table(P._ctx((64, 64), decl=D), D.full_params({"parts": EXAMPLES["row"]})).shape[1] == 4


def test_each_part_can_have_its_own_colour():
    text = "box 0 0 128 256 h=0.5 c=#ff8000  # a comment with c=#00ff00\nbox 128 0 200 256 h=0.5 c=#204060\ndisc 60 60 r=20 h=0.6"
    got = draw(text, 64)["color"][..., :3]
    lin = lambda v: v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4
    assert np.allclose(got[40, 5], [1, lin(0x80 / 255), 0], atol=1e-4) and np.allclose(got[40, 40], [lin(v / 255) for v in (0x20, 0x40, 0x60)], atol=1e-4)
    assert np.allclose(got[15, 15], 1) and np.allclose(got[40, 60], 1)                       # no c=, and no part


def test_familiar_words_and_thousands_of_parts():
    from patina.tex.reference.layout import read
    kinds = [p.kind for p in read("line 0 0 9 9 w=1\nstroke 0 0 9 9 w=1\npath 0 0 5 9 9 9 w=1\nrect 0 0 9 9\ncircle 5 5 r=2\npolygon 0 0 9 0 5 9")]
    assert kinds == ["bar", "bar", "curve", "box", "disc", "poly"]
    assert len(read("\n".join(f"disc {i % 100} {i // 100} r=0.4" for i in range(9000)))) == 9000
