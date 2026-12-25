"""folded: a sheet that was folded up and spread out again. Reference and full description: patina/tex/reference/folded.py."""

from patina.core.registry import Float, Gray, IntVec2Param, Seed, TestSpec, kernel, node
from patina.tex.reference.folded import BLUR, LINE, UNIT, grid, panel, unfolded

FOLDED = kernel("folded_k", "pattern/folded.wgsl",
                params=[("cells", "i32"), ("rows", "u32"), ("columns", "u32"), ("blur", "f32"), ("wide", "f32"), ("unit", "f32"), ("rub", "i32"), ("seed", "u32")],
                outputs={"height": Gray, "crease": Gray}, table="f32")


def folded_passes(plan):
    p = plan.params
    count = (int(p["count"][0]), int(p["count"][1]))
    n, size = grid(count), panel(count)
    plan.dispatch(FOLDED, params={"cells": n, "rows": count[1], "columns": count[0], "blur": BLUR / n, "wide": LINE * size, "unit": UNIT * size,
                                  "rub": max(int(3 / size), 1), "seed": p["seed"]},
                  outputs={n: plan.output(n) for n in FOLDED.outputs}, table=unfolded(plan.ctx, p), label="folded")


@node(
    "folded", category="pattern", version=1,
    outputs={"height": Gray, "crease": Gray}, default_output="height",
    params={
        "count": IntVec2Param(1, 16, default=(5, 6), doc="panels across and down between the folds. The folds that run across were made first and go right through; "
                              "the ones that run down turn over and shift in every strip (rotate90 for the other way round)"),
        "fold": Float(0.0, 1.0, default=0.4, doc="how far the folds still stand up: 0 = no folds, only rumples (count then sets their size), 0.4 = spread out "
                                                "and lain on for a while, 1 = just unfolded"),
        "rumple": Float(0.0, 1.0, default=0.45, doc="loose cloth between the folds: 0 = pulled flat, 0.45 = spread out by hand, 1 = thrown down"),
        "crumple": Float(0.0, 1.0, default=0.5, doc="small sharp creases from being handled, stuffed away and stepped on: 0 = none (new, ironed), 0.5 = used tarpaulin, "
                                                    "1 = paper out of the bin"),
        "stiff": Float(0.0, 1.0, default=0.5, doc="0 = thin and soft, many small round folds that leave no mark (bed sheet, silk), 0.5 = canvas, tarpaulin, 1 = paper, foil, stiff "
                                                 "plastic: few large flat faces with sharp edges"),
        "uneven": Float(0.0, 1.0, default=0.5, doc="0 = folded with a ruler, 1 = folded by hand several times: unequal panels, folds that are missing, faint or doubled"),
        "seed": Seed(),
    },
    tileable=True, res_stable=True, passes=folded_passes, kernels=(FOLDED,), reference="patina.tex.reference.folded:folded",
    ranges={"height": (0.0, 1.0), "crease": (0.0, 1.0)},
    tests=TestSpec(
        skip=("seam",),
        skip_reason="crease: a few thin lines on an empty sheet, so one that touches the image border steps more than the mean step the check "
                    "compares with; tests/test_cloth.py checks the wrap of both outputs against the largest steps"),
    doc="Tarpaulin, canvas, a bed sheet, paper, a flag: a sheet that was folded up and spread out again. Its shape is worked out as cloth finds it (it bends, "
        "but does not stretch), so panels tilt, folds run from crossing to crossing, and sharp crumples have flat faces between them. height: 0.5 = lying flat; "
        "with relief = a fifth of a panel (0.04 for five panels) the slopes are true, less = pressed flat. crease: 1 on the lines of the folds and on "
        "sharp crumples, broken up as rubbed cloth is: make it paler or bare there. Weave or grain goes on top: height = f.height + 0.01 * w.height.",
)
def folded(ctx, count, fold, rumple, crumple, stiff, uneven, seed): ...
