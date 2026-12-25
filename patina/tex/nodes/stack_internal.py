"""Internal field nodes of the layer stack.

Not recipe nodes: they are declared hidden, so `patina nodes`, `describe`, the generated node docs
and the recipe namespace never show them (a recipe naming one gets the usual unknown-name error).
The evaluator's stack expansion (``patina.core.stack.expand``) turns the bundle nodes ``surface``,
``layer``, ``below`` and ``material`` into these plus a few public nodes (``const_gray``,
``const_color``, ``normal_from_height``, ``ao``, ``curvature``). ``tests/test_node_properties.py``
runs the property harness on them with the public nodes (``Registry.all_nodes()``), the
fresh-process check included.
"""

from __future__ import annotations

from patina.core.registry import (FP32_EPS, Bool, Color, Enum, Float, Gray, GrayOrColor, Like, TestSpec, Vec2, Vec3,
                                  kernel, node)
from patina.lang.sig import AMOUNT_MAX, LEVEL_MAX, RAGGED_MAX
from patina.tex.nodes._histogram import BLOCK, HIST_MINMAX, HIST_MINMAX_REDUCE, KERNELS, histogram_levels
from patina.tex.reference.stack import BLEND_MODES, MODES

# Height-mode parameter ranges AMOUNT_MAX / LEVEL_MAX are shared with the compiler (HEIGHT_MODES in
# patina/lang/sig.py), which reports out-of-range recipe values with a span; here they bound IR
# values (E205).


@node(
    "stack_height", category="stack", version=3, hidden=True,
    inputs={"below": Gray},
    optional_inputs={"mask": Gray, "profile": Gray, "guide": Gray},
    outputs={"height": Gray, "alpha": Gray, "mask": Gray}, default_output="height",
    params={
        "mode": Enum(*MODES, default="keep", doc="height mode of the layer"),
        "amount": Float(0.0, AMOUNT_MAX, default=1.0, doc="add: thickness; subtract: depth (height units)"),
        "level": Float(-LEVEL_MAX, LEVEL_MAX, default=0.0, doc="candidate height offset l"),
        "scale": Float(-LEVEL_MAX, LEVEL_MAX, default=1.0, doc="candidate height scale t"),
        "range": Float(0.0, AMOUNT_MAX, default=1.0, doc="height_blend: r"),
        "softness": Float(0.0, AMOUNT_MAX, default=0.0, doc="edge width s in height units; 0 = hard"),
        "opacity": Float(0.0, 1.0, default=1.0, doc="layer opacity"),
        "fillet": Float(0.0, AMOUNT_MAX, default=0.0, doc="height_max: how high the layer banks up at a contact (height units)"),
    },
    tileable=True, res_stable=True,
    wgsl="stack/stack_height.wgsl",
    reference="patina.tex.reference.stack:stack_height",
    ranges=None,
    # heights are unbounded, and a driver may fuse level + scale * p into one step
    tests=TestSpec(reference_rtol=4 * FP32_EPS),
    doc="One layer's height mode: new height, coverage alpha and the effective mask.",
)
def stack_height(ctx, below, mask, profile, guide, mode, amount, level, scale, range, softness, opacity, fillet): ...


SETTLE_SCALE = kernel("settle_scale", "stack/settle_scale.wgsl", params=[("k", "f32")], inputs={"src": Gray}, outputs={"dst": Gray})
SETTLE_NOISE = kernel("settle_noise", "stack/settle_noise.wgsl", params=[("ragged", "f32")], inputs={"src": Gray, "lv": "Color"}, outputs={"dst": Gray})
SETTLE_DIFF = kernel("settle_diff", "stack/settle_diff.wgsl", inputs={"a": Gray, "b": Gray, "c": Gray}, outputs={"dst": Gray})
SETTLE_OUT = kernel("settle_out", "stack/settle_out.wgsl", params=[("find", "f32")], inputs={"guide": Gray, "noise": Gray, "lv": "Color"}, outputs={"dst": Gray})


def stack_settle_passes(plan):
    p, i = plan.params, plan.input
    own, gap, noise, rough = (plan.temp(Gray) for _ in range(4))
    plan.dispatch(SETTLE_SCALE, params={"k": p["scale"]}, inputs={"src": i("profile")}, outputs={"dst": own}, label="settle_scale")
    plan.dispatch(SETTLE_DIFF, inputs={"a": i("below"), "b": own, "c": i("guide")}, outputs={"dst": gap}, label="settle_gap")
    plan.dispatch(SETTLE_NOISE, params={"ragged": p["ragged"]}, inputs={"src": i("noise"), "lv": histogram_levels(plan, gap, 0.16, 0.84)},
                  outputs={"dst": noise}, label="settle_noise")
    plan.dispatch(SETTLE_SCALE, params={"k": 0.0}, inputs={"src": i("guide")}, outputs={"dst": own}, label="settle_zero")
    plan.dispatch(SETTLE_DIFF, inputs={"a": gap, "b": noise, "c": own}, outputs={"dst": rough}, label="settle_rough")
    plan.dispatch(SETTLE_OUT, params={"find": 1.0 if p["find"] else 0.0},
                  inputs={"guide": i("guide"), "noise": noise, "lv": histogram_levels(plan, rough, p["share"], p["share"])},
                  outputs={"dst": plan.output("out")}, label="settle_out")


@node(
    "stack_settle", category="stack", version=1, hidden=True,
    inputs={"below": Gray, "profile": Gray, "guide": Gray, "noise": Gray},
    outputs={"out": Gray}, default_output="out",
    params={
        "scale": Float(-LEVEL_MAX, LEVEL_MAX, default=1.0, doc="candidate height scale t"),
        "share": Float(0.0, 1.0, default=0.3, doc="share of the image where the layer lies above the surface below"),
        "find": Bool(default=True, doc="look for the level that covers share; False: only the noise"),
        "ragged": Float(0.0, RAGGED_MAX, default=0.3, doc="strength of the noise, for the unevenness of the surface below"),
    },
    tileable=True, res_stable=True,
    passes=stack_settle_passes, kernels=KERNELS + (SETTLE_SCALE, SETTLE_DIFF, SETTLE_NOISE, SETTLE_OUT),
    reference="patina.tex.reference.stack:stack_settle",
    ranges=None,
    # heights of up to 100 units: the quantile comes from 256 bins
    tests=TestSpec(reference_tol=2e-4, res_tol=0.2),
    doc="covers and ragged of the height modes: what the layer's own height counts from.",
)
def stack_settle(ctx, below, profile, guide, noise, scale, share, find, ragged): ...


@node(
    "stack_mix", category="stack", version=1, hidden=True,
    inputs={"below": GrayOrColor, "top": GrayOrColor, "alpha": Gray},
    outputs={"out": Like("below", "top")},
    params={"weight": Float(0.0, 1.0, default=1.0, doc="per-channel opacity o_ch"),
            "mode": Enum(*BLEND_MODES, default="normal",
                         doc="normal: the layer's value; multiply: below * top (stains, tints)")},
    tileable=True, res_stable=True,
    wgsl="stack/stack_mix.wgsl",
    reference="patina.tex.reference.stack:stack_mix",
    doc="One channel of a layer over the stack: below + alpha * weight * (c - below), c = top "
        "(normal) or below * top (multiply).",
)
def stack_mix(ctx, below, top, alpha, weight, mode): ...


@node(
    "stack_occlude", category="stack", version=1, hidden=True,
    inputs={"a": Gray, "b": Gray}, outputs={"out": Gray},
    tileable=True, res_stable=True,
    wgsl="stack/stack_occlude.wgsl",
    reference="patina.tex.reference.stack:stack_occlude",
    doc="a * (1 - clamp(b)): coverage left over under a later layer (statistics).",
)
def stack_occlude(ctx, a, b): ...


@node(
    "stack_decode_normal", category="stack", version=1, hidden=True,
    inputs={"enc": Color}, outputs={"out": Vec3},
    tileable=True, res_stable=True,
    wgsl="stack/stack_decode_normal.wgsl",
    reference="patina.tex.reference.stack:stack_decode_normal",
    doc="Encoded normal map (0.5 + 0.5 n) to the unit tangent-space vector n.",
)
def stack_decode_normal(ctx, enc): ...


@node(
    "stack_hrange", category="stack", version=1, hidden=True,
    inputs={"h": Gray}, outputs={"out": Gray},
    params={
        "lo": Float(-LEVEL_MAX * AMOUNT_MAX, LEVEL_MAX * AMOUNT_MAX, default=0.0,
                    doc="raw height that maps to 0"),
        "hi": Float(-LEVEL_MAX * AMOUNT_MAX, LEVEL_MAX * AMOUNT_MAX, default=1.0,
                    doc="raw height that maps to 1"),
    },
    tileable=True, res_stable=True,
    wgsl="stack/stack_hrange.wgsl",
    reference="patina.tex.reference.stack:stack_hrange",
    ranges={"out": (0.0, 1.0)},
    doc="Height normalised to a fixed range (material(height_range=(lo, hi))): clamp((h - lo) / (hi - lo), 0, 1).",
)
def stack_hrange(ctx, h, lo, hi): ...

# --- reductions: outputs of a fixed size (NodeDecl.output_sizes)

HNORM_APPLY = kernel("stack_hnorm", "stack/stack_hnorm.wgsl", inputs={"h": Gray, "mm": Vec2},
                     outputs={"dst": Gray})
SUM_BLOCK = kernel("stack_sum_block", "stack/stack_sum_block.wgsl",
                   inputs={"mask": Gray, "alpha": Gray, "visible": Gray}, outputs={"dst": Color})
SUM_REDUCE = kernel("stack_sum_reduce", "stack/stack_sum_reduce.wgsl", inputs={"src": Color},
                    outputs={"dst": Color})


def _half(n):
    return ((n[0] + 1) // 2, (n[1] + 1) // 2)


def _blocks(size):
    return (-(-size[0] // BLOCK), -(-size[1] // BLOCK))


def _tree(plan, first_kernel, first_inputs, reduce_kernel, ftype, out):
    """first_kernel per 16 x 16 block, then 2 x 2 reductions; the last pass writes ``out`` (1 x 1)."""
    nb = _blocks(plan.ctx.size)
    cur = out if nb == (1, 1) else plan.temp(ftype, nb)
    plan.dispatch(first_kernel, inputs=first_inputs, outputs={"dst": cur}, size=nb,
                  label=first_kernel.name)
    while cur.size != (1, 1):
        nxt_size = _half(cur.size)
        nxt = out if nxt_size == (1, 1) else plan.temp(ftype, nxt_size)
        plan.dispatch(reduce_kernel, inputs={"src": cur}, outputs={"dst": nxt}, size=nxt_size,
                      label=reduce_kernel.name)
        cur = nxt


def _hnorm_passes(plan):
    h, rng = plan.input("h"), plan.output("range")
    _tree(plan, HIST_MINMAX, {"src": h}, HIST_MINMAX_REDUCE, Vec2, rng)
    plan.dispatch(HNORM_APPLY, inputs={"h": h, "mm": rng}, outputs={"dst": plan.output("out")},
                  label="stack_hnorm")


@node(
    "stack_hnorm", category="stack", version=1, hidden=True,
    inputs={"h": Gray}, outputs={"out": Gray, "range": Vec2},
    output_sizes={"range": (1, 1)},
    tileable=True, res_stable=False,
    passes=_hnorm_passes, kernels=(HIST_MINMAX, HIST_MINMAX_REDUCE, HNORM_APPLY),
    reference="patina.tex.reference.stack:stack_hnorm",
    ranges={"out": (0.0, 1.0), "range": None},
    tests=TestSpec(skip=("roll", "resolution"),
                   skip_reason="global min/max: one 1 x 1 output, no per-texel shift or downsample "
                               "(roll and the exact range are checked in tests/test_stack_nodes.py)"),
    doc="Height normalisation: out = (h - lo) / (hi - lo) (0 if flat); range = (lo, hi), 1 x 1.",
)
def stack_hnorm(ctx, h): ...


def _stats_passes(plan):
    ins = {n: plan.input(n) for n in ("mask", "alpha", "visible")}
    _tree(plan, SUM_BLOCK, ins, SUM_REDUCE, Color, plan.output("stats"))


@node(
    "stack_stats", category="stack", version=1, hidden=True,
    inputs={"mask": Gray, "alpha": Gray, "visible": Gray}, outputs={"stats": Color},
    output_sizes={"stats": (1, 1)},
    tileable=True, res_stable=False,
    passes=_stats_passes, kernels=(SUM_BLOCK, SUM_REDUCE),
    reference="patina.tex.reference.stack:stack_stats",
    ranges=None,
    tests=TestSpec(reference_tol=2e-2, skip=("roll", "resolution"),
                   skip_reason="a sum over the tile: one 1 x 1 output (sums of up to 16384 texels, "
                               "so the tolerance is relative to that; tests/test_stack_nodes.py "
                               "checks the means)"),
    doc="Layer statistics: 1 x 1 record (sum of mask, sum of alpha, sum of visible alpha, texels with alpha over 0.5).",
)
def stack_stats(ctx, mask, alpha, visible): ...
