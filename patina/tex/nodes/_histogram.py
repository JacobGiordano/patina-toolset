"""Shared histogram passes of auto_levels and histogram_scan (not a node: the leading "_" keeps
the registry from importing it as one).

Without atomics (internals 3.1) the histogram is built per 16 x 16 block, one invocation per block
with a private 256-bin array, then summed by 2 x 2 tree reductions:

    src --hist_minmax--> (min, max) per block --hist_minmax_reduce x log2(blocks)--> 1 x 1 (min, max)
    src + (min, max) --hist_block--> block histograms (Id texture, 16 x 16 per block)
        --hist_reduce x log2(blocks)--> one 16 x 16 histogram
    histogram + (min, max) --hist_level--> 1 x 1 Color (quantile lo, quantile hi, min, max)

All data channels are pooled (a Color texel counts three times). Counts are exact, so the
result does not depend on where the image starts (roll invariant). The numpy mirror is
patina/tex/reference/histogram.py.
"""

from __future__ import annotations

from patina.core.registry import Color, GrayOrColor, Id, Vec2, kernel

BLOCK = 16

HIST_MINMAX = kernel("hist_minmax", "tone/hist_minmax.wgsl", inputs={"src": GrayOrColor},
                     outputs={"dst": Vec2})
HIST_MINMAX_REDUCE = kernel("hist_minmax_reduce", "tone/hist_minmax_reduce.wgsl", inputs={"src": Vec2},
                            outputs={"dst": Vec2})
HIST_BLOCK = kernel("hist_block", "tone/hist_block.wgsl", inputs={"src": GrayOrColor, "mm": Vec2},
                    outputs={"dst": Id})
HIST_REDUCE = kernel("hist_reduce", "tone/hist_reduce.wgsl", inputs={"src": Id}, outputs={"dst": Id})
HIST_LEVEL = kernel("hist_level", "tone/hist_level.wgsl", params=[("p_lo", "f32"), ("p_hi", "f32")],
                    inputs={"hist": Id, "mm": Vec2}, outputs={"dst": Color})
KERNELS = (HIST_MINMAX, HIST_MINMAX_REDUCE, HIST_BLOCK, HIST_REDUCE, HIST_LEVEL)


def _half(n: tuple[int, int]) -> tuple[int, int]:
    return ((n[0] + 1) // 2, (n[1] + 1) // 2)


def histogram_levels(plan, src, p_lo: float, p_hi: float):
    """Record the passes; return the 1 x 1 Color handle (quantile p_lo, quantile p_hi, min, max)."""
    w, h = plan.ctx.size
    nb = (-(-w // BLOCK), -(-h // BLOCK))
    mm = plan.temp(Vec2, nb)
    plan.dispatch(HIST_MINMAX, inputs={"src": src}, outputs={"dst": mm}, label="hist_minmax")
    while mm.size != (1, 1):
        nxt = plan.temp(Vec2, _half(mm.size))
        plan.dispatch(HIST_MINMAX_REDUCE, inputs={"src": mm}, outputs={"dst": nxt}, label="hist_minmax_reduce")
        mm = nxt
    hist = plan.temp(Id, (nb[0] * BLOCK, nb[1] * BLOCK))
    plan.dispatch(HIST_BLOCK, inputs={"src": src, "mm": mm}, outputs={"dst": hist}, size=nb,
                  label="hist_block")
    blocks = nb
    while blocks != (1, 1):
        blocks = _half(blocks)
        nxt = plan.temp(Id, (blocks[0] * BLOCK, blocks[1] * BLOCK))
        plan.dispatch(HIST_REDUCE, inputs={"src": hist}, outputs={"dst": nxt}, label="hist_reduce")
        hist = nxt
    lv = plan.temp(Color, (1, 1))
    plan.dispatch(HIST_LEVEL, params={"p_lo": float(p_lo), "p_hi": float(p_hi)},
                  inputs={"hist": hist, "mm": mm}, outputs={"dst": lv}, label="hist_level")
    return lv


__all__ = ["BLOCK", "KERNELS", "histogram_levels"]
