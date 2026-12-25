"""Kernels and pass emitters shared by the spatial / height / distance nodes.

Not a node module (the leading underscore keeps the registry from treating it as
one). Node modules import the kernels and list them in ``kernels=``.

- ``emit_blur``: the blur node's passes (direct or decimated) between any two handles.
- ``emit_morph``: exact grey-scale min/max over a disc (sparse table + row windows).
- ``emit_jfa``: periodic 1+JFA nearest-seed field.
"""

from __future__ import annotations

from patina.core.registry import Color, Gray, GrayOrColor, Like, Vec2, kernel
from patina.tex.nodes.blur import BLUR_AXIS, BLUR_DOWN, BLUR_UP
from patina.tex.reference.blur import blur_plan, gaussian_weights
from patina.tex.reference.jfa import jfa_steps
from patina.tex.reference.morph import morph_groups, ring_table

BLUR_KERNELS = (BLUR_AXIS, BLUR_DOWN, BLUR_UP)

MORPH_STEP = kernel(
    "morph_step", "filter/morph_step.wgsl",
    params=[("step", "i32"), ("op", "u32")],
    inputs={"src": GrayOrColor}, outputs={"dst": Like("src")}, neighbourhood=True)
MORPH_ACC = kernel(
    "morph_acc", "filter/morph_acc.wgsl",
    params=[("span", "i32"), ("op", "u32"), ("has_prev", "u32")],
    inputs={"tk": GrayOrColor, "prev": GrayOrColor}, outputs={"dst": Like("tk")}, table="vec4<f32>",
    neighbourhood=True)
MORPH_RING = kernel(
    "morph_ring", "filter/morph_ring.wgsl",
    params=[("op", "u32")],
    inputs={"src": GrayOrColor, "prev": GrayOrColor}, outputs={"dst": Like("src")},
    table="vec4<f32>", neighbourhood=True)
MORPH_SUB = kernel(
    "morph_sub", "filter/morph_sub.wgsl",
    inputs={"a": GrayOrColor, "b": GrayOrColor}, outputs={"dst": Like("a")})
MORPH_KERNELS = (MORPH_STEP, MORPH_ACC, MORPH_RING)

JFA_INIT = kernel(
    "jfa_init", "distance/jfa_init.wgsl",
    params=[("seed_off", "u32")], inputs={"mask": Gray}, outputs={"dst": Vec2})
JFA_STEP = kernel(
    "jfa_step", "distance/jfa_step.wgsl",
    params=[("step", "i32")], inputs={"src": Vec2}, outputs={"dst": Vec2}, neighbourhood=True)
JFA_KERNELS = (JFA_INIT, JFA_STEP)


EXPOSURE = kernel(
    "exposure", "filter/exposure.wgsl", params=[("strength", "f32")],
    inputs={"height": Gray, "around": Gray, "soft": Color}, outputs={"dst": Gray})


def emit_exposure(plan, h, soft, steps, label="exposure"):
    """Wears a height down where it stands out: for every (sigma in texels, strength), h -= strength * softness *
    max(h - blur(h), 0). soft: a Color handle, softness in its blue channel. Returns the worn height's handle."""
    around, spare = plan.temp(Gray), plan.temp(Gray)
    for sigma, k in steps:
        emit_blur(plan, h, around, sigma, f"{label}_blur")
        plan.dispatch(EXPOSURE, params={"strength": k}, inputs={"height": h, "around": around, "soft": soft},
                      outputs={"dst": spare}, label=label)
        h, spare = spare, h
    return h


def emit_blur(plan, src, dst, sigma: float, label="blur"):
    """The blur node's passes from src to dst (sigma in texels); same plan as blur_passes."""
    size = plan.ctx.size
    f, s = blur_plan(sigma, size[0])
    w = gaussian_weights(s)
    r = (len(w) - 1) // 2
    t = src.type
    if f > 1:
        low = (size[0] // f, size[1] // f)
        a, b = plan.temp(t, low), plan.temp(t, low)
        plan.dispatch(BLUR_DOWN, params={"factor": f}, inputs={"src": src}, outputs={"dst": a},
                      label=f"{label}_down")
        plan.dispatch(BLUR_AXIS, params={"axis": (1, 0), "radius": r}, inputs={"src": a},
                      outputs={"dst": b}, table=w, label=f"{label}_x")
        plan.dispatch(BLUR_AXIS, params={"axis": (0, 1), "radius": r}, inputs={"src": b},
                      outputs={"dst": a}, table=w, label=f"{label}_y")
        plan.dispatch(BLUR_UP, params={"factor": f}, inputs={"src": a}, outputs={"dst": dst},
                      label=f"{label}_up")
    else:
        tmp = plan.temp(t)
        plan.dispatch(BLUR_AXIS, params={"axis": (1, 0), "radius": r}, inputs={"src": src},
                      outputs={"dst": tmp}, table=w, label=f"{label}_x")
        plan.dispatch(BLUR_AXIS, params={"axis": (0, 1), "radius": r}, inputs={"src": tmp},
                      outputs={"dst": dst}, table=w, label=f"{label}_y")


def blur_shift_tol(sigma: float, size: int, shift) -> float:
    """Roll error bound of one emit_blur: 0 when exact, 1/255 on the decimated path."""
    f, _ = blur_plan(sigma, size)
    if f == 1 or (shift[0] % f == 0 and shift[1] % f == 0):
        return 0.0
    return 1.0 / 255.0


def emit_morph(plan, src, dst, radius: float, op: str, label="morph",
               step_kernel=MORPH_STEP, acc_kernel=MORPH_ACC):
    """min (op="min") or max over the disc of radius texels, exactly, from src to dst.

    Level k of the sparse table holds op over [x, x + 2^k); level 0 is src itself.
    Rows of the disc are grouped by the level their window 2w + 1 needs; one
    accumulation pass per group; then one pass adds the bilinear ring samples at
    radius r (ring_table) and writes dst.
    """
    groups = morph_groups(radius)
    top = max(groups)
    o = 1 if op == "max" else 0
    t = src.type
    levels = [plan.temp(t), plan.temp(t)] if top > 0 else []
    accs = [plan.temp(t), plan.temp(t)]
    level, acc, ai = src, None, 0
    for k in range(top + 1):
        if k > 0:
            nxt = levels[(k - 1) % 2]
            plan.dispatch(step_kernel, params={"step": 1 << (k - 1), "op": o},
                          inputs={"src": level}, outputs={"dst": nxt}, label=f"{label}_l{k}")
            level = nxt
        if k in groups:
            out = accs[ai]
            ai ^= 1
            plan.dispatch(acc_kernel,
                          params={"span": 1 << k, "op": o, "has_prev": 0 if acc is None else 1},
                          inputs={"tk": level, "prev": acc if acc is not None else level},
                          outputs={"dst": out}, table=groups[k], label=f"{label}_acc{k}")
            acc = out
    plan.dispatch(MORPH_RING, params={"op": o}, inputs={"src": src, "prev": acc},
                  outputs={"dst": dst}, table=ring_table(radius), label=f"{label}_ring")


def emit_jfa(plan, mask, seed_off: bool, label="jfa"):
    """Returns a Vec2 temp with the nearest-seed coordinate per texel (-1 = none)."""
    a, b = plan.temp(Vec2), plan.temp(Vec2)
    plan.dispatch(JFA_INIT, params={"seed_off": 1 if seed_off else 0},
                  inputs={"mask": mask}, outputs={"dst": a}, label=f"{label}_init")
    for s in jfa_steps(max(plan.ctx.size)):
        plan.dispatch(JFA_STEP, params={"step": s}, inputs={"src": a}, outputs={"dst": b},
                      label=f"{label}_{s}")
        a, b = b, a
    return a
