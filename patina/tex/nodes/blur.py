"""blur: wrapped separable Gaussian with a decimation path (exemplar multi-pass filter).

Polymorphic: x is Gray or Color; the kernels are declared GrayOrColor -> Like("src") and
plan.dispatch specialises them on the bound textures' types.

sigma is a Length: a fraction of the tile width in tiling materials; the host
converts it to texels before passes() sees it (internals 4.3).
"""

from patina.core.registry import GrayOrColor, Length, Like, TestSpec, kernel, node
from patina.tex.reference.blur import blur_plan, gaussian_weights

BLUR_AXIS = kernel(
    "blur_axis", "filter/blur_axis.wgsl",
    params=[("axis", "vec2<i32>"), ("radius", "i32")],
    inputs={"src": GrayOrColor}, outputs={"dst": Like("src")}, table="f32", neighbourhood=True)
BLUR_DOWN = kernel(
    "blur_down", "filter/blur_down.wgsl",
    params=[("factor", "i32")], inputs={"src": GrayOrColor}, outputs={"dst": Like("src")},
    neighbourhood=True)
BLUR_UP = kernel(
    "blur_up", "filter/blur_up.wgsl",
    params=[("factor", "i32")], inputs={"src": GrayOrColor}, outputs={"dst": Like("src")},
    neighbourhood=True)


def blur_passes(plan):
    size = plan.ctx.size[0]
    f, sigma = blur_plan(plan.params["sigma"], size)
    w = gaussian_weights(sigma)
    r = (len(w) - 1) // 2
    src, out = plan.input("x"), plan.output("out")
    if f > 1:
        low = (plan.ctx.size[0] // f, plan.ctx.size[1] // f)
        a, b = plan.temp(src.type, low), plan.temp(src.type, low)
        plan.dispatch(BLUR_DOWN, params={"factor": f}, inputs={"src": src}, outputs={"dst": a},
                      label="blur_down")
        plan.dispatch(BLUR_AXIS, params={"axis": (1, 0), "radius": r}, inputs={"src": a},
                      outputs={"dst": b}, table=w, label="blur_x")
        plan.dispatch(BLUR_AXIS, params={"axis": (0, 1), "radius": r}, inputs={"src": b},
                      outputs={"dst": a}, table=w, label="blur_y")
        plan.dispatch(BLUR_UP, params={"factor": f}, inputs={"src": a}, outputs={"dst": out},
                      label="blur_up")
    else:
        t = plan.temp(src.type)
        plan.dispatch(BLUR_AXIS, params={"axis": (1, 0), "radius": r}, inputs={"src": src},
                      outputs={"dst": t}, table=w, label="blur_x")
        plan.dispatch(BLUR_AXIS, params={"axis": (0, 1), "radius": r}, inputs={"src": t},
                      outputs={"dst": out}, table=w, label="blur_y")


def blur_roll_tol(params, size, shift):
    """Exact (1e-5) on the direct path and for shifts that are multiples of f; 1/255 otherwise."""
    f, _ = blur_plan(params["sigma"], size)
    if f == 1 or (shift[0] % f == 0 and shift[1] % f == 0):
        return 1e-5
    return 1.0 / 255.0


@node(
    "blur", category="filter", version=1,
    inputs={"x": GrayOrColor},
    outputs={"out": Like("x")}, default_output="out",
    params={
        "sigma": Length(0.0, 0.25, default=0.01,
                        doc="Gaussian sigma as a fraction of the tile width"),
    },
    tileable=True, res_stable=True, neighbourhood=True,
    passes=blur_passes, kernels=(BLUR_AXIS, BLUR_DOWN, BLUR_UP),
    reference="patina.tex.reference.blur:blur",
    ranges={"out": (0.0, 1.0)},
    tests=TestSpec(reference_tol=1e-4, roll_tol=blur_roll_tol),
    doc="Wrapped Gaussian blur; sigma is a fraction of the tile width. "
        "Wide blurs (sigma above 8 texels) run at a reduced resolution. Gray or Color; the output "
        "has the type of x. sigma is tile widths even after worley, whose distances are cell "
        "widths: a worley distance d at scale s is d / s tile widths.",
)
def blur(ctx, x, sigma): ...
