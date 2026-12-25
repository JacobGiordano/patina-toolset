"""div: arithmetic node behind the recipe operators (internals 1.2); Numeric -> Like(a, b)."""

from patina.core.registry import FP32_EPS, Like, Numeric, TestSpec, node


@node(
    "div", category="math", version=1,
    inputs={"a": Numeric, "b": Numeric},
    outputs={"out": Like("a", "b")}, default_output="out",
    params={},
    tileable=True, res_stable=True,
    wgsl="math/div.wgsl", entry="main",
    reference="patina.tex.reference.arith:div",
    ranges=None,
    # a / b is strongly nonlinear for small b: the box average of a / b at 2048 is not a / b of the
    # 512 samples (mean 0.016 at the harness's inputs, b >= 0.05). The relative check still applies.
    # reference_rtol: WGSL lets a / b be off by 2.5 ulp (NVIDIA uses a reciprocal), and quotients
    # reach ~2000 at the harness's inputs, so 1 ulp there is 1e-4 > the absolute 1e-5.
    tests=TestSpec(res_tol=0.03, reference_rtol=4 * FP32_EPS),
    doc="Quotient a / b (the recipe's /). Divisors closer to 0 than 1e-6 count as +-1e-6, so the result stays finite.",
)
def div(ctx, a, b): ...
