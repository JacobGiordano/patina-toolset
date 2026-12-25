"""Internal nodes that turn a supersampled render into its final size (``evaluate(..., supersample=k)``).

Hidden like the layer stack's nodes: the evaluator puts them behind the requested fields. ``factor`` x ``factor`` texels become
one. The channels of a material are shrunk together (``lib/surface.wgsl``, as the mips of an export are), ids are picked, never
averaged, and every other field is averaged.
"""

from __future__ import annotations

from patina.core.registry import Color, Gray, Id, Int, Like, Numeric, TestSpec, Vec3, node

MAX_FACTOR = 8
FACTOR = Int(1, MAX_FACTOR, default=2, doc="texels along each side that become one; a power of two")
SKIP = dict(fuzz_overrides={"factor": lambda rng: int(rng.choice([1, 2, 4, 8]))}, skip=("roll", "resolution"),
            skip_reason="the output is smaller than the input: no per-texel shift or downsample (tests/test_supersample.py checks "
                        "both on whole materials)")


def _small(size, params):
    return max(1, size[0] // params["factor"]), max(1, size[1] // params["factor"])


@node(
    "shrink", category="stack", version=1, hidden=True,
    inputs={"x": Numeric}, outputs={"out": Like("x")}, output_sizes={"out": _small},
    params={"factor": FACTOR},
    tileable=True, res_stable=False,
    wgsl="stack/shrink.wgsl", reference="patina.tex.reference.surface:node_shrink", ranges=None,
    tests=TestSpec(reference_tol=2e-5, **SKIP),
    doc="Mean of factor x factor texels.",
)
def shrink(ctx, x, factor): ...


@node(
    "shrink_normal", category="stack", version=1, hidden=True,
    inputs={"x": Vec3}, outputs={"out": Vec3}, output_sizes={"out": _small},
    params={"factor": FACTOR},
    tileable=True, res_stable=False,
    wgsl="stack/shrink_normal.wgsl", reference="patina.tex.reference.surface:node_shrink_normal", ranges=None,
    tests=TestSpec(reference_tol=2e-5, **SKIP),
    doc="Mean direction of factor x factor unit vectors (a normal looked at on its own; a material's goes through shrink_surface).",
)
def shrink_normal(ctx, x, factor): ...


@node(
    "shrink_id", category="stack", version=1, hidden=True,
    inputs={"x": Id}, outputs={"out": Id}, output_sizes={"out": _small},
    params={"factor": FACTOR},
    tileable=True, res_stable=False,
    wgsl="stack/shrink_id.wgsl", reference="patina.tex.reference.surface:node_shrink_id", ranges=None,
    tests=TestSpec(**SKIP),
    doc="The id most of the factor x factor texels have (the first in reading order when several do).",
)
def shrink_id(ctx, x, factor): ...


_CHANNELS = {"albedo": Color, "opacity": Gray, "normal": Vec3, "roughness": Gray, "metallic": Gray}


@node(
    "shrink_surface", category="stack", version=1, hidden=True,
    inputs=dict(_CHANNELS), outputs=dict(_CHANNELS), default_output="albedo", output_sizes=dict.fromkeys(_CHANNELS, _small),
    params={"factor": FACTOR},
    tileable=True, res_stable=False,
    wgsl="stack/shrink_surface.wgsl", reference="patina.tex.reference.surface:node_shrink_surface", ranges=None,
    # the roughness is a fourth root: near a mirror the last bits of the normal's length show
    tests=TestSpec(reference_tol=2e-4, **SKIP),
    doc="The surface maps of a material shrunk together, so that they reflect like the texels they replace.",
)
def shrink_surface(ctx, albedo, opacity, normal, roughness, metallic, factor): ...
