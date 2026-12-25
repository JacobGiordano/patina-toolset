"""triplanar_sample: hidden per-channel node behind the asset language's ``triplanar(...)``
.

``triplanar("tiles/olive_paint.pat", prop.position, prop.normal_ws, scale=0.5)`` compiles to one
``triplanar_source`` feed (the tiling recipe rendered once by ``patina.tex.atlas``) and one
``triplanar_sample`` per channel (albedo, roughness, metallic, height), wrapped in a surface.
"""

from patina.core.registry import Float, GrayOrColor, Like, TestSpec, Vec3, node


@node(
    "triplanar_sample", category="mesh", version=1, hidden=True,
    inputs={"tile": GrayOrColor, "position": Vec3, "normal": Vec3},
    outputs={"out": Like("tile")}, default_output="out",
    params={
        "scale": Float(0.001, 100.0, default=1.0, doc="metres per tile"),
        "sharpness": Float(1.0, 64.0, default=4.0,
                           doc="blend exponent on |normal|: 1 soft, 4 usual, 16+ hard face changes"),
    },
    tileable=False, res_stable=False,
    wgsl="atlas/triplanar.wgsl", entry="main",
    reference="patina.tex.reference.atlas:triplanar_sample",
    tests=TestSpec(reference_tol=2e-5,
                   fuzz_overrides={"scale": lambda rng: float(rng.uniform(0.05, 4.0))}),
    doc="One channel of a tiling material projected along the world axes and blended by "
        "|normal|^sharpness; the tile is read with wrapped bilinear sampling at its own size.",
)
def triplanar_sample(ctx, tile, position, normal, scale, sharpness): ...
