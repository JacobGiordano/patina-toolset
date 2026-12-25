"""scratches3d: hairline scratches and scuff bundles on a mesh, from its position and normal maps.
The 2D scratches node is drawn in the texel grid and seams at every UV cut; this
one works in metres on the surface, so it runs across cuts. Kernel pattern/scratches3d.wgsl; host
setup, numpy twin and the full description in patina/tex/reference/scratches3d.py."""

from patina.core.registry import (Float, Gray, Int, RegistryError, Seed, TestSpec, Vec2Param,
                                  Vec3, Vec3Param, kernel, node)
from patina.tex.reference.scratches3d import MAX_PER_CELL, check_density, setup

SCRATCHES3D_K = kernel(
    "scratches3d_k", "pattern/scratches3d.wgsl",
    params=[("dir", "vec4<f32>"), ("cell", "f32"), ("inv_cell", "f32"), ("lam", "f32"),
            ("len_lo", "f32"), ("len_hi", "f32"), ("width", "f32"), ("bundle_width", "f32"),
            ("bundle", "i32"), ("spread", "f32"), ("fan", "f32"), ("depth_lo", "f32"),
            ("depth_hi", "f32"), ("breakup", "f32"), ("taper", "f32"), ("texel", "f32"),
            ("cap", "f32"), ("reach", "f32"), ("has_dir", "u32"), ("seed_hash", "u32")],
    inputs={"position": Vec3, "normal": Vec3}, outputs={"out": Gray, "id": Gray})


def scratches3d_passes(plan):
    p = plan.params
    err = check_density(p)
    if err:
        raise RegistryError(f"scratches3d: {err}")
    k = setup(plan.ctx, p)
    plan.dispatch(SCRATCHES3D_K, params=k,
                  inputs={"position": plan.input("position"), "normal": plan.input("normal")},
                  outputs={"out": plan.output("out"), "id": plan.output("id")},
                  label=plan.decl.name)


_RES = ("the harness's smooth test fields are no positions or normals (they swing 0.9 units over "
        "1/32 of the tile); tests/test_scratches3d.py checks 512 vs 2048 on a planar position map")

# The property harness feeds random positions in a 1 m cube: keep cells small enough to stay
# within MAX_PER_CELL and the reference quick.
_FUZZ = {
    "density": lambda rng: float(rng.uniform(0.0, 300.0)),
    "length": lambda rng: tuple(float(x) for x in rng.uniform(0.01, 0.15, 2)),
    "bundle_size": lambda rng: int(rng.integers(1, 5)),
    "bundle_width": lambda rng: float(rng.uniform(0.0, 0.03)),
    "width": lambda rng: float(rng.uniform(0.0001, 0.01)),
}


@node(
    "scratches3d", category="pattern", version=1,
    inputs={"position": Vec3, "normal": Vec3},
    outputs={"out": Gray, "id": Gray}, default_output="out",
    params={
        "density": Float(0.0, 20000.0, default=300.0,
                         doc="strokes per square metre of surface (each stroke is bundle_size "
                             "hairlines): 20-50 light handling marks, 300 a worn prop, 800-1000 a "
                             "heavily scratched tool. density x cell area may give at most "
                             f"{MAX_PER_CELL} strokes per cell (cell about 1.55 x (0.65 x longest "
                             "length + bundle_width / 2 + width / 2))"),
        "length": Vec2Param(0.001, 2.0, default=(0.03, 0.15),
                            doc="random stroke length range (lo, hi) in metres; hairlines of a "
                                "bundle are 0.7-1.0 x it"),
        "width": Float(0.00005, 0.05, default=0.0008,
                       doc="widest hairline in metres (0.0003-0.001 = hairline in paint, "
                           "0.002-0.005 = gouge); each hairline is 0.6-1.0 x it; thinner than a "
                           "texel renders as a fainter line"),
        "depth": Vec2Param(0.0, 1.0, default=(0.3, 1.0),
                           doc="random strength range (lo, hi) of each hairline"),
        "direction": Vec3Param(-1.0, 1.0, default=(0.0, 0.0, 1.0),
                               doc="main world direction (x, y, z), projected onto the surface; "
                                   "(0, 0, 1) = vertical runs on walls (+Z is up). Where the "
                                   "surface faces along it (tops, bottoms) and with (0, 0, 0) the "
                                   "directions are random"),
        "spread": Float(0.0, 180.0, default=40.0,
                        doc="random turn of each stroke around direction, total range in degrees "
                            "(0 = parallel, brushed; 180 = any direction)"),
        "bundle_size": Int(1, 32, default=3,
                           doc="hairlines per stroke: 1 = single scratches; 3-10 = a scuff, one "
                               "sweep of something gritty (near-parallel hairlines)"),
        "bundle_width": Float(0.0, 0.1, default=0.006,
                              doc="bundles only: hairlines spread across the stroke within this "
                                  "width in metres"),
        "fan": Float(0.0, 45.0, default=3.0,
                     doc="bundles only: each hairline's angle differs from its stroke's by up to "
                         "this many degrees"),
        "breakup": Float(0.0, 1.0, default=0.5,
                         doc="the hairline skips: strength cut in random stretches of 1/8 of its "
                             "length (1 = gaps go to nothing)"),
        "taper": Float(0.0, 1.0, default=0.0,
                       doc="0 = both ends fade; 1 = full strength at the start, fading to "
                           "nothing at the end"),
        "seed": Seed(doc="pattern variant; give each use its own seed (1, 2, 3...)"),
    },
    tileable=True, res_stable=True,
    passes=scratches3d_passes, kernels=(SCRATCHES3D_K,),
    reference="patina.tex.reference.scratches3d:scratches3d",
    ranges=lambda p: {"out": (0.0, max(p["depth"])), "id": (0.0, 1.0)},
    tests=TestSpec(skip=("resolution",), skip_reason=_RES, size=64,
                   reference_tol=1e-4,  # GPU sin/cos and fused multiply-adds; V-groove ramps magnify them
                   fuzz_overrides=_FUZZ),
    doc="Hairline scratches and scuff bundles on a mesh: position (prop.position, metres) and "
        "normal (prop.normal_ws) in, so the pattern is continuous across UV cuts and its "
        "density, length and width are in metres on the surface. out: scratch strength in "
        "[0, max depth] (0 = untouched; each hairline a V groove, max over hairlines); id: one "
        "random gray per stroke (0 off the scratches). Strokes run along direction projected "
        "onto the surface, turned by up to spread / 2 either way. On surfaces curved tighter "
        "than the scratch length, scratches fade where they leave the surface. Example (asset): "
        "s = scratches3d(prop.position, prop.normal_ws, density=300, seed=4), then "
        "surface(albedo=mix(\"#8a2a20\", \"#b8a58c\", s), roughness=0.45 - 0.15 * s).",
)
def scratches3d(ctx, position, normal, density, length, width, depth, direction, spread,
                bundle_size, bundle_width, fan, breakup, taper, seed): ...
