"""scratches (version 3): bundles of thin hairlines for wear marks, with its own kernel
(pattern/scratches.wgsl). passes() draws the hairlines on the host and buckets them by the
cells they cross; the optional density input stays on the GPU (read per stroke centre)."""

from patina.core.registry import (Enum, FieldHandle, Float, Gray, Int, Length, RegistryError, Seed,
                                  TestSpec, Vec2Param, kernel, node)
from patina.tex.reference import rng
from patina.tex.reference.scratches import (BREAKUP_SCALE, PROFILES, build_table, check_count,
                                             edge_cells, hairlines, path_terms)

SCRATCHES_K = kernel(
    "scratches_k", "pattern/scratches.wgsl",
    params=[("grid", "i32"), ("rec_base", "i32"), ("taper", "f32"), ("breakup", "f32"),
            ("breakup_len", "f32"), ("seed_hash", "u32"), ("has_density", "u32"), ("profile", "u32"),
            ("rough", "f32"), ("edge_f", "i32"), ("bend_len", "f32"), ("wander", "f32")],
    inputs={"density": Gray}, outputs={"out": Gray}, table="vec4<f32>")


def scratches_passes(plan):
    p = plan.params
    err = check_count(p)
    if err:
        raise RegistryError(f"scratches: {err}; lower count or bundle_size")
    h = hairlines(plan.ctx, p)
    grid, table = build_table(plan.ctx, h)
    dens = plan.input("density")
    plan.dispatch(SCRATCHES_K, params={
        "grid": grid, "rec_base": len(table) - 3 * max(len(h["x"]), 1),
        "taper": float(p["taper"]), "breakup": float(p["breakup"]),
        "breakup_len": BREAKUP_SCALE * plan.ctx.size[0],
        "seed_hash": int(rng.hash_seed(plan.ctx.seed, p["seed"])), "has_density": int(dens is not None),
        "profile": PROFILES.index(p["profile"]), "rough": float(p["rough"]),
        "edge_f": edge_cells(plan.ctx, p),
        "bend_len": float(path_terms(plan.ctx, p)[0]), "wander": float(path_terms(plan.ctx, p)[1])},
        inputs={"density": dens or FieldHandle("dummy", "density", Gray, (1, 1))},
        outputs={"out": plan.output("out")}, table=table, label=plan.decl.name)


@node(
    "scratches", category="pattern", version=3,
    optional_inputs={"density": Gray},
    outputs={"out": Gray}, default_output="out",
    params={
        "count": Int(1, 5000, default=60,
                     doc="number of strokes per tile (each stroke is bundle_size hairlines; "
                         "count x bundle_size at most 40000)"),
        "bundle_size": Int(1, 64, default=1,
                           doc="hairlines per stroke: 1 = single scratches; 10-40 = one sweep of "
                               "something gritty (a fan of near-parallel hairlines)"),
        "bundle_width": Length(0.0, 0.2, default=0.02,
                               doc="bundles only: hairlines are spread across the stroke within "
                                   "this width (fraction of the tile) and shifted along it by up "
                                   "to a quarter of their length"),
        "fan": Float(0.0, 45.0, default=4.0,
                     doc="bundles only: each hairline's angle differs from its stroke's by up "
                         "to this many degrees"),
        "length": Vec2Param(0.0, 0.5, default=(0.05, 0.25),
                            doc="random stroke length range (lo, hi), fractions of the tile "
                                "width; hairlines of a bundle vary by +-30 % around it"),
        "width": Length(0.0005, 0.1, default=0.003,
                        doc="widest hairline, fraction of the tile width (0.001 = hairline, "
                            "0.01 = gouge); thinner than a texel renders as a fainter line"),
        "width_var": Float(0.0, 1.0, default=0.0,
                           doc="per-hairline width spread: width x a random factor from "
                               "1 - width_var to 1"),
        "angle": Float(-180.0, 180.0, default=0.0,
                       doc="main direction in degrees (0 = along x, 90 = along y)"),
        "angle_spread": Float(0.0, 360.0, default=30.0,
                              doc="random stroke direction range around angle (0 = parallel, "
                                  "brushed; 360 = any direction)"),
        "depth": Vec2Param(0.0, 1.0, default=(0.3, 1.0),
                           doc="random strength range (lo, hi) of each hairline"),
        "taper": Float(0.0, 1.0, default=0.0,
                       doc="0 = both ends fade; 1 = full strength at the start, fading to "
                           "nothing at the end (a stroke with a direction)"),
        "curve": Float(0.0, 1.0, default=0.0,
                       doc="each hairline bends sideways by up to curve x a quarter of its "
                           "length, to a random side"),
        "breakup": Float(0.0, 1.0, default=0.0,
                         doc="the hairline skips: its strength is cut in random stretches "
                             "about 0.02 of the tile long (1 = gaps go to nothing)"),
        "profile": Enum(*PROFILES, default="v",
                        doc="cross-section: v (a sharp V groove, scratches and cuts) or round "
                            "(a soft rounded crease with smooth shoulders, (1 - (d/w)^2)^2: folds "
                            "and creases in leather and fabric, with width 0.01-0.05 and curve)"),
        "rough": Float(0.0, 1.0, default=0.5,
                       doc="how far the hairlines are from ruled strokes: they wander and bow a little, dig "
                           "deeper here and lighter there, lean to one side, have torn sides and, when wide, "
                           "drag lines on the floor (round folds only bend and vary). 0 = exact strokes of one section (the look before "
                           "version 3: brushed or engraved by a machine), 0.5 = grit and claws, 1 = a "
                           "blunt chisel"),
        "seed": Seed(),
    },
    tileable=True, res_stable=True,
    passes=scratches_passes, kernels=(SCRATCHES_K,),
    reference="patina.tex.reference.scratches:scratches",
    ranges=lambda p: {"out": (0.0, max(p["depth"]))},
    tests=TestSpec(
        reference_tol=1e-4,  # sqrt/division of f32 offsets, a few ulp; edge ramps magnify them
        # dense enough that one border column is a fair sample (see scatter); and small enough
        # that count x bundle_size stays within 40000 and the reference stays quick
        fuzz_overrides={"count": lambda rng: int(rng.integers(100, 400)),
                        "bundle_size": lambda rng: int(rng.integers(1, 6))},
        # As in version 1: hairlines thinner than two texels are widened and dimmed (average
        # kept); where many cross, max() of dimmed lines is darker than the box average of thin
        # bright ones. A sampling limit of max-combined thin lines, not units.
        res_limits={"count": 400, "bundle_size": 4},
        # rough lines thinner than a texel: 2048 draws their pressure and lean, 512 a dimmed line of one
        # texel in its place (measured 0.133 of the output's spread at width_var 1, 0.08 at the defaults;
        # rough 0: 0.09 and 0.05). The mean stays the same to 1 %.
        res_rel_tol=0.14,
        skip=("roll",),
        skip_reason="stroke positions are anchored to the tile, so rolling density is not "
                    "meant to roll the output; tests/test_wear_nodes.py checks the seam with "
                    "density bound"),
    doc="Thin scratches in strokes of one or more hairlines, wrapped across the tile border, in "
        "[0, max depth]: 0 = untouched. Each hairline has a V-shaped (or, with profile=\"round\", "
        "a soft rounded) cross-section that thins as it fades out; width_var, taper, curve and breakup vary width, give a stroke a start "
        "and an end, bend it and make it skip. bundle_size > 1 draws fans of near-parallel "
        "hairlines (one sweep of something gritty). Optional density (Gray 0..1): each stroke "
        "is kept with that probability, read at its centre. Use as a mask for wear in "
        "roughness and albedo, or subtract from height for grooves. Placement is uniform "
        "without density.",
)
def scratches(ctx, density, count, bundle_size, bundle_width, fan, length, width, width_var, angle,
              angle_spread, depth, taper, curve, breakup, profile, rough, seed): ...
