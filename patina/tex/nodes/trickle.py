"""trickle: thin runs (rain, rust, resin, oil) that trickle one way out of a source mask, each
narrower than its source, tapering at both ends, wandering a little and merging. Two passes:
a walk per lane along the flow (filter/trickle_walk.wgsl), then the drawing per texel
(filter/trickle_draw.wgsl). Reference: patina/tex/reference/trickle.py."""

from patina.core.registry import (Enum, FieldHandle, Float, Gray, Id, Length, Seed, TestSpec,
                                  Vec2, kernel, node)
from patina.tex.reference import rng
from patina.tex.reference.trickle import DIRECTIONS, STARTS, lane_plan, start_cells, vertical

_PARAMS = [("direction", "u32"), ("n_lanes", "i32"), ("lane_w", "f32"), ("length", "f32"),
           ("width", "f32"), ("meander", "f32"), ("chance", "f32"), ("variation", "f32"),
           ("taper", "f32"), ("falloff", "f32"), ("halo", "f32"), ("fade_in", "f32"), ("nscan", "i32"),
           ("seed_hash", "u32"), ("has_length_by", "u32"), ("start", "u32"), ("ncell", "i32"),
           ("rough", "f32")]

TRICKLE_WALK = kernel(
    "trickle_walk", "filter/trickle_walk.wgsl", params=_PARAMS,
    inputs={"source": Gray, "length_by": Gray}, outputs={"table": Vec2}, neighbourhood=True)

TRICKLE_DRAW = kernel(
    "trickle_draw", "filter/trickle_draw.wgsl", params=_PARAMS,
    inputs={"runs": Vec2}, outputs={"out": Gray, "halo": Gray, "along": Gray, "id": Id},
    neighbourhood=True)


def trickle_passes(plan):
    p = plan.params
    w, h = plan.ctx.size
    n, lw, nscan = lane_plan(p, plan.ctx.size)
    nt = h if vertical(p["direction"]) else w
    length_by = plan.input("length_by")
    kp = {"direction": DIRECTIONS.index(p["direction"]), "n_lanes": n, "lane_w": lw,
          "length": float(p["length"]), "width": float(p["width"]),
          "meander": float(p["meander"]), "chance": float(p["chance"]),
          "variation": float(p["variation"]), "taper": float(p["taper"]),
          "falloff": float(p["falloff"]), "halo": float(p["halo"]),
          "fade_in": float(p["fade_in"]), "nscan": nscan,
          "seed_hash": int(rng.hash_seed(plan.ctx.seed, p["seed"])),
          "has_length_by": int(length_by is not None),
          "start": STARTS.index(p["start"]), "ncell": start_cells(p, plan.ctx.size),
          "rough": float(p["rough"])}
    table = plan.temp(Vec2, (n, nt))
    plan.dispatch(TRICKLE_WALK, params=kp,
                  inputs={"source": plan.input("source"),
                          "length_by": length_by or FieldHandle("dummy", "length_by", Gray, (1, 1))},
                  outputs={"table": table}, size=(n, 1), label="trickle_walk")
    plan.dispatch(TRICKLE_DRAW, params=kp, inputs={"runs": table},
                  outputs={"out": plan.output("out"), "halo": plan.output("halo"),
                           "along": plan.output("along"), "id": plan.output("id")},
                  size=(w, h), label="trickle_draw")


@node(
    "trickle", category="filter", version=2,
    inputs={"source": Gray},
    optional_inputs={"length_by": Gray},
    outputs={"out": Gray, "halo": Gray, "along": Gray, "id": Id}, default_output="out",
    params={
        "direction": Enum(*DIRECTIONS, default="down",
                          doc="which way the runs flow in the image (down = +y, gravity on a "
                              "wall mapped top to bottom)"),
        "length": Length(0.005, 1.0, default=0.3,
                         doc="longest run, fraction of the tile; each run gets its own length "
                             "up to this (variation, length_by)"),
        "spacing": Length(0.001, 0.1, default=0.012,
                          doc="distance between the lines a run can take across the flow, "
                              "fraction of the tile; keep it under the source's width so every "
                              "source sends at least one run (a hole 0.02 wide with spacing "
                              "0.006 sends two or three)"),
        "chance": Float(0.0, 1.0, default=0.6,
                        doc="share of those lines that carry runs (the rest stay dry): fewer, "
                            "sparser runs below a wide source; drawn anew for every edge (rough=0: the "
                            "same lines under every ledge); with start=\"along\" the share of "
                            "possible starts kept"),
        "width": Length(0.0005, 0.05, default=0.004,
                        doc="width of the widest run just below its start, fraction of the tile; "
                            "runs under 1.5 texels are drawn 1.5 texels wide and fainter"),
        "variation": Float(0.0, 1.0, default=0.6,
                           doc="how much runs differ in length, width and strength (0 = all "
                               "alike)"),
        "meander": Length(0.0, 0.05, default=0.004,
                          doc="how far a run wanders sideways, fraction of the tile; neighbours "
                              "drift together, so runs closer than this merge"),
        "taper": Float(0.0, 1.0, default=0.7,
                       doc="how much a run narrows towards its tip (0 = even width, 1 = to a "
                           "point)"),
        "fade_in": Float(0.0, 1.0, default=0.12,
                         doc="share of a run's length over which it widens from a third of width "
                             "and strengthens from a quarter (0 = a blunt start at full width; "
                             "0.3-0.5 = no visible start, for washes from a broad wet area)"),
        "falloff": Float(0.0, 4.0, default=1.0,
                         doc="how a run fades along its length: (1 - s)^falloff (0 = full "
                             "strength to a cut end, 2 = mostly near the source)"),
        "halo": Float(1.0, 12.0, default=4.0,
                      doc="halo output: the same runs this many times as wide, soft (the "
                          "washed stain beside a rust or water run)"),
        "start": Enum(*STARTS, default="edge",
                      doc="where runs start: edge = where the flow leaves the source (its lower "
                          "edge for down; a ledge, holes, bolts); along = anywhere along the "
                          "source, one possible start per line and stretch of about length, each "
                          "kept with chance (vertical seams and other sources the flow runs "
                          "along, sparse runs from bed joints); the run is drawn from its start, "
                          "over the source too"),
        "rough": Float(0.0, 1.0, default=0.5,
                       doc="how unlike each other and how uneven the runs are: every edge they leave sends "
                           "runs of its own (0 = the same lines under every ledge, a comb), they step round "
                           "bumps, swell and narrow, dry in patches and have frayed sides (0 = clean drawn "
                           "lines, 1 = ragged)"),
        "seed": Seed(),
    },
    tileable=True, res_stable=True, neighbourhood=True,
    passes=trickle_passes, kernels=(TRICKLE_WALK, TRICKLE_DRAW),
    reference="patina.tex.reference.trickle:trickle",
    ranges={"out": (0.0, 1.0), "halo": (0.0, 1.0), "along": (0.0, 1.0)},
    tests=TestSpec(
        # The source is read bilinearly at each lane's wandering centre line and compared with
        # 0.5: a sum of noise terms that the GPU may fuse differently moves a run's start by a
        # row on a near-tie, and that row's texels then differ by up to a run's strength.
        reference_tol=2e-3,
        # Which of two runs is seen where they are equally strong: measured on an RTX 5080, 1 of 16384.
        reference_id_share=2e-4, reference_tie_share={n: 2e-4 for n in ("out", "halo", "along")},
        # The test input crosses 0.5 at 16-32 cycles per tile, so every lane starts a new run
        # every few texels; where a start lands differs by under a texel between 512 and 2048.
        res_tol=0.03,
        # rough: a run ends at the next edge below, which this input puts every 16-32 rows at 512; one
        # row more or less is 3-6 % of such a short run (along: 0.071 measured, 0.005 with rough=0; out
        # and halo stay below what rough=0 measures: 0.019 / 0.029 against 0.021 / 0.040).
        res_tol_outputs={"along": 0.08, "halo": 0.05},
        # length 1.0 at 2048 walks 4096 rows per lane; the resolution check uses shorter runs.
        res_limits={"length": 0.3},
        # Runs are anchored to the tile's lanes (like seep's fingers and scatter's stamps), so
        # rolling the source does not roll the runs; tests/test_trickle.py checks the seam.
        skip=("roll",),
        skip_reason="runs follow lanes anchored to the tile, so rolling the source is not "
                    "meant to roll the output; tests/test_trickle.py checks the seam"),
    doc="Thin runs that trickle one way out of a source mask (Gray 0..1, counts above 0.5): "
        "rain and water runs below a ledge or the top edge, rust runs under bolts and holes, "
        "resin and oil drips. Unlike smear and seep a run does not keep its source's width: "
        "it is a line of its own (width) that leaves the source's lower edge narrow, widens "
        "over its first fade_in, then narrows (taper) and fades (falloff) to its tip; runs wander "
        "sideways (meander), drift together and merge, and differ in length, width and "
        "strength (variation). A source wider than spacing sends several runs. out: the runs, "
        "about 1 at their strongest (sum several with max or screen; no blur gain needed). "
        "halo: the same runs halo times as wide and soft, for the washed stain around them. "
        "along: 0 where a run starts to 1 at its tip (colour a run darker near its source). "
        "id: 1 + the run's line (tile_random(id) for per-run colour), 0 where none. Optional "
        "length_by (Gray 0..1) scales each run's length, read where it leaves the source. "
        "A source that the flow runs along (a vertical seam with direction down) has no lower "
        "edge until its end: start=\"along\" starts runs anywhere along it. In a strip "
        "(material(tile=\"x\")) sources anywhere in the strip send runs as usual; runs down or "
        "up just do not wrap from the bottom edge back to the top (a source on the top edge is a "
        "ledge there).",
)
def trickle(ctx, source, length_by, direction, length, spacing, chance, width, variation,
            meander, taper, fade_in, falloff, halo, start, rough, seed): ...


trickle.decl.atlas_note = ("it runs along an image direction, and an atlas has no common "
                           "direction; draw the runs with 3D noise on prop.position instead")
