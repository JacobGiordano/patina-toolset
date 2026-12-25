"""seep: a stain that spreads one way from a source (efflorescence rising from joints, rust and
water runs, rising damp), with a crisp source, a fading tail, fingers of different lengths and a
broken, crisp front. Two passes: the march (filter/seep_march.wgsl), then colonies' edge pass
(pattern/patch_edge.wgsl). Reference: patina/tex/reference/seep.py."""

from patina.core.registry import Float, Gray, Length, Seed, TestSpec, kernel, node
from patina.tex.nodes.colonies import PATCH_EDGE, dummy
from patina.tex.reference import rng
from patina.tex.reference.seep import finger_cells, vertical

SEEP_MARCH = kernel(
    "seep_march", "filter/seep_march.wgsl",
    params=[("angle", "f32"), ("length", "f32"), ("fingers", "f32"), ("edge", "f32"),
            ("falloff", "f32"), ("nf", "i32"), ("na", "i32"), ("nb", "i32"), ("vertical", "u32"),
            ("seed_hash", "u32"), ("has_length_by", "u32")],
    inputs={"source": Gray, "length_by": Gray},
    outputs={"field": Gray, "field_s": Gray, "out": Gray}, neighbourhood=True)


def seep_passes(plan):
    p = plan.params
    w = plan.ctx.size[0]
    nf, na, nb = finger_cells(p["finger_width"], p["length"], w)
    length_by = plan.input("length_by")
    field, field_s = plan.temp(Gray), plan.temp(Gray)
    plan.dispatch(SEEP_MARCH, params={
        "angle": float(p["angle"]), "length": float(p["length"]), "fingers": float(p["fingers"]),
        "edge": float(p["edge"]), "falloff": float(p["falloff"]), "nf": nf, "na": na, "nb": nb,
        "vertical": int(vertical(p["angle"])),
        "seed_hash": int(rng.hash_seed(plan.ctx.seed, p["seed"])),
        "has_length_by": int(length_by is not None)},
        inputs={"source": plan.input("source"), "length_by": length_by or dummy("length_by")},
        outputs={"field": field, "field_s": field_s, "out": plan.output("out")},
        label="seep_march")
    plan.dispatch(PATCH_EDGE, params={"rim": float(p["front_width"]), "has_interior": 1, "feather": 0.0},
                  inputs={"field": field, "field_s": field_s, "interior": plan.output("out"),
                          "radial": dummy("radial")},
                  outputs={"mask": plan.output("mask"), "rim": plan.output("front"),
                           "height": plan.output("height")},
                  label="seep_edge")


@node(
    "seep", category="filter", version=1,
    inputs={"source": Gray},
    optional_inputs={"length_by": Gray},
    outputs={"out": Gray, "mask": Gray, "front": Gray, "height": Gray}, default_output="out",
    params={
        "angle": Float(-180.0, 180.0, default=-90.0,
                       doc="direction the stain spreads, degrees (-90 = up the image: salt and "
                           "damp rising from joints; 90 = down: rust and water runs; 0 = right)"),
        "length": Length(0.0, 0.5, default=0.06,
                         doc="longest reach from the source, fraction of the tile width"),
        "fingers": Float(0.0, 1.0, default=0.6,
                         doc="how much the reach varies across the flow (0 = an even band; 1 = "
                             "some fingers reach length, others stop at the source)"),
        "finger_width": Length(0.002, 0.1, default=0.012,
                               doc="typical width of a finger, fraction of the tile width; the "
                                   "front's bays and spurs scale with it"),
        "edge": Float(0.0, 1.0, default=0.5,
                      doc="how broken the front is (0 = smooth fingers)"),
        "falloff": Float(0.0, 4.0, default=1.0,
                         doc="how out fades from the source to the front: (1 - s)^falloff "
                             "(0 = no fade, 0.5 = full almost to the front, 2 = mostly near "
                             "the source)"),
        "front_width": Length(0.0005, 0.05, default=0.006,
                              doc="width of the front line (front output) and of the rise of "
                                  "height from the front, fraction of the tile width"),
        "seed": Seed(),
    },
    tileable=True, res_stable=True, neighbourhood=True,
    passes=seep_passes, kernels=(SEEP_MARCH, PATCH_EDGE),
    reference="patina.tex.reference.seep:seep",
    ranges={"out": (0.0, 1.0), "mask": (0.0, 1.0), "front": (0.0, 1.0), "height": (0.0, 1.0)},
    tests=TestSpec(
        # Bilinear reads at offsets up to 0.5 tile (cos/sin rounding, as smear) and the
        # one-texel mask edge, which turns a field difference of 1e-6 into up to 1e-3.
        reference_tol=2e-3,
        # length 0.5 at 2048 is 256 steps of 4 texels (as smear): the reach over a 16-32 cycle
        # input then depends on where the steps land.
        res_limits={"length": 0.1},
        # The 16-32 cycle test input crosses 0.5 everywhere, so the result is all fronts with
        # one-texel edges, a point sample of which is not their box average. Measured with the
        # reference at the defaults (edge 0 / fingers 0 in brackets): mask 0.014 (0.012), height
        # 0.023 (0.016), front 0.034 (0.028), out 0.004; the relative check on mask and height
        # (0.1 x |f(x) - x|, about 0.045) stays met. front is a line 3 texels wide at 512 and height
        # rises over the same 3 texels at every front (0.032 at angle 180); edge 1 adds finer
        # bays at 2048 that 512 cannot hold (front 0.052).
        res_tol=0.025,
        res_tol_outputs={"front": 0.07, "height": 0.045},
        # The fingers and the edge noise are anchored to the tile (like scatter), so rolling the
        # source does not roll them; tests/test_colonies.py checks seep's seam and its one-way
        # spread.
        skip=("roll",),
        skip_reason="fingers and edge noise are anchored to the tile, so rolling the source is "
                    "not meant to roll the output; tests/test_colonies.py checks seep's seam"),
    doc="Spreads a stain one way from a source mask (Gray 0..1: joints, edges, cracks, rivets; "
        "the source counts where it is above 0.5): salt and damp rising from mortar joints, "
        "a stain spreading below a ledge, a tide line. The stain keeps the source's full width "
        "(thin runs narrower than their source are trickle). The source stays crisp, the stain "
        "fades along angle and ends in fingers of different lengths with a broken, crisp "
        "front. out: the stain, 1 at the source fading to 0 at the front (falloff). mask: "
        "everything the stain reaches, a hard edge one texel wide. front: 1 on the front (and "
        "the fingers' sides) fading back over front_width: the tide line where salt or dirt "
        "piles up. height: a crust rising from the front, thicker towards the source. Optional "
        "length_by (Gray 0..1) scales the reach per texel; it does not switch the source off: the "
        "source stays in mask and front and at half strength or more in out everywhere (every "
        "joint stays white): "
        "for a stain on part of the source only, multiply the source by the same mask, "
        "seep(joints * damp, length_by=damp). Unlike smear, the end is crisp and fingered "
        "instead of a soft fade.",
)
def seep(ctx, source, length_by, angle, length, fingers, finger_width, edge, falloff, front_width,
         seed): ...


# No atlas form yet (E303 in asset materials): the march runs along a fixed image direction,
# which means nothing on a UV atlas whose islands face every way.
seep.decl.atlas_note = ("it spreads along an image direction, and an atlas has no common "
                        "direction; draw the runs with 3D noise on prop.position instead")
