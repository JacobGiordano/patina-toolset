"""fine_detail: what a surface shows from close up, as strong at one pixel as at a hand's width. Reference and full
description: patina/tex/reference/fine_detail.py."""

from patina.core.registry import Float, Gray, Id, Length, Seed, TestSpec, node


@node(
    "fine_detail", category="noise", version=5,
    optional_inputs={"id": Id},
    outputs={"tone": Gray, "tint": Gray, "height": Gray, "specks": Gray, "pits": Gray, "cracks": Gray, "bumps": Gray}, default_output="tone",
    params={
        "size": Length(0.002, 0.5, default=0.03,
                       doc="size of the largest blotches, fraction of the tile width; from there everything is there down to "
                           "one texel, at any render size"),
        "specks": Float(0.0, 1.0, default=0.3, doc="single pale and dark grains (sand, mineral, paint dust)"),
        "pits": Float(0.0, 1.0, default=0.1,
                      doc="small crooked holes; few on brick, dressed stone and paint, many (0.5) on porous concrete, lava, "
                          "old plaster"),
        "cracks": Float(0.0, 1.0, default=0.1, doc="hairline cracks in short stretches; the part of the surface that has them"),
        "bumps": Float(0.0, 1.0, default=0.0,
                       doc="small lumps that stand up from the surface, most of them tiny: baked-in stones and blisters of a brick, crumbs of "
                           "mortar, rust and paint pimples, coarse sand (0.2 = a few, 0.6 = many)"),
        "patchy": Float(0.0, 1.0, default=0.5,
                        doc="0 = the same everywhere (new, factory made), 0.5 = grains, pits, cracks and contrast gather in a few large "
                            "patches and thin out between them, 1 = strongly"),
        "vary": Float(0.0, 1.0, default=0.6,
                      doc="with id: how much the pieces differ in strength (0 = all alike, 1 = some nearly plain, a few very busy)"),
        "seed": Seed(),
    },
    tileable=True, res_stable=True,
    wgsl="noise/fine_detail.wgsl", entry="main",
    reference="patina.tex.reference.fine_detail:fine_detail",
    ranges={n: (0.0, 1.0) for n in ("tone", "tint", "height", "specks", "pits", "cracks", "bumps")},
    tests=TestSpec(
        # up to fourteen octaves of noise at up to a cell per texel; a line's distance is a value over its slope
        reference_tol=4e-3,
        # tone and tint carry as much contrast in one-texel detail as in any other size, and a 512 px render cannot hold the
        # finest two octaves of a 2048 px one: tint 0.0245, tone 0.0375 (specks 1) measured, without a bias.
        res_tol=0.03, res_rel_tol=0.35,
        # specks are grains 0.2-1.5 texels wide at 512 px, pits at 1 cover half the surface with holes of 2-8 texels: point
        # samples against means of 16. Measured 0.0710 and 0.1245 at the top of their parameters, bias at most 0.0001;
        # cracks 0.0143 at cracks 1 (bias 0.007: lines a third of a texel wide)
        # bumps at 1: lumps 0.4-1.5 texels wide at 512 px, 0.0465 measured. Where they are finer than a texel some overlap, so the mask's
        # mean is 0.011 lower at 512 px and 0.001 at 1024 px; the height keeps its mean (0.0002)
        res_tol_outputs={"tone": 0.042, "specks": 0.08, "pits": 0.14, "cracks": 0.018, "bumps": 0.052},
        skip=("roll",),
        skip_reason="the detail is anchored to the tile and hashed per id, so rolling the id is not meant to roll it"),
    doc="The close-up detail that makes a surface look real: real materials keep about the same contrast in every size of "
        "detail, from blotches down to single pixels, while fbm fades with every octave and leaves surfaces smooth. "
        "d = fine_detail(id=m.id); albedo = colour * (0.5 + d.tone). tone: brightness, 0..1 around 0.5. tint: a second, "
        "independent field to mix two related colours by. height: the relief, equally steep at every size: add a little "
        "(0.05-0.2 of the relief). specks: the pale grains. pits, cracks: masks of small holes and hairline cracks (they "
        "are in height too; darken them, dirt sits there). bumps: mask of the lumps (in height too; give them a colour of their own, on "
        "old brick they are darker and greyer). id: every brick, board or stone gets its own, nothing runs over a "
        "joint. Use one per material and layer (brick and mortar each their own seed).",
)
def fine_detail(ctx, id, size, specks, pits, cracks, bumps, patchy, vary, seed): ...
