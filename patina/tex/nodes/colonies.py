"""colonies: natural patches that grow and merge (lichen, verdigris, salt crust, rust bloom,
paint peel, lost granules, puddles), with broken fractal edges, a rim, interior detail and a
per-patch id. Two passes: the field (pattern/colonies_field.wgsl), then the edge
(pattern/patch_edge.wgsl, shared with seep); with density bound, a pre-pass first places the
colony centres on the density (pattern/colonies_centres.wgsl). Reference: patina/tex/reference/colonies.py."""

import numpy as np

from patina.core.registry import (Color, Enum, FieldHandle, Float, Gray, Id, Int, Length, Seed,
                                  TestSpec, kernel, node)
from patina.tex.nodes._histogram import HIST_REDUCE
from patina.tex.reference import rng
from patina.tex.reference.colonies import (DIRECTIONS, FORMS, TEXTURES, amount_terms, base_cells,
                                           centre_rows, centre_table, grain_cells, noise_cells,
                                           outline_cover, reach_of, split_mode)

F32 = np.float32

COLONIES_FIELD = kernel(
    "colonies_field", "pattern/colonies_field.wgsl",
    params=[("n0", "i32"), ("nb", "i32"), ("ng", "i32"), ("levels", "i32"), ("keep", "f32"),
            ("t0", "f32"), ("size", "f32"), ("lobes", "f32"), ("edge", "f32"), ("follow", "f32"),
            ("texture", "u32"), ("seed_hash", "u32"), ("has_density", "u32"), ("div", "i32"),
            ("axis", "u32"), ("form", "u32"), ("split", "u32"), ("reach", "f32"), ("rough", "f32")],
    inputs={"density": Gray, "centres": Color},
    outputs={"field": Gray, "field_s": Gray, "id": Id, "random": Gray, "interior": Gray,
             "radial": Gray, "aux": Color})

COLONIES_CENTRES = kernel(
    "colonies_centres", "pattern/colonies_centres.wgsl",
    params=[("n0", "i32"), ("levels", "i32"), ("seed_hash", "u32"), ("size", "f32"),
            ("keep", "f32"), ("spread", "f32"), ("follow", "f32"), ("div", "i32"), ("axis", "u32"),
            ("reach", "f32")],
    inputs={"density": Gray}, outputs={"centres": Color}, table="f32")

COLONIES_APPLY = kernel(
    "colonies_apply", "pattern/colonies_apply.wgsl",
    params=[("t0", "f32"), ("has_level", "u32"), ("porosity", "f32"), ("ng", "i32"),
            ("seed_hash", "u32"), ("form", "u32"), ("stage", "u32"), ("has_gran", "u32"), ("rough", "f32")],
    inputs={"a": Gray, "a_s": Gray, "aux": Color, "interior": Gray, "level": Gray, "gran": Gray},
    outputs={"h": Gray, "h_s": Gray, "radial": Gray, "tone": Gray})

COVER_BLOCK = kernel(
    "colonies_cover_block", "pattern/colonies_cover_block.wgsl",
    params=[("has_density", "u32"), ("has_gate", "u32")],
    inputs={"a": Gray, "aux": Color, "density": Gray, "gate": Gray}, outputs={"dst": Id})

COVER_LEVEL = kernel(
    "colonies_cover_level", "pattern/colonies_cover_level.wgsl", params=[("cover", "f32")],
    inputs={"hist": Id}, outputs={"dst": Gray})

BLOCK = 16

PATCH_EDGE = kernel(
    "patch_edge", "pattern/patch_edge.wgsl",
    params=[("rim", "f32"), ("has_interior", "u32"), ("feather", "f32")],
    inputs={"field": Gray, "field_s": Gray, "interior": Gray, "radial": Gray},
    outputs={"mask": Gray, "rim": Gray, "height": Gray}, neighbourhood=True)


def dummy(name, ftype=Gray):
    return FieldHandle("dummy", name, ftype, (1, 1))


def _half(n):
    return ((n[0] + 1) // 2, (n[1] + 1) // 2)


def cover_level_pass(plan, a, aux, density, cover, gate=None):
    """The outline level for cover: a histogram of A / B per 16 x 16 block, summed, then the level
    (a 1 x 1 Gray). gate: porosity's grain field (gaps never count as inside)."""
    w, h = plan.ctx.size
    nb = (-(-w // BLOCK), -(-h // BLOCK))
    hist = plan.temp(Id, (nb[0] * BLOCK, nb[1] * BLOCK))
    plan.dispatch(COVER_BLOCK, params={"has_density": int(density is not None),
                                       "has_gate": int(gate is not None)},
                  inputs={"a": a, "aux": aux, "density": density or dummy("density"),
                          "gate": gate or dummy("gate")},
                  outputs={"dst": hist}, size=nb, label="colonies_cover_block")
    blocks = nb
    while blocks != (1, 1):
        blocks = _half(blocks)
        nxt = plan.temp(Id, (blocks[0] * BLOCK, blocks[1] * BLOCK))
        plan.dispatch(HIST_REDUCE, inputs={"src": hist}, outputs={"dst": nxt},
                      label="colonies_cover_reduce")
        hist = nxt
    lv = plan.temp(Gray, (1, 1))
    plan.dispatch(COVER_LEVEL, params={"cover": float(cover)}, inputs={"hist": hist},
                  outputs={"dst": lv}, label="colonies_cover_level")
    return lv


def colonies_passes(plan):
    p = plan.params
    w = plan.ctx.size[0]
    density = plan.input("density")
    keep, t0 = amount_terms(p["amount"])
    field = plan.temp(Gray)
    field_s = plan.temp(Gray)
    size = float(F32(F32(p["size"]) / F32(w)))     # as the reference computes it
    n0 = base_cells(p["size"], w)
    levels = int(p["levels"])
    div = int(p["stretch"])
    axis = DIRECTIONS.index(p["direction"])
    form = FORMS.index(p["form"])
    split = split_mode(p)
    reach = float(reach_of(p["cover"], p["porosity"]))
    seed_hash = int(rng.hash_seed(plan.ctx.seed, p["seed"]))
    centres = None
    if density is not None:
        # place each colony's centre in its cell in proportion to density
        centres = plan.temp(Color, size=centre_rows(n0, levels, div, axis))
        follow = F32(p["follow"])
        plan.dispatch(COLONIES_CENTRES, params={
            "n0": n0, "levels": levels, "seed_hash": seed_hash, "size": size,
            "keep": float(keep), "spread": float(F32(1.0) - F32(t0)), "follow": float(follow),
            "div": div, "axis": axis, "reach": reach},
            inputs={"density": density}, outputs={"centres": centres},
            table=centre_table(), label="colonies_centres")
    aux = plan.temp(Color) if split else plan.temp(Color, size=(1, 1))
    ng = grain_cells(p["grain"], w)
    plan.dispatch(COLONIES_FIELD, params={
        "n0": n0, "nb": noise_cells(p["size"], w),
        "ng": ng, "levels": levels, "keep": float(keep),
        "t0": float(t0), "size": size, "lobes": float(p["lobes"]), "edge": float(p["edge"]),
        "follow": float(p["follow"]), "texture": TEXTURES.index(p["texture"]),
        "seed_hash": seed_hash,
        "has_density": int(density is not None), "div": div, "axis": axis, "form": form,
        "split": int(split), "reach": reach, "rough": float(p["rough"])},
        inputs={"density": density or dummy("density"),
                "centres": centres or dummy("centres", Color)},
        outputs={"field": field, "field_s": field_s, "id": plan.output("id"), "random": plan.output("random"),
                 "interior": plan.output("interior"), "radial": plan.output("radial"), "aux": aux},
        label="colonies_field")
    tone = plan.output("interior")
    if split:
        level = None
        gran = None
        h, h_s, tone = plan.temp(Gray), plan.temp(Gray), plan.temp(Gray)
        common = {"t0": float(t0), "porosity": float(p["porosity"]), "ng": ng,
                  "seed_hash": seed_hash, "form": form, "rough": float(p["rough"])}
        if float(p["cover"]) > 0:
            por = float(p["porosity"])
            level = cover_level_pass(plan, field, aux, density,
                                     outline_cover(p["cover"], por) if por > 0 else p["cover"])
            if por > 0:
                # the grains of that outline, then the level again counting only kept grains
                gran = plan.temp(Gray)
                plan.dispatch(COLONIES_APPLY, params={**common, "has_level": 1, "stage": 1,
                                                      "has_gran": 0},
                              inputs={"a": field, "a_s": field_s, "aux": aux,
                                      "interior": plan.output("interior"), "level": level,
                                      "gran": dummy("gran")},
                              outputs={"h": gran, "h_s": h_s, "radial": plan.output("radial"),
                                       "tone": tone},
                              label="colonies_grains")
                level = cover_level_pass(plan, field, aux, density, p["cover"], gran)
        plan.dispatch(COLONIES_APPLY, params={
            **common, "has_level": int(level is not None), "stage": 0,
            "has_gran": int(gran is not None)},
            inputs={"a": field, "a_s": field_s, "aux": aux, "interior": plan.output("interior"),
                    "level": level or dummy("level"), "gran": gran or dummy("gran")},
            outputs={"h": h, "h_s": h_s, "radial": plan.output("radial"), "tone": tone},
            label="colonies_apply")
        field, field_s = h, h_s
    plan.dispatch(PATCH_EDGE, params={"rim": float(p["rim_width"]), "has_interior": 1,
                                      "feather": float(p.get("feather", 0.0))},
                  inputs={"field": field, "field_s": field_s, "interior": tone,
                          "radial": plan.output("radial")},
                  outputs={"mask": plan.output("mask"), "rim": plan.output("rim"),
                           "height": plan.output("height")},
                  label="colonies_edge")


@node(
    "colonies", category="pattern", version=3,
    optional_inputs={"density": Gray},
    outputs={"mask": Gray, "interior": Gray, "rim": Gray, "height": Gray, "id": Id,
             "random": Gray, "radial": Gray},
    default_output="mask",
    params={
        "size": Length(0.005, 0.25, default=0.05,
                       doc="radius of the largest colonies, fraction of the tile width; each "
                           "smaller level is half as big"),
        "levels": Int(1, 4, default=3,
                      doc="size classes: each level has four times as many colonies at half "
                          "the radius (1 = one size; 3 = many small, few large)"),
        "amount": Float(0.0, 1.0, default=0.35,
                        doc="how much grows: up to 0.5 the share of places that get a colony; "
                            "above 0.5 every place does and the colonies widen and merge. Cover "
                            "at levels 3: about 15 % at 0.2, 25 % at 0.35, 35 % at 0.5, 45 % at "
                            "0.75, 60 % at 1 (levels 1: under half of that, 2: three quarters, "
                            "4: a fifth more). With density: that share of the density's mean, "
                            "also for thin joints and pits (a soft density with high follow "
                            "falls short above 0.5)"),
        "lobes": Float(0.0, 1.0, default=0.5,
                       doc="how lobed the outlines are (0 = round, 1 = strongly lobed)"),
        "edge": Float(0.0, 1.0, default=0.6,
                      doc="how broken the edge is: fractal bays, spurs and small satellite "
                          "specks along the outline (0 = smooth outline)"),
        "follow": Float(0.0, 1.0, default=0.5,
                        doc="with density bound: how closely the outlines follow it (0 = "
                            "colonies centred on the density spread past it; 1 = they stop "
                            "where density reaches 0, so they fill dents or joints); the cover "
                            "stays about the same (smaller colonies, more of them)"),
        "rim_width": Length(0.0005, 0.05, default=0.004,
                            doc="width of the rim inside the outline (rim output) and of the "
                                "rise of height from the outline, fraction of the tile width"),
        "grain": Length(0.001, 0.05, default=0.016,
                        doc="size of the interior detail (crystals, crust plates), fraction "
                            "of the tile width; detail under 4 texels fades out, so it never "
                            "flickers"),
        "texture": Enum(*TEXTURES, default="granular",
                        doc="interior detail: granular (domed grains of random tone: salt, "
                            "verdigris, rust bloom), cracked (plates split by thin cracks: "
                            "crustose lichen, dried crust), smooth (soft mottling: peel, "
                            "stains, puddles), tufted (small bright tips over dark gaps on soft "
                            "lumps: moss, cushion plants)"),
        "seed": Seed(),
        "form": Enum(*FORMS, default="patch",
                     doc="shape of each colony: patch (lobed blobs, the outline set by lobes and "
                         "edge), rosette (round with radial lobes: tips and notches around the "
                         "rim, 7-14 per colony, depth = lobes; crusty and leafy lichen), cushion "
                         "(a dome per colony with a crease where colonies meet, lumpy with the "
                         "interior: moss cushions; height is the dome)"),
        "porosity": Float(0.0, 1.0, default=0.0,
                          doc="gaps between the interior's grains (grain cells) that open towards "
                              "the outline: 0 = a solid fill; 0.5 = nearly solid centre, grains "
                              "thinning to scattered specks at the edge (crustose lichen, mould, "
                              "rust bloom); 1 = loose grains over most of the colony. The ground "
                              "shows through the gaps (mask 0 there). Grains under about 2 texels at "
                              "the render size cannot be drawn and fade into an even partial "
                              "mask, a flat paler tone: keep grain at 2+ texels for a visible "
                              "speckle (0.004 at 512 px)"),
        "stretch": Int(1, 8, default=1,
                       doc="colonies this many times longer along direction than across (a "
                           "whole number): paint peeling along the grain, streaky stains, rust "
                           "along a seam"),
        "direction": Enum(*DIRECTIONS, default="x",
                          doc="the long axis of stretched colonies: x (across) or y (down)"),
        "cover": Float(0.0, 1.0, default=0.0,
                       doc="0 = amount sets how far the colonies grow. Above 0: the share inside "
                           "the outlines is set exactly: of the tile, or with density of the "
                           "density's mean (cover=0.6 on a joint mask fills about 60 % of the "
                           "joints); amount then only sets how many separate colonies there are "
                           "(keep it at least half the cover, or they cannot grow that far). "
                           "With porosity the share counts the grains (the gaps between them are "
                           "left out). With a density, cover=1 fills only the density's mean: "
                           "raise the density for more. stats and the sheet note what it asked "
                           "for and what it got"),
        "feather": Float(0.0, 1.0, default=0.0,
                         doc="a soft, powdery margin: over this outer share of each colony's radius the "
                             "mask thins out towards the outline, the interior's bright grains reaching "
                             "out and its dark gaps reaching in (0 = a hard edge one texel wide). "
                             "Verdigris, moss, lichen thalli, mould, worn paths: 0.3-0.6. Only mask "
                             "changes (rim, height and interior stay), and cover counts the outline, so "
                             "the mask's mean drops by about a third of feather. Small colonies stay "
                             "faint as a whole; the speckle needs grains of 4+ texels"),
        "rough": Float(0.0, 1.0, default=0.5,
                       doc="how crooked everything is that a ruler or a compass would draw straight: the "
                           "borders of the grains and plates inside, the cracks between them (they open and "
                           "close), the fray of the outline down to the texel, the lobes of rosettes. 0 = "
                           "flat polygons, round grains, soft outlines (the look before version 3); 0.5 = "
                           "grown; 1 = crumbling"),
    },
    tileable=True, res_stable=True,
    passes=colonies_passes,
    kernels=(COLONIES_CENTRES, COLONIES_FIELD, COVER_BLOCK, HIST_REDUCE, COVER_LEVEL, COLONIES_APPLY,
             PATCH_EDGE),
    reference="patina.tex.reference.colonies:colonies",
    ranges={"mask": (0.0, 1.0), "interior": (0.0, 1.0), "rim": (0.0, 1.0),
            "height": (0.0, 1.0), "random": (0.0, 1.0), "radial": (0.0, 1.0)},
    tests=TestSpec(
        # The mask edge is one texel wide: a field difference of 1e-6 (perlin octaves through
        # cos/sin, the warp) moves an edge texel by up to 1e-6 / slope, about 1e-3 where the
        # outline runs flat.
        reference_tol=2e-3,
        # rim is a line about 2 texels wide at 512 with a fractal outer edge: a point sample of
        # it is not a box average (0.011 measured with edge=0) and the outline gains finer bays
        # at 2048 (0.0136 at the defaults). mask, height and interior stay under 0.01.
        # random jumps from one colony's value to the next (like an id); box-averaging a jump is
        # not a resolution effect (0.014 measured at the defaults).
        # rough (0.5 by default) frays the outline down to the texel, so 2048 has bays that 512 cannot
        # draw: measured rim 0.0253 at the defaults and 0.0383 at amount 1, height 0.0178 and 0.0328,
        # mask 0.0149 and 0.0200 at edge 1 (rough 0: 0.0138, 0.0090, 0.0072); the cover stays the same
        # to 0.002, so it is detail and not a change of size.
        res_tol_outputs={"rim": 0.042, "random": 0.03, "height": 0.036, "mask": 0.022},
        # levels 4 at the default size puts colonies of 1.5-3 texels radius on a 512 render:
        # specks that a point sample cannot match (mask 0.016 measured); 3 levels stay at 0.007.
        # rim_width past the colony radius only reads the shallow slope deep inside a colony
        # (height spread 0.03), where a central difference over one 512 texel (four 2048
        # texels) estimates the distance 20 % differently; up to 0.01 it stays within 10 %.
        res_limits={"levels": 3, "rim_width": 0.01, "rough": 0.5},     # rough 1: twice the fray (mask 0.028)
        # amount 1 covers about 60 % of the tile with hard-edged patches holding 8-texel grains:
        # the point-sample vs box-average difference of those edges and grains scales with the
        # area (height 0.015 measured), while the relative check (0.1 x the output's spread)
        # stays well met (0.035).
        res_tol=0.02,
        # Sizes at the bottom of the range are colonies of a few texels at 64 px and up to
        # 664 x 664 cells per level; the fuzz keeps tests quick.
        fuzz_overrides={"size": lambda rng: float(rng.uniform(0.02, 0.15)),
                        "grain": lambda rng: float(rng.uniform(0.004, 0.03))},
        # Outlines are drawn from tile-anchored colony cells and density only moves each centre
        # inside its cell, so rolling density is not meant to roll the patches (tests/test_colonies.py
        # checks the seam with density bound).
        skip=("roll",),
        skip_reason="colony positions are anchored to the tile, so rolling density is not "
                    "meant to roll the output; tests/test_colonies.py checks the seam with "
                    "density bound"),
    doc="Natural patches that grow and merge: lichen, verdigris, salt crust, rust bloom, paint "
        "peel, lost granules, puddles. Colonies of several sizes (many small, few large) with "
        "lobed outlines and broken fractal edges (bays, spurs, satellite specks), merging where "
        "they meet; not stickers or blurred noise. mask: the patches, a hard edge one texel "
        "wide. rim: 1 at the outline fading inwards over rim_width (a lichen's pale growing "
        "edge, a salt tide line, the lifted lip of peeling paint). height: rises from the "
        "outline over rim_width to a crust shaped by interior. interior: crystals, crust "
        "plates or mottling of about grain (0..1, everywhere; use it inside the mask). id: one "
        "per colony (0 outside); random: a value in 0..1 per colony, for tone; radial: 0 at a "
        "colony's centre to 1 at its outline (paler or darker centres, zones, growth "
        "falloff). Optional "
        "density (Gray 0..1) decides where colonies grow: each colony is centred on it (drawn "
        "inside its cell in proportion to density, so thin joints, pits and board ends get "
        "colonies along them) and the cover is about the amount figure times the density's "
        "mean; with follow, how far they spread: cavities for verdigris and dirt, joints for "
        "salt and moss, one side for lichen.",
)
def colonies(ctx, density, size, levels, amount, lobes, edge, follow, rim_width, grain, texture,
             seed, form, porosity, stretch, direction, cover, feather, rough): ...
