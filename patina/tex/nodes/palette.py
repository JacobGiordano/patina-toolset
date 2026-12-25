"""palette: a few colours laid over a surface the way nature mixes them. Reference and description: patina/tex/reference/palette.py."""

from patina.core.registry import Color, ColorStops, FieldHandle, Float, Id, Length, Seed, TestSpec, kernel, node
from patina.tex.reference.palette import base_frequency, grain_cells, octave_gain, palette_range, palette_table

PALETTE = kernel("palette_k", "colour/palette.wgsl",
                 params=[("pieces", "f32"), ("gain", "f32"), ("norm", "f32"), ("blend", "f32"), ("seed", "u32"), ("cells", "u32"), ("grains", "u32"), ("single", "f32"), ("speckle", "f32"), ("has_id", "u32")],
                 inputs={"id": Id}, outputs={"color": Color, "pick": Id}, table="vec4<f32>")


def palette_passes(plan):
    p, ident = plan.params, plan.input("id")
    gain, norm = octave_gain(p["detail"])
    grains, single = grain_cells(p["grain"], plan.ctx.size[0])
    plan.dispatch(PALETTE, params={**{n: p[n] for n in ("pieces", "blend", "speckle", "seed")}, "gain": gain, "norm": norm, "grains": grains, "single": single,
                                   "cells": base_frequency(p["size"], plan.ctx.size[0]), "has_id": int(ident is not None)},
                  inputs={"id": ident or FieldHandle("dummy", "id", Id, (1, 1))},
                  outputs={n: plan.output(n) for n in PALETTE.outputs}, table=palette_table(p["colors"], p["blend"]), label="palette")


@node(
    "palette", category="colour", version=1,
    optional_inputs={"id": Id}, outputs={"color": Color, "pick": Id}, default_output="color",
    params={
        "colors": ColorStops(("#7d6a5c", "#6b6560", "#8f8272", "#59493f"),
                             doc="3 to 6 colours of the material, best read off a photo (`patina analyze` prints this list). [\"#hex\", ...] = equal shares; "
                                 "[(0, \"#hex\"), (0.6, \"#hex\"), (0.9, \"#hex\")] = 60 %, 30 % and 10 %, as in ramp"),
        "size": Length(0.002, 1.0, default=0.15, doc="size of the largest patches, fraction of the tile width; smaller ones sit in them, down to one texel"),
        "detail": Float(0.0, 1.0, default=0.9, doc="0 = calm patches with smooth borders (stains), 0.5 = torn patches (paint, lichen), 0.9 = mottled down to the grain, like stone and soil"),
        "grain": Length(0.0, 0.05, default=0.0015,
                        doc="size of the grains, each of one colour; more of them have a patch's colour inside it than outside. 0 = none (paint, stains, "
                            "clay); real grains are 0.2-3 mm"),
        "speckle": Float(0.0, 1.0, default=0.25, doc="how much single grains stand out: 0.1-0.3 on most stone, brick and soil, 0.8 on granite and coarse sand"),
        "blend": Float(0.0, 1.0, default=0.5, doc="0 = one colour or the other (rust and paint), 0.5 = every patch has some of the other colours, 1 = an even mix"),
        "pieces": Float(0.0, 1.0, default=0.8, doc="with id: 0 = every piece has all the colours, 0.8 = each has a colour of its own with some of the others in it, 1 = one plain colour per piece"),
        "seed": Seed(),
    },
    tileable=True, res_stable=True, passes=palette_passes, kernels=(PALETTE,), reference="patina.tex.reference.palette:palette", ranges=palette_range,
    tests=TestSpec(
        reference_tol=4e-3, reference_id_share=0.01,
        # speckle 1, grain 0.0015: grains of 0.77 texel at 512 px, one sample against a mean of 16: 0.0155 measured, no shift of the mean (< 0.002)
        res_tol=0.02, skip=("roll",),
                   skip_reason="the patches are anchored to the tile and hashed per id, so rolling the id is not meant to roll them"),
    doc="The colour of stone, brick, bark, soil, rust or old wood: a few related colours in patches within patches, each colour on its own field, so that "
        "hue changes on its own and not together with brightness, and every grain a little of its own. Use it for the base colour of anything natural or old, instead of a ramp or mix of two "
        "colours over one noise, and never colour a surface by its height. id: every brick, board or stone gets its own patches and its favourite "
        "colours, nothing runs over a joint. Brightness and grain on top: * (0.5 + fine_detail(...).tone). pick: number of the "
        "colour that shows (1 = the first), for tile_random: a roughness per colour.",
)
def palette(ctx, id, colors, size, detail, blend, pieces, seed): ...
