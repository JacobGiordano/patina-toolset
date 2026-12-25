# Layers and wear

A material is a **base** with **layers** on top. This page shows how they stack, how to say where a layer is, and how to age a surface so it looks believable. If recipes are new to you, start with [Recipe basics](Recipe-Basics.md).

## How layers stack

```python
material(relief=0.012, base=steel, layers=[
    layer("paint", paint, mask=1 - chipped, height=add(thickness=0.08)),
    layer("rust",  rust,  mask=spots * chipped),
])
```

- Layers lie on each other in the order of the list: the first at the bottom, the last on top.
- A layer only changes what its `surface(...)` sets. A surface with only `roughness` changes only the gloss.
- Each layer needs its own name.
- The **mask** says where it is: 0 nowhere, 1 fully, in between partly.

## Height: how a layer meets what is under it

| Write | What happens | Good for |
|---|---|---|
| nothing, or `keep()` | colour and gloss only | stains, dirt films, water marks |
| `add(thickness=0.05)` | a coat on top | paint, dust, moss |
| `subtract(depth=0.2)` | carved into the surface | scratches, pits, cracks |
| `height_max(covers=0.2)` | the higher one shows, until about a fifth is hidden | soil, mortar, mud, snow, sand in gaps |
| `height_blend(...)` | a soft mask gets an edge that follows the shape | anything that should settle into the relief |

With `height_max` you usually leave the mask out: the heights decide. All modes and their settings: `patina describe height_max` and [docs/language.md](../docs/language.md).

## Masks

A mask is any field between 0 and 1. These are the usual building blocks.

| Idea | Recipe |
|---|---|
| soft cloudy patches | `fbm(freq=4, seed=1).smoothstep(0.45, 0.65)` |
| natural spots that grow and merge (rust, lichen, moss) | `colonies(density=..., size=0.03, seed=2).mask` |
| creases and corners | `1 - cavity(t.height, radius=0.02)` |
| runs of water or rust, flowing down | `trickle(source, length=0.3, seed=3).out` |
| invert | `1 - mask` |
| both at once | `a * b` |
| either | `max(a, b)` |
| what an earlier layer covers | `mask_of("paint")` |

Inside a layer, `below` is everything under it: `below.height`, `below.albedo` and so on.

## Age things in the order it happens

Real damage has a history: paint chips, the bare steel rusts, rain carries the rust down, dirt settles, and last something grows. Put your layers in that order, and later things naturally lie over earlier ones.

![Five stages: chipped paint, rust, rust runs, dirt, moss](images/recipe-wear-steps.png)

*One quarter of the material below, adding one layer at a time (left to right, top row first): chips, rust, runs, dirt, moss.*

Here is the whole recipe. To see each stage, comment out the layer lines below the one you want (put `#` in front) and run `patina sheet hatch.pat`. `check` will then say some names are never used, which is fine.

```python
# Old painted steel plates, 1 m across
chips = 0.5      # 0 = sound paint, 1 = much of it is gone
runs  = 0.8      # strength of the rust runs
dirt  = 0.6      # grime in the joints and patches
moss  = 0.7      # how much moss grows in the joints

plates = tiles(count=(2, 2), gap=0.012, bevel=0.01, align="edge")
steel  = surface(albedo="#b0b1b3", metallic=1, roughness=0.4, height=plates.height)
paint  = surface(albedo="#6f9a7c", metallic=0, roughness=0.45 + 0.15 * fbm(freq=12, octaves=5, seed=1))

# where the paint has come off: mostly along the plate edges
near_edge = plates.edge.blur(0.015).levels(0.0, 0.5)         # 1 along the plate edges, 0 in the middle
ragged    = fbm(freq=24, octaves=6, seed=2)
chipped   = (near_edge * 0.3 + ragged).smoothstep(0.82 - 0.3 * chips, 0.85 - 0.3 * chips)

rust_col = mix("#4a2412", "#94491c", fbm(freq=20, octaves=5, seed=3))
rust     = surface(albedo=rust_col, metallic=0, roughness=0.9, height=fbm(freq=64, octaves=3, seed=4))
spots    = colonies(density=chipped.blur(0.006), size=0.04, amount=0.7, seed=5).mask

streaks = trickle(chipped, length=0.3, spacing=0.012, width=0.008, seed=6).out
grime   = surface(albedo="#d6cdbf", roughness=0.9)                       # light: it multiplies what is under it
low     = 1 - cavity(plates.height, radius=0.02, strength=25)
patches = fbm(freq=4, octaves=6, seed=7).smoothstep(0.45, 0.7)
green   = surface(albedo=mix("#46601f", "#8a9c3e", fbm(freq=48, seed=8)), metallic=0, roughness=0.95, height=fbm(freq=80, octaves=3, seed=9))
growth  = colonies(density=low, size=0.05, form="cushion", seed=10).mask

material(relief=0.012, tile_size=1.0, base=steel, layers=[
    layer("paint", paint, mask=1 - chipped, height=add(thickness=0.08)),
    layer("rust",  rust,  mask=spots * chipped, height=add(thickness=0.02)),
    layer("runs",  surface(albedo="#8a4a1e", roughness=0.8), mask=(streaks * runs * 1.6).clamp(0, 1)),
    layer("dirt",  grime, mask=dirt * (low + 0.8 * patches).clamp(0, 1), blend_albedo="multiply"),
    layer("moss",  green, mask=(growth * moss * 2).clamp(0, 1), height=add(thickness=0.06)),
])
```

Things worth copying:

- **One cause, several effects.** The same `chipped` field removes the paint, decides where rust grows and starts the runs. So they agree with each other.
- **Damage has a place.** Chips gather along edges, rust sits in chips, runs flow down from them, moss sits in the low joints.
- **Dirt can multiply.** `blend_albedo="multiply"` darkens what is under it and keeps its grain, instead of painting over it. Use a light colour: a dark one turns things almost black.

## Common mistakes and their fix

`patina check` reports wrong recipes. `patina sheet` also warns about pictures that will probably look wrong.

| You see | Why | Fix |
|---|---|---|
| `W210`, a layer covers nothing | its mask is empty, or its height is below what is there | look at the mask: `patina stats hatch.pat layer:rust.mask` |
| `W236`, a layer's height is ignored | the surface has a height but the layer has no `height=` | add `height=height_max(...)`, `add(...)`, or `keep()` for a stain |
| `W240`, metal between 0 and 1 | a soft mask mixes metal and non-metal | harden the mask with a narrow `smoothstep`; do not give dirt films a `metallic` |
| `W250`, metal too dark | something darkens bare metal a lot | a lighter dirt colour with `multiply` |
| `W251`, multiply turns black | the multiply colour is too dark | a light tint such as `#e0d8cc` |
| `W252`, looks like plastic | one roughness everywhere, no fine grain | let dirt and noise change the roughness |
| `E204`, a setting will not take a field | settings such as `count` or `radius` are single numbers | combine fields with arithmetic or `mix` instead |

A tip that saves time: when a mask does not behave as you expect, ask what is really in it. `patina stats hatch.pat plates.edge` shows that `edge` is 1 in the joint and 0 on the face, which is easy to get the wrong way round.

```
patina stats hatch.pat plates.edge chipped     # numbers only
patina inspect hatch.pat chipped               # a picture of one value, plus numbers
```

More on layers: [patina/guide_layers.md](../patina/guide_layers.md). Every warning: [docs/diagnostics.md](../docs/diagnostics.md).
