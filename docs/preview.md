# Looking at a recipe: `sheet`, `inspect` and A/B

Three commands show what a recipe makes:

- `patina sheet` renders one PNG with the whole material: lit views, every channel, and a text readout.
  Use it after every edit.
- `patina inspect` renders single values (a mask, a noise, one layer's coverage) with their statistics.
  Use it to find out why the sheet looks wrong.
- `patina stats` gives the same numbers without any image (cheap): ranges, percentiles, the share above
  thresholds and each layer's coverage.

Both evaluate the recipe once on the GPU (or lavapipe with `--device cpu`) and never write anything but
the PNGs you ask for.

## `patina sheet`

```
patina sheet FILE [--size 512] [--supersample 1] [--width 1536 | --one-to-one] [-o out.png] [--profile] [--json]
patina sheet FILE --against OTHER [...]          # A/B
patina sheet FILE --size 1024 [--panels KEYS] [--crop X,Y,W[,H]]   # chosen panels at 1:1, cropped
patina sheet FILE --mode relief [--size 1024] [--crop X,Y,W]          # deep relief from a low angle
patina sheet FILE --map height=NAME --map albedo=NAME ...   # no material(...) yet
```

| Option | Meaning |
|---|---|
| `--size N` | texture size to evaluate (power of two, default 512) |
| `--supersample K` | render at K times the size (1, 2, 4 or 8) and shrink the maps, as an export does with 2 (docs/export.md); default 1, which is quicker. The title says so. MCP: `render(..., supersample=2)` |
| `--width W` | sheet width in pixels, 512 to 4096 (default 1536). The height follows from the layout and the readout. Panels are about `(W - 40) / 4` pixels, so a `--size 1024` sheet at the default width shows each panel at about a third of 1:1. |
| `--one-to-one` | lay the sheet out so every flat panel (raking light, albedo, normal, roughness, metallic, height, ao, emissive; A/B: raking light, albedo, differences) shows one texel per pixel, sampled at the texel centres: the width becomes `4 x size + 40` (`--size` 128 to 1024; not with `--width`). The sphere and the 2 x 2 tiling are not 1:1 views. Over 1024, use `inspect` (its PNGs are 1:1). MCP: `render(..., one_to_one=True)`. |
| `-o PATH` | output PNG (default `<recipe>.sheet.png`, or `<recipe>.ab.png` with `--against`, next to the recipe). Options are written in full, never shortened: `--out` is an error that names `-o` (it is not `--output`, which picks a value to show) |
| `--against OTHER` | a second recipe or IR file (not an image: an image gives E100 "is an image, not a recipe"); makes an A/B sheet |
| `--panels KEYS` | instead of the sheet, a row of just these panels at 1:1 (each `--size` pixels, `--size` 128 to 2048, at most 8192 px wide): `rake_ul`, `rake_lr`, `sphere`, `tiled`, `albedo`, `normal`, `roughness`, `metallic`, `height`, `ao`, `emissive`, `opacity`. The readout under it is the title line and every warning with its hint (no channel table); the text printed and the JSON have the full readout. Default file `<recipe>.panels.png`. MCP: `render(..., panels=[...])` |
| `--crop X,Y,W[,H]` | cut every panel to that region in texels (H defaults to W), so a 1:1 look at a 1024 or 2048 render is a small image; without `--panels`: `rake_ul`, `albedo`, `roughness`, `height`. Default file `<recipe>.crop.png`. MCP: `render(..., crop=[x, y, w])` |
| `--video` | also write spinning-sphere (`<recipe>.sphere.mp4`) and moving-light-plane (`<recipe>.plane.mp4`) MP4 preview videos next to the sheet (`--video-px`, `--frames`, `--fps`) |
| `--hdri FILE.hdr` | optional Radiance `.hdr` equirectangular HDRI for prefiltered split-sum IBL (default: built-in neutral studio softbox HDRI) |
| `--profile` | adds per-node GPU times (slowest first) and per-panel times to the readout. Nodes the layer stack adds are named by their layer or the material: `layer:rust:height_blend` (a layer's height step, by its mode), `layer:rust:albedo`, `material:height_norm`, `material:ao`, `surface:base:default_roughness` |
| `--json` | prints the readout as JSON (statistics, layers, warnings, timings, image path) instead of text |
| `--output NAME` | without `material(...)`: which value to show (default: the last assigned one) |
| `--map CHANNEL=NAME` | without `material(...)`: use a named value as a material channel (repeatable) |
| `--relief R` | with `--map`: how tall one height unit is, as a fraction of the tile width (default 0.02) |
| `--device` | `cpu`, `gpu` or part of an adapter name |

### What a material sheet shows

Four panels per row:

| Row | Panels |
|---|---|
| 1 | Raking light from the upper left; raking light from the lower right; lit sphere; the material tiled 2 x 2 |
| 2 | Albedo; normal; roughness; metallic |
| 3 | Height; ambient occlusion; emissive (only when the material glows) |

- **Raking light** comes in low (about 21 degrees above the surface), so relief and its shadows show.
  The two opposite directions tell a bump from a dent: a bump is lit on the side facing the light and
  throws a shadow away from it. Shadows are traced through the height map at the material's true depth and
  to their full length; nothing is exaggerated, so a flat-looking sheet means a flat material.
- **Lit sphere:** one key light from the upper left on a black background, a sky-and-ground environment and
  two soft boxes, so rough and smooth areas and metal and paint look different. Uses all PBR maps: albedo,
  normal, roughness, metallic, height (ray-marched 3D radial displacement with silhouette relief +
  self-shadowing), ambient occlusion (diffuse and specular), emissive, and opacity (composited over a
  checkerboard when below 1). The texture wraps twice around. Relief is drawn in its true proportion:
  above about 5 % of the tile width the ball gets smaller, so that all of it fits the panel.
- **Ambient occlusion** dims only the light that comes from the surroundings, never the key light: what blocks
  that one is drawn as a shadow. A dark ao map does not make sunlit ground darker.
- **Tiled 2 x 2:** four copies side by side. A visible line or a repeated blotch at the tile border is a
  seam or an obvious repeat.
- **Normal:** shown as stored for Remix: DirectX convention, +Y pointing down the image, so a bump is
  pink-purple on its top edge and cyan on its bottom edge.
- **Height:** normalised 0 (black) to 1 (white). The readout gives the raw range and the depth.
- A channel the recipe never sets shows its default (albedo grey 0.5, roughness 0.5, metallic 0, ao 1).

Shading: Lambert diffuse plus GGX specular with height-correlated Smith visibility and Schlick Fresnel
(the Filament formulas), ACES tone curve, sRGB output. It is a preview, not the game's renderer: use it
to judge shapes, contrast and roughness differences, and check the final look in Remix.

### The readout

Below the panels, in plain text (the same text is printed to the terminal):

- recipe, texture size and the device it ran on;
- per channel: min..max and mean (colour channels per r, g, b); for albedo and roughness the share of
  texels stuck at exactly 0 or 1; for height the raw range and the depth as a share of the tile width;
  for normals the range of z (1 = flat);
- layer coverage: `base on top` and, per layer, `covers` (its final coverage: the mean of mask x opacity,
  after the height comparison, over the tile, so a soft mask counts at its strength: 0.5 everywhere covers
  50 %, and softening a mask lowers it even where the stain looks the same), for a soft mask `(soft: over
  half on N%)` (the share where it is above 0.5), and `on top` (where no later layer covers it: what you
  see as that layer; the base's and the layers' shares add up to 100%), and `(small)` for layers marked
  `small=True`. JSON: `layers` with `coverage_pct`, `over_half_pct`, `on_top_pct`, `visible_pct` (not
  overwritten in the channels it sets, the W212 measure) and a first `base` entry;
- `Note:` lines: readouts that are not faults. A dark-albedo note when non-metal albedo falls under 0.02
  linear (sRGB 39) on more than 0.5 % of the non-metal area: how much, the darkest value, which layers are
  on top there (with their typical colour) and the `multiply` layers that darkened it (share and factor).
  Tar, wet asphalt and dark rock sit near 0.02-0.04 on purpose; stacked multiplies (damp x streaks x
  grime) often push a mid colour below that without anyone meaning it. For each `colonies(cover=)` with
  a density (or one that falls short) a note with the share it asks for (cover x the density's mean)
  and the share its mask got; when it cannot grow that far, what to raise. For each thin
  `scatter(shape="line"/"leaf"/"tuft")` under a layer mask (stamps under two texels wide at this size) a
  note that the layer can cover a different share at the export size. JSON: `notes`;
- warnings and errors with their codes (see [diagnostics.md](diagnostics.md)), with a hint each;
- time: evaluation, the sheet's GPU work, layout and PNG writing; with `--profile` per-node GPU times.

### Render-time warnings

| Code | When |
|---|---|
| W210, W212, W230 | layer covers almost nothing (the hint names the cause; not for `small=True` layers unless empty), layer hidden by later layers, height is flat (from the layer stack) |
| W220 | albedo pure black or white on more than 25% of the surface, or roughness at exactly 0 or 1 on more than half |
| W240 | metallic between 0.1 and 0.9 on more than 20% of the surface |
| W250 | non-metal albedo outside about sRGB 30..240, or bare metal darker than about sRGB 120, on more than 10% of that area; the hint names the layers on top where it happens, with their typical colour (`data.by_layer`) |
| W252 | one roughness everywhere and no relief finer than 1/32 of the tile: it looks like plastic (from 256 px up) |
| W260 | a node snapped an angle to the nearest direction that tiles (reported by the node itself) |
| W280 | more than 2% of the surface slopes over about 73 degrees in the normal map; `--mode relief` shows where |
| W281 | normal vectors not unit length (a patina bug) |
| E501 | NaN or infinity in a node output or a material channel |

### Recipes without `material(...)`

A recipe that only computes fields gets a field sheet: the value, the value tiled 2 x 2, and for a Gray
value a raking-light view that treats it as a height (one unit = 2% of the tile width). Values outside
0..1 are stretched to their own min..max (the panel title says so). Vectors show as `0.5 + 0.5 * xyz`,
ids as a colour per id.

`--map` builds a material from named values instead:

```
patina sheet tests/recipes_preview/panels_map.pat --map albedo=paint --map height=height \
    --map roughness=rough --map metallic=metal --map ao=occl
```

The normal is then derived from the height and `--relief`.

### A/B: `--against`

```
patina sheet new.pat --against old.pat
```

Rows: A (raking light, sphere, tiled, albedo; then roughness, metallic, height on A's own range, normal),
B (the same two rows), and difference views of albedo, height, roughness and the normal angle (black = no change, yellow = the largest change, named in the title).
The readout lists, per channel, the mean and largest difference and the share of texels that changed
by more than 1/255 (0.5 degrees for normals), then for A and for B the layer coverage line and the
warnings (or "no warnings"). JSON: `deltas`, `layers_a`, `layers_b`, `diagnostics_a`, `diagnostics_b`.
Both sides are evaluated at the same `--size`. Two field recipes are compared field against field.

### Deep relief: `--mode relief`

A normal map does not show what a displaced surface does: high parts hide what lies behind them, and on steep sides the texture is stretched. `patina sheet FILE --mode relief` writes `FILE.relief.png`, six pictures of
the same place: from 30 degrees above the surface with its true depth, the same in grey (the relief alone), and with everything steeper than 60 degrees in orange; below them the colour without light, the height, and
the grey relief from above in the same light. So one sees whether something is not carved, or carved and only lost in the colour. Light and shadow are found by rays through the height field.
Where it is orange, the texture is stretched to twice its length and more: lean the sides, lower `relief=`, or keep their colour free of fine grain. `--crop X,Y,W` shows a square of the texture; the text says how
deep the relief is in millimetres (with `tile_size=`) and how much of the tile is steep.

## `patina video`: spinning sphere and moving-light plane

```
patina video FILE [--mode both|sphere|plane] [--size 512] [--px 512] [--frames 240] [--fps 30] [-o PATH]
```

Renders smooth 360-degree looping H.264 MP4 preview videos (8 s default at 30 fps) using all PBR maps
(albedo, normal, roughness, metallic, ray-marched 3D height displacement and shadows, AO, emissive, opacity):

- `sphere`: spins the displaced sphere 360 degrees on a black background while a key light sweeps smoothly
  across the front hemisphere.
- `plane`: orbits a raking light 360 degrees around the plane (default 22-degree elevation, `--elev`) so
  height shadows, normal relief, roughness, and metallic highlights sweep across the surface.
- `both` (default): writes `<recipe>.sphere.mp4` and `<recipe>.plane.mp4`.

Requires `ffmpeg` on `PATH`. Also available directly from `patina sheet FILE --video`.

## `patina inspect`

```
patina inspect FILE NAME... [--size 512] [-o DIR] [--json]
```

`NAME` is any of:

| Name | What |
|---|---|
| `grunge` | a variable of the recipe |
| `panels.height` | one output of a multi-output node |
| `albedo` | a material channel |
| `layer:paint.mask` | the mask the layer was given |
| `layer:paint.alpha` | where the layer really shows (its final coverage) |
| `layer:paint.height` | one channel of the stack right after that layer: `albedo`, `roughness`, `metallic`, `height` (raw units), `emissive`, `opacity`, `normal`, `ao`, `curvature` |
| `base.albedo` | one channel of the base surface, before any layer |

For each name it writes `<recipe>.<NAME>.png` (into `-o DIR` if given) and prints min, max, mean, the
1st/50th/99th percentiles, the share outside 0..1, and the resolved field type (a polymorphic node's
real output type). Gray values are shown 0..1 as grey, Color as sRGB, Vec2/Vec3 as `0.5 + 0.5 * xyz`,
ids as colours.

`--json` prints:

```json
{"ok": true, "ir_hash": "...", "size": 512, "device": "...",
 "items": [{"name": "layer:paint.alpha", "ref": "layer:paint.alpha", "type": "Gray",
            "image": "...png",
            "stats": {"type": "Gray", "size": [512, 512], "nonfinite": 0,
                      "components": {"": {"min": 0, "max": 1, "mean": 0.86, "p1": 0, "p50": 1,
                                          "p99": 1, "clipped_low_pct": 14.1,
                                          "clipped_high_pct": 80.2, "outside_0_1_pct": 0}}},
            "histogram_0_1": [16 counts]}],
 "diagnostics": []}
```

Errors: `layer:paint` without a part or an unknown part is E211; an unknown layer name is E201 with a
suggestion; a recipe without `material(...)` is E209.

## `patina stats`: numbers only

```
patina stats FILE [NAME...] [--size 512] [--above 0.05,0.5,0.95] [--json]
```

The same names as `inspect`, but no image is written: per name min, max, mean, the 1st/5th/50th/95th/99th
percentiles, the share of texels above each `--above` threshold (percent) and the share outside 0..1
(colours per r, g, b; ids: the number of distinct ids and the share of id 0; `layer:NAME.height` and
`base.height` are marked as raw height units). Without names it measures the material channels. For a
material it also prints the raw height range, the layer coverage (`covers`, `over half`, `on top`), the
typical albedo `colour` per layer (mean where it is on top over half; JSON `colour`), the notes and the warnings,
so it answers "did my mask change" or "what height is under this layer" without spending a render. The
MCP tool `stats` returns the same as JSON.

- A name whose value reads `below` (or `mask_of`/`alpha_of`) has one value per layer that uses it. The
  compiler names them `NAME@LAYER` (in the IR's `names`, which are not hashed); `patina stats FILE low`
  measures every one (`low@moss`, `low@dirt`, each with a `context` line), `low@dirt` one of them.
  `render --output low` asks which one.
- `notes`: a value made from `scratches` or `scatter` strokes under one texel, or `fractures` under two,
  says so (they are drawn wider and fainter) and from which size they are full strength. Each note is
  shown once, under the first value it affects; a W210 hint that names the same stroke points to it.
- `spots` (layers visible on at most 3 % of the tile, up to 4 layers): where the layer landed, from its
  alpha above half its peak: how many separate patches, the largest ones (centre `x`, `y`, `w`, `h` and
  `texels`, in texels of this size, x right and y down) and `crop`: `[size, x, y, w]` for a 1:1 look at
  the largest at twice the size (`patina sheet FILE --size 1024 --crop X,Y,256`). Aim a crop at five
  cones or a few nails without spending renders to find them.
- With `material(tile_size=...)`: `tile_size`, `texel_mm` and `depth_mm`, and a line with the texel size
  and the relief depth in millimetres (the sheet prints the same line under the channels). With
  `tile_size=(across, down)` also `texel_mm_down`, and the line says how much the square texture is stretched.

## `patina units`: real sizes

```
$ patina units --tile 2 5mm 3cm
tile 2 m across; lengths are fractions of the tile width
5 mm: width/gap/sigma/radius 0.0025 (1.28 texels at 512 px, 5.12 at 2048); scatter size (a radius) 0.00125
for stamps 5 mm across; something every 5 mm: freq/count/scale 400 (over the cap of fbm, tiles/waves, perlin)
...
```

Without `--tile`, the first argument may be a recipe with `material(..., tile_size=...)`. `--tile 2,2.5` (or a
recipe with `tile_size=(2, 2.5)`) adds a `down:` line per length: the fraction of the height, its texels and the
count down.

```
$ patina stats wall.pat layer:moss.mask base.height --above 0.5
layer:moss.mask (layer:moss.mask, Gray):
  min 0  max 1  mean 0.1214  p1 0  p5 0  p50 0  p95 0.98  p99 1
  share above: >0.5 11.80%
...
```

## Speed

The sheet reuses the evaluated fields: one evaluation (two with `--against`), one upload, one GPU
submit for all panels, one readback. `bench/sheet_timing.py` measures the warm path in process:

```
PATINA_DEVICE=cpu .venv/bin/python bench/sheet_timing.py bench/recipes/painted_metal_lite.pat
```

Target: a 512 px `painted_metal.pat` sheet under 200 ms warm on the RTX 5080; on
lavapipe under 1.5 s.

To see where an evaluation's time goes, `bench/phase_timing.py` prints the host phases from
`EvalResult.stats["phase_ms"]` (prepare, plan, pipelines, record, submit, wait for the GPU, readback,
release, NaN check) and the GPU time per node type from one `profile=True` run:

```
PATINA_DEVICE=gpu .venv/bin/python bench/phase_timing.py presets/old_brick_wall.pat --size 512
```

`bench/targets.py` times all three speed targets (this sheet, 2K evaluate, 4K evaluate plus
mips) for a list of recipes; `--ab OTHER_CHECKOUT` runs it from two checkouts alternately so a busy
machine slows both sides alike. Up to 1024 px, a sheet asks for the extra values its diagnostics look at
(the W210/W214/W234/W235 second looks, the dark-albedo and cover notes) in the same evaluation as the
maps, so they need no second evaluation; this changes no output.

## Reference Deconstruction (`patina analyze`)

When recreating an arbitrary single reference image (a game texture, photo, or albedo map without PBR maps),
run `patina analyze` before writing the `.pat` recipe:

```
patina analyze TARGET.png [-o target.deconstruct.png] [--crops 3] [--crop-px 256] [--palette 6] [--json]
```

It writes a 4x2 visual deconstruction sheet:
- Row 1: full reference with numbered crop boxes, 2x2 tiled preview (with tiling seam ratio), Sobel
  structure/edge map, and k-means palette cluster map.
- Row 2: 3 auto-selected high-detail zoomed crops (so micro-details like cracks, pits, mortar grain,
  or brush strokes are clearly visible at 1:1) plus a palette and blueprint summary panel.

And prints a structured numeric blueprint (or JSON with `--json`): exact sRGB hex palette + area %,
luminance/saturation percentiles, the number of repeating units across and courses down (`count_x`, `count_y` for bricks,
tiles, planks, or panels, how far each course is shifted, and how certain the count is from 0 to 1; "no clear count" when the
wall is too uneven to tell: then count by eye), multi-band FFT amplitudes and V/H/D direction shares, tiling seam score,
and the top-3 nearest local base scans under `reference/quixel` for `scan(...)`.

After authoring the recipe, `scripts/compare_reference.py` automatically switches to single-image mode
when given a single reference file instead of a 4-map scan folder:

```
PATINA_DEVICE=gpu .venv/bin/python scripts/compare_reference.py my_recipe.pat TARGET.png -o compare.png --size 1024
```

The recipe is rendered at twice the size and shrunk, as an export is (`--supersample 1` renders it directly). This
renders a 4x3 comparison sheet (reference, recipe albedo, raking light, abs diff; 1:1 and 2x-zoomed
crops; Sobel edges, k=6 palette comparison, luminance histogram) and prints numeric flags (`W1 lum`,
`W1 sat`, edge density ratio, and multi-band FFT amplitude/orientation).
