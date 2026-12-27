# Writing a recipe from a reference

How to match either a single reference image (a low-res game `.dds` texture, photo, or albedo PNG) or
a scanned 4-map PBR set (for example a Megascans surface imported with `scripts/import_megascans.py`)
with a recipe. The rule behind every step: **measure the reference first, then choose how to build it.**
Materials differ in kind (one smooth roughness ramp tied to colour, or several flat levels with hard
borders; wear with relief, or wear that is only a stain), and a recipe built for the wrong kind stays
wrong whatever its parameters.

## A single picture or a small game texture (`.png`, `.jpg`, `.tga`, `.dds`)

The way of working is on one page: `patina guide` ([patina/guide.md](../patina/guide.md)). In short:

```
patina start                                      # the finished materials
patina start NAME ORIGINAL -o FOLDER              # measures the original, writes FOLDER/recipe.pat, renders it beside the original
patina compare FOLDER/recipe.pat ORIGINAL         # after every change
```

Before writing any `.pat` code, **think like the original environment artist**:
1. **Identify the clean base object underneath** (plain quarried stone blocks, smooth painted sheet metal, cast asphalt, sawn planks). Real bricks are calm stone/clay with physical form (subtle curvature, bevels, cracks), NOT pre-marbled noisy patterns.
2. **Identify the asset's goal and age in the game** (e.g., 200 years of damp wasteland grime vs fresh architecture).
3. **Build in chronological order:** author the clean, believable base material first, then stack multiple independent additive layers of grime, soot, moss, dust, and damage *on top of* the entire surface (crossing joints and seams naturally).
4. **Respect UV-mapped mesh & trim-sheet boundaries:** check `patina analyze`'s `layout=` field (`tiling`, `horizontal_trim`, `vertical_trim`, or `uv_atlas`). If the texture is wrapped onto an existing mesh (UV atlas or trim sheet), **keep every predefined panel border, trim band, seam, strap, and island cutout strictly at its original `(x, y)` coordinates** (read exact normalized positions with `patina probe --at` / `--line`). Never shift, jitter, warp across UV borders, or force-tile UV-mapped textures; verify spatial alignment directly in `compare_reference.py`'s `abs diff` and Sobel edge views.

### What `patina measure` finds

`patina start` measures by itself, with the settings each material needs; what you add on its command line comes on top. For a recipe of your own:
`patina measure ORIGINAL -o FOLDER/original.measured.pat`, then `use("original.measured.pat")` in the recipe. The file holds plain values you may
read and correct; the picture beside it shows everything that was found, drawn on the original. **Look at it first**: wrong outlines make a wrong texture.

| Option | Finds | Names |
|---|---|---|
| (always) | tables by place, one cell for 4 pixels: colour, brightness, fine contrast; without dark lines and spots `m_clean` | `m_color m_tone m_mean m_busy m_clean m_palette m_units` |
| `--share NAME=#hex[,#hex]` | how much of each area has these colours: rust, bare wood, moss, paint (repeatable) | `m_NAME` |
| `--pieces light` / `dark` / `"#b0a890"` | outlines of stones, slabs, plates by the colour of their joints; `--seeds`, `--joint`, `--area` when it goes wrong | `m_pieces m_piece_color m_joint_color m_piece_size` |
| `--rows ...` | the same in straight courses (bricks, shingles, boards); `--uncut` for boards that run through, `--upright` for standing ones | also `m_boxes` = `(left, top, right, bottom, red, green, blue)` for each, `m_cells` = the same with the joints shared out |
| `--rows bricks` | a brick wall: finds the joints by itself, light, dark or painted over, long and short bricks in every bond; takes light that was photographed into the bricks out of their colours. `bricks,light`, `bricks,dark` or `"bricks,#rrggbb"` say how the joints look if it goes wrong | also `m_course`, `m_patch m_tint m_grain m_sand` (how the colour wanders), `m_burnt`, `m_burnt_share`, `m_smeared` |
| `--spots light` / `dark` | bolts, rivets, holes, with `--radius LO,HI` | `m_spots m_spot_at m_spot_size` |
| `--lines dark` / `light` | cracks, seams, scratches, each with its width | `m_lines m_line_width` |
| `--level` | thin dark joints that run level across the picture, also faint ones | `m_level_at` |
| `--marks` | painted lines and letters; the other tables then describe the ground alone | `m_mark m_mark_color` |
| `--without "x0,y0,x1,y1 .."` | leaves out windows, signs, bolts: the tables take what is round them, `--rows` lets the courses go on behind them, and `patina start` takes no tint from them and prints the lines to draw them as layers of your own | |

Use the tables for *where*, tools for *what*: `albedo = palette(...) * (m_tone / m_mean) * (0.5 + d.tone)`, `peel_off(density=m_bare)`,
`weather(...)` weighted with a share. A table painted on directly looks like the small picture enlarged.

### What `patina compare` says

Mean colour, contrast (as a whole, and of the large areas alone), brightness in 8 x 8 fields with the ones that differ most, the borders, the relief in
texels, and `NEXT:` with the one thing to do. The numbers follow what people said about 76 textures rated blind; they find what is wrong, not what is
beautiful. Equal average brightness alone means little. Dark spots in a small original are mostly shadow: give the thing its depth, do not paint it dark.

### Taking a picture apart by hand

When neither helps, `patina analyze` and `patina probe` show more of the original:

```
.venv/bin/python -m patina.cli analyze <REF_IMAGE_OR_DDS> -o out/<name>.deconstruct.png
```

It decodes `.png`, `.jpg`, `.tga`, and DX10/BCn `.dds` files directly, writes a 4x2 visual breakdown
sheet (full + crop boxes, 2x2 tiling check, Sobel edges, k-means palette clusters, and 3 auto-selected
high-detail zoomed crops), and prints the exact sRGB hex palette + area %, luminance/saturation spread
(`p5/p50/p95/std`), the number of units across and courses down (`count_x, count_y`; when it says "no clear count", count them by eye), multi-band V/H/D streak
directions, and the top-3 nearest local `reference/quixel` scans for `scan(...)`.

Then iterate with `scripts/compare_reference.py` at 1024 px (it automatically switches to single-image
mode when given a file and skips FFT bands above the reference's native Nyquist limit so crisp 1K/2K
micro-detail is never penalized against a 256px source):

```
PATINA_DEVICE=gpu .venv/bin/python scripts/compare_reference.py <recipe.pat> <REF_IMAGE_OR_DDS> -o out/<name>.compare.png --size 1024
```

Key guardrails for low-res game remasters:
- **Retain per-unit pattern independence and hero reference details:** separate physical pieces
  (planks, bricks, tiles, panels) must NEVER share one continuous grain or paint pattern across
  seams. Wood gets this from `wood_grain(uv=b.uv, id=b.id)`; shift/rotate `scan(...)` and other
  patterns per piece (`tile_random(id)` driving a `warp`) so they end cleanly at every joint. Inventory and keep
  the reference's specific per-unit landmarks (which planks have peeling paint, knots, stains, or
  distinct tone) instead of washing them into uniform procedural noise.
- **Boards, timber and welds: use `planks`, `wood_grain` and `weld_seam`, not raw math.**
  `sin(u * freq + fbm * 8)` gives oil-spill contour rings, and a blurred line with `sin()` ripples
  gives a rubber weld in a wide rusty smear. The nodes know the anatomy (cathedral arches, knots the
  grain flows round, splits; overlapping puddles, undercut toes, a thin ragged halo) and tile. See the
  table under "Nodes for wear".
- **Brick walls: `bricks`. Block and stone walls that are not brand new: `masonry`, not `tiles` plus noise.** It lays every unit a little off, tears
  its edges, dents and spots its face, and its mortar is a sandy surface of its own that sags between the units and is
  smeared over a few (`wear`, `mortar`, `uneven`; `style="rubble"` for field stones, `course_var` and `length_var`
  for ashlar). `tiles` and `ashlar` are
  for new, regular work. Do not `warp` joints: straight mortar lines wobble like melted rubber.
- **Base colour: `palette`.** The colour of stone, brick, bark, soil or rust is a few related colours in patches within patches,
  each on its own field: hue wanders apart from brightness and from the height. `ramp` over one noise ties them together and
  looks dyed. `palette(id=m.id, colors=[(0, "#a"), (0.6, "#b"), (0.9, "#c")])` = 60, 30 and 10 %; `pieces` = how much of the
  difference lies between the pieces; `speckle` = single grains (0.8 for granite). Height belongs in colour only as a mask.
- **Broken stone lying loose: `rocks`; grass and weeds: `plants`.** `rocks` packs stones of every size from large down to
  gravel, each a tilted solid of its own (`chunky=0` slabs, `1` blocks; `rounding=0.85` river pebbles); do not build scree
  from `worley` or stamped shapes. `plants` grows every plant leaf by leaf (`habit="grass"`, `"creeper"`, `"rosette"`); one
  stamp scattered many times is seen at once. Steer both with `density`, and colour by `tile_random(x.id)`.
- **Close-up detail: `fine_detail`, not another `fbm`.** Real surfaces have about the same contrast in every size of
  detail, from blotches down to one pixel; `fbm` loses half of it per octave, so faces look smooth or blurred from
  close up. `d = fine_detail(id=m.id)`: `colour * (0.5 + d.tone)`, `mix(a, b, d.tint)`, dark `max(d.pits, d.cracks)`.
  Marks gather in a few large patches (`patchy=0.5`): an even speckle looks like a printed pattern from afar.
  With `id` nothing runs over a joint and pieces differ in how busy they are (`vary`).
- **Plan the depth before the colour.** What is sunk in (windows, niches, doors), what stands out (pillars, string
  courses, sills)? `relief=0.01 / tile_size` makes one height unit a centimetre; `recess` draws uneven openings and
  raised parts with a real `depth`. An opening that is only painted dark is flat in the displacement map.
- **What lies at another depth is another surface.** The back of a window, a pillar, a frame are not made of the wall's bricks:
  give each its own pattern and join them with the mask, `mix(m.height * 7, infill.height * 7 - 25 * win.depth, win.mask)`,
  `mix(m.gap, infill.gap, win.mask)`, `mix_id(m.id, infill.id, win.mask)`. Joints that run on through an opening give W293.
- **Age the finished height with `weather`:** `grime` crosses joints and sits in hollows, `runs` hang below real ledges
  and sills (not from joints or the heads of deep openings), `worn` rubs the edges, `drift` varies the tone.
  All of them come in patches, so raise `amount` for a sooty wall instead of stacking a second flat dirt layer. It works on any material and any height unit.
- **Read the scan first with `patina study SCAN`** (MCP `study_surface`), then hold the recipe against it with `patina study FILE SCAN`.
  See [Read a scan's maps](#read-a-scans-maps).
- **Check with `patina realism FILE REF`** (MCP `check_realism`): it names what still reads as a clean drawing, although palette
  and histogram match. See [What the realism check judges](#what-the-realism-check-judges).
- **Avoid blobby camo `colonies` and blurry `slope_blur`:** oversized `colonies(size=0.05+)` with
  raised `add(thickness=...)` look like camo stickers at 1:1, and `slope_blur(..., mode="average")`
  melts sharp rock facets into doughy lumps. Drive moss, grime, and pale mineral crests from stone
  relief (`1 - cavity(brick_h)`, `in_gap`, `cracks`, `rock_base_h`) modulated by high-frequency rock
  grain.
- **Keep base stone albedo calm; stack multiple independent, colour-varied weathering layers ON TOP:**
  putting high-contrast swirled rock noise directly into the base brick albedo while leaving mortar
  lines 100% crisp and untouched makes a wall look like "clean bricks with a pattern embedded." Keep
  stone micro-relief crisp in height/normal with restrained base albedo contrast, and stack multiple
  additive weathering layers across both bricks and mortar at different scales and colour temperatures
  (warm brown-tan dirt, cool slate soot, earthy olive moss, chalky dust, pale mineral crusts). Give
  each layer independent spatial seeds so colours interleave *within* regions rather than splitting
  into rigid "top dark, middle light, bottom dark" bands.
- **Match the full luminance histogram width and macro band direction:** do not wash out contrast by
  stacking translucent `fbm` layers, and follow FFT band `1-4` and `4-16` V/H/D shares.
- **Ground 1K/2K micro-relief at realistic scale:** use `scan(..., repeat=2..3)` (3 rotated/offset
  variants picked per block) with tight high-pass (`blur(0.006..0.010)`) for crisp 2-15 mm stone grit,
  not `repeat=1` stretched hills or flat `white_noise` static.

## 4-map scanned PBR set: Step 1 (measure the reference)

```
.venv/bin/python scripts/analyze_reference.py reference/quixel/<Set>
```

It prints, at 1024 px:

- **roughness values**: percentiles, std, the number and positions of histogram peaks, and a
  32-bin histogram over the reference's own range (a fixed 0..1 histogram puts most scans into one
  or two bins);
- **roughness to colour**: the texels ordered by roughness, in fifths, with each fifth's mean albedo,
  saturation and height rank;
- **albedo values**: luminance and saturation percentiles;
- **correlations**: roughness with luminance and saturation, height with roughness, luminance and
  saturation;
- **layout**: per frequency band (cycles per tile) the amplitude and the share of energy in vertical
  stripes (V), horizontal stripes (H) and diagonals (D), for roughness, luminance and height;
- **edge character**: how often roughness jumps by more than a third of its own std between
  neighbouring texels (hard borders give high values);
- **relief**: the normal map's std, split at 64 cycles per tile (sheet waviness and large shapes
  below, grain above). A scan's height map states its scale wrongly, so the normal map is the
  calibrated relief measure (`scan()` takes the depth from it); height is only used through scale-free numbers.

Write the numbers you use into the recipe's header comment. Then decide from them:

| What the reference shows | What to build |
|---|---|
| One roughness peak, narrow spread (the usual case: 19 of 22 surveyed scans have std below 0.06) | Continuous roughness in a small range. If roughness follows luminance (correlation beyond +-0.6), derive it from the same fields that drive the colour. |
| Several roughness peaks | One layer per peak, each with a flat value and a hard mask; coverage set with `histogram_scan` to the measured share. |
| Height tied to roughness or colour (correlation beyond +-0.3) | The wear has relief: use `add`, `subtract`, `height_blend`, and masks from `below.height`, `curvature`, `cavity`. |
| Material lying on the surface: mortar, mud, snow, moss, thick paint | A surface with its own height and `height_max(level=0, follow=0.03, fillet=0.05)`, no mask: the higher surface shows, sunk pieces get covered, and `level` sets how much. A painted-in mask looks like spatter. |
| Height independent of both (below 0.15) | Wear layers use `keep()`; put the relief in the base. |
| In between | Mixed: decide per layer, and check with the per-fifth table which roughness range carries the relief. |
| A band with a clear direction | Give the field at that scale that direction; check each band, they can differ. |
| Energy below 16 cycles in roughness or colour | Vary whole tiles or large regions (`tile_random` on the pattern's id, or a low-frequency field). |

- **normals against height**: how well the slopes of the normal map fit those of the height, across and down (1 = the same relief,
  below 0 = the normals are upside down, 0 = they do not belong together), and the depth that fits the normals. Beside a recipe it
  flags upside-down normals, normals of something else, a flat height and one that is too deep or too shallow.

## Step 2: build, then compare

```
PATINA_DEVICE=cpu .venv/bin/python scripts/compare_reference.py my.pat reference/quixel/<Set> --size 2048
```

It renders the recipe (at twice the size and shrunk, as an export is), prints both sides' measures with `<-` flags where the recipe is outside the
starting limits, and writes a sheet (default `out/compare/<recipe>--<set>.png`): both sets of maps,
raking light on both normal maps, the roughness histogram of both, and 1:1 crops of albedo and
roughness (`--crop x,y` picks the spot, in tile fractions; use `--size` equal to the reference's
resolution for true 1:1). The flag limits are starting values: a report without flags is not a
pass by itself. Look at the crops.

## Read a scan's maps

Whole-tile numbers can match while a joint is flat where it should sink as a U. `patina study` therefore takes the surface apart, the way
a texture artist reads a set of maps:

| Call | Answer |
|---|---|
| `patina study SCAN` | what to build, in sentences: before the first line of a recipe |
| `patina study FILE SCAN` | what the recipe lacks, the most visible first, each with the kind of node or setting that deals with it |
| `patina study FILE` | what the recipe itself does, to compare with what you meant |

It splits the surface into two parts by colour, height and gloss together (brick and mortar, stones and soil, chipped paint and rust), or, when
everything has one colour, by the net of joints that shows in the relief alone (painted bricks, buttoned leather). `--names brick,mortar` gives
the higher and the lower part their names. Sand, bark or cloth have no two parts and are read as one surface. Then it measures:

- **the cross-section**: height, lightness and gloss from the middle of one part over the border to the middle of the other. A joint that sinks
  as a U, a rim that is darker, a colour that runs over the border;
- **the view from a distance**: patches far larger than a brick or a thread: how much lightness, hue and the share of the parts vary, and whether
  the patches form bands. A pattern that is the same all over looks drawn, however good it is close up;
- **detail by size**: relief, lightness and hue per size in mm; a few deep holes, a few high bumps or both alike; whether it runs one way;
- **what the shape does to the colour**: how the highest and lowest spots of each size differ from the rest. This link between the height and the
  colour map is what makes a surface look worn and not painted. A recipe whose tone and height come from unrelated noise has none;
- **pieces**: how much one brick or stone differs from the next, and how much varies inside one;
- **the outline**: how ragged it is, and how suddenly the colour changes.

How to use it:

1. Look at the picture first. Yellow and blue show the two parts: when they are not the parts you mean, the border lines tell nothing.
2. Deal with what shows from a distance first (the list has it first), then with the close view: one or two lines at a time, a render in between. Sizes in the advice are fractions of the recipe's tile,
   ready to paste. State `tile_size`, or all sizes are guesses.
3. Findings under about 1 are noise: quarters of one and the same scan differ by that much from each other (2.5 at most, for the hue of
   big patches in a brick wall).
4. The list ranks, it does not judge. A wall can differ from the scan because it is another wall. Do not chase every line, and do not add up
   the numbers: look at the render beside the scan.

The scan's half is kept in the cache folder (numbers and the masks of the parts, no maps), so the second comparison takes half the time;
`--size 1024` is about four times as fast and leaves out the finest detail. `--json` prints every number.

## What the realism check judges

`patina realism FILE REF [--like] [--kind KIND]`, or `patina realism FILE [--kind KIND]` when there is no reference:

| Call | Compared with |
|---|---|
| `FILE REF` | the original picture or scan folder with the same layout: colour patches, casts and openings place by place; with a scan folder also relief, gloss, sharpness and the stated real size |
| `FILE REF --like` | another sample of the same kind of material: the natural range of many scans, widened by what this sample shows |
| `FILE` | the natural range of the scans alone |

In all three it renders at 1024 px, reads colour, roughness, normals and height, and names these faults:

- **blur**: the finest detail (2-4 pixels wide) has clearly less contrast than detail twice as wide. Also what a pattern drawn too
  large for the tile, or a small picture enlarged, looks like;
- **static** and **plain noise**: pixels without connection, or detail without form (the same contrast everywhere). The histogram
  and the strength at each size are left out of this measure, so noise with the colours of a scan fails too;
- **plastic, gloss, relief**: one roughness everywhere, hardly any slope. Polished stone, paint and glass can really be that flat;
- **normals, height**: upside-down or mirrored normals, normals that do not belong to the height, a flat height under normals with
  relief, a height much deeper or shallower than the normals show;
- **repeats**: the same patch several times in one tile, down to the grain;
- **size**: a stated size that differs from the scan's, and with `--kind masonry` courses whose height in cm no scanned wall has;
- **character**: empty faces, detail crowded into a few places, one hue, one size of detail, ruled lines, no broad stains, and so
  on. One or two of these outside the range happen to real scans and are printed as a note; three fail;
- **height map painted again** (a note, never a fail): at some size of detail the colour or the roughness follows the height more
  tightly than in 9 of 10 scans. It comes from taking every mask from the height, the gaps or the edges. Let one layer do that, and
  give the others places of their own: `weather`, `runs`, `colonies`, a broad `fbm`, `tile_random(id)` per piece.

The limits are not set by hand: `scripts/measure_surface_ranges.py` measures the scans and the same scans with one fault each, and
writes `patina/preview/surface_ranges.json` (numbers only). Run it after adding scans. A kind of material gets a range of its own
from 8 scans on. None has that many yet, so all kinds share one range, and the output says so.

What it cannot see: relief that is only too weak or too strong (without the original beside it), a real size that is stated wrong
while the maps stay the same (without a scan folder of the same layout), and shapes that are plausible in number and wrong in form:
pillow-like stones, a drawn crack net, a flat joint. `patina study` sees some of these. A pass is not an approval: look at the render beside a photo.

## Rules that hold whatever the reference shows

1. **Match the roughness spread and the normal std before anything else.** They are the two numbers
   furthest off in recipes written from imagination (most scans have a narrow roughness spread; an
   imagined recipe has several times that).
2. **Before naming a material ("bare metal", "primer", "dirt"), read the colour of that roughness
   range** in the per-fifth table. Glossy with the base colour is polish, not exposed substrate.
3. **When a mask is hard, add the fine noise to the field before the threshold.** A soft mask
   multiplied by noise afterwards gives fog, not a ragged edge:

   ```python
   ragged = histogram_scan(blotches + 0.15 * fbm(freq=48), position=0.2, contrast=0.9)   # good
   foggy  = histogram_scan(blotches, position=0.2, contrast=0.5) * fbm(freq=48)          # fog
   ```

4. **Populations of marks (stains, chips, dabs, scratches) are scattered objects with a density,
   not thresholded noise.** Thresholded noise is for continuous things (damp, patina, mottling).
   Build one mark, then scatter it:

   ```python
   # one dab: a soft oval dragged to the right (smear gives the tail), broken up by a large noise
   # before the threshold; repeat(2) makes four cells, and the noise differs per cell, so the
   # stamp image holds four variants for stamp_grid=2
   cells = shape("rounded_rect", size=(0.34, 0.22), roundness=1, center=(0.3, 0.5)).repeat(2).blur(0.03)
   tail  = smear(cells, angle=0, length=0.12, falloff=1.0)
   field = tail * (0.4 + 0.9 * fbm(freq=8, octaves=3, seed=62)) + (fbm(freq=40, octaves=4, gain=0.7, seed=60) - 0.5) * 0.35
   dab   = field.smoothstep(0.33, 0.39) * tail.smoothstep(0.02, 0.12)
   dabs  = scatter(stamp=dab, stamp_grid=2, density=rows, value_from=where,
                   count=900, size=0.08, scale=(0.5, 1), angle=0, angle_spread=16)
   ```

   Without `stamp` every stamp is the same clean shape, and without `density` placement is uniform;
   both read as computer-made on worn surfaces. Scratches come in strokes: `scratches(bundle_size=20,
   width_var=0.6, taper=0.7, curve=0.15, breakup=0.5)` gives fans of varied hairlines instead of a
   comb of identical lines.
5. **Check at 1:1, not only the whole tile.** The remaining differences of a good recipe are at
   texel scale.
6. **A recipe that replicates one scan says so in its header and does not replace a general
   preset.**

Not rules (withdrawn after the survey): "never add noises for roughness" and "most wear is
`keep()`". Both are true for burnished intact paint and false for weathered wood, rusting iron,
chipped paint, concrete or damp plaster.

## Nodes for wear

| Need | Node |
|---|---|
| marks of one kind, thinned by a mask, each with its own value | `scatter(stamp=..., density=..., value_from=...)` |
| a few variants of a mark | one stamp image of `g x g` cells with `stamp_grid=g` (`repeat(g)` of the mark times a per-cell noise) |
| organic marks without drawing a stamp | `scatter(shape="leaf" / "pebble" / "chip" / "footprint" / "tuft")`: pebble, chip and tuft outlines differ per stamp |
| grass tufts, straw, weeds in joints | `scatter(shape="tuft", aspect=0.04-0.08)`: clumps of 7 to 13 thin, slightly curved blades, every tuft different, longer towards +x (`angle`, narrow `angle_spread` for wind-blown); loose straw: `shape="line"`, `aspect=0.03`, narrow `angle_spread`; `density=` keeps them to joints or edges |
| detail inside each stamp that turns with it (leaf midrib, tread bars, facets) | `s = scatter(...)`, then `s.uv.x` (along the stamp) and `s.uv.y` (across), about -1..1 |
| soft folds and creases (leather, fabric) | `scratches(profile="round", width=0.01-0.05, curve=0.3-0.6)` |
| cracks: networks, long fractures, cracks inside chosen tiles | `fractures(mode="network" / "lines", mask=...)`; see [cookbook.md](cookbook.md) |
| a value per crack plate or per crack (plate shade and tilt, sealed cracks) | `c = fractures(...)`: `tile_random(c.id)` per plate, `c.uv.x * a + c.uv.y * b` a plane per plate, `tile_random(c.crack_id).value.threshold(0.65)` picks whole cracks (cookbook "Dried mud plates", "Tar snakes") |
| dragged dirt, rain streaks, rust runs | `smear(x, angle=..., length=..., falloff=...)` (`angle=90` runs down the image) |
| thin runs under ledges, bolts and holes (rain, rust, resin) | `r = trickle(source, length=..., width=...)`: `r.out`, a wide wash in `r.halo`; every edge sends its own runs, uneven and dried in patches (`rough=0.5`, default); `rough=0` = clean lines, the same under every ledge |
| lichen, moss, verdigris, mould, spills, salt crust, rust bloom, puddles: patches that grow and merge | `colonies(density=..., follow=..., cover=...)`: `mask` (hard), `rim`, `interior` (`texture="granular" / "cracked" / "smooth" / "tufted"`), `height`, `radial`, `id`, `random`; `form="rosette" / "cushion"`, `porosity`, `stretch` + `direction`; see [cookbook.md](cookbook.md) |
| a stain creeping one way from a source (salt up from joints, damp from a floor) | `seep(source, angle=..., length=..., fingers=...)`: `out` fades, `mask` and `front` stay crisp |
| alternate tiles (checker, crossed motifs) | `tiles(...).parity` (also `planks`, `hex`) |
| a colour per chip or tile from a fixed palette with weights | `ramp(tile_random(id).value, [(0, a), (0.5, b), (0.8, c)], interpolation="constant")` |
| bundles of hairline scratches | `scratches(bundle_size=..., bundle_width=..., fan=..., taper=..., curve=..., breakup=...)`; `rough=0.5` (default) wanders, presses unevenly and tears its sides, `0` = ruled by a machine (brushed metal, a cutter's marks) |
| every panel, brick or plank a bit different | `tile_random(tiles(...).id)` (also `masonry`, `planks`, `hex`, `scatter` ids and `worley` ids) |
| floorboards, cladding, fences | `b = planks(count=(boards per row, rows))`; upright: `direction="y"`, `count=(columns, boards per column)`; no end joints: `joints=False`; uneven widths: `width_var=0.2-0.4`; joints in steps: `stagger=0.5`; how old they are: `wear=0.2` a good floor, `0.5` old boards (default), `1` barn wood, `0` machined laminate. `b.gap` = the dark trench, `b.edge` = trench and bevel |
| wood grain, knots, drying splits | `w = wood_grain(uv=b.uv, id=b.id)` on `planks`, `tiles` or `ashlar`: every board its own, along its longer side. `ramp(w.grain, ...)` for colour; `w.height`, `w.checks`, `w.knots`. Old and weathered: `fiber_strength=0.7`, `splinters=0.7`, `checks=0.4`; planed: `fiber_strength=0.3`, `splinters=0.1`, `checks=0`. `splinters` are the short broken fibres between the long lines: without them wood looks like a stretched picture |
| weld beads | `w = weld_seam(start=(0, 0.5), end=(1, 0.5))`, or `panels=(nx, ny)` on the borders of `tiles(count=(nx, ny))`: `plate + (w.height - 0.25) * 0.4`, bare metal on `w.bead`, dirt on `w.toe`, rust or soot on `w.halo`; by hand (`rough=0.5`, default), TIG (`rough=0.2, spatter=0`), dirty repair (`rough=1, spatter=0.7`) |
| old block, ashlar or field-stone walls | `m = masonry(count=(8, 20), wear=0.6)`; `style="rubble"`; masks `gap`, `film`, `pits`, `damage`, `tone`, `id`; `relief` about `0.4 / courses` (cookbook "An old brick wall", "Field stones") |
| brick walls of every kind, new or old, also close up; a brick wall rebuilt from a photo | `patina start bricks PHOTO -o FOLDER`, or by hand `b = bricks(count=(8, 24), torn=0, creased=0, smear=0.1)`: height with its mortar, masks `brick tone core band spots chip film mottle speck` for the colours, `piece` for one colour per brick; `relief` = `1 / courses` (copy `presets/red_brick_wall.pat`) |
| rough stone walls whose stones jut out, field stones, setts, rock-faced blocks, a wall rebuilt from a photo | `s = stone_faces(id=..., size=0.07)` on `masonry(style="rubble").id` or on `layout` polygons, then `j = fill_joints(s.height, id=s.id, size=0.07)` for the mortar, `relief` = `size`; `mix(lime * (0.5 + j.tone), rock * (0.5 + s.tone), j.stone)` (cookbook "A rough stone wall") |
| cast concrete: walls, pillars, bunkers, tunnels | `c = cast_concrete()`, `relief` = its `size` (0.0075 on a 4 m wall): blow holes, tie holes, pour joints, calm skin; `grey * (0.5 + c.tone)`, dirt in `c.holes` (cookbook "Stained concrete") |
| rain, soot, algae, rust running down a wall | `w = water_stains(surface=c.tone)` from the top edge, `source=` from ledges, joints, holes, `amount=` a measured table; `mix(wall, "#3b3735", w.out)`. Single thin drips: `trickle` |
| the colour of stone, brick, soil, bark, rust | `palette(id=m.id, colors=[...]) * (0.5 + fine_detail(id=m.id).tone)`; `patina analyze PHOTO` prints the `colors` list; `c.pick` = number of the colour, for its own roughness |
| rocky ground, scree, gravel, crushed stone, river pebbles | `r = rocks(size=0.05, smallest=0.002)`, `relief` = `size`: true proportions. `r.ground` = soil between them, `r.large` = lichen and veins on the large ones; `tile_random(r.face)` = a tone per split face; `amount=0.3` = loose stones on soil (cookbook "Rocky ground with weeds and grass") |
| layered rock, cliff, slate, shale, bark, scaling rust, many coats of paint | `f = broken_plates(size=0.3, stretch=4, stray=0.15)`, `relief=0.07`: plates of every size over each other, thick at the broken edge, run out at the back. `angle` = the way the ledges face. Slate `stray=1, tilt=0.5, relief=0.02`; rust and paint `size=0.1, stretch=1.3, stray=1, tilt=0.25`. `small`, `patchy`: how shattered, and where. The surface itself comes from you: a broad `fbm` and `fine_detail` into the height, `tile_random(f.id)` shades each sheet, `f.scar` fresh, `f.lip` paler, `f.gap` dark (cookbook "Layered rock") |
| girders, panels, trim sheets, rivet rows, cut-outs: anything whose parts sit at exact places | `g = layout(units=256, parts="""...""")`, one part per line in the pixels of the original: `box`, `bar`, `curve`, `poly`, `disc`, `row`, `cut`; `opacity=g.mask`, wear from `g.edge`, `g.dots`, `g.id`; `material(tile="none")` (cookbook "Riveted girder with cut-outs") |
| driftwood, wood chips, bark mulch, forest litter, twigs, straw, building waste | `w = debris(size=0.12, wide=0.08)`, `relief` = `size`: pieces from litter to branches that rest on each other; `palette(id=w.id, pieces=0.7) * (0.35 + 1.1 * w.grain)`, dark `w.crack`, `w.cover` = where wood lies; `density` for heaps, `ground` for the height they lie on (cookbook "Driftwood and wood chips") |
| asphalt, exposed aggregate concrete, terrazzo, chippings, resin gravel: stones held in something | `a = aggregate(size=0.0042, smallest=0.001, proud=1)`, `relief` = 2 x `size`: `a.stone` (stone or binder), `tile_random(a.id)` = a tone per stone (few dark, few pale), dark `a.hole`; `proud=0, rough=0` = ground and polished; `gone` = stones that have fallen out, `expose` = where it is weathered and where polished by wheels (cookbook "Old asphalt road") |
| cracks that look broken, not drawn: through asphalt, concrete, plaster, stone | `k = crack_open(lines, width=0.001, crumb=0.002, reach=0.07, web=0.5)`; `lines` = `layout` curves (`edge=0`), `crack_line` or `fractures(width=0.002, branches=0, rough=0)`. Through stones in a binder: `aggregate(gone=k.gone)`, nothing else. On plain material: dark `k.open`, paler or dirtier `k.chip`, `k.height` in the relief |
| road markings, painted floors, limewash, dust: a coat rubbed off, not flaking | `p = rub_off(height, area=mask, id=a.id, hole=a.hole, amount=0.12, size=0.003)`: `mix(ground, paint, p.coat)`, `height=p.height`, dirtier on `p.thin`; flakes as well: `p.coat * (1 - peel_off(...).gone)` |
| a lawn, grass verge | two `plants(habit="grass", count=5000, fullness=0.1)` layers, `leaf` 1/25 to 1/30 of `size`, a shade per blade, dark roots (cookbook "A lawn, blade by blade"); blades over a kerb or bank: `lean=0.7, angle=270` |
| grass, weeds, ground cover, bare twigs | `p = plants(habit="creeper", density=where, size=0.06, leaf=0.003)`: masks `leaf`, `stem`; `p.tip` = 0 at the root, 1 at the ends; `p.id` per leaf, `p.plant` per plant; `p.dry` = dead shoots (`dead=0.3`: their share); `habit="litter"` = fallen stalks and needles; `leaves=0` = twigs. Layer height: `below.height.blur(0.003) + p.height`, `replace(level=0, scale=1)` |
| grain, blotches, specks, pores and hairlines that hold up at one pixel | `d = fine_detail(size=0.03, id=...)`: `tone`, `tint`, `height`, masks `specks`, `pits`, `cracks`; one per material, each with its own `seed` |
| windows, arches, niches, doors, panels; pillars, bands, sills that stand out | `r = recess(positions=[...], size=(w, h), shape="arch", uneven=0.3)`: `- 25 * r.depth` sinks it, `+ 12 * r.depth` raises it; `size=(1, h)` is a band; `r.surround`, `r.sill`, with `stones=0.05` planned as cut stones: `masonry(id=mix_id(ashlar(...).id, r.block, max(r.surround, r.sill, r.mask)))` builds wall and frame in one bed of mortar; the back gets a pattern of its own (cookbook "Windows sunk into a wall") |
| dirt, soot, rain runs, rubbed edges on any material | `w = weather(height, id=..., amount=0.4)`: `w.grime`, `w.runs`, `w.worn`, `w.drift`; floors: `gravity="none"` |
| setts or old pavers in rough rows | `tiles(row_jitter=0.6, size_var=0.12, corner=0.015)`: each row shifted by its own random amount, faces smaller and off-centre (uneven joints), rounded corners; `wear=0.6` breaks and rounds every stone in its own way (cookbook "Setts in rough rows") |
| paint, plaster, primer, bark or the burnt skin of a brick coming off | `p = peel_off(height, id=..., amount=0.3, size=0.05)`: `p.gone` (torn flakes, crisp edge, exactly that share), `p.edge` (the broken line), `p.height` (skin with lifted lips over the body: add a little of it), `p.piece`; edges and corners go first (`edges`), `density=damp` says where, `stretch=6` along wood grain. A second call with the same `size` and `seed` and a smaller `amount` is the primer below |
| lichen, moss, verdigris: how grown they look | `colonies(rough=0.5)` (default): frayed outlines, crooked grains and plates, cracks that open and close; `0.2` for clean flakes (enamel, thick paint), `0.1` for liquids on glaze or metal and open water (they draw themselves smooth), `0` for the flat plates and round grains of before |
| cloth, sacking, baskets, wire mesh | `w = weave(count=24)`: every thread wanders, swells and is a bundle of loose fibres (`rough=0.5`, default); `0.25` fine even cloth, `1` hand-spun sacking, `0` = exact round wires (mesh, chain-link, technical cloth). Denim, khaki, tweed, satin: `pattern="twill"`, `"herringbone"`, `"satin"` at the cloth's real thread count (up to 4096), `mix(blue, white, w.across)`. The yarn: `fibres` (12 coarse, 40 fine), `twist`, `plies` and `hairs`. Colour it with `mix(dark, light, w.tone)`, never one flat colour; `roughness=0.6 + 0.3*w.fray` (tight yarn is sleek, worn yarn dull); `w.hairs` is the mask of a layer for the fuzz over the holes. `relief` is a share of the tile's width: about 0.0006 for denim, 0.003 for a jute net on 25 cm. See `denim`, `jute-net` and `cotton` in the cookbook. Judge cloth on a crop at 8K |
| cloth that was folded, rumpled or crumpled (tarpaulin, tent, flag, bed sheet, paper) | `f = folded(count=(5, 6), fold=0.4, rumple=0.45, crumple=0.5)`: the sheet is let settle as real cloth does, so folds turn over from strip to strip and crumples have flat faces. `relief` is a fifth of a panel at most (0.03 for six panels); the weave goes on top: `height=f.height + 0.004*w.height`; paler on `0.2*f.crease` (cookbook "Tarpaulin"). Never bend cloth with `fbm` or `warp`: that is dough |
| buttoned upholstery (sofa, headboard, car seat, mattress, padded door) | `t = tufted(count=(3, 4), button=0.066)`: dents, tucks from button to button, creases. `pattern="square"` with `cord=0.012` for a seat with piping, `button=0` for a quilt. `relief` is the real depth (0.1 sofa, 0.045 seat). Make the cloth or leather flat and let it follow: `warp(cloth, by=t.pull, amount=0.2)`; paler on `t.rub`, dust on `t.line` (cookbook "Buttoned sofa", "Buttoned leather seat") |
| carpet, rug, towel, plush, velvet, fleece, artificial turf | `p = pile(count=160, lean=0.4)`: every tuft drawn strand by strand, lying against the next one. `kind="loop"` for a towel or loop carpet (`fibres=14, twist=0.6, stray=1`); wool that opened up `splay=0.95, fibres=64`; turf `fibres=6, splay=0.5, twist=0`; velvet `count=400`. `clump` parts it in dark lines. Colour: `mix(dark, light, p.tone)`, darker on `p.gap`; `relief` is 1.5 / count; hairs and lint on top with `scratches`. Soft wool: `height=mix(p.height, blur(p.height, 0.001), 0.45)` (cookbook "Plush carpet", "Terry towel"). Long fur it does not do |
| seams, stitches, hems, piping (cloth, canvas, leather) | `s = sewn_seam(kind="lap", width=0.014, stitch=0.0022, thread=0.0007)`: `lap` tarpaulin, `felled` jeans and tents, `piping` sofas and bags, `butt` leather. `cloth + 0.07 * (s.height - 0.4)`, the thread's colour on `s.thread`, dirt on `s.line`, rubbed pale on `s.band`, `worn` tears stitches out, `tile_random(s.id)` shades each piece of cloth |
| how old laid pieces are (`tiles`, `hex`, `ashlar`) | `wear=0` ruled edges, exact (default for `tiles` and `hex`: factory work, UI); `0.4` used, `0.5` (default for `ashlar`), `1` a ruin: bent and chipped edges, knocked-off corners, uneven bevels, tilted faces, no two alike. `height` carries all of it |
| long plates, bark ridges, wood checks, elongated stones | `worley(scale=9, stretch=3, along="y", bend=0.6)`: cells three times longer down than across, still tiling; `border` stays even on every side (cookbook "Bark plates") |
| fine specks, sand, salt or granite grain | `white_noise(cells=<render size>)` for one value per texel, or `.blur(...)` of about half a cell for softer grain; fewer cells show as hard square blocks (W274 at render time) |
| angular stones, gravel, chippings (not round discs) | `aggregate` for stones in a binder, `rocks` for loose ones. A flat pattern of chips only: `c = worley(scale=...)`, then `c.border.smoothstep(0.04, 0.12) * tile_random(c.id).value.smoothstep(0.4, 0.43)`: crisp polygons with an even gap, only some cells kept so binder shows between; `bend=0.3` on the worley breaks the ruled edges (0.6 = mud, bark, flakes); two or three scales for mixed sizes (`presets/asphalt.pat`). Not as a scatter stamp: worley's lattice is shifted per seed, so its cells do not line up with `stamp_grid` cells and the stamps come out cut |
