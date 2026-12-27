# patina guide checks: commands, reading the sheet, common mistakes

## The loop without an original, or against a scan
1. **Measure** (when there is a reference): numbers first, then the recipe. See "Measure first".
2. **check**: fix every error. One call reports every error of a stage, each with a hint.
3. **render** the sheet (`view="sheet"`), and **look at it**: shapes, contrast, relief, seams.
4. Read the readout under the panels: channel ranges, layer coverage, warnings.
5. **stats** (numbers, no image; cheap) or **inspect** (with images) the value that looks wrong
   (`layer:rust.alpha`, `grunge`, `edges`, `layer:sand.height`).
6. **Edit** one thing, render again with `against=` the previous version to see what changed.
7. **export** when it looks right. Tools (MCP) and the same commands (CLI):

| Tool | CLI |
|---|---|
| `check(recipe)` | `patina check FILE` |
| `render(recipe, view="sheet", against=None)` | `patina sheet FILE [-o OUT.png] [--against OLD]` (default `FILE.sheet.png` beside it) |
| `inspect(recipe, targets=[...])`, `render(recipe, view="roughness")` | `patina inspect FILE NAME...` |
| `stats(recipe, targets=[...], above=[...])` | `patina stats FILE [NAME...] [--above 0.1,0.5]` (no image; also `.asset`) |
| `render(recipe, size=1024, crop=[x, y, w])` | `patina sheet FILE --size 1024 --crop X,Y,W [--panels albedo,rake_ul]` (1:1 crops) |
| `export(recipe, out_dir, size, profile)` | `patina export FILE ...` |
| `list_nodes()`, `describe_node([...])` | `patina nodes`, `patina describe NAME` (nodes, height modes, `mask_of`) |
| `list_presets()`, `get_preset(name)` | files in `presets/` |
| mesh assets: `check_asset`, `build_mesh`, `asset_sheet`, `render_asset`, `export_asset`, `list_ops` | `patina check/mesh/sheet/render/export FILE.asset`, `patina ops` |

`recipe` is the recipe text itself or a path to a `.pat` file. There is no hidden state: pass the full
recipe every call. Start from a preset (`get_preset("scaling_rust")`) rather than a blank page.

## Against a scan with all its maps
Do not author from imagination when there is a reference. Measure it with the comparison tool, write the
numbers into the recipe header, then build to them (`docs/authoring.md`):

- Match the **roughness spread** and the **normal std** first; they are furthest off in guessed recipes.
- One roughness peak: continuous roughness in a small range. Several peaks: one layer per peak, flat value,
  hard mask, coverage set with `histogram_scan(x, position=share)`.
- Height tied to roughness or colour: wear layers carve or add (`subtract`, `add`, `height_blend`, masks
  from `below.height`, `curvature`, `cavity`). Height independent: wear layers `keep()`.
- Before naming a part ("bare metal"), read its colour in the reference: glossy with the base colour is polish.
- Hard mask: add fine noise to the field **before** the threshold, not after (fog); not so much that it alone passes (W273).
- Populations of marks (chips, stains, scratches) are `scatter`/`scratches` with a count, not thresholded noise
  (damp, mottling). One crack A to B: `crack_line(start=, end=)`; in exactly N tiles: `crack_line(count=, chance=)`.
- Check at 1:1, not only the whole tile: `patina sheet FILE --size 1024 --crop 256,256,256` (MCP
  `render(..., size=1024, crop=[256, 256, 256])`) gives raking light, albedo, roughness and height of that
  corner at one texel per pixel in a small image (`--panels albedo,normal` picks the panels; up to size
  2048). `patina sheet FILE --size 1024 --one-to-one` is the whole sheet at 1:1 (4136 px wide);
  `inspect` PNGs are 1:1 too; `supersample=2` shows it as exported (rendered at twice the size, shrunk). Where did small marks land? `stats` lists their spots and a `--crop` around the largest.
- **Read a scan first**: `study_surface(SCAN)` / `patina study SCAN [--names brick,mortar]` says how it is built (parts, curve of a joint, what high and low spots do to the colour); `patina study FILE SCAN` ranks what a recipe lacks, with the setting for each.
- **Realism check**: `check_realism(recipe, reference_path)` / `patina realism FILE REF` says what still looks fake (blur, noise, flat relief or gloss, empty faces, wrong normals, colour that is the height map again) and what to change (`like=True`: another sample of the same material; no reference: the natural
  range of real scans). It misses wrong shapes: look at the render beside the reference, never alone.

## Reading the sheet
- Row 1: raking light from upper left and lower right (a bump is lit facing the light, a dent opposite),
  lit sphere, the tile 2 x 2 (a line or repeated blotch at the border = seam or obvious repeat).
- Row 2: albedo, normal (DirectX: a bump is pink on its top edge, cyan on its bottom), roughness, metallic.
- Row 3: height (0..1), AO, emissive. A flat-looking sheet means a flat material: nothing is exaggerated.
- Readout: channel ranges and means, height depth, layer coverage, then warnings with hints (fix them first).
  `covers` = the mask's mean strength (0.5 everywhere covers 50 %: softening a mask lowers it; `stats` adds
  `over half`); `on top` = nothing later covers it, what you see as this layer (base and layers add up to 100 %):
  "primer covers 97 %, on top 8 %" means 8 % shows primer. "Visible" (W212) = not overwritten in its channels.
- `against=OLD` (A/B): both sides (lit views and albedo, then roughness, metallic, height and normal) plus
  difference views; the readout lists how much each channel changed, then each side's layer coverage and
  warnings. `OLD` is the earlier recipe, not its PNG: copy the recipe before each edit (`cp r.pat r1.pat`).

## Common mistakes (the diagnostic and the fix)
| Code | What happened | Fix |
|---|---|---|
| E101 | a line that does nothing, a class, a lambda, an import | the hint names what to write; loops, `if` and lists are fine in a `.pat` |
| E201 / E202 | unknown node or name / unknown parameter | take the suggestion; assign names before use; `list_nodes()`, `describe_node(["levels"])` |
| E204 | Gray vs Color, or a field passed as a parameter | `grayscale(x)`, `ramp(...)`; parameters are numbers |
| E205 | value out of range | use the range in the message |
| E207, E208 | `below` outside a layer; `mask_of`/`alpha_of` names no earlier layer | use `below` only in a layer; fix the name or order |
| E105 | a value named `below` or `use` | another name; names of nodes are free |
| E209 | no `material(...)` | end the recipe with one `material(base=..., layers=[...])` |
| W210 | a layer covers almost nothing, or a `1 - x` layer has almost no holes | the hint names the cause (empty mask factor, stroke under a texel, `level` vs the height below); meant small: `layer(..., small=True)` |
| W212 / W214 / W213 | a layer mostly overwritten / its colour covered wherever it shows ("on top 0.0 %") / too faint to see | lower the later mask or drop it; W214's hint names the cover (primer ring: the layer under gets the smaller holes); W213: raise mask, opacity or contrast |
| W220 / W252 | albedo pure black/white, or roughness stuck at 0/1 / one roughness and no fine relief: looks like plastic | narrow the range; let wear and grain change the roughness, add `fine_detail` |
| W230 | height came out flat | give the base or a layer a height and a height mode |
| W232 | height stuck at its top or bottom on most of the tile; a smoothstep/levels flattened it | widen the clamp, or shape with `levels(gamma=...)` / `curve` |
| W236 | a layer's surface has a height but no `height=` mode, so it only paints colour | `height_max(level=0, follow=0.03, fillet=0.05)`, `add(...)`, or `keep()` for a stain |
| W233 | `scale * p` (p = 1 with no surface height) puts a flat layer far above or below everything under it | `scale=0`; the hint gives the mode for flush pieces, filled seams and coats |
| W234 / W235 | `add`/`subtract` moves the height by thickness/depth times `p`, `p` well under 1 / filled joints as deep as wide (black lines) | stretch the surface height to about 1 (the hint gives the change) / raise the fill to the level the hint gives |
| W240 | metallic between 0.1 and 0.9 over large areas | metallic is 0 or 1; the hint names the layer: harden its mask (see "Dirt on bare metal") |
| W250 | albedo outside the plausible PBR range | hint names the layer on top; non-metal sRGB 30..240; bare metal above ~120; aged copper/bronze: oxide = non-metal layer |
| W251 | a multiply layer darkens to near black | the factor is linear: a light tint (`#e0d8cc`; the hint gives the hex you meant), or a normal blend at partial opacity |
| W270 | two generators with the same seed | give each its own `seed=` |
| W271 | a layer mask or `mix` weight can leave 0..1 (a sum like `gap * (0.3 + 1.3 * x)`) | the hint names the expression; scale it back or smoothstep after the sum |
| W280 | normals very steep | lower `relief` or the layer's thickness/depth; `patina sheet FILE --mode relief` shows it from a low angle with its true depth, steep places in orange |
| E301 | `relief` in an asset's material | heights are metres; leave `relief` out |
| E303 | a tile-only node in an asset (`mirror`, `repeat`, ...) | 3D noise or `triplanar(...)` |
| W310 | 2D noise or pattern in an asset's material | `fbm3d(prop.position, ...)`, `worley3d`, `triplanar` |
