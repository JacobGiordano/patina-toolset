# The patina recipe language

A recipe (`*.pat`) describes a tiling PBR material as a small program in Python syntax: numbers, lists,
loops, `if` and `def` as in Python, and fields, pictures of one value per pixel, that you calculate with
as if they were numbers. Python itself never runs it: Patina parses it with Python's `ast` module and
compiles it to a flat JSON node graph (the IR, printed by `patina compile`). What no ready-made node
does, you write yourself as a function for every pixel: [`@pixel`](#your-own-code-for-every-pixel-pixel).

```python
# grain.pat
seed = 42                                   # the recipe seed; every node's random stream mixes it in

base  = perlin(freq=8, seed=1)              # a node call makes a field
crisp = base.levels(0.35, 0.65)             # method chain: same as levels(base, 0.35, 0.65)
soft  = crisp.blur(sigma=0.004)             # keyword arguments keep edits local
```

```
patina check grain.pat                      # find every mistake in one pass
patina render grain.pat --output soft       # writes grain.soft.png next to the recipe
patina inspect grain.pat base crisp soft    # one PNG per name, plus min/max/mean/percentiles
patina stats grain.pat crisp --above 0.5    # the numbers only, no image (cheap)
```

To write a material that matches a photo or scan, measure the reference first and build to the
numbers: [authoring.md](authoring.md) walks through it and lists the nodes for wear (`scatter` with
stamps and a density, `scratches` in bundles, `smear`, `tile_random` on ids).
Natural patches that grow and merge (lichen, moss, verdigris, mould, spills, salt, peel, puddles) come
from `colonies`; with `density=` they grow on it, also on thin joints and small pits, and cover about the
share `amount` gives without density times the density's mean (`patina describe colonies` lists the
shares). `cover=0.4` instead sets the share of the density directly (40 % of the density's sum, also
on a thin mask). `form="rosette"` gives lobed crusts, `form="cushion"` a dome per colony, `porosity`
breaks the inside into grains that thin out towards the margin, `stretch` with `direction` draws the
patches out along an axis, and the `radial` output runs from 0 at a colony's centre to 1 at its edge.
A stain that spreads one way from an edge as a front (damp, salt) comes from `seep` (its `length_by` scales
the reach only: for a stain on part of the source, `seep(joints * damp, length_by=damp)`); runs (rain,
rust, resin, oil) from `trickle`: thin lines narrower than their source, tapering at both ends, wandering and
merging, each its own length (`out` and `halo` peak near 1). Runs leave a source's lower edge; a source
the flow runs along (a vertical seam) or sparse runs from joints need `trickle(..., start="along")`, which
starts runs anywhere along the source. `smear` drags whole marks at their own width
(dragged dirt, motion). `tiles(...).parity` alternates tiles (with an even count on each axis that repeats, or the
chessboard breaks at the repeat: W278), and
`ramp(..., interpolation="constant")` with `(position, colour)` pairs is a weighted discrete colour pick.

## What you can write

| Construct | Example | Notes |
|---|---|---|
| Assignment | `grunge = fbm(scale=3)` | Reassigning a name is allowed; the last value wins. |
| Tuple unpacking | `w, d, h = 0.6, 0.3, 0.28` | The right side must be a tuple or list of the same length. |
| Node call | `perlin(freq=8, seed=1)` | Positional arguments fill the inputs first, then the parameters in order. |
| Method chain | `x.levels(0.2, 0.8).blur(0.01)` | `x.name(...)` is `name(x, ...)`. Works for nodes and for your own `def`s. |
| Named output | `panels.height`, `pits.id` | For nodes with several outputs. A multi-output node used directly means its default output. |
| Vec2 components | `planks(...).uv.x`, `v.y` | `.x` and `.y` of a Vec2 field are Gray fields (the node `split_vec2`). `vec2(x, y)` builds a Vec2 from two Gray fields, for `warp(by=...)`. |
| Vec3 components | `prop.position.z`, `prop.normal_ws.z` | `.x`, `.y` and `.z` of a Vec3 field are Gray fields (the node `split_vec3`); in an asset, metres and world normal components. `vec3(x, y, z)` builds one. |
| Arithmetic | `0.28 + 0.15 * brushed`, `1 - mask`, `-x` | `+ - * /` on fields and numbers. Numbers alone are computed at compile time. Dividing a field by values nearer 0 than 1e-6 divides by 1e-6 (no infinities). |
| `min`, `max` | `max(a, b, 0.1)` | Two or more values. |
| `abs`, `pow`, `clamp` | `abs(x - 0.5)`, `x.pow(2)`, `pow(x, 0.7)`, `clamp(x, 0.2, 0.8)` | On fields and numbers, per channel; the result has the type of `x`. `pow` gives 0 for values at or below 0. |
| `fract`, `mod`, `sin` | `fract(t.uv.y * 4)`, `mod(x, 0.25)`, `0.5 + 0.5 * sin(r * 6.2832 * 3)` | Nodes on fields, per channel: the part after the decimal point, floor modulo (0 up to `by`, also for negative x), sine of radians. `floor(x)` is `x - fract(x)`, `cos(x)` is `sin(x + 1.5708)`. |
| Grid cells | `wall.cell(4, 9)`, `wall.pick(cells=[(4, 9), (0, 2)])`, `wall.pick(count=3, seed=2)` | On a `tiles`, `planks`, `hex` or `ashlar` result: a mask, 1 on the chosen cells (gap texels count with their cell), 0 elsewhere; the node `pick_cells` with the grid's size filled in. Cells are `(column, row)` from 0, see "Which cell is (column, row)" below. |
| Numbers, strings | `0.5`, `8`, `"ridged"` | `True` and `False` for on/off parameters. |
| Colours | `"#8f9296"`, `"#fff"` | sRGB hex. Patina converts to linear RGB at compile time. |
| Lists, tuples | `count=(2, 2)`, `layers=[...]` | For parameters that take several values. |
| Control points | `x.curve([(0, 0), (0.4, 0.7), (1, 1)])` | `(x, y)` pairs from 0 to 1, x increasing, 2 to 16 points. |
| Colour stops | `ramp(x, ["#3b1d10", "#b5651d"])`, `ramp(x, [(0, "#000000"), (0.8, "#ffffff")])` | Hex colours spread evenly, or `(position, colour)` pairs for every stop; 1 to 16 stops. |
| `def` | see below | Your own functions, also with loops and `if`. |
| Loops, `if` | `for x0, x1 in rows:`, `while n < 5:`, `if wide > 3:` | They run while the recipe is compiled, so what they test is a number, a text or a list, never a field. `range`, `len`, `zip`, `enumerate`, `sum`, `sorted`, `append`, `[f(v) for v in rows if v > 2]`, `f"box {x} {y}"` all work. |
| Comparisons | `mask = h > 0.5`, `(h > 0.2) and (h < 0.4)`, `not mask` | On fields: a mask, 1 where it is so. A soft edge is `h.smoothstep(0.45, 0.55)`. |
| One line `if` | `albedo = "#884422" if mask else "#556677"` | With a field as the condition it chooses per pixel. |
| Ids | `t.id == 3`, `t.id in [3, 5]`, `t.id % 3 == 0` | Masks of single pieces. A random number for each piece: `tile_random(t.id).value`. |
| `**`, `%`, `//`, `+=` | `h ** 2`, `x % 0.25` | On numbers and fields. |
| `import math`, `import random` | `math.sqrt(2)`, `random.uniform(0, 1)` | Allowed but not needed; `random` gives the same numbers in every run. |
| `@pixel` | [see below](#your-own-code-for-every-pixel-pixel) | A function that is worked out for every pixel. |
| Comments | `# anything` | A string on its own line is also a comment. |
| `use("wall.measured.pat")` | alone on its line, at the top level | Every name and `def` of that file (same folder, `.pat`) is available from here on: the tables `patina measure` writes, or `def`s you share between recipes. Unused names cost nothing. |

**Not there** (each gives an error with a suggestion): other imports, `lambda`, dictionaries, classes, `try`,
`print`, `*args`, names starting with `__`, and `eval`/`exec`/`open` and similar built-ins. Numbers that need
numpy or a picture come from a file of their own: `use("wall.measured.pat")`.

A field differs from pixel to pixel, so a statement `if` or `while` cannot test one: write `x = a if mask else b`,
or a [`@pixel`](#your-own-code-for-every-pixel-pixel) function, where `if` and loops see single pixels.

## Values and types

| Type | What it is |
|---|---|
| number | a constant; also any arithmetic on numbers only |
| `Gray` | one value per texel (masks, heights, roughness) |
| `Color` | linear RGB per texel |
| `Vec2`, `Vec3` | vectors per texel (slopes, normals) |
| `Id` | an integer per texel (tile or cell ids); 0 means none |
| `Surface` | a bundle of channels made by `surface(...)` |

Rules the checker enforces:

- A number where a field is expected becomes a constant field. A hex colour becomes a constant `Color`.
- `Gray` and `Color` mix in arithmetic: the gray value is used for all three channels and the result is
  `Color`. Anywhere else, `Color` where `Gray` is expected is an error (use `grayscale(x)`), and so is
  the reverse (use `ramp(x, [...])` or `mix("#...", "#...", x)`).
- Many nodes take **Gray or Color** (`patina describe` shows the input as `Gray or Color` and the output
  as `same type as x`): `levels`, `blur` and the tone nodes work on each colour channel the same way,
  and their result has the type of what went in. So `"#336699".levels(gamma=2).blur(0.01)` is a
  `Color`, and `perlin().blur(0.01)` stays `Gray`.
- `Id` fields do not do arithmetic; turn ids into values with `tile_random(x)` (it takes an `Id` or a
  `Gray`).
- Parameters take fixed values, never fields. To vary something per texel, combine fields.
- Integer parameters (frequencies, counts) need whole numbers, so patterns wrap: `freq=8`, not `8.5`.
- Constant masks must be between 0 and 1.
- Lengths (`sigma`, `radius`, `gap`, ...) are fractions of the tile width: `blur(sigma=0.01)` is 1 %
  of the tile.
- A variable or `def` cannot take the name of a node or a language word (E105: `erode = ...` would hide
  `erode()`). The full list is at the end of [nodes.md](nodes.md#names-a-recipe-cannot-assign).

`patina nodes` lists every node with its signature; `patina describe NAME` shows its parameters,
ranges, defaults, inputs and outputs.

### Units and conventions

| What | Unit or rule |
|---|---|
| Lengths: `sigma`, `radius`, `width`, `gap`, `bevel`, `size`, `length`, `amount` of a warp | fractions of the tile width (`blur(sigma=0.01)` = 1 % of the tile; at 512 px that is 5.1 texels) |
| `worley` outputs `f1`, `f2`, `edge`, `border` | about cell widths: a distance `d` at `scale=s` is `d / s` tile widths. `border.smoothstep(0, 0.06)` at `scale=6` is a gap of 0.01 of the tile, and a `blur(0.014)` after it closes that gap; keep a blur under about a third of the gap; with `stretch`, `border` stays in widths across while `f1`/`edge` stretch with the cells |
| Height-mode numbers: `level`, `scale`, `thickness`, `depth`, `range`, `softness` | raw stack height units (see Height modes); `material(relief=)` turns them into tile widths |
| Thin strokes | a `scratches(width=)` or `scatter(size=)` under one texel (`width < 1 / size`) renders faint, so a threshold removes it; `fractures(width=)` under two texels is drawn 2 texels wide with its peak lowered to about (width in texels) / 2; W210 and `patina stats` (`notes`) name it, with the size from which it is full strength |
| `tiles(...).uv` in the gap | `uv` covers the whole cell, gap included: in the gap it keeps running towards 0 or 1 (no jump, no clamp); the tile face spans about `gap / 2 * count` to `1 - gap / 2 * count` on each axis (`planks`, `bricks` alike) |
| `cavity(radius=)` against the feature | `radius` is a blur sigma: about a quarter of a dent's or cell's radius marks only creases and the deepest part; about its radius or more darkens whole dents (discs) |
| Real sizes | `material(..., tile_size=2.0)`: the tile is 2 m across. Readouts then give the texel size and the relief depth in millimetres, and thin-stroke hints the stroke width in mm; no value changes (in the IR only when given). `patina units --tile 2 5mm 3cm` (or `patina units FILE 5mm`) converts, see the table below |
| Image axes | row 0 is the top: +x right, +y down. `offset(shift=(0.1, 0.2))` moves content right and down; `smear(angle=90)` and `scratches(angle=90)` run down; normals are DirectX (+Y down) |
| `waves` phase | with `t = kx * x + ky * y + phase` in cycles (x, y tile fractions): `sine`/`triangle` are 1 at `t = 1/8` and 0 at `t = 5/8`; `saw` rises from 0 at `t = 7/8`; `square` is 1 from `t = 7/8` to `3/8`. A positive `phase` moves the waves back along `freq` (left for `(k, 0)`, up for `(0, k)`). `phase=0.125` puts a sine peak on the tile border, so waves at `k` and `2k` both peak at `x = 0` with `phase=0.125` |
| `gradient(mode="linear")` phase | same `t`: 0.5 at `t = 0`, 1 at `t = 1/4`, 0 at `t = 3/4`; `phase=0.25` puts the peak on the border |
| Frequency caps | `fbm(freq)` 1 to 256 (finer detail comes from `octaves`), `perlin(freq)` 256, `value_noise(freq)` 512, `worley(scale)` 1024, `waves(freq)` -64 to 64, `tiles`/`planks(count)` 64. `patina describe` shows every range; E205 names it |
| Where `tiles` cells sit | by default (`align="center"`) cell borders are half a cell in from the image edge: at x = (i + 0.5) / count[0], y = (j + 0.5) / count[1]. Cell id 1 has its top-left corner (uv (0, 0)) at x = 0.5 / count[0], y = -0.5 / count[1] (it straddles the top edge). So `tiles(count=(2, 1)).uv` has u = 0 at x = 0.25 and v = 0 at y = 0.5. `align="edge"` (tiles, bricks) puts the borders on the image edge: uv (0, 0) = the image's top-left corner, id 1 = the top-left cell; both tile. A `row_offset` r then moves even rows by -r/2 cells, odd rows by +r/2; `row_jitter` j adds a random j x (h - 0.5) cells per row on top (any alignment). `column_offset` c (tiles only, not with `row_offset`) staggers columns instead: even columns move up by c/2 cells, odd ones down (`row_jitter` then shifts columns); id and uv keep their meaning. `planks` rows sit like the default `tiles` rows (borders at y = (j + 0.5) / count[1]); `planks(direction="y")` is the same layout turned upright (boards down the tile, columns at x = (i + 0.5) / count[0]); `ashlar` courses start at the top edge |
| Which cell is (column, row) | ids are `1 + row x count[0] + column`, columns and rows counted from 0. Row 0 is the top row: with `align="edge"` it starts at the image's top edge, with the default alignment it straddles it (its top half wraps to the bottom). Column 0 starts at the left edge with `align="edge"`, and half a cell in from it with the default alignment (the last column then straddles the left edge). "Even rows" are 0, 2, 4, ...: a `row_offset` r moves them by -r/2 cells and the odd rows by +r/2. `planks`: column = board k of row j (board ends move per row); `planks(direction="y")` and `tiles(column_offset=)`: still `(column, row)`, row = the board or tile counted down the column. `ashlar`: rows are courses from the top edge. `t.cell(c, r)` and `t.pick(...)` check the cell is inside the grid (E205) |
| Up-facing and down-facing parts of a height | `offset(shift=(0, -d))` reads the texel d below (content moves up), so `(h.offset(shift=(0, -d)) - h).levels(0, k)` is 1 where the height rises going down the picture: faces that look up (snow and dust on ledges, cookbook "snow on ledges"). `shift=(0, d)` gives the undersides (soot, drip lines). `d` of a few texels follows the fine relief; a larger `d` (0.01-0.02) follows whole blocks. `hole * (1 - hole.offset(shift=(0, -d)))` is the bottom edge of a mask (where water spills over) |
| Top-to-bottom ramp | `pos = tiles(count=(1, 1), gap=0, bevel=0, align="edge").uv.y`: 0 at the top row, 1 at the bottom, rising evenly (`uv.x` likewise left to right). It jumps from 1 to 0 at the bottom edge, so in a tiling material use it for things that end before the edge, or make the recipe a strip (`material(tile="x")`). `gradient` cannot do this: it only rises and falls (a triangle or a sine) |
| `tiles(count=(1, N))` | with the default alignment still one end joint per row: the tile meets its own copy mid-tile. Rows without end joints: `t = tiles(count=(1, N))`, then `max(t.height, t.height.offset(shift=(0.5, 0)))` and `min(t.edge, t.edge.offset(shift=(0.5, 0)))`; `t.id` is already one id per row. `planks(count=(1, N))` likewise; boards without end joints are `planks(count=(1, N), joints=False)` |
| Same seed, same placement | `scatter`: stamp k's position and its size, angle and value draws depend only on the recipe seed, `seed`, `count` and `evenness`. Two scatters with those equal put the same stamps at the same spots with the same ids, whatever shape, size, profile, value range or stamp image (a vein stamp over a leaf stamp lines up); with the same `density` they keep the same stamps. Tested in `tests/test_a5_tooling.py` |

### Real sizes to recipe numbers

On a tile `T` metres across, a feature `L` metres long is `L / T` of the tile. Worked for a 2 m tile
(`patina units --tile 2 ...` prints the same for any size):

| Feature | Recipe number | Texels at 512 / 2048 |
|---|---|---|
| a 3 mm crack or joint | `width=0.0015` (`fractures`, `scratches`, `gap`) | 0.8 / 3.1: under 2 texels at 512, so `fractures` is dimmed there |
| a 5 mm pebble (across) | `scatter(size=0.00125)` (`size` is a radius: half of `L / T`) | 1.3 / 5.1 across |
| 2 cm gravel | `scatter(size=0.005)` | 5.1 / 20 across |
| ripples every 10 cm | `waves(freq=(20, 0))` (`T / L`, a whole number) | |
| 30 cm boards | `tiles(count=(1, 7))` (`2 / 0.3` rounded) | |
| a 1 cm soft edge | `blur(0.005)`, `smoothstep` band on a distance of 0.005 | 2.6 / 10 |

Frequencies have caps (fbm 256, perlin 256, ...): finer detail than `T / 64` comes from `octaves`.

## Seeds

`seed = N` at the top level sets the recipe seed (a whole number from 0 to 4294967295, default 0). Each
node with a `seed` parameter has its own stream on top of it: change `seed=` on one node to vary only
that node; change the recipe `seed` to vary everything.

Two calls with the same arguments make the same pattern: `perlin(freq=8)` written twice is one noise,
not two, because both use the same `seed` (default 0). Give each its own `seed=` when you want different
noise (patina warns with W270 otherwise), or name it once and reuse the name when you want the same one.

## Your own functions: `def`

```python
def crisp(x, lo=0.35, hi=0.65):
    "Narrow the value range of x."
    width = hi - lo
    return x.levels(lo, lo + width)

a = crisp(perlin())
b = perlin(freq=16).crisp(lo=0.2)     # method chains work on defs too
```

- A `def` expands inline where it is called; nothing is shared between calls.
- The body holds anything a recipe can hold: assignments, loops, `if`, several `return`s. No nested `def`, no `*args`.
- Parameters may have defaults. Call with positional or keyword arguments.
- A `def` can use top-level names assigned before the call. It cannot call itself.
- `None` as a default means "not given"; passed to an optional input it leaves the input unconnected.

## Your own code for every pixel: `@pixel`

Ready-made nodes come first: they are quick to write and hold a lot of detail. Where none gives the shape you
want (measured pieces, fittings, unusual joints, paint edges), write a function that says what is at the place
`x, y`. It is translated into a shader and runs on the graphics card. Its results are fields like those of any
node, so `fine_detail`, `weather`, `palette` and layers work on top.

```python
slabs = [(0, 20, 31, 64, 118), (31, 20, 66, 64, 96)]     # measured pieces, in the pixels of the original: x0 y0 x1 y1 brightness

@pixel(units=128, out="height id edge tone")             # x and y run from 0 to 128; one name for each returned value
def floor_slabs(x, y):
    edge, me = -9, 0
    for i, (x0, y0, x1, y1, b) in enumerate(slabs):
        side = min(x - x0, x1 - x, y - y0, y1 - y)       # distance to the border, above 0 inside
        side += 0.2 * fbm(x, y, 1, 1, i)                 # a straight edge with fine grit; slow noise here would make it wavy
        side -= 2 * smoothstep(fbm(x, y, 6, 6, 20 + i, 6), 0.2, 0.7)      # single pieces broken out, each slab its own
        if side > edge:
            edge, me = side, i
    if edge < 0:                                         # the joint
        return -1 + 0.3 * fbm(x, y, 2, 2, 90), 0, edge, 0.05
    tilt = (rnd(me, 1, 5) - 0.5) * 0.02 * (x - slabs[me][0])
    return tilt + 0.4 * scoop(x, y, 9, 6, me), me + 1, edge, (slabs[me][4] / 255) ** 2.2

s = floor_slabs()                                        # s.height, s.id, s.edge, s.tone
d = fine_detail(id=s.id, size=0.02)
material(relief=1 / 128, base=surface(albedo=s.tone * (0.5 + d.tone), roughness=0.85, height=s.height + 0.05 * d.height))
```

**The place.** `x` runs to the right, `y` down, both from 0 to `units` (1 when not given). `texel` is the size of a
pixel, `units` the width, `tall` the height of the picture.

**Results.** One to eight, named by `out="..."` in the order they are returned; without `out=` the returned names or the
keys of a returned dictionary count. `id` (or `.._id`) is an id, 0 = no piece; `color` (or `.._color`) is given as
`(red, green, blue)`, 0 to 255 as in a picture; `uv` as `(across, down)`; everything else is a number (three numbers
under any other name are a colour too).

**What it can use.** Numbers, colours and lists of them from the recipe, and its fields at this pixel: `h`, `w.grime`,
`t.uv.x`, `colour` (0 to 255). More arguments after `x, y` are handed in at the call: `floor_slabs(m=w.grime)`.

**Colours, places, rows in one name.** `col = (90, 80, 70)`, `col = "#5a5046"` and `col = rows[i]` hold several numbers. `+ - * /`,
`mix`, `clamp`, `min`, `max`, `smoothstep` and the like go through them number by number, one number goes with all of them:
`col = mix(col * (0.8 + 0.3 * tone), "#6b3a20", rust)`. Take one with `col[0]` or `col.r`, all with `r, g, b = col`; `length(p - q)` is the
distance of two places, `sum(col)`, `max(col)` go over all numbers.

**Lists.** `for x0, y0, r in bolts`, `for i, (x0, y0, r) in enumerate(bolts)`, `for q in bolts` with `q[0]`, `bolts[i][2]`, `len(bolts)`, `zip(a, b)`, and a list
written in place, `for t in (0.2, 0.5, x / 3)`. A list for each piece may have any length: `knots = [[(3, 40), (5, 90)], [], [(2, 12)]]`, then
`for kx, ky in knots[me]`. Rows may hold colours and places: `for x0, y0, col in rows` with rows like `(0, 12, "#8a7f70")`,
`for (x0, y0), (x1, y1) in segments`.

**A field somewhere else.** `h(x, y - 3)` is the field `h` three units further up, `r, g, b = colour(x + 2, y)` a colour.
That is how something runs down from chips and bolts, casts dirt or gets pushed about:

```python
rust = colonies(density=0.3, size=0.02).mask

@pixel(units=128)
def runs(x, y):
    wet = 0
    for i in range(24):                                  # what is further up, fading with the distance
        far = 0.8 * i
        wet = max(wet, rust(x + 0.6 * noise(x, y - far, 2, 9, 1), y - far) * (1 - far / 19.2))
    return wet * smoothstep(noise(x, 0, 0.7, 9, 2), -0.2, 0.4)
```

| Function | Gives |
|---|---|
| `noise(x, y, sx, sy, seed)` | -1 to 1, features about `sx` wide and `sy` tall, in units |
| `fbm(x, y, sx, sy, seed, octaves=5, gain=0.5)` | the same in several sizes, each half as large; more `gain`: rougher |
| `rnd(i, j, seed)` | a random number 0 to 1 for whole numbers `i, j`: a piece, a cell |
| `scoop(x, y, sx, sy, seed, tilt=2, bowl=0.6)` | broken rock: hollows that meet in sharp ridges, about 0 to 1 |
| `cells(x, y, size, seed)` | `d, who`: the distance to the **border** of an irregular cell (0 on the border, largest in its middle), and a random number of the cell |
| `box(px, py, w, h, corner=0)` | the distance to the edge of a box around 0, 0 with these half sizes, below 0 inside, above 0 outside |
| `line(x, y, x0, y0, x1, y1)` | `d, t`: the distance to a line, and how far along it (0 to 1) |
| `min max abs floor ceil round sqrt sin cos tan atan2 exp log pow hypot sign` | as in Python; `clamp(x, lo, hi)`, `mix(a, b, t)`, `smoothstep(x, from, to)` |

- `noise`, `fbm`, `scoop` and `cells` repeat with the picture in both directions and leave out what is finer than a
  pixel. To stretch, tilt or push them, change the `x` and `y` you hand in: `fbm(x + 0.5 * y, y, 3, 1, 2)`.
- A piece that crosses the border: measure from its middle the short way round, `px = x - mid`,
  `px -= 128 * round(px / 128)`.
- `@helper` above a `def` makes a function that `@pixel` functions call. It takes numbers, colours, places, lists of the
  recipe and fields (`f(x + 1, y)` inside it), and returns numbers and colours: `col, h = paint(x, y, col, bolts)`.
- Loops run up to 4096 rounds each, for every pixel: a few hundred pieces are quick, thousands are slow. First find
  the row, then look at the pieces of that row.
- Noise in the function changes with the recipe's seed; `floor_slabs(seed=3)` gives another pattern.
- Heights may be in units of the picture: then `relief = 1 / units`.

## Limits

A recipe is refused with E217 (never compiled slowly) when it is over one of these:

- more than 128 KiB of text;
- more than 10 000 nodes, or more than 10 000 `def` calls, once every `def` is expanded. A `def` that
  calls another `def` twice doubles at each level, so ten such levels are already 1024 copies; save a
  shared result in a name instead of calling the `def` again;
- an expression nested too deeply to parse (E100; split it into several lines).

Whole numbers must stay within plus or minus 2^53 (9007199254740992, E205); a constant expression whose
result grows past that is computed as a float, and past the float range it is E210.

## Materials

A recipe ends with one `material(...)`. It starts from a base surface and puts layers on top, one
after the other. The full example is
[`tests/data/painted_metal.pat`](../tests/data/painted_metal.pat): painted steel panels with worn edges,
rust that spreads from the chips, a carved wave pattern and dirt in the cavities.

```python
steel = surface(albedo="#8f9296", metallic=1.0, roughness=0.3, height=panels.height)
paint = surface(albedo="#2f5d3a", roughness=0.42, height=0.9)
worn  = edge_wear(below.height)            # a def; below is the stack under the layer
material(
    relief = 0.012,
    base   = steel,
    layers = [
        layer("paint", paint, mask=1 - worn, height=add(thickness=0.08)),
        layer("rust", rust, mask=(1 - mask_of("paint")).blur(0.008), height=subtract(depth=0.2)),
    ],
)
```

### Surfaces

`surface(...)` bundles channels: `albedo`, `roughness`, `metallic`, `height`, `emissive` and `opacity`.

- A layer changes only the channels its surface sets. `surface(height=waves(...))` changes only the
  height.
- `paint.roughness` reads a channel back.
- The base fills in what it leaves out: height 0, albedo mid grey (linear 0.5), roughness 0.5,
  metallic 0, emissive 0, opacity 1.

### Layers

`layer(name, surface, mask=1, height=keep(), opacity=1, blend_albedo="normal", small=False)` is one entry of
`material(layers=[...])`.

- **Names.** Each layer needs a name of its own, not empty and without `.` or `:` (output names
  like `layer:rust.mask` are built from it; E204 otherwise).
- **Mask.** The mask is clamped to 0..1 and multiplied by `opacity`. That gives `m`.
- **Coverage.** The coverage `alpha` is where the layer shows. It equals `m`, except in the modes
  that compare heights.
- **Channels.** Every channel the surface sets moves towards the layer's value by `alpha`:
  `new = old + alpha * (layer - old)`. Albedo is blended in linear RGB.
- **`blend_albedo`.** `"normal"` (the default) is the blend above. `"multiply"` darkens or tints
  what is under the layer instead of covering it: the layer's albedo is multiplied with the albedo
  below, `new = old + alpha * (old * layer - old)`. Use it for stains, dirt, water marks and tints;
  a white layer albedo leaves the colour unchanged. It changes only albedo; the layer's other
  channels blend normally.
- **Multiply factors are linear.** A hex colour is sRGB, converted to linear, so as a factor it is much
  darker than it reads: `#808080` multiplies by 0.22, `#5a5a5a` by 0.10, `#4a4643` by 0.06 (near black).
  Light tints are the usual values:

  | Tint | Factor (linear luminance) | For |
  |---|---|---|
  | `#e7e7e7` | 0.80 | a faint film, damp sheen |
  | `#e0d8cc` | 0.70 | damp, a dirt film over metal (keeps bare metal metal-bright) |
  | `#cbc4b8` | 0.56 | water stains, grime in creases |
  | `#b0a89f` | 0.39 | a strong stain |

  W251 warns when a multiply layer darkens what is under it to less than a fifth on more than 2 % of the
  tile; its hint gives the linear factor and the hex that multiplies by the number your hex reads as.

  ```python
  stain = surface(albedo="#cbc4b8", roughness=0.7)
  layer("stain", stain, mask=fbm(freq=4).levels(0.55, 0.8), blend_albedo="multiply")
  ```
- **Multiply or normal blend.** Multiply keeps the grain and hue under it and only darkens.
  - A stain that darkens (water on wood, damp, a dirt film): multiply with a light tint (above), or a
    normal blend of the stain colour at partial opacity (`opacity=0.3` to `0.6`, or a mask under 1),
    which darkens and still lets the grain show.
  - A colour going grey (damp on green paint, sun-bleached paint): a normal blend of grey at partial
    opacity. Multiply cannot remove a hue: a grey factor on green paint gives a darker green.
  - A deposit that hides the surface (soot, thick dirt, paint): a normal blend at full strength.
- **`small=True`.** The layer is meant to cover little: nails, hairline cracks, a few rust spots. W210
  is then reported only when it covers nothing at all (less than one texel's worth), or when it covers
  under 0.5 % and a stroke in its mask is too thin for the render size (it still says so). It changes
  nothing in the result; in the IR it appears only when `True`.

### Height modes

`height=` takes one of seven modes. `H` is the height under the layer, and `p` is the layer
surface's own height (1 if it sets none).

| Mode | What it does | New height |
|---|---|---|
| `add(thickness=1)` | deposits material: paint, dust, moss | `H + m * thickness * p` |
| `subtract(depth=1)` | carves into whatever is there: rust pits, scratches, grooves | `H - m * depth * p` |
| `height_max(level=0, scale=1, softness=0, follow=0, fillet=0, covers=0, ragged=0)` | two surfaces, the higher one shows: only where its own height `Hc = level + scale * p` is above `H`. Mortar, sand between cobbles, water, mud, snow | `H + alpha * (Hc - H)` |
| `height_min(level=0, scale=1, softness=0, covers=0, ragged=0)` | the mirror image: stamps or presses a shape in | `H + alpha * (Hc - H)` |
| `height_blend(level=0, scale=1, range=1, softness=0.1, follow=0, covers=0, ragged=0)` | the mask becomes an edge that follows the heights | `H + alpha * (Hc - H)` |
| `replace(level=0, scale=1, follow=0)` | blends to its own height `Hc = level + scale * p`; with no surface height `p` is 1, so `replace(level=0.5)` is 1.5: use `scale=0` for a flat `level` | `H + m * (Hc - H)` |
| `keep()` (default) | no height change | `H` |

- **Material that lies on a surface** (mortar, mud, snow, moss, thick paint) is a surface of its own, with its own
  height, joined by `height_max`. **Do not mask it to where it belongs**: the heights decide that, and raising or
  lowering `level` covers more or less, as a layer's height slider does in Quixel Mixer. A mask painted in instead
  looks like spatter, and pieces that lie deeper stay bare. Put unevenness into the layer's own height.
  ```python
  mortar = surface(albedo="#857d72", roughness=0.9, height=0.25 * fbm(freq=9, octaves=6, seed=8) - 0.12)
  layer("mortar", mortar, height=height_max(level=-0.02, follow=0.035, fillet=0.1))
  ```
- **`covers`** (0 to 1; `height_max`, `height_min`, `height_blend`): the share of the picture the layer hides. The level is
  worked out from the real heights, so nothing has to be guessed or looked up: `height=height_max(covers=0.3)` lets soil
  fill the gaps until 30 % is hidden. `level` then adds to it. The share is counted without the mask.
- **`ragged`** (0 to 4): noise of several sizes at the border, as strong as the surface below is uneven. `covers` takes 0.3
  by itself; `ragged=0` for water, which is flat (`covers=0.2, scale=0, ragged=0`).
- **Maps instead of numbers:** `level`, `scale`, `thickness` and `depth` take a Gray field too. The layer then lies thicker
  here and thinner there: a noise, `1 - path`, or brush strokes, `layout(parts="line 10 80 90 60 w=8", units=100).mask.blur(0.03)`.
  With `covers` the map says where and `covers` how much.
- **`follow`** (0 to 0.12, a radius as a fraction of the tile width; 0 = off): `level` no longer is a fixed height but
  counts from the surface below, softened over that radius and held up by its high spots, so that narrow gaps do not
  pull it down: `Hc = level + scale * p + soft(H)`. `level=0` lies level with the pieces around it, `0.05` lies 0.05
  on top, `-0.05` a little back. Pieces that sit deeper than their neighbours get covered, proud ones stand clear.
  Take a radius of about a third to a half of a piece (brick, cobble); larger follows only the broad shapes.
- **`fillet`** (height units, 0 = off; `height_max` only): the layer banks up where it meets something higher, as mortar,
  mud and snow do, and is thin at its edge instead of ending in a hard line. Within `fillet` of the contact
  the new height is a smooth maximum, and the layer shows as far as it is thick: fully from `softness` on (with
  `softness=0`: an eighth of the fillet), so thin skins let the piece show through.
- **A layer whose surface has a height but that names no mode** uses `keep()`: that height is ignored (W236).
- **Naming a mode.** A height mode is a value: `flush = replace(level=0.51, scale=0)`, then
  `height=flush` in several layers (same IR as writing it out). It is not a field: arithmetic on it is
  E204, passing it where a field goes is E214.
- **Flush pieces** (inlays, terrazzo chips, a patch level with the surface): `keep()` (no height change),
  or `replace(level=H, scale=0)` with `H` the height under the layer (`patina stats FILE
  layer:NAME.height`); a slight lip: `add(thickness=0.01)`.
- **Filled seams** (deck caulk, grout, sand in joints): `height_max(level=L, scale=0)` with `L` a little
  under the faces around the seams: it fills every gap up to `L` and does not show where the surface is
  higher (cookbook "Planks with filled seams").
- **A thick coat broken through** (plaster or render over brick or block): `replace(level=L, scale=0)`,
  or `scale=1` with the coat's own small texture as its surface height, with `L` above the brick: the
  coat is flat whatever the joints under it do, and its broken edge is a real step down. `add` would
  print the joints through the coat (cookbook "Plaster fallen off brick").
- **W233** warns when the `scale * p` term (with `p` = 1 when the surface sets no height, or a surface
  height added to a level that already says the same) puts a flat layer far above or below everything
  under it, while the level alone would not. A flat level written with `scale=0` is never reported.
- **Ranges.** `thickness`, `depth`, `range` and `softness` are 0 to 100; `level` and `scale` are
  -100 to 100 (E205 at `check` time).
- **`softness`** is in height units. With softness 0 the edge is hard; where the two heights are
  equal (to a few float steps) the layer shows at half strength.
- **`height_blend`, by mask value.**
  - At mask 0.5 the comparison is pure height.
  - Towards 1 the layer wins even where it is up to `range` lower.
  - Towards 0 it loses even where it is up to `range` higher.
  - Mask 0 and mask 1 are exact.
  - `opacity` scales the result; it does not shift the comparison.
- **Units.** Heights are in "height units". `relief` sets how tall one unit is, as a fraction of the
  tile width (0.012 = 1.2 %).
  `level`, `scale`, `thickness`, `depth`, `range` and `softness` are all in these raw units: the
  numbers of the surface heights fed in (`tiles.height`, `fbm` and most patterns give 0..1), plus what
  the layers below added or carved. They are not the final 0..1 height map (that is stretched to the
  material's own range afterwards) and not fractions of the tile. To pick a `level`, read the height
  under the layer: the sheet readout prints the final raw range, and `patina stats FILE base.height
  layer:NAME.height` gives it before and after each layer without rendering an image.
- **`patina describe`** shows each mode (`describe height_max`, `describe add`; `add` is also the
  math node, so both entries are shown) and `mask_of` / `alpha_of`, with an example.

### Reading the stack

- **`below`.** `below.height` is the stack under the current layer. So are `.albedo`, `.roughness`,
  `.metallic`, `.emissive` and `.opacity`.
  - `.normal`, `.curvature` and `.ao` are computed from that height.
  - A value that reads `below` can be assigned at the top level (like `worn` above). It is then
    computed separately for each layer that uses it, and named `worn@paint`, `worn@rust`, ... in the
    IR's `names`: `patina stats FILE worn` and `inspect` show each, `worn@paint` picks one.
  - Reading `below` anywhere else is E207.
- **Earlier layers.** `mask_of("paint")` is an earlier layer's `m`. `alpha_of("paint")` is its final
  coverage.
  - They work only inside a later layer, and only for an earlier one (E208 otherwise).
  - Rust that spreads from paint chips is `(1 - mask_of("paint")).blur(...)`.

### The material

`material(base, layers=[], relief=0.01, wrap=True, ao_radius=0.05, height_range=None, tile_size=None, tile="xy")` appears once
per recipe, as a statement of its own. `tile_size` (metres, 0.001 to 1000, or `(across, down)` for a texture
mapped to a non-square area, see "Strips") only feeds readouts in millimetres (see "Real sizes"); it is in the
IR only when given. `tile="x"` makes a strip (see "Strips" below), `tile="none"` an atlas (see "Atlases"). It produces
these channels:

| Channel | Content |
|---|---|
| `albedo`, `emissive` | linear colour |
| `roughness`, `metallic`, `opacity` | as blended |
| `height` | the final height stretched to 0..1. The original range and the physical depth (`(hi - lo) * relief`) are kept for displacement. |
| `normal` | the tangent-space normal computed from the final height, DirectX convention (green points down the image). Normals are never blended. |
| `ao` | ambient occlusion from the final height, looking `ao_radius` (a fraction of the tile) around |

`wrap=False` belongs to asset recipes (E302 in a `.pat`); for a picture that sits on an existing mesh use `tile="none"` (see "Atlases").

#### Strips: `tile="x"` (walls from floor to ceiling, trims)

A material tied to an edge (rising damp from the floor, streaks from the top of a wall, rust along the
bottom of a sheet) cannot repeat down: its bottom meets its own clean top. `material(..., tile="x")` makes a
**strip** that repeats across but not down, the way a wall texture is mapped once from floor to ceiling (or a
trim sheet row):

- Every filter clamps at the top and bottom edge instead of wrapping: `blur`, `warp`, `smear`, `seep`, `trickle`,
  `slope_blur`, `directional_blur`, `dilate`/`erode`, `distance`, `bevel`, `curvature`, `cavity`, `edge_detect`,
  `sharpen`, and the material's normals and AO. A stain at the bottom stays at the bottom, and there is no
  normal line or AO band where the bottom row would meet the top row. Across (x) everything still wraps.
- Generators (`fbm`, `worley`, `tiles`, `colonies`, `fractures`, ...) stay periodic, so the pattern
  simply continues past the edge, as a real wall does past the ceiling.
- `scatter`, `plants` and `rocks` do the same, but what reaches in over the top or bottom edge obeys the `density` at
  that edge: gravel that fills the strip has no bare rim, and grass that ends half way down does not show up at the bottom.
- `offset` and `repeat` still wrap on both axes (they re-index a pattern; nothing spreads).
- The edge sources: `pos = tiles(count=(1, 1), gap=0, bevel=0, align="edge").uv.y` is 0 at the top and 1 at
  the bottom; `pos.smoothstep(0.9, 0.97)` is a band along the floor, `(1 - pos).smoothstep(0.95, 0.99)` along
  the top.
- The sheet's tiled view shows two copies side by side (no repeat down) and the readout says `strip`; the
  export record (`export.json` `material.tile`) says `"x"`. Map the strip's height to the wall's height
  (UV v 0..1 from top to floor) and repeat it along the wall.
- In the IR: `"tile": "x"` at the top of the document and in the material's params (only when `"x"`).
  Not for asset materials (atlas materials never wrap anyway).
- A strip taller (or wider) than the tile is wide: `tile_size=(2.0, 2.5)` says the square texture is mapped
  to 2 m across and 2.5 m down. The texture stays square (every output is N x N): it is stretched 1.25x down
  where it is mapped, and patina does not undo that. The material's normals and AO follow the real shape: the
  same groove is as steep and as dark across as down. The readouts give the texel size across and down
  (`texel_mm`, `texel_mm_down`), and `patina units` each length as a fraction of the width and of the height. Lengths down (run lengths, band heights, `pos.smoothstep` edges) are fractions of the height:
  a 50 cm damp band on a 2.5 m wall is `0.2`, not `0.25`. Counts down come from the height too (`tiles(count=(8,
  25))` for 25 cm x 10 cm bricks on 2 m x 2.5 m). Round marks and isotropic noise come out 1.25x taller;
  for a ratio near 1 that is usually fine, for a long strip (2 m x 6 m) render a squarer piece and repeat it.

Cookbook: "rising damp on a wall strip", "streaks from the top edge".

`height_range=(lo, hi)` fixes the height's stretch to 0..1 in raw height units instead of using the
height's own minimum and maximum: `lo` becomes 0, `hi` becomes 1, and anything outside is clipped
(W231). Use it to keep several materials on one displacement scale; the exported Remix
`displace_in` is then `(hi - lo) * relief` (docs/export.md).

#### Atlases: `tile="none"` (a picture that sits on an existing mesh)

`material(..., tile="none")` is for a texture whose places are fixed by a mesh that already exists: a girder with
cut-outs, a panel, a trim sheet, a prop's atlas, any remake of an existing picture. All four borders clamp the way
the top and bottom of a strip do: no filter, normal or AO reads from the opposite edge.

- Lay the parts with `layout(units=256, parts="""...""")`, in the pixels of the original (`units` = its width); its
  `wrap="none"` (the default) cuts off what sticks out. `surface(opacity=g.mask)` makes the cut-outs.
- Generators stay periodic, as in a strip; stamps of `scatter`, `plants` and `rocks` that reach in over a border obey the
  `density` there.
- The sheet shows one copy instead of the tiled view, and the readout says `atlas`.
- An `.asset` recipe does not need it: its materials follow the mesh's own islands.

### Checking a material

```
patina render painted_metal.pat --all
patina render painted_metal.pat --output layer:rust.alpha
```

- `render --all` writes every channel. It also prints the height range and, for every layer, how
  much of the tile it covers, how much it is on top (nothing later covers it; the base's and the
  layers' shares add up to 100 %) and how much stays visible (not overwritten in the channels it sets).
- Warnings:
  - W210: a layer covers almost nothing. The hint names the likely cause, measured with one extra
    evaluation of the values involved: a mask factor that is 0 (a product `a * b` is split into its
    factors; a `threshold`, `smoothstep` or `levels` whose input never reaches its edge is named with
    the numbers), a `scratches` or `scatter` stroke under one texel at this size (it renders faint and a
    threshold removes it), or for `height_max`/`height_min`/`height_blend` the height below under the
    mask against the layer's own height, with a `level` that would show it (as `scale=0` and a level
    when the surface sets no height), or that the height is not the cause when the layer already wins the
    comparison on most of its mask. Layers marked
    `small=True` get W210 only when they cover nothing at all, and a layer whose mask is multiplied by a 0 of the recipe (`mask=m * lichen` with
    `lichen = 0`) is turned off and gets none. A layer whose mask is `1 - x` (or
    `invert(x)`) gets W210 when its holes `x` cover almost nothing (paint over `1 - chips` with the chips
    nearly empty); the hint then explains `x`.
  - W212: a layer is hidden by the layers above it. A later layer counts as hiding it only where
    that one layer writes every channel this layer writes (`add` and `subtract` never hide height).
    Two later layers that each cover part of the channels (one albedo, the other roughness) are not
    combined, so a layer hidden that way still counts as visible and gets no W212.
  - W214: a layer's colour is on top almost nowhere because a later layer covers it wherever it shows
    (its `add` height may still show, so W212 is quiet): a primer under paint with the larger holes. The
    readout's "on top 0.0 %" is the same fact; the message names the layer that covers it.
  - W230: the height came out flat.
  - W232: the height sits within 2 % of its top (or bottom) on most of the tile because a `smoothstep`,
    `levels`, `clamp` or `curve` on a surface height flattened relief its input had.
  - W233: a layer's `scale * p` term puts it far from everything under it (see Height modes).
  - W234: an `add`/`subtract` layer's surface height `p` stays well under 1 under its mask, so its thickness
    or depth (times `p`) moves the height far less than written; the message gives the real change (mm with
    `tile_size`).
  - W251: a multiply layer darkens what is under it to near black (see `blend_albedo`).
  - W273: a threshold in a layer mask is crossed by the noise added to its input alone, away from
    the main term (`(holes.blur(0.01) + 0.45 * (noise - 0.5)).smoothstep(0.1, 0.12)` makes spots
    all over the tile): keep the noise under the edge there, or gate the sum near the main term.
  - W235: filled joints (grout, mortar) of `tiles` at least about as deep as they are wide at the
    `tile_size` (they read as black lines); the message gives depth and width in mm, the hint a fill level.
  - W240 / W250 for dirt on bare metal: keep a multiply film light (factor 0.7 or more) and put thick
    dirt in its own `metallic=0` layer with a hard mask; the guide has the worked example.
- **One step at a time.** `--output`, `inspect` and `stats` also take these names:
  - `layer:<name>.mask` and `layer:<name>.alpha`;
  - `layer:<name>.<channel>`, the stack right after that layer (`height` is raw height units);
  - `base.<channel>`.

## Scanned surfaces

`scan(name, repeat=None, tile=None, rotate=0, offset=(0, 0), unit="cm", normal_y="gl")` loads a
scanned surface set (a Megascans surface folder) so a recipe can build on it. It works in three ways:

```python
brick = scan("Brick_Modern_vhjmeaf")
material(relief=brick.relief, base=brick)                  # the scan as it is

up   = 0 - brick.normal_y                                   # > 0 where the wall faces up
snow = surface(albedo="#e8ecf2", roughness=0.75, height=0.8)
material(relief=brick.relief, base=brick, layers=[
    layer("snow", snow, mask=up.smoothstep(0.1, 0.45), height=add(thickness=1)),   # 1 cm of snow
])
```

- **As a surface.** `scan(...)` is a surface with albedo, roughness, metallic 0, height and `detail`
  (below). Use it as `material(base=...)` or as a layer's surface (`layer("bricks", brick, mask=...)`).
- **As fields for masks.** `.height` (in `unit`), `.albedo`, `.roughness`, `.ao`, `.normal` (Vec3,
  DirectX convention like the material's normal), `.normal_x`, `.normal_y`, `.normal_z` (Gray) and
  `.detail`. On a wall `-normal_y` is the part facing up (DirectX: +y points down the image).
- **Numbers.** `.relief` is the material `relief` that gives real-size normals, `.tile` the metres
  the tile covers (`(x, y)`), `.depth` the scan's height range in units.

**Where scans come from.** `name` is a folder under the scan root: `$PATINA_SCAN_ROOT`, the CLI's
`--scan-root DIR`, or by default `reference/quixel` in the repository. `patina describe scan` lists the sets it finds. A name must be one plain folder name:
absolute paths, `..`, and folders or files that are symlinks pointing outside the root are refused
(E219). A set that is not there is E218, with the closest names. A folder needs `albedo.png`,
`roughness.png`, `normal.png`, `displacement.png` (`ao.png` optional; 8 or 16 bit) and an
`asset.json` with the physical size (`scanArea` like `"2x2 m"`) and a `height` in metres; anything
missing or unreadable is E220. `scripts/import_megascans.py` writes all of it from the downloads and adds
`height.png` (16 bit, from the set's EXR; the 8-bit displacement of a scan often has only 20 to 60 grey
levels) and `height.json` (its depth), which are used instead when they are there.

**How deep a scan is.** The `height` in the metadata is not the depth of the displacement map: taken as
that, it is from 1.5 times too deep to 20 times too flat. The set's own normal map holds the slopes as
rise over run, so the depth is read from it: `depth_m` in `height.json`, the metres between the lowest and
the highest point. A set without that file is measured when it is used, and the `height` metadata counts only
when the normal map shows no relief, or another one than the height map. To set a depth by hand, write
`{"depth_m": 0.03}` into `height.json`. `patina describe scan` lists every set's depth and where it is from.

Scanned sets are licensed to whoever bought them. Renders, crops and test images made from them stay
out of the repository (the `out/` and `reference/` folders are git-ignored).

**Units.**

| | |
|---|---|
| height | 0 at the scan's lowest point, `.depth` at its highest: a 2.4 cm deep brick set is 0..2.4 in `unit="cm"`, 0..24 in `"mm"` |
| tile size | the scan's `scanArea` times `repeat`; or `tile=` metres (must hold the scan a whole number of times, E205 otherwise) |
| `.relief` | `unit_m / tile_width_m`: one height unit as a fraction of the tile width, so `material(relief=s.relief)` gives the scan's real slopes |

So procedural layers in the same unit combine correctly: with `unit="cm"`, `add(thickness=2)` is 2 cm
of snow on top of the bricks, and `height_max(level=1.8, scale=0)` fills everything below 1.8 cm.

**Repeat and placement.** By default the scan is repeated the smallest whole number of times that
keeps its aspect square on the tile: a 2 x 2 m set once, a 2 x 4 m set twice across (the tile is
4 x 4 m). `repeat=(x, y)` sets it (a different aspect stretches the scan: W291). `rotate` turns the
scan in clockwise quarter turns (its normal turns with it), and `offset` moves it in tile fractions,
wrapped.

**Sampling.** The scan is resampled to the render size with wrap-around filtering: a mip pyramid
made with an antialiased bicubic filter, then a bicubic resize from the level just above the target
(at least 4x headroom). Large sources (8K) are never point sampled, and a pattern finer than the
render size averages out instead of aliasing. Albedo is filtered in linear colour, normals as unit
vectors (renormalised). A render size above the scan's own resolution is W290 (it would only be
blurred up). Decoded pyramids and samples are cached in memory, up to `$PATINA_SCAN_CACHE_MB`
(default 1024); a changed file (time or size) is read again. The same uploaded arrays go to the
CPU and the GPU device, so both give the same result.

**Normals and `detail`.** A scan's normal map has much more fine detail than its displacement map
(often 2 to 30 times steeper). `detail` is that difference: the normal map's slopes minus the slopes
of the height, in height units per tile width. The material adds it when it builds the normal:
`n = normalize(-relief * (N * dH/dx + detail.x), -relief * (N * dH/dy + detail.y), 1)`, so a
pass-through material reproduces the scan's normal map (0.007 degrees mean at the scan's own size).
Layers carry `detail` by coverage:

- a layer whose surface has `detail` (another scan): `detail = below + alpha * (own - below)`;
- a layer without it (snow, paint) fades the scan's detail out where it covers: `below * (1 - alpha)`;
- `keep()` layers (colour-only stains) leave it as it is.

The scan's normal map is read as OpenGL (green up), measured on every set imported here; `asset.json`
files that say DirectX are wrong about it. `normal_y="dx"` reads a DirectX map. The material's output
normal is DirectX, as always (docs/export.md).

**Codes.** E218 set not found, E219 name refused, E220 set unusable, W290 shown above its resolution,
W291 stretched. Assets (`asset(...)` recipes) cannot use scans yet (E303).

## Errors and how to read them

`patina check` runs three stages and reports every problem of a stage at once: syntax and the allowed
subset (E1xx), then names, types and values (E2xx). Render-time warnings (W2xx) come later with the
render statistics. Nothing is rendered while an error remains. `check` also warns about a name that is
never used (W272) and about a layer mask or `mix` weight whose range, estimated from the recipe's own
numbers and each node's declared range, is well outside 0..1 (W271); a render measures those weights in
the same evaluation and reports W271 from the real values instead. It also reports a `worley` stretch
that rounds its cell count (W277) and `tiles(...).parity` with an odd count on an axis that repeats (W278).

```
E202 painted_metal.pat:31:22  levels(): unknown parameter 'low'
     did you mean 'in_lo'? signature: levels(x, in_lo=0, in_hi=1, gamma=1, out_lo=0, out_hi=1)
E205 painted_metal.pat:40:5  levels(): in_hi = 1.2 is outside 0 to 1
     use a value from 0 to 1
     note: painted_metal.pat:12:25  inside def 'crisp'
```

- First line: code, `file:line:column` (columns count characters), and one sentence naming the node
  and parameter.
- The indented line is the fix: a close match, the signature, or what to write instead.
- `note:` lines point into a `def` body when the problem happened inside a `def`; the main position is
  the call that led there.
- `patina check FILE --json` prints the same as one JSON object: `ok`, `ir_hash` (when it compiled) and
  `diagnostics`, each with `code`, `severity`, `message`, `hint`, `file`, `span`
  (`[line, col, end_line, end_col]`), `related` and `data` (for example `suggestions`).
- Exit codes: 0 fine, 1 recipe errors, 2 a bug in patina.

Every code is listed in [diagnostics.md](diagnostics.md). The common ones:

| Code | Meaning | Usual fix |
|---|---|---|
| E100 | not valid Python syntax | close brackets, add commas |
| E101 | construct not allowed (loop, import, `if`, ...) | the hint names the replacement |
| E103 | bad `def` | one `return` as the last line |
| E201 | unknown node or name | take the suggested name; assign names before using them |
| E202 | unknown parameter | take the suggested parameter; see the signature |
| E203 | missing input | pass the field the node works on |
| E204 | wrong type (Gray vs Color, field vs number, ...) | follow the hint |
| E205 | value out of range or not one of the choices | use the range in the message |
| E206 | not a whole number | round it |
| E207 | `below` outside a layer | use it only in a layer's mask or surface |
| E208 | `mask_of`/`alpha_of` names no earlier layer | fix the name or the layer order |
| E212 | node not available in this version yet | the hint says which phase adds it |
| E217 | recipe too large | see [Limits](#limits) |
| W210 | a layer covers almost nothing | follow the hint (it names the cause); meant small: `small=True` |
| W212 | a layer is hidden by later layers | lower the later layer's mask, or drop this one |
| W214 | a layer's colour is covered by a later layer wherever it shows | the hint names it; swap dilated `1 - holes` masks for a ring |
| W230 | the height is flat | give a surface a height profile |
| W271 | a layer mask, `mix` weight or `blend` mask can leave 0..1 | the hint names the expression that pushes it out |
| W272 | a name or `def` is assigned and never used (recipes with `material(...)`) | remove it, use it, or start its name with `_` |
| W278 | `tiles(...).parity` with an odd count on an axis that repeats | an even count, or a texture twice as large (the hint gives both) |
