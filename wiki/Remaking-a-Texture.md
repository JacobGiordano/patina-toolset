# Remaking a texture

You have an old, small game texture and want a sharp new one with the same layout. Patina can measure the old picture (where the bricks, boards or stones are, and their colours) and start a new recipe from it.

The new picture is drawn from scratch. Nothing of the old pixels is scaled up.

## Three commands

```
patina start                                        # which starts there are
patina start bricks old_brick.png -o wall           # measure the picture, write wall/recipe.pat, draw it
patina compare wall/recipe.pat old_brick.png        # after every change
```

- `start` writes `wall/recipe.pat` (yours to edit), `wall/original.measured.pat` (what was found, as numbers) and `wall/original.measured.png` (what was found, drawn on your picture).
- `compare` writes `wall/recipe.compare.png`: the original, yours under a low light, yours as plain colour, and below them a cut at full size. In the terminal it says what differs and ends with `NEXT:`, one thing to do now.

## The ten starts

| Name | For |
|---|---|
| `bricks` | brick walls, chimneys, brick floors, block walls |
| `stone_wall` | stone walls, rubble, setts, broken paving |
| `shingles` | shingles and shakes on roofs or walls |
| `boards` | bare wood: planks, fences, decks, crates |
| `painted_boards` | painted wood with worn or peeling paint |
| `painted_steel` | girders, panels, tanks, containers |
| `concrete` | concrete walls, floors, slabs, render |
| `asphalt` | roads, car parks, tar roofs |
| `lawn` | grass, meadow, short turf |
| `wood_chips` | bark mulch, straw, twigs, forest litter |

The first lines of each recipe say which values to turn. A picture that shows only partly that material (a brick wall with a window) still works: leave the rest out with `--without "x0,y0,x1,y1"`, in pixels of the original.

## A worked example

The "old texture" here is [remake-old-brick.png](images/remake-old-brick.png): 256 px with 48 colours, made with Patina itself to stand in for an old game texture. No game file and no photo was used. Save it as `old_brick.png` to follow along.

```
patina start bricks old_brick.png -o wall
```

### Check what was found, every time

Open `wall/original.measured.png` before anything else. Each box is one brick that Patina found.

![Boxes drawn on the bricks of the old texture](images/remake-found.png)

*A part of `original.measured.png`. The red boxes are ones where a joint could not be seen and was guessed.*

- Boxes that sit on the bricks: good. A few red ones are normal.
- Boxes that lie across the joints, many thin upright slivers, or far more or fewer rows than the picture has: the bricks were misread.

**Do not rely on `compare` for this.** It compares colours and brightness, and can say "the numbers fit" while the layout is wrong. Your eyes on the boxes are the check.

When the boxes are wrong, run `start` again into the same folder with `--force` (it replaces `recipe.pat`, so your edits are lost):

```
patina start bricks old_brick.png -o wall --force --rows bricks,dark          # the joints are darker than the bricks
patina start bricks old_brick.png -o wall --force --rows "bricks,#6d6964"     # or give the joint's own colour, picked from your picture
```

For this example none of this is needed: Patina finds out by itself whether the joints are light or dark. Use these when your boxes are off.

Be aware that a picture whose joints you can hardly see (painted over, or bricks only a few pixels high) may not be read well at all. Then measure or draw the layout by hand, with the `layout` node or your own function. See [docs/authoring.md](../docs/authoring.md).

### Change and compare

The recipe starts with named values. Here the wall is made older by changing two lines in `wall/recipe.pat`:

```python
worn    = 0.4        # rounded edges: a century of weather
aged    = 0.8        # mortar washed out and holed
```

```
patina compare wall/recipe.pat old_brick.png --at 0.3,0.7     # --at moves the full-size cut
patina compare wall/recipe.pat old_brick.png --final          # smoother edges, for the last look
```

![The old texture, the new plain colour, and the new one under a low light](images/remake-compare.png)

*Left: the old texture. Middle: the new one, plain colour. Right: the new one under a low light.*

You can also compare on the page: `patina gui wall/recipe.pat` shows the original and yours, with a line you drag between them.

![The Patina page comparing the old texture with the new one](images/gui-compare-original.png)

When it looks right, [export it](Exporting.md) at the size you want.

## Tiling textures and textures on a mesh

Game textures come in two kinds, and they need different settings.

- **Tiling** textures repeat across a wall or a floor. Their opposite edges must match.
- Textures that **sit on one mesh** (a prop's own layout, a trim sheet, a cut-out) do not repeat.

The recipe says which in `material(...)`: nothing for both directions, `tile="x"` for a strip that repeats sideways only (a wall from floor to ceiling), `tile="none"` for no repeat. `patina start` looks at the borders of your picture and decides. If it is wrong, say so: `--wrap none`, `x`, `y` or `both`.

## Without a start

If no start fits, measure only, and write your own recipe around the numbers:

```
patina measure old_brick.png -o mine/original.measured.pat
```

Put your recipe in the same folder and write `use("original.measured.pat")` in it. That gives you names such as `m_color` and `m_tone`; the command prints what each name holds. For the places of bricks or boards add `--rows light` (or `dark`), for stones `--pieces light`. The recipes in [patina/start](../patina/start) are good models to take parts from.

## Next

- [Recipe basics](Recipe-Basics.md)
- [Layers and wear](Layers-and-Wear.md)
- [docs/authoring.md](../docs/authoring.md): making a material from a reference
