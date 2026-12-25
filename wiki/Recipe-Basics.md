# Recipe basics

A recipe is a short text file whose name ends in `.pat`. It says what a material is made of, and Patina draws it. You can write one in any text editor.

This page builds a small terracotta floor, one step at a time. Every step is a complete recipe: save it, run it, look at it.

The commands are written as `patina ...`. If that does not work in your folder, use `uv run patina ...` (see [Installation](Installation.md)).

## The two commands you use all the time

```
patina check floor.pat       # is the recipe right?
patina sheet floor.pat       # draw it: writes floor.sheet.png beside the recipe
```

The sheet is one picture with the material under a low light, repeated 2 x 2, and every map (colour, roughness, height and so on).

You can also keep `patina gui floor.pat` running. It opens a page in your browser that redraws every time you save. See [The Patina page](The-Patina-Page.md).

## Step 1: two lines

```python
clay = surface(albedo="#9a5b3f", roughness=0.8)
material(base=clay)
```

![A flat brown square](images/recipe-1-flat.png)

- `surface(...)` describes what something is like. `albedo` is its colour (the plain colour, without light and shadow), written as a web colour code. `roughness` runs from 0 (mirror) to 1 (chalk).
- `material(...)` is the finished material. Every recipe ends with one.
- `clay` is a name you chose. Names let you use a thing again.

It is flat and dull, and `check` says so with a warning that it will look like plastic. That is fine for now.

## Step 2: shape

```python
t    = tiles(count=(4, 4), gap=0.02, bevel=0.015)
clay = surface(albedo="#9a5b3f", roughness=0.8, height=t.height)
material(relief=0.01, tile_size=1.0, base=clay)
```

![Sixteen tiles with rounded edges](images/recipe-2-tiles.png)

- `tiles(...)` lays a grid: 4 across, 4 down. `gap` is the joint between them and `bevel` the rounded edge. Both are shares of the picture's width: 0.02 is 2 %.
- `t.height` is a **field**: not one number but a number for every pixel. Here it is 1 on a tile and 0 in a joint.
- `relief` says how deep the height goes, again as a share of the width.
- `tile_size=1.0` says the picture is 1 m across. It changes no pixel, but the reports then speak in millimetres.

## Step 3: no two tiles alike

```python
t      = tiles(count=(4, 4), gap=0.02, bevel=0.015)
own    = tile_random(t.id, seed=1).value                                   # one number per tile
colour = mix("#8a4a32", "#b06c46", own) * (0.8 + 0.4 * fbm(freq=6, octaves=6, seed=2))
clay   = surface(albedo=colour, roughness=0.8, height=t.height + 0.06 * fbm(freq=24, octaves=5, seed=3))
material(relief=0.01, tile_size=1.0, base=clay)
```

![Tiles in different shades, with mottled colour](images/recipe-3-colour.png)

- `t.id` gives each tile its own number. `tile_random` turns it into a random value from 0 to 1, the same over a whole tile.
- `mix(a, b, t)` blends two colours: 0 gives the first, 1 the second.
- `fbm(...)` is cloudy noise. It makes blotches in the colour and small bumps in the height. `freq` sets how large the clouds are (higher is finer).
- `seed` picks which random pattern you get. Give each noise its own seed, or two of them come out identical.
- You can calculate with fields as with numbers: `+ - * /`.

## Step 4: a second material on top

```python
t      = tiles(count=(4, 4), gap=0.02, bevel=0.015)
own    = tile_random(t.id, seed=1).value                                   # one number per tile
colour = mix("#8a4a32", "#b06c46", own) * (0.8 + 0.4 * fbm(freq=6, octaves=6, seed=2))
clay   = surface(albedo=colour, roughness=0.8, height=t.height + 0.06 * fbm(freq=24, octaves=5, seed=3))

sand   = fbm(freq=96, octaves=4, seed=4)
grout  = surface(albedo=mix("#77705f", "#a39a86", sand), roughness=0.95, height=sand)

material(relief=0.01, tile_size=1.0, base=clay, layers=[
    layer("grout", grout, height=height_max(level=0.5, scale=0.15)),
])
```

![The joints filled with sandy grout](images/recipe-4-grout.png)

- A **layer** lies on the base. It has a name, a surface and a rule for how it meets what is under it.
- `height_max` means: whichever is higher shows. The grout stands at about half the tile's height, so it fills the joints and leaves the tiles clear. No mask is needed.

## Step 5: the finished small material

The last step gives the important numbers names at the top, and adds a film of dust and dirt.

```python
# Old terracotta floor tiles, 1 m across, in sandy grout
tiles_across = 4        # tiles in a row and in a column
gap_width    = 0.02     # width of the joints, as a share of the picture
grout_level  = 0.5      # how high the grout fills the joints
dirt         = 0.6      # 0 = clean, 1 = filthy

t      = tiles(count=(tiles_across, tiles_across), gap=gap_width, bevel=0.015)
own    = tile_random(t.id, seed=1).value                                   # one number per tile
colour = mix("#8a4a32", "#b06c46", own) * (0.8 + 0.4 * fbm(freq=6, octaves=6, seed=2))
clay   = surface(albedo=colour, roughness=0.8, height=t.height + 0.06 * fbm(freq=24, octaves=5, seed=3))

sand   = fbm(freq=96, octaves=4, seed=4)
grout  = surface(albedo=mix("#77705f", "#a39a86", sand), roughness=0.95, height=sand)

low    = 1 - cavity(t.height, radius=0.025, strength=25)                   # 1 in creases and along tile edges
patchy = fbm(freq=5, octaves=6, seed=5).smoothstep(0.4, 0.65)
grime  = surface(albedo="#7d7260", roughness=0.9)

material(relief=0.01, tile_size=1.0, base=clay, layers=[
    layer("grout", grout, height=height_max(level=grout_level, scale=0.15)),
    layer("dirt", grime, mask=dirt * (0.7 * patchy + low).clamp(0, 1)),
])
```

![The finished floor with a grey film of dirt](images/recipe-5-dirt.png)

- A **mask** says where a layer is: 0 not at all, 1 fully. Here it is built from creases (`cavity`) and patches.
- `x.smoothstep(a, b)` turns a soft cloud into patches: 0 below `a`, 1 above `b`.
- `x.clamp(0, 1)` keeps a value between 0 and 1.
- `x.f(...)` is the same as `f(x, ...)`.

## Named values become sliders

In `patina gui`, the named numbers at the top of a recipe show up under **Values** as **Main values**, with your comment as the explanation. Drag one, and the new number is written into your file.

![The Patina page with a slider under Main values](images/gui-values.png)

*Here the recipe is `hammered_copper.pat`: its one named value, `green`, is the slider at the top right. Below are the layers.*

Only plain numbers, colours, choices and switches get a slider. A calculated value such as `0.2 + 0.5 * dirt` does not. So put the number you want to turn on its own line.

The page also shows your file under **Recipe text**, with what changed marked.

![The recipe text on the Patina page, with the changed line marked](images/gui-recipe-text.png)

## When something is wrong

`patina check` reports every mistake with its line and a hint. For example, `tile(count=(4, 4))` gives:

```
E201 typo.pat:1:5  unknown node 'tile'
     did you mean 'tiles'? ...
```

Codes that begin with E stop the recipe. Codes that begin with W are warnings: the recipe runs, but something probably looks wrong. All of them: [docs/diagnostics.md](../docs/diagnostics.md).

## Finding tools

The building blocks (`tiles`, `fbm`, `cavity` ...) are called **nodes**.

```
patina nodes                       # every node, with its settings
patina nodes --category pattern    # only the patterns: bricks, planks, stones, cloth ...
patina describe height_max         # one of them in full: what each setting means and its range
```

With pictures of each: [docs/nodes.md](../docs/nodes.md). The whole language: [docs/language.md](../docs/language.md).

## Next

- [Layers and wear](Layers-and-Wear.md)
- [Included materials](Included-Materials.md): 20 finished recipes to copy and change
- [Exporting](Exporting.md): get the maps into your game
