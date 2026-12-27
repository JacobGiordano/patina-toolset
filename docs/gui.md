# The page: `patina gui`

A page in your browser that shows the material while the recipe is being written, by you or by your AI agent. You can watch, compare, go back, change
values yourself, and point at a spot to tell the agent about it. What you change is written into the recipe, so the agent works on with it. The agent
sees the same page: [below](#for-the-agent-patina-look).

![The page with a brick wall: the agent has answered a note, the values are on the right and the versions below](gui.png)

```
patina gui                                       # this folder: shows the recipe that was changed last, and jumps to the next one
patina gui out/wall/recipe.pat                   # one recipe
patina gui out/wall/recipe.pat --original old_wall.png
```

It prints an address and opens it in the browser. **In VS Code:** open the command palette (Ctrl+Shift+P), choose "Simple Browser: Show" and
paste the address; the page then sits in a tab beside your agent. The address stays the same from one time to the next. Ctrl+C in the terminal ends it.

## Watching

- The line at the top says what is happening: which version you see, what was changed last, by whom, and whether the picture is finished.
- The picture is made anew whenever the recipe, or a file it uses, is saved: first small, then in full size. Nothing has to be told to the page or the agent.
- With "Jump to whichever recipe is being changed" (in the list behind the recipe's name) the page follows the agent from one recipe to the next. When a recipe that the open one uses is
  changed (a texture of the model, say), the page stays where it is and draws it anew.
- **Flat** shows it from straight above, the thin line marks one tile. "Repeated 3 x 3" shows whether the pattern gives itself away, "Full size" one pixel of
  the material per pixel of the screen. **Ball** shows how it goes round a shape. **Floor** is a floor or wall seen at an angle, as in a game. Drag to move or
  turn, scroll to zoom, double-click for the start. In the floor view hold Shift to move along. Holes are open in all three.
- **The light** is the round pad at the bottom right. In the middle it shines straight on the surface, near the rim it falls in low, which shows the relief.
  Look at a material under a low light too: what looks right only from the front is painted, not built.
- **Show** has every single map.
- A mistake in the recipe is shown with its line. The last good picture stays, the page says of which version it is, and one button goes back to that version.
  Below the values stands what Patina noticed about the recipe (the same hints as `patina check` and `patina sheet`).

## Click a spot

A click on the picture says what lies there: "Rust crust 62 %, Steel 30 %". "Change it" opens the colours and sliders of that layer. Or write to the agent
about the spot: "too orange here". Your note keeps its place in the picture and stands below it; it says "seen by the agent" as soon as the agent has read it.
For something that has no place, there is the line below the picture. When the agent is waiting for you, that line says so.

The agent can write to you too, and turn the picture to a place it wants to show you. "Back to my view" turns it back. While you are moving the picture
yourself nothing turns: the page offers it with a button.

## Comparing

- **Compare with a picture**: choose the original, or drop one on the page. Drag the line. `patina start` and `patina compare` remember the original by themselves.
- **Compare with version before** shows what the last change did.

## Versions

Every state of the recipe is kept with a small picture, whoever wrote it, and with what is new in it. Click one to go to it; Undo and Redo (Ctrl+Z,
Ctrl+Shift+Z) go one step. Going back writes the old text into the recipe, and nothing is lost by it: the later versions stay in the strip.
They lie in `.patina/` beside the recipe, which keeps itself out of git. Delete the folder to forget them. The last 300 are kept.

## Changing something yourself

**Values** lists what stands in the recipe as a plain number, colour, choice or switch:

- *Main values*: what the recipe has given a name at its top (`wear = 0.45`). A comment behind it is shown as its explanation.
- *Whole material*: relief, size, and the lowest surface.
- *Layers*, each with how much of it shows, a switch, its strength, colours and settings.
- *How it is made*: every step with its settings. Behind "more" are the settings the recipe leaves at their standard value, and fine tuning.

While you drag, the picture follows and the file stays as it is; when you let go, the value is written into the recipe. Only the value itself is replaced: comments
and everything else stay. Something worked out by the recipe (`0.2 + 0.5 * wear`) has no slider; it is in **Recipe text**, which shows the text with what is
new in this version. To change the text itself, use your editor or ask the agent.

If you and the agent change the recipe at the same time, both changes are kept, as long as the agent reads the file again before it writes. Should it put
back a value that you had set, the page says so and offers to set it again; the agent is told as well.

## Models

An `.asset` recipe with `model([...])` ([models.md](models.md)) opens in the same page:

![A torn chain-link fence in the page](gui-model.png)

```
patina gui out/fence.asset
```

- Drag turns the model, Shift and drag moves it, scrolling zooms to where the pointer is. **Front**, **Side**, **Back** and **Above** are the quick ways round it, "Whole model" shows
  all of it again. The light stays where it is while you turn; the round pad shows where it comes from as seen from your side (a ring: from behind).
- **Show: shape only, grey** takes the textures away.
- Each part of the model is a group of sliders, with its real units: width in metres, a dent in centimetres.
- A click says which part it is and what its texture shows; a note keeps its place in space, whichever way you turn the model.
- "Compare with version before" cuts both versions at the same line, from the same place.
- Export writes a glTF file for Blender, Unity or Godot, an RTX Remix mod, or both.

Patina draws the model itself, with sun, sky and shadows, and sends the picture. So it needs no WebGL, and the agent sees exactly the same as you. While you turn it, the
picture is coarser; it gets finer as soon as you stop. The first time a model needs a new texture, it shows a small one for a moment.

## Export

Size (up to 8K), kind (PNG, RTX Remix, Substance, or all of them), which way the normal map is written, and the folder. For RTX Remix also the hash of the
material (or the mesh, for a model) in the game that it replaces; without one the files are written, but replace nothing. It does the same as
[`patina export`](export.md).

## For the agent: `patina look`

```
patina look out/wall/recipe.pat --about "crisper joints"
```
finds the open page and writes **one picture** (at most 1568 pixels wide, so that nothing is scaled down on its way to the agent) of exactly what is in the file at this
moment: what the person sees now (if that is not the whole tile), the whole tile, a cut-out at full size around the newest notes, four maps, and as many of the ball, the floor
view and 3 x 3 tiles as there is room for. It is drawn from the maps the page has already, by the same shader and in the light the person has set, so there is no second render, and both see the same.
With it come: the version and whether it is really the last save; mistakes with their lines (exit code 1, no picture); how much each layer covers and shows; what
Patina noticed; and what the person sees, changed and wrote since the last look. A note counts as seen only when the answer has arrived.

| Option | What for |
|---|---|
| `--about WORDS` | what this version is, for the strip of versions |
| `--before [VERSION]` | before, after, and what is different, in one picture, at the place that changed most |
| `--only PICTURE,..` | fewer and larger: `tile cut ball floor repeat page original colour roughness metal height normal shading glow opacity`; `page` is exactly the person's view |
| `--at X,Y`, `--zoom N` | a place, as fractions of the tile, at full size or N times as large |
| `--light WHERE` | `front low left right top bottom`, or `X,Y` from -1 to 1; otherwise the light of the page |
| `--show WORDS` | says it on the page, and turns the page to what `--at`, `--only` and `--light` ask for |
| `--wait [SECONDS]` | first waits until the person has written something, or has changed something and let it rest (100 s when no number is given) |
| `-o PNG`, `--json` | where the picture goes (otherwise `.patina/<recipe>/look.png`, `compare.png` with `--before`); the answer as JSON |

For a model there are the pictures `page front back close clay`, `--at X,Y,Z` is a place in metres, and the one picture shows it from the front and from behind, at the newest
notes and in two close-ups.

Without a page the same command makes the same picture by itself and says so. The MCP server has it as the tool `look` ([mcp.md](mcp.md)).

What the person wrote stands on lines of its own, below `THE PERSON WROTE`, each beginning with `>`. Everything that comes out of a recipe (names, comments, mistakes) is put
on one line first, so a recipe from somewhere else cannot pose as the person. Notes are kept in Patina's cache folder, not beside the recipe, for the same reason.

## New versions

When there is a newer Patina, a window says so when the page opens, with what is new in it. **Remind me tomorrow** closes it for a day, **Skip this version** until the next one
comes, and **Don't notify me again** switches the check off. **What's new** at the top right shows the changes of every version at any time, and has the switch to turn the check on again.

For this Patina asks GitHub for the list of versions, at most once a day, while the page is in use. Nothing about you or your work is sent. Setting `PATINA_NO_UPDATE_CHECK=1` switches it off as well.

## Good to know

- `--size 2048` makes the finished picture sharper, `--size 512` faster. `--device cpu` needs no graphics card.
- `--stay` keeps the page on one recipe, `--no-browser` only prints the address, `--port` takes another port.
- Only your own computer can open the page, and only with the key at the end of the address. It loads nothing from the internet, except the news about new versions (below). `patina look` finds an open page by a
  small file in Patina's cache folder that only you can read, and sends the key only to 127.0.0.1, after the page has proved that it knows the key itself.
- The browser needs WebGL 2 (every current one has it). Where it draws slowly, without a graphics card for example, pictures are left out while a slider moves; the last one
  always comes. Without WebGL the values, versions and notes work all the same.
