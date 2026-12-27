# The Patina page

```
uv run patina gui                        # this folder: shows the recipe changed last
uv run patina gui out/first/wall.pat     # one recipe
uv run patina gui out/wall/recipe.pat --original old_wall.png
```

`patina gui` shows your material live in the browser. It redraws whenever the recipe is saved, whether you, your editor or your agent saved it. It prints its address; only your own computer can open it. Ctrl+C in the terminal ends it.

In VS Code you can have it as a tab: press Ctrl+Shift+P, choose "Simple Browser: Show" and paste the address.

![The whole page with an old brick wall](images/gui-overview.png)
*Picture in the middle, values on the right, your notes and the versions below.*

## The top line

The name at the left opens the list of recipes in the folder. Tick **Jump to whichever recipe is being changed** to follow an agent from one to the next. Beside it, a sentence says which version you see and what changed last. At the right are **Undo**, **Redo** and **Export ...**.

![The list of recipes with a search box](images/gui-recipes.png)
*Choose another recipe.*

## Looking at it

Drag to move, scroll to zoom, double-click to go back to the start.

| Button | What you see |
|---|---|
| **Flat** | Straight from above. The thin line marks one tile. |
| **Ball** | On a ball, so you see how it goes round a shape. |
| **Floor** | A floor or wall seen at an angle, as in a game. Drag to look from elsewhere, hold Shift to move along. |
| **Whole tile** | One tile. |
| **Repeated 3 x 3** | Many tiles, to see whether the pattern gives itself away. |
| **Full size** | One pixel of the material for each pixel of your screen. |

**Repeated 3 x 3** and **Full size** are there in the **Flat** view. In **Ball** and **Floor** the button **Reset the view** goes back to the start.

![A steel tread plate shown on a ball](images/gui-ball.png)
*Tread plate on the ball.*

![A stone wall seen as a floor at an angle](images/gui-floor.png)
*A stone wall as a floor.*

![The pattern repeated three by three](images/gui-repeat.png)
*3 x 3 tiles: look for anything that catches the eye again and again.*

## Light

The round pad at the bottom right is the light. In the middle it shines straight on the surface. Near the rim it falls in low and shows the bumps. Always look once under a low light: something that only looks right from the front is painted on, not built. **Brightness** changes only the picture, not the material.

![The material with light coming in low from the side](images/gui-low-light.png)
*Low light shows the relief.*

## Maps

**Show** lets you look at one map at a time: colour only, roughness (white = dull), metal (white = metal), height (white = high), normal map, shading in hollows, and, when the material has them, glow and opacity (see-through). A **normal map** is the bluish picture that tells the game which way each point of the surface faces.

![The height map, light means high](images/gui-map-height.png)
*The height map.*

![The normal map](images/gui-map-normal.png)
*The normal map.*

## Click a spot

Click on the picture. A small box says what you see there, most first, with percentages. **Change it** opens the colours and sliders of that layer. A **layer** is one thing lying on the surface, such as soot or mortar.

![A clicked spot with the list of layers that lie there](images/gui-spot.png)
*What lies at this spot.*

In the same box you can write to your agent about the spot, for example "too orange here", and press **Send**.

![A note from the person and the agent's answer](images/gui-talk.png)
*Your note and the agent's answer.*

Your note keeps its place in the picture. It says "not seen yet" and then "seen by the agent". The line under the picture is for things that have no place. **×** removes a note. When the agent wants to show you something, the page turns there, and **Back to my view** turns it back. If you are busy with the picture, it asks first with **Show me**.

## Values

The **Values** tab on the right holds what you can change:

- **Main values**: numbers the recipe gave a name at its top, if it has any.
- **Whole material**: depth of the relief, width of the tile in metres.
- **Layers**: each with the percentage of the surface where you see it, a switch to turn it off and on, a strength and colours.
- **How it is made**: every step of the recipe with its settings. "more" opens the finer ones.

Type in **Find a value** to search. Drag a slider and let go to keep the value. Only that number is changed in your recipe; comments and the rest stay. A value the recipe works out (such as `0.2 + 0.5 * wear`) has no slider: change it in the text.

![Hammered copper with three layers opened, their sliders and colours](images/gui-values.png)
*Layers opened. On top, the main value "Green" that this recipe named: how much of the copper has gone green.*

Under the values, **Patina noticed ...** lists hints about the recipe.

## Compare

- **Compare with: original** (it reads "a picture ..." until there is one): choose an old texture or photo, or drop it on the page. Drag the line across. This works in the **Flat** view.
- **Compare with: version before** shows what the last change did.

![A dividing line between the old low resolution picture and the new material](images/gui-compare-original.png)
*Old on one side, new on the other.*

![A dividing line between the version before and the current one](images/gui-compare-version.png)
*This version against the one before.*

## Versions

Every saved state is kept with a small picture, whoever wrote it: "You" (changed on the page), "The agent", or "In the file" (saved by other means, such as an editor). Click one to go back to it. Nothing is lost: the later ones stay in the strip. They are stored in a `.patina` folder beside the recipe (the last 300); delete that folder to forget them.

![Several versions in the strip below the picture](images/gui-versions.png)
*The strip of versions.*

## Recipe text

The **Recipe text** tab shows the file. Green lines are new in this version, red shows what stood there before. To edit the text, use your editor or ask the agent.

![The recipe text with the old value of worn in red and the new one in green](images/gui-recipe-text.png)
*What changed: the value `worn`.*

## Mistakes

A mistake in the recipe is shown with its line, and **Show it** jumps there. The picture stays at the last good version, and one button goes back to that version.

![A mistake shown with its line number](images/gui-mistake.png)
*A mistake and where it is.*

If the agent wrote over a value you had set, the page says so and offers to set it again.

## Models

A model file (`.asset`, for example a fence) opens on the same page. Drag turns it, Shift and drag moves it, scroll zooms. **Front**, **Side**, **Back** and **Above** are quick views, **Whole model** shows all of it, and **Show: shape only, grey** takes the textures away. See [Models and props](Models-and-Props.md).

![A chain-link fence model on the page](images/gui-model.png)
*A torn chain-link fence.*

## Export

**Export ...** asks for the size (1K, 2K, 4K or 8K), the kind, the normal map direction (for PNG) and the folder. For RTX Remix it also asks which material of the game to replace: see [Exporting](Exporting.md).

## New versions

When there is a newer Patina, a window shows what is new in it when the page opens:

![A window that says a new version is here, with what changed and three buttons](images/gui-new-version.png)
*A new version, and what it brings.*

- **Remind me tomorrow** closes it for a day.
- **Skip this version** stays quiet until the version after it.
- **Don't notify me again** switches it off. You can switch it on again under **What's new** at the top right, which also shows the changes of every version.

Patina asks GitHub for the list of versions at most once a day. Nothing about you or your work is sent.

## Keyboard keys

| Key | What it does |
|---|---|
| Ctrl+Z (Cmd+Z) | Undo |
| Ctrl+Shift+Z or Ctrl+Y | Redo |
| Esc | Close the spot box and the recipe list |
| Enter | Send the note about a spot (Shift+Enter for a new line) |
| Arrow keys, `+`, `-` | With the picture selected: move and zoom |
| Arrow keys | With the light pad selected: move the light |

Undo and Redo keys do nothing while you are typing in a box.

## Options

`--size 2048` makes the finished picture sharper, `--size 512` faster (the usual is 1024). `--stay` keeps the page on one recipe, `--no-browser` only prints the address, `--port` picks another port, `--device cpu` uses the processor. Full details: [docs/gui.md](../docs/gui.md).
