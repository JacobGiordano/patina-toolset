# Quick start

From a fresh install to a 2K texture. Do [Installation](Installation.md) first. All commands run in the `patina-toolset` folder.

A **recipe** is a small text file ending in `.pat` that describes a material. You never have to start from an empty one: 20 come with Patina, in `presets/`.

## By hand

**1. Make your own copy.** Make the folder `out/first` in the `patina-toolset` folder and copy `presets/old_brick_wall.pat` into it as `wall.pat` (with your file manager, or with `cp`). Everything in `out/` is left alone by git.

**2. Open the page.**

```
uv run patina gui out/first/wall.pat
```

It prints an address and opens it in your browser. The first picture takes a moment.

![The Patina page with the brick wall open](images/gui-overview.png)
*The wall on the page.*

**3. Change something.** On the right, under **Values**, open **Masonry** and drag **Wear** or **Mortar**. The picture follows. When you let go, the new number is written into your `wall.pat`. Under **Whole material** you find **Width of the tile in metres** and **Depth of the relief**. **Undo** takes a step back.

**4. Export.** Press **Export ...** at the top right. Leave **2K** chosen, pick **PNG pictures**, choose the normal map for your engine, and press **Export**. The window says which folder the files are in (by default `wall-maps` beside your recipe).

![The export window with size, format, normal map and folder](images/gui-export.png)
*The export window.*

The same without the page:

```
uv run patina export out/first/wall.pat -o out/first/maps --size 2048
```

You get `wall_albedo.png`, `wall_normal.png`, `wall_roughness.png`, `wall_metallic.png`, `wall_height.png`, `wall_ao.png` and `export.json`. What each is: [Exporting](Exporting.md).

To stop the page, press Ctrl+C in the terminal.

## By asking an agent

**1.** Open the `patina-toolset` folder in your AI agent (Claude Code, Codex, Cursor or another).

**2.** Ask, for example:

> Make a mossy cobblestone street, 2 m across, and export it at 2K.

**3.** To watch while it works, run this in a second terminal:

```
uv run patina gui
```

The page shows the recipe that was changed last and follows the agent.

**4.** Say what you want different, in the chat or on the page. More: [Working with an AI agent](Working-with-an-AI-Agent.md).

## Where next

- [The Patina page](The-Patina-Page.md): everything on the page.
- [Recipe basics](Recipe-Basics.md): read and write recipes yourself.
- [Remaking a texture](Remaking-a-Texture.md): start from an old game texture.
