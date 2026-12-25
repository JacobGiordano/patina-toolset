# Patina

Patina makes game-ready PBR textures from short text files called recipes. PBR means a material is more than one picture: it has colour, roughness (dull or shiny), metal, height and a few more maps, so it reacts to light in the game.

You do not have to be a programmer. You can ask an AI agent for the texture you want, or move sliders in a page in your browser.

![The Patina page showing an old brick wall, with sliders beside it and the versions below](images/gui-overview.png)
*The page of `patina gui`: the material, the light, the values, and the versions below.*

## What you get

- **No photos and no AI image generation.** Bricks are laid, cloth is woven, rust grows out of the steel, all worked out from the recipe.
- **All the maps**, as PNG, as DDS, as a ready RTX Remix mod, or for Substance.
- **Any size up to 8K**, and it tiles (repeats edge to edge without a visible seam).
- **Remaking old textures**: Patina measures an old game texture or a photo and starts the new one from it.
- It can also make detailed meshes and simple models, see the pages below.

![The twenty materials that come with Patina](../docs/gallery.png)
*The 20 materials that come with Patina.*

## Who it is for

Game modders and texture artists. It runs on Linux and Windows. It does not run on macOS.

## Start here

First do [Installation](Installation.md). Then pick your path.

**I use an AI agent** (Claude Code, Codex, Cursor and others): read [Working with an AI agent](Working-with-an-AI-Agent.md). You say what you want, the agent writes the recipe, looks at the result and improves it.

**I want to do it by hand**: read [Quick start](Quick-Start.md), then [The Patina page](The-Patina-Page.md) and [Recipe basics](Recipe-Basics.md).

**I want to remake an old texture**: read [Remaking a texture](Remaking-a-Texture.md).

## All pages

**Getting started**
- [Installation](Installation.md)
- [Quick start](Quick-Start.md)
- [The Patina page](The-Patina-Page.md)
- [Working with an AI agent](Working-with-an-AI-Agent.md)

**Making materials**
- [Recipe basics](Recipe-Basics.md)
- [Layers and wear](Layers-and-Wear.md)
- [Remaking a texture](Remaking-a-Texture.md)
- [Included materials](Included-Materials.md)

**Meshes and models**
- [Detailed meshes](Detailed-Meshes.md)
- [Models and props](Models-and-Props.md)

**Using and looking things up**
- [Exporting](Exporting.md)
- [Command reference](Command-Reference.md)
- [Troubleshooting](Troubleshooting.md)
- [FAQ](FAQ.md)
