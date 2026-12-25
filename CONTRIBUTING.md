# Taking part in Patina

## Set up

```
uv sync
PATINA_DEVICE=cpu uv run python -m pytest -n 4
```

The tests run on the processor with Mesa lavapipe (Arch: `vulkan-swrast`, Debian and Ubuntu: `mesa-vulkan-drivers`, Fedora:
`mesa-vulkan-drivers`). Tests that compare exact values skip on another Mesa version than the one they were recorded with, and the mesh tests
skip without Blender (`bash scripts/fetch_toolchain.sh blender`). `PATINA_DEVICE=gpu` runs them on your graphics card.

## A bug

Please send the recipe, the command, what it printed, and your system and graphics card. `patina check FILE` often names the cause already.

## A new tool for recipes

[docs/CONTRIBUTING-NODES.md](docs/CONTRIBUTING-NODES.md) is the complete guide: three files, the tests come by themselves. Tools should be useful for
many materials. When one texture needs a trick, look for the general tool behind it.

## A new material

- One `.pat` file, short enough to read, with a first line that says what it is and how large.
- Procedural only: no `scan(...)`, no pictures, nothing measured from a texture you may not share.
- It checks and renders without a warning, and it looks right from a distance and at full size.
- A section and a picture in `docs/cookbook.md` (`python -m patina.cookbook_gen NAME` makes the picture).

## Every change

- Its documentation changes with it. Generated pages: `python -m patina.docs_gen` (tools), `python -m patina.core.diagnostics > docs/diagnostics.md` (messages).
- The handbook in `wiki/` too, when a step or a button it describes changes. It is the website, with the pages of `docs/`; a new page gets a line in
  `mkdocs.yml`. `wiki/requirements.txt` says how to build it, and `mkdocs build --strict` checks every link.
- Materials keep looking the same, unless that is the point of the change. `tests/test_presets.py` checks it to the pixel.
- `uvx ruff check --select F patina tests scripts` is clean.
