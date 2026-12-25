"""Check the cookbook (docs/cookbook.md) and render its pictures (docs/cookbook/*.png).

    PATINA_DEVICE=cpu python -m patina.cookbook_gen            # check every material, write every picture
    PATINA_DEVICE=cpu python -m patina.cookbook_gen denim      # one material
    python -m patina.cookbook_gen --check                      # the page shows every material of presets/ (no GPU)

The page has a section with a link and a picture for every recipe in presets/; `--check` and tests/test_cookbook.py fail when one is
missing or a link leads nowhere, or when a recipe renders with any warning. Pictures are a strip of four 256 px views of a 512 px render:
raking light, lit sphere, albedo, and 2 x 2 tiling (2 across for a strip, tile="x").
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path
from types import SimpleNamespace

REPO = Path(__file__).resolve().parent.parent
DOC = REPO / "docs" / "cookbook.md"
RECIPE_DIR = REPO / "presets"
IMG_DIR = REPO / "docs" / "cookbook"
RENDER = 512
PANEL = 256


def recipe_files() -> list[Path]:
    return sorted(RECIPE_DIR.glob("*.pat"))


def check_markdown() -> list[str]:
    """What docs/cookbook.md and presets/*.pat disagree about (empty when they agree)."""
    if not DOC.is_file():
        return [f"{DOC} is missing"]
    md, names = DOC.read_text(encoding="utf-8"), {p.stem for p in recipe_files()}
    linked = {a or b for a, b in re.findall(r"\(\.\./presets/(\w+)\.pat\)|\(cookbook/(\w+)\.png\)", md)}
    return [f"docs/cookbook.md does not have {link}" for n in sorted(names) for link in (f"(../presets/{n}.pat)", f"(cookbook/{n}.png)") if link not in md] + \
           [f"docs/cookbook.md names {n}, which is not in presets/" for n in sorted(linked - names)]


def preview(path: Path, size: int):
    """(PreviewMaterial, every diagnostic a `patina sheet` of the recipe would print, device name)."""
    from patina import cli
    from patina.preview import stats as S

    a = SimpleNamespace(map=None, output=None, size=size, profile=False, relief=None)
    pm, diags, res, _doc, _ms = cli._preview_of(str(path), a)
    diags = list(diags) + S.nonfinite_errors(pm) + S.material_warnings(pm)
    return pm, diags, res.adapter


def strip(pm):
    """Four labelled views of a material side by side (PIL image)."""
    import numpy as np
    from PIL import Image, ImageDraw

    from patina.preview import gpu as G
    from patina.preview import sheet as SH

    r = G.renderer()
    ts = SH._upload(r, pm)
    gap, label, px = SH.GAP, SH.LABEL, PANEL
    views = [
        ("Raking light", dict(mode=G.MODE_LIT, light=G.RAKE_UL, intensity=G.RAKE_INTENSITY,
                              ambient=G.AMBIENT_RAKE, depth=pm.depth, shadows=True)),
        ("Lit sphere", dict(mode=G.MODE_SPHERE, light=G.KEY)),
        ("Albedo", dict(mode=G.MODE_CHANNEL, chan=G.CHAN["albedo"])),
        ("Lit from above" if pm.atlas else "Tiled 2 across (strip)" if pm.strip else "Tiled 2 x 2",
         dict(mode=G.MODE_LIT, light=G.KEY, intensity=G.KEY_INTENSITY, ambient=G.AMBIENT_KEY,
              depth=pm.depth, shadows=True, **SH.tiled(pm))),
    ]
    panels = [G.Panel(gap + i * (px + gap), label + gap, px, ts, label=t, **SH.border(pm), **kw)
              for i, (t, kw) in enumerate(views)]
    w, h = gap + len(views) * (px + gap), label + gap + px + gap
    try:
        res = r.render(w, h, panels)
    finally:
        G.SheetRenderer.release(ts)
    g = res.image[:h, :w]
    arr = np.empty((h, w, 3), np.uint8)
    arr[:] = SH.BG
    mask = g[..., 3] > 0
    arr[mask] = g[..., :3][mask]
    img = Image.fromarray(arr, "RGB")
    d = ImageDraw.Draw(img)
    font = SH._font()
    for p in panels:
        d.text((p.x, gap - 2), p.label, font=font, fill=SH.FG)
    return img


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m patina.cookbook_gen", allow_abbrev=False, description=__doc__.split("\n")[0])
    ap.add_argument("names", nargs="*", help="material names (default: all)")
    ap.add_argument("--check", action="store_true", help="only compare docs/cookbook.md with presets/")
    a = ap.parse_args(argv)
    problems = check_markdown()
    for p in problems:
        print(p, file=sys.stderr)
    if a.check:
        return 1 if problems else 0
    os.environ.setdefault("PATINA_DEVICE", "cpu")
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    names = a.names or [p.stem for p in recipe_files()]
    bad = bool(problems)
    for name in names:
        path = RECIPE_DIR / f"{name}.pat"
        pm, diags, _ = preview(path, RENDER)
        for dg in diags:
            print(f"{name}: {dg.get('code')} {dg.get('message')}", file=sys.stderr)
            bad = True
        out = IMG_DIR / f"{name}.png"
        strip(pm).save(out, optimize=True)
        cov = ", ".join(f"{L.name} {L.coverage:.1f}%" for L in pm.layers)
        print(f"wrote {out.relative_to(REPO)}" + (f"  ({cov})" if cov else ""))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
