"""Finished materials to start from: ``patina start NAME ORIGINAL -o FOLDER``.

A start is a recipe that already looks like its material and takes every place, colour and amount of damage from the names ``patina measure``
writes (m_skin, m_lost, m_pieces, ...). So the first picture has the layout and the colours of the original, and the work left is what is special
about this one. Each ``NAME.pat`` here begins with comment lines:

    # for:     what it is good for, in one line
    # measure: the options patina measure needs for it
    # change:  the names to turn first (any number of such lines)

``NAME.measured.pat`` holds made-up values of the same kind, so that the start also renders by itself (tests, thumbnails, a look before choosing).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent


@dataclass
class Start:
    name: str
    path: Path
    about: str
    measure: str
    change: list[str]

    def recipe(self, measured: str, repeats: str = "") -> str:
        """Its text, taking the values from the file ``measured``. repeats: which way the original does, "both", "x", "y" or "none"; the material then does so too."""
        t = self.path.read_text(encoding="utf-8").replace(f'use("{self.name}.measured.pat")', f'use("{measured}")')
        if not repeats:
            return t
        i = t.rindex("\nmaterial(") + len("\nmaterial(")
        tile = {"both": "", "x": 'tile="x", ', "none": 'tile="none", '}.get(repeats, "")                # "" = in both directions
        return t[:i] + tile + re.sub(r'tile="\w+", ', "", t[i:], count=1)


def starts() -> dict[str, Start]:
    out = {}
    for p in sorted(HERE.glob("*.pat")):
        if p.name.endswith(".measured.pat"):
            continue
        said = {"for": [], "measure": [], "change": []}
        for line in p.read_text(encoding="utf-8").splitlines():
            m = re.match(r"# (for|measure|change):\s*(.*)", line)
            if m:
                said[m[1]].append(m[2])
            elif not line.startswith("#"):
                break
        out[p.stem] = Start(p.stem, p, " ".join(said["for"]), " ".join(said["measure"]), said["change"])
    return out


OWN = """Left out, so your material goes on there: {boxes}. Draw what was there yourself and lay it on top. Before material(...):
    @pixel(units={units}, out="height frame inside")                 # places in pixels of the original
    def thing(x, y):
        e = min(min(x - {x0:g}, {x1:g} - x), min(y - {y0:g}, {y1:g} - y)) + 0.1 * fbm(x, y, 2, 2, 1, 5, 0.6)      # how far inside its edge
        frame = smoothstep(e, 0, 0.15) * (1 - smoothstep(e, 3, 3.15))
        return frame * smoothstep(e, 0, 0.6), frame, smoothstep(e, 3, 3.15)
    t = thing()
and as the last layers (heights count in the relief= of the material):
        layer("inside", surface(albedo="#4a5256", roughness=0.2, metallic=0, height=-0.8), mask=t.inside, height=replace()),
        layer("frame", surface(albedo="#d6d6cb", roughness=0.55, metallic=0, height=t.height), mask=t.frame, height=replace()),"""


def own_things(without: list, units: int) -> str:
    """How to draw what was left out of the measurement, with the place of the largest of them filled in."""
    x0, y0, x1, y1 = max(without, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
    return OWN.format(boxes="  ".join(",".join(f"{v:g}" for v in b) for b in without), units=units, x0=x0, y0=y0, x1=x1, y1=y1)


def match_level(recipe: Path, original: Path, size: int = 1024, without: list | tuple = (), area: list | tuple | None = None) -> list[float] | None:
    """Set the recipe's ``level = rgb(..)`` so that its light places and its average come as close to the original's as they can without changing a colour
    that is right already (patina/preview/tips.py, missing). What lies in ``without`` or outside ``area`` (x0, y0, x1, y1 in pixels of the original) is
    something else and does not count. Returns the new level, None if the recipe has none or does not render."""
    import numpy as np
    from PIL import Image

    from patina.core.evaluator import evaluate
    from patina.lang import compile_file
    from patina.preview.beside import stored
    from patina.preview.tips import missing

    small = lambda a: np.asarray(Image.fromarray(a).resize((256, 256), Image.Resampling.BOX), np.float32)
    im = np.asarray(Image.open(original).convert("RGB"))
    want, h, w = small(im), *im.shape[:2]
    y, x = (np.arange(256) + 0.5) / 256 * h, (np.arange(256) + 0.5) / 256 * w
    within = lambda b: ((y >= b[1]) & (y < b[3]))[:, None] & ((x >= b[0]) & (x < b[2]))
    ok = within(area) if area else np.ones((256, 256), bool)
    for b in without:
        ok = ok & ~within(b)
    if not ok.any():
        ok[:] = True
    t = recipe.read_text(encoding="utf-8")
    m = re.search(r"^(level\s*=\s*)rgb\(([^)]*)\)", t, re.M)
    res = compile_file(recipe, require_material=True) if m else None
    if not res or not res.ok:
        return None
    have = stored(np.clip(evaluate(res.ir, size=(size, size), outputs=["albedo"]).fields["albedo"][..., :3], 0, 1))
    new = np.array([float(v) for v in m[2].split(",")]) * missing(want[ok], small((have * 255 + 0.5).astype(np.uint8))[ok])[0]
    level = [round(float(v), 2) for v in new.clip(0.1, 8)]
    recipe.write_text(t[:m.start()] + f"{m[1]}rgb({', '.join(f'{v:g}' for v in level)})" + t[m.end():], encoding="utf-8")
    return level
