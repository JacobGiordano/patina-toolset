"""Contact sheet of the pattern nodes: each panel at 256 px, plus a 2 x 2 tiled copy at 1:1.

Usage: PATINA_DEVICE=cpu .venv/bin/python scripts/pattern_sheet.py [out.png]
Gray fields are shown 0..1 (sdf as 0.5 + 2 x sdf), ids as hashed colours, uv as (u, v, 0).
"""

import sys

import numpy as np
from PIL import Image, ImageDraw

from patina.core.evaluator import get_evaluator
from patina.core.registry import get_registry
from patina.testing import properties as P

PX = 256
PANELS = [
    ("waves", {"shape": "sine", "freq": (8, 0)}, "out", "waves sine (8,0)"),
    ("waves", {"shape": "triangle", "freq": (3, 2)}, "out", "waves triangle (3,2)"),
    ("waves", {"shape": "saw", "freq": (0, 6)}, "out", "waves saw (0,6)"),
    ("waves", {"shape": "square", "angle": 30.0, "cycles": 10}, "out", "waves square angle 30 cycles 10"),
    ("rings", {}, "out", "rings sine 8"),
    ("rings", {"shape": "square", "freq": 6.0, "center": (0.3, 0.3)}, "out", "rings square 6 at (0.3,0.3)"),
    ("interference", {}, "out", "interference radial"),
    ("interference", {"mode": "planar", "sources": 5, "freq": 10.0}, "out", "interference planar"),
    ("gradient", {}, "out", "gradient linear (1,0)"),
    ("gradient", {"freq": (2, 1)}, "out", "gradient linear (2,1)"),
    ("gradient", {"mode": "radial"}, "out", "gradient radial r 0.3"),
    ("shape", {"shape": "disc"}, "mask", "shape disc mask"),
    ("shape", {"shape": "rounded_rect", "size": (0.6, 0.35), "rotation": 30.0, "softness": 0.02},
     "mask", "shape rounded_rect rot 30 soft"),
    ("shape", {"shape": "polygon", "sides": 5}, "mask", "shape polygon 5"),
    ("shape", {"shape": "star", "sides": 5}, "mask", "shape star 5"),
    ("shape", {"shape": "star", "sides": 6, "size": (0.8, 0.8)}, "sdf", "shape star sdf"),
    ("shape", {"shape": "rectangle", "size": (0.9, 0.4)}, "sdf", "shape rectangle sdf"),
    ("tiles", {}, "height", "tiles height"),
    ("tiles", {"height_var": 0.5, "row_offset": 0.25}, "id", "tiles id (offset 0.25)"),
    ("tiles", {"gap": 0.01, "bevel": 0.03}, "edge", "tiles edge (bevel 0.03)"),
    ("tiles", {}, "uv", "tiles uv"),
    ("masonry", {}, "height", "masonry height"),
    ("masonry", {}, "id", "masonry id"),
    ("planks", {}, "height", "planks height"),
    ("planks", {}, "id", "planks id"),
    ("hex", {}, "height", "hex height"),
    ("hex", {"height_var": 0.4}, "id", "hex id"),
    ("weave", {}, "height", "weave height"),
    ("weave", {}, "id", "weave id"),
    ("scatter", {}, "height", "scatter disc dome"),
    ("scatter", {"evenness": 0.5, "count": 150}, "height", "scatter evenness 0.5"),
    ("scatter", {"shape": "square", "profile": "flat", "count": 120, "angle_spread": 90.0}, "height",
     "scatter square flat"),
    ("scatter", {"shape": "line", "count": 300, "size": 0.05, "profile": "cone"}, "height", "scatter line cone"),
    ("scatter", {"shape": "star", "count": 80, "size": 0.05}, "height", "scatter star"),
    ("scatter", {"combine": "add", "count": 400, "value": (0.2, 0.4)}, "height", "scatter add"),
    ("scatter", {}, "id", "scatter id"),
    ("scratches", {}, "out", "scratches default"),
    ("scratches", {"count": 300, "angle_spread": 360.0, "width": 0.004}, "out", "scratches any angle"),
]


def to_rgb(name, a, out):
    if a.dtype == np.uint32:
        h = (a.astype(np.uint64) * 2654435761) & 0xFFFFFF
        rgb = np.stack([(h >> 16) & 255, (h >> 8) & 255, h & 255], -1).astype(np.uint8)
        rgb[a == 0] = 0
        return rgb
    if a.ndim == 3:
        rgb = np.concatenate([a[..., :2], np.zeros_like(a[..., :1])], -1)
    else:
        if out == "sdf":
            a = 0.5 + 2.0 * a
        rgb = np.repeat(a[..., None], 3, -1)
    return (np.clip(rgb, 0, 1) * 255 + 0.5).astype(np.uint8)


def main(path):
    ev, _ = get_evaluator(None, spec="cpu")
    reg = get_registry()
    cell_w, cell_h = PX * 3 + 30, PX * 2 + 24
    cols = 2
    rows = -(-len(PANELS) // cols)
    sheet = Image.new("RGB", (cols * cell_w, rows * cell_h), (40, 40, 40))
    draw = ImageDraw.Draw(sheet)
    for k, (name, params, out, label) in enumerate(PANELS):
        d = reg.lookup(name)
        a = P.run_node(ev, d, d.full_params(params), {}, (PX, PX))[out]
        rgb = to_rgb(name, a, out)
        x0, y0 = (k % cols) * cell_w + 5, (k // cols) * cell_h + 20
        draw.text((x0, y0 - 16), label, fill=(230, 230, 230))
        sheet.paste(Image.fromarray(rgb), (x0, y0))
        sheet.paste(Image.fromarray(np.tile(rgb, (2, 2, 1))), (x0 + PX + 15, y0))
    sheet.save(path)
    print(path, sheet.size)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "out/patterns-sheet.png")
