"""Contact sheet of the spatial / height / distance nodes.

Every panel is the node's 256 px output shown tiled 2 x 2 (512 x 512 on the sheet), so a
seam shows up as a line through the middle of the panel. Values are written as they are
(0-1 to 0-255, no sRGB conversion). Lossless PNG.

    PATINA_DEVICE=cpu .venv/bin/python scripts/spatial_sheet.py [out.png]
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from patina.core.evaluator import get_evaluator
from patina.core.registry import get_registry
from patina.testing import properties as P
from patina.tex.reference import rng as R

N = 256
REG = get_registry()


def coords(n):
    u = (np.arange(n) + 0.5) / n
    return np.meshgrid(u, u, indexing="xy")


def wrapped_d2(n, cx, cy):
    U, V = coords(n)
    dx = (U - cx + 0.5) % 1.0 - 0.5
    dy = (V - cy + 0.5) % 1.0 - 0.5
    return dx * dx + dy * dy


def discs(n):
    m = np.zeros((n, n), dtype=np.float32)
    for cx, cy, r in ((0.3, 0.3, 0.12), (0.7, 0.62, 0.18), (0.03, 0.95, 0.1), (0.8, 0.15, 0.06)):
        m[wrapped_d2(n, cx, cy) < r * r] = 1.0
    return m


def domes(n):
    """Raised spherical caps (height 0-1), one across the tile corner."""
    h = np.zeros((n, n), dtype=np.float32)
    for cx, cy, r in ((0.3, 0.3, 0.15), (0.72, 0.62, 0.2), (0.03, 0.95, 0.1)):
        h = np.maximum(h, np.sqrt(np.maximum(r * r - wrapped_d2(n, cx, cy), 0.0)) / r)
    return h.astype(np.float32)


def cell_ids(n, cells=8):
    U, V = coords(n)
    i = np.floor(U * cells).astype(np.uint32)
    j = np.floor(V * cells).astype(np.uint32)
    return R.u01(R.hash2(R.hash_seed(1, 2), i, j))


def main(out_path):
    ev, _ = get_evaluator(None, spec="cpu")

    def node(name, inputs, out=None, **params):
        d = REG.lookup(name)
        r = P.run_node(ev, d, d.full_params(params), inputs, (N, N))
        return r[out or d.default_output]

    perlin = node("perlin", {}, freq=6, seed=3)
    fine = node("perlin", {}, freq=24, seed=9)
    m = discs(N)
    h = domes(N)
    colour = np.stack([perlin, fine, m * 0.8 + 0.1, np.ones_like(m)], axis=-1).astype(np.float32)
    ridged = (1.0 - np.abs(perlin * 2.0 - 1.0)).astype(np.float32)
    hgt = (0.5 * ridged + 0.5 * h).astype(np.float32)

    panels = [
        ("input: discs", m),
        ("input: perlin 6", perlin),
        ("input: domes (height)", h),
        ("input: colour", colour),
        ("height: ridged perlin + domes", hgt),
        ("offset (0.5, 0.5) discs", node("offset", {"x": m})),
        ("repeat 3, perlin", node("repeat", {"x": perlin}, count=3)),
        ("rotate90 1, discs", node("rotate90", {"x": m}, turns=1)),
        ("mirror x half, discs", node("mirror", {"x": m}, axis="x")),
        ("mirror both half, colour", node("mirror", {"x": colour}, axis="both")),
        ("directional_blur 30 deg 0.1", node("directional_blur", {"x": m}, angle=30.0, length=0.1)),
        ("slope_blur discs along perlin", node("slope_blur", {"x": m, "slope": perlin},
                                               intensity=0.05, samples=16)),
        ("sharpen 3, colour", node("sharpen", {"x": colour}, amount=3.0, radius=0.004)),
        ("erode 0.03, discs", node("erode", {"x": m}, radius=0.03)),
        ("dilate 0.03, discs", node("dilate", {"x": m}, radius=0.03)),
        ("edge_detect 0.01, discs", node("edge_detect", {"x": m}, width=0.01)),
        ("erode 0.02, colour", node("erode", {"x": colour}, radius=0.02)),
        ("distance x8, discs", np.clip(node("distance", {"mask": m}) * 8.0, 0, 1)),
        ("bevel round 0.05, discs", node("bevel", {"mask": m}, width=0.05, profile="round")),
        ("tile_random colour, 8x8 ids", node("tile_random", {"id": cell_ids(N)}, out="color")),
        ("normal gl, domes", node("normal_from_height", {"height": h}, relief=0.1)),
        ("normal dx, domes", node("normal_from_height", {"height": h}, relief=0.1, convention="dx")),
        ("normal gl, ridged+domes", node("normal_from_height", {"height": hgt}, relief=0.05)),
        ("ao, ridged+domes", node("ao", {"height": hgt}, relief=0.05)),
        ("ao, domes (relief 0.1)", node("ao", {"height": h}, relief=0.1)),
        ("curvature signed", node("curvature", {"height": hgt}, out="signed")),
        ("curvature convex", node("curvature", {"height": hgt}, out="convex")),
        ("curvature concave", node("curvature", {"height": hgt}, out="concave")),
        ("cavity", node("cavity", {"height": hgt})),
        ("normal gl of bevel linear 0.03",
         node("normal_from_height", {"height": node("bevel", {"mask": m}, width=0.03)}, relief=0.03)),
    ]
    cols, cell, label_h, gap = 5, 2 * N, 26, 8
    rows = -(-len(panels) // cols)
    sheet = Image.new("RGB", (cols * (cell + gap) + gap, rows * (cell + label_h + gap) + gap),
                      (40, 40, 40))
    draw = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.truetype("/usr/share/fonts/TTF/DejaVuSansCondensed.ttf", 18)
    except OSError:
        font = ImageFont.load_default()
    for i, (title, a) in enumerate(panels):
        a = np.asarray(a, dtype=np.float32)
        rgb = np.repeat(a[..., None], 3, axis=-1) if a.ndim == 2 else a[..., :3]
        tiled = np.tile(np.clip(rgb, 0, 1), (2, 2, 1))
        im = Image.fromarray((tiled * 255 + 0.5).astype(np.uint8), "RGB")
        x = gap + (i % cols) * (cell + gap)
        y = gap + (i // cols) * (cell + label_h + gap)
        draw.text((x, y), title, fill=(230, 230, 230), font=font)
        sheet.paste(im, (x, y + label_h))
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path)
    print(out_path, sheet.size)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "out/spatial-sheet.png")
