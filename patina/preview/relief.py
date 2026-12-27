"""``patina sheet RECIPE --mode relief``: deep relief as it stands, seen from a low angle with its true depth, beside the colour and the height of the same place.

A normal map cannot show what a displaced surface does: high parts hide what lies behind them, and on steep sides the texture is stretched. Light and
shadow are found by rays through the height field (compare.py), as in RTX Remix with displacement on."""

from __future__ import annotations

import math

import numpy as np

ABOVE = 30.0                                             # degrees above the surface from which it is seen
STEEP = 60.0                                             # degrees: here the texture is stretched to twice its length
MARK = (1.0, 0.13, 0.01)                                 # linear
GAP, LINE = 12, 24


def picture(pm, crop=None, panel: int = 640, spp: int = 24, device=None):
    """(PIL image, lines of text, numbers). pm: a PreviewMaterial. crop: (x, y, w) in texels, else the whole tile."""
    from PIL import Image, ImageDraw

    from patina.preview import compare as K
    from patina.preview.sheet import _font, mm, tile_line

    n, c = pm.size, pm.channels
    x, y, w = crop or (0, 0, n)
    slope = np.degrees(np.arccos(np.clip(c["normal"][..., 2], -1, 1)))
    steep = slope > STEEP
    here = steep[np.ix_(np.arange(y, y + w) % n, np.arange(x, x + w) % n)]
    grey = {**c, "albedo": np.full((n, n, 3), 0.35, np.float32), "roughness": np.full((n, n), 0.9, np.float32), "metallic": np.zeros((n, n), np.float32)}
    marked = {**grey, "albedo": np.where(steep[..., None], np.float32(MARK), grey["albedo"])}
    see = lambda m, above=None: K.display(K.trace(m, depth=pm.depth, crop=(x, y, w), spp=spp, above=above, device=device))  # noqa: E731
    flat = lambda a: np.take(np.take(a, np.arange(y, y + w), 0, mode="wrap"), np.arange(x, x + w), 1, mode="wrap")  # noqa: E731
    colour = flat(c["albedo"])
    colour = np.where(colour <= 0.0031308, colour * 12.92, 1.055 * np.maximum(colour, 0.0031308) ** (1 / 2.4) - 0.055)
    share, all_ = 100 * float(here.mean()), 100 * float(steep.mean())
    rows = [[("from a low angle, with its true depth", see(c, ABOVE)), ("the same in grey: the relief alone", see(grey, ABOVE)),
             (f"orange: steeper than {STEEP:.0f} degrees, {share:.1f} % here", see(marked, ABOVE))],
            [("colour alone, no light", colour), ("height: white is high", np.repeat(flat(c["height"])[..., None], 3, 2)), ("the relief from above, same light", see(grey))]]
    high = [round(panel * r[0][1].shape[0] / w) for r in rows]
    im = Image.new("RGB", (3 * panel + 4 * GAP, sum(high) + 2 * LINE + 3 * GAP), (24, 25, 27))
    d, top = ImageDraw.Draw(im), GAP
    for r, h in zip(rows, high):
        for i, (words, a) in enumerate(r):
            left = GAP + i * (panel + GAP)
            d.text((left, top), words, fill=(225, 226, 228), font=_font(14))
            im.paste(Image.fromarray(np.round(np.clip(a, 0, 1) * 255).astype(np.uint8)).resize((panel, h), Image.Resampling.LANCZOS if w > panel else Image.Resampling.NEAREST), (left, top + LINE))
        top += h + LINE + GAP
    text = [f"seen from {ABOVE:.0f} degrees above the surface, " + ("the whole tile" if crop is None else f"{w} of {n} texels across from {x},{y}")]
    if pm.tile_size:
        text.append(tile_line(pm.tile_size, n, pm.depth))
    else:
        text.append(f"the relief is {100 * pm.depth:.2f} % of the tile's width deep; material(tile_size=metres) gives it a real size")
    s = f"steeper than {STEEP:.0f} degrees: {all_:.1f} % of the tile" + (f", {share:.1f} % of what is shown" if crop else "")
    if all_ > 2:
        s += "; the texture is stretched there to twice its length and more: lean the sides (a wider bevel, smoothstep), lower relief=, or keep their colour free of fine grain"
    text.append(s)
    return im, text, {"above_deg": ABOVE, "steep_deg": STEEP, "steep_pct": round(all_, 2), "steep_here_pct": round(share, 2), "depth": pm.depth,
                      "deep": mm(pm.depth * np.ravel(pm.tile_size)[0]) if pm.tile_size else None, "crop": list(crop) if crop else None}


def rows_of(w: int, above: float) -> int:
    """How many rows of pixels a square of w texels takes when it is seen from so many degrees above."""
    return max(1, round(w * math.sin(math.radians(above))))


__all__ = ["ABOVE", "STEEP", "picture", "rows_of"]
