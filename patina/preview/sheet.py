"""Texture sheet: layout, labels and the readout strip.

Material sheet (4 columns of square panels, then the readout strip):

    row 1  raking light from the upper left | raking light from the lower right | lit sphere | tiled 2 x 2
    row 2  albedo | normal | roughness | metallic
    row 3  height | ambient occlusion | emissive (only when the material glows)

Field sheet (a recipe without material(...)): the field, the field tiled 2 x 2, and for a Gray
field a raking-light view that treats it as a height.

A/B sheet of two materials: two rows per side (raking light, sphere, tiled 2 x 2, albedo; then
roughness, metallic, height, normal) and a row of difference views (albedo, height, roughness, normal
angle) with the per-channel delta statistics below. Fields: one row per side.

The pixels come from patina.preview.gpu in one submit; this module only places panels, draws the
labels with Pillow's bundled font (deterministic) and writes the text.
"""

from __future__ import annotations

import sys
import time
from dataclasses import dataclass, field

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from patina.preview import gpu as G
from patina.preview import stats as S
from patina.preview.material import PreviewMaterial

COLS = 4
GAP = 8
LABEL = 20
FONT_SIZE = 13
LINE = 17
BG = (24, 24, 26)
FG = (226, 226, 222)
DIM = (150, 150, 150)
WARN = (240, 190, 90)
ERR = (240, 110, 100)
FIELD_DEPTH = 0.02   # "lit as height" view of a Gray field: one unit = 2% of the tile width

CHANNEL_TITLES = {
    "albedo": "Albedo (colour)", "normal": "Normal (+Y down, DirectX)", "roughness": "Roughness",
    "metallic": "Metallic", "height": "Height", "ao": "Ambient occlusion", "emissive": "Emissive (glow)",
    "opacity": "Opacity",
}


@dataclass
class SheetResult:
    image: Image.Image
    lines: list[tuple[str, tuple]]          # readout text lines with their colour (unwrapped)
    report: dict                             # JSON form (stats, layers, warnings, timings)
    timings: dict = field(default_factory=dict)

    @property
    def text(self) -> str:
        return "\n".join(t for t, _ in self.lines)


def _font(size: int = FONT_SIZE):
    return ImageFont.load_default(size=size)


def panel_size(width: int) -> int:
    return (width - (COLS + 1) * GAP) // COLS


def one_to_one_width(size: int) -> int:
    """Sheet width whose panels are exactly ``size`` pixels: one texel per pixel."""
    return COLS * size + (COLS + 1) * GAP


def _texel_exact(panels) -> None:
    """One sample per pixel at the texel centre for the flat panels (1:1 view): no supersampling blur.
    The sphere and the 2 x 2 tiling are not 1:1 views and keep theirs."""
    for p, _ in panels:
        if p.mode != G.MODE_SPHERE and p.tiles == 1:
            p.ss = 1


def _cell(col: int, row: int, px: int, top: int = 0) -> tuple[int, int]:
    """Top-left of the image area of grid cell (col, row)."""
    return GAP + col * (px + GAP), top + GAP + row * (px + LABEL + GAP) + LABEL


# --------------------------------------------------------------------------- panel lists


def material_panels(pm: PreviewMaterial, ts: G.TexSet, px: int, row0: int = 0,
                    prefix: str = "") -> list[tuple[G.Panel, str]]:
    lo, hi = ts.lo, ts.hi
    dep = pm.depth
    out = []

    def add(col, row, title, **kw):
        x, y = _cell(col, row0 + row, px)
        out.append((G.Panel(x, y, px, ts, label=f"{prefix}{title}", **border(pm), **kw), prefix + title))

    add(0, 0, "Raking light from the upper left", mode=G.MODE_LIT, light=G.RAKE_UL,
        intensity=G.RAKE_INTENSITY, ambient=G.AMBIENT_RAKE, depth=dep, shadows=True)
    add(1, 0, "Raking light from the lower right", mode=G.MODE_LIT, light=G.RAKE_LR,
        intensity=G.RAKE_INTENSITY, ambient=G.AMBIENT_RAKE, depth=dep, shadows=True)
    add(2, 0, "Lit sphere", mode=G.MODE_SPHERE, light=G.KEY, depth=dep, shadows=True)
    add(3, 0, tiled_title(pm), mode=G.MODE_LIT, light=G.KEY,
        intensity=G.KEY_INTENSITY, ambient=G.AMBIENT_KEY, depth=dep, shadows=True, **tiled(pm))
    for col, ch in enumerate(("albedo", "normal", "roughness", "metallic")):
        add(col, 1, CHANNEL_TITLES[ch], mode=G.MODE_CHANNEL, chan=G.CHAN[ch])
    add(0, 2, "Height", mode=G.MODE_CHANNEL, chan=G.CHAN["height"], lo=lo, hi=hi)
    add(1, 2, CHANNEL_TITLES["ao"], mode=G.MODE_CHANNEL, chan=G.CHAN["ao"])
    col = 2
    if "emissive" not in pm.derived and float(np.max(pm.channels["emissive"])) > 0.0:
        add(col, 2, CHANNEL_TITLES["emissive"], mode=G.MODE_CHANNEL, chan=G.CHAN["emissive"])
        col += 1
    if "opacity" in pm.channels and float(np.min(pm.channels["opacity"])) < 0.999:
        add(col, 2, CHANNEL_TITLES["opacity"], mode=G.MODE_CHANNEL, chan=G.CHAN["opacity"])
    return out


def tiled(pm: PreviewMaterial) -> dict:
    """What the tiled view repeats: 2 x 2, 2 across for a strip, nothing for an atlas (tile="none")."""
    return dict(tiles=1 if pm.atlas else 2)


def border(pm: PreviewMaterial) -> dict:
    """Which sides of the picture end there, for every panel: no shadow or slope comes in from the opposite side."""
    return dict(strip=pm.strip, atlas=pm.atlas)


def tiled_title(pm: PreviewMaterial, short: bool = False) -> str:
    """Title of the tiled view: 2 x 2, or 2 across for a strip (tile="x", repeats across only)."""
    if short:
        return "lit from above" if pm.atlas else "tiled 2 across" if pm.strip else "tiled 2 x 2"
    if pm.atlas:
        return ATLAS_TITLE
    if pm.strip:
        return STRIP_TILED_TITLE
    return "Tiled 2 x 2 (look for seams)"


STRIP_TILED_TITLE = "Tiled 2 across (a strip: no repeat down)"
ATLAS_TITLE = "Lit from above (an atlas: nothing repeats)"


# panel keys for `patina sheet --panels` (a strip of chosen panels at 1:1, optionally cropped)
PANEL_KEYS = {
    "rake_ul": "Raking light from the upper left", "rake_lr": "Raking light from the lower right",
    "sphere": "Lit sphere", "tiled": "Tiled 2 x 2 (look for seams)",
    "albedo": CHANNEL_TITLES["albedo"], "normal": CHANNEL_TITLES["normal"], "roughness": CHANNEL_TITLES["roughness"],
    "metallic": CHANNEL_TITLES["metallic"], "height": "Height", "ao": CHANNEL_TITLES["ao"],
    "emissive": CHANNEL_TITLES["emissive"], "opacity": CHANNEL_TITLES["opacity"],
}
CROP_PANELS = ("rake_ul", "albedo", "roughness", "height")   # --crop without --panels
MAX_STRIP_WIDTH = 8192


def strip_width(n: int, size: int) -> int:
    """Width of a strip of ``n`` panels of ``size`` pixels."""
    return n * size + (n + 1) * GAP


def _field_display(ftype: str, a: np.ndarray) -> tuple[int, int]:
    if a.dtype.kind == "u":
        return G.MODE_NEAREST, 0
    if ftype in ("Vec2", "Vec3"):
        return G.MODE_CHANNEL, G.CHAN["vector"]
    if a.ndim == 3:
        return G.MODE_CHANNEL, G.CHAN["color"]
    return G.MODE_CHANNEL, G.CHAN["gray"]


def field_panels(pm: PreviewMaterial, ts: G.TexSet, px: int, row0: int = 0,
                 prefix: str = "") -> list[tuple[G.Panel, str]]:
    a = pm.field
    mode, chan = _field_display(pm.field_type, a)
    rng = "" if (ts.lo, ts.hi) == (0.0, 1.0) else f", shown {ts.lo:.3g}..{ts.hi:.3g}"
    out = []

    def add(col, title, **kw):
        x, y = _cell(col, row0, px)
        out.append((G.Panel(x, y, px, ts, label=prefix + title, **border(pm), **kw), prefix + title))

    add(0, f"{pm.name} ({pm.field_type}{rng})", mode=mode, chan=chan, lo=ts.lo, hi=ts.hi)
    add(1, tiled_title(pm), mode=mode, chan=chan, lo=ts.lo, hi=ts.hi, **tiled(pm))
    if a.ndim == 2 and a.dtype.kind == "f":
        add(2, "Lit as a height (raking light, upper left)", mode=G.MODE_LIT, light=G.RAKE_UL,
            intensity=G.RAKE_INTENSITY, ambient=G.AMBIENT_RAKE, depth=FIELD_DEPTH, shadows=True)
    return out


def _upload(r: G.SheetRenderer, pm: PreviewMaterial) -> G.TexSet:
    if pm.kind == "material":
        layers, lo, hi = G.material_layers(pm)
    else:
        layers, lo, hi = G.field_layers(pm.field, pm.field_type)
    return r.upload(layers, lo, hi)


# --------------------------------------------------------------------------- readout text


def _fmt(x: float) -> str:
    return f"{x:.3g}" if abs(x) >= 1e-3 or x == 0 else f"{x:.1e}"


def _comp_text(c: dict) -> str:
    return f"{_fmt(c['min'])}..{_fmt(c['max'])} mean {_fmt(c['mean'])}"


def _clip_pct(st: dict) -> float:
    return max((c.get("clipped_low_pct", 0.0) + c.get("clipped_high_pct", 0.0))
               for c in st["components"].values())


def channel_lines(pm: PreviewMaterial, st: dict) -> list[str]:
    lines = []
    for name in ("albedo", "roughness", "metallic", "height", "ao", "emissive", "opacity", "normal"):
        if name not in st:
            continue
        s = st[name]
        comps = s["components"]
        if name == "normal":
            z = comps["z"]
            body = f"z {_comp_text(z)}"
        elif name == "height":
            lo, hi = pm.height_range
            body = (f"{_comp_text(comps[''])}  (raw {_fmt(lo)}..{_fmt(hi)}, full range = "
                    f"{100 * pm.depth:.2f}% of the tile width deep)")
        elif all(c["min"] == c["max"] for c in comps.values()):
            vals = [c["min"] for c in comps.values()]
            body = ("0 everywhere" if not any(vals) else
                    " / ".join(_fmt(v) for v in vals) + " everywhere")
        elif len(comps) > 1:
            body = "  ".join(f"{k} {_comp_text(c)}" for k, c in comps.items())
        else:
            body = _comp_text(comps[""])
        if name in ("albedo", "roughness"):  # 0 or 1 is normal for metallic, ao, emissive
            body += f"  clipped {_clip_pct(s):.1f}%"
        if s.get("default"):
            body = "not set by the recipe (default" + (", derived from height)" if name == "normal" else ")")
        lines.append(f"  {name:<10} {body}")
    if pm.tile_size:
        lines.append("  " + tile_line(pm.tile_size, pm.size, pm.depth))
    if pm.strip:
        lines.append("  strip (tile=\"x\"): repeats across, not down; the top and bottom edge are the wall's ends")
    if pm.atlas:
        lines.append("  atlas (tile=\"none\"): nothing repeats, no filter reads across a border")
    return lines


def mm(metres: float) -> str:
    """A length in metres for a readout: mm under 1 m, else m."""
    return f"{metres * 1000:.3g} mm" if metres < 1 else f"{metres:.3g} m"


def tile_line(tile_size, size: int, depth: float | None = None) -> str:
    """'tile 2 m across: one texel = 3.91 mm at 512 px; relief range = 24 mm deep'. ``tile_size`` is metres
    across, or (across, down) for a square texture mapped to a non-square area."""
    from patina.core.explain import tile_dims

    w, h = tile_dims(tile_size)
    if abs(w - h) <= 1e-9 * w:
        t = f"tile {mm(w)} across (tile_size): one texel = {mm(w / size)} at {size} px"
    else:
        r = h / w
        t = (f"tile {mm(w)} across x {mm(h)} down (tile_size): one texel = {mm(w / size)} across, "
             f"{mm(h / size)} down at {size} px; the square texture is stretched {r:.3g}x "
             f"{'down' if r > 1 else 'across'} where it is mapped: a length down is a fraction of the "
             f"{mm(h)} height (counts down, like tiles count=(x, y), from the height), and round marks and "
             f"noise come out {max(r, 1 / r):.3g}x {'taller' if r > 1 else 'wider'}")
    if depth:
        t += f"; the full height range is {mm(depth * w)} deep"
    return t


def field_lines(pm: PreviewMaterial, st: dict) -> list[str]:
    if "components" not in st:
        return [f"  {pm.name}: {st.get('distinct_ids', 0)} distinct ids, {st.get('zero_pct', 0):.1f}% id 0"]
    lines = []
    for k, c in st["components"].items():
        lab = k or pm.name
        line = f"  {lab:<10} {_comp_text(c)}  p1 {_fmt(c['p1'])}  p99 {_fmt(c['p99'])}"
        if "clipped_low_pct" in c:
            line += f"  at 0: {c['clipped_low_pct']:.1f}%  at 1: {c['clipped_high_pct']:.1f}%"
            if c["outside_0_1_pct"]:
                line += f"  outside 0..1: {c['outside_0_1_pct']:.1f}%"
        lines.append(line)
    return lines


def _pct(x: float) -> str:
    x = float(x)
    return f"{x:.1f}%" if x >= 0.1 or x == 0 else f"{x:.2f}%" if x >= 0.01 else "<0.01%"


def soft_share(coverage, over_half) -> bool:
    """A soft mask: its mean strength (covers) and the share where it is over half differ clearly."""
    if over_half is None:
        return False
    c, h = float(coverage), float(over_half)
    return abs(c - h) > max(0.5, 0.2 * max(c, h))


def layer_lines(pm: PreviewMaterial, tag: str = "") -> list[str]:
    """``Layer coverage``: per layer its mean strength over the tile (covers), the share where it is
    over half when the mask is soft, and where it is the uppermost layer showing (on top: nothing later
    covers it; with the base's share these add up to 100%)."""
    if not pm.layers:
        return []
    parts = []
    if pm.base_on_top is not None:
        parts.append(f"base on top {_pct(pm.base_on_top)}")
    for L in pm.layers:
        t = f"{L.name} covers {_pct(L.coverage)}"
        if soft_share(L.coverage, L.extra.get("over_half")):
            t += f" (soft: over half on {_pct(L.extra['over_half'])})"
        on_top = L.extra.get("on_top")
        if on_top is not None:
            t += f", on top {_pct(on_top)}"
        elif L.visible is not None:
            t += f" (visible {float(L.visible):.1f}%)"
        if L.extra.get("small"):
            t += " (small)"
        parts.append(t)
    head = f"{tag}Layer coverage (share of the tile; covers = mean strength; on top = nothing later covers it): "
    return [head + " | ".join(parts)] + [f"{tag}Note: {n}" for n in pm.notes]


def _layer_json(pm: PreviewMaterial) -> list[dict]:
    out = [{"name": L.name, "coverage_pct": L.coverage, "visible_pct": L.visible,
            **({"on_top_pct": L.extra["on_top"]} if L.extra.get("on_top") is not None else {}),
            **({"over_half_pct": L.extra["over_half"]} if L.extra.get("over_half") is not None else {}),
            **({"small": True} if L.extra.get("small") else {})} for L in pm.layers]
    if pm.layers and pm.base_on_top is not None:
        out.insert(0, {"name": "base", "on_top_pct": pm.base_on_top})
    return out


def diag_lines(diags: list[dict]) -> list[tuple[str, tuple]]:
    out = []
    for d in diags:
        col = ERR if d["code"].startswith("E") else (WARN if d["code"].startswith("W") else DIM)
        node = f" (node {d['node']})" if d.get("node") else ""
        out.append((f"{d['code']}{node} {d['message']}", col))
        if d.get("hint"):
            out.append((f"      {d['hint']}", DIM))
    return out


def timing_lines(timings: dict, node_timings: dict | None, node_types: dict | None,
                 top: int = 12) -> list[str]:
    parts = [f"{k} {v:.1f} ms" for k, v in timings.items() if isinstance(v, (int, float))]
    lines = ["Time: " + " | ".join(parts)] if parts else []
    if node_timings:
        items = [(k, v) for k, v in node_timings.items() if k != "total" and isinstance(v, (int, float))]
        items.sort(key=lambda kv: -kv[1])
        shown = items[:top]
        rest = sum(v for _, v in items[top:])
        txt = ", ".join(f"{k} {(node_types or {}).get(k, '')} {v:.2f}".replace("  ", " ") for k, v in shown)
        if items[top:]:
            txt += f", {len(items) - top} more {rest:.2f}"
        lines.append(f"Per-node GPU ms ({len(items)} nodes): {txt}")
    return lines


class _Additive:
    """Exact string lengths without measuring every prefix. Pillow's basic layout gives a string the sum
    of its glyph advances plus the kerning of each adjacent pair (whole multiples of 1/64 px). Once every
    adjacent pair of a string is checked to add up, ``getlength(ab) == getlength(a) + getlength(b)``
    (no kerning there), the string's length is the sum of its characters' lengths, bit for bit; a string
    with a pair that does not add up is measured by Pillow itself. Advances and pair checks are kept per
    font (a few hundred characters and pairs in all)."""

    _fonts: dict = {}

    def __init__(self, font):
        self.font = font
        self.adv: dict[str, float] = {}
        self.pair: dict[str, bool] = {}

    @classmethod
    def of(cls, font):
        """The measurer of ``font``, or None when its layout is not Pillow's basic one."""
        if getattr(font, "layout_engine", None) != ImageFont.Layout.BASIC:
            return None
        key = (font.getname(), font.size)
        m = cls._fonts.get(key)
        if m is None:
            m = cls._fonts[key] = cls(font)
        return m

    def _a(self, c: str) -> float:
        v = self.adv.get(c)
        if v is None:
            v = self.adv[c] = self.font.getlength(c)
        return v

    def length(self, s: str) -> float:
        total = 0.0
        prev = ""
        pair = self.pair
        for c in s:
            total += self._a(c)
            if prev:
                k = prev + c
                ok = pair.get(k)
                if ok is None:
                    ok = pair[k] = self.font.getlength(k) == self._a(prev) + self._a(c)
                if not ok:
                    return self.font.getlength(s)
            prev = c
        return total


def _wrap(lines: list[tuple[str, tuple]], font, width: int) -> list[tuple[str, tuple]]:
    m = _Additive.of(font)
    length = m.length if m is not None else font.getlength
    out = []
    for text, col in lines:
        if length(text) <= width:
            out.append((text, col))
            continue
        indent = "      "
        words = text.split(" ")
        cur = ""
        for w in words:
            cand = w if not cur else cur + " " + w
            if length(cand) <= width or not cur:
                cur = cand
            else:
                out.append((cur, col))
                cur = indent + w
        if cur:
            out.append((cur, col))
    return out


# --------------------------------------------------------------------------- compose


_BG_RGBA = np.array([*BG, 255], np.uint8).view(np.uint32)[0]


def _grid_image(g: np.ndarray, width: int, height: int) -> Image.Image:
    """An RGB image of ``height`` rows filled with BG, the GPU grid ``g`` (RGBA uint8) on top: texels the
    GPU left untouched (alpha 0) keep the background. One 32-bit select instead of a masked copy per
    channel (the same pixels, about three times faster at sheet size)."""
    gh = g.shape[0]
    if (sys.byteorder == "little" and g.dtype == np.uint8 and g.ndim == 3 and g.shape[2] == 4
            and g.shape[1] == width and g.flags.c_contiguous):
        u = g.view(np.uint32)[..., 0]
        top = np.where((u >> 24) == 0, _BG_RGBA, u).astype(np.uint32, copy=False)
        img = Image.new("RGB", (width, height), BG)
        img.paste(Image.frombuffer("RGBA", (width, gh), top, "raw", "RGBA", 0, 1).convert("RGB"), (0, 0))
        return img
    arr = np.empty((height, width, 3), np.uint8)
    arr[:] = BG
    np.copyto(arr[:gh], g[..., :3], where=g[..., 3:4] > 0)  # untouched texels keep the background
    return Image.fromarray(arr, "RGB")


def _compose(gpu_img: np.ndarray, titles: list[tuple[int, int, str]], lines, width: int,
             grid_h: int) -> tuple[Image.Image, list]:
    font = _font()
    lines = _wrap(lines, font, width - 2 * GAP)
    text_h = GAP + LINE * len(lines) + GAP
    img = _grid_image(gpu_img[:grid_h], width, grid_h + text_h)
    d = ImageDraw.Draw(img)
    for x, y, t in titles:
        d.text((x, y - LABEL + 3), t, font=font, fill=FG)
    d.line([(GAP, grid_h), (width - GAP, grid_h)], fill=(60, 60, 64))
    for i, (t, col) in enumerate(lines):
        d.text((GAP, grid_h + GAP + i * LINE), t, font=font, fill=col)
    return img, lines


def _fit_title(font, text: str, px: int) -> str:
    if font.getlength(text) <= px:
        return text
    while text and font.getlength(text + "...") > px:
        text = text[:-1]
    return text + "..."


def render_sheet(pm: PreviewMaterial, *, width: int = 1536, title: str = "", adapter: str = "",
                 diags: list[dict] | None = None, timings: dict | None = None,
                 node_timings: dict | None = None, node_types: dict | None = None,
                 profile: bool = False, renderer: G.SheetRenderer | None = None,
                 one_to_one: bool = False, panels: list[str] | None = None,
                 crop: tuple[int, int, int, int] | None = None,
                 hdri: str | None = None) -> SheetResult:
    """One PNG-ready sheet of a material or a field. ``diags``: diagnostics so far (compile,
    evaluator, node warnings); the preview's own checks are added here. ``one_to_one``: the width
    must be ``one_to_one_width(size)``; flat panels then show one texel per pixel.

    ``panels`` (material only; keys of ``PANEL_KEYS``): instead of the full sheet, one row of just
    these panels, each ``pm.size`` pixels (1:1; ``width`` is ignored). ``crop`` = (x, y, w, h) in
    texels: each panel cut to that region, so a 1:1 look at a 2048 render stays small."""
    if panels is not None or crop is not None:
        return _render_strip(pm, list(panels or CROP_PANELS), crop, title=title, adapter=adapter, diags=diags,
                             timings=timings, renderer=renderer, hdri=hdri)
    t0 = time.perf_counter()
    r = renderer or G.renderer()
    px = panel_size(width)
    if px < 32:
        raise ValueError("sheet width too small")
    if pm.kind == "material":
        st = S.material_stats(pm)
        own = S.nonfinite_errors(pm) + S.material_warnings(pm)
    else:
        st = S.field_stats(pm.field, pm.field_type)
        own = []
    diags = list(diags or []) + own
    ts = _upload(r, pm)
    try:
        panels = material_panels(pm, ts, px) if pm.kind == "material" else field_panels(pm, ts, px)
        if one_to_one:
            if px != pm.size:
                raise ValueError(f"one_to_one needs width {one_to_one_width(pm.size)}")
            _texel_exact(panels)
        rows = 3 if pm.kind == "material" else 1
        grid_h = GAP + rows * (px + LABEL + GAP)
        t1 = time.perf_counter()
        res = r.render(width, grid_h, [p for p, _ in panels], profile=profile, hdri=hdri)
    finally:
        G.SheetRenderer.release(ts)
    t2 = time.perf_counter()
    font = _font()
    titles = [(p.x, p.y, _fit_title(font, t, p.px)) for p, t in panels]

    tim = dict(timings or {})
    tim["sheet"] = (t2 - t1) * 1e3
    if res.timings:
        tim["sheet GPU"] = sum(res.timings.values())
    lines: list[tuple[str, tuple]] = []
    head = f"{title}   {pm.size} x {pm.size}" + (f"   device: {adapter}" if adapter else "") + \
        ("   panels at 1:1 (one texel per pixel; sphere and 2 x 2 tiling excepted)" if one_to_one else "")
    lines.append((head, FG))
    if pm.kind == "material":
        lines.append(("Channels (min..max, mean; clipped = share of texels stuck at exactly 0 or 1):", DIM))
        lines += [(t, FG) for t in channel_lines(pm, st)]
        lines += [(t, FG) for t in layer_lines(pm)]
    else:
        lines.append((f"Field '{pm.name}' ({pm.field_type}):", DIM))
        lines += [(t, FG) for t in field_lines(pm, st)]
    if diags:
        lines += diag_lines(diags)
    else:
        lines.append(("No warnings.", DIM))
    t3 = time.perf_counter()
    tim["layout"] = (t3 - t2) * 1e3 + (t1 - t0) * 1e3
    lines += [(t, DIM) for t in timing_lines(tim, node_timings if profile else None, node_types)]
    img, _ = _compose(res.image, titles, lines, width, grid_h)
    tim["sheet total"] = (time.perf_counter() - t0) * 1e3
    report = {
        "kind": pm.kind, "size": pm.size, "sheet_size": [img.width, img.height], "device": adapter,
        "one_to_one": bool(one_to_one),
        "stats": st, "panels": [t for _, t in panels],
        "layers": _layer_json(pm), "notes": list(pm.notes),
        "diagnostics": diags, "timings_ms": {k: round(v, 3) for k, v in tim.items()},
    }
    if pm.kind == "material":
        report["depth"] = pm.depth
        report["height_range"] = list(pm.height_range)
        report["defaults"] = sorted(pm.derived)
    if profile:
        report["panel_gpu_ms"] = {k: round(v, 4) for k, v in res.timings.items()}
    return SheetResult(img, lines, report, tim)


def _render_strip(pm: PreviewMaterial, keys: list[str], crop, *, title: str, adapter: str, diags, timings,
                  renderer, hdri: str | None = None) -> SheetResult:
    """A row of chosen panels at 1:1 (one texel per pixel; the sphere and the 2 x 2 tiling are not
    1:1 views), optionally each cut to ``crop`` = (x, y, w, h) texels."""
    if pm.kind != "material":
        raise ValueError("panels: only a material sheet has named panels")
    bad = [k for k in keys if k not in PANEL_KEYS]
    if bad or not keys:
        raise ValueError(f"unknown panel(s) {', '.join(bad) or '(none)'}; panels: {', '.join(PANEL_KEYS)}")
    keys = list(dict.fromkeys(keys))
    px = pm.size
    if crop is not None:
        cx, cy, cw, ch = (int(v) for v in crop)
        if cw < 8 or ch < 8 or cx < 0 or cy < 0 or cx + cw > px or cy + ch > px:
            raise ValueError(f"crop ({cx}, {cy}, {cw}, {ch}) must lie inside the {px} x {px} texture, at least 8 "
                             f"texels wide and high")
    full_w = strip_width(len(keys), px)
    if full_w > MAX_STRIP_WIDTH:
        raise ValueError(f"{len(keys)} panels of {px} px are {full_w} px wide (at most {MAX_STRIP_WIDTH}); "
                         f"choose fewer panels or a smaller size")
    t0 = time.perf_counter()
    r = renderer or G.renderer()
    st = S.material_stats(pm)
    own = S.nonfinite_errors(pm) + S.material_warnings(pm)
    diags = list(diags or []) + own
    ts = _upload(r, pm)
    try:
        allp = {t: p for p, t in material_panels(pm, ts, px)}
        allp[PANEL_KEYS["tiled"]] = allp[tiled_title(pm)]     # the tiled view of a strip or an atlas answers to the same key
        if "emissive" in keys and PANEL_KEYS["emissive"] not in allp:
            x, y = _cell(0, 0, px)
            allp[PANEL_KEYS["emissive"]] = G.Panel(x, y, px, ts, mode=G.MODE_CHANNEL, chan=G.CHAN["emissive"],
                                                    label=PANEL_KEYS["emissive"])
        if "opacity" in keys and PANEL_KEYS["opacity"] not in allp:
            x, y = _cell(0, 0, px)
            allp[PANEL_KEYS["opacity"]] = G.Panel(x, y, px, ts, mode=G.MODE_CHANNEL, chan=G.CHAN["opacity"],
                                                   label=PANEL_KEYS["opacity"])
        chosen = []
        for i, k in enumerate(keys):
            p = allp[PANEL_KEYS[k]]
            p.x, p.y = _cell(i, 0, px)
            chosen.append((p, PANEL_KEYS[k]))
        _texel_exact(chosen)
        grid_h = GAP + (px + LABEL + GAP)
        t1 = time.perf_counter()
        res = r.render(full_w, grid_h, [p for p, _ in chosen], hdri=hdri)
    finally:
        G.SheetRenderer.release(ts)
    t2 = time.perf_counter()
    img_arr = res.image
    if crop is not None:
        cx, cy, cw, ch = (int(v) for v in crop)
        w2 = strip_width(len(chosen), cw)
        h2 = GAP + ch + LABEL + GAP
        out = np.zeros((h2, w2, 4), np.uint8)
        moved = []
        for i, (p, t) in enumerate(chosen):
            x2, y2 = GAP + i * (cw + GAP), GAP + LABEL
            out[y2:y2 + ch, x2:x2 + cw] = img_arr[p.y + cy:p.y + cy + ch, p.x + cx:p.x + cx + cw]
            moved.append((x2, y2, cw, t))
        img_arr, width, grid_h = out, w2, h2
        where = f"texels x {cx}..{cx + cw}, y {cy}..{cy + ch} of {px}"
    else:
        moved = [(p.x, p.y, px, t) for p, t in chosen]
        width = full_w
        where = f"whole {px} x {px} texture"
    font = _font()
    titles = [(x, y, _fit_title(font, t, w)) for x, y, w, t in moved]
    head = f"{title}   {px} x {px}   1:1 panels ({where})" + (f"   device: {adapter}" if adapter else "")
    lines: list[tuple[str, tuple]] = [(head, FG)]
    full = list(lines)
    full.append(("Channels (min..max, mean; clipped = share of texels stuck at exactly 0 or 1):", DIM))
    full += [(t, FG) for t in channel_lines(pm, st)]
    full += [(t, FG) for t in layer_lines(pm)]
    full += diag_lines(diags) if diags else [("No warnings.", DIM)]
    # the warnings themselves, not just their count: a crop sheet is often the only picture looked at
    lines += diag_lines(diags) if diags else [("No warnings.", DIM)]
    img, _ = _compose(img_arr, titles, lines, width, grid_h)
    tim = dict(timings or {})
    tim["sheet"] = (t2 - t1) * 1e3
    tim["sheet total"] = (time.perf_counter() - t0) * 1e3
    report = {"kind": "panels", "size": px, "sheet_size": [img.width, img.height], "device": adapter,
              "one_to_one": True, "panels": [t for _, _, _, t in moved], "panel_keys": keys,
              "crop": list(crop) if crop is not None else None,
              "stats": st, "layers": _layer_json(pm), "notes": list(pm.notes), "diagnostics": diags,
              "depth": pm.depth, "height_range": list(pm.height_range),
              "timings_ms": {k: round(v, 3) for k, v in tim.items()}}
    return SheetResult(img, full, report, tim)


# --------------------------------------------------------------------------- A/B


AB_CHANNELS = ("albedo", "height", "roughness", "normal", "metallic", "ao", "emissive")


def _ab_rows(a: PreviewMaterial, b: PreviewMaterial) -> int:
    """Rows per side of an A/B sheet: two for materials (lit views and albedo, then roughness,
    metallic, height and normal), one for fields."""
    return 2 if a.kind == "material" and b.kind == "material" else 1


def _ab_side_panels(pm, ts, px, row, tag, rows: int = 1) -> list[tuple[G.Panel, str]]:
    out = []

    def add(col, title, r=0, **kw):
        x, y = _cell(col, row + r, px)
        out.append((G.Panel(x, y, px, ts, label=f"{tag}: {title}", **border(pm), **kw), f"{tag}: {title}"))

    if pm.kind == "material":
        add(0, "raking light, upper left", mode=G.MODE_LIT, light=G.RAKE_UL, intensity=G.RAKE_INTENSITY,
            ambient=G.AMBIENT_RAKE, depth=pm.depth, shadows=True)
        add(1, "lit sphere", mode=G.MODE_SPHERE, light=G.KEY, depth=pm.depth, shadows=True)
        add(2, tiled_title(pm, short=True), mode=G.MODE_LIT, light=G.KEY,
            intensity=G.KEY_INTENSITY, ambient=G.AMBIENT_KEY, depth=pm.depth, shadows=True, **tiled(pm))
        add(3, "albedo", mode=G.MODE_CHANNEL, chan=G.CHAN["albedo"])
        if rows > 1:
            # height on the material's own range, so A and B each show their full relief
            add(0, "roughness", 1, mode=G.MODE_CHANNEL, chan=G.CHAN["roughness"])
            add(1, "metallic", 1, mode=G.MODE_CHANNEL, chan=G.CHAN["metallic"])
            add(2, "height", 1, mode=G.MODE_CHANNEL, chan=G.CHAN["height"], lo=ts.lo, hi=ts.hi)
            add(3, "normal", 1, mode=G.MODE_CHANNEL, chan=G.CHAN["normal"])
    else:
        mode, chan = _field_display(pm.field_type, pm.field)
        add(0, pm.name, mode=mode, chan=chan, lo=ts.lo, hi=ts.hi)
        add(1, tiled_title(pm, short=True), mode=mode, chan=chan, lo=ts.lo, hi=ts.hi, **tiled(pm))
        if pm.field.ndim == 2 and pm.field.dtype.kind == "f":
            add(2, "lit as a height", mode=G.MODE_LIT, light=G.RAKE_UL, intensity=G.RAKE_INTENSITY,
                ambient=G.AMBIENT_RAKE, depth=FIELD_DEPTH, shadows=True)
    return out


def ab_deltas(a: PreviewMaterial, b: PreviewMaterial) -> dict[str, dict]:
    if a.kind == "field" or b.kind == "field":
        fa, fb = a.channels.get("field"), b.channels.get("field")
        if fa is None or fb is None or fa.shape != fb.shape:
            return {}
        if fa.dtype.kind == "u" or fb.dtype.kind == "u":
            return {"field": {"changed_pct": S._r(100 * float(np.mean(fa != fb)), 3), "unit": "ids"}}
        return {"field": S.delta_stats(fa, fb, "field")}
    return {c: S.delta_stats(a.channels[c], b.channels[c], c) for c in AB_CHANNELS
            if c in a.channels and c in b.channels}


def render_ab(a: PreviewMaterial, b: PreviewMaterial, *, width: int = 1536, title_a: str = "A",
              title_b: str = "B", adapter: str = "", diags_a=None, diags_b=None,
              timings: dict | None = None, profile: bool = False,
              renderer: G.SheetRenderer | None = None, one_to_one: bool = False,
              hdri: str | None = None) -> SheetResult:
    """Side-by-side sheet: row A, row B, then difference views and per-channel delta stats."""
    if a.size != b.size:
        raise ValueError("A and B must be evaluated at the same size")
    t0 = time.perf_counter()
    r = renderer or G.renderer()
    px = panel_size(width)
    deltas = ab_deltas(a, b)
    diff_maps: list[tuple[str, np.ndarray, str]] = []
    if a.kind == "material" and b.kind == "material":
        for c, lab in (("albedo", "albedo"), ("height", "height"), ("roughness", "roughness"),
                       ("normal", "normal angle")):
            diff_maps.append((c, S.delta_map(a.channels[c], b.channels[c], c), lab))
    elif "field" in deltas and deltas["field"].get("unit") != "ids":
        diff_maps.append(("field", S.delta_map(a.field, b.field, "field"), "field"))
    tsa, tsb = _upload(r, a), _upload(r, b)
    diff_sets = []
    try:
        rows_side = _ab_rows(a, b)
        panels = (_ab_side_panels(a, tsa, px, 0, "A", rows_side)
                  + _ab_side_panels(b, tsb, px, rows_side, "B", rows_side))
        diff_row = 2 * rows_side
        for col, (c, dm, lab) in enumerate(diff_maps):
            hi = float(dm.max()) or 1.0
            ts = r.upload(G.field_layers(dm, "Gray")[0], 0.0, hi)
            diff_sets.append(ts)
            x, y = _cell(col, diff_row, px)
            unit = " deg" if c == "normal" else ""
            t = f"Difference: {lab} (black 0, yellow {hi:.3g}{unit})"
            panels.append((G.Panel(x, y, px, ts, mode=G.MODE_CHANNEL, chan=G.CHAN["diff"], lo=0.0,
                                   hi=hi, label=f"diff {c}"), t))
        if one_to_one:
            if px != a.size:
                raise ValueError(f"one_to_one needs width {one_to_one_width(a.size)}")
            _texel_exact(panels)
        rows = diff_row + (1 if diff_maps else 0)
        grid_h = GAP + rows * (px + LABEL + GAP)
        t1 = time.perf_counter()
        res = r.render(width, grid_h, [p for p, _ in panels], profile=profile, hdri=hdri)
    finally:
        G.SheetRenderer.release(tsa, tsb, *diff_sets)
    t2 = time.perf_counter()
    own_a = S.nonfinite_errors(a) + (S.material_warnings(a) if a.kind == "material" else [])
    own_b = S.nonfinite_errors(b) + (S.material_warnings(b) if b.kind == "material" else [])
    da = list(diags_a or []) + own_a
    db = list(diags_b or []) + own_b
    font = _font()
    titles = [(p.x, p.y, _fit_title(font, t, p.px)) for p, t in panels]
    lines: list[tuple[str, tuple]] = [
        (f"A: {title_a}   B: {title_b}   {a.size} x {a.size}" + (f"   device: {adapter}" if adapter else "")
         + ("   panels at 1:1" if one_to_one else ""), FG),
        ("Change from A to B per channel (mean |difference|, max, share of texels changed by more "
         "than 1/255, or 0.5 degrees for normals):", DIM)]
    for c, d in deltas.items():
        unit = " deg" if d.get("unit") == "degrees" else ""
        if "mean_abs" in d:
            lines.append((f"  {c:<10} mean {_fmt(d['mean_abs'])}{unit}  max {_fmt(d['max_abs'])}{unit}  "
                          f"changed {d['changed_pct']:.1f}%", FG))
        else:
            lines.append((f"  {c:<10} changed {d['changed_pct']:.1f}%", FG))
    if not deltas:
        lines.append(("  A and B have no channel in common", WARN))
    for tag, pm_, dd in (("A", a, da), ("B", b, db)):
        if pm_.kind == "material":
            lines += [(t, FG) for t in layer_lines(pm_, f"{tag}: ")]
        if dd:
            lines.append((f"Warnings of {tag}:", DIM))
            lines += diag_lines(dd)
        else:
            lines.append((f"{tag}: no warnings.", DIM))
    tim = dict(timings or {})
    tim["sheet"] = (t2 - t1) * 1e3
    tim["sheet total"] = (time.perf_counter() - t0) * 1e3
    lines += [(t, DIM) for t in timing_lines(tim, None, None)]
    img, _ = _compose(res.image, titles, lines, width, grid_h)
    report = {"kind": "ab", "size": a.size, "sheet_size": [img.width, img.height], "device": adapter,
              "a": title_a, "b": title_b, "deltas": deltas, "panels": [t for _, t in panels],
              "diagnostics_a": da, "diagnostics_b": db,
              "layers_a": _layer_json(a) if a.kind == "material" else [],
              "layers_b": _layer_json(b) if b.kind == "material" else [],
              "timings_ms": {k: round(v, 3) for k, v in tim.items()}}
    return SheetResult(img, lines, report, tim)
