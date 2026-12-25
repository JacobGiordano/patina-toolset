"""The pictures of the page, drawn by Patina itself: the same maps, the same shader text (web/view.glsl), the same light.

``Drawer.draw`` makes one view of a packed material (``session.pack``); ``plan`` and ``compose`` put several of them with a line of text each
into one picture: what an agent looks at (``patina look``). Nothing is evaluated here.
"""

from __future__ import annotations

import re
import struct
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

SHADER = Path(__file__).with_name("web") / "view.glsl"
UNIFORM = re.compile(r"^uniform (\w+) ([\w, ]+);.*\n", re.M)
WIDTH = {"vec2": 2, "float": 1, "int": 1}
MAPS = {"lit": -1, "colour": 0, "normal": 1, "roughness": 2, "metal": 3, "height": 4, "shading": 5, "glow": 6, "opacity": 7}      # as in viewer.js
SHAPES = {"flat": 0, "ball": 1, "floor": 3}
BEHIND = (17, 18, 19)                     # the page's own dark grey
FIT = 24                                  # points of the screen that the page leaves free around the whole tile


@dataclass(frozen=True)
class View:
    """How the page shows a material. at: the place in the middle, as fractions of the tile. zoom: texels are not meant, but tiles: how many
    times the tile fits (1 = the whole tile fits the smaller side, 0.33 = three of them)."""

    shape: str = "flat"
    map: str = "lit"
    at: tuple[float, float] = (0.5, 0.5)
    zoom: float = 1.0
    light: tuple[float, float] = (-0.5, -0.6)
    bright: float = 0.0
    shadows: bool = True
    turn: tuple[float, float] = (0.0, 0.0)

    def but(self, **kw) -> View:
        return replace(self, **kw)


FLOOR = (0.35, 0.62)                      # looked at from the front, a little from the side, about 35 degrees down


@dataclass
class Skin:
    """The textures of one material on the graphics card."""

    info: dict
    textures: list = field(default_factory=list)


class Drawer:
    _of: dict[int, Drawer] = {}

    @classmethod
    def here(cls) -> Drawer:
        from patina.core.evaluator import get_evaluator

        device = get_evaluator()[0].device
        d = cls._of.get(id(device))
        if d is None or d.device is not device:
            d = cls._of[id(device)] = cls(device)
        return d

    def __init__(self, device):
        import wgpu

        self.device, text = device, SHADER.read_text(encoding="utf-8")
        self.plain, pics = [], []
        for kind, names in UNIFORM.findall(text):
            names = [n.strip() for n in names.split(",")]
            if kind == "sampler2D":
                pics = names
            else:
                self.plain += [(n, kind) for n in names]
        self.plain.sort(key=lambda p: -WIDTH[p[1]])                       # two at a time first: then nothing needs a gap
        head = ["#version 450", "layout(location = 0) out vec4 outColor;", "#define PIXEL gl_FragCoord.xy",
                "layout(set = 0, binding = 0) uniform Asked { " + " ".join(f"{k} {n};" for n, k in self.plain) + " };"]
        for i, n in enumerate(pics):
            head += [f"layout(set = 0, binding = {i + 1}) uniform texture2D x{n};", f"#define {n} sampler2D(x{n}, {'sAcross' if n == 'tEnv' else 'sStop' if n == 'tLut' else 'sRound'})"]
        head += [f"layout(set = 0, binding = {len(pics) + 1 + i}) uniform sampler {n};" for i, n in enumerate(("sRound", "sAcross", "sStop"))]
        frag = device.create_shader_module(label="patina view frag", code="\n".join(head) + "\n" + UNIFORM.sub("\n", text))
        vert = device.create_shader_module(label="patina view", code="""
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> { return vec4<f32>(f32((i << 1u) & 2u) * 2.0 - 1.0, f32(i & 2u) * 2.0 - 1.0, 0.0, 1.0); }
@group(0) @binding(0) var from_: texture_2d<f32>;
@group(0) @binding(1) var smooth_: sampler;
@fragment fn half(@builtin(position) p: vec4<f32>) -> @location(0) vec4<f32> { return textureSampleLevel(from_, smooth_, p.xy / vec2<f32>(max(textureDimensions(from_) / 2u, vec2<u32>(1u))), 0.0); }
""")
        make = lambda fs, entry, form: device.create_render_pipeline(  # noqa: E731
            layout=wgpu.AutoLayoutMode.auto, vertex={"module": vert, "entry_point": "vs"}, primitive={"topology": wgpu.PrimitiveTopology.triangle_list},
            fragment={"module": fs, "entry_point": entry, "targets": [{"format": form}]})
        self.view = make(frag, "main", "rgba8unorm")
        self.halve = {f: make(vert, "half", f) for f in ("rgba8unorm", "rgba8unorm-srgb", "rgba16float")}
        s = lambda u, v: device.create_sampler(address_mode_u=u, address_mode_v=v, mag_filter="linear", min_filter="linear", mipmap_filter="linear")  # noqa: E731
        self.samplers = [s("repeat", "repeat"), s("repeat", "clamp-to-edge"), s("clamp-to-edge", "clamp-to-edge")]
        self.black = self.texture(1, 1, "rgba8unorm", bytes([0, 0, 0, 255]), False)
        self.around = None

    def texture(self, w: int, h: int, form: str, data: bytes, mips: bool = True):
        import wgpu

        U, dev = wgpu.TextureUsage, self.device
        levels = max(w, h).bit_length() if mips else 1
        t = dev.create_texture(size=(w, h, 1), format=form, mip_level_count=levels, usage=U.TEXTURE_BINDING | U.COPY_DST | (U.RENDER_ATTACHMENT if mips else 0))
        dev.queue.write_texture({"texture": t}, data, {"bytes_per_row": w * (8 if "16" in form else 4)}, (w, h, 1))
        if levels > 1:
            enc, pipe = dev.create_command_encoder(), self.halve[form]
            for k in range(1, levels):
                bg = dev.create_bind_group(layout=pipe.get_bind_group_layout(0), entries=[
                    {"binding": 0, "resource": t.create_view(base_mip_level=k - 1, mip_level_count=1)}, {"binding": 1, "resource": self.samplers[2]}])
                p = enc.begin_render_pass(color_attachments=[{"view": t.create_view(base_mip_level=k, mip_level_count=1), "load_op": "clear", "store_op": "store"}])
                p.set_pipeline(pipe), p.set_bind_group(0, bg), p.draw(3), p.end()
            dev.queue.submit([enc.finish()])
        return t

    def put(self, info: dict, parts: list[bytes]) -> Skin:
        n = info["size"]
        forms = ("rgba8unorm-srgb", "rgba16float", "rgba8unorm", "rgba16float")
        return Skin(info, [self.texture(n, n, f, p) for f, p in zip(forms, parts, strict=False)])

    def picture(self, rgb: np.ndarray) -> Skin:
        """The original: shown as it is."""
        h, w = rgb.shape[:2]
        n = max(h, w)
        a = np.full((h, w, 4), 255, np.uint8)
        a[..., :3] = rgb
        return Skin({"size": n, "plain": True, "depth": 0}, [self.texture(w, h, "rgba8unorm", a.tobytes())])

    def free(self, *skins: Skin) -> None:
        for s in skins:
            for t in s.textures:
                t.destroy()
            s.textures = []

    def draw(self, skin: Skin, w: int, h: int, v: View, scale: float | None = None) -> np.ndarray:
        """(h, w, 3) bytes, with what is open standing on the page's grey. scale: pixels per tile, instead of the view's zoom."""
        import wgpu

        dev, i = self.device, skin.info
        if self.around is None:
            from patina.preview.hdri import build_brdf_lut, build_ibl_atlas

            lut = build_brdf_lut()
            lut = np.concatenate([lut, np.ones((*lut.shape[:2], 1), np.float32)], axis=-1)
            self.around = [self.texture(a.shape[1], a.shape[0], "rgba16float", a.astype(np.float16).tobytes(), False) for a in (build_ibl_atlas(), lut)]
        side = min(w, h)
        zoom = scale or v.zoom * side * (0.5 if v.shape == "ball" else 0.8 if v.shape == "floor" else 1.0)
        given = {"uCanvas": (w, h), "uAt": (0.0, 0.0) if v.shape == "ball" else v.at, "uPad": v.light, "uTurn": v.turn, "uZoom": zoom, "uBright": v.bright,
                 "uShadows": float(v.shadows), "uDepth": i.get("depth") or 0.0, "uSize": i["size"], "uEnds": 2.0 if i.get("atlas") else 1.0 if i.get("strip") else 0.0,
                 "uOpacity": 2.0 if i.get("holes") else 1.0 if i.get("opacity") else 0.0, "uMode": 2 if i.get("plain") else SHAPES[v.shape], "uChan": MAPS[v.map], "uSS": 2}
        data = b"".join(struct.pack({"vec2": "<2f", "float": "<f", "int": "<i"}[k], *(given[n] if k == "vec2" else (given[n],))) for n, k in self.plain)
        data += b"\0" * (-len(data) % 16)
        tex = [*skin.textures, *[self.black] * (4 - len(skin.textures)), *self.around]
        out = dev.create_texture(size=(w, h, 1), format="rgba8unorm", usage=wgpu.TextureUsage.RENDER_ATTACHMENT | wgpu.TextureUsage.COPY_SRC)
        entries = [{"binding": 0, "resource": {"buffer": dev.create_buffer_with_data(data=data, usage=wgpu.BufferUsage.UNIFORM)}}]
        entries += [{"binding": 1 + k, "resource": t.create_view()} for k, t in enumerate(tex)]
        entries += [{"binding": 1 + len(tex) + k, "resource": s} for k, s in enumerate(self.samplers)]
        enc = dev.create_command_encoder()
        p = enc.begin_render_pass(color_attachments=[{"view": out.create_view(), "load_op": "clear", "store_op": "store", "clear_value": (0, 0, 0, 0)}])
        p.set_pipeline(self.view), p.set_bind_group(0, dev.create_bind_group(layout=self.view.get_bind_group_layout(0), entries=entries)), p.draw(3), p.end()
        dev.queue.submit([enc.finish()])
        px = np.frombuffer(dev.queue.read_texture({"texture": out}, {"bytes_per_row": 4 * w}, (w, h, 1)), np.uint8).reshape(h, w, 4).astype(np.float32)
        out.destroy()
        return (px[..., :3] + np.array(BEHIND, np.float32) * (1 - px[..., 3:] / 255) + 0.5).astype(np.uint8)


# --------------------------------------------------------------------------- one picture out of several views

PANELS = ("tile", "cut", "ball", "floor", "repeat", "page", "original", *list(MAPS)[1:])
WORDS = {"tile": "the whole tile", "ball": "on a ball", "floor": "as a floor, seen at an angle", "repeat": "repeated 3 x 3", "page": "exactly what the person sees now",
         "original": "the original", "colour": "colour only", "normal": "normal map", "roughness": "roughness (white = dull)", "metal": "metal (white = metal)",
         "height": "height (white = high)", "shading": "shading in hollows", "glow": "glow", "opacity": "opacity (black = open)"}
WIDE, GAP, LINE = 1568, 8, 22              # three pictures of 512; a wider one is scaled down by whoever looks at it, and then nothing is at full size


@dataclass(frozen=True)
class Panel:
    words: str
    w: int
    h: int
    kind: str
    view: View = View()
    scale: float | None = None
    mark: tuple[float, float] | None = None          # a spot to put a ring around
    small: tuple[Panel, ...] = ()                    # four small ones in the place of one


def spot(at) -> str:
    return f"{at[0]:.2f},{at[1]:.2f}"


def _panel(kind: str, px: int, seen: View, size: int, at=None, zoom: float | None = None, page: tuple[int, int, float] | None = None, words: str = "", mark=None) -> Panel:
    w = lambda s: words or s  # noqa: E731
    if kind == "page" and page:
        k = min(px / page[0], 1.0)
        return Panel(w(WORDS[kind]), round(page[0] * k), round(page[1] * k), kind, seen, page[2] * k, mark)
    flat = seen.but(shape="flat", map="lit", turn=(0.0, 0.0))
    if kind == "cut" or (kind in MAPS and (at is not None or zoom)):
        at, z = at or (0.5, 0.5), zoom or 1.0
        what = f"at full size (one pixel is one pixel of the texture), around {spot(at)}" if z == 1 else f"at {100 * z:.0f} % of full size, around {spot(at)}"
        return Panel(w(what if kind == "cut" else f"{WORDS[kind]}, around {spot(at)}"), px, px, kind, flat.but(at=at, map="lit" if kind == "cut" else kind), size * z, mark)
    if kind in MAPS:
        return Panel(w(WORDS[kind]), px, px, kind, flat.but(map=kind, at=(0.5, 0.5)), float(px))
    if kind == "ball":
        return Panel(w(WORDS[kind]), px, px, kind, seen.but(shape="ball", map="lit", turn=seen.turn if seen.shape == "ball" else (0.0, 0.0), zoom=0.96))
    if kind == "floor":
        same = seen.shape == "floor"
        return Panel(w(WORDS[kind]), px, px, kind, seen.but(shape="floor", map="lit", turn=seen.turn if same else FLOOR, at=at or (seen.at if same else (0.5, 0.5)), zoom=zoom or 1.0))
    if kind == "repeat":
        return Panel(w(WORDS[kind]), px, px, kind, flat.but(at=(0.5, 0.5)), px / 3)
    return Panel(w(WORDS[kind]), px, px, kind, flat.but(at=(0.5, 0.5)), float(px), mark)                         # the whole tile, or the original


def plan(info: dict, seen: View, page: tuple[int, int, float] | None = None, only: list[str] | None = None, at=None, zoom: float | None = None,
         notes: list[dict] = (), original: bool = False) -> list[Panel]:
    """What the picture shows. seen: the light and the place of the page. page: (width, height, pixels per tile) of what the person sees, when that
    is something else than the whole tile. notes: those with a spot that the agent has not seen yet."""
    size = info["size"]
    if only:
        px = {1: 1024, 2: (WIDE - 3 * GAP) // 2, 4: (WIDE - 3 * GAP) // 2}.get(len(only), 512)
        return [_panel(k, WIDE - 2 * GAP if k == "page" and len(only) == 1 else px, seen, size, at, zoom, page or (900, 700, 676.0)) for k in only]
    px = 512
    maps = ["colour", "roughness", "height", "opacity" if info.get("opacity") else "metal" if info.get("metal") else "normal"]
    half = (px - GAP - LINE) // 2
    four = Panel("", px, px, "maps", small=tuple(_panel(k, half, seen, size, at, zoom) for k in maps))
    spots = [(tuple(at), "", None)] if at else [(tuple(n["at"]), f"note {n['id']}, around {spot(n['at'])}, at full size", tuple(n["at"])) for n in list(notes)[-3:]] or [(seen.at if seen.shape != "ball" else (0.5, 0.5), "", None)]
    cuts = [_panel("cut", px, seen, size, a, zoom, words=words, mark=mark) for a, words, mark in spots]
    rest = [_panel(k, px, seen, size) for k in ("floor" if page and seen.shape == "ball" else "ball", "original" if original else "floor", "repeat")]
    if page:
        wide = min(2 * px + GAP, round(page[0] * 560 / page[1]))
        first = [_panel("page", wide, seen, size, page=page), _panel("tile", px, seen, size)]
        return [*first, *[*cuts, *rest][:2], four]
    if info.get("atlas"):
        rest = [p for p in rest if p.kind != "repeat"]
    return [_panel("tile", px, seen, size), *[*cuts, *rest][:4], four]


def _paint(d: Drawer, p: Panel, skins: dict[str, Skin]) -> np.ndarray:
    if p.kind == "original":
        s = skins["original"]
        return d.draw(s, p.w, p.h, p.view, p.scale)
    return d.draw(skins["now"], p.w, p.h, p.view, p.scale)


def _put(im, x: int, y: int, words: str, a: np.ndarray, p: Panel) -> None:
    from PIL import Image, ImageDraw, ImageFont

    draw, font = ImageDraw.Draw(im), ImageFont.load_default(size=14)
    while words and draw.textlength(words, font=font) > a.shape[1]:
        words = words[:-5].rstrip() + "..." if len(words) > 8 else ""
    draw.text((x, y + 2), words, fill=(214, 213, 208), font=font)
    im.paste(Image.fromarray(a), (x, y + LINE))
    if p.mark is not None and p.scale:
        cx, cy = x + p.w / 2 + (p.mark[0] - p.view.at[0]) * p.scale, y + LINE + p.h / 2 + (p.mark[1] - p.view.at[1]) * p.scale
        for r, c in ((25, (0, 0, 0)), (24, (255, 206, 92)), (23, (255, 206, 92))):
            draw.ellipse((cx - r, cy - r, cx + r, cy + r), outline=c)


def compose(d: Drawer, panels: list[Panel], skins: dict[str, Skin], paint=_paint):
    """One picture (PIL), the panels in rows, a line of words above each."""
    from PIL import Image

    rows, x = [[]], GAP
    for p in panels:
        if x + p.w + GAP > WIDE and rows[-1]:
            rows.append([])
            x = GAP
        rows[-1].append((x, p))
        x += p.w + GAP
    wide, high = max(x + p.w + GAP for r in rows for x, p in r), GAP + sum(max(p.h for _, p in r) + LINE + GAP for r in rows)
    im, y = Image.new("RGB", (wide, high), (29, 30, 32)), GAP
    for r in rows:
        for x, p in r:
            if not p.small:
                _put(im, x, y, p.words, paint(d, p, skins), p)
            for k, q in enumerate(p.small):
                _put(im, x + k % 2 * (q.w + GAP + LINE // 2), y + k // 2 * (q.h + LINE + GAP), q.words, paint(d, q, skins), q)
        y += max(p.h for _, p in r) + LINE + GAP
    return im


def compare(d: Drawer, now: Skin, before: Skin, seen: View, n: int, only: list[str] | None = None, at=None, zoom: float | None = None) -> tuple[object, dict]:
    """(one picture: before, now, what is different; the numbers). The place of the cut-out is the one that changed most, unless at says where."""
    from PIL import Image

    px, flat = 512, _panel("tile", 512, seen, now.info["size"])
    a, b = (d.draw(s, px, px, flat.view, flat.scale).astype(np.int16) for s in (before, now))
    gap = np.abs(a - b).max(axis=-1)
    share, most = float(np.mean(gap > 6)), None
    if share:
        soft = np.asarray(Image.fromarray(np.minimum(gap * 2, 255).astype(np.uint8)).resize((16, 16), Image.Resampling.BOX), np.float32)
        y, x = np.unravel_index(int(soft.argmax()), soft.shape)
        most = (float(x + 0.5) / 16, float(y + 0.5) / 16)
    at = at or most
    kinds, out = [k for k in (only or ["tile", "cut"]) if k not in ("page", "original")][:3], []
    for kind in kinds:
        p = _panel(kind, px, seen, now.info["size"], at if kind != "tile" else None, zoom)
        out += [replace(p, words=f"version {n}: {p.words}", kind="before"), replace(p, words=f"now: {p.words}"), replace(p, words="what is different (white = most)", kind="gap")]

    def paint(dr, p, skins):
        if p.kind != "gap":
            return dr.draw(before if p.kind == "before" else now, p.w, p.h, p.view, p.scale)
        a, b = (dr.draw(s, p.w, p.h, p.view, p.scale).astype(np.int16) for s in (before, now))
        return np.repeat(np.minimum(np.abs(a - b).max(axis=-1) * 3, 255).astype(np.uint8)[..., None], 3, axis=-1)

    return compose(d, out, {}, paint), {"share": round(100 * share, 1), "most": [round(v, 3) for v in most] if most else None}
