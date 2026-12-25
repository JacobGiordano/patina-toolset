"""Models on the page of ``patina gui``: Patina draws them itself (patina/model/view.py), with sun, sky and shadows, and the page shows the picture. So
the person and the agent see exactly the same, whatever graphics the browser has.

A picture gets better while nobody touches it: the page asks for the same view again and again until it has all its frames.
"""

from __future__ import annotations

import io
import math
from collections import OrderedDict
from dataclasses import replace
from pathlib import Path

import numpy as np

from patina.model.view import FRAMES, SUN, TAN, Drawing, Loaded, Shot, View, distance

KEPT = 3                                # models on the card, and pictures being drawn: the one shown, the one it is compared with, one more
FRONT = (25.0, 8.0)                     # where the page starts: degrees round and above
MAPS = ("lit", "clay")
PANELS = {"page": "exactly what the person sees now", "front": "from the front", "back": "from behind", "close": "close up", "clay": "the shape alone, grey"}
PROFILES = {"glb": "glTF file (.glb) for Blender, Unity, Godot", "remix": "RTX Remix mod (DDS and USD)", "both": "Both"}
FORMATS = {"glb": "glb", "remix": "usda", "both": "usda+glb"}
WIDE = 1568


def is_model(path: Path | None) -> bool:
    return path is not None and path.suffix == ".asset"


def has_model(path: Path) -> bool:
    try:
        return "model(" in path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return False


def compiled(text: str, path: Path, size: int):
    """(Model or None, problems, warnings): both lists as the page takes them. The model's pictures are compiled too, so that a mistake in one is found."""
    from patina.lang.asset import compile_asset
    from patina.model import cli_model as C

    r = compile_asset(text, str(path))
    seen = [d.to_json() for d in r.diagnostics]
    if r.ir is None:
        return None, [d for d in seen if d["severity"] == "error"], []
    if r.model is None:
        return None, [{"message": "This recipe builds a mesh with an atlas; the page shows models: model([...]).", "hint": "patina sheet draws it"}], []
    try:
        m = C.make(r, textures=True)
    except C.ModelError as e:
        return None, [d.to_json() for d in e.diagnostics], []
    return m, [], seen + [d.to_json() for d in C.warnings(m, str(path))]


def about(model) -> dict:
    """What the page has to know about a model."""
    s = model.summary()
    return {"kind": "model", "lo": model.lo.tolist(), "hi": model.hi.tolist(), "triangles": s["triangles"], "looks": s["looks"], "size_m": s["size_m"], "frames": FRAMES, "start": {"turn": FRONT, "sun": SUN}}


def ready(model, size: int) -> bool:
    from patina.model import build

    return all(build.ready(m, size) for m in model.meshes)


def textures(model, size: int, go_on) -> None:
    """Makes the pictures of the model one after the other; go_on() is asked before each."""
    from patina.model import build

    for m in model.meshes:
        if not go_on():
            return
        build.pictures(m, size)


# --------------------------------------------------------------------------- a view


def sun_from(light, yaw: float) -> tuple[float, float]:
    """Where the sun stands when the page's light pad (x to the right, y down, both -1 to 1) is set while somebody looks from ``yaw``. It never sets."""
    x, y = float(light[0]), -float(light[1])
    front = math.sqrt(max(0.0, 1 - min(1.0, x * x + y * y)))
    return yaw + math.degrees(math.atan2(x, max(front, 1e-6))), max(4.0, math.degrees(math.asin(min(max(y, -1.0), 1.0))))


def closer(lo, hi, zoom: float | None = None) -> float:
    """The zoom of a close-up: what is half a metre large fills the picture (small models: a quarter of them)."""
    return max(4.0, float(np.linalg.norm(np.asarray(hi) - lo)) / 0.45) * (zoom or 1.0)


def read_view(d: dict) -> dict:
    """The page's words about its view of a model, checked: only numbers and known names get through."""
    num = lambda x, lo, hi: min(max(float(x), lo), hi) if float(x) == float(x) else lo  # noqa: E731
    if d["map"] not in MAPS:
        raise ValueError("no such view")
    at, box, place = d.get("at"), d.get("box"), lambda p: [round(num(v, -1e5, 1e5), 5) for v in (p[0], p[1], p[2])]
    return {"shape": "model", "map": d["map"], "at": place(at) if at else None, "zoom": num(d["zoom"], 0.05, 1e4), "box": [place(box[0]), place(box[1])] if box else None,
            "turn": [round(float(d["turn"][0]) % 360, 3), round(num(d["turn"][1], -89, 89), 3)], "canvas": [int(num(v, 16, 4096)) for v in d["canvas"][:2]],
            "sun": [round(float(d["sun"][0]) % 360, 2), round(num(d["sun"][1], 4, 90), 2)], "bright": round(num(d["bright"], -4, 4), 2)}


def shot(v: dict, **more) -> Shot:
    return Shot(**{"yaw": v["turn"][0], "pitch": v["turn"][1], "zoom": v["zoom"], "at": tuple(v["at"]) if v["at"] else None, "clay": v["map"] == "clay", "sun": tuple(v["sun"]),
                   "bright": v["bright"], "box": tuple(tuple(p) for p in v["box"]) if v["box"] else None, **more})


class Eye:
    """The same camera as patina.model.view.Drawing, for sums on the processor."""

    def __init__(self, model, s: Shot, w: int, h: int):
        a, b = math.radians(s.yaw), math.radians(np.clip(s.pitch, -89, 89))
        self.out = np.array([math.sin(a) * math.cos(b), -math.cos(a) * math.cos(b), math.sin(b)])
        self.x = np.array([math.cos(a), math.sin(a), 0.0])
        self.y = np.cross(self.out, self.x)
        lo, hi = (np.asarray(x, float) for x in s.box or (model.lo, model.hi))
        self.to = (lo + hi) / 2 if s.at is None else np.asarray(s.at, float)
        self.far = distance(lo, hi, s, w, h)
        self.eye, self.w, self.h = self.to + self.out * self.far, w, h

    def ray(self, px: float, py: float) -> np.ndarray:
        k = 2 * TAN / self.h
        d = self.x * (px - self.w / 2) * k - self.y * (py - self.h / 2) * k - self.out
        return d / np.linalg.norm(d)


def pick(model, s: Shot, w: int, h: int, px: float, py: float, near: float = 5.0) -> dict | None:
    """What lies under a pixel, or within ``near`` pixels of it (wires are thin): {"at", "part", "look"}. None: nothing of the model."""
    e, best = Eye(model, s, w, h), None
    tries = [(0.0, 0.0)] + [(near * f * math.cos(t), near * f * math.sin(t)) for f in (0.4, 0.7, 1.0) for t in np.arange(8) * math.pi / 4]
    for m in model.meshes:                              # only the triangles near the ray are looked at closely
        d0 = e.ray(px, py)
        P = m.P.astype(float) - e.eye
        t = P @ d0
        off = np.linalg.norm(P - t[:, None] * d0, axis=1)
        A, B, C = (P[m.T[:, i]] for i in range(3))
        long = np.maximum(np.linalg.norm(B - A, axis=1), np.linalg.norm(C - A, axis=1))
        few = np.flatnonzero((off[m.T[:, 0]] < long + (near + 1) * 2 * TAN / h * np.maximum(t[m.T[:, 0]], 0) * 1.5) & (t[m.T].max(1) > 0))
        if not len(few):
            continue
        A, e1, e2 = A[few], (B - A)[few], (C - A)[few]
        for k, (dx, dy) in enumerate(tries):
            if best is not None and best[0] < k:
                break
            d = e.ray(px + dx, py + dy)
            q = np.cross(d, e2)
            det = (e1 * q).sum(1)
            ok = np.abs(det) > 1e-18
            inv = np.where(ok, 1 / np.where(ok, det, 1), 0)
            u = (-A * q).sum(1) * inv
            r = np.cross(-A, e1)
            v, z = (r @ d) * inv, (e2 * r).sum(1) * inv
            hit = np.flatnonzero(ok & (u >= -1e-6) & (v >= -1e-6) & (u + v <= 1 + 1e-6) & (z > 0))
            if len(hit):
                i = hit[z[hit].argmin()]
                if best is None or (k, z[i]) < best[:2]:
                    n = few[i]
                    best = (k, z[i], e.eye + d * z[i], next((x for x, a, b in m.parts if a <= n < b), ""), m.look)
                break
    return None if best is None else {"at": [round(float(x), 4) for x in best[2]], "part": best[3], "look": best[4]}


# --------------------------------------------------------------------------- drawing


class Stage:
    """The models on the card and the picture that is being drawn. Used by one thread: the renderer of the session."""

    def __init__(self):
        self.on: OrderedDict[tuple, Loaded] = OrderedDict()
        self.drawings: OrderedDict[tuple, list] = OrderedDict()     # (model, width, height) -> [Drawing, what it shows]

    def loaded(self, fid: str, model, size: int, plain: bool) -> Loaded:
        key = (fid, plain) if plain else (fid, size)
        if key not in self.on:
            while len(self.on) >= KEPT:
                gone, on = self.on.popitem(last=False)
                on.close()
                for d in self.drawings.values():
                    if d[1] is not None and d[1][0] == gone:
                        d[1] = None
            self.on[key] = Loaded(View.of(), model, size, plain)
        self.on.move_to_end(key)
        return self.on[key]

    def draw(self, fid: str, model, size: int, s: Shot, w: int, h: int, frames: int) -> tuple[np.ndarray, int]:
        """The picture with at least ``frames`` frames, and how many it has. The same view goes on where it was."""
        on, key = self.loaded(fid, model, size, s.clay), (fid, w, h)
        now = ((fid, True) if s.clay else (fid, size), s)
        if key not in self.drawings:
            free = next((k for k in self.drawings if k[1:] == (w, h)), None) if len(self.drawings) >= KEPT else None
            if free is not None:
                self.drawings[key] = [self.drawings.pop(free)[0], None]
            else:
                while len(self.drawings) >= KEPT:
                    self.drawings.popitem(last=False)[1][0].close()
                self.drawings[key] = [Drawing(on.view, w, h), None]
        self.drawings.move_to_end(key)
        d = self.drawings[key]
        if d[1] != now:
            d[0].aim(on, s)
            d[1] = now
        d[0].add(max(0, min(frames, FRAMES) - d[0].frame))
        return d[0].image(), d[0].frame

    def small(self, fid: str, model, size: int, px: int = 176) -> bytes:
        return jpeg(self.draw(fid, model, size, Shot(), px, px, 12)[0], 86)


def jpeg(a: np.ndarray, quality: int = 92) -> bytes:
    from PIL import Image

    out = io.BytesIO()
    Image.fromarray(a).save(out, "JPEG", quality=quality, subsampling=0)
    return out.getvalue()


# --------------------------------------------------------------------------- the agent's picture


def _plan(model, seen: dict | None, only, at, zoom, light, notes) -> list[tuple[str, Shot]]:
    from patina.model.cli_model import spots

    bright, still = (seen or {}).get("bright", 0.0), tuple(seen["sun"]) if seen else SUN     # the sun stands where the person has put it, or where --light says
    say = lambda p: f"{p[0]:.2f},{p[1]:.2f},{p[2]:.2f}"  # noqa: E731
    one = lambda yaw=FRONT[0], pitch=FRONT[1], **k: Shot(yaw, pitch, sun=sun_from(light, yaw) if light else still, bright=bright, **k)  # noqa: E731
    close, turn = closer(model.lo, model.hi, zoom), tuple(seen["turn"]) if seen else FRONT
    cut = lambda p, words: (f"{words} {say(p)}", one(*turn, at=tuple(p), zoom=close))  # noqa: E731
    page = [(PANELS["page"], shot(seen, sun=sun_from(light, turn[0]) if light else still))] if seen else []
    every = {"page": page, "front": [(PANELS["front"], one())], "back": [(PANELS["back"], one(205.0, 18.0))], "clay": [(PANELS["clay"], one(clay=True))],
             "close": [cut(at, "around")] if at else [(f"close up, around {say(p)}", one(20.0, 8.0, at=tuple(p), zoom=close)) for p in spots(model)]}
    if only:
        return [x for k in only for x in (every[k] or every["front"])]
    if at or zoom:
        return [cut(at or (model.lo + model.hi) / 2, "around"), *every["front"]]
    marked = [cut(n["at"], f"note {n['id']}, around") for n in notes[-2:]]
    return [*page, *every["front"], *every["back"], *marked, *every["close"]][: 6 if page or marked else 4]


def sheet(stage: Stage, fid: str, model, size: int, want: dict, seen: dict | None, notes: list, before=None):
    """(PIL picture, the words for each part of it, share of what is different or None). before: (id, model, its number)."""
    from PIL import Image, ImageDraw

    from patina.preview.mesh3d import _font

    todo = _plan(model, seen, want.get("only"), want.get("at"), want.get("zoom"), want.get("light"), notes)
    if before is not None:
        todo = todo[:3]
        cols = 2
    else:
        cols = 1 if len(todo) == 1 else 2 if len(todo) <= 4 else 3
    w = (WIDE - 8 * (cols - 1)) // cols
    h = min(1000, w * 3 // 4)
    rows = len(todo) if before is not None else (len(todo) + cols - 1) // cols
    im = Image.new("RGB", (w * cols + 8 * (cols - 1), rows * (h + 22) + 8 * (rows - 1)), (17, 18, 19))
    d, f, words, shares = ImageDraw.Draw(im), _font(14), [], []

    def put(i, j, text, a):
        x, y = j * (w + 8), i * (h + 30)
        d.text((x + 2, y + 3), text, (225, 225, 225), f)
        im.paste(Image.fromarray(a), (x, y + 22))
    for k, (text, s) in enumerate(todo):
        a, _ = stage.draw(fid, model, size, s, w, h, FRAMES)
        if before is None:
            put(k // cols, k % cols, text, a)
            words.append(text)
            continue
        b, _ = stage.draw(before[0], before[1], size, replace(s, box=s.box or (tuple(model.lo.tolist()), tuple(model.hi.tolist()))), w, h, FRAMES)
        put(k, 0, f"version {before[2]}: {text}", b)
        put(k, 1, f"now: {text}", a)
        shares.append(float(np.mean(np.abs(a.astype(int) - b).max(2) > 12)))
        words.append(f"left version {before[2]}, right now: {text}")
    return im, words, round(100 * max(shares), 1) if shares else None


__all__ = ["FORMATS", "MAPS", "PANELS", "PROFILES", "Stage", "about", "compiled", "has_model", "is_model", "jpeg", "pick", "read_view", "sheet", "shot"]
