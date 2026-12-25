"""One open recipe: watched on disk, rendered when it changes, and everything the page shows about it.

Two threads work here. The watcher looks at the recipe (and at the folder, to follow the agent to another one) a few times a second. The
renderer does one thing at a time, and always the newest: a small picture at once, then the full one, then the hints. Whatever happens, the
file on disk is the truth: a change made on the page is written into it, and a change made in it from outside is taken over first.

Two people look at it: the one at the page, and the agent, who asks with ``patina look`` (``Session.look``). The agent's picture is drawn
from the maps that are here already, in the light and at the place the page shows.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import struct
import tempfile
import threading
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np

from patina.gui import models as MO
from patina.gui import settings as S
from patina.gui.history import History
from patina.gui.talk import Talk, one_line

SKIP = {"node_modules", "__pycache__", "site-packages", "reference"}
QUICK, FRAMES = 512, 8
SIZES = (512, 1024, 2048, 4096)
PROFILES = {"png": "PNG pictures", "remix": "RTX Remix mod (DDS and USD)", "package": "Everything (Remix mod, PNG, Substance)", "sbs": "Substance file (.sbs)"}
REMIX = ("remix", "package", "both")          # kinds of export that name the thing in the game they replace
NO_HASH = "Nothing in the game is replaced yet: export again with the hash that the Remix menu shows for it, or write it into mod.usda."
USED = re.compile(r"""^\s*use\(\s*["']([^"'\n]+)["']|["']([^"'\n]+\.pat)["']""", re.M)


class Refused(Exception):
    """Something the page asked for cannot be done; the text is for the user."""


class Elsewhere(Refused):
    """The page shows another recipe than the one the agent asks about."""


def mark(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:20]


# --------------------------------------------------------------------------- a rendered material, packed for the page

_SRGB = None


def _srgb8(x: np.ndarray) -> np.ndarray:
    global _SRGB
    if _SRGB is None:
        v = np.arange(65536, dtype=np.float64) / 65535
        _SRGB = np.round(255 * np.where(v <= 0.0031308, v * 12.92, 1.055 * v ** (1 / 2.4) - 0.055)).astype(np.uint8)
    return _SRGB[(np.clip(x, 0, 1) * 65535 + 0.5).astype(np.uint16)]


def _u8(x: np.ndarray) -> np.ndarray:
    return (np.clip(x, 0, 1) * 255 + 0.5).astype(np.uint8)


def pack(pm, fid: str, **more) -> tuple[dict, list[bytes]]:
    """(what the page needs to know, the texture bytes): colour + roughness, normal + height (16 bit), metal + shading + opacity, glow."""
    ch, n = pm.channels, pm.size
    a = np.empty((n, n, 4), np.uint8)
    a[..., :3], a[..., 3] = _srgb8(ch["albedo"]), _u8(ch["roughness"])
    b = np.empty((n, n, 4), np.float16)
    b[..., :3], b[..., 3] = ch["normal"], ch["height"]
    c = np.full((n, n, 4), 255, np.uint8)
    c[..., 0], c[..., 1] = _u8(ch["metallic"]), _u8(ch["ao"])
    holes = False
    if "opacity" in ch:
        o = c[..., 2] = _u8(ch["opacity"])
        holes = float(np.mean(o < 26)) > 0.002 and float(np.mean((o >= 26) & (o < 230))) < 0.25          # open here, solid there: not a film
    parts = [a, b, c]
    glow = "emissive" not in pm.derived and float(ch["emissive"].max()) > 0
    if glow:
        d = np.ones((n, n, 4), np.float16)
        d[..., :3] = np.minimum(ch["emissive"], 6e4)
        parts.append(d)
    info = {"id": fid, "size": n, "depth": pm.depth, "tile_size": pm.tile_size, "strip": pm.strip, "atlas": pm.atlas, "glow": glow,
            "opacity": "opacity" in ch and float(ch["opacity"].min()) < 0.999, "holes": holes, "metal": float(ch["metallic"].max()) > 0.004} | more
    return info, [p.tobytes() for p in parts]


def small_picture(info: dict, parts: list[bytes], px: int = 176) -> bytes:
    from PIL import Image

    from patina.gui.picture import Drawer, View

    d, out = Drawer.here(), io.BytesIO()
    skin = d.put(info, parts)
    try:
        Image.fromarray(d.draw(skin, px, px, View(light=(-0.45, -0.5)), px)).save(out, "JPEG", quality=86)
    finally:
        d.free(skin)
    return out.getvalue()


# --------------------------------------------------------------------------- what an agent asks


class Drawn:
    """A view of a model that the page wants to see; drawn by the renderer."""

    def __init__(self, fid: str, view: dict, frames: int):
        self.fid, self.view, self.frames, self.done = fid, view, frames, threading.Event()
        self.jpeg, self.has, self.error = b"", 0, None


class Look:
    """One question of an agent, answered by the renderer: the picture of exactly this text, and what is to be said about it."""

    def __init__(self, text: str, version: int | None, want: dict):
        self.text, self.version, self.want, self.done = text, version, want, threading.Event()
        self.said, self.png, self.error = {}, b"", None


def seen_as(v: dict):
    """What the page told about its view, as a View for the drawer: (View, (width, height, pixels per tile) or None for the whole tile)."""
    from patina.gui import picture as P

    if not v:
        return P.View(), None
    view = P.View(v["shape"], v["map"], tuple(v["at"]), 1.0, tuple(v["light"]), v["bright"], True, tuple(v["turn"]))
    return view, None if v["whole"] and v["shape"] == "flat" and v["map"] == "lit" else (v["canvas"][0], v["canvas"][1], v["scale"])


def read_view(d: dict) -> dict:
    """The page's own words about its view, checked: only numbers and known names get through."""
    from patina.gui import picture as P

    if d["shape"] == "model":
        return MO.read_view(d)
    num = lambda x, lo, hi: min(max(float(x), lo), hi) if float(x) == float(x) else lo  # noqa: E731
    two = lambda p, lo, hi: [round(num(p[0], lo, hi), 4), round(num(p[1], lo, hi), 4)]  # noqa: E731
    if d["shape"] not in P.SHAPES or d["map"] not in P.MAPS:
        raise ValueError("no such view")
    return {"shape": d["shape"], "map": d["map"], "at": two([float(v) % 1.0 for v in d["at"]], 0, 1), "scale": num(d["scale"], 1, 1e6), "whole": bool(d["whole"]),
            "canvas": [int(num(v, 16, 4096)) for v in d["canvas"][:2]], "light": two(d["light"], -1, 1), "bright": round(num(d["bright"], -4, 4), 2), "turn": two(d["turn"], -1e3, 1e3)}


# --------------------------------------------------------------------------- the session


class Session:
    def __init__(self, root: Path, recipe: Path | None = None, original: Path | None = None, size: int = 1024, follow: bool = True, alone: bool = False, frozen: bool = False):
        """alone: no page, only one answer for an agent (`patina look` without a page). frozen: nothing about the recipe is written down."""
        self.frozen = frozen
        self.root, self.size, self.follow = root, size, follow
        self.lock, self.news = threading.RLock(), threading.Condition()
        self.serial = 0                                         # goes up with everything that changes for the page
        self.path: Path | None = None
        self.text, self.stamp, self.history = "", None, None
        self.groups, self.problems, self.hints = [], [], []
        self.status, self.busy = {"kind": "idle", "text": "No recipe is open."}, None
        self.frame, self.frames = None, OrderedDict()
        self.versus = None                                      # what the page compares with: {"kind": "original" | "version", ...}
        self.recipes, self.exported, self.device = [], None, None
        self.job, self.wake, self.stopping = None, threading.Condition(), False
        self.quick, self.speed = QUICK, {}
        self.seen: dict[Path, int] = {}
        self.talk: Talk | None = None
        self.view, self.view_at, self.watching, self.waiting = {}, 0.0, 0, 0       # what the person sees and since when; open pages; agents that wait
        self.turn = None                                        # where the agent wants the page to turn: {"id", "view", "note"}
        self.turned: dict[int, str] = {}                        # what the page made of it: "yes" or "offered"
        self.looks: list[Look] = []
        self.drawn: list[Drawn] = []
        self.stage = MO.Stage()                                 # draws the models
        self.served = ""                                        # the model that the page has seen last
        self.under: dict | None = None                          # what the last click on a model has met
        self.depths = None                                      # which layer lies on top where: (mark of the text, names, one array each)
        self.hinted, self.trying, self.running = None, None, False
        self.ranges: dict[str, tuple] = {}                      # of the sliders, as long as the recipe stays open
        if not alone:
            self._scan()
        if recipe is None and self.recipes:
            recipe = self.recipes[0]
        if recipe is not None:
            self.open(recipe, original)

    def start(self) -> None:
        self.running = True
        for fn in (self._watch, self._render_loop):
            threading.Thread(target=fn, name=f"patina-gui{fn.__name__}", daemon=True).start()

    def stop(self) -> None:
        self.stopping = True
        with self.wake:
            self.wake.notify_all()
        for job in (*self.looks, *self.drawn):
            job.done.set()
        self.changed()

    def changed(self) -> None:
        with self.news:
            self.serial += 1
            self.news.notify_all()

    # ------------------------------------------------------------- the file

    def _used(self) -> list[Path]:
        """The other recipes that this one takes something from."""
        return [Path(os.path.abspath(self.path.parent / (a or b))) for a, b in USED.findall(self.text)] if self.path else []

    def _stamp(self) -> tuple | None:
        """When the recipe and the files it uses were last written."""
        files = [self.path, *self._used()]
        try:
            st = os.stat(files[0])
        except OSError:
            return None
        out = [(st.st_mtime_ns, st.st_size)]
        for f in files[1:]:
            try:
                s = os.stat(f)
                out.append((s.st_mtime_ns, s.st_size))
            except OSError:
                out.append(None)
        return tuple(out)

    def _read(self) -> str:
        return self.path.read_bytes().decode("utf-8")

    def _known(self, state: tuple) -> None:
        """state: when the text that the page now has was written. Somebody who wrote since then is noticed at the next look."""
        now = self._stamp()
        self.stamp = now if now is not None and now[0] == state else None

    def _write(self, text: str) -> tuple:
        """In one step, so that nobody ever reads half a recipe. Returns the time and size of what was written."""
        real = self.path.resolve()
        fd, tmp = tempfile.mkstemp(dir=real.parent, prefix=f".{real.name}.", suffix=".tmp")
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(text.encode("utf-8"))
            os.chmod(tmp, os.stat(real).st_mode & 0o777)
            st = os.stat(tmp)
            for k in range(5):
                try:
                    os.replace(tmp, real)
                    break
                except PermissionError:                         # Windows: an editor has it open for a moment
                    if k == 4:
                        raise
                    time.sleep(0.05)
        except OSError as e:
            Path(tmp).unlink(missing_ok=True)
            raise Refused(f"{real} cannot be written: {e.strerror or e}") from None
        return st.st_mtime_ns, st.st_size

    def open(self, path: Path, original: Path | None = None) -> None:
        path = Path(os.path.abspath(path))
        with self.lock:
            self.path = path
            try:
                st = os.stat(path)
                self.text = self._read()
            except (OSError, UnicodeDecodeError) as e:
                self.path = None
                raise Refused(f"{path} cannot be read: {getattr(e, 'strerror', None) or e}") from None
            self._known((st.st_mtime_ns, st.st_size))
            self.ranges = {}
            self.history, self.at, self.empty, self.talk = History(path, self.frozen), None, None, Talk(path, self.frozen)
            self.versus, self.frame, self.exported = None, None, None
            if self.view and (self.view.get("shape") == "model") != MO.is_model(path):
                self.view = {}                                  # how a material was seen says nothing about a model
            if original is not None:
                self.history.remember(original=os.path.abspath(original))
            if self.text.strip() and self.history.of(self.text) is None:
                old = self.history.versions[-1]["text"] if self.history.versions else None
                self.history.add(self.text, "file" if old else "start", S.changes(old, self.text) if old else ["as it was opened"])
            self._take()
        self._ask("show")

    def _take(self) -> None:
        self.groups = S.read(self.text)
        for s in (s for g in self.groups for s in g.settings if s.lo is not None and s.hi is not None):
            old = self.ranges.get(s.id)                         # a slider that has moved keeps its ends, or it would jump back to its middle
            if old and old[0] <= s.value <= old[1]:
                s.lo, s.hi = old
            self.ranges[s.id] = (s.lo, s.hi)

    def refresh(self) -> bool:
        """Takes over what was written into the file from outside. True when there was something."""
        with self.lock:
            if self.path is None:
                return False
            now = self._stamp()
            if now is None or now == self.stamp:
                return False
            try:
                text = self._read()
            except (OSError, UnicodeDecodeError):               # just being written
                return False
            if self._stamp() != now:                            # written while it was read: look again
                return False
            if not text.strip() and self.text.strip():          # most programs empty a file before they write it, so wait for the text
                self.empty = self.empty or time.monotonic()
                if self.status["kind"] != "error" and time.monotonic() - self.empty > 1:
                    self.status = {"kind": "error", "text": "The recipe file is empty. The page keeps the last text: click a version to write it back."}
                    self.changed()
                return False
            self.empty = None
            other = text != self.text
            if other:
                self.at = self.history.add(text, "file", S.changes(self.text, text))
                self.talk.file_changed(S.values(self.text), S.values(text))
                self.text = text
                self._take()
            self._known(now[0])
        self._ask("show")
        return True

    def _put(self, text: str, who: str | None, what: list[str], turned: str | None = None) -> None:
        state = self._write(text)
        if who == "you":
            self.talk.person_changed(S.values(self.text), S.values(text))
        self.text, self.empty = text, None
        self._known(state)
        if who:
            self.at = self.history.add(text, who, what, turned)
        self._take()
        self._ask("show")

    # ------------------------------------------------------------- what the page asks for

    def _need(self) -> None:
        if self.path is None:
            raise Refused("No recipe is open.")

    def change(self, changes: dict, draft: bool = False) -> None:
        """New values. draft: only shown, while a slider is being moved; the file stays as it is."""
        self._need()
        if draft:
            with self.lock:
                text = S.apply(self.text, changes)
            self.trying = (time.time(), S.changes(self.text, text))
            self._ask("draft", text)
            return
        self.refresh()
        self.trying = None
        with self.lock:
            text = S.apply(self.text, changes)
            if text == self.text:
                self._ask("show")
                return
            self._put(text, "you", S.changes(self.text, text), next(iter(changes)) if len(changes) == 1 else None)

    def layer(self, gid: str, on: bool) -> None:
        self._need()
        self.refresh()
        with self.lock:
            g = next((g for g in self.groups if g.id == gid and g.kind == "layer"), None)
            s = next((s for s in g.settings if s.id.endswith("/opacity")), None) if g else None
            if s is None:
                raise Refused("The strength of this layer is worked out by the recipe, so it cannot be switched off here. Change it in the text.")
            kept = dict(self.history.info.get("strength") or {})
            if on:
                v = kept.pop(gid, 1)
            else:
                v, kept[gid] = 0, s.value or 1
            text = S.apply(self.text, {s.id: v})
            self.history.remember(strength=kept)
            if text != self.text:
                self._put(text, "you", [f"{g.title}: {'shown again' if on else 'switched off'}"])

    def go(self, n: int | None = None, step: int = 0) -> None:
        """To version n, or some steps from the one that is shown."""
        self._need()
        self.refresh()
        with self.lock:
            now = self.history.of(self.text) if self.at is None or (self.history.get(self.at) or {}).get("text") != self.text else self.at
            v = self.history.get(n) if n is not None else self.history.beside(now, step) if now is not None else None
            if v is None:
                raise Refused("There is no such version." if n is not None else "This is the oldest version." if step < 0 else "This is the newest version.")
            state = self._write(v["text"])
            if v["text"] != self.text:
                self.talk.person_changed(S.values(self.text), S.values(v["text"]), f"went to version {v['id']}")
            self.text, self.at, self.empty = v["text"], v["id"], None
            self._known(state)
            self._take()
        self._ask("show")

    empty: float | None = None                                  # since when the file has been empty
    at: int | None = None                                       # the version that is shown; several can have the same text

    def current(self) -> int | None:
        if self.history is None:
            return None
        v = self.history.get(self.at) if self.at is not None else None
        return self.at if v is not None and v["text"] == self.text else self.history.of(self.text)

    def set_size(self, size: int) -> None:
        if size not in SIZES:
            raise Refused(f"The picture can be {', '.join(map(str, SIZES))} pixels wide.")
        self.size = size
        self._ask("show")

    def set_original(self, path: str | None = None, data: bytes | None = None, name: str = "") -> None:
        self._need()
        if data is not None:
            suffix = Path(name).suffix.lower()
            if suffix not in (".png", ".jpg", ".jpeg", ".webp", ".tga", ".bmp", ".dds", ".tif", ".tiff"):
                raise Refused("Choose a picture: PNG, JPG, WebP, TGA, BMP, TIFF or DDS.")
            if not self.history._folder():
                raise Refused(f"{self.history.dir} cannot be written.")
            f = self.history.dir / f"original{suffix}"
            f.write_bytes(data)
            path = str(f)
        elif path is not None:
            path = str(Path(path).expanduser())
            path = os.path.abspath(path if os.path.isabs(path) else self.root / path)
        if path is not None:
            try:
                original_png(path)
            except Exception:  # noqa: BLE001 - whatever the picture library says
                raise Refused(f"{name or path} cannot be read as a picture.") from None
        self.history.remember(original=path)
        self.versus = {"kind": "original"} if path else None
        self.changed()

    def original(self) -> str | None:
        p = self.history.info.get("original") if self.history else None
        return p if isinstance(p, str) and os.path.isfile(p) else None

    def compare(self, kind: str | None, n: int | None = None) -> None:
        self._need()
        if kind == "original":
            if not self.original():
                raise Refused("There is no original yet. Choose a picture first.")
            self.versus = {"kind": "original"}
        elif kind == "version":
            v = self.history.get(int(n)) if n is not None else self.history.beside(self.current(), -1) if self.current() else None
            if v is None:
                raise Refused("There is no earlier version to compare with yet.")
            self.versus = {"kind": "version", "version": v["id"]}
            self._ask("versus")
        else:
            self.versus = None
        self.changed()

    def profiles(self) -> dict[str, str]:
        return MO.PROFILES if MO.is_model(self.path) else PROFILES

    def export(self, size: int, profile: str, normal: str | None, folder: str | None, key: str | None = None) -> None:
        self._need()
        if profile not in self.profiles() or size not in (*SIZES, 8192):
            raise Refused("This kind or size of export does not exist.")
        key = re.sub(r"^(mat|mesh)_", "", (key or "").strip(), flags=re.I).upper() or None
        if key and not re.fullmatch(r"[0-9A-F]{16}", key):
            raise Refused("The Remix hash has 16 characters, 0 to 9 and A to F.")
        out = Path(folder).expanduser() if folder else self.path.parent / f"{self.path.stem}-{'model' if MO.is_model(self.path) else 'maps'}"
        if not out.is_absolute():
            out = self.root / out
        self.refresh()
        self.exported = {"state": "waiting", "text": "Waiting for the picture to finish."}
        self._ask("export", (size, profile, normal if normal in ("dx", "gl") and profile == "png" else None, out, key))
        self.changed()

    # ------------------------------------------------------------- the person and the agent

    def note(self, text: str, at=None, view: dict | None = None, near: float = 0) -> None:
        """The person writes to the agent."""
        self._need()
        if not text.strip():
            raise Refused("There is nothing written yet.")
        model = MO.is_model(self.path)
        at = [round(float(v), 4) for v in (at[0], at[1], at[2])] if at and model else [round(min(max(float(v), 0), 1), 4) for v in at[:2]] if at else None
        there = self.what_is_at(at, near, wait=False) if at and not model else self.under if at and self.under and self.under["at"] == at else None
        with self.lock:
            self.talk.add("you", text, at=at, version=self.current(), view=read_view(view) if view else None,
                          there=(["a hole"] if there["open"] else [x["name"] if model else f"{x['name']} {x['share']} %" for x in there["layers"]][:3]) if there else None)
        self.changed()

    def put_back(self, vid: str, again: bool) -> None:
        """A value the person had set, and that somebody put back in the file: set it again, or leave it."""
        self._need()
        with self.lock:
            u = next((u for u in self.talk.undone if u["id"] == vid), None)
            self.talk.undone = [x for x in self.talk.undone if x is not u]
            self.talk.save()
        if u is not None and again:
            self.change({vid: u["now"]})
        self.changed()

    def what_is_under(self, view: dict, at) -> dict:
        """What the person clicked on, for a model: {"at": three metres or None, "layers": the part it belongs to, "open": nothing is there}"""
        self._need()
        f = self.frames.get((self.frame or {}).get("id"))
        if f is None or f[0].get("kind") != "model":
            raise Refused("There is no picture of it yet.")
        v = MO.read_view(view)
        w, h = v["canvas"]
        hit = MO.pick(f[1], MO.shot(v), w, h, float(at[0]) * w, float(at[1]) * h, 6 * h / 900)
        if hit is None:
            return {"at": None, "layers": [], "open": True}
        g = next((g for g in self.groups if g.id in (f"thing/{hit['part']}", f"step/{hit['part']}")), None)
        from patina.model.looks import LOOKS

        look = LOOKS.get(hit["look"].partition(" ")[0])
        self.under = {"at": hit["at"], "open": False, "layers": [{"name": g.title if g else hit["part"], "group": g.id if g else "", "share": 100}], "look": look.doc if look else hit["look"]}
        return self.under

    def what_is_at(self, at, near: float = 0, wait: bool = True) -> dict | None:
        """What is seen at a place (and up to `near` of the tile around it), most first: {"layers": [{"name", "group", "share"}], "open"}"""
        self._need()
        with self.lock:
            text, now = self.text, mark(self.text)
        end = time.monotonic() + 12
        while wait and (self.depths is None or self.depths[0] != now) and time.monotonic() < end and not self.stopping and self.status["kind"] != "error":
            self.wait(self.serial, 0.5)
        if self.depths is None or self.depths[0] != now:
            if not wait:
                return None
            raise Refused("Patina does not know yet what lies there. Try it again in a moment.")
        _, names, arrays = self.depths
        near = min(max(near, 0.0), 0.1)
        k = np.linspace(-near, near, 9) if near else np.zeros(1)
        x, y = (g.ravel() for g in np.meshgrid(k, k))
        round_ = x * x + y * y <= near * near + 1e-12
        x, y = at[0] + x[round_], at[1] + y[round_]
        cell = lambda n: ((y % 1.0 * n).astype(int) % n, (x % 1.0 * n).astype(int) % n)  # noqa: E731
        solid = np.ones(len(x))
        f = next((v for v in reversed(self.frames.values()) if v[0].get("mark") == now and v[0]["holes"]), None)
        if f is not None:                                       # where the material has holes, only what is there counts
            n = f[0]["size"]
            solid = (np.frombuffer(f[1][2], np.uint8).reshape(n, n, 4)[..., 2][cell(n)] > 127).astype(float)
        if not solid.any():
            return {"layers": [], "open": True}
        left, out = np.ones(len(x)), []
        share = lambda v: float((v * solid).sum() / solid.sum())  # noqa: E731
        for name, a in reversed(list(zip(names, arrays, strict=True))):
            v = a[cell(a.shape[0])] / 255
            if share(v * left) > 0.03:
                out.append({"name": next((g.title for g in self.groups if g.id == f"layer/{name}"), name), "group": f"layer/{name}", "share": round(100 * share(v * left))})
            left = left * (1 - v)
        if share(left) > 0.03:
            base = S.base_group(text)
            g = next((g for g in self.groups if g.id == base), None)
            out.append({"name": g.title if g and g.kind != "material" else "Below the layers", "group": base if g else "material", "share": round(100 * share(left))})
        return {"layers": sorted(out, key=lambda x: -x["share"]), "open": False}

    def see(self, d: dict) -> None:
        """The page tells what the person sees."""
        if d.get("turned") is not None:
            self.turned[int(d["turned"])] = "offered" if d.get("offered") else "yes"
        if d.get("view"):
            self.view, self.view_at = read_view(d["view"]), time.time()
        with self.news:                                         # only for an agent who waits for it; the page has nothing to ask for
            self.news.notify_all()

    def look(self, want: dict, alive=lambda: True) -> Look:
        """An agent asks. want: file, about, only, at, zoom, light, before, show, wait. Every wish is optional."""
        file = want.get("file")
        if file and os.path.normcase(os.path.realpath(file)) != os.path.normcase(os.path.realpath(self.path or ".")):
            f = Path(os.path.abspath(file))
            if not (self.follow and f.is_relative_to(self.root) and f.is_file()):
                raise Elsewhere(f"The page shows {self.path} at the moment.")
            self.open(f)
        self._need()
        if want.get("wait"):
            self._wait_for_person(float(want["wait"]), alive)
        self._catch_up()
        with self.lock:
            text, n, note = self.text, self.current(), None
            if want.get("about") and n is not None:
                self.history.name(n, one_line(want["about"], 80))
            if want.get("show"):
                note = self.talk.add("agent", want["show"], at=want.get("at"), version=n)
                self.turn = {"id": note["id"], "view": self._turn_model(want) if MO.is_model(self.path) else self._turn_to(want)}
        job = Look(text, n, want)
        self.changed()
        if self.running:
            self._ask("look", job)
            while not job.done.wait(1.0):
                if self.stopping or not alive():
                    raise Refused("The page has ended.")
        else:
            self._answer(job)
        if job.error:
            raise Refused(job.error)
        if note is not None and self.watching:
            end = time.monotonic() + 2.5
            while note["id"] not in self.turned and time.monotonic() < end:
                time.sleep(0.05)
            job.said |= {"turned": self.turned.get(note["id"], "no") if self.turn["view"] else "words", "view": self.view or None}
        elif note is not None:
            job.said["turned"] = "later"
        return job

    def _turn_model(self, want: dict) -> dict | None:
        kind = (want.get("only") or ["close" if want.get("at") or want.get("zoom") else None])[0]
        if kind is None and not want.get("light"):
            return None
        f = self.frame if (self.frame or {}).get("kind") == "model" else None
        zoom = MO.closer(f["lo"], f["hi"], want.get("zoom")) if kind == "close" and f else 1.0
        return {"shape": "model", "map": "clay" if kind == "clay" else "lit", "at": want.get("at"), "zoom": zoom,
                "turn": [205, 18] if kind == "back" else list(MO.FRONT) if kind in ("front", "clay") else None, "light": want.get("light"), "stay": kind is None}

    @staticmethod
    def _turn_to(want: dict) -> dict | None:
        """The view the page should turn to: what the first picture of the agent shows, at the place and in the light it asked for."""
        kind = (want.get("only") or ["cut" if want.get("at") or want.get("zoom") else None])[0]
        if kind is None and not want.get("light"):
            return None
        shape = kind if kind in ("ball", "floor") else "flat"
        return {"shape": shape, "map": kind if kind in ("colour", "normal", "roughness", "metal", "height", "shading", "glow", "opacity") else "lit", "at": want.get("at"),
                "zoom": want.get("zoom") or (1.0 if kind == "cut" else None), "look": "repeat" if kind == "repeat" else None, "light": want.get("light"), "stay": kind is None}

    def _catch_up(self) -> None:
        """What is in the file now is what the agent means; the page can be a moment behind it."""
        end = time.monotonic() + 3
        while True:
            self.refresh()
            try:
                there = self._read()
            except (OSError, UnicodeDecodeError) as e:
                there = None
                why = f"{self.path} cannot be read: {getattr(e, 'strerror', None) or e}"
            else:
                why = f"{self.path} is empty."
            if there == self.text and there.strip():
                return
            if time.monotonic() > end:
                raise Refused(why if not (there or "").strip() else f"{self.path} is being changed all the time. Try it again in a moment.")
            time.sleep(0.05)

    def _wait_for_person(self, seconds: float, alive) -> None:
        """Until the person writes something, or has changed something and lets it rest."""
        end, self.waiting = time.monotonic() + min(seconds, 3600), self.waiting + 1
        self.changed()
        try:
            last, since = None, time.monotonic()
            while time.monotonic() < end and alive() and not self.stopping:
                if self.talk.unseen():
                    return
                now = json.dumps([self.talk.mine, self.talk.deeds, self.trying])
                if now != last:
                    last, since = now, time.monotonic()
                if self.talk.news() and time.monotonic() - since > 3 and not (self.trying and time.time() - self.trying[0] < 3):
                    return
                self.wait(self.serial, 0.5)
        finally:
            self.waiting -= 1
            self.changed()

    def _frame_of(self, text: str, version: int | None) -> tuple[tuple | None, list]:
        """The full picture of a text, evaluated only when it is not here yet: ((info, parts) or None, problems)."""
        m = mark(text)
        have = next((f for f in reversed(self.frames.values()) if f[0].get("mark") == m and (f[0]["size"] == self.size or f[0].get("kind") == "model")), None)
        if have:
            return have, []
        if MO.is_model(self.path):
            got, problems, seen = self._model(text, f"a{self.serial}-{m[:8]}", self.path, draft=False, version=version)
            if got and text == self.text:
                self.hints, self.hinted = [_plain_problem(p) for p in seen], m
            return got, [_plain_problem(p) for p in problems]
        t0 = time.perf_counter()
        pm, problems = self._material(text, self.size, self.path)
        if pm is None:
            return None, [_plain_problem(p) for p in problems]
        return self._pack(pm, text, f"a{self.serial}-{self.size}", ms=round((time.perf_counter() - t0) * 1e3), draft=False, version=version, recipe=str(self.path)), []

    def _older(self, job: Look) -> tuple[dict, tuple]:
        """The version an agent wants to compare with, and its picture."""
        want, h = job.want["before"], self.history
        n = job.version if want is True else int(want)
        old = h.beside(n, -1) if want is True and n is not None else h.get(n)
        while old is not None and old.get("broken") and want is True:
            old = h.beside(old["id"], -1)
        if old is None:
            raise Refused("There is no version before this one yet." if want is True else f"There is no version {n}.")
        other, _ = self._frame_of(old["text"], old["id"])
        if other is None:
            raise Refused(f"Version {old['id']} has a mistake and makes no picture.")
        return old, other

    def _answer_model(self, job: Look, info: dict, model) -> None:
        said, before, old = job.said, None, None
        said["frame"] |= {k: info[k] for k in ("kind", "triangles", "size_m", "looks")}
        if job.want.get("before") is not None and job.want["before"] is not False:
            old, (oi, om) = self._older(job)
            before = (oi["id"], om, old["id"])
        seen = self.view if self.view.get("shape") == "model" else None
        im, words, share = MO.sheet(self.stage, info["id"], model, info["size"], job.want, seen, [n for n in said["notes"] if n.get("at")], before)
        said["panels"] = words
        if old is not None:
            said["difference"] = {"version": old["id"], "changes": S.changes(old["text"], job.text), "share": share}
        out = io.BytesIO()
        im.save(out, "PNG", compress_level=2)
        job.png, said["wide"] = out.getvalue(), list(im.size)

    def _answer(self, job: Look) -> None:
        from patina.gui import picture as P

        try:
            want, talk, h = job.want, self.talk, self.history
            frame, problems = self._frame_of(job.text, job.version)
            if frame and self.hinted != mark(job.text) and job.text == self.text and not MO.is_model(self.path):
                self._look_closer(job.text, self.path)
            with self.lock:
                v = h.get(job.version) if job.version is not None else None
                looked = talk.looked
                job.said = {
                    "file": str(self.path), "mark": mark(job.text), "version": job.version, "versions": h.versions[-1]["id"] if h.versions else 0, "problems": problems,
                    "about": (v or {}).get("about"), "hints": self.hints if self.hinted == mark(job.text) else None, "watching": self.watching, "view": self.view or None,
                    "view_age": time.time() - self.view_at if self.view else None, "compares": self.versus and {k: self.versus.get(k) for k in ("kind", "version")},
                    "notes": [dict(n) for n in talk.unseen()], "mine": dict(talk.mine), "deeds": list(talk.deeds), "undone": list(talk.undone),
                    "looked": looked and {"time": looked["time"], "version": looked["version"]}, "changed": S.changes(looked["text"], job.text) if looked else None,
                    "trying": self.trying[1] if self.trying and time.time() - self.trying[0] < 10 else None, "shown": self.frame and self.frame.get("version")}
            if frame is None:
                return
            info, parts = frame
            job.said["frame"] = {k: info.get(k) for k in ("size", "ms", "layers", "tile_size", "holes")} | {"device": self.device}
            if info.get("kind") == "model":
                return self._answer_model(job, info, parts)
            seen, page = seen_as(self.view if self.watching or self.view else {})
            if want.get("light"):
                seen = seen.but(light=tuple(want["light"]))
            d, skins = P.Drawer.here(), {}
            try:
                skins["now"] = d.put(info, parts)
                if want.get("before") is not None and want["before"] is not False:
                    old, other = self._older(job)
                    skins["before"] = d.put(*other)
                    im, job.said["difference"] = P.compare(d, skins["now"], skins["before"], seen, old["id"], want.get("only"), want.get("at"), want.get("zoom"))
                    job.said["difference"] |= {"version": old["id"], "changes": S.changes(old["text"], job.text)}
                else:
                    has = self.original()
                    if has:
                        from PIL import Image

                        skins["original"] = d.picture(np.asarray(Image.open(io.BytesIO(original_png(has))).convert("RGB")))
                    only = want.get("only")
                    if only and "original" in only and not has:
                        raise Refused("There is no original yet.")
                    panels = P.plan(info, seen, page, only, want.get("at"), want.get("zoom"), [n for n in job.said["notes"] if n.get("at")], bool(has))
                    im = P.compose(d, panels, skins)
                    job.said["panels"] = [q.words for p in panels for q in (p.small or (p,))]
                out = io.BytesIO()
                im.save(out, "PNG", compress_level=2)
                job.png, job.said["wide"] = out.getvalue(), list(im.size)
            finally:
                d.free(*skins.values())
        except Refused as e:
            job.error = str(e)
        except Exception as e:  # noqa: BLE001 - the agent is told; the page goes on
            job.error = f"Patina itself failed: {type(e).__name__}: {e}"
        finally:
            job.done.set()

    def agent_has(self, job: Look) -> None:
        """The answer has arrived: only now do the notes count as seen."""
        s = job.said
        with self.lock:
            if self.path is not None and s.get("file") == str(self.path):
                self.talk.agent_looked(s["version"], job.text, [n["id"] for n in s["notes"]], s["mine"], len(s["deeds"]), [u["id"] for u in s["undone"]])
        self.changed()

    # ------------------------------------------------------------- watching

    def _scan(self) -> list[Path]:
        """The recipes below the folder, the newest first. Returns those that were written since the last look."""
        found: dict[Path, int] = {}
        stack, looked = [(str(self.root), 0)], 0
        while stack and looked < 20000:
            folder, depth = stack.pop()
            try:
                entries = list(os.scandir(folder))
            except OSError:
                continue
            for e in entries:
                looked += 1
                if e.name.startswith(".") or e.name in SKIP:
                    continue
                try:
                    if e.is_dir(follow_symlinks=False):
                        if depth < 6:
                            stack.append((e.path, depth + 1))
                    elif e.name.endswith(".pat") and not e.name.endswith(".measured.pat"):
                        found[Path(e.path)] = e.stat().st_mtime_ns
                    elif e.name.endswith(".asset"):             # only those with a model: the page cannot show a mesh with an atlas
                        p, m = Path(e.path), e.stat().st_mtime_ns
                        if self.seen.get(p) == m or MO.has_model(p):
                            found[p] = m
                except OSError:
                    continue
        fresh = [p for p, m in found.items() if self.seen.get(p) != m] if self.seen else []
        self.seen = found
        self.recipes = sorted(found, key=lambda p: -found[p])[:400]
        return sorted(fresh, key=lambda p: -found[p])

    def _watch(self) -> None:
        due = time.monotonic() + 1
        while not self.stopping:
            time.sleep(0.15)
            try:
                mine = self.refresh()
                if time.monotonic() >= due:
                    t0 = time.monotonic()
                    before = self.recipes
                    own = {self.path, *self._used()}             # when a texture of the open model is written, the page stays with the model
                    fresh = [p for p in self._scan() if p not in own]
                    due = time.monotonic() + max(1.0, 20 * (time.monotonic() - t0))
                    if fresh and self.follow and not mine and (MO.is_model(fresh[0]) or "material(" in fresh[0].read_text(encoding="utf-8", errors="replace")):
                        self.open(fresh[0])
                    elif self.recipes != before:
                        self.changed()
            except Exception as e:  # noqa: BLE001 - the watcher has to go on
                self.status = {"kind": "error", "text": f"The recipe cannot be read: {e}"}
                self.changed()
                time.sleep(1)

    # ------------------------------------------------------------- rendering

    def _ask(self, kind: str, what=None) -> None:
        with self.wake:
            jobs = dict(self.job or {})
            if kind == "look":
                self.looks.append(what)
            if kind in ("show", "draft"):
                jobs.pop("show", None), jobs.pop("draft", None)
            jobs[kind] = what
            self.job = jobs
            self.wake.notify_all()

    def _newer(self) -> bool:
        return self.job is not None and ("show" in self.job or "draft" in self.job)

    def _render_loop(self) -> None:
        self.status = {"kind": "working", "text": "Starting the graphics card ..."}
        self.changed()
        while not self.stopping:
            with self.wake:
                while self.job is None and not self.stopping:
                    self.wake.wait()
                jobs, self.job = self.job or {}, None
            try:
                while self.drawn:
                    self._picture(self.drawn.pop(0))
                if "draft" in jobs:
                    self._draw(jobs["draft"], [self.quick], draft=True)
                elif "show" in jobs:
                    with self.lock:
                        text, n = self.text, self.current()
                    self._draw(text, [s for s in (self.quick,) if s < self.size and self.speed.get(self.size, 1e9) > 150] + [self.size], version=n)
                if "versus" in jobs or (self.versus or {}).get("kind") == "version":
                    self._draw_versus()
                while self.looks and not self._newer():
                    self._answer(self.looks.pop(0))
                if "export" in jobs:
                    self._export(*jobs["export"])
            except Exception as e:  # noqa: BLE001 - shown on the page; the next change is another try
                self.status = {"kind": "error", "text": f"Patina itself failed: {type(e).__name__}: {e}"}
                self.changed()
            if self.looks:
                self._ask("looks")

    def picture(self, job: Drawn, alive=lambda: True) -> Drawn:
        """A view of a model, drawn as soon as the renderer has a moment."""
        self.drawn.append(job)
        self._ask("picture")
        while not job.done.wait(1.0):
            if self.stopping or not alive():
                raise Refused("The page has ended.")
        if job.error:
            raise Refused(job.error)
        return job

    def _picture(self, job: Drawn) -> None:
        try:
            f = self.frames.get(job.fid)
            if f is None or f[0].get("kind") != "model":
                job.error = "This picture is gone."
                return
            a, job.has = self.stage.draw(job.fid, f[1], f[0]["size"], MO.shot(job.view), *job.view["canvas"], max(job.frames, 1))
            self.served = job.fid
            job.jpeg = MO.jpeg(a, 95 if job.has >= f[0]["frames"] else 88)
        except Exception as e:  # noqa: BLE001 - the page is told; the renderer goes on
            job.error = f"Patina itself failed: {type(e).__name__}: {e}"
        finally:
            job.done.set()

    def _between(self, path: Path) -> bool:
        """While something long is made: the views the page asks for. False: there is something newer to do."""
        while self.drawn:
            self._picture(self.drawn.pop(0))
        return path == self.path and not self._newer()

    def _which_device(self, device) -> None:
        if self.device is None:
            name = str(device.adapter.info.get("device") or "the graphics card")
            self.device = "the processor (no graphics card in use)" if "llvmpipe" in name else name

    def _model(self, text: str, fid: str, path: Path, **more) -> tuple[tuple | None, list, list]:
        """((info, model) or None, problems, warnings) of a recipe with a model."""
        from patina.core.evaluator import get_evaluator

        t0 = time.perf_counter()
        m, bad, seen = MO.compiled(text, path, self.size)
        if m is None:
            return None, bad, seen
        ev, _ = get_evaluator()
        self._which_device(ev.device)
        info = {"id": fid, "size": min(self.size, 1024), "mark": mark(text), "layers": [], "tile_size": None, "holes": False, "ms": round((time.perf_counter() - t0) * 1e3), "recipe": str(path)} | MO.about(m) | more
        self._keep(info, m)
        return (info, m), [], seen

    def _draw_model(self, text: str, path: Path, draft: bool, version: int | None) -> None:
        t0 = time.perf_counter()
        name = f"m{self.serial}-{mark(text)[:8]}"
        got, bad, seen = self._model(text, name, path, draft=draft, version=version)
        if path != self.path:
            return
        if got is None:
            self.problems = [_plain_problem(p) for p in bad]
            self.status = {"kind": "error", "text": "The recipe has a mistake. The last good picture stays until it is fixed."}
            if version is not None and not draft and self.history is not None:
                self.history.broken(version)
            self.changed()
            return
        info, m = got
        if not MO.ready(m, info["size"]):                       # at once with small textures, then with the real ones
            info |= {"id": f"{name}-s", "size": 256}
            self._keep(info, m)
            self.stage.loaded(info["id"], m, 256, False)
            self.frame, self.problems = info, []
            self.status = {"kind": "working", "text": "Making its textures ...", "draft": draft} if not draft else {"kind": "ok", "text": "Trying it out. Let go to keep it.", "draft": True}
            self.changed()
            if draft:                                           # the next one comes at once: small textures will do
                return
            until = time.time() + 2
            while self.watching and time.time() < until and self.served != info["id"] and self._between(path):
                time.sleep(0.01)                                # its first view comes before the long work
            info = info | {"id": name, "size": min(self.size, 1024)}
            self._keep(info, m)
            MO.textures(m, info["size"], lambda: self._between(path))
            if path != self.path or self._newer():
                return
        self.stage.loaded(info["id"], m, info["size"], False)   # its textures are on the card before the page asks for the first view
        ms, size = (time.perf_counter() - t0) * 1e3, " x ".join(f"{x:.2f}" for x in info["size_m"])
        self.frame, self.problems = info, []
        self.status = {"kind": "ok", "text": "Trying it out. Let go to keep it." if draft else f"{info['triangles']:,} triangles, {size} m, made in {_time(ms)} on {self.device}", "draft": draft}
        if not draft:
            self.hints, self.hinted = [_plain_problem(p) for p in seen], mark(text)
        self.changed()
        h = self.history
        if not draft and version is not None and h is not None and not h.picture(version).exists() and not self._newer():
            h.set_picture(version, self.stage.small(info["id"], m, info["size"]))
            self.changed()

    def _material(self, text: str, size: int, path: Path):
        """(PreviewMaterial or None, problems)."""
        from patina.core.evaluator import EvaluationError, get_evaluator
        from patina.lang import compile_recipe
        from patina.preview import material as M

        res = compile_recipe(text, path.name, base=path.parent)
        if not res.ok:
            return None, [d.to_json() for d in res.diagnostics if d.severity == "error"]
        if not M.material_outputs(res.ir):
            return None, [{"message": "This recipe makes no material yet: it has no material(...) line.", "hint": None}]
        ev, _ = get_evaluator()
        self._which_device(ev.device)
        try:
            r = ev.evaluate(res.ir, size=(size, size))
        except EvaluationError as e:
            return None, e.diagnostics
        return M.from_eval(res.ir, r, name=path.name), []

    def _pack(self, pm, text: str, fid: str, **more) -> tuple[dict, list[bytes]]:
        layers = [{"name": x.name, "covers": round(x.coverage, 1), "top": round(float(x.extra.get("on_top") or 0), 1)} for x in pm.layers]
        info, parts = pack(pm, fid, mark=mark(text), layers=layers, **more)
        self._keep(info, parts)
        return info, parts

    def _keep(self, info: dict, parts: list[bytes]) -> None:
        self.frames[info["id"]] = (info, parts)
        self.frames.move_to_end(info["id"])
        hold = {(self.frame or {}).get("id"), info["id"], (self.versus or {}).get("frame")}
        for k in list(self.frames):
            if len(self.frames) <= FRAMES:
                break
            if k not in hold:
                del self.frames[k]

    def _draw(self, text: str, sizes: list[int], draft: bool = False, version: int | None = None) -> None:
        path = self.path
        self.status = {"kind": "working", "text": "Rendering ...", "draft": draft, "starting": self.device is None}
        self.changed()
        if MO.is_model(path):
            return self._draw_model(text, path, draft, version)
        for size in sizes:
            t0 = time.perf_counter()
            pm, problems = self._material(text, size, path)
            ms = (time.perf_counter() - t0) * 1e3
            if path != self.path:
                return
            if pm is None:
                self.problems = [_plain_problem(p) for p in problems]
                self.status = {"kind": "error", "text": "The recipe has a mistake. The last good picture stays until it is fixed."}
                if version is not None and not draft and self.history is not None:
                    self.history.broken(version)
                self.changed()
                return
            self.speed[size] = ms
            if size == self.quick and draft and ms > 350 and size > 256:
                self.quick //= 2
            info, parts = self._pack(pm, text, f"{self.serial}-{size}", ms=round(ms), draft=draft, version=version, recipe=str(path))
            self.frame, self.problems = info, []
            done = size == sizes[-1]
            self.status = {"kind": "ok" if done else "working", "text": f"{size} x {size} pixels in {_time(ms)} on {self.device}" if done and not draft else "Trying it out. Let go to keep it." if done else "Rendering ...", "draft": draft}
            self.changed()
            if not draft and version is not None and size == sizes[0]:
                h = self.history
                if h is not None and not h.picture(version).exists():
                    h.set_picture(version, small_picture(info, parts))
                    self.changed()
            if self._newer():
                return
        if not draft:
            with self.wake:                                     # someone who is still trying things does not wait for the hints
                self.wake.wait_for(lambda: self.job is not None or self.stopping or self.looks, 0.8)
            if self.job is None and not self.looks and not self.stopping and self.hinted != mark(text):
                self._look_closer(text, path)

    def _look_closer(self, text: str, path: Path) -> None:
        """The hints of patina check and patina sheet, when there is time for them."""
        from patina.cli import RecipeErrors, _evaluate
        from patina.lang import compile_recipe
        from patina.preview import material as M

        res, tops = compile_recipe(text, path.name, base=path.parent), None
        found = [d.to_json() for d in res.diagnostics]
        if res.ok:
            names = list(dict.fromkeys(n["params"]["name"] for n in res.ir["nodes"] if n.get("type") == "layer" and n.get("params", {}).get("name")))
            alphas = [f"layer:{n}.alpha" for n in names]
            for refs in (alphas, []):                           # a layer that cannot be asked does not cost the hints
                try:
                    r = _evaluate(res.ir, M.material_outputs(res.ir) + refs, min(512, self.size), False)
                    found += r.warnings
                    tops = (mark(text), names if refs else [], [_u8(np.asarray(r.fields[a]).reshape(r.fields[a].shape[:2])) for a in refs])
                    break
                except (RecipeErrors, KeyError, ValueError):
                    continue
        if path == self.path and mark(self.text) == mark(text):
            off = {g.title.lower() for g in self.groups if g.on is False}
            self.hints = [p for d in found if d.get("severity") != "error" for p in [_plain_problem(d)]
                          if not (d.get("code") in ("W210", "W214") and any(o in p["text"].lower() for o in off))]
            self.hinted, self.depths = mark(text), tops
            self.changed()

    def _draw_versus(self) -> None:
        v = self.versus
        if not v or v["kind"] != "version" or v.get("frame", "").endswith(f"-{self.size}") and v["frame"] in self.frames:
            return
        old = self.history.get(v["version"])
        if old is None:
            return
        if MO.is_model(self.path):
            if v.get("frame") in self.frames:
                return
            got, _, _ = self._model(old["text"], f"v{v['version']}-{self.serial}", self.path, version=v["version"])
            if got is None:
                v["text"] = "This version has a mistake and shows no picture."
            else:
                v |= {"frame": got[0]["id"], "info": got[0]}
            self.changed()
            return
        pm, problems = self._material(old["text"], self.size, self.path)
        if pm is None:
            v["text"] = "This version has a mistake and shows no picture."
        else:
            info, _ = self._pack(pm, old["text"], f"v{v['version']}-{self.serial}-{self.size}", version=v["version"])
            v |= {"frame": info["id"], "info": info}
        self.changed()

    def _export(self, size: int, profile: str, normal: str | None, out: Path, key: str | None = None) -> None:
        from patina.core.evaluator import EvaluationError
        from patina.export import ExportError, export_material_full

        self.exported = {"state": "working", "text": f"Writing {size} x {size} ..."}
        self.changed()
        try:
            if MO.is_model(self.path):
                r = self._export_model(size, profile, out, key)
            else:
                r = export_material_full(str(self.path), str(out), size, profile, key, normal)
            self.exported = {"state": "done", "text": f"{len(r.files)} files, {sum(f.bytes for f in r.files) / 1e6:.1f} MB", "folder": str(out.resolve()), "notes": [NO_HASH if w["code"] in ("W613", "W614") else w["message"] for w in r.warnings if w["code"].startswith("W6")]}
        except ExportError as e:
            self.exported = {"state": "failed", "text": f"{e.diagnostic.message}. {e.diagnostic.hint or ''}"}
        except (EvaluationError, OSError) as e:
            self.exported = {"state": "failed", "text": str(e)}
        self.changed()

    def _export_model(self, size: int, profile: str, out: Path, key: str | None = None):
        from patina.core.diagnostics import Diagnostic
        from patina.export import ExportError
        from patina.lang.asset import compile_asset
        from patina.model import cli_model as C
        from patina.model.export import export_model

        r = compile_asset(self.text, str(self.path))
        if r.model is None:
            raise ExportError("E603", "The recipe has a mistake", "fix it first")
        try:
            return export_model(C.make(r, textures=True), r.ir, self.path.stem, out, size=size, source=self.path.name, format=MO.FORMATS[profile],
                                replaces=f"mesh_{key}" if key else None)
        except C.ModelError as e:
            d: Diagnostic = e.diagnostics[0]
            raise ExportError(d.code, d.message, d.hint) from None

    # ------------------------------------------------------------- for the page

    def state(self) -> dict:
        with self.lock:
            h, now = self.history, self.current()
            name = lambda p: str(p.relative_to(self.root)) if p.is_relative_to(self.root) else str(p)  # noqa: E731
            old = h.beside(now, -1) if h and now is not None else None
            t = self.talk
            shown = [{k: v[k] for k in ("id", "time", "who", "what")} | {"about": v.get("about")} | {"picture": h.picture(v["id"]).exists(), "broken": bool(v.get("broken"))} for v in h.versions[-80:]] if h else []
            return {"serial": self.serial, "root": str(self.root), "follow": self.follow, "size": self.size, "sizes": SIZES, "profiles": self.profiles(), "remix": REMIX,
                    "file": {"name": name(self.path), "path": str(self.path), "model": MO.is_model(self.path)} if self.path else None,
                    "recipes": [name(p) for p in self.recipes], "status": self.status, "frame": self.frame, "problems": self.problems, "hints": self.hints,
                    "groups": [g.json() for g in self.groups], "text": self.text, "before": old["text"] if old else None, "versions": shown, "current": now,
                    "newest": h.versions[-1]["id"] if h and h.versions else None, "saves": h.writable if h else True,
                    "original": Path(self.original()).name if self.original() else None, "versus": self.versus, "exported": self.exported,
                    "good": next((v["id"] for v in reversed(h.versions) if not v.get("broken") and v["id"] != now and (now is None or v["id"] < now)), None) if h else None,
                    "notes": [{k: v for k, v in n.items() if k != "there"} for n in t.notes] if t else [], "undone": t.undone if t else [], "turn": self.turn,
                    "agent": {"looked": (t.looked or {}).get("time") if t else None, "version": (t.looked or {}).get("version") if t else None, "waiting": self.waiting > 0}}

    def wait(self, serial: int, timeout: float) -> int:
        with self.news:
            if self.serial == serial and not self.stopping:
                self.news.wait(timeout)
            return self.serial


def _time(ms: float) -> str:
    return f"{ms:.0f} ms" if ms < 1000 else f"{ms / 1e3:.1f} s"


def _plain_problem(d: dict) -> dict:
    return {"text": re.sub(r"^<recipe>:?\s*", "", str(d.get("message", ""))), "hint": d.get("hint") or "", "line": (d.get("span") or [None])[0], "code": d.get("code", "")}


def original_png(path: str, most: int = 2048) -> bytes:
    from PIL import Image

    from patina.preview.analyze import load_rgb

    out = io.BytesIO()
    Image.fromarray((load_rgb(path, most) * 255 + 0.5).astype(np.uint8)).save(out, "PNG", compress_level=1)
    return out.getvalue()


def frame_bytes(info: dict, parts: list[bytes]) -> list[bytes]:
    """length of the description (4 bytes), the description as JSON padded to 8 bytes, the textures."""
    head = json.dumps(info).encode("utf-8")
    head += b" " * (-(len(head) + 4) % 8)
    return [struct.pack("<I", len(head)) + head, *parts]


def light_tables() -> bytes:
    """The surroundings and the reflection table every lit picture of Patina uses, as 16 bit floats: 384 x 128 x 4, then 64 x 64 x 4."""
    from patina.preview.hdri import build_brdf_lut, build_ibl_atlas

    lut = build_brdf_lut()
    lut = np.concatenate([lut, np.ones((*lut.shape[:2], 1), np.float32)], axis=-1)
    return build_ibl_atlas().astype(np.float16).tobytes() + lut.astype(np.float16).tobytes()
