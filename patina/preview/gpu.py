"""wgpu side of the texture sheet: uploads a PreviewMaterial once, shades every panel with one
compute dispatch each into a single rgba8unorm sheet texture, and reads the sheet back once.

The graph is never re-evaluated here: the evaluator's fields are the input.
"""

from __future__ import annotations

import struct
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from patina.preview import openpbr
from patina.preview.material import PreviewMaterial

SHADER = Path(__file__).with_name("sheet.wgsl")
WG = 8

MODE_LIT, MODE_SPHERE, MODE_CHANNEL, MODE_NEAREST = 0, 1, 2, 3
CHAN = {"albedo": 0, "normal": 1, "roughness": 2, "metallic": 3, "height": 4, "ao": 5,
        "emissive": 6, "gray": 7, "color": 8, "vector": 9, "diff": 10, "rgb": 11, "opacity": 12}

# Lights: direction TO the light, x right, y down, z towards the viewer.
RAKE_UL = (-0.66, -0.66, 0.36)     # upper left, about 21 degrees above the surface
RAKE_LR = (0.66, 0.66, 0.36)       # lower right, same elevation
KEY = (-0.5, -0.6, 0.62)           # sphere and tiled view key light
RAKE_INTENSITY = 4.5
KEY_INTENSITY = 1.5
AMBIENT_RAKE = 0.14
AMBIENT_KEY = 0.85


@dataclass
class TexSet:
    """The four rgba32float textures of one material (or one field) on the device."""

    size: int
    textures: list
    lo: float = 0.0
    hi: float = 1.0


@dataclass
class Panel:
    x: int
    y: int
    px: int
    texset: TexSet
    mode: int
    chan: int = 0
    tiles: int = 1
    ss: int = 2
    light: tuple = KEY
    intensity: float = KEY_INTENSITY
    ambient: float = AMBIENT_KEY
    depth: float = 0.0
    shadows: bool = False
    lo: float = 0.0
    hi: float = 1.0
    exposure: float = 1.0
    label: str = ""
    strip: bool = False      # a strip (tile="x"): the tiled view repeats across only, one row in the middle
    atlas: bool = False      # an atlas (tile="none"): no shadow reaches in from the opposite side
    spin: float = 0.0        # sphere Y-rotation angle in radians

    def pack(self) -> bytes:
        lx, ly, lz = self.light
        n = (lx * lx + ly * ly + lz * lz) ** 0.5
        return struct.pack(
            "<4I4I4f4f4f",
            self.mode, self.chan, self.texset.size, self.px,
            self.x, self.y, self.ss, self.tiles,
            lx / n, ly / n, lz / n, self.intensity,
            self.depth, self.exposure, self.lo, self.hi,
            1.0 if self.shadows else 0.0, self.ambient, 2.0 if self.atlas else 1.0 if self.strip else 0.0, float(self.spin))


@dataclass
class GpuResult:
    image: np.ndarray                  # (h, w, 4) uint8
    timings: dict[str, float] = field(default_factory=dict)   # per panel GPU ms (timestamp queries)
    wall_ms: float = 0.0


def _rgba(a: np.ndarray, size: int, fill: float = 0.0) -> np.ndarray:
    a = np.asarray(a, dtype=np.float32)
    out = np.full((size, size, 4), fill, np.float32)
    if a.ndim == 2:
        out[..., 0] = a
    else:
        k = min(a.shape[-1], 4)
        out[..., :k] = a[..., :k]
    return out


def material_layers(pm: PreviewMaterial) -> tuple[list[np.ndarray], float, float]:
    ch = pm.channels
    s = pm.size
    A = np.concatenate([ch["albedo"], ch["roughness"][..., None]], axis=-1)
    B = np.concatenate([ch["normal"], ch["height"][..., None]], axis=-1)
    C = np.zeros((s, s, 4), np.float32)
    C[..., 0] = ch["metallic"]
    C[..., 1] = ch["ao"]
    C[..., 2] = ch["opacity"] if "opacity" in ch else 1.0
    D = _rgba(ch["emissive"], s)
    h = ch["height"]
    return [A, B, C, D], float(h.min()), float(h.max())


def id_colours(ids: np.ndarray) -> np.ndarray:
    """A stable display colour per id (0 = black), as 0..1 floats (same hash as cli.to_image)."""
    ids = np.asarray(ids).astype(np.uint64)
    hsh = (ids * np.uint64(2654435761)) & np.uint64(0xFFFFFF)
    rgb = np.stack([(hsh >> np.uint64(s)) & np.uint64(255) for s in (16, 8, 0)], axis=-1)
    rgb = rgb.astype(np.float32) / 255.0
    rgb[ids == 0] = 0.0
    return rgb


def field_layers(arr: np.ndarray, ftype: str) -> tuple[list[np.ndarray], float, float]:
    """A single field -> texture layers (only tA is read by the field display modes)."""
    a = np.asarray(arr)
    s = a.shape[0]
    if a.dtype.kind == "u":
        A = _rgba(id_colours(a), s, 1.0)
        lo, hi = 0.0, 1.0
    else:
        A = _rgba(np.nan_to_num(a.astype(np.float32)), s)
        if a.ndim == 2:
            lo, hi = float(np.nanmin(a)), float(np.nanmax(a))
            if lo >= 0.0 and hi <= 1.0:
                lo, hi = 0.0, 1.0       # 0..1 fields show as they are
        else:
            lo, hi = 0.0, 1.0
    zero = np.zeros((s, s, 4), np.float32)
    B = zero.copy()
    B[..., 2] = 1.0  # flat normal
    if a.ndim == 2 and a.dtype.kind == "f":
        span = (hi - lo) or 1.0
        B[..., 3] = (np.nan_to_num(a) - lo) / span
    return [A, B, zero, zero], lo, hi


class SheetRenderer:
    """Compiled sheet pipeline for one device (kept for the process)."""

    _cache: dict[int, "SheetRenderer"] = {}

    def __init__(self, device):
        import wgpu

        self.device = device
        self._env_cache: dict[str | None, object] = {}
        self._brdf_tex = None
        mod = device.create_shader_module(label="patina-sheet", code=openpbr.source() + SHADER.read_text())
        self.pipeline = device.create_compute_pipeline(
            label="patina-sheet", layout=wgpu.AutoLayoutMode.auto,
            compute={"module": mod, "entry_point": "main"})
        self.bgl = self.pipeline.get_bind_group_layout(0)

    def brdf_texture(self):
        import wgpu

        from patina.preview.hdri import build_brdf_lut

        if self._brdf_tex is None:
            lut = build_brdf_lut()
            h, w = lut.shape[:2]
            lut = np.concatenate([lut, np.ones((h, w, 1), np.float32)], axis=-1)
            U = wgpu.TextureUsage
            tex = self.device.create_texture(size=(w, h, 1), format="rgba32float",
                                             usage=U.TEXTURE_BINDING | U.COPY_DST)
            self.device.queue.write_texture(
                {"texture": tex, "mip_level": 0, "origin": (0, 0, 0)},
                np.ascontiguousarray(lut, dtype=np.float32),
                {"offset": 0, "bytes_per_row": 16 * w}, (w, h, 1))
            self._brdf_tex = tex
        return self._brdf_tex

    def env_texture(self, hdri: str | Path | None = None):
        import wgpu

        from patina.preview.hdri import build_ibl_atlas

        key = str(Path(hdri).resolve()) if hdri is not None else None
        tex = self._env_cache.get(key)
        if tex is None:
            atlas = build_ibl_atlas(key)
            h, w = atlas.shape[:2]
            U = wgpu.TextureUsage
            tex = self.device.create_texture(size=(w, h, 1), format="rgba32float",
                                             usage=U.TEXTURE_BINDING | U.COPY_DST)
            self.device.queue.write_texture(
                {"texture": tex, "mip_level": 0, "origin": (0, 0, 0)},
                np.ascontiguousarray(atlas, dtype=np.float32),
                {"offset": 0, "bytes_per_row": 16 * w}, (w, h, 1))
            self._env_cache[key] = tex
        return tex

    @classmethod
    def for_device(cls, device) -> "SheetRenderer":
        r = cls._cache.get(id(device))
        if r is None or r.device is not device:
            r = cls(device)
            cls._cache[id(device)] = r
        return r

    def upload(self, layers: list[np.ndarray], lo: float = 0.0, hi: float = 1.0) -> TexSet:
        import wgpu

        s = int(layers[0].shape[0])
        U = wgpu.TextureUsage
        texs = []
        for arr in layers:
            t = self.device.create_texture(size=(s, s, 1), format="rgba32float",
                                           usage=U.TEXTURE_BINDING | U.COPY_DST)
            self.device.queue.write_texture(
                {"texture": t, "mip_level": 0, "origin": (0, 0, 0)},
                np.ascontiguousarray(arr, dtype=np.float32),
                {"offset": 0, "bytes_per_row": 16 * s}, (s, s, 1))
            texs.append(t)
        return TexSet(s, texs, lo, hi)

    def render(self, width: int, height: int, panels: list[Panel], profile: bool = False,
               hdri: str | Path | None = None) -> GpuResult:
        import wgpu

        from patina.core.gpu_timing import GpuTimer

        dev = self.device
        t0 = time.perf_counter()
        out = dev.create_texture(size=(width, height, 1), format="rgba8unorm",
                                 usage=wgpu.TextureUsage.STORAGE_BINDING | wgpu.TextureUsage.COPY_SRC)
        timer = GpuTimer(dev, max_passes=max(1, len(panels))) if profile else None
        if timer is not None and not timer.enabled:
            timer = None
        enc = dev.create_command_encoder(label="patina-sheet")
        view = out.create_view()
        env_view = self.env_texture(hdri).create_view()
        brdf_view = self.brdf_texture().create_view()
        for i, p in enumerate(panels):
            ub = dev.create_buffer_with_data(data=p.pack(), usage=wgpu.BufferUsage.UNIFORM)
            entries = [{"binding": 0, "resource": {"buffer": ub}}]
            entries += [{"binding": 1 + k, "resource": t.create_view()} for k, t in enumerate(p.texset.textures)]
            entries.append({"binding": 5, "resource": view})
            entries.append({"binding": 6, "resource": env_view})
            entries.append({"binding": 7, "resource": brdf_view})
            bg = dev.create_bind_group(layout=self.bgl, entries=entries)
            tw = timer.pass_writes(p.label or f"panel{i}") if timer is not None else None
            cp = enc.begin_compute_pass(timestamp_writes=tw) if tw else enc.begin_compute_pass()
            cp.set_pipeline(self.pipeline)
            cp.set_bind_group(0, bg)
            g = (p.px + WG - 1) // WG
            cp.dispatch_workgroups(g, g, 1)
            cp.end()
        if timer is not None:
            timer.resolve(enc)
        dev.queue.submit([enc.finish()])
        data = dev.queue.read_texture({"texture": out, "mip_level": 0, "origin": (0, 0, 0)},
                                      {"offset": 0, "bytes_per_row": 4 * width}, (width, height, 1))
        img = np.frombuffer(data, dtype=np.uint8).reshape(height, width, 4).copy()
        timings = timer.read_ms() if timer is not None else {}
        out.destroy()  # after the submit (internals 3.5)
        return GpuResult(img, timings, (time.perf_counter() - t0) * 1e3)

    def render_frames(self, width: int, height: int, panels: list[Panel],
                      hdri: str | Path | None = None):
        """Render a sequence of single-panel frames reusing one output texture; yields (h, w, 3) uint8 RGB."""
        import wgpu

        dev = self.device
        out = dev.create_texture(size=(width, height, 1), format="rgba8unorm",
                                 usage=wgpu.TextureUsage.STORAGE_BINDING | wgpu.TextureUsage.COPY_SRC)
        view = out.create_view()
        env_view = self.env_texture(hdri).create_view()
        brdf_view = self.brdf_texture().create_view()
        try:
            for p in panels:
                enc = dev.create_command_encoder(label="patina-video-frame")
                ub = dev.create_buffer_with_data(data=p.pack(), usage=wgpu.BufferUsage.UNIFORM)
                entries = [{"binding": 0, "resource": {"buffer": ub}}]
                entries += [{"binding": 1 + k, "resource": t.create_view()} for k, t in enumerate(p.texset.textures)]
                entries.append({"binding": 5, "resource": view})
                entries.append({"binding": 6, "resource": env_view})
                entries.append({"binding": 7, "resource": brdf_view})
                bg = dev.create_bind_group(layout=self.bgl, entries=entries)
                cp = enc.begin_compute_pass()
                cp.set_pipeline(self.pipeline)
                cp.set_bind_group(0, bg)
                g = (p.px + WG - 1) // WG
                cp.dispatch_workgroups(g, g, 1)
                cp.end()
                dev.queue.submit([enc.finish()])
                data = dev.queue.read_texture({"texture": out, "mip_level": 0, "origin": (0, 0, 0)},
                                              {"offset": 0, "bytes_per_row": 4 * width}, (width, height, 1))
                yield np.frombuffer(data, dtype=np.uint8).reshape(height, width, 4)[..., :3].copy()
        finally:
            out.destroy()

    @staticmethod
    def release(*sets: TexSet) -> None:
        """Destroy uploaded textures; only after the submit that used them."""
        for s in sets:
            for t in s.textures:
                t.destroy()
            s.textures = []


def renderer(device=None) -> SheetRenderer:
    if device is None:
        from patina.core.evaluator import get_evaluator

        device = get_evaluator()[0].device
    return SheetRenderer.for_device(device)
