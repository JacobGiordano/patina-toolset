"""GPU mip chains and 8-bit packing for export (``mips.wgsl``).

Albedo, normal, roughness and metallic of a surface are shrunk together, so that every level reflects like
the texels it replaces (``patina/tex/wgsl/lib/surface.wgsl`` says how; bumps lost from the normals become
roughness, metal keeps its light). Every other map is a 2 x 2 box of the level above it, in linear space.
Every level is packed to 8 bits on the GPU in its final encoding (sRGB for colour, octahedral or
0.5 + 0.5 n for normals) and only the packed bytes are read back. The surface maps go through the GPU in
strips of rows and the other maps one by one, so the peak is well below the size of all maps.
"""

from __future__ import annotations

import struct
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from patina.tex.reference.surface import box_down  # noqa: F401  (one level of a map on its own; tests use it from here)

SHADER = Path(__file__).with_name("mips.wgsl")
SURFACE_LIB = Path(__file__).resolve().parent.parent / "tex" / "wgsl" / "lib" / "surface.wgsl"
SURFACE = ("albedo", "normal", "roughness", "metallic")   # the maps shrunk together
STRIP_ROWS = 1024
WG = 8

# pack modes (mips.wgsl)
PACK_LINEAR, PACK_SRGB, PACK_OCTA, PACK_TANGENT = 0, 1, 2, 3


@dataclass
class MapSpec:
    """One exported map: its level-0 values and how to encode them."""

    name: str
    data: np.ndarray            # float32 (h, w) for gray maps, (h, w, 4) for colour/normal maps
    pack: int = PACK_LINEAR     # for (h, w, 4) data
    normal: bool = False        # mips renormalise XYZ
    flip_y: bool = False        # negate the normal's y before encoding
    mips: bool = True


@dataclass
class PackedMap:
    name: str
    levels: list[np.ndarray]    # uint8 (h, w) or (h, w, 4), largest first
    gpu_ms: float = 0.0         # upload, mips, packing and readback, wall clock


@dataclass
class MipTimings:
    upload_ms: float = 0.0
    compute_ms: float = 0.0
    readback_ms: float = 0.0
    per_map: dict[str, float] = field(default_factory=dict)


class MipRenderer:
    """Compiled export pipelines for one device (kept for the process)."""

    _cache: dict[int, "MipRenderer"] = {}

    def __init__(self, device):
        import wgpu

        self.device = device
        mod = device.create_shader_module(label="patina-export-mips", code=SURFACE_LIB.read_text() + SHADER.read_text())
        self.pipes = {}
        for entry in ("down_rgba", "down_r", "pack_rgba", "pack_r", "gather", "resolve"):
            p = device.create_compute_pipeline(label=f"export-{entry}", layout=wgpu.AutoLayoutMode.auto,
                                               compute={"module": mod, "entry_point": entry})
            self.pipes[entry] = (p, p.get_bind_group_layout(0))
        self._rb_buf = None     # packed-level readback buffer, reused (BatchReadback)

    @classmethod
    def for_device(cls, device) -> "MipRenderer":
        r = cls._cache.get(id(device))
        if r is None or r.device is not device:
            r = cls(device)
            cls._cache[id(device)] = r
        return r

    # ------------------------------------------------------------------ helpers
    def _tex(self, w, h, fmt, usage):
        return self.device.create_texture(size=(w, h, 1), format=fmt, usage=usage)

    def _ubuf(self, mode, flip, w, h):
        import wgpu

        return self.device.create_buffer_with_data(data=struct.pack("<4I", mode, flip, w, h),
                                                   usage=wgpu.BufferUsage.UNIFORM)

    def _dispatch(self, enc, entry, bindings, gx, gy):
        p, bgl = self.pipes[entry]
        bg = self.device.create_bind_group(layout=bgl, entries=bindings)
        cp = enc.begin_compute_pass()
        cp.set_pipeline(p)
        cp.set_bind_group(0, bg)
        cp.dispatch_workgroups(-(-gx // WG), -(-gy // WG), 1)
        cp.end()

    def _pack(self, enc, spec, tex, w, h):
        """Record the packing of one level; -> its r32uint texture (four gray texels per word)."""
        import wgpu

        U = wgpu.TextureUsage
        gray = spec.data.ndim == 2
        ow = -(-w // 4) if gray else w
        out = self._tex(ow, h, "r32uint", U.STORAGE_BINDING | U.COPY_SRC)
        ub = self._ubuf(spec.pack, 1 if spec.flip_y else 0, w, h)
        self._dispatch(enc, "pack_r" if gray else "pack_rgba", [
            {"binding": 0, "resource": {"buffer": ub, "offset": 0, "size": 16}},
            {"binding": 3 if gray else 1, "resource": tex.create_view()},
            {"binding": 5, "resource": out.create_view()}], ow, h)
        return out

    def _finish(self, enc, items):
        """Submit ``enc`` with the copies of ``items`` (key, spec, packed texture, w) and read them:
        {key: uint8 (h, w) or (h, w, 4)}. Every copy rides in the same command buffer and lands in one
        mappable buffer, reused across maps and calls."""
        from patina.core.evaluator import BatchReadback
        from patina.core.registry import Id

        rb, self._rb_buf = BatchReadback.reusing(self.device, [(k, t, Id) for k, _, t, _ in items], self._rb_buf)
        rb.record(enc)
        self.device.queue.submit([enc.finish()])
        t = time.perf_counter()
        raw = rb.read()
        out = {}
        for k, spec, tex, w in items:
            b = raw[k].view(np.uint8).reshape(tex.size[1], -1, *(() if spec.data.ndim == 2 else (4,)))
            out[k] = np.ascontiguousarray(b[:, :w])
        return out, (time.perf_counter() - t) * 1e3

    # ------------------------------------------------------------------ run
    def run_surface(self, specs: dict[str, MapSpec], timings: MipTimings | None = None) -> dict[str, PackedMap]:
        """The full mip chains of a surface's four maps, shrunk together (square, a power of two)."""
        import wgpu

        U = wgpu.TextureUsage
        dev = self.device
        t0 = time.perf_counter()
        up_ms = rb_ms = 0.0
        maps = {k: np.ascontiguousarray(specs[k].data, dtype=np.float32) for k in SURFACE}
        n = maps["albedo"].shape[0]
        fmts = {k: ("r32float", 4) if maps[k].ndim == 2 else ("rgba32float", 16) for k in SURFACE}
        rw = U.TEXTURE_BINDING | U.STORAGE_BINDING
        rows = min(n, STRIP_ROWS)
        strip = {k: self._tex(n, rows, fmts[k][0], U.TEXTURE_BINDING | U.COPY_DST) for k in SURFACE}
        sums = [self._tex(n // 2, n // 2, "rgba32float", rw) for _ in range(3)]
        got = {k: [] for k in SURFACE}
        for y in range(0, n, rows):
            t = time.perf_counter()
            for k in SURFACE:
                fmt, bpt = fmts[k]
                dev.queue.write_texture({"texture": strip[k], "mip_level": 0, "origin": (0, 0, 0)}, maps[k][y:y + rows],
                                        {"offset": 0, "bytes_per_row": bpt * n}, (n, rows, 1))
            up_ms += (time.perf_counter() - t) * 1e3
            enc = dev.create_command_encoder(label="export-surface")
            items = [(k, specs[k], self._pack(enc, specs[k], strip[k], n, rows), n) for k in SURFACE]
            self._dispatch(enc, "gather", [
                {"binding": 0, "resource": {"buffer": self._ubuf(y // 2, 0, n, rows), "offset": 0, "size": 16}},
                *({"binding": 6 + i, "resource": strip[k].create_view()} for i, k in enumerate(SURFACE)),
                *({"binding": 10 + i, "resource": t.create_view()} for i, t in enumerate(sums))], n // 2, rows // 2)
            out, ms = self._finish(enc, items)
            rb_ms += ms
            for k in SURFACE:
                got[k].append(out[k])
            for _, _, t, _ in items:
                t.destroy()
        for t in strip.values():
            t.destroy()
        levels = {k: [np.concatenate(got[k]) if len(got[k]) > 1 else got[k][0]] for k in SURFACE}
        enc = dev.create_command_encoder(label="export-surface-mips")
        junk, items, s = list(sums), [], n // 2
        while True:
            full = [self._tex(s, s, fmts[k][0], rw) for k in SURFACE]
            junk += full
            self._dispatch(enc, "resolve", [
                {"binding": 0, "resource": {"buffer": self._ubuf(0, 0, s, s), "offset": 0, "size": 16}},
                *({"binding": 13 + i, "resource": t.create_view()} for i, t in enumerate(sums)),
                *({"binding": 16 + i, "resource": t.create_view()} for i, t in enumerate(full))], s, s)
            items += [((k, s), specs[k], self._pack(enc, specs[k], t, s, s), s) for k, t in zip(SURFACE, full)]
            if s == 1:
                break
            new = [self._tex(s // 2, s // 2, "rgba32float", rw) for _ in range(3)]
            for a, b in zip(sums, new):
                self._dispatch(enc, "down_rgba", [
                    {"binding": 0, "resource": {"buffer": self._ubuf(0, 0, s, s), "offset": 0, "size": 16}},
                    {"binding": 1, "resource": a.create_view()}, {"binding": 2, "resource": b.create_view()}], s // 2, s // 2)
            sums, s = new, s // 2
            junk += new
        out, ms = self._finish(enc, items)
        for (k, _), v in out.items():
            levels[k].append(v)
        for t in junk + [i[2] for i in items]:
            t.destroy()
        total = (time.perf_counter() - t0) * 1e3
        if timings is not None:
            timings.upload_ms += up_ms
            timings.readback_ms += rb_ms + ms
            timings.compute_ms += total - up_ms - rb_ms - ms
            timings.per_map["surface"] = total
        return {specs[k].name: PackedMap(specs[k].name, levels[k], total / len(SURFACE)) for k in SURFACE}

    def run(self, spec: MapSpec, timings: MipTimings | None = None) -> PackedMap:
        import wgpu

        U = wgpu.TextureUsage
        dev = self.device
        t0 = time.perf_counter()
        a = np.ascontiguousarray(spec.data, dtype=np.float32)
        gray = a.ndim == 2
        h, w = a.shape[:2]
        ffmt, bpt = ("r32float", 4) if gray else ("rgba32float", 16)
        usage = U.TEXTURE_BINDING | U.STORAGE_BINDING | U.COPY_DST
        chain = [self._tex(w, h, ffmt, usage)]
        dev.queue.write_texture({"texture": chain[0], "mip_level": 0, "origin": (0, 0, 0)}, a,
                                {"offset": 0, "bytes_per_row": bpt * w}, (w, h, 1))
        t1 = time.perf_counter()
        sizes = [(w, h)]
        if spec.mips:
            while sizes[-1] != (1, 1):
                pw, ph = sizes[-1]
                sizes.append((max(1, pw // 2), max(1, ph // 2)))
        enc = dev.create_command_encoder(label=f"export-{spec.name}")
        for i in range(1, len(sizes)):
            pw, ph = sizes[i - 1]
            cw, ch = sizes[i]
            chain.append(self._tex(cw, ch, ffmt, usage))
            ub = self._ubuf(1 if spec.normal else 0, 0, pw, ph)
            if gray:
                self._dispatch(enc, "down_r", [
                    {"binding": 0, "resource": {"buffer": ub, "offset": 0, "size": 16}},
                    {"binding": 3, "resource": chain[i - 1].create_view()},
                    {"binding": 4, "resource": chain[i].create_view()}], cw, ch)
            else:
                self._dispatch(enc, "down_rgba", [
                    {"binding": 0, "resource": {"buffer": ub, "offset": 0, "size": 16}},
                    {"binding": 1, "resource": chain[i - 1].create_view()},
                    {"binding": 2, "resource": chain[i].create_view()}], cw, ch)
        items = [(i, spec, self._pack(enc, spec, chain[i], lw, lh), lw) for i, (lw, lh) in enumerate(sizes)]
        packed = [t for _, _, t, _ in items]
        t2 = time.perf_counter()
        out, _ = self._finish(enc, items)
        levels = [out[i] for i in range(len(sizes))]
        t3 = time.perf_counter()
        for t in chain + packed:
            t.destroy()
        if timings is not None:
            timings.upload_ms += (t1 - t0) * 1e3
            timings.compute_ms += (t2 - t1) * 1e3     # encode + submit; the GPU work ends in readback
            timings.readback_ms += (t3 - t2) * 1e3
            timings.per_map[spec.name] = (t3 - t0) * 1e3
        return PackedMap(spec.name, levels, (t3 - t0) * 1e3)


def build_mips(device, specs: list[MapSpec], timings: MipTimings | None = None) -> dict[str, PackedMap]:
    """Every map's levels. The maps named albedo (alpha = opacity), normal, roughness and metallic are one
    surface: given all four with mips, they are shrunk together."""
    r = MipRenderer.for_device(device)
    by = {s.name: s for s in specs}
    done = {}
    if all(k in by and by[k].mips for k in SURFACE) and by["albedo"].data.shape[0] > 1:
        done = r.run_surface({k: by[k] for k in SURFACE}, timings)
    return {s.name: done[s.name] if s.name in done else r.run(s, timings) for s in specs}


# --------------------------------------------------------------------------- numpy references (tests)


def srgb_encode(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * np.power(x, 1 / 2.4) - 0.055)


def octa_encode(n: np.ndarray) -> np.ndarray:
    """Hemisphere octahedral encode, values in 0..1 (internals 9; same maths as mips.wgsl)."""
    n = np.asarray(n, np.float64)[..., :3].copy()
    n[..., 2] = np.maximum(n[..., 2], 0.0)
    s = np.abs(n[..., 0]) + np.abs(n[..., 1]) + n[..., 2]
    s = np.where(s > 0, s, 1.0)
    qx, qy = n[..., 0] / s, n[..., 1] / s
    return np.stack([qx + qy, qx - qy], -1) * 0.5 + 0.5


def octa_decode(rg: np.ndarray) -> np.ndarray:
    """The runtime's decode (packing.slangh unsignedOctahedralToHemisphereDirection), 0..1 in."""
    p = np.asarray(rg, np.float64) * 2.0 - 1.0
    t = np.stack([(p[..., 0] + p[..., 1]) * 0.5, (p[..., 0] - p[..., 1]) * 0.5], -1)
    v = np.concatenate([t, (1.0 - np.abs(t[..., 0]) - np.abs(t[..., 1]))[..., None]], -1)
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def q8(x: np.ndarray) -> np.ndarray:
    return np.floor(np.clip(x, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
