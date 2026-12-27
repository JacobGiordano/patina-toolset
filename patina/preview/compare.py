"""A scan and a recipe under the same daylight: a small path tracer straight above the tile (trace.wgsl) with the preview's OpenPBR
surface. Sun, sky and the light between the stones are found by rays through the height field, as in RTX Remix with displacement
on; ao maps are not used (scans ship them darker than their own relief, so they would favour the scan)."""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np

from patina.preview import gpu as G
from patina.preview import openpbr
from patina.tex import height_fit

SHADER = Path(__file__).with_name("trace.wgsl")
SUN = (-0.52, -0.52, 0.68)            # upper left, 43 degrees above the surface
SUN_SHARE, SUN_RADIUS = 0.72, 0.012   # of the light on open level ground (the rest is sky); radians, a little hazy
BOUNCES = 2
_PIPES: dict = {}


def fit_depth(height: np.ndarray, normal: np.ndarray) -> float:
    """How deep height 0..1 is, in tile widths, so that its slopes are those of the normal map (unit vectors, y down); 0 when the two
    show different reliefs. Shadows need this number right, and maps without a unit do not have it."""
    return height_fit.scale(height, normal)[0]


def _pipeline(device):
    p = _PIPES.get(id(device))
    if p is None or p[0] is not device:
        mod = device.create_shader_module(label="patina-trace", code=openpbr.source() + SHADER.read_text())
        p = _PIPES[id(device)] = (device, device.create_compute_pipeline(layout="auto", compute={"module": mod, "entry_point": "main"}))
    return p[1]


def _highest(z: np.ndarray, r: int) -> np.ndarray:
    """The highest value within r + 1 texels across and down, wrapped (one more than r: heights are read between texels)."""
    for axis in (0, 1):
        have, want = 0, r + 1
        while have < want:
            k = min(max(have, 1), want - have)
            z = np.maximum(z, np.maximum(np.roll(z, k, axis), np.roll(z, -k, axis)))
            have += k
    return z


def trace(maps: dict, *, depth: float, crop=None, spp: int = 48, bounces: int = BOUNCES, sun=SUN, above: float | None = None, device=None) -> np.ndarray:
    """Linear radiance (w, w, 3), scaled so that a white level surface in the open is 1. maps: albedo linear, normal (unit, y down),
    roughness, metallic, height 0..1; depth in tile widths; crop (x, y, w) in texels.
    above: seen from so many degrees above the surface, from the lower border of the tile, instead of straight down; the picture is then lower by the sine of it."""
    import wgpu

    n = maps["albedo"].shape[0]
    x, y, w = crop or (0, 0, n)
    r = G.renderer(device)
    dev, B = r.device, wgpu.BufferUsage
    z = maps["height"].astype(np.float32) * depth * n
    layers = [np.concatenate([maps["albedo"], maps["roughness"][..., None]], -1), np.concatenate([maps["normal"], z[..., None]], -1),
              np.stack([maps["metallic"], _highest(z, 8), _highest(z, 32), np.zeros_like(z)], -1)]
    ts = r.upload([np.asarray(a, np.float32) for a in layers])
    acc = dev.create_buffer(size=w * w * 16, usage=B.STORAGE | B.COPY_SRC)
    pipe, s = _pipeline(dev), np.asarray(sun, float) / np.linalg.norm(sun)
    rows, eye = w, (0.0, 0.0, 1.0, 0.0)
    if above is not None:
        from patina.preview.relief import rows_of

        rows, eye = rows_of(w, above), (0.0, float(np.cos(np.radians(above))), float(np.sin(np.radians(above))), 1.0)
    step = 4
    for i in range(0, spp, step):
        ub = dev.create_buffer_with_data(usage=B.UNIFORM, data=struct.pack(
            "<4I4I4f4f4f", n, w, i, min(step, spp - i), x, y, bounces, rows, *s, SUN_SHARE * np.pi / s[2],
            1 - SUN_SHARE, float(z.max()), SUN_RADIUS, 0.0, *eye))
        bg = dev.create_bind_group(layout=pipe.get_bind_group_layout(0), entries=[
            {"binding": 0, "resource": {"buffer": ub}}, *({"binding": 1 + k, "resource": t.create_view()} for k, t in enumerate(ts.textures)),
            {"binding": 4, "resource": r.brdf_texture().create_view()}, {"binding": 5, "resource": {"buffer": acc}}])
        enc = dev.create_command_encoder(label="patina-trace")
        cp = enc.begin_compute_pass()
        cp.set_pipeline(pipe)
        cp.set_bind_group(0, bg)
        cp.dispatch_workgroups((w + 7) // 8, (rows + 7) // 8)
        cp.end()
        dev.queue.submit([enc.finish()])
    out = np.frombuffer(dev.queue.read_buffer(acc), np.float32).reshape(w, w, 4)[:rows]
    img = out[..., :3] / out[..., 3:]
    r.release(ts)
    acc.destroy()
    return img


def display(x: np.ndarray) -> np.ndarray:
    """Linear light to sRGB 0..1: untouched up to 0.6, a soft shoulder above."""
    x = np.where(x > 0.6, 0.6 + 0.4 * (1 - np.exp(-(x - 0.6) / 0.4)), np.maximum(x, 0))
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * x ** (1 / 2.4) - 0.055).astype(np.float32)


def lit(maps: dict, *, crop=None, spp: int = 48, device=None) -> tuple[np.ndarray, np.ndarray]:
    """(the material, its relief in plain grey) as sRGB 0..1, one pixel per texel. maps as in trace(); height in any unit with depth =
    tile widths per unit, or depth None: fitted to the normals."""
    n = maps["albedo"].shape[0]
    h = maps["height"].astype(np.float32)
    lo, hi = float(h.min()), float(h.max())
    h = (h - lo) / max(hi - lo, 1e-9)
    depth = maps["depth"] * (hi - lo) if maps.get("depth") else fit_depth(h, maps["normal"])
    m = {**maps, "height": h, "metallic": maps.get("metallic", np.zeros((n, n), np.float32))}
    grey = {**m, "albedo": np.full((n, n, 3), 0.35, np.float32), "roughness": np.full((n, n), 0.9, np.float32), "metallic": np.zeros((n, n), np.float32)}
    return (display(trace(m, depth=depth, crop=crop, spp=spp, device=device)),
            display(trace(grey, depth=depth, crop=crop, spp=max(spp // 2, 8), device=device)))
