"""Physically based HDRI IBL: Radiance .hdr loader, spherical GGX prefiltering, and split-sum BRDF LUT.

Generates two GPU textures (cached in-process and on disk):
  1. IBL atlas (128 x (64 * 6) rgba32float):
       levels 0..4: spherical GGX importance-sampled specular radiance for roughness 0.0, 0.25, 0.5, 0.75, 1.0
       level  5:    exact L0-L2 spherical harmonics cosine-weighted diffuse irradiance
  2. Split-sum BRDF LUT (64 x 64 rg32float):
       exact Hammersley GGX integration of (scale, bias) over (NdotV, roughness) for Karis/Filament
       split-sum IBL with Kulla-Conty multi-scattering energy compensation.

Zero extra dependencies (pure numpy).
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path

import numpy as np

ENV_W = 128
ENV_H = 64
ENV_LEVELS = 6
BRDF_SIZE = 64

_ENV_CACHE: dict[str | None, np.ndarray] = {}
_BRDF_CACHE: np.ndarray | None = None
_CACHE_DIR = Path.home() / ".cache" / "patina" / "ibl_v2"


# --------------------------------------------------------------------------- Radiance .hdr loader


def load_hdr(path: str | Path) -> np.ndarray:
    """Load a Radiance RGBE (.hdr) file into linear float32 (H, W, 3)."""
    data = Path(path).read_bytes()
    idx = 0
    while idx < len(data):
        nl = data.find(b"\n", idx)
        if nl < 0:
            raise ValueError(f"{path}: truncated HDR header")
        line = data[idx:nl].strip()
        idx = nl + 1
        if line == b"":
            break
    nl = data.find(b"\n", idx)
    if nl < 0:
        raise ValueError(f"{path}: missing HDR resolution line")
    res = data[idx:nl].decode("ascii", "replace").split()
    idx = nl + 1
    if len(res) != 4 or res[0] not in ("-Y", "+Y") or res[2] not in ("+X", "-X"):
        raise ValueError(f"{path}: unsupported HDR resolution header: {' '.join(res)}")
    h, w = int(res[1]), int(res[3])
    flip_y = res[0] == "+Y"
    flip_x = res[2] == "-X"

    rgbe = np.empty((h, w, 4), dtype=np.uint8)
    raw = memoryview(data)
    pos = idx
    for y in range(h):
        if w < 8 or w > 0x7FFF or pos + 4 > len(raw) or raw[pos] != 2 or raw[pos + 1] != 2 or (raw[pos + 2] & 0x80):
            end = pos + w * 4
            rgbe[y] = np.frombuffer(raw[pos:end], dtype=np.uint8).reshape(w, 4)
            pos = end
            continue
        scan_w = (raw[pos + 2] << 8) | raw[pos + 3]
        if scan_w != w:
            raise ValueError(f"{path}: scanline width mismatch ({scan_w} != {w})")
        pos += 4
        for c in range(4):
            x = 0
            while x < w:
                code = raw[pos]
                pos += 1
                if code > 128:
                    cnt = code - 128
                    rgbe[y, x:x + cnt, c] = raw[pos]
                    pos += 1
                    x += cnt
                else:
                    cnt = code
                    rgbe[y, x:x + cnt, c] = np.frombuffer(raw[pos:pos + cnt], dtype=np.uint8)
                    pos += cnt
                    x += cnt
    if flip_y:
        rgbe = rgbe[::-1]
    if flip_x:
        rgbe = rgbe[:, ::-1]

    e = rgbe[..., 3].astype(np.int32)
    scale = np.where(e > 0, np.ldexp(1.0, e - 136), 0.0).astype(np.float32)
    rgb = (rgbe[..., :3].astype(np.float32) + 0.5) * scale[..., None]
    return np.nan_to_num(np.clip(rgb, 0.0, 1e4), nan=0.0, posinf=1e4, neginf=0.0).astype(np.float32)


def _resize_eq(img: np.ndarray, w: int, h: int) -> np.ndarray:
    sh, sw = img.shape[:2]
    if sh == h and sw == w:
        return img.astype(np.float32, copy=False)
    ys = (np.arange(h, dtype=np.float32) + 0.5) * (sh / h) - 0.5
    xs = (np.arange(w, dtype=np.float32) + 0.5) * (sw / w) - 0.5
    y0 = np.clip(np.floor(ys).astype(np.int32), 0, sh - 1)
    y1 = np.clip(y0 + 1, 0, sh - 1)
    wy = (ys - np.floor(ys))[:, None, None]
    x0 = np.floor(xs).astype(np.int32) % sw
    x1 = (x0 + 1) % sw
    wx = (xs - np.floor(xs))[None, :, None]
    top = img[y0][:, x0] * (1.0 - wx) + img[y0][:, x1] * wx
    bot = img[y1][:, x0] * (1.0 - wx) + img[y1][:, x1] * wx
    return (top * (1.0 - wy) + bot * wy).astype(np.float32)


# --------------------------------------------------------------------------- High-DR Studio HDRI


def default_studio_hdri(w: int = ENV_W, h: int = ENV_H) -> np.ndarray:
    """High-dynamic-range photographic studio HDRI (50:1+ contrast, dark negative-fill walls,
    crisp overhead/side lightbanks, neutral overall exposure ~1.0)."""
    u = (np.arange(w, dtype=np.float32) + 0.5) / w
    v = (np.arange(h, dtype=np.float32) + 0.5) / h
    phi = (u - 0.5) * (2.0 * math.pi)
    theta = v * math.pi
    st = np.sin(theta)[:, None]
    ct = np.cos(theta)[:, None]
    dx = st * np.sin(phi)[None, :]
    dy = -ct * np.ones((1, w), dtype=np.float32)
    dz = st * np.cos(phi)[None, :]
    up = -dy

    # Dark studio enclosure (negative fill) so glossy reflections and shadows have real depth
    base = np.where(up >= 0.0,
                    0.045 + 0.075 * np.power(np.clip(up, 0.0, 1.0), 0.8),
                    0.015 + 0.030 * np.exp(up * 6.0))
    rgb = np.stack([base * 0.96, base * 0.99, base * 1.05], axis=-1).astype(np.float32)

    def lightbank(lx, ly, lz, color, inner, outer):
        n = math.sqrt(lx * lx + ly * ly + lz * lz)
        d = dx * (lx / n) + dy * (ly / n) + dz * (lz / n)
        t = np.clip((d - outer) / max(inner - outer, 1e-5), 0.0, 1.0)
        s = t * t * (3.0 - 2.0 * t)
        rgb[:] += s[..., None] * np.array(color, dtype=np.float32)[None, None, :]

    # Primary upper-left studio key bank (crisp high-DR rectangular-ish bank)
    lightbank(-0.48, -0.68, 0.55, (7.5, 7.25, 6.9), 0.945, 0.84)
    # Cool right-side strip softbox (creates classic LookDev reflection split on spheres)
    lightbank(0.82, -0.32, 0.47, (3.2, 3.5, 4.0), 0.95, 0.82)
    # Overhead top softbox (broad top illumination)
    lightbank(0.05, -0.96, 0.28, (2.2, 2.25, 2.35), 0.90, 0.65)
    # Subtle rear-left rim strip
    lightbank(-0.72, -0.38, -0.58, (1.8, 1.95, 2.2), 0.95, 0.83)
    # Very subtle front fill bounce so shadow side isn't crushed black
    lightbank(0.20, 0.15, 0.97, (0.35, 0.36, 0.38), 0.70, 0.0)
    return rgb


# --------------------------------------------------------------------------- Hammersley & GGX math


def _radical_inverse_vdc(n: int) -> np.ndarray:
    i = np.arange(n, dtype=np.uint32)
    bits = ((i << np.uint32(16)) | (i >> np.uint32(16)))
    bits = ((bits & np.uint32(0x55555555)) << np.uint32(1)) | ((bits & np.uint32(0xAAAAAAAA)) >> np.uint32(1))
    bits = ((bits & np.uint32(0x33333333)) << np.uint32(2)) | ((bits & np.uint32(0xCCCCCCCC)) >> np.uint32(2))
    bits = ((bits & np.uint32(0x0F0F0F0F)) << np.uint32(4)) | ((bits & np.uint32(0xF0F0F0F0)) >> np.uint32(4))
    bits = ((bits & np.uint32(0x00FF00FF)) << np.uint32(8)) | ((bits & np.uint32(0xFF00FF00)) >> np.uint32(8))
    return bits.astype(np.float64) * 2.3283064365386963e-10


def _sample_eq_dirs(env: np.ndarray, dx: np.ndarray, dy: np.ndarray, dz: np.ndarray) -> np.ndarray:
    """Bilinear sample equirectangular (H, W, 3) at arbitrary 3D unit direction arrays."""
    h, w = env.shape[:2]
    phi = np.arctan2(dx, dz)
    u = phi / (2.0 * math.pi) + 0.5
    v = np.arccos(np.clip(-dy, -1.0, 1.0)) / math.pi
    fx = u * w - 0.5
    fy = v * h - 0.5
    x0 = np.floor(fx).astype(np.int32) % w
    x1 = (x0 + 1) % w
    y0 = np.clip(np.floor(fy).astype(np.int32), 0, h - 1)
    y1 = np.clip(y0 + 1, 0, h - 1)
    wx = (fx - np.floor(fx))[..., None].astype(np.float32)
    wy = (fy - np.floor(fy))[..., None].astype(np.float32)
    top = env[y0, x0] * (1.0 - wx) + env[y0, x1] * wx
    bot = env[y1, x0] * (1.0 - wx) + env[y1, x1] * wx
    return top * (1.0 - wy) + bot * wy


def _sh_irradiance(env: np.ndarray) -> np.ndarray:
    """Exact L0-L2 spherical harmonics cosine-weighted diffuse irradiance (divided by pi)."""
    h, w = env.shape[:2]
    u = (np.arange(w, dtype=np.float64) + 0.5) / w
    v = (np.arange(h, dtype=np.float64) + 0.5) / h
    phi = (u - 0.5) * (2.0 * math.pi)
    theta = v * math.pi
    st = np.sin(theta)[:, None]
    ct = np.cos(theta)[:, None]
    dx = st * np.sin(phi)[None, :]
    dy = -ct * np.ones((1, w), dtype=np.float64)
    dz = st * np.cos(phi)[None, :]

    dw = st * (math.pi / h) * (2.0 * math.pi / w)
    basis = np.stack([
        np.full_like(dx, 0.282095),
        0.488603 * dy,
        0.488603 * dz,
        0.488603 * dx,
        1.092548 * dx * dy,
        1.092548 * dy * dz,
        0.315392 * (3.0 * dz * dz - 1.0),
        1.092548 * dx * dz,
        0.546274 * (dx * dx - dy * dy),
    ], axis=0)
    a = np.array([1.0, 2.0 / 3.0, 2.0 / 3.0, 2.0 / 3.0, 0.25, 0.25, 0.25, 0.25, 0.25], dtype=np.float64)
    ew = env.astype(np.float64) * dw[..., None]
    coeffs = np.einsum("khw,hwc->kc", basis, ew)
    irr = np.einsum("k,kc,khw->hwc", a, coeffs, basis)
    return np.maximum(irr, 0.0).astype(np.float32)


def _prefilter_ggx_level(env: np.ndarray, roughness: float, samples: int = 64) -> np.ndarray:
    """True spherical GGX importance-sampled specular prefiltering for one roughness level."""
    if roughness <= 1e-3:
        return env.copy()
    h, w = env.shape[:2]
    u = (np.arange(w, dtype=np.float32) + 0.5) / w
    v = (np.arange(h, dtype=np.float32) + 0.5) / h
    phi = (u - 0.5) * (2.0 * math.pi)
    theta = v * math.pi
    st = np.sin(theta)[:, None]
    ct = np.cos(theta)[:, None]
    nx = (st * np.sin(phi)[None, :]).astype(np.float32)
    ny = (-ct * np.ones((1, w), dtype=np.float32)).astype(np.float32)
    nz = (st * np.cos(phi)[None, :]).astype(np.float32)

    # Tangent frame (T, B, N) per direction on the sphere
    use_z = np.abs(ny) < 0.999
    upx = np.where(use_z, 0.0, 1.0).astype(np.float32)
    upy = np.where(use_z, -1.0, 0.0).astype(np.float32)
    upz = np.zeros_like(nx)
    tx = upy * nz - upz * ny
    ty = upz * nx - upx * nz
    tz = upx * ny - upy * nx
    tl = np.maximum(np.sqrt(tx * tx + ty * ty + tz * tz), 1e-6)
    tx, ty, tz = tx / tl, ty / tl, tz / tl
    bx = ny * tz - nz * ty
    by = nz * tx - nx * tz
    bz = nx * ty - ny * tx

    a = float(roughness * roughness)
    a2 = a * a
    xi1 = (np.arange(samples, dtype=np.float64) + 0.5) / samples
    xi2 = _radical_inverse_vdc(samples)
    phi_h = 2.0 * math.pi * xi1
    cos_th = np.sqrt((1.0 - xi2) / np.maximum(1.0 + (a2 - 1.0) * xi2, 1e-7))
    sin_th = np.sqrt(np.maximum(1.0 - cos_th * cos_th, 0.0))
    hx_t = (np.cos(phi_h) * sin_th).astype(np.float32)
    hy_t = (np.sin(phi_h) * sin_th).astype(np.float32)
    hz_t = cos_th.astype(np.float32)

    acc = np.zeros((h, w, 3), dtype=np.float32)
    wsum = np.zeros((h, w, 1), dtype=np.float32)
    for k in range(samples):
        hx = tx * hx_t[k] + bx * hy_t[k] + nx * hz_t[k]
        hy = ty * hx_t[k] + by * hy_t[k] + ny * hz_t[k]
        hz = tz * hx_t[k] + bz * hy_t[k] + nz * hz_t[k]
        ndh = nx * hx + ny * hy + nz * hz
        lx = 2.0 * ndh * hx - nx
        ly = 2.0 * ndh * hy - ny
        lz = 2.0 * ndh * hz - nz
        ndl = np.maximum(nx * lx + ny * ly + nz * lz, 0.0)
        col = _sample_eq_dirs(env, lx, ly, lz)
        acc += col * ndl[..., None]
        wsum += ndl[..., None]
    return (acc / np.maximum(wsum, 1e-6)).astype(np.float32)


def build_brdf_lut(size: int = BRDF_SIZE, samples: int = 1024) -> np.ndarray:
    """Directional albedo of the GGX lobe (size x size x 3 float32; x = N.V, y = roughness): scale and bias for a Schlick
    Fresnel term, and the albedo with the exact dielectric Fresnel term at ior 1.5 (openpbr.wgsl)."""
    from patina.preview.openpbr import fresnel

    global _BRDF_CACHE
    if _BRDF_CACHE is not None and _BRDF_CACHE.shape[0] == size:
        return _BRDF_CACHE
    cache_file = _CACHE_DIR / f"brdf_lut4_{size}_{samples}.npy"
    if cache_file.is_file():
        lut = np.load(cache_file)
        if lut.shape == (size, size, 3):
            _BRDF_CACHE = lut.astype(np.float32)
            return _BRDF_CACHE

    ndv = np.maximum(np.linspace(0, 1, size), 1e-3)[None, :]          # x axis: NdotV, both ends included
    rough = np.maximum(np.linspace(0, 1, size), 0.02)[:, None]        # y axis: roughness, both ends included
    vx = np.sqrt(np.maximum(1.0 - ndv * ndv, 0.0))
    vz = ndv
    a = rough * rough
    a2 = a * a

    xi1 = (np.arange(samples, dtype=np.float64) + 0.5) / samples
    xi2 = _radical_inverse_vdc(samples)
    phi_h = 2.0 * math.pi * xi1

    A = np.zeros((size, size), dtype=np.float64)
    B = np.zeros((size, size), dtype=np.float64)
    D = np.zeros((size, size), dtype=np.float64)
    for k in range(samples):
        cos_th = np.sqrt((1.0 - xi2[k]) / np.maximum(1.0 + (a2 - 1.0) * xi2[k], 1e-7))
        sin_th = np.sqrt(np.maximum(1.0 - cos_th * cos_th, 0.0))
        hx = math.cos(phi_h[k]) * sin_th
        hz = cos_th
        vdh = np.maximum(vx * hx + vz * hz, 0.0)
        lz = np.maximum(2.0 * vdh * hz - vz, 0.0)
        ndl = lz
        ndh = np.maximum(hz, 1e-6)
        # Height-correlated Smith visibility (as in openpbr.wgsl)
        gv = ndl * np.sqrt(vz * vz * (1.0 - a2) + a2)
        gl = vz * np.sqrt(ndl * ndl * (1.0 - a2) + a2)
        vis = 0.5 / np.maximum(gv + gl, 1e-7)
        # Weight = 4 * V * NdotL * VdotH / NdotH
        g_vis = np.where(ndl > 0.0, 4.0 * vis * ndl * vdh / ndh, 0.0)
        fc = (1.0 - vdh) ** 5
        A += (1.0 - fc) * g_vis
        B += fc * g_vis
        D += fresnel(np.minimum(vdh, 1.0)) * g_vis

    lut = np.stack([A / samples, B / samples, D / samples], axis=-1).astype(np.float32)
    lut = np.clip(lut, 0.0, 1.0)
    try:
        _CACHE_DIR.mkdir(parents=True, exist_ok=True)
        np.save(cache_file, lut)
    except OSError:
        pass
    _BRDF_CACHE = lut
    return lut


def build_ibl_atlas(hdri_path: str | Path | None = None) -> np.ndarray:
    """Build (or return cached) ENV_W x (ENV_H * 6) rgba32float GGX-prefiltered IBL atlas."""
    key = str(Path(hdri_path).resolve()) if hdri_path is not None else None
    if key in _ENV_CACHE:
        return _ENV_CACHE[key]

    if key is None:
        tag = "default_studio_v2"
    else:
        st = Path(key).stat()
        tag = hashlib.sha256(f"{key}|{st.st_mtime_ns}|{st.st_size}".encode()).hexdigest()[:16]
    cache_file = _CACHE_DIR / f"env_{tag}_{ENV_W}x{ENV_H}.npy"
    if cache_file.is_file():
        atlas = np.load(cache_file)
        if atlas.shape == (ENV_H * ENV_LEVELS, ENV_W, 4):
            _ENV_CACHE[key] = atlas.astype(np.float32)
            return _ENV_CACHE[key]

    raw = _resize_eq(load_hdr(key), ENV_W, ENV_H) if key is not None else default_studio_hdri(ENV_W, ENV_H)
    irr = _sh_irradiance(raw)
    levels = [
        raw,
        _prefilter_ggx_level(raw, 0.25, samples=64),
        _prefilter_ggx_level(raw, 0.50, samples=64),
        _prefilter_ggx_level(raw, 0.75, samples=64),
        irr,
        irr,
    ]
    stacked = np.concatenate(levels, axis=0)
    atlas = np.ones((ENV_H * ENV_LEVELS, ENV_W, 4), dtype=np.float32)
    atlas[..., :3] = stacked
    try:
        _CACHE_DIR.mkdir(parents=True, exist_ok=True)
        np.save(cache_file, atlas)
    except OSError:
        pass
    _ENV_CACHE[key] = atlas
    return atlas
