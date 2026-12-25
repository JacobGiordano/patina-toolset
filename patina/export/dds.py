"""DDS: our own DX10 container, and block encoding through bc7enc_rdo.

- The container always has the DX10 extension header (148 bytes before the data), the full mip
  chain and the DXGI format we choose (``BC7_UNORM_SRGB`` included; bc7enc never writes sRGB).
- bc7enc (``toolchain/bin/bc7enc``) encodes one level, or one strip of
  rows of a level, per process. Its own header is stripped: 148 bytes (DX10) or 128 bytes (DX9
  ``ATI1``/``ATI2``). Blocks are row-major 4 x 4 blocks, so the strips of a level concatenate to the
  level's blocks.
- Without bc7enc the levels are written uncompressed (RGBA8, RG8, R8), with W611.
"""

from __future__ import annotations

import os
import shutil
import struct
import subprocess
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from patina.export.png import write_png

# DXGI formats used here
R8G8B8A8_UNORM, R8G8B8A8_UNORM_SRGB = 28, 29
R8G8_UNORM, R8_UNORM = 49, 61
BC4_UNORM, BC5_UNORM, BC7_UNORM, BC7_UNORM_SRGB = 80, 83, 98, 99

FORMAT_NAMES = {R8G8B8A8_UNORM: "R8G8B8A8_UNORM", R8G8B8A8_UNORM_SRGB: "R8G8B8A8_UNORM_SRGB",
                R8G8_UNORM: "R8G8_UNORM", R8_UNORM: "R8_UNORM", BC4_UNORM: "BC4_UNORM",
                BC5_UNORM: "BC5_UNORM", BC7_UNORM: "BC7_UNORM", BC7_UNORM_SRGB: "BC7_UNORM_SRGB"}
BLOCK_BYTES = {BC4_UNORM: 8, BC5_UNORM: 16, BC7_UNORM: 16, BC7_UNORM_SRGB: 16}
TEXEL_BYTES = {R8G8B8A8_UNORM: 4, R8G8B8A8_UNORM_SRGB: 4, R8G8_UNORM: 2, R8_UNORM: 1}
SRGB_FORMATS = {R8G8B8A8_UNORM_SRGB, BC7_UNORM_SRGB}

# kind of block encoding -> (bc7enc flags, compressed format, linear variant, uncompressed fallback)
KINDS = {
    "bc7_srgb": ([], BC7_UNORM_SRGB, R8G8B8A8_UNORM_SRGB),
    "bc7": ([], BC7_UNORM, R8G8B8A8_UNORM),
    "bc5": (["-5"], BC5_UNORM, R8G8_UNORM),
    "bc4": (["-4"], BC4_UNORM, R8_UNORM),
}

HEADER_BYTES = 148
DDSD_CAPS, DDSD_HEIGHT, DDSD_WIDTH, DDSD_PITCH = 0x1, 0x2, 0x4, 0x8
DDSD_PIXELFORMAT, DDSD_MIPMAPCOUNT, DDSD_LINEARSIZE = 0x1000, 0x20000, 0x80000
DDSCAPS_COMPLEX, DDSCAPS_TEXTURE, DDSCAPS_MIPMAP = 0x8, 0x1000, 0x400000
DDPF_FOURCC = 0x4
DIMENSION_TEXTURE2D = 3

STRIP_TEXELS = 1 << 18          # rows per bc7enc job: about 256K texels (512 x 512)


class EncoderError(RuntimeError):
    """bc7enc failed (E602)."""


def find_bc7enc() -> Path | None:
    """The encoder: ``PATINA_BC7ENC``, else ``toolchain/bin/bc7enc`` of the main repo or this
    checkout, else ``bc7enc`` on PATH. None when missing (or ``PATINA_BC7ENC=none``)."""
    env = os.environ.get("PATINA_BC7ENC")
    if env:
        if env.lower() == "none":
            return None
        p = Path(env)
        return p if p.is_file() and os.access(p, os.X_OK) else None
    here = Path(__file__).resolve()
    for root in here.parents:
        for cand in (root / "toolchain" / "bin" / name for name in ("bc7enc", "bc7enc.exe")):
            if cand.is_file() and os.access(cand, os.X_OK):
                return cand
    which = shutil.which("bc7enc")
    return Path(which) if which else None


def mip_count(size: int) -> int:
    return size.bit_length()   # size is a power of two: log2(size) + 1


def level_bytes(fmt: int, w: int, h: int) -> int:
    if fmt in BLOCK_BYTES:
        return max(1, (w + 3) // 4) * max(1, (h + 3) // 4) * BLOCK_BYTES[fmt]
    return w * h * TEXEL_BYTES[fmt]


def dds_header(fmt: int, width: int, height: int, mips: int) -> bytes:
    """The 148-byte header: "DDS ", DDS_HEADER (124 bytes) and DDS_HEADER_DXT10 (20 bytes)."""
    compressed = fmt in BLOCK_BYTES
    flags = DDSD_CAPS | DDSD_HEIGHT | DDSD_WIDTH | DDSD_PIXELFORMAT | DDSD_MIPMAPCOUNT
    flags |= DDSD_LINEARSIZE if compressed else DDSD_PITCH
    pitch = level_bytes(fmt, width, height) if compressed else width * TEXEL_BYTES[fmt]
    caps = DDSCAPS_TEXTURE | (DDSCAPS_COMPLEX | DDSCAPS_MIPMAP if mips > 1 else 0)
    pf = struct.pack("<II4s5I", 32, DDPF_FOURCC, b"DX10", 0, 0, 0, 0, 0)
    hdr = struct.pack("<7I", 124, flags, height, width, pitch, 0, mips)
    hdr += b"\0" * 44 + pf + struct.pack("<5I", caps, 0, 0, 0, 0)
    assert len(hdr) == 124
    dx10 = struct.pack("<5I", fmt, DIMENSION_TEXTURE2D, 0, 1, 0)   # misc 0, array size 1, alpha unknown
    return b"DDS " + hdr + dx10


def write_dds(path: str | Path, fmt: int, width: int, height: int, levels: list[bytes]) -> int:
    """Write the container; ``levels`` are the data of each mip, largest first. Returns bytes."""
    w, h = width, height
    for i, data in enumerate(levels):
        want = level_bytes(fmt, w, h)
        if len(data) != want:
            raise ValueError(f"mip {i} ({w}x{h}) has {len(data)} bytes, expected {want}")
        w, h = max(1, w // 2), max(1, h // 2)
    with open(path, "wb") as fp:
        fp.write(dds_header(fmt, width, height, len(levels)))
        for data in levels:
            fp.write(data)
    return HEADER_BYTES + sum(len(d) for d in levels)


@dataclass
class DdsInfo:
    width: int
    height: int
    mips: int
    fmt: int
    levels: list[bytes]

    @property
    def srgb(self) -> bool:
        return self.fmt in SRGB_FORMATS


def read_dds(path: str | Path) -> DdsInfo:
    """Parse a DX10 DDS written by ``write_dds`` (tests, tools)."""
    b = Path(path).read_bytes()
    if b[:4] != b"DDS " or b[84:88] != b"DX10":
        raise ValueError("not a DX10 DDS file")
    size, flags, h, w, pitch, depth, mips = struct.unpack_from("<7I", b, 4)
    fmt, dim, misc, arr, misc2 = struct.unpack_from("<5I", b, 128)
    mips = max(1, mips)
    pos, levels, lw, lh = HEADER_BYTES, [], w, h
    for _ in range(mips):
        n = level_bytes(fmt, lw, lh)
        levels.append(b[pos:pos + n])
        pos += n
        lw, lh = max(1, lw // 2), max(1, lh // 2)
    if pos != len(b):
        raise ValueError(f"DDS size mismatch: {len(b)} bytes, levels end at {pos}")
    return DdsInfo(w, h, mips, fmt, levels)


# --------------------------------------------------------------------------- bc7enc


def _pad4(img: np.ndarray) -> np.ndarray:
    """Pad a level smaller than one block to 4 x 4 by tiling it (the maps tile)."""
    h, w = img.shape[:2]
    ph, pw = (-h) % 4, (-w) % 4
    if not (ph or pw):
        return img
    pad = ((0, ph), (0, pw)) + ((0, 0),) * (img.ndim - 2)
    return np.pad(img, pad, mode="wrap")


def _strip_header(data: bytes) -> bytes:
    if data[:4] != b"DDS ":
        raise EncoderError("bc7enc wrote no DDS file")
    off = HEADER_BYTES if data[84:88] == b"DX10" else 128
    return data[off:]


def encode_blocks(bc7enc: Path, img: np.ndarray, kind: str, work: Path, tag: str) -> bytes:
    """Encode one image (h and w multiples of 4, or a level under 4 px) to raw blocks."""
    flags, fmt, _ = KINDS[kind]
    img = _pad4(img)
    h, w = img.shape[:2]
    work = Path(work).resolve()
    png, dds = work / f"{tag}.png", work / f"{tag}.dds"
    write_png(png, img, level=0)
    try:
        r = subprocess.run([str(bc7enc), "-q", "-g", *flags, str(png), str(dds)], cwd=work,
                           capture_output=True, text=True, timeout=600)
        if r.returncode != 0 or not dds.is_file():
            raise EncoderError(f"bc7enc {' '.join(flags) or '(BC7)'} exited with {r.returncode}: "
                               f"{(r.stdout + r.stderr).strip()[-400:]}")
        blocks = _strip_header(dds.read_bytes())
    finally:
        png.unlink(missing_ok=True)
        dds.unlink(missing_ok=True)
    want = (w // 4) * (h // 4) * BLOCK_BYTES[fmt]
    if len(blocks) != want:
        raise EncoderError(f"bc7enc wrote {len(blocks)} bytes of blocks for {w}x{h}, expected {want}")
    return blocks


def strips(h: int, w: int) -> list[tuple[int, int]]:
    """Row ranges of the bc7enc jobs for one level: multiples of 4 rows, about STRIP_TEXELS each."""
    if h <= 4:
        return [(0, h)]
    rows = max(4, (STRIP_TEXELS // max(w, 1)) // 4 * 4)
    return [(y, min(h, y + rows)) for y in range(0, h, rows)]


class LevelEncoder:
    """Submits the strips of each level to a bounded thread pool (each thread runs one bc7enc).

    ``busy_ms`` sums the wall time of every job (more than the elapsed time when jobs overlap)."""

    def __init__(self, pool: ThreadPoolExecutor, bc7enc: Path | None, work: Path):
        self.pool, self.bc7enc, self.work = pool, bc7enc, work
        self._n = 0
        self.busy_ms = 0.0
        self.jobs = 0

    def _job(self, img, kind, tag):
        t = time.perf_counter()
        try:
            return encode_blocks(self.bc7enc, img, kind, self.work, tag)
        finally:
            self.busy_ms += (time.perf_counter() - t) * 1e3     # float += under the GIL: good enough

    def submit(self, img: np.ndarray, kind: str) -> list[Future] | bytes:
        """Raw level data, or futures of its strips (in order) when encoding."""
        if self.bc7enc is None:
            return uncompressed_level(img, kind)
        h, w = img.shape[:2]
        futs = []
        for y0, y1 in strips(h, w):
            self._n += 1
            self.jobs += 1
            futs.append(self.pool.submit(self._job, np.ascontiguousarray(img[y0:y1]), kind,
                                         f"l{self._n}"))
        return futs


def collect(level) -> bytes:
    if isinstance(level, (bytes, bytearray)):
        return bytes(level)
    return b"".join(f.result() for f in level)


def uncompressed_level(img: np.ndarray, kind: str) -> bytes:
    if kind in ("bc7", "bc7_srgb"):
        a = img if img.ndim == 3 and img.shape[2] == 4 else _rgba(img)
    elif kind == "bc5":
        a = img[..., :2]
    else:
        a = img if img.ndim == 2 else img[..., 0]
    return np.ascontiguousarray(a, dtype=np.uint8).tobytes()


def _rgba(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    out = np.full((h, w, 4), 255, np.uint8)
    if img.ndim == 2:
        out[..., :3] = img[..., None]
    else:
        out[..., :img.shape[2]] = img
    return out


def output_format(kind: str, compressed: bool) -> int:
    _, fmt, fallback = KINDS[kind]
    return fmt if compressed else fallback
