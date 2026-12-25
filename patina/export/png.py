"""A small PNG writer (zlib and struct): 8- and 16-bit gray, gray+alpha, RGB and RGBA.

Pillow is not used for writing because its 16-bit RGB support is partial. The
writer uses the "Up" filter on every row (one vectorised numpy subtraction), which compresses
smooth texture maps well, and filter 0 ("None") when ``level`` is 0 (fast scratch files for the
block encoder).
"""

from __future__ import annotations

import struct
import zlib
from pathlib import Path

import numpy as np

_COLOUR_TYPE = {1: 0, 2: 4, 3: 2, 4: 6}   # channels -> PNG colour type


def _chunk(tag: bytes, data: bytes) -> bytes:
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)


def encode_png(img: np.ndarray, *, srgb: bool = False, level: int = 6) -> bytes:
    """PNG bytes of ``img``: uint8 or uint16, shape (h, w) or (h, w, c) with c in 1..4.

    ``srgb`` adds an sRGB chunk (rendering intent perceptual); without it no colour chunk is written
    (linear data maps: the reader takes the values as they are).
    """
    a = np.asarray(img)
    if a.dtype == np.uint8:
        depth = 8
    elif a.dtype == np.uint16:
        depth = 16
    else:
        raise TypeError(f"PNG data must be uint8 or uint16, got {a.dtype}")
    if a.ndim == 2:
        a = a[..., None]
    if a.ndim != 3 or a.shape[2] not in _COLOUR_TYPE:
        raise ValueError(f"PNG data must be (h, w) or (h, w, 1..4), got {a.shape}")
    h, w, c = a.shape
    if depth == 16:
        a = a.astype(">u2")                       # PNG is big-endian
    raw = np.ascontiguousarray(a).view(np.uint8).reshape(h, w * c * (depth // 8))
    if level > 0:
        filt = raw.copy()
        filt[1:] -= raw[:-1]                     # "Up": byte minus the byte above (mod 256)
        ftype = 2
    else:
        filt, ftype = raw, 0
    rows = np.empty((h, filt.shape[1] + 1), np.uint8)
    rows[:, 0] = ftype
    rows[:, 1:] = filt
    if level > 0:
        rows[0, 0] = 0                           # the first row has no row above: filter None
        rows[0, 1:] = raw[0]
    ihdr = struct.pack(">IIBBBBB", w, h, depth, _COLOUR_TYPE[c], 0, 0, 0)
    out = [b"\x89PNG\r\n\x1a\n", _chunk(b"IHDR", ihdr)]
    if srgb:
        out.append(_chunk(b"sRGB", b"\x00"))
    out.append(_chunk(b"IDAT", zlib.compress(rows.tobytes(), level)))
    out.append(_chunk(b"IEND", b""))
    return b"".join(out)


def write_png(path: str | Path, img: np.ndarray, *, srgb: bool = False, level: int = 6) -> int:
    """Write ``img`` as a PNG; returns the file size in bytes."""
    data = encode_png(img, srgb=srgb, level=level)
    Path(path).write_bytes(data)
    return len(data)


def read_png(path: str | Path) -> np.ndarray:
    """Decode a PNG written by ``encode_png`` (any filter type, no interlace, no palette).

    For tests and tools: returns uint8 or uint16, (h, w) for gray, else (h, w, c).
    """
    data = Path(path).read_bytes()
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("not a PNG file")
    pos, idat, hdr = 8, [], None
    while pos < len(data):
        n, tag = struct.unpack(">I4s", data[pos:pos + 8])
        body = data[pos + 8:pos + 8 + n]
        if tag == b"IHDR":
            hdr = struct.unpack(">IIBBBBB", body)
        elif tag == b"IDAT":
            idat.append(body)
        pos += 12 + n
    w, h, depth, ctype, _, _, interlace = hdr
    if interlace or ctype not in (0, 2, 4, 6) or depth not in (8, 16):
        raise ValueError("unsupported PNG layout")
    c = {0: 1, 4: 2, 2: 3, 6: 4}[ctype]
    bpp = c * depth // 8
    stride = w * bpp
    buf = np.frombuffer(zlib.decompress(b"".join(idat)), np.uint8).reshape(h, stride + 1)
    out = np.zeros((h, stride), np.uint8)
    prev = np.zeros(stride, np.int32)
    for y in range(h):
        f, line = buf[y, 0], buf[y, 1:].astype(np.int32)
        if f == 0:
            cur = line
        elif f == 2:
            cur = (line + prev) & 255
        elif f in (1, 3, 4):
            cur = np.zeros(stride, np.int32)
            for x in range(stride):
                left = cur[x - bpp] if x >= bpp else 0
                up = prev[x]
                ul = prev[x - bpp] if x >= bpp else 0
                if f == 1:
                    pred = left
                elif f == 3:
                    pred = (left + up) // 2
                else:
                    p = left + up - ul
                    pa, pb, pc = abs(p - left), abs(p - up), abs(p - ul)
                    pred = left if pa <= pb and pa <= pc else (up if pb <= pc else ul)
                cur[x] = (line[x] + pred) & 255
        else:
            raise ValueError(f"bad PNG filter {f}")
        out[y] = cur
        prev = cur
    if depth == 16:
        arr = out.view(">u2").astype(np.uint16).reshape(h, w, c)
    else:
        arr = out.reshape(h, w, c)
    return arr[..., 0] if c == 1 else arr
