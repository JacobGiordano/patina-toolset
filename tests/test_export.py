"""Export (docs/export.md): PNG writer, DDS container, GPU mips, bc7enc round trip, Remix USD, CLI."""

from __future__ import annotations

import io
import json
import struct
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from patina.export import (ExportError, check_args, displacement, export_material, export_material_full)
from patina.export import dds as D
from patina.export import usd as U
from patina.export.mips import (PACK_OCTA, PACK_SRGB, PACK_TANGENT, MapSpec, box_down,
                                build_mips, octa_decode, octa_encode, q8, srgb_encode)
from patina.export.png import encode_png, read_png, write_png

HERE = Path(__file__).parent
GOLDEN = HERE / "golden" / "export"
BC7ENC = D.find_bc7enc()
needs_bc7enc = pytest.mark.skipif(BC7ENC is None, reason="toolchain/bin/bc7enc not built")

RECIPE = """\
seed = 3
bumps = fbm(freq=4, octaves=3, seed=1)
base = surface(albedo=mix("#704020", "#c0a080", bumps), roughness=0.3 + 0.4 * bumps,
               metallic=bumps.levels(0.6, 0.7), height=bumps)
material(base=base, relief=0.02)
"""


@pytest.fixture(scope="module")
def device():
    from patina.core.evaluator import get_evaluator

    ev, _ = get_evaluator()
    return ev.device


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float("inf") if mse == 0 else 10 * np.log10(255.0 ** 2 / mse)


def smooth_image(n: int, c: int, seed: int = 0) -> np.ndarray:
    """A smooth uint8 test image (sums of low-frequency sines), like texture maps."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:n, 0:n] / n
    chans = []
    for _ in range(c):
        v = np.zeros((n, n))
        for _ in range(4):
            fx, fy, ph = rng.integers(1, 3), rng.integers(1, 3), rng.random() * 6.28
            v += np.sin(2 * np.pi * (fx * x + fy * y) + ph)
        chans.append((v - v.min()) / (v.max() - v.min()))
    a = np.stack(chans, -1) if c > 1 else chans[0]
    return np.floor(a * 255 + 0.5).astype(np.uint8)


# --------------------------------------------------------------------------- PNG


@pytest.mark.parametrize("shape,dtype", [((7, 5), np.uint8), ((6, 9, 3), np.uint8), ((4, 4, 4), np.uint8),
                                         ((5, 3), np.uint16), ((8, 6, 3), np.uint16), ((3, 3, 2), np.uint8)])
@pytest.mark.parametrize("level", [0, 6])
def test_png_round_trip(tmp_path, shape, dtype, level):
    rng = np.random.default_rng(1)
    a = rng.integers(0, np.iinfo(dtype).max + 1, size=shape, dtype=np.uint64).astype(dtype)
    p = tmp_path / "a.png"
    write_png(p, a, level=level)
    assert np.array_equal(read_png(p), a)
    if dtype == np.uint8 or a.ndim == 2:      # Pillow reads 8-bit and 16-bit gray exactly
        im = np.asarray(Image.open(p))
        assert np.array_equal(im.astype(np.int64), a.astype(np.int64))


def test_png_srgb_chunk():
    a = np.zeros((4, 4, 3), np.uint8)
    assert b"sRGB" in encode_png(a, srgb=True)
    assert b"sRGB" not in encode_png(a)
    assert encode_png(np.zeros((2, 2), np.uint16))[24:26] == bytes([16, 0])   # bit depth 16, gray


def test_png_rejects_bad_input():
    with pytest.raises(TypeError):
        encode_png(np.zeros((2, 2), np.float32))
    with pytest.raises(ValueError):
        encode_png(np.zeros((2, 2, 5), np.uint8))


# --------------------------------------------------------------------------- DDS container


def test_dds_header_bytes(tmp_path):
    levels = [bytes(D.level_bytes(D.BC7_UNORM_SRGB, s, s)) for s in (8, 4, 2, 1)]
    p = tmp_path / "a.dds"
    n = D.write_dds(p, D.BC7_UNORM_SRGB, 8, 8, levels)
    b = p.read_bytes()
    assert n == len(b) == 148 + 64 + 16 + 16 + 16
    assert b[:4] == b"DDS "
    size, flags, h, w, pitch, depth, mips = struct.unpack_from("<7I", b, 4)
    assert (size, h, w, pitch, depth, mips) == (124, 8, 8, 64, 0, 4)
    assert flags == 0x1 | 0x2 | 0x4 | 0x1000 | 0x20000 | 0x80000
    assert b[32:76] == bytes(44)                                   # reserved
    pf = struct.unpack_from("<II4s5I", b, 76)
    assert pf == (32, 0x4, b"DX10", 0, 0, 0, 0, 0)
    assert struct.unpack_from("<5I", b, 108) == (0x1000 | 0x8 | 0x400000, 0, 0, 0, 0)
    assert struct.unpack_from("<5I", b, 128) == (99, 3, 0, 1, 0)   # BC7_UNORM_SRGB, TEXTURE2D
    info = D.read_dds(p)
    assert info.srgb and info.mips == 4 and [len(x) for x in info.levels] == [64, 16, 16, 16]


def test_dds_uncompressed_header_uses_pitch(tmp_path):
    p = tmp_path / "r8.dds"
    D.write_dds(p, D.R8_UNORM, 16, 16, [bytes(16 * 16)])
    b = p.read_bytes()
    _, flags, _, _, pitch, _, mips = struct.unpack_from("<7I", b, 4)
    assert flags & 0x8 and not flags & 0x80000 and pitch == 16 and mips == 1
    assert struct.unpack_from("<I", b, 108)[0] == 0x1000          # no mip caps for one level
    assert not D.read_dds(p).srgb


def test_dds_rejects_wrong_level_size(tmp_path):
    with pytest.raises(ValueError):
        D.write_dds(tmp_path / "x.dds", D.BC4_UNORM, 8, 8, [bytes(31)])


def test_mip_count_and_level_bytes():
    assert [D.mip_count(s) for s in (1, 16, 2048, 4096)] == [1, 5, 12, 13]
    assert D.level_bytes(D.BC4_UNORM, 2, 2) == 8 and D.level_bytes(D.BC5_UNORM, 1, 1) == 16
    assert D.level_bytes(D.BC7_UNORM, 4096, 4096) == 1024 * 1024 * 16
    assert D.level_bytes(D.R8G8_UNORM, 4, 2) == 16


def test_strips_cover_level():
    for h, w in ((4096, 4096), (64, 64), (8, 8), (2, 2), (1, 1)):
        s = D.strips(h, w)
        assert s[0][0] == 0 and s[-1][1] == h
        assert all(a[1] == b[0] for a, b in zip(s, s[1:]))
        assert all((y1 - y0) % 4 == 0 for y0, y1 in s[:-1])


# --------------------------------------------------------------------------- GPU mips and packing


def _ref_chain(a: np.ndarray, normal=False) -> list[np.ndarray]:
    out = [a.astype(np.float64)]
    while out[-1].shape[0] > 1:
        m = box_down(out[-1])
        if normal:
            m = m.copy()
            m[..., :3] /= np.linalg.norm(m[..., :3], axis=-1, keepdims=True)
            m[..., 3] = 0.0
        out.append(m)
    return out


def test_gpu_mips_gray_and_srgb(device):
    rng = np.random.default_rng(2)
    g = rng.random((32, 32), dtype=np.float32)
    c = np.concatenate([rng.random((32, 32, 3), dtype=np.float32), rng.random((32, 32, 1), dtype=np.float32)], -1)
    pm = build_mips(device, [MapSpec("g", g), MapSpec("c", c, PACK_SRGB)])
    assert [lv.shape for lv in pm["g"].levels] == [(s, s) for s in (32, 16, 8, 4, 2, 1)]
    assert [lv.shape for lv in pm["c"].levels] == [(s, s, 4) for s in (32, 16, 8, 4, 2, 1)]
    for lv, ref in zip(pm["g"].levels, _ref_chain(g)):
        assert np.abs(lv.astype(int) - q8(ref).astype(int)).max() <= 1
    for lv, ref in zip(pm["c"].levels, _ref_chain(c)):
        want = np.concatenate([q8(srgb_encode(ref[..., :3])), q8(ref[..., 3:])], -1)
        assert np.abs(lv.astype(int) - want.astype(int)).max() <= 1      # mips in linear, then sRGB


def test_gpu_mips_without_chain(device):
    g = np.full((16, 16), 0.5, np.float32)
    pm = build_mips(device, [MapSpec("g", g, mips=False)])
    assert len(pm["g"].levels) == 1 and pm["g"].levels[0].shape == (16, 16)
    assert int(pm["g"].levels[0][0, 0]) == 128


def _bumpy_normals(n=32):
    y, x = np.mgrid[0:n, 0:n] / n * 2 * np.pi
    v = np.stack([0.6 * np.sin(x), 0.5 * np.cos(2 * y), np.ones((n, n))], -1)
    v /= np.linalg.norm(v, axis=-1, keepdims=True)
    return np.concatenate([v, np.zeros((n, n, 1))], -1).astype(np.float32)


@pytest.mark.parametrize("flip", [False, True])
def test_gpu_normal_mips_octa(device, flip):
    nrm = _bumpy_normals()
    pm = build_mips(device, [MapSpec("n", nrm, PACK_OCTA, normal=True, flip_y=flip)])
    for lv, ref in zip(pm["n"].levels, _ref_chain(nrm, normal=True)):
        r = ref[..., :3].copy()
        if flip:
            r[..., 1] = -r[..., 1]
        assert np.abs(lv[..., :2].astype(int) - q8(octa_encode(r)).astype(int)).max() <= 1
        assert (lv[..., 2] == 0).all() and (lv[..., 3] == 255).all()
        dec = octa_decode(lv[..., :2] / 255.0)
        cosang = np.clip(np.sum(dec * r, -1), -1, 1)
        assert np.degrees(np.arccos(cosang)).max() < 1.5        # 8-bit octahedral precision


def test_gpu_normal_tangent_pack(device):
    nrm = _bumpy_normals(16)
    pm = build_mips(device, [MapSpec("n", nrm, PACK_TANGENT, normal=True, flip_y=True, mips=False)])
    r = nrm[..., :3].astype(np.float64).copy()
    r[..., 1] = -r[..., 1]
    assert np.abs(pm["n"].levels[0][..., :3].astype(int) - q8(r * 0.5 + 0.5).astype(int)).max() <= 1


@pytest.mark.parametrize("n", [16, 64])
def test_gpu_surface_mips_match_the_mirror(device, monkeypatch, n):
    """All four surface maps with mips are shrunk together, strips and all (which is right: test_known_answers)."""
    from patina.export import mips as M
    from patina.tex.reference.surface import shrink

    monkeypatch.setattr(M, "STRIP_ROWS", 16)
    rng = np.random.default_rng(8)
    nrm = _bumpy_normals(n)
    maps = {"albedo": rng.random((n, n, 4), np.float32), "normal": nrm, "roughness": rng.random((n, n), np.float32),
            "metallic": (rng.random((n, n)) > 0.7).astype(np.float32)}
    pm = build_mips(device, [MapSpec("albedo", maps["albedo"], PACK_SRGB), MapSpec("normal", nrm, PACK_OCTA, normal=True),
                             MapSpec("roughness", maps["roughness"]), MapSpec("metallic", maps["metallic"]),
                             MapSpec("height", maps["roughness"])])
    assert list(pm) == ["albedo", "normal", "roughness", "metallic", "height"]
    ref = {**maps, "albedo": maps["albedo"][..., :3], "opacity": maps["albedo"][..., 3]}
    for i in range(len(pm["albedo"].levels)):
        r = ref if i == 0 else shrink({**ref}, 2 ** i)
        s = n >> i
        want = {"albedo": np.dstack([q8(srgb_encode(r["albedo"])), q8(r["opacity"])]), "normal": q8(octa_encode(r["normal"])),
                "roughness": q8(r["roughness"]), "metallic": q8(r["metallic"])}
        for k, w in want.items():
            got = pm[k].levels[i][..., :2] if k == "normal" else pm[k].levels[i]
            assert got.shape[:2] == (s, s)
            assert np.abs(got.astype(int) - w.astype(int)).max() <= 1, (k, i)


def test_octa_encode_is_inverse_of_runtime_decode():
    rng = np.random.default_rng(5)
    v = rng.normal(size=(2000, 3))
    v[:, 2] = np.abs(v[:, 2]) + 0.05
    v /= np.linalg.norm(v, axis=-1, keepdims=True)
    assert np.allclose(octa_decode(octa_encode(v)), v, atol=1e-9)
    # +x stays +x, and a normal tilted towards +y (down the image, DirectX) decodes with y > 0
    assert octa_decode(octa_encode(np.array([0.0, 0.5, 0.866])))[1] > 0


# --------------------------------------------------------------------------- bc7enc


def _single_level_dds(fmt: int, w: int, h: int, data: bytes) -> Image.Image:
    buf = io.BytesIO(D.dds_header(fmt, w, h, 1) + data)
    im = Image.open(buf)
    im.load()
    return im


@needs_bc7enc
def test_bc7enc_strips_equal_whole_level(tmp_path):
    img = smooth_image(64, 3, seed=3)
    whole = D.encode_blocks(BC7ENC, img, "bc7", tmp_path, "whole")
    parts = b"".join(D.encode_blocks(BC7ENC, img[y:y + 16], "bc7", tmp_path, f"s{y}") for y in range(0, 64, 16))
    assert whole == parts
    assert not list(tmp_path.iterdir())      # scratch files removed


@needs_bc7enc
@pytest.mark.parametrize("kind,chans,threshold", [("bc7_srgb", 4, 30.0), ("bc5", 3, 36.0), ("bc4", 1, 36.0)])
def test_bc_round_trip_every_level(tmp_path, kind, chans, threshold, monkeypatch):
    monkeypatch.setattr(D, "STRIP_TEXELS", 64 * 16)      # force several strips per level
    img = smooth_image(64, chans, seed=7)
    levels = [img]
    while levels[-1].shape[0] > 1:
        levels.append(q8(box_down(levels[-1].astype(np.float64) / 255.0)))
    with ThreadPoolExecutor(4) as pool:
        enc = D.LevelEncoder(pool, BC7ENC, tmp_path)
        data = [D.collect(enc.submit(lv, kind)) for lv in levels]
    fmt = D.output_format(kind, True)
    p = tmp_path / "t.dds"
    D.write_dds(p, fmt, 64, 64, data)
    info = D.read_dds(p)
    assert info.mips == 7 and info.fmt == fmt
    for i, (lv, blob) in enumerate(zip(levels, info.levels)):
        s = lv.shape[0]
        dec = np.asarray(_single_level_dds(fmt, s, s, blob))
        if kind == "bc4":
            got, want = dec if dec.ndim == 2 else dec[..., 0], lv
        elif kind == "bc5":
            got, want = dec[..., :2], lv[..., :2]
        else:
            got, want = dec[..., :4], lv
        q = psnr(got, want)
        assert q >= (threshold if s >= 32 else threshold - 12), (kind, i, q)   # coarse levels: busier blocks


def test_uncompressed_level_layouts():
    img = smooth_image(8, 4)
    assert len(D.uncompressed_level(img, "bc7_srgb")) == 8 * 8 * 4
    assert D.uncompressed_level(img[..., :3], "bc5") == np.ascontiguousarray(img[..., :2]).tobytes()
    assert D.uncompressed_level(img[..., 0], "bc4") == img[..., 0].tobytes()


# --------------------------------------------------------------------------- USD


def _golden_material():
    return U.RemixMaterial("painted metal", {
        "albedo": "./textures/painted_metal_albedo.dds", "normal": "./textures/painted_metal_normal.dds",
        "roughness": "./textures/painted_metal_roughness.dds", "metallic": "./textures/painted_metal_metallic.dds",
        "height": "./textures/painted_metal_height.dds", "emissive": "./textures/painted_metal_emissive.dds"},
        encoding=0, displace_in=0.0154, emissive_intensity=3.5, comment="golden test")


def test_material_usda_golden():
    assert U.material_usda(_golden_material()) == (GOLDEN / "material.usda").read_text()


def test_mod_usda_golden():
    assert U.mod_usda(_golden_material(), "6a9474d3cf7efde1") == (GOLDEN / "mod.usda").read_text()


def test_usd_omits_unused_inputs():
    m = U.RemixMaterial("x", {"albedo": "./a.dds", "height": "./h.dds"}, displace_in=None)
    t = U.material_usda(m)
    assert "height_texture" not in t and "displace_in" not in t and "enable_emission" not in t
    assert "ambient" not in t and "occlusion" not in t.lower()       # no AO input in Remix


def test_prim_name_and_key_hash():
    assert U.prim_name("painted metal-2") == "painted_metal_2"
    assert U.prim_name("3d") == "_3d"
    # FO4-Remix docs: the key function lowercases and normalises slashes
    assert U.fnv1a64_key("A\\\\B") == U.fnv1a64_key("a/b")
    assert len(U.fnv1a64_key("x")) == 16


# --------------------------------------------------------------------------- displacement maths


def test_displacement_maths():
    v, w = displacement({"height_range": [-0.25, 1.25], "relief": 0.01})
    assert v == pytest.approx(0.015) and w == []
    assert displacement({"height_range": [0.3, 0.3], "relief": 0.2}) == (None, [])
    v, w = displacement({"height_range": [0.0, 1.0], "relief": 0.3})
    assert v == pytest.approx(0.3) and [x["code"] for x in w] == ["W610"]
    v, w = displacement({"height_range": [0.0, 1.0], "relief": 0.3}, clamp=True)
    assert v == 0.2 and [x["code"] for x in w] == ["W612"]


# --------------------------------------------------------------------------- arguments


@pytest.mark.parametrize("args", [(100, "png", None, None), (8, "png", None, None), (16384, "png", None, None),
                                  (64, "tga", None, None), (64, "remix", "XYZ", None),
                                  (64, "remix", "12345678123456789", None), (64, "png", None, "up"),
                                  (True, "png", None, None)])
def test_bad_arguments_are_e603(args):
    with pytest.raises(ExportError) as e:
        check_args(*args)
    assert e.value.code == "E603" and e.value.diagnostic.code == "E603"


def test_argument_defaults():
    assert check_args(64, "png", None, None) == (64, "png", None, "gl")
    assert check_args(64, "remix", "mat_6a9474d3cf7efde1", None) == (64, "remix", "6A9474D3CF7EFDE1", "octa")


# --------------------------------------------------------------------------- whole exports


def _ir_material(path: Path) -> dict:
    return json.loads((path / "export.json").read_text())


@needs_bc7enc
def test_export_remix(tmp_path):
    r = export_material_full(RECIPE, tmp_path, 64, "remix", "6a9474d3cf7efde1")
    names = sorted(str(f.path.relative_to(tmp_path)) for f in r.files)
    assert names == sorted(["textures/material_albedo.dds", "textures/material_normal.dds",
                            "textures/material_roughness.dds", "textures/material_metallic.dds",
                            "textures/material_height.dds", "png/material_albedo.png", "png/material_normal.png",
                            "png/material_roughness.png", "png/material_metallic.png", "png/material_height.png",
                            "material.usda", "mod.usda", "export.json"])
    assert all(f.path.is_absolute() and f.path.stat().st_size == f.bytes for f in r.files)
    assert not [p for p in tmp_path.iterdir() if p.name.startswith(".patina")]     # scratch removed
    want = {"albedo": D.BC7_UNORM_SRGB, "normal": D.BC5_UNORM, "roughness": D.BC4_UNORM,
            "metallic": D.BC4_UNORM, "height": D.BC4_UNORM}
    for ch, fmt in want.items():
        info = D.read_dds(tmp_path / "textures" / f"material_{ch}.dds")
        assert (info.fmt, info.width, info.height, info.mips) == (fmt, 64, 64, 7)
        assert info.srgb == (ch == "albedo")
    # the GPU's level 0 (PNG copy) against the decoded BC level 0
    alb = np.asarray(Image.open(tmp_path / "png" / "material_albedo.png"))
    dec = np.asarray(_single_level_dds(D.BC7_UNORM_SRGB, 64, 64,
                                       D.read_dds(tmp_path / "textures/material_albedo.dds").levels[0]))
    assert psnr(dec[..., :3], alb[..., :3]) > 38
    mod = (tmp_path / "mod.usda").read_text()
    assert 'def Material "mat_6A9474D3CF7EFDE1"' in mod and "int inputs:encoding = 0" in mod
    mat = r.material
    assert r.settings["displace_in"] == pytest.approx((mat["height_range"][1] - mat["height_range"][0])
                                                      * mat["relief"], rel=1e-5)
    assert f"float inputs:displace_in = {r.settings['displace_in']:.6g}" in mod
    assert "float inputs:displace_out = 0.0" in mod
    assert _ir_material(tmp_path)["settings"]["octa_normal_y"] == "down"
    assert not [w for w in r.warnings if w["code"].startswith("W6")]


def test_export_remix_uncompressed_fallback(tmp_path, monkeypatch):
    monkeypatch.setenv("PATINA_BC7ENC", "none")
    r = export_material_full(RECIPE, tmp_path, 32, "remix")
    codes = [w["code"] for w in r.warnings]
    assert "W611" in codes and "W613" in codes
    fmts = {ch: D.read_dds(tmp_path / "textures" / f"material_{ch}.dds") for ch in ("albedo", "normal", "height")}
    assert fmts["albedo"].fmt == D.R8G8B8A8_UNORM_SRGB and fmts["albedo"].srgb
    assert fmts["normal"].fmt == D.R8G8_UNORM and fmts["height"].fmt == D.R8_UNORM
    assert fmts["height"].mips == 6 and len(fmts["height"].levels[-1]) == 1
    png = np.asarray(Image.open(tmp_path / "png" / "material_albedo.png"))
    lv0 = np.frombuffer(fmts["albedo"].levels[0], np.uint8).reshape(32, 32, 4)
    assert np.array_equal(lv0[..., :3], png[..., :3])


def test_export_png_profile(tmp_path):
    files = export_material(RECIPE, tmp_path, 32, "png", supersample=1)      # shrinking averages the very highest texel
    chans = {f.channel: f for f in files if f.kind == "png"}
    assert set(chans) == {"albedo", "normal", "roughness", "metallic", "height", "ao"}
    h = read_png(chans["height"].path)
    assert h.dtype == np.uint16 and h.shape == (32, 32) and h.max() == 65535 and h.min() == 0
    assert b"sRGB" in chans["albedo"].path.read_bytes() and b"sRGB" not in chans["roughness"].path.read_bytes()
    n = read_png(chans["normal"].path)
    assert n.shape == (32, 32, 3) and n.dtype == np.uint8
    # gl: +y up. The evaluator's normal is +y down, so G = 255 - G(dx) within rounding.
    files_dx = export_material(RECIPE, tmp_path / "dx", 32, "png", normal="dx", supersample=1)
    ndx = read_png(next(f.path for f in files_dx if f.channel == "normal"))
    assert np.abs(n[..., 1].astype(int) - (255 - ndx[..., 1].astype(int))).max() <= 1
    assert np.array_equal(n[..., 0], ndx[..., 0])


def test_export_png_normal16(tmp_path):
    files = export_material(RECIPE, tmp_path, 32, "png", normal="octa", normal16=True)
    n = read_png(next(f.path for f in files if f.channel == "normal"))
    assert n.dtype == np.uint16 and n.shape == (32, 32, 3) and (n[..., 2] == 0).all()


def test_no_export_suggests_a_name_that_remix_reads_as_a_number(tmp_path):
    (tmp_path / "dyno_floor.pat").write_text(RECIPE)
    export_material(tmp_path / "dyno_floor.pat", tmp_path / "a", 32, "remix-png")
    export_material(tmp_path / "dyno_floor.pat", tmp_path / "b", 32, "remix")
    assert json.loads((tmp_path / "a" / "ingest.json").read_text())["material"] == "mat_patina_dyno_floor"
    assert 'def Material "mat_patina_dyno_floor"' in (tmp_path / "b" / "material.usda").read_text()


def test_export_remix_png(tmp_path):
    files = export_material(RECIPE, tmp_path, 32, "remix-png", key="6A9474D3CF7EFDE1")
    ingest = json.loads((tmp_path / "ingest.json").read_text())
    assert ingest["textures"]["normal"]["type"] == "NORMAL_OTH"
    assert ingest["replaces"] == "mat_6A9474D3CF7EFDE1" and ingest["inputs"]["encoding"] == 0
    assert "ao" not in ingest["textures"] and all((tmp_path / t["file"]).is_file()
                                                  for t in ingest["textures"].values())
    assert not [f for f in files if f.kind == "dds"]


def test_export_octa_y_switch(tmp_path, monkeypatch):
    export_material(RECIPE, tmp_path / "down", 32, "png", normal="octa")
    monkeypatch.setenv("PATINA_OCTA_Y", "up")
    export_material(RECIPE, tmp_path / "up", 32, "png", normal="octa")
    a = read_png(tmp_path / "down" / "material_normal.png").astype(np.float64) / 255
    b = read_png(tmp_path / "up" / "material_normal.png").astype(np.float64) / 255
    na, nb = octa_decode(a[..., :2]), octa_decode(b[..., :2])
    assert np.abs(na[..., 0] - nb[..., 0]).max() < 0.02 and np.abs(na[..., 1] + nb[..., 1]).max() < 0.02


def test_export_emissive_and_alpha(tmp_path):
    rec = RECIPE.replace("height=bumps)", 'height=bumps, emissive=mix("#000000", "#ff8000", bumps), '
                                          "opacity=bumps.levels(0.2, 0.8))")
    r = export_material_full(rec, tmp_path, 32, "remix", "6A9474D3CF7EFDE1")
    assert r.settings["alpha"] and r.settings["emissive_intensity"] == 1.0
    mod = (tmp_path / "mod.usda").read_text()
    assert "bool inputs:enable_emission = 1" in mod and "emissive_mask_texture" in mod
    assert D.read_dds(tmp_path / "textures" / "material_emissive.dds").srgb
    alb = np.asarray(Image.open(tmp_path / "png" / "material_albedo.png"))
    assert alb.shape[-1] == 4 and alb[..., 3].min() < 64 and alb[..., 3].max() > 192


def test_export_rejects_recipe_without_material(tmp_path):
    from patina.cli import RecipeErrors

    with pytest.raises(RecipeErrors) as e:
        export_material("x = fbm(freq=2)\ny = x\n", tmp_path, 32)
    assert any(d.code == "E209" for d in e.value.diagnostics)


def test_export_unwritable_output(tmp_path):
    f = tmp_path / "file"
    f.write_text("x")
    with pytest.raises(ExportError) as e:
        export_material(RECIPE, f / "sub", 32)
    assert e.value.code == "E601"


# --------------------------------------------------------------------------- CLI


def _cli(*args, cwd=None):
    # the installed entry point (python -m patina.cli would load patina.cli twice: two RecipeErrors classes)
    exe = Path(sys.executable).with_name("patina")
    return subprocess.run([str(exe), *map(str, args)], capture_output=True,
                          text=True, cwd=cwd, timeout=300)


def test_cli_export_exit_codes(tmp_path):
    rec = tmp_path / "m.pat"
    rec.write_text(RECIPE)
    r = _cli("export", rec, "-o", tmp_path / "out", "--size", 32, "--json")
    assert r.returncode == 0, r.stderr
    js = json.loads(r.stdout)
    assert js["ok"] and {f["channel"] for f in js["files"] if f["kind"] == "png"} >= {"albedo", "height"}
    assert _cli("export", rec, "-o", tmp_path / "o2", "--profile", "remix", "--key", "nothex", "--size", 32
                ).returncode == 1
    bad = tmp_path / "bad.pat"
    bad.write_text("material(base=surface(albedo=nope))\n")
    r = _cli("export", bad, "-o", tmp_path / "o3", "--size", 32)
    assert r.returncode == 1 and "Traceback" not in r.stderr
    assert _cli("export", rec, "-o", tmp_path / "o4", "--size", 48).returncode == 2     # argparse
    assert _cli("export", tmp_path / "missing.pat", "-o", tmp_path / "o5").returncode == 1


BLENDER_PY = Path(__file__).resolve().parents[1] / Path("toolchain/blender-5.2.6-linux-x64/5.2/python/bin/python3.13")


@needs_bc7enc
@pytest.mark.skipif(not BLENDER_PY.is_file(), reason="Blender's bundled pxr not fetched (toolchain/)")
def test_exported_usd_composes_with_pxr(tmp_path):
    export_material(RECIPE, tmp_path, 32, "remix", "6A9474D3CF7EFDE1")
    script = HERE.parent / "scripts" / "validate_export_usd.py"
    r = subprocess.run([str(BLENDER_PY), "-I", str(script), str(tmp_path)], capture_output=True, text=True,
                       timeout=120)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "mod.usda: /RootNode/Looks/mat_6A9474D3CF7EFDE1 ok, 5 textures" in r.stdout


def test_texture_budget_scales_and_is_restored(tmp_path):
    from patina.core.evaluator import DEFAULT_BUDGET, get_evaluator, pool_budget

    assert pool_budget(512) == pool_budget(2048) == DEFAULT_BUDGET
    assert pool_budget(4096) == 2 * DEFAULT_BUDGET and pool_budget(8192) == 4 * DEFAULT_BUDGET
    ev, _ = get_evaluator()
    before = ev.pool.budget
    export_material(RECIPE, tmp_path, 32)
    assert ev.pool.budget == before


# --------------------------------------------------------------------------- material(height_range=...)

HR_RECIPE = """\
bumps = fbm(freq=4, octaves=3, seed=1)
material(base=surface(albedo="#808080", height=bumps), relief=0.02, height_range={rng})
"""


def test_height_range_fixes_normalisation_and_displacement(tmp_path):
    r = export_material_full(HR_RECIPE.format(rng="(-1, 3)"), tmp_path, 32, "remix-png", supersample=1)
    m = r.material
    assert m["height_range"] == [-1.0, 3.0] and m["height_range_fixed"]
    lo, hi = m["measured_range"]
    assert r.settings["displace_in"] == pytest.approx(4.0 * 0.02)
    h = read_png(tmp_path / "textures" / "material_height.png").astype(np.float64) / 65535
    assert h.min() == pytest.approx((lo + 1) / 4, abs=2e-4) and h.max() == pytest.approx((hi + 1) / 4, abs=2e-4)
    assert "W231" not in [w["code"] for w in r.warnings]


def test_height_range_clipping_warns(tmp_path):
    r = export_material_full(HR_RECIPE.format(rng="(0.45, 0.5)"), tmp_path, 32, "png")
    assert "W231" in [w["code"] for w in r.warnings]


@pytest.mark.parametrize("rng,code", [("(1, 0)", "E205"), ("(0, 0)", "E205"),
                                      ("0.5", "E204")])
def test_height_range_compile_errors(rng, code):
    from patina.lang import compile_recipe

    res = compile_recipe(HR_RECIPE.format(rng=rng))
    assert not res.ok and code in [d.code for d in res.diagnostics]


def test_height_range_absent_keeps_ir():
    from patina.lang import compile_recipe

    res = compile_recipe(RECIPE)
    mat = [n for n in res.ir["nodes"] if n["type"] == "material"][0]
    assert "height_range" not in mat["params"]


@pytest.mark.parametrize("bad", [[1.0, 0.0], [0.0], "x", [0.0, float("nan")], [True, 2.0]])
def test_height_range_ir_checked(bad):
    from patina.core.evaluator import EvaluationError, evaluate
    from patina.lang import compile_recipe

    doc = compile_recipe(HR_RECIPE.format(rng="(0, 1)")).ir
    for n in doc["nodes"]:
        if n["type"] == "material":
            n["params"]["height_range"] = bad
    with pytest.raises(EvaluationError) as e:
        evaluate(doc, size=(32, 32))
    assert e.value.diagnostics[0]["code"] == "E205"


def test_export_sbs_and_package_profiles(tmp_path):
    """`sbs` writes a valid Substance XML graph + maps; `package` adds zero-ingest Remix DDS/USD + preview.png."""
    import xml.etree.ElementTree as ET
    from patina.export import export_material_full

    recipe = (
        'base = surface(albedo="#884433", roughness=0.6, metallic=0.1, height=perlin(freq=4))\n'
        'material(base=base, relief=0.02)\n'
    )
    # 1. sbs profile
    sbs_dir = tmp_path / "sbs_out"
    export_material_full(recipe, sbs_dir, size=64, profile="sbs", name="test_mat")
    sbs_file = sbs_dir / "test_mat.sbs"
    assert sbs_file.is_file()
    root = ET.fromstring(sbs_file.read_text(encoding="utf-8"))
    assert root.tag == "package"
    filenames = [el.attrib["v"] for el in root.findall(".//resource/filename")]
    assert "maps/test_mat_albedo.png" in filenames
    assert "maps/test_mat_normal.png" in filenames
    assert "maps/test_mat_ao.png" in filenames
    for fn in filenames:
        assert (sbs_dir / fn).is_file()

    # 2. all-in-one package profile (Quixel-style maps + .sbs + preview.png + zero-ingest Remix DDS & USD)
    pkg_dir = tmp_path / "pkg_out"
    res_pkg = export_material_full(recipe, pkg_dir, size=64, profile="package",
                                   key="0123456789ABCDEF", name="test_mat")
    assert (pkg_dir / "test_mat.sbs").is_file()
    assert (pkg_dir / "preview.png").is_file()
    assert (pkg_dir / "material.usda").is_file()
    assert (pkg_dir / "mod.usda").is_file()
    assert (pkg_dir / "textures" / "test_mat_albedo.dds").is_file()
    assert (pkg_dir / "textures" / "test_mat_normal.dds").is_file()
    assert (pkg_dir / "maps" / "test_mat_albedo.png").is_file()
    assert (pkg_dir / "maps" / "test_mat_ao.png").is_file()
    assert (pkg_dir / "export.json").is_file()
    assert any(f.kind == "sbs" for f in res_pkg.files)
    assert any(f.channel == "preview" for f in res_pkg.files)
