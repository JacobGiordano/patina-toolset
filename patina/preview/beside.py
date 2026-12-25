"""patina compare: render a recipe and put it beside the original it remakes: one picture to look at and the differences in numbers.

The picture: the original, the material in low light with its real shadows, its plain colour, and below them a cut at full size (one texel, one
pixel). The numbers say what an eye can miss or a model that sees badly cannot tell: brightness by area, contrast, the border, the height of the relief.
"""

from __future__ import annotations

import json
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, PngImagePlugin

from patina.preview.analyze import load_rgb

F32 = np.float32
CHANNELS = ("albedo", "normal", "roughness", "metallic", "height", "opacity")
SUN = np.array([-0.62, -0.52, 0.59]) / math.sqrt(0.62 ** 2 + 0.52 ** 2 + 0.59 ** 2)       # from the upper left, 36 degrees up
SHADOW_STEPS = (1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 18, 22, 27, 33, 40, 48, 58, 70, 85)      # texels at 2048
TOP, GAP, CUT = 680, 12, 900
NOTE = "patina compare"
FIELDS = 8                                  # the numbers compare FIELDS x FIELDS areas


def stored(v: np.ndarray) -> np.ndarray:
    return np.where(v <= 0.0031308, v * 12.92, 1.055 * np.maximum(v, 1e-9) ** (1 / 2.4) - 0.055).astype(F32)


LIGHT = """
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let at = vec2<i32>(gid.xy); let n = vec2<i32>(ctx.size.xy);
    let albedo = textureLoad(albedo, at, 0).rgb; let normal = textureLoad(normal, at, 0).xyz; let metal = textureLoad(metallic, at, 0).r;
    let h = textureLoad(height, at, 0).r; let sun = vec3<f32>(table[0], table[1], table[2]); let flat_ = length(sun.xy);
    var dark = 0.0;
    for (var i = 0; i < i32(table[3]); i++) {                    // what stands towards the sun and higher than the ray
        let k = table[4 + i]; let o = vec2<i32>(round(sun.xy / flat_ * k));
        dark = max(dark, (textureLoad(height, wrap_coord2(at + o, n), 0).r - h - k * sun.z / flat_) / (1.2 + 0.08 * k));
    }
    let facing = clamp(dot(normal, sun), 0.0, 1.0) * (1.0 - clamp(dark, 0.0, 1.0));
    let nh = clamp(dot(normal, normalize(sun + vec3<f32>(0.0, 0.0, 1.0))), 0.0, 1.0);
    let a2 = pow(max(textureLoad(roughness, at, 0).r, 0.25), 4.0); let q = nh * nh * (a2 - 1.0) + 1.0;
    let shine = min(a2 / (3.14159265 * q * q), 6.0) * facing;
    let v = albedo * (1.0 - 0.75 * metal) * (facing * 1.22 + 0.28 * (0.5 + 0.5 * normal.z)) + (0.04 + (albedo - 0.04) * metal) * (shine * 0.4 + 0.3 * metal);
    textureStore(out_lit, at, vec4<f32>(linear_to_srgb(clamp(mix(vec3<f32>(0.16), v, textureLoad(opacity, at, 0).r), vec3<f32>(0.0), vec3<f32>(1.0))), 1.0));
    textureStore(out_plain, at, vec4<f32>(linear_to_srgb(clamp(albedo, vec3<f32>(0.0), vec3<f32>(1.0))), 1.0));
}
"""


def light(albedo, normal, roughness, metallic, height_px, opacity=None) -> tuple[np.ndarray, np.ndarray]:
    """The material under one low light with cast shadows, and its plain colour, both 8 bit RGB. albedo linear, normal with y down, height in texels."""
    from patina.core.evaluator import FEED_TYPE, evaluate
    from patina.lang.pixel import node_name

    n = height_px.shape[1]
    steps = sorted({max(int(round(s * n / 2048)), 1) for s in SHADOW_STEPS})
    maps = {"albedo": albedo, "normal": normal, "roughness": roughness, "metallic": metallic, "height": height_px, "opacity": np.ones_like(height_px) if opacity is None else opacity}
    kinds = {k: "Color" if v.ndim == 3 else "Gray" for k, v in maps.items()}
    name = node_name("light", LIGHT)
    doc = {"patina_ir": 1, "kind": "material", "seed": 0, "wrap": True, "names": {}, "outputs": {"lit": "l.lit", "plain": "l.plain"},
           "own": {name: {"wgsl": LIGHT, "inputs": kinds, "outputs": {"lit": "Color", "plain": "Color"}}},
           "nodes": [{"id": k, "type": FEED_TYPE, "params": {}, "inputs": {}} for k in maps]
           + [{"id": "l", "type": name, "version": 1, "params": {"numbers": [*map(float, SUN), float(len(steps)), *map(float, steps)], "seed": 0}, "inputs": {k: f"{k}.out" for k in maps}}]}
    feeds = {k: {"out": np.ascontiguousarray(v, F32)} for k, v in maps.items()}
    got = evaluate(doc, size=(n, height_px.shape[0]), outputs=["lit", "plain"], feeds=feeds).fields
    return tuple((got[k][..., :3] * 255 + 0.5).astype(np.uint8) for k in ("lit", "plain"))


def sheet(original: Image.Image, lit: np.ndarray, plain: np.ndarray, at=(0.5, 0.5)) -> Image.Image:
    h, w = lit.shape[:2]
    out = Image.new("RGB", (3 * TOP + 2 * GAP, TOP + GAP + min(CUT, h)), (24, 24, 26))
    out.paste(original.resize((TOP, TOP), Image.Resampling.NEAREST if original.width <= TOP else Image.Resampling.LANCZOS), (0, 0))
    for i, a in enumerate((lit, plain), 1):
        out.paste(Image.fromarray(a).resize((TOP, TOP), Image.Resampling.LANCZOS), (i * (TOP + GAP), 0))
    x = int(np.clip(at[0] * w - out.width / 2, 0, max(w - out.width, 0)))
    y = int(np.clip(at[1] * h - CUT / 2, 0, max(h - CUT, 0)))
    out.paste(Image.fromarray(lit).crop((x, y, min(x + out.width, w), min(y + CUT, h))), (0, TOP + GAP))
    return out


def advised(picture: Path, original) -> dict:
    """What earlier comparisons of the same original advised, from the note in their picture: {kind: how far off it was}."""
    try:
        with Image.open(picture) as im:
            note = json.loads(im.info.get(NOTE, "{}"))
        return {str(k): float(v) for k, v in note["advised"].items()} if note.get("original") == Path(original).name else {}
    except (OSError, ValueError, KeyError, AttributeError, TypeError):
        return {}


def numbers(original: np.ndarray, plain: np.ndarray, border: str = "x") -> list[str]:
    """What differs, in plain sentences. Both 8 bit RGB; brightness 0 to 255 as stored."""
    n = 256
    small = lambda a: np.asarray(Image.fromarray(a).resize((n, n), Image.Resampling.BOX), F32)
    o, y = small(original), small(plain)
    a, b = o.mean(2), y.mean(2)
    q = n // FIELDS
    big = lambda v: v.reshape(FIELDS, q, FIELDS, q).mean((1, 3))
    A, B = big(a), big(b)
    out = [f"mean colour: original {' '.join(f'{v:.0f}' for v in o.mean((0, 1)))}, yours {' '.join(f'{v:.0f}' for v in y.mean((0, 1)))}",
           f"contrast (spread of brightness at 256 x 256): original {a.std():.0f}, yours {b.std():.0f}; of the large areas only: original {A.std():.0f}, yours {B.std():.0f}",
           f"brightness in {FIELDS} x {FIELDS} fields, original / yours (row 1, column 1 is the top left one):"]
    out += ["  " + "  ".join(f"{A[i, j]:3.0f}/{B[i, j]:3.0f}" for j in range(FIELDS)) for i in range(FIELDS)]
    d = B - A
    worst = [k for k in np.argsort(-abs(d), axis=None)[:5] if abs(d.flat[k]) > 12]
    out += [f"  row {k // FIELDS + 1}, column {k % FIELDS + 1} is too {'bright' if d.flat[k] > 0 else 'dark'}: {A.flat[k]:.0f} in the original, {B.flat[k]:.0f} in yours"
            for k in worst] or ["  every field is within 12 of the original"]
    full = plain.astype(F32).mean(2)
    for axis, sides in ((1, "left and right"), (0, "top and bottom")):
        if ("x", "y")[1 - axis] not in {"x": "x", "y": "y", "both": "xy", "none": ""}.get(border, "xy"):
            continue
        g = full if axis == 1 else full.T
        inside = np.abs(np.diff(g, axis=1)).mean(0)
        edge = float(np.abs(g[:, 0] - g[:, -1]).mean())
        shows = edge > 1.25 * max(float(np.percentile(inside, 99.5)), float(inside.mean()) * 1.3)
        out.append(f"{sides} border: step {edge:.1f}, inside the picture {inside.mean():.1f} on average, {inside.max():.1f} at most: {'THE BORDER SHOWS' if shows else 'fits'}")
    return out


def compare(ir: dict, original: str | Path, out: str | Path, *, size: int = 2048, at=(0.5, 0.5), smooth: bool = False, border: str = "x", recipe: str = ""):
    """Render ``ir``, write ``out`` and the maps beside it. Returns (sentences, warnings of the render). recipe: the text of the recipe. What was advised is
    noted inside the picture ``out``, so that the next comparison does not say the same again."""
    from patina.core.evaluator import evaluate
    from patina.preview.tips import look, next_step

    want = [c for c in CHANNELS if c in ir["outputs"]]
    res = evaluate(ir, size=(size, size), outputs=want, supersample=2 if smooth else 1)
    f = res.fields
    one = lambda k, v: (f[k] if f[k].ndim == 2 else f[k][..., 0]).astype(F32) if k in f else np.full((size, size), v, F32)
    albedo = np.clip(f["albedo"][..., :3].astype(F32), 0, 1)
    rough, metal, height, opacity = one("roughness", 0.8), one("metallic", 0), one("height", 0.5), one("opacity", 1)
    normal = f["normal"][..., :3].astype(F32) if "normal" in f else np.broadcast_to(np.array([0, 0, 1], F32), (size, size, 3))
    normal = normal * 2 - 1 if normal.min() >= 0 else normal
    height_px = height * F32(float(res.material["depth"]) * size)
    lit, plain = light(albedo, normal, rough, metal, height_px, opacity if "opacity" in f else None)
    byte = lambda v: (np.clip(v, 0, 1) * 255 + 0.5).astype(np.uint8)
    im = Image.fromarray(byte(load_rgb(original, 4096)))
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    stem = out.name.removesuffix(".png").removesuffix(".compare")
    before = advised(out, original)
    tips = next_step(look(np.asarray(im), plain, height), recipe, before)
    note = PngImagePlugin.PngInfo()
    note.add_text(NOTE, json.dumps({"original": Path(original).name, "advised": before}))
    files = {out: lambda p: sheet(im, lit, plain, at).save(p, compress_level=1, pnginfo=note)}
    for name, a in (("albedo", plain), ("normal", byte(normal * np.array([1, -1, 1], F32) * 0.5 + 0.5)), ("roughness", byte(rough)), ("metallic", byte(metal)),
                    ("height", (np.clip(height, 0, 1) * 65535 + 0.5).astype(np.uint16)), ("lit", lit)):
        files[out.with_name(f"{stem}.{name}.png")] = lambda p, a=a: Image.fromarray(a).save(p, compress_level=1)
    if "opacity" in f:
        files[out.with_name(f"{stem}.opacity.png")] = lambda p: Image.fromarray(byte(opacity)).save(p, compress_level=1)
    with ThreadPoolExecutor(4) as pool:
        for job in [pool.submit(save, path) for path, save in files.items()]:
            job.result()
    said = numbers(np.asarray(im), plain, border)
    said.append(f"relief: {np.ptp(height_px):.0f} of {size} texels from the lowest to the highest point; roughness {rough.min():.2f} to {rough.max():.2f}, mean {rough.mean():.2f}")
    return said + tips, res.warnings
