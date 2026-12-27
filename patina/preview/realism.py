"""Does a rendered recipe look like the real surface, or like a clean computer drawing of it?

The palette, histogram and edge density of a drawing can match a photo and it still looks fake. These
measures compare what usually gives it away, each at the detail the reference really has (a 128 px game
texture says nothing about millimetres):

- patches:   broad uneven light and dark (dirt, damp, sun, age), 1-5 per tile. Too low: brand new.
- lines:     how much of the edge energy lies on dead-straight rows or columns. Too high: a ruled grid.
- faces:     detail between the strong edges (median gradient / mean gradient). Too low: empty faces
             in a wireframe of joints.
- variety:   spread of colour. Too low: one colour with shading.
- contrast:  spread of lightness.
- place:     the largest colour error of an 8 x 8 grid of cells; hue: the same without lightness. A whole-tile
             average hides a wall that is too green under a coping that is right.
- depth:     dark openings of the reference (windows, arches, gaps under a ledge) must be sunk in the height.

``compare`` returns findings in plain words, each with what to do. ``like=True`` compares with another
sample of the same kind of material (no shared layout). Two real samples differ too much for the ratios
above, so there the recipe is held against the natural range of many scans (patina/preview/surface.py),
widened by what the sample itself shows. Blur, static, plain noise, missing relief, an even gloss, normals
that do not fit the height and patches that repeat are named in both ways of comparing.
"""

from __future__ import annotations

import numpy as np

SIZE = 512
CELLS = 8
# (low, high) limits of recipe / reference. Set on 34 rejected remakes against their originals (33 fail), with
# 19 pairs of twin originals (one wall, two textures) as the control: they fail only on colour, where they do differ.
LIMITS = {"patches": (0.75, 1.6), "lines": (0.0, 1.3), "faces": (0.8, 9.0), "variety": (0.72, 1.6),
          "contrast": (0.75, 1.35)}
FLOOR = {"patches": 1.0, "lines": 0.0, "faces": 0.0, "variety": 1.0, "contrast": 2.0}   # below: too little to judge
MAX_PLACE, MAX_HUE = 12.0, 4.0        # Lab units (2 is just visible)
MAX_SIZE = 1.15                       # stated size of the tile against the reference's
MIN_SINK = 0.12                       # depth of an opening / its narrow side

FIX = {
    "patches_low": "it looks brand new: the broad patches of dirt, damp, sun and age are missing. Add two or three "
                   "weathering layers of low frequency (fbm freq 2-5) that run across units and joints",
    "patches_high": "the broad stains are stronger than in the reference: lower their opacity",
    "lines_high": "the joints and edges are ruled straight: use bricks() or masonry(wear=...) instead of tiles, uneven "
                  "openings, and edges that are chipped or partly gone",
    "faces_low": "empty faces inside clean outlines: give the faces their own relief and stains (pits, chips, "
                 "scale, scan(...) detail) and let part of the joints fade out",
    "variety_low": "the colour is too uniform: vary hue and saturation between units and inside them, not only the brightness",
    "variety_high": "more colour variety than the reference has: pull the tones together",
    "contrast_low": "washed out: the darkest and lightest parts of the reference are missing",
    "contrast_high": "harsher light and dark than the reference: lower the contrast of the pattern",
    "place": "the colour is wrong in part of the tile although the average may fit",
    "hue": "a colour cast in part of the tile: pick the hex colours from that part of the reference (patina probe --at)",
}


def _lin(a):
    return np.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4)


def lab(rgb: np.ndarray) -> np.ndarray:
    """CIE Lab of sRGB 0..1."""
    m = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    x = _lin(np.clip(rgb, 0, 1)) @ m.T / np.array([0.9505, 1.0, 1.089])
    f = np.where(x > 0.008856, np.cbrt(np.maximum(x, 0)), 7.787 * x + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def _radius(shape):
    fy, fx = np.fft.fftfreq(shape[0]) * shape[0], np.fft.rfftfreq(shape[1]) * shape[1]
    return np.hypot(fy[:, None], fx[None, :])


def lowpass(a: np.ndarray, cycles: float) -> np.ndarray:
    """a (wrapping) without detail finer than about ``cycles`` per tile."""
    return np.fft.irfft2(np.fft.rfft2(a) * np.exp(-0.5 * (_radius(a.shape) / cycles) ** 2), s=a.shape)


def fit(rgb: np.ndarray, size: int = SIZE) -> np.ndarray:
    from PIL import Image

    im = Image.fromarray(np.round(np.clip(rgb[..., :3], 0, 1) * 255).astype(np.uint8), "RGB")
    how = Image.Resampling.BOX if min(rgb.shape[:2]) >= size else Image.Resampling.BICUBIC
    return np.asarray(im.resize((size, size), how), np.float64) / 255.0


def measure(rgb: np.ndarray, cycles: float) -> dict:
    """The measures of one image (sRGB 0..1), ignoring detail finer than ``cycles`` per tile."""
    c = lab(fit(rgb))
    light = lowpass(c[..., 0], cycles)
    gx = np.roll(light, -1, 1) - np.roll(light, 1, 1)
    gy = np.roll(light, -1, 0) - np.roll(light, 1, 0)
    g = np.hypot(gx, gy)
    rows, cols = np.abs(gy).mean(1), np.abs(gx).mean(0)
    s = SIZE // CELLS
    amp = np.abs(np.fft.rfft2(light - light.mean())) / light.size
    r = _radius(light.shape)
    edges = [e for e in (2, 4, 8, 16, 32, 64, 128, 256) if e <= 2 * cycles]
    octaves = [float(np.sqrt((amp[(r >= lo) & (r < hi)] ** 2).sum())) for lo, hi in zip([1, *edges], edges)]
    return {"patches": float(lowpass(c[..., 0], 5).std()),
            "lines": float(max(rows.std() / max(rows.mean(), 1e-6), cols.std() / max(cols.mean(), 1e-6))),
            "faces": float(np.median(g) / max(g.mean(), 1e-6)),
            "variety": float(np.hypot(c[..., 1].std(), c[..., 2].std())),
            "contrast": float(light.std()), "octaves": octaves,
            "cells": c.reshape(CELLS, s, CELLS, s, 3).mean((1, 3))}


def _grow(m: np.ndarray, steps: int) -> np.ndarray:
    for _ in range(steps):
        m = m | np.roll(m, 1, 0) | np.roll(m, -1, 0) | np.roll(m, 1, 1) | np.roll(m, -1, 1)
    return m


def openings(rgb: np.ndarray, min_area: float = 0.002) -> list[dict]:
    """Dark parts of the image that read as holes or deep shadow: clearly darker than what surrounds them,
    not thin like a joint, and with a clear edge (a stain fades out). Boxes in tile fractions."""
    light = lab(fit(rgb, 256))[..., 0]
    around = lowpass(light, 2.0)
    dark = lowpass(light, 48) < np.minimum(around - 14.0, np.percentile(light, 50) * 0.72)
    seen, out = np.zeros(dark.shape, bool), []
    for y0, x0 in zip(*np.nonzero(dark)):
        if seen[y0, x0]:
            continue
        stack, cells = [(y0, x0)], []
        seen[y0, x0] = True
        while stack:
            y, x = stack.pop()
            cells.append((y, x))
            for v, u in ((y + 1, x), (y - 1, x), (y, x + 1), (y, x - 1)):
                if 0 <= v < 256 and 0 <= u < 256 and dark[v, u] and not seen[v, u]:
                    seen[v, u] = True
                    stack.append((v, u))
        yy, xx = np.array(cells).T
        w, h = np.ptp(xx) + 1, np.ptp(yy) + 1
        area = len(cells) / dark.size
        if area < min_area or area < 0.35 * w * h / dark.size or min(w, h) < 5:
            continue
        mask = np.zeros(dark.shape, bool)
        mask[yy, xx] = True
        near = _grow(mask, 3) & ~mask
        if np.median(light[near]) - np.median(light[mask]) < 12.0:
            continue
        out.append({"box": [float(xx.min() / 256), float(yy.min() / 256), float((xx.max() + 1) / 256), float((yy.max() + 1) / 256)],
                    "narrow": float(min(w, h) / 256), "mask": mask})
    return sorted(out, key=lambda o: -o["mask"].sum())


def sinks(found: list[dict], height: np.ndarray, depth: float) -> list[float]:
    """How deep each opening lies below its rim, in tile widths. height 0..1, depth = its full range."""
    from PIL import Image

    h = np.asarray(Image.fromarray(height.astype(np.float32)).resize((256, 256), Image.Resampling.BOX)) * depth
    out = []
    for o in found:
        m = o["mask"]
        rim, core = _grow(m, 5) & ~m, ~_grow(~m, 2)
        out.append(float(np.median(h[rim]) - np.median(h[core if core.any() else m])))
    return out


def moved(o: dict, height: np.ndarray, depth: float, need: float) -> tuple[float, float] | None:
    """The shift (tile fractions, x and y) at which this opening does lie sunk, need below the wall's face: it was built,
    but in the wrong place. None: there is no such hole nearby."""
    from PIL import Image

    h = np.asarray(Image.fromarray(height.astype(np.float32)).resize((256, 256), Image.Resampling.BOX)) * depth
    m = o["mask"]
    ys, xs = np.nonzero(m)
    face = float(np.median(h))
    low = (h < face - need).astype(np.float32)
    reach = min(max(int(1.5 * o["narrow"] * 256), 4), 48)
    best, at = 0.0, None
    for dy in range(-reach, reach + 1, 2):
        for dx in range(-reach, reach + 1, 2):
            share = float(low[(ys + dy) % 256, (xs + dx) % 256].mean()) - 1e-4 * (abs(dx) + abs(dy))
            if share > best:
                best, at = share, (dx / 256, dy / 256)
    return at if best > 0.75 else None


def _where(i: int) -> str:
    return ("top", "upper middle", "lower middle", "bottom")[i // 2]


def _power(a: np.ndarray, n: int) -> np.ndarray:
    """a map shrunk to n x n (box)."""
    from PIL import Image

    if a.shape[:2] == (n, n):
        return a.astype(np.float32)
    if a.shape[0] == a.shape[1] and a.shape[0] % n == 0:
        k = a.shape[0] // n
        return a.reshape(n, k, n, k, *a.shape[2:]).mean((1, 3)).astype(np.float32)
    chans = [a] if a.ndim == 2 else [a[..., i] for i in range(a.shape[2])]
    out = [np.asarray(Image.fromarray(c.astype(np.float32)).resize((n, n), Image.Resampling.BOX)) for c in chans]
    return out[0] if a.ndim == 2 else np.stack(out, -1)


def numbers(rgb: np.ndarray, maps: dict | None = None, native: int | None = None) -> dict:
    """The numbers of surface.measure for an image and its maps. Below surface.SIZE pixels the fine detail cannot be judged: only the
    numbers that do not need it are returned."""
    from patina.preview import surface

    native = min(native or rgb.shape[0], *rgb.shape[:2])
    if native >= surface.SIZE:
        m = {k: _power(v, surface.SIZE) if isinstance(v, np.ndarray) else v for k, v in {**(maps or {}), "albedo": rgb[..., :3]}.items()}
        if m.get("normal") is not None:
            m["normal"] = m["normal"] / np.maximum(np.linalg.norm(m["normal"], axis=-1, keepdims=True), 1e-6)
        return surface.measure(m)
    a = measure(rgb, float(np.clip(native * 0.3, 16, 120)))
    out = {"broad": a["patches"], "contrast": a["contrast"], "variety": a["variety"]}
    if native >= SIZE:
        out.update(lines=a["lines"], faces=a["faces"], one_size=max(a["octaves"]) / max(sum(a["octaves"]), 1e-9))
    return out


def folder_maps(folder, size: int = 1024) -> dict:
    """The maps of a scan folder, found by their names, in the units of surface.measure: albedo sRGB, unit normals y down, rough, height
    0..1, and tile_size (metres, from a Megascans asset.json). The normal map may be of either direction: it is turned to fit the height."""
    import json
    from pathlib import Path

    from PIL import Image

    from patina.preview import surface
    from patina.preview.analyze import load_rgb

    folder = Path(folder)
    words = {"albedo": ("albedo", "basecolor", "color", "diffuse"), "normal": ("normal",), "rough": ("roughness", "rough"),
             "height": ("displacement", "height")}
    files = sorted(q for q in folder.iterdir() if q.suffix.lower() in (".png", ".jpg", ".jpeg", ".tga", ".dds"))
    out: dict = {}
    for k, names in words.items():
        hit = next((q for w in names for q in files if w in q.stem.lower()), None)
        if hit is None:
            continue
        if k == "height" and hit.suffix.lower() == ".png":              # often 16 bit, which load_rgb would cut to 8
            a = np.asarray(Image.open(hit))
            a = (a if a.ndim == 2 else a[..., 0]).astype(np.float32) / (255.0 if a.dtype == np.uint8 else 65535.0)
        else:
            a = load_rgb(hit)
            a = a if k in ("albedo", "normal") else a[..., 0]
        out[k] = _power(a, min(size, *a.shape[:2]))
        if k == "albedo":
            out["image"] = str(hit)
    if "albedo" not in out:
        raise FileNotFoundError(f"{folder}: no albedo or color image in this folder")
    if "normal" in out:
        n = out["normal"] * 2 - 1
        n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-6)
        if out.get("height") is not None and out["height"].shape == n.shape[:2]:
            down = surface.agreement(out["height"], n)["down"]
            if down is not None and down < 0:
                n[..., 1] *= -1
        out["normal"] = n
    if (folder / "asset.json").is_file():
        try:
            area = next(x["value"] for x in json.loads((folder / "asset.json").read_text())["meta"] if x["key"] == "scanArea")
            out["tile_size"] = [float(v) for v in area.split()[0].split("x")]
        except (StopIteration, KeyError, ValueError):
            pass
    return out


def courses(rgb: np.ndarray) -> int | None:
    """Courses of brick, block or stone from top to bottom; None where they cannot be counted."""
    from patina.preview import analyze

    return analyze.detect_grid_period(analyze.luminance(fit(rgb)))["count_y"]


def _pair(tile_size) -> tuple[float, float] | None:
    if not tile_size:
        return None
    return tuple(tile_size) if isinstance(tile_size, (list, tuple)) else (float(tile_size),) * 2


def compare(ref: np.ndarray | None, rec: np.ndarray, *, native: int | None = None, height: np.ndarray | None = None,
            depth: float | None = None, tile_size: float | None = None, like: bool = False, maps: dict | None = None,
            ref_maps: dict | None = None, kind: str | None = None, limits: dict | None = None) -> dict:
    """ref, rec: albedo, sRGB 0..1. native: the reference's own pixel size (default: its shorter side).
    height (0..1) and depth (its range in tile widths) of the recipe turn on the depth check.
    maps: the recipe's other maps {"normal" (unit vectors, y down), "rough", "height"}, ref_maps the reference's (folder_maps): relief,
    gloss and normals are judged too. kind: the kind of material (surface.kinds()), for its own natural range. ref None (with like): only
    the natural range. limits: others than those of patina/preview/surface_ranges.json."""
    from patina.preview import surface

    if ref is None and not like:
        raise ValueError("compare() needs a reference, or like=True")
    if ref is not None:
        native = native or min(ref.shape[:2])
    size, real = _pair(tile_size), _pair((ref_maps or {}).get("tile_size"))      # (across, down) in metres
    tile_size = size[0] if size else None
    cycles = float(np.clip((native or SIZE) * 0.3, 16, 120))
    b = measure(rec, cycles)
    a = measure(ref, cycles) if ref is not None else None
    findings = []

    def add(name, fix, was, got, text=""):
        findings.append({"check": name, "reference": round(float(was), 3), "recipe": round(float(got), 3),
                         "message": (text or f"{name} {was:.2f} in the reference, {got:.2f} here") + ": " + fix})

    lim, against = surface.limits_for(kind)
    m = numbers(rec, {**(maps or {}), "depth": depth, "aspect": size[1] / size[0] if size else 1.0} if maps else None)
    r = numbers(ref, ref_maps, native) if ref is not None else {}
    if not like and native < surface.SIZE:               # an original with fewer pixels says nothing about the finest detail
        m = {k: v for k, v in m.items() if k not in ("crisp_colour", "static", "shape_colour")}
    found, notes = surface.check(m, limits or lim, r, same=not like)
    findings += found
    if real and size and not like and max(size[0] / real[0], real[0] / size[0], size[1] / real[1], real[1] / size[1]) > MAX_SIZE:
        add("size", "set material(tile_size=...) to the size of the reference", real[0], size[0],
            f"the real size is wrong: the recipe says {size[0]:g} x {size[1]:g} m, the reference shows {real[0]:g} x {real[1]:g} m")
    rows = courses(rec) if kind == "masonry" and size else None
    if rows:
        cm, (lowest, highest) = 100 * size[1] / rows, surface.course_heights()
        if not lowest / 1.25 < cm < highest * 1.25:
            add("size", "set material(tile_size=...) or the number of courses", lowest if cm < lowest else highest, cm,
                f"the courses are {cm:.1f} cm high at the stated size; scanned brick and block walls have {lowest:.0f} to {highest:.0f} cm")
    if maps and not size:
        notes.append("the recipe states no real size, so it was not checked: set material(tile_size=...) in metres")
    if like:
        notes.insert(0, against)
    if (like or maps) and rec.shape[0] < surface.SIZE:
        notes.append(f"rendered at {rec.shape[0]} pixels: blur, relief, gloss and normals are judged from {surface.SIZE} pixels on")

    for k, (lo, hi) in LIMITS.items() if not like else ():
        if max(a[k], b[k]) < FLOOR[k]:
            continue
        q = b[k] / max(a[k], FLOOR[k], 1e-6) if b[k] > a[k] else b[k] / max(a[k], 1e-6)
        if q < lo:
            add(k, FIX[k + "_low"], a[k], b[k])
        elif q > hi and k + "_high" in FIX:
            add(k, FIX[k + "_high"], a[k], b[k])
    if not like:
        diff = b["cells"] - a["cells"]
        for name, d, top in (("place", np.linalg.norm(diff, axis=-1), MAX_PLACE),
                             ("hue", np.linalg.norm(diff[..., 1:], axis=-1), MAX_HUE)):
            y, x = np.unravel_index(int(d.argmax()), d.shape)
            if d[y, x] > top:
                dl, da, db = diff[y, x]
                say = [w for w, on in (("darker", dl < -3), ("lighter", dl > 3), ("greener", da < -1.5), ("redder", da > 1.5),
                                       ("bluer", db < -1.5), ("yellower", db > 1.5)) if on]
                add(name, FIX[name], 0, d[y, x], f"{' and '.join(say) or 'off'} at x {(x + .5) / CELLS:.2f}, y "
                    f"{(y + .5) / CELLS:.2f} ({_where(y)}; {d[y, x]:.0f} Lab units, limit {top:.0f}, "
                    f"over it on {(d > top).mean():.0%} of the tile)")
        if height is not None and depth is not None:
            found = openings(ref)
            for o, s in zip(found[:12], sinks(found[:12], height, depth)):
                o["sink"] = s
            flat = [o for o in found[:12] if o["sink"] < MIN_SINK * o["narrow"]]
            if flat:
                o = flat[0]
                off = moved(o, height, depth, 2 * MIN_SINK * o["narrow"])
                at = f"x {o['box'][0]:.2f}-{o['box'][2]:.2f}, y {o['box'][1]:.2f}-{o['box'][3]:.2f}"
                unit = (lambda v: f"{v * tile_size * 100:.0f} cm") if tile_size else (lambda v: f"{v:.4f} of the tile")
                if off:
                    add("depth", "move them (recess(positions=[...])); measure the middles with patina probe --at X,Y",
                        MIN_SINK * o["narrow"], o["sink"],
                        f"{len(flat)} of {len(found[:12])} dark openings are sunk in, but not where the reference has them: the one "
                        f"at {at} has a solid wall there, and its hole lies {off[0]:+.2f} across, {off[1]:+.2f} down")
                else:
                    add("depth", "sink them with real depth (recess(...), and raise relief=), and let ledges and pillars stand "
                        "out; if this one is a stain and not a hole, leave it",
                        MIN_SINK * o["narrow"], o["sink"],
                        f"{len(flat)} of {len(found[:12])} dark openings are painted on, not sunk in: the one at {at} is "
                        f"{unit(o['narrow'])} wide but {unit(max(o['sink'], 0))} deep (at least {unit(MIN_SINK * o['narrow'])})")
    return {"ok": not findings, "findings": findings, "notes": notes, "cycles": cycles, "like": like,
            "reference": {k: a[k] for k in LIMITS} if a else None, "recipe": {k: b[k] for k in LIMITS}}


def text(rep: dict) -> str:
    n = len(rep["findings"])
    head = "REALISM: pass" if rep["ok"] else f"REALISM: FAIL, {n} reason{'s' if n > 1 else ''} it looks fake"
    return "\n".join([head, *(f"  {i}. {f['message']}" for i, f in enumerate(rep["findings"], 1)), *(f"  Note: {t}" for t in rep.get("notes", ()))])


def check_document(doc: dict, reference=None, *, like: bool = False, size: int = 1024, kind: str | None = None,
                   supersample: int = 1) -> tuple[dict, dict]:
    """Render a compiled recipe and compare it with a reference image or a scan folder; without a reference, with the natural range of
    scanned surfaces. Returns (report, {"ref", "rec", "height", "normal"}) as images 0..1 (ref None without a reference)."""
    from pathlib import Path

    from patina.core.evaluator import evaluate
    from patina.preview import surface
    from patina.preview.analyze import load_rgb

    ref = ref_maps = None
    if reference is None:
        like = True
    elif Path(reference).is_dir():
        ref_maps = folder_maps(reference)
        ref, kind = ref_maps["albedo"], kind or surface.kind_of(Path(reference).resolve().name)
    else:
        ref = load_rgb(reference)
    if kind is not None and kind not in surface.kinds():
        raise surface.UnknownKind(f"unknown kind of material '{kind}': choose one of {', '.join(surface.kinds())}, or leave it out")
    want = ("albedo", "roughness", "height", "normal")
    res = evaluate(doc, size=(size, size), outputs=[c for c in want if c in doc["outputs"]], supersample=supersample)
    a = np.clip(res.fields["albedo"][..., :3], 0, 1)
    rec = np.where(a <= 0.0031308, a * 12.92, 1.055 * np.maximum(a, 1e-9) ** (1 / 2.4) - 0.055)
    info = res.material or {}
    maps = {"normal": res.fields.get("normal"), "rough": res.fields.get("roughness"), "height": res.fields.get("height")}
    rep = compare(ref, rec, height=maps["height"], depth=info.get("depth"), tile_size=info.get("tile_size"), like=like, maps=maps,
                  ref_maps=ref_maps, kind=kind)
    rep["image"] = None if ref is None else ref_maps["image"] if ref_maps else str(reference)
    return rep, {"ref": None if ref is None else fit(ref), "rec": fit(rec), "height": maps["height"], "normal": maps["normal"]}


def build_sheet(rep: dict, viz: dict, px: int = 480):
    """reference | recipe | where the colour is off (same layout only) | relief under raking light, openings that must sink boxed;
    the verdict in words below."""
    import textwrap

    from PIL import Image, ImageDraw

    n, like = viz["normal"], rep.get("like")
    lit = np.full((8, 8), 0.5) if n is None else np.clip((n[..., 0] * -0.6 + n[..., 1] * -0.6 + n[..., 2] * 0.5) / 0.98, 0, 1)
    panels = [("reference", viz["ref"])] if viz["ref"] is not None else []
    panels.append(("recipe", viz["rec"]))
    if not like:
        err = np.linalg.norm(lab(viz["rec"]).reshape(32, 16, 32, 16, 3).mean((1, 3)) - lab(viz["ref"]).reshape(32, 16, 32, 16, 3).mean((1, 3)), axis=-1)
        e = np.clip(err / 25.0, 0, 1)
        panels.append(("where the colour is off", np.stack([e, e * 0.45, 1 - np.minimum(1, 0.7 + e)], -1)))
    panels.append(("relief in raking light" + ("" if like else " (boxes: must be sunk)"), lit))
    lines = [w for ln in text(rep).splitlines() for w in textwrap.wrap(ln, len(panels) * px // 7, subsequent_indent="     ")]
    im = Image.new("RGB", (len(panels) * px, px + 26 + 16 * len(lines) + 12), (24, 24, 28))
    d = ImageDraw.Draw(im)
    for i, (name, a) in enumerate(panels):
        a = np.repeat(a[..., None], 3, 2) if a.ndim == 2 else a
        p = Image.fromarray(np.round(np.clip(a, 0, 1) * 255).astype(np.uint8), "RGB")
        im.paste(p.resize((px, px), Image.Resampling.NEAREST if a.shape[0] < 64 else Image.Resampling.LANCZOS), (i * px, 20))
        d.text((i * px + 4, 4), name, fill=(220, 220, 220))
    if not like:
        for o in openings(viz["ref"])[:12]:
            x0, y0, x1, y1 = (v * px for v in o["box"])
            d.rectangle([3 * px + x0, 20 + y0, 3 * px + x1, 20 + y1], outline=(255, 170, 40), width=2)
    for i, ln in enumerate(lines):
        d.text((8, px + 28 + 16 * i), ln, fill=(140, 230, 150) if rep["ok"] else (255, 170, 120) if i == 0 else (225, 225, 225))
    return im
