"""Puts a study of a surface (patina/preview/study.py) in words, ranks what differs between two and says what to do about it.

``describe(study)``: the surface as a list of things to build. ``compare(ref, rec)``: what differs, the most visible first, each finding with
``says`` (what) and ``fix`` (which kind of node or setting deals with it, for any recipe). How much a number may differ is not set by hand: it
is how much the four quarters of the reference differ from one another. ``shows`` is how much of it is seen, in L*: it orders the list, its sum
is no verdict; two real walls differ as well. The eye has the last word.
"""

from __future__ import annotations

import re

import numpy as np

from patina.preview.study import STEPS, TOLD, TWO_PARTS

SHADING = 30.0                # lightness (L*) that a slope of 1 changes in a sun about 35 degrees high
FAR = 5.0                     # weight of what is left from a distance
SEEN = 0.35                   # differences below this many L* do not show
DISTANT = {"parts", "colour", "pieces", "far", "bands", "uneven", "width"}       # what shows before one steps closer, as do patches of 1/32 of the tile and more
PLAIN = {"high": "the high part", "low": "the low part", "whole": "the surface"}


# ---------------------------------------------------------------- words

def _hex(lab_) -> str:
    L, a, b = lab_
    fy = (L + 16) / 116
    f = np.array([fy + a / 500, fy, fy - b / 200])
    xyz = np.where(f ** 3 > 0.008856, f ** 3, (f - 16 / 116) / 7.787) * np.array([0.9505, 1.0, 1.089])
    rgb = np.array([[3.2406, -1.5372, -0.4986], [-0.9689, 1.8758, 0.0415], [0.0557, -0.2040, 1.0570]]) @ xyz
    s = np.where(rgb <= 0.0031308, 12.92 * rgb, 1.055 * np.maximum(rgb, 0) ** (1 / 2.4) - 0.055)
    return "#" + "".join(f"{int(round(v * 255)):02x}" for v in s.clip(0, 1))


def _mm(v: float) -> str:
    return f"{v:.0f}" if v >= 20 else f"{v:.1f}" if v >= 1 else f"{v:.2f}"


def _shade(d) -> str:
    """A shift of colour (lightness, a, b) in words."""
    L, a, b = (float(v) for v in d)
    w = []
    if abs(L) >= 0.25:
        w.append(f"{abs(L):.1f} {'lighter' if L > 0 else 'darker'}")
    c = max((abs(a), "redder" if a > 0 else "greener"), (abs(b), "yellower" if b > 0 else "bluer"))
    if np.sign(a) == np.sign(b) and min(abs(a), abs(b)) >= 0.25:
        w.append("more colourful" if a > 0 else "greyer")
    elif c[0] >= 0.25:
        w.append(c[1])
    return " and ".join(w) or "the same colour"


def _section(c: np.ndarray, open_: bool) -> str:
    """The way down from the high part into the low one."""
    c = c[np.isfinite(c)]
    deep = -float(c.min())
    if deep < 0.02:
        return "lies level with it"
    rim = float(np.clip(c[0] / c.min(), 0, 1))
    most = int(np.argmax(-c >= 0.8 * deep)) / max(len(c) - 1, 1)
    if rim > 0.6 or most < 0.2:
        form = "steps down and is flat"
    else:
        form = "keeps sinking away from the border" if open_ else "is a wide U" if most < 0.45 else "is a round U"
    return f"{form}, {_mm(deep)} mm deep, {100 * rim:.0f} % of it right at the border"


def _holes(v: float) -> str:
    return "a few deep holes" if v < -0.5 else "a few high bumps" if v > 0.5 else "holes and bumps alike"


def _little(d: float) -> str:
    return "little" if d < 0 else "much"


def _call(names):
    return lambda k: (names or {}).get(k) or PLAIN[k]


def describe(s: dict, names: dict | None = None) -> list[str]:
    """One surface in sentences: what to build."""
    call, out, h = _call(names), [], s["how"]
    if h["by"] is None:
        out.append(f"one kind of surface, {s['relief']:.1f} mm from its lowest to its highest place")
    else:
        told = [TOLD[i] for i in np.argsort(-h["told"]) if h["told"][i] >= 0.2]
        out.append(f"two parts, told apart by {' and '.join(told)}; {s['relief']:.1f} mm from the lowest to the highest place")
    for k, p in s["parts"].items():
        out.append(f"{call(k)}: {100 * p['share']:.0f} % of the area, {_hex(p['lab'])}, roughness {p['rough']:.2f}")
        q = p["pieces"]
        if q:
            out.append(f"  {q['count']} pieces. From one to the next: height {_mm(q['height'])} mm, lightness {q['L']:.1f}, hue {np.hypot(q['a'], q['b']):.1f}; "
                       f"inside one: lightness {q['L_inside']:.1f}, hue {np.hypot(q['a_inside'], q['b_inside']):.1f}")
        for d in p["detail"]:
            if "empty" in d:
                continue
            f, st = d["follows"], d["strength"]
            line = (f"  detail of {_mm(d['size'][0])}-{_mm(d['size'][1])} mm: relief {st['height'][0]:.3f} mm, lightness {st['L'][0]:.2f}, "
                    f"roughness {st['rough'][0]:.3f}")
            if abs(d["holes"][0]) > 0.5:
                line += ", " + _holes(d["holes"][0])
            if d["along"] > 0.25:
                line += f", runs along {d['angle']:.0f} degrees"
            for z in ("low", "high"):
                w = _shade([f[z][c][0] for c in ("L", "a", "b")])
                if w != "the same colour":
                    line += f"; {z}est spots {w}"
            out.append(line)
    for f in s["far"]:
        v = {k: x[0] for k, x in f["strength"].items()}
        out.append(f"from a distance, patches of {_mm(f['size'][0])}-{_mm(f['size'][1])} mm: lightness {v['L']:.2f}, "
                   f"hue {np.hypot(v['a'], v['b']):.2f}, relief {v['height']:.2f} mm, "
                   f"share of {call('low')} {100 * v['share']:.1f} %" + (f"; bands along {f['angle']:.0f} degrees" if f["bands"][0] > 0.35 else ""))
    b = s["border"]
    if b and "low" in b:
        L = b["low"]["L"][0]
        way = f"{_mm(b['reach'])} mm away from it" if b["open"] else "its middle"
        out.append(f"across the border: {call('low')} {_section(b['low']['height'][0], b['open'])}" + ("" if b["open"] else f"; it is {_mm(b['width'])} mm wide"))
        out.append(f"  its lightness against {call('high')}, from the border to {way}: " + " ".join(f"{v:+.1f}" for v in L[[0, 2, 5, 8, 11]]))
        if b["soft"]:
            out.append(f"  the colour changes within {_mm(b['soft'])} mm")
        if b["outline"]:
            out.append("  the outline is ragged: " + ", ".join(f"{100 * v:.0f} % longer by bends of {_mm(w)} mm" for w, v in b["outline"]))
        out.append(f"  from place to place its depth varies by {_mm(b['depth_spread'])} mm")
    return out


# ---------------------------------------------------------------- what to do about it

def _advice(rec: dict):
    """Functions that turn a finding into the setting that deals with it. Sizes are given as recipes take them: fractions of the tile."""
    full = 1000 * rec["tile"]
    relief = max(rec["relief"], 1e-6)

    def part(mm):
        return f"{max(mm / full, 1e-4):.2g}"

    def cells(mm):
        return f"{max(min(full / mm, 256), 1):.0f}"

    def lack(a, b):                                           # what has to be added to a spread b to get a
        return f"{np.sqrt(max(a * a - b * b, 0)) / relief:.2g}"

    return part, cells, lack


def _fix_relief(rec, size, a, b):
    part, _, lack = _advice(rec)
    if a > b:
        return (f"add relief of this size to the height, with a spread of {lack(a, b)} of the relief: k * fine_detail(size={part(size[1])}).height, "
                "or the pits, bumps and cracks it has")
    return "use less of the height detail of this size: a smaller factor on its fine_detail or fbm, or blur(height, ...) on the layer it comes from"


def _fix_follows(rec, size, zone, d):
    part, _, _ = _advice(rec)
    s = part(size[1])
    where = f"(height - blur(height, {s}))" if zone == "high" else f"(blur(height, {s}) - height)"
    if float(np.linalg.norm(d)) < 0.3:
        return f"these spots need no colour of their own: weaken the mask that colours by height at this size (such a mask is made like {where})"
    return (f"lay a thin colour that is {_shade(d)} over the {zone}est spots: layer(..., mask={where}.smoothstep(low, high), small=True); "
            "lumps and holes of fine_detail bring their own masks (bumps, pits)")


# ---------------------------------------------------------------- side by side

def _avg(a: np.ndarray) -> float:
    """Mean of what was measured: a quarter without enough places of a kind holds no number."""
    a = a[np.isfinite(a)]
    return float(a.mean()) if a.size else 0.0


def _off(ref: np.ndarray, rec: np.ndarray) -> tuple[float, float]:
    """(difference of the whole tiles, how far the quarters of the reference lie from its whole)."""
    noise = np.abs(ref[1:] - ref[0])
    return float(rec[0] - ref[0]), _avg(noise)


def compare(ref: dict, rec: dict, names: dict | None = None) -> list[dict]:
    """What differs, the most visible first: {check, view (far or near), part, size (mm), also (range of sizes), shows (L*), says, fix}."""
    out = []
    call = _call(names)
    part, cells, _ = _advice(rec)

    def add(check, where, shows, noise, says, fix, size=None):
        share = ref["parts"][where]["share"] if where in ref["parts"] else 1.0
        if np.isfinite(shows) and shows > max(SEEN, 1.5 * noise):
            far = check.split()[0] in DISTANT or size is not None and size[0] >= 1000 * ref["tile"] / 33
            out.append({"check": check, "view": "far" if far else "near", "part": where, "size": size,
                        "shows": round(float(shows * np.sqrt(share)), 2), "says": says, "fix": fix})

    if len(ref["parts"]) != len(rec["parts"]):
        told = [TOLD[i] for i in np.argsort(-ref["how"]["told"]) if ref["how"]["told"][i] >= 0.2]
        sure = float(np.clip((ref["how"]["clear"] - TWO_PARTS) / 0.05, 0, 1)) if ref["how"]["by"] == "kind" else 1.0        # some hardly have two
        out.append({"check": "parts", "view": "far", "part": "whole", "size": None, "shows": round(2 + 7 * sure, 2),
                    "says": f"the reference has two parts, told apart by {' and '.join(told)}; in yours no two parts can be told apart",
                    "fix": "lay the second part as a material of its own: layer(..., surface(albedo=, roughness=, height=), mask=...) "
                           "with the mask of the pattern (gap, edge, gone)"})
        a, b = ({"whole": s["parts"].get("whole") or max(s["parts"].values(), key=lambda p: p["share"])} for s in (ref, rec))
        pairs = [("whole", a["whole"], b["whole"])]
    else:
        pairs = [(k, p, rec["parts"][k]) for k, p in ref["parts"].items()]
    if rec["how"].get("extra"):
        out.append({"check": "parts", "view": "far", "part": "whole", "size": None, "shows": 2.0,
                    "says": "yours falls into two kinds of surface by colour, height or gloss; the reference is of one kind",
                    "fix": "bring the colours, the roughness and the heights of the layers closer together, or fade their masks"})
    for k, p, q in pairs:
        who = call(k)
        d = q["lab"] - p["lab"]
        add("colour", k, float(np.linalg.norm(d)), 0.0, f"{who} is {_shade(d)}: {_hex(q['lab'])} instead of {_hex(p['lab'])}",
            f"shift the base colours of this part so that they average {_hex(p['lab'])}; mind what the layers on top take away")
        d = q["rough"] - p["rough"]
        add("gloss", k, abs(d) * 25, 0.0, f"{who} is too {'rough' if d > 0 else 'shiny'}: roughness {q['rough']:.2f} instead of {p['rough']:.2f}",
            f"{'lower' if d > 0 else 'raise'} the roughness of its surface(...) by {abs(d):.2f}")
        for x, y in zip(p["detail"], q["detail"]):
            if "empty" in x or "empty" in y:
                continue
            size, sx, sy = x["size"], x["strength"], y["strength"]
            s1 = part(size[1])
            at = f"{who}, detail of {_mm(size[0])}-{_mm(size[1])} mm"
            d, noise = _off(sx["height"], sy["height"])
            slope = x["slope"] / max(sx["height"][0], 1e-9)
            add("relief", k, abs(d) * slope * SHADING, noise * slope * SHADING,
                f"{at}: relief too {'weak' if d < 0 else 'strong'}, {sy['height'][0]:.3f} mm instead of {sx['height'][0]:.3f}",
                _fix_relief(rec, size, sx["height"][0], sy["height"][0]), size)
            d, noise = _off(sx["L"], sy["L"])
            add("shades", k, 2 * abs(d), 2 * noise, f"{at}: light and dark differ too {_little(d)}, {sy['L'][0]:.2f} instead of {sx['L'][0]:.2f}",
                f"more contrast of this size in the colour: a larger factor on fine_detail(size={s1}).tone, or a palette with patches of size={s1}"
                if d < 0 else
                "calmer colour at this size: a smaller factor on its tone or fbm, palette colours closer together, or subtract its blur to keep "
                "the fine grain only", size)
            c = [np.hypot(s["a"], s["b"]) for s in (sx, sy)]
            d, noise = _off(*c)
            add("hues", k, 2 * abs(d), 2 * noise, f"{at}: the hue varies too {_little(d)}, {c[1][0]:.2f} instead of {c[0][0]:.2f}",
                f"palette(size={s1}) with colours that differ in hue and not only in lightness, or mix two hues by fine_detail(size={s1}).tint"
                if d < 0 else
                "bring the hues of the palette closer together, or lower its speckle", size)
            d, noise = _off(x["holes"], y["holes"])
            a, b = _holes(x["holes"][0]), _holes(y["holes"][0])
            if a != b:
                add("holes", k, 0.35 * abs(d) * x["slope"] * SHADING, 0.35 * noise * x["slope"] * SHADING, f"{at}: {b}, the reference has {a}",
                    f"take a few dents off the height, k * fbm(freq={cells(size[1])}).smoothstep(0.62, 0.8), or use the pits, chips and wear of the nodes"
                    if "deep holes" in a else
                    f"let a few lumps stand up: fine_detail(size={part(4 * size[1])}, bumps=0.4), and a colour on its bumps mask"
                    if "high bumps" in a else
                    "the marks of this size go one way only: mix them with plain fine_detail height, or use fewer of them", size)
            if abs(x["along"] - y["along"]) > 0.15:
                more = x["along"] > y["along"]
                says = (f"runs along {x['angle']:.0f} degrees, yours has no clear direction" if more else
                        f"has no direction, yours runs along {y['angle']:.0f} degrees")
                flat = min(x["angle"], 180 - x["angle"]) < 45
                few, many = str(max(int(cells(size[1])) // 5, 1)), cells(size[1])
                add("direction", k, 2 * abs(x["along"] - y["along"]) * x["slope"] * SHADING, 0.0, f"{at}: the relief of the reference {says}",
                    f"give the height some aniso_noise(scale=({few + ', ' + many if flat else many + ', ' + few})), longer {'across' if flat else 'down'}"
                    if more else
                    "swap the stretched noise of this size for fbm or fine_detail", size)
            for z in ("low", "high"):
                fx, fy = (np.stack([s["follows"][z][c] for c in ("L", "a", "b")]) for s in (x, y))
                noise = _avg(np.linalg.norm(fx[:, 1:] - fx[:, :1], axis=0))
                add("follows", k, float(np.linalg.norm(fy[:, 0] - fx[:, 0])), noise,
                    f"{at}: the {z}est spots of the reference are {_shade(fx[:, 0])}, yours are {_shade(fy[:, 0])}", _fix_follows(rec, size, z, fx[:, 0]), size)
        _pieces(add, k, who, p["pieces"], q["pieces"])
    step = float(np.linalg.norm(ref["how"].get("step", np.zeros(5))[:3]))
    for x, y in zip(ref["far"], rec["far"]):
        _far(add, call, cells, step, x, y)
    x, y = ref["border"], rec["border"]
    if x and y:
        _border(add, call, part, x, y)
    return _merge(sorted(out, key=lambda r: (r["check"] != "parts", -r["shows"])))


def _pieces(add, k, who, x, y):
    if not (x and y):
        return
    for c, w, scale, fix in (("height", "stand out or lie back", 0.6, "height_var of the pattern, or tile_random(id).value on the height"),
                             ("L", "differ in lightness", 0.5, "the strength of tile_random(id).value on the colour, or the pieces setting of palette(id=...)")):
        d = y[c] - x[c]
        if abs(d) > 0.25 * x[c]:
            add("pieces", k, scale * abs(d), 0.0, f"{who}: the pieces {w} too {_little(d)}, by {y[c]:.1f}{' mm' * (c == 'height')} instead of {x[c]:.1f}",
                f"{'raise' if d < 0 else 'lower'} {fix}")
    for a, w, fix in (("", "from one piece to the next", "palette(id=...): colours further apart in hue, pieces near 1"),
                      ("_inside", "inside one piece", "palette(id=...): colours further apart in hue, pieces lower, patches smaller than a piece")):
        u, v = (float(np.hypot(r["a" + a], r["b" + a])) for r in (x, y))
        if abs(v - u) > 0.25 * u:
            add("pieces", k, 0.5 * abs(v - u), 0.0, f"{who}: the hue varies too {_little(v - u)} {w}, by {v:.1f} instead of {u:.1f}",
                fix if v < u else "bring the hues of the palette closer together")
    u, v = x["L_inside"], y["L_inside"]
    if abs(v - u) > 0.25 * u:
        add("pieces", k, 0.5 * abs(v - u), 0.0, f"{who}: lightness varies too {_little(v - u)} inside one piece, by {v:.1f} instead of {u:.1f}",
            f"{'more' if v < u else 'less'} contrast between the patches of a piece: palette(id=...) blend and colours, or a stain over it")


def _far(add, call, cells, step, x, y):
    """From a distance only the big patches are left, and the eye is at its keenest for them: they weigh more than their few L*."""
    size, u, v = x["size"], x["strength"], y["strength"]
    at, slow = f"from a distance, patches of {_mm(size[0])}-{_mm(size[1])} mm", f"fbm(freq={cells(size[1])}, octaves=2)"
    hue = lambda s, o: np.hypot(s[o + "a"], s[o + "b"])                                    # noqa: E731
    for name, a, b, more, less in (
            ("lightness", u["own L"], v["own L"], f"let a slow {slow} lighten and darken all parts together, or raise drift and grime of weather",
             "weaken what stains the whole surface: slow fbm, weather, big patches of a palette"),
            ("hue", hue(u, "own "), hue(v, "own "), f"lay a stain of another hue over all parts, its mask from a slow {slow}",
             "bring the hues of the big stains closer together"),
            ("lightness", u["L"], v["L"], f"stain the surface where its pattern is denser: one slow {slow} for the width of the pattern and for the stain",
             "calmer stains, or a more even pattern"),
            ("hue", hue(u, ""), hue(v, ""), f"colour the surface where its pattern is denser: one slow {slow} for the width of the pattern and for the stain",
             "calmer stains, or a more even pattern")):
        d, noise = _off(a, b)
        add("far " + name, "whole", FAR * abs(d), FAR * noise, f"{at}: {name} varies too {_little(d)}, {b[0]:.2f} instead of {a[0]:.2f}",
            more if d < 0 else less, size)
    d, noise = _off(x["bands"], y["bands"])
    if abs(d) > 0.15:
        flat = min(x["angle"], 180 - x["angle"]) < 45
        n = cells(size[1])
        add("bands", "whole", FAR * u["own L"][0] * abs(d), FAR * u["own L"][0] * noise,
            f"{at}: light and dark form bands along {x['angle']:.0f} degrees, yours form blotches" if d < 0 else
            f"{at}: light and dark form blotches, yours form bands along {y['angle']:.0f} degrees",
            f"stretch what darkens the pattern along the bands: aniso_noise(scale=({'2, ' + n if flat else n + ', 2'})), on the colour and "
            "on the width of the pattern alike" if d < 0 else
            "use round noise (fbm) for the big stains instead of stretched noise or runs", size)
    d, noise = _off(u["share"], v["share"])
    add("uneven", "whole", 0.5 * FAR * step * abs(d), 0.5 * FAR * step * noise,
        f"{at}: the share of {call('low')} varies too {_little(d)}, by {100 * v['share'][0]:.1f} % instead of {100 * u['share'][0]:.1f} %",
        f"make the pattern itself uneven, bunched here and thin there: its uneven, wear or width settings driven by a slow {slow}, or a slow warp" if d < 0 else
        "a more even pattern: less uneven, wear or warp", size)


def _border(add, call, part, x, y):
    who = call("low")
    if "low" in x and "low" in y:
        half = x["reach"]
        a, b = x["low"]["height"], y["low"]["height"]
        slope = lambda c: np.gradient(np.concatenate([np.zeros((len(c), 1)), c], 1), half / STEPS, axis=1)             # noqa: E731
        d = slope(b)[0] - slope(a)[0]
        noise = _avg(np.abs(slope(a)[1:] - slope(a)[:1]))
        way = part(y["reach"])
        rims = [float(np.clip(c[0][0] / min(np.nanmin(c[0]), -1e-6), 0, 1)) for c in (a, b)]
        deeper = np.nanmin(b[0]) < np.nanmin(a[0])
        curve = f"distance(mask of the low part, target=\"off\").smoothstep(0, {way})"
        fix = (f"it drops at the border already: start it level with the high part and let it sink inside, height - k * {curve}" if rims[1] > rims[0] + 0.15 else
               f"it starts too level: a small step at the border, then height - k * {curve}" if rims[1] < rims[0] - 0.15 else
               f"make it {'shallower' if deeper else 'deeper'}: mortar of masonry, depth of the pattern's gap, or the k in height - k * {curve}")
        add("section", "low", 2 * SHADING * _avg(np.abs(d)), 2 * SHADING * noise,
            f"{who}, seen from the side: the reference {_section(a[0], x['open'])}; yours {_section(b[0], y['open'])}", fix)
        for side, k, where in (("low", "low", "from its border " + ("inwards" if x["open"] else "to its middle")),
                               ("high", "high", "from its inside to its border")):
            a, b = (np.stack([s[side][c] for c in ("L", "a", "b")]) for s in (x, y))
            a, b = a - np.nanmean(a, -1, keepdims=True), b - np.nanmean(b, -1, keepdims=True)
            noise = _avg(np.linalg.norm(a[:, 1:] - a[:, :1], axis=0))
            order = [0, 4, 11] if side == "low" else [11, 4, 0]
            say = lambda c: " ".join(f"{v:+.1f}" for v in c[0, 0][order])                  # noqa: E731
            rim = float(np.nan_to_num(a[0, 0][0])) - _avg(a[0, 0][6:])
            target = "off" if side == "low" else "on"
            add("shading", k, 2 * _avg(np.linalg.norm(b[:, 0] - a[:, 0], axis=0)), 2 * noise,
                f"{call(k)}: its lightness {where} goes {say(a)} in the reference, {say(b)} in yours",
                f"make its rim {'darker' if rim < 0 else 'lighter'} than its middle by about {abs(rim):.1f} L*: "
                f"colour * mix({1 + 0.022 * rim:.2f}, 1, distance(mask of the low part, target=\"{target}\").smoothstep(0, {way}))" if abs(rim) > 0.3 else
                "keep its colour even up to the border: weaken what darkens or lightens the rim (film, edge, distance)")
        d = y["depth_spread"] - x["depth_spread"]
        if abs(d) > 0.25 * x["depth_spread"]:
            add("depths", "low", 0.6 * abs(d), 0.0,
                f"{who}: its depth varies too {_little(d)} from place to place, by {_mm(y['depth_spread'])} mm instead of {_mm(x['depth_spread'])}",
                f"{'more' if d < 0 else 'less'} slow fbm on the height of the low part, or {'raise' if d < 0 else 'lower'} wear and height_var of the pattern")
    if not (x["open"] or y["open"]) and x["width"]:
        d = y["width"] - x["width"]
        if abs(d) > 0.2 * x["width"]:
            add("width", "low", 6 * abs(d) / x["width"], 0.0, f"{who} is too {'wide' if d > 0 else 'narrow'}: {_mm(y['width'])} mm instead of {_mm(x['width'])}",
                f"gap of the pattern times {x['width'] / max(y['width'], 1e-6):.2f}, or threshold its mask differently")
    for (s, u), (_, v) in zip(x["outline"], y["outline"]):
        if abs(v - u) > 0.3 * u:
            add("outline", "whole", 25 * abs(v - u), 0.0,
                f"the outline between the two is too {'ragged' if v > u else 'smooth'}: bends of about {_mm(s)} mm make it "
                f"{100 * v:.0f} % longer, {100 * u:.0f} % in the reference",
                f"{'less' if v > u else 'more'} wear and uneven in the pattern, or warp its mask {'less' if v > u else 'by an fbm with bends of this size'}", (s, 2 * s))
    d = y["soft"] - x["soft"]
    if x["soft"] and y["soft"] and abs(d) > 0.25 * x["soft"]:
        add("soft", "whole", 1.5 * abs(float(np.log(y["soft"] / x["soft"]))), 0.0,
            f"the colour changes too {'slowly' if d > 0 else 'suddenly'} from one to the other: within {_mm(y['soft'])} mm instead of {_mm(x['soft'])}",
            "harden the mask between the two: smoothstep with a narrower range, less film over the border" if d > 0 else
            f"let the one thin out over the other: a film of its colour whose mask is 1 - distance(mask of the low part).smoothstep(0, {part(x['soft'])}), "
            "broken up by fine_detail, or the film of masonry")


def _merge(rows: list[dict]) -> list[dict]:
    """The same fault at sizes next to each other is one finding: the strongest speaks, the others give the range."""
    way = lambda r: re.findall(r"too \w+|lowest|highest|bands along|has no|deep holes|high bumps|alike", r["says"])[:2]                  # noqa: E731
    out = []
    for r in rows:
        for o in out:
            same = r["size"] and o["size"] and o["check"] == r["check"] and o["part"] == r["part"] and o["view"] == r["view"] and way(o) == way(r)
            if same and r["size"][0] <= o["also"][1] * 1.01 and r["size"][1] >= o["also"][0] * 0.99:
                o["also"] = (min(o["also"][0], r["size"][0]), max(o["also"][1], r["size"][1]))
                break
        else:
            out.append({**r, "also": r["size"]})
    for o in out:
        if o["also"] and o["also"] != o["size"]:
            o["says"] += f" (much the same from {_mm(o['also'][0])} to {_mm(o['also'][1])} mm)"
        o["also"] = [round(float(v), 3) for v in o["also"]] if o["also"] else None
        o["size"] = [round(float(v), 3) for v in o["size"]] if o["size"] else None
    return out


# ---------------------------------------------------------------- the whole job, and its picture

def run(subject, reference=None, *, size: int | None = None, names: dict | None = None, load=None) -> tuple[dict, dict]:
    """(report, pictures) of a scan folder or a recipe, alone or against a scan folder. load(path) compiles a recipe to its document."""
    from concurrent.futures import ThreadPoolExecutor
    from pathlib import Path

    # all of patina that either thread below needs is loaded here: two threads that import modules which import each other can lock up
    import patina.core.evaluator  # noqa: F401
    import patina.mesh.build  # noqa: F401
    import patina.tex.scan  # noqa: F401
    from patina.preview import study as S

    size = size or S.SIZE
    subject, notes = Path(subject), []
    is_scan = subject.is_dir()
    doc = None if is_scan else load(subject)
    with ThreadPoolExecutor(1) as pool:                       # the scan is studied while the recipe is rendered
        ref = pool.submit(S.scan_study, reference, size) if reference else None
        maps, tile, b = S.scan_study(subject, size) if is_scan else (*S.recipe_maps(doc, size), None)
        ref_maps, ref_tile, a = ref.result() if ref else (None, None, None)
        if not tile:
            tile = ref_tile or 1.0
            notes.append(f"the recipe states no real size, {tile:g} m across is assumed: set material(tile_size=...)")
        elif ref_tile and abs(np.log(tile / ref_tile)) > 0.14:
            notes.append(f"the recipe shows {tile:g} m, the scan {ref_tile:g} m: sizes are compared in millimetres, so both are measured right, "
                         f"but detail finer than {3000 * max(tile, ref_tile) / size:.1f} mm is left out")
        if b is None or a is not None:
            b = S.study(maps, tile, like=a)
    rep = {"subject": str(subject), "reference": str(reference) if reference else None, "size": size, "notes": notes,
           "describes": describe(b if a is None else a, names), "study": plain(b), "findings": None if a is None else compare(a, b, names)}
    if a is not None:
        rep["reference_study"] = plain(a)
    pics = [("yours" if not is_scan else subject.name, maps, b)] if a is None else [("reference", ref_maps, a), ("yours", maps, b)]
    return rep, {"pictures": pics, "names": names}


def plain(s: dict) -> dict:
    """A study without its masks, as numbers and lists."""
    def f(v):
        if isinstance(v, dict):
            return {k: f(x) for k, x in v.items() if k not in ("masks", "cut")}
        if isinstance(v, np.ndarray):
            return f(v.tolist())
        if isinstance(v, (list, tuple)):
            return [f(x) for x in v]
        if isinstance(v, (np.bool_, bool)):
            return bool(v)
        if isinstance(v, (float, np.floating)):
            return round(float(v), 5) if np.isfinite(v) else None
        return int(v) if isinstance(v, np.integer) else v
    return f(s)


def text(rep: dict, top: int = 12) -> str:
    lines = [f"Note: {n}" for n in rep["notes"]]
    if rep["findings"] is None:
        return "\n".join(rep["describes"] + lines)
    rows = rep["findings"]
    lines.insert(0, f"{len(rows)} differences, the most visible first (how much shows, in L*: 1 is just visible)" if rows else "no visible difference")
    i, far, near = 0, [r for r in rows if r["view"] == "far"], [r for r in rows if r["view"] == "near"]
    room = min(len(far), max(top // 2, top - len(near)))
    for title, some, show in (("From a distance:", far, room), ("Close up:", near, top - room)):
        lines += [title] if some else []
        for r in some[:show]:
            i += 1
            lines += [f"{i:3d}. [{r['shows']:.1f}] {r['says']}", f"          {r['fix']}"]
        if len(some) > show:
            lines.append(f"     and {len(some) - show} smaller ones")
    return "\n".join(lines)


REF, OURS, PALE, INK = (255, 184, 96), (112, 176, 255), (90, 94, 104), (225, 227, 232)


def _chart(d, box, title, series, ticks, zero=None, unit=""):
    """series: (colour, xs 0..1, ys, wide)."""
    x0, y0, x1, y1 = box
    ys = np.concatenate([np.asarray(s[2], float) for s in series])
    ys = ys[np.isfinite(ys)]
    lo, hi = (float(ys.min()), float(ys.max())) if ys.size else (0.0, 1.0)
    if hi - lo < 1e-6:
        lo, hi = lo - 0.5, hi + 0.5
    lo, hi = lo - 0.06 * (hi - lo), hi + 0.06 * (hi - lo)
    d.text((x0, y0 - 18), title, fill=INK)
    d.rectangle(box, outline=PALE)
    for x, label in ticks:
        d.line([(x0 + x * (x1 - x0), y0), (x0 + x * (x1 - x0), y1)], fill=(50, 53, 60))
        d.text((x0 + x * (x1 - x0) + 2, y1 + 3), label, fill=(170, 174, 184))
    if zero is not None:
        d.line([(x0 + zero * (x1 - x0), y0), (x0 + zero * (x1 - x0), y1)], fill=(150, 154, 164))
    for v in (lo + 0.06 * (hi - lo), hi - 0.06 * (hi - lo)):
        d.text((x0 + 4, y1 - (v - lo) / (hi - lo) * (y1 - y0) - 6), f"{v:.2g}{unit}", fill=(170, 174, 184))
    for colour, xs, v, wide in series:
        pts = [(x0 + x * (x1 - x0), y1 - (y - lo) / (hi - lo) * (y1 - y0)) for x, y in zip(xs, v) if np.isfinite(y)]
        if len(pts) > 1:
            d.line(pts, fill=colour, width=wide, joint="curve")


def build_sheet(rep: dict, viz: dict, px: int = 440, top: int = 12):
    """Colour and parts of each surface; the cross-section over the border or the detail size by size; the findings in words."""
    import textwrap

    from PIL import Image, ImageDraw

    call, pics = _call(viz["names"]), viz["pictures"]
    cols = max(2 * len(pics), 3)
    lines = [w for ln in text(rep, top).splitlines() for w in textwrap.wrap(ln, cols * px // 7, subsequent_indent="          ")]
    ch = 230
    im = Image.new("RGB", (cols * px, 24 + px + 34 + ch + 34 + 16 * len(lines) + 12), (24, 25, 29))
    d = ImageDraw.Draw(im)
    colours = [REF, OURS] if len(pics) == 2 else [REF]
    for i, (name, m, s) in enumerate(pics):
        a = np.where(m["albedo"] <= 0.0031308, m["albedo"] * 12.92, 1.055 * np.maximum(m["albedo"], 1e-9) ** (1 / 2.4) - 0.055)
        h = m["height"]
        lo, hi = np.percentile(h[::4, ::4], [1, 99])
        g = np.clip((h - lo) / max(hi - lo, 1e-6), 0, 1)[..., None]
        two = len(s["masks"]) > 1
        tint = np.where(s["masks"][0][..., None], (1.0, 0.80, 0.55), (0.35, 0.62, 1.0)) if two else np.array([0.8, 0.8, 0.8])
        label = f"{name}: height, {call('high')} yellow, {call('low')} blue" if two else f"{name}: height"
        for j, (v, t) in enumerate(((a, f"{name}: colour"), ((0.15 + 0.85 * g) * tint, label))):
            im.paste(Image.fromarray(np.round(np.clip(v, 0, 1) * 255).astype(np.uint8)).resize((px, px), Image.Resampling.BOX), ((2 * i + j) * px, 24))
            d.text(((2 * i + j) * px + 6, 6), t, fill=colours[i])
    studies = [s for _, _, s in pics]
    y0 = 24 + px + 34
    boxes = [(int(k * cols * px / 3) + 14, y0, int((k + 1) * cols * px / 3) - 14, y0 + ch - 20) for k in range(3)]
    first = studies[0]
    sizes = [x for x in first["sizes"]]
    at = [(i + 0.5) / max(len(sizes), 1) for i in range(len(sizes))]
    ticks = [(x, _mm(s[0])) for x, s in zip(at, sizes)]
    if all(s["border"] and "low" in s["border"] for s in studies):
        reach = max(s["border"]["reach"] for s in studies)
        for box, key, title, unit in ((boxes[0], "height", f"cross-section: height in mm, {call('high')} left, {call('low')} right", ""),
                                      (boxes[1], "L", f"the same way: lightness (L*) against {call('high')}", "")):
            series = []
            for s, c in zip(studies, colours):
                b, r = s["border"], s["border"]["reach"] / reach
                xs = [0.5 - 0.5 * r * (k + 0.5) / STEPS for k in range(STEPS)][::-1] + [0.5 + 0.5 * r * (k + 0.5) / STEPS for k in range(STEPS)]
                series.append((c, xs, np.concatenate([b["high"][key][0][::-1], b["low"][key][0]]), 3))
            _chart(d, box, title, series, [(0.0, f"-{_mm(reach)} mm"), (0.75, f"{_mm(reach / 2)}"), (0.25, f"-{_mm(reach / 2)}")], zero=0.5, unit=unit)
        rest = [(boxes[2], "height", "steepness of the relief by size of detail (mm); thin line: " + call("low"))]
    else:
        rest = [(b, k, f"{w} by size of detail (mm)") for b, k, w in zip(boxes, ("height", "L", "hue"), ("steepness of the relief", "lightness", "hue"))]
    for box, key, title in rest:
        series = []
        for s, c in zip(studies, colours):
            for k, p in s["parts"].items():
                read = {"height": lambda r: r["slope"], "L": lambda r: r["strength"]["L"][0],
                        "hue": lambda r: np.hypot(r["strength"]["a"][0], r["strength"]["b"][0])}[key]
                series.append((c, at, [np.nan if "empty" in r else read(r) for r in p["detail"]], 1 if k == "low" else 3))
        _chart(d, box, title, series, ticks)
    for i, ln in enumerate(lines):
        d.text((14, y0 + ch + 14 + 16 * i), ln, fill=INK)
    return im
