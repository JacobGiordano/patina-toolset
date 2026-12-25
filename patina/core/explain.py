"""Second look at the warnings whose cause is not obvious from the numbers alone.

- W210 (a layer covers almost nothing): names the likely cause. Static: a stroke or stamp upstream
  of the mask that is under one texel at this size (it renders faint, so a threshold removes it).
  Measured, with one extra evaluation of just the values involved: which factor of the mask is
  empty (a product ``a * b`` is split into its factors; a threshold, smoothstep or levels whose
  input never reaches its lower edge is named with the numbers), and for height_max/height_min/
  height_blend the height below under the mask against the layer's own height ``level + scale * p``,
  with a level that would show the layer.
- W250 (implausible albedo): which layer is on top where the albedo is too dark or too bright, and
  its typical colour (``layer_tops`` gives the per-texel top layer the preview needs).

Nothing here changes a rendered value; it only rewrites hints and adds ``data``. The extra
evaluation runs only when such a warning fired.
"""

from __future__ import annotations

from typing import Callable

import numpy as np

from patina.core.quantile import Sorted

SWITCHES = {"threshold": "level", "smoothstep": "lo", "levels": "in_lo"}
HEIGHT_COMPARE = ("height_max", "height_min", "height_blend")
FLATTEN = ("mul", "min")
ZERO = 1e-6


def _nodes(doc: dict) -> dict:
    return {n["id"]: n for n in doc.get("nodes", [])}


def _nid(ref: str) -> str:
    return str(ref).partition(".")[0]


def snippet(text: str | None, span) -> str | None:
    """The recipe text of a one-line span (columns are 1-based code points), shortened."""
    if not text or not span or span[0] != span[2]:
        return None
    lines = text.splitlines()
    if not 0 < span[0] <= len(lines):
        return None
    s = lines[span[0] - 1][span[1] - 1:span[3] - 1].strip()
    return (s[:57] + "...") if len(s) > 60 else (s or None)


def label(doc: dict, ref: str, text: str | None = None) -> str:
    """A readable name for an IR reference: the recipe variable, else the expression's text (or the
    node call) and its line."""
    names = doc.get("names") or {}
    for k, v in names.items():
        if v == ref or (v == _nid(ref) and "." not in v):
            return f"'{k}'"
    n = _nodes(doc).get(_nid(ref))
    if n is None:
        return ref
    out = ref.partition(".")[2]
    code = snippet(text, n.get("src"))
    if code:
        return f"`{code}` (line {n['src'][0]})"
    shown = {k: v for k, v in (n.get("params") or {}).items() if k in (SWITCHES.get(n["type"]), "hi", "width",
                                                                         "size", "level")}
    args = ", ".join(f"{k}={_fmt(v)}" for k, v in shown.items())
    where = f" (line {n['src'][0]})" if n.get("src") else ""
    return f"{n['type']}({args}){'.' + out if out and out != 'out' else ''}{where}"


def _fmt(v) -> str:
    if isinstance(v, float):
        return f"{v:.4g}"
    if isinstance(v, (list, tuple)):
        return "(" + ", ".join(_fmt(x) for x in v) + ")"
    return str(v)


def factors(doc: dict, ref: str, depth: int = 0) -> list[str]:
    """``a * b * c`` (and min) -> [a, b, c]; anything else -> [ref]."""
    n = _nodes(doc).get(_nid(ref))
    if n is None or n["type"] not in FLATTEN or depth > 16:
        return [ref]
    out = []
    for k in ("a", "b"):
        r = (n.get("inputs") or {}).get(k)
        if r is None:
            continue
        rn = _nodes(doc).get(_nid(r))
        if rn is not None and rn["type"] == "const_gray":
            continue
        out += factors(doc, r, depth + 1)
    return out or [ref]


def upstream(doc: dict, ref: str) -> list[dict]:
    """Every node the reference depends on (itself first)."""
    nodes = _nodes(doc)
    seen, order, todo = set(), [], [_nid(ref)]
    while todo:
        nid = todo.pop()
        if nid in seen or nid not in nodes:
            continue
        seen.add(nid)
        order.append(nodes[nid])
        todo += [_nid(r) for r in (nodes[nid].get("inputs") or {}).values()]
    return order


def _size_for(width: float, texels: float) -> int | None:
    """The smallest power-of-two render size (up to 8192) at which ``width`` is ``texels`` texels."""
    n = 16
    while n <= 8192:
        if width * n >= texels:
            return n
        n *= 2
    return None


def tile_dims(v) -> tuple[float, float] | None:
    """A tile_size value (metres, or [across, down]) as (across, down)."""
    if not v:
        return None
    if isinstance(v, (list, tuple)):
        return float(v[0]), float(v[1])
    return float(v), float(v)


def tile_size_of(doc: dict) -> float | None:
    """material(tile_size=...) in metres across (the tile width), if the recipe gave it."""
    d = tile_dims_of(doc)
    return d[0] if d else None


def tile_dims_of(doc: dict) -> tuple[float, float] | None:
    """material(tile_size=...) as (across, down) in metres, if the recipe gave it."""
    for n in doc.get("nodes", []):
        if n["type"] == "material":
            return tile_dims((n.get("params") or {}).get("tile_size"))
    return None


def thin_strokes(doc: dict, ref: str, size: int) -> list[str]:
    """Strokes, stamps and cracks upstream of ``ref`` that are too thin to draw at full strength at ``size``:
    scratches and scatter stamps under one texel, fractures under two (they are drawn 2 texels wide
    and dimmed, so their peak is lower)."""
    out = []
    tile = tile_size_of(doc)

    def real(w: float) -> str:
        return f" ({w * tile * 1000:.3g} mm on a {tile:g} m tile)" if tile else ""

    for n in upstream(doc, ref):
        p = n.get("params") or {}
        if n["type"] == "scratches" and "width" in p:
            w = float(p["width"])
            tex = w * size
            if tex < 1.0:
                at = _size_for(w, 1.0)
                out.append(f"scratches(width={_fmt(w)}){real(w)} is {tex:.2f} texels wide at {size} px, so it "
                           f"renders as a faint line (dimmed to keep its average) and a threshold above that "
                           f"faint value removes it: use width {1.0 / size:.4f} or more at this size, or "
                           f"threshold lower" + (f" (this width is a full texel from {at} px up)" if at else ""))
        elif n["type"] == "scatter" and "size" in p and "stamp" not in (n.get("inputs") or {}):
            scale = p.get("scale", (0.6, 1.0))
            w = float(p["size"]) * float(scale[1])
            tex = w * size
            if tex < 1.0:
                at = _size_for(w, 1.0)
                out.append(f"scatter(size={_fmt(p['size'])}){real(2 * w)} stamps are {2 * tex:.2f} texels across at {size} px, "
                           f"so they render widened and faint: use size {1.0 / size:.4f} or more at this size"
                           + (f" (they reach full strength from {at} px up)" if at else ""))
        elif n["type"] == "fractures":
            w = float(p.get("width", 0.004))
            tex = w * size
            if tex < 2.0:
                at = _size_for(w, 2.0)
                out.append(f"fractures(width={_fmt(w)}){real(w)} is {tex:.2f} texels wide at {size} px, so it is drawn 2 "
                           f"texels wide with its depth lowered to keep the average (main cracks peak near "
                           f"{min(1.0, tex / 2):.2f}, secondary ones lower): a threshold above that removes the "
                           f"cracks; threshold under the peak, or use width {2.0 / size:.4f} or more at this size"
                           + (f" (full depth from {at} px up)" if at else ""))
    return out


def fracture_lines(doc: dict, ref: str) -> list[str]:
    """For each fractures(mode="lines") upstream of ``ref``: the direction every long fracture
    snapped to and how many parallel passes it shows per tile (the angle table is in its doc)."""
    from types import SimpleNamespace

    from patina.tex.reference.fractures import line_angle, line_table, strands_of

    out = []
    for n in upstream(doc, ref):
        p = n.get("params") or {}
        if n["type"] != "fractures" or p.get("mode") != "lines":
            continue
        rows = line_table(SimpleNamespace(seed=int(doc.get("seed", 0))), p)
        parts = []
        for i, r in enumerate(rows):
            k = (int(r[0]), int(r[1]))
            s = strands_of(k)
            parts.append(f"{i + 1} at {line_angle(k):.3g} degrees ({s} pass{'es' if s > 1 else ''} per tile)")
        many = max(strands_of((int(r[0]), int(r[1]))) for r in rows)
        tail = ("; 0 and 90 degrees show one pass, 45 and -45 two, 26.6 and 63.4 three: strands=1 "
                "(or 2) snaps to the fewer-pass directions" if many > 1 else "")
        out.append(f"fractures(mode=\"lines\", angle={_fmt(p.get('angle', 0.0))}, "
                   f"angle_spread={_fmt(p.get('angle_spread', 90.0))}) {n['id']}: fracture "
                   + ", ".join(parts) + tail)
    return out


BLOCK_MIN = 2.0     # W274: a white_noise cell wider than this many texels shows as a square block ...
BLOCK_MAX = 16.0    # ... up to this width; bigger blocks are taken as meant (per-panel values, dithering)
SOFTENERS = ("blur",)   # a white_noise read only through these is not blocky


def blocky_white_noise(doc: dict, size: int, text: str | None = None) -> list[dict]:
    """W274 for each white_noise whose cells are 2 to 16 texels wide at this render size and that is
    read somewhere unsoftened (not only through blur): grain meant per texel that shows as blocks."""
    nodes = _nodes(doc)
    readers: dict[str, list[str]] = {}
    for n in nodes.values():
        for ref in (n.get("inputs") or {}).values():
            if isinstance(ref, str):
                readers.setdefault(_nid(ref), []).append(n["type"])
    out = []
    for n in nodes.values():
        if n["type"] != "white_noise":
            continue
        cells = int((n.get("params") or {}).get("cells", 256))
        span = size / max(cells, 1)
        users = readers.get(n["id"], [])
        if not (BLOCK_MIN < span <= BLOCK_MAX) or (users and all(u in SOFTENERS for u in users)):
            continue
        name = label(doc, f"{n['id']}.out", text)
        sigma = 0.5 / cells
        out.append({"code": "W274", "severity": "warning",
                    "message": f"{name}: white_noise(cells={cells}) makes cells {span:.3g} texels wide at {size} px, "
                               "so the grain shows as square blocks",
                    "node": n["id"],
                    "hint": f"per-texel grain: cells={size} (the render size); soft, larger grain: "
                            f".blur({sigma:.2g}) after it (about half a cell), or value_noise(freq={cells}); "
                            f"blocks over {BLOCK_MAX:g} texels wide are taken as meant and not reported",
                    "data": {"cells": cells, "texels_per_cell": round(span, 3)}})
    return out


LINE_MIN = 0.45                  # texels: a worley outline line thinner than this breaks up or vanishes
LINE_CELL_MIN = 4.0              # texels per cell: smaller cells are grit, not outlined shapes
LINE_FROM_SIZE = 512             # smaller previews are expected to lose fine lines: not reported
LINE_PASS = ("warp",)            # nodes between worley and the cut that keep its distances


def thin_worley_lines(doc: dict, size: int, text: str | None = None) -> list[dict]:
    """W276 for each `worley(...).border` (or `.edge`) cut by threshold, smoothstep or levels into a line
    narrower than a texel at this render size: width = the cut's top edge / scale of the tile width."""
    nodes = _nodes(doc)
    readers: dict[str, list[tuple[str, dict]]] = {}
    for n in nodes.values():
        for k, ref in (n.get("inputs") or {}).items():
            if isinstance(ref, str):
                readers.setdefault(ref, []).append((k, n))
    out, seen = [], set()
    if size < LINE_FROM_SIZE:
        return out
    for w in nodes.values():
        if w["type"] != "worley":
            continue
        scale = int((w.get("params") or {}).get("scale", 8))
        if size / max(scale, 1) < LINE_CELL_MIN:
            continue                    # cells of a few texels: grit, where a cut is grain, not a line
        for port in ("border", "edge"):
            todo, hops = [f"{w['id']}.{port}"], 0
            while todo and hops < 8:
                hops += 1
                ref = todo.pop()
                for k, n in readers.get(ref, []):
                    if n["type"] in LINE_PASS and k in ("x", "src", "in"):
                        todo.append(f"{n['id']}.out")
                        continue
                    if n["type"] not in SWITCHES or k != "x" or n["id"] in seen:
                        continue
                    p = n.get("params") or {}
                    try:
                        if n["type"] == "threshold":
                            mid = float(p.get("level", 0.5))
                        elif n["type"] == "smoothstep":
                            mid = 0.5 * (float(p.get("lo", 0.25)) + float(p.get("hi", 0.75)))
                        else:
                            mid = 0.5 * (float(p.get("in_lo", 0.0)) + float(p.get("in_hi", 1.0)))
                    except (TypeError, ValueError):
                        continue
                    if mid <= 0:
                        continue
                    # where the cut passes half: border < mid on both sides of the outline (2 mid wide);
                    # edge = f2 - f1 grows about twice as fast away from it (mid wide)
                    cut = 2 * mid if port == "border" else mid
                    texels = cut / max(scale, 1) * size
                    if texels >= LINE_MIN:
                        continue
                    seen.add(n["id"])
                    k = 2 if port == "border" else 1
                    need = scale / (k * size)            # the half-way value for a one-texel line
                    name = label(doc, f"{n['id']}.out", text)
                    out.append({"code": "W276", "severity": "warning",
                                "message": f"{name}: the worley(scale={scale}).{port} line it cuts is about "
                                           f"{texels:.2g} texel wide at {size} px, so it breaks into dots or vanishes",
                                "node": n["id"],
                                "hint": f"the line is where {port} is under the cut's middle ({mid:.3g}); that is "
                                        f"{k} x {mid:.3g} / {scale} of the tile. For one texel at {size} px the middle "
                                        f"needs to be {need:.2g} or more (smoothstep(0, {2 * need:.2g})), or use fewer "
                                        f"cells (scale {max(1, int(k * mid * size))} or less), or render larger",
                                "data": {"scale": scale, "cut": cut, "texels": round(texels, 3), "port": port}})
    return out


def _below_name(doc: dict, layer: dict) -> str:
    b = (layer.get("inputs") or {}).get("below", "")
    n = _nodes(doc).get(_nid(b))
    if n is not None and n["type"] == "layer":
        return f"layer:{n['params']['name']}.height"
    return "base.height"


def _q(a: np.ndarray, qs) -> list[float]:
    return [float(x) for x in np.quantile(a, qs)] if a.size else [0.0] * len(qs)


def explain_w210(doc: dict, warnings: list[dict], size: int, evaluate: Callable[[list[str]], dict],
                 text: str | None = None) -> None:
    """Rewrite the hints of the W210 warnings in place. ``evaluate(refs) -> {ref: array}``."""
    nodes = _nodes(doc)
    todo = [w for w in warnings if w.get("code") == "W210" and w.get("node") in nodes]
    if not todo:
        return
    plans, refs = [], []
    for w in todo:
        layer = nodes[w["node"]]
        ins = layer.get("inputs") or {}
        mode = (layer.get("params") or {}).get("height", {}).get("mode", "keep")
        comp = (w.get("data") or {}).get("complement")
        plan = {"w": w, "layer": layer, "mode": mode, "mask": comp or ins.get("mask"), "factors": [], "switch": {},
                "holes": bool(comp)}
        if comp:
            mode = plan["mode"] = "keep"          # the holes are the question, not the height comparison
        if plan["mask"] is not None:
            plan["factors"] = factors(doc, plan["mask"])
            refs += [plan["mask"], *plan["factors"]]
            for f in plan["factors"]:
                fn = nodes.get(_nid(f))
                if fn is not None and fn["type"] in SWITCHES and "x" in (fn.get("inputs") or {}):
                    plan["switch"][f] = fn["inputs"]["x"]
                    refs.append(fn["inputs"]["x"])
        if mode in HEIGHT_COMPARE:
            plan["below"] = _below_name(doc, layer)
            refs.append(plan["below"])
            surf = nodes.get(_nid(ins.get("surface", "")))
            plan["profile"] = (surf.get("inputs") or {}).get("height") if surf else None
            if plan["profile"]:
                refs.append(plan["profile"])
        plans.append(plan)
    try:
        vals = evaluate(list(dict.fromkeys(refs))) if refs else {}
    except Exception:  # noqa: BLE001 - a second look must never turn a warning into a failure
        vals = {}
    for plan in plans:
        w = plan["w"]
        causes = thin_strokes(doc, plan["mask"], size) if plan["mask"] else []
        data = dict(w.get("data") or {})
        if plan["mask"] is not None and plan["mask"] in vals:
            m = np.asarray(vals[plan["mask"]], np.float64)
            data["mask_range"] = [round(float(m.min()), 4), round(float(m.max()), 4)]
            fac = []
            for f in plan["factors"]:
                if f not in vals:
                    continue
                a = np.asarray(vals[f], np.float64)
                zero = float(np.mean(a <= ZERO))
                fac.append((zero, float(a.max()), float(a.mean()), f))
            if len(fac) > 1 or (fac and fac[0][0] > 0.99):
                fac.sort(key=lambda t: (-t[0], t[2]))
                zero, mx, mean, f = fac[0]
                what = "the holes" if plan["holes"] else "the mask"
                text = (f"{'holes' if plan['holes'] else 'mask'} factor {label(doc, f, text)} is 0 on {100 * zero:.1f}% "
                        f"of the tile (max {mx:.3g})"
                        if len(fac) > 1 else f"{what} {label(doc, plan['mask'], text) if plan['holes'] else ''}"
                        f"{' are' if plan['holes'] else ' is'} 0 on {100 * zero:.1f}% of the tile (max {mx:.3g})")
                x = plan["switch"].get(f)
                fn = nodes.get(_nid(f))
                if x is not None and x in vals and fn is not None:
                    key = SWITCHES[fn["type"]]
                    edge = float((fn.get("params") or {}).get(key, 0.0))
                    xa = np.asarray(vals[x], np.float64)
                    if fn["type"] == "smoothstep" and float((fn.get("params") or {}).get("hi", 0.75)) < edge:
                        text += (f": its input {label(doc, x, text)} is below smoothstep(lo={edge:.3g}), which falls, on "
                                 f"{100 * float(np.mean(xa < edge)):.2f}% of the tile (lowest value {xa.min():.3g})")
                    elif fn["type"] != "levels" or float((fn.get("params") or {}).get("out_lo", 0.0)) == 0.0:
                        if float(xa.max()) <= edge:
                            text += (f": its input {label(doc, x, text)} only reaches {xa.max():.3g}, never above "
                                     f"{fn['type']}({key}={edge:.3g})")
                        else:
                            text += (f": its input {label(doc, x, text)} is above {fn['type']}({key}={edge:.3g}) on "
                                     f"{100 * float(np.mean(xa > edge)):.2f}% of the tile (input p99 "
                                     f"{_q(xa, [0.99])[0]:.3g})")
                causes.append(text)
                data["factors"] = [{"factor": label(doc, ff, text), "zero_pct": round(100 * z, 2), "max": round(mx_, 4)}
                                   for z, mx_, _, ff in fac]
        params = plan["layer"].get("params", {}).get("height") or {}
        if plan["mode"] in HEIGHT_COMPARE and params.get("follow"):
            # the level counts from the softened surface below, which is not measured here
            causes.append(f"with follow={float(params['follow']):.3g} level={float(params.get('level', 0.0)):.3g} counts "
                          f"from the softened surface below: 0 lies level with it, a higher level covers more")
        elif plan["mode"] in HEIGHT_COMPARE and plan.get("below") in vals:
            level, scale = float(params.get("level", 0.0)), float(params.get("scale", 1.0))
            H = np.asarray(vals[plan["below"]], np.float64)
            p = np.asarray(vals[plan["profile"]], np.float64) if plan.get("profile") in vals else np.ones_like(H)
            hc = level + scale * p
            m = np.asarray(vals[plan["mask"]], np.float64) if plan["mask"] in vals else np.ones_like(H)
            sel = m > 0.5 if np.any(m > 0.5) else m > ZERO
            if np.any(sel):
                h_lo, h_mid, h_hi = _q(H[sel], [0.01, 0.5, 0.99])
                c_lo, c_hi = _q(hc[sel], [0.01, 0.99])
                no_p = plan.get("profile") not in vals
                text = (f"under the mask the height below is {h_lo:.3g}..{h_hi:.3g} (median {h_mid:.3g}, raw height "
                        f"units) and the layer's own height level + scale * p is {c_lo:.3g}..{c_hi:.3g}")
                if no_p and scale != 0.0:
                    text += (f" (its surface sets no height, so p is 1 and scale={scale:.3g} adds {scale:.3g} to "
                             f"level={level:.3g})")
                mode = plan["mode"]
                wins = (float(np.mean(hc[sel] > H[sel])) if mode == "height_max" else
                        float(np.mean(hc[sel] < H[sel])) if mode == "height_min" else None)
                # with no surface height the level is meant flat: suggest it with scale=0, not level - scale
                s_eff = 0.0 if no_p else scale
                fix = (lambda v: f"{mode}(level={v:.3g}, scale=0)") if no_p and scale != 0.0 else \
                      (lambda v: f"level={v:.3g}")
                d = H[sel] - s_eff * p[sel]       # the level at which a texel flips
                if wins is not None and wins >= 0.5:
                    sug = level
                    text += (f"; the layer's height wins the comparison on {100 * wins:.0f}% of the mask, so the "
                             f"height is not what hides it: the mask is")
                    if no_p and scale != 0.0:
                        text += (f" (for a flat level at {level:.3g} write {mode}(level={level:.3g}, scale=0))")
                elif mode == "height_max":
                    sug = _q(d, [0.25])[0]
                    text += (f"; height_max shows only where that is higher: {fix(sug)} would show it on "
                             f"about a quarter of the mask")
                elif mode == "height_min":
                    sug = _q(d, [0.75])[0]
                    text += (f"; height_min shows only where that is lower: {fix(sug)} would show it on "
                             f"about a quarter of the mask")
                else:
                    sug = _q(d, [0.5])[0]
                    text += f"; around {fix(sug)} the comparison is even (mask 0.5 shows half)"
                causes.append(text)
                data["height_below"] = [round(h_lo, 4), round(h_hi, 4)]
                data["layer_height"] = [round(c_lo, 4), round(c_hi, 4)]
                data["suggested_level"] = round(sug, 4)
        if causes:
            tail = "" if data.get("small") else ("; if the layer is meant to be small (nails, cracks, rust "
                                                 "spots), mark it layer(..., small=True)")
            if plan["holes"]:
                tail = "; if so few holes are meant, mark the layer small=True"
            w["hint"] = "likely cause: " + "; ".join(causes) + tail
            data["causes"] = causes
        w["data"] = data


# --------------------------------------------------------------------------- W250


def second_look_refs(doc: dict, refs: list[str]) -> list[str]:
    """What the second looks after a material evaluation may read, when the material is among ``refs``:
    explain_w210's values for every layer (mask, its factors, the inputs of factors that are switches,
    the height below and the surface height; the same for a ``1 - holes`` mask's holes), the
    colonies(cover=) notes' values, and every layer's alpha (W214, W240/W250's top layer, the dark
    albedo note). The CLI reads them in the main evaluation, so a second look that fires needs no
    second evaluation. Only values of the material's own graph (its upstream nodes and the stack's
    layer/base values), so nothing is evaluated that was not evaluated anyway. Never raises."""
    try:
        outs = doc.get("outputs") or {}
        mats = [outs[r] for r in refs if r in outs and isinstance(outs[r], str)]
        nodes = _nodes(doc)
        mat_ids = {_nid(m) for m in mats if nodes.get(_nid(m), {}).get("type") == "material"}
        if not mat_ids:
            return []
        closure: set[str] = set()
        for m in mat_ids:
            closure |= {n["id"] for n in upstream(doc, f"{m}.albedo")}
        layers = [n for n in doc.get("nodes", []) if n["type"] == "layer" and n["id"] in closure]
        names = {(n.get("params") or {}).get("name") for n in layers}
        out: list[str] = []
        for L in layers:
            ins = L.get("inputs") or {}
            mode = (L.get("params") or {}).get("height", {}).get("mode", "keep")
            mask = ins.get("mask")
            comp = complement_of(doc, mask)
            for mk in (mask, comp):
                if mk is None:
                    continue
                fs = factors(doc, mk)
                out += [mk, *fs]
                for f in fs:
                    fn = nodes.get(_nid(f))
                    if fn is not None and fn["type"] in SWITCHES and "x" in (fn.get("inputs") or {}):
                        out.append(fn["inputs"]["x"])
            if mode in HEIGHT_COMPARE:
                out.append(_below_name(doc, L))
                surf = nodes.get(_nid(ins.get("surface", "")))
                prof = (surf.get("inputs") or {}).get("height") if surf else None
                if prof:
                    out.append(prof)
        out += colonies_cover_refs(doc)
        out += [f"layer:{(L.get('params') or {}).get('name')}.alpha" for L in layers]

        def inside(r: str) -> bool:
            if not isinstance(r, str):
                return False
            if r.startswith("layer:"):
                return r[6:].rpartition(".")[0] in names
            if r.startswith("base."):
                return True
            return _nid(r) in closure and r.partition(".")[2] != ""

        return [r for r in dict.fromkeys(out) if inside(r)]
    except Exception:  # noqa: BLE001 - a speed-up only
        return []


def layer_tops(alphas: list[np.ndarray]) -> np.ndarray:
    """Per texel: index of the uppermost layer with alpha above 0.5, -1 where none (the base)."""
    if not alphas:
        return np.zeros((0, 0), np.int16)
    top = np.full(np.asarray(alphas[0]).shape[:2], -1, np.int16)
    for i, a in enumerate(alphas):
        top[np.asarray(a).reshape(top.shape) > 0.5] = i
    return top


def srgb_hex(lin: np.ndarray) -> str:
    x = np.clip(np.asarray(lin, np.float64)[:3], 0.0, 1.0)
    s = np.where(x <= 0.0031308, x * 12.92, 1.055 * np.power(x, 1 / 2.4) - 0.055)
    return "#" + "".join(f"{int(round(v * 255)):02x}" for v in s)


def attribute(bad: np.ndarray, tops: np.ndarray, names: list[str], albedo: np.ndarray) -> list[dict]:
    """Who is on top where ``bad`` (bool, h x w) is set: [{layer, share_pct, colour}], largest first."""
    idx = tops[bad]
    if idx.size == 0:
        return []
    out = []
    vals, counts = np.unique(idx, return_counts=True)
    alb = albedo[..., :3][bad]
    for v, c in sorted(zip(vals.tolist(), counts.tolist()), key=lambda t: -t[1]):
        sel = idx == v
        out.append({"layer": "base" if v < 0 else names[v], "share_pct": round(100.0 * c / idx.size, 1),
                    "colour": srgb_hex(np.median(alb[sel], axis=0))})
    return out


# --------------------------------------------------------------------------- measured advice
#
# Three warnings that need values the material statistics do not keep. Their values are asked for in
# the same evaluation as the channels (no extra GPU pass; ``advice_refs`` lists them before the
# evaluation, ``advice_warnings`` reads them after):
# - W251: a multiply layer whose albedo, as a factor, darkens what is under it to near black over a
#   real share of the tile (a hex colour is sRGB, so #4a4643 multiplies by 0.06, not 0.29).
# - W233: a replace/height_max/height_min/height_blend layer whose own height is a flat slab far
#   above (or below) everything under it because of its `scale * p` term (replace(level=0.52) without a
#   surface height is 1.52: p is 1, so the pieces stand a full unit proud), while the level alone would
#   not be. Fills that reach into the range under them (caulk in seams) and levels written far out on
#   purpose with scale=0 (a plaster coat over brick) are meant and stay quiet.
# - W232: the final height sits at one end of its range over most of the tile, and a smoothstep,
#   levels, clamp or curve on a surface height clips it flat there (relief lost).
# - W273: a threshold, smoothstep or levels in a layer mask whose input is a sum (`main + noise`) is
#   passed by the smaller terms alone, where its main term (the one with the largest range) is off:
#   the noise meant to break up an edge makes spots all over the tile instead.

NOISE_MAX = 12             # W273: at most this many thresholds of a sum are measured per evaluation
NOISE_SHARE = 0.02         # W273: the threshold is passed where the main term is off on more than this share ...
NOISE_PART = 0.25          # ... and that is at least this part of everywhere it is passed
NOISE_OFF = 0.05           # ... "off" = the main term within this share of its range from its bottom (p1)
NOISE_OFF_SHARE = 0.2      # ... and the main term must be off on at least this share of the tile
MULTIPLY_DARK = 0.2        # W251: the albedo below is multiplied by less than this ...
MULTIPLY_SHARE = 0.02      # ... on more than this share of the tile
SLAB_STEP = 0.25           # W233: the layer's median height at least this far outside the tile's height below ...
SLAB_REL = 0.25            # ... and at least this share of that height range, the level alone at most half as far
SLAB_FLAT = 0.1            # ... with the layer's own height spread under its mask below this share of that range
STUCK_BAND = 0.02          # W232: final height within this of its min or max ...
STUCK_SHARE = 0.5          # ... on more than this share, and a clamp node at its end on more than this share
FLATTENED_SHARE = 0.25     # ... of which this share of the tile had relief in the clamp's input
CLAMPS = ("smoothstep", "levels", "clamp", "curve")
AFFINE = ("add", "sub", "mul", "div")
PASS_X = ("warp", "blur", "offset", "rotate90", "mirror", "repeat")   # keep a plateau a plateau
LUMA_W = np.array([0.2126, 0.7152, 0.0722])


def _const_ref(nodes: dict, ref: str | None) -> bool:
    n = nodes.get(_nid(ref)) if ref else None
    return n is not None and n["type"] in ("const_gray", "const_color")


def _clamp_of(nodes: dict, ref: str) -> str | None:
    """Follow ``ref`` through arithmetic with a constant (``0.2 * x + 0.1``) to a clamping node."""
    for _ in range(16):
        n = nodes.get(_nid(ref))
        if n is None:
            return None
        if n["type"] in CLAMPS:
            return ref
        if n["type"] in ("min", "max"):
            ins = n.get("inputs") or {}
            if any(_const_ref(nodes, r) for r in ins.values()):
                return ref
            return None
        ins = n.get("inputs") or {}
        if n["type"] in PASS_X and "x" in ins:
            ref = ins["x"]
            continue
        if n["type"] not in AFFINE:
            return None
        var = [r for r in ins.values() if not _const_ref(nodes, r)]
        if len(var) != 1:
            return None
        ref = var[0]
    return None


def advice_refs(doc: dict) -> tuple[dict, list[str]]:
    """What the three measured warnings need: (plan, refs to evaluate along with the channels)."""
    nodes = _nodes(doc)
    plan: dict = {"multiply": [], "slab": [], "clamp": [], "noise": [], "scaled": []}
    refs: list[str] = []
    if not doc.get("outputs"):
        return plan, refs
    plan["noise"] = _noise_candidates(doc)
    for c in plan["noise"]:
        refs += [c["x"], *c["terms"]] + ([c["gated"]] if c.get("gated") else [])
    plan["range"] = _range_candidates(doc)
    refs += [c["x"] for c in plan["range"]]
    if "height" not in doc["outputs"]:
        return plan, list(dict.fromkeys(refs))
    layers = [n for n in doc.get("nodes", []) if n["type"] == "layer"]
    surf_heights = []
    mat = next((n for n in doc["nodes"] if n["type"] == "material"), None)
    for L in layers:
        p = L.get("params") or {}
        ins = L.get("inputs") or {}
        name = p.get("name")
        surf = nodes.get(_nid(ins.get("surface", "")))
        sins = (surf or {}).get("inputs") or {}
        mode = (p.get("height") or {}).get("mode", "keep")
        alpha = f"layer:{name}.alpha"
        if p.get("blend_albedo") == "multiply" and sins.get("albedo"):
            plan["multiply"].append({"layer": name, "node": L["id"], "alpha": alpha, "albedo": sins["albedo"]})
            refs += [alpha, sins["albedo"]]
        if mode in ("replace", *HEIGHT_COMPARE):
            rec = {"layer": name, "node": L["id"], "mode": mode, "alpha": alpha, "below": _below_name(doc, L),
                   "profile": sins.get("height"), "params": p.get("height") or {}}
            plan["slab"].append(rec)
            refs += [alpha, rec["below"]] + ([rec["profile"]] if rec["profile"] else [])
        if mode in ("add", "subtract") and sins.get("height") and not _const_ref(nodes, sins["height"]):
            hp = p.get("height") or {}
            amt = hp.get("thickness" if mode == "add" else "depth", 1.0)
            if isinstance(amt, (int, float)) and not isinstance(amt, bool) and float(amt) > 0:
                plan["scaled"].append({"layer": name, "node": L["id"], "mode": mode, "alpha": alpha,
                                       "profile": sins["height"], "amount": float(amt)})
                refs += [alpha, sins["height"]]
        if mode != "keep" and sins.get("height"):
            surf_heights.append((f"layer '{name}'", sins["height"]))
    # the base surface: the bottom of the stack
    if mat is not None:
        cur = (mat.get("inputs") or {}).get("stack") or (mat.get("inputs") or {}).get("base")
        for _ in range(len(layers) + 1):
            n = nodes.get(_nid(cur or ""))
            if n is None or n["type"] != "layer":
                break
            cur = (n.get("inputs") or {}).get("below")
        n = nodes.get(_nid(cur or ""))
        if n is not None and n["type"] == "surface" and (n.get("inputs") or {}).get("height"):
            surf_heights.insert(0, ("the base", n["inputs"]["height"]))
    for owner, h in surf_heights:
        c = _clamp_of(nodes, h)
        if c is not None:
            cin = ((nodes.get(_nid(c)) or {}).get("inputs") or {})
            x = cin.get("x") or next((r for r in cin.values() if not _const_ref(nodes, r)), None)
            plan["clamp"].append({"owner": owner, "height": h, "clamp": c, "input": x})
            refs += [h] + ([x] if x else [])
    if plan["clamp"]:
        refs.append("height")
    # W293: patterns and openings that both shape the height
    hdeps = {u["id"] for u in upstream(doc, doc["outputs"]["height"])}
    walls = [n["id"] for n in doc.get("nodes", []) if n["type"] in WALLS and n["id"] in hdeps]
    holes = [n["id"] for n in doc.get("nodes", []) if n["type"] == "recess" and n["id"] in hdeps]
    if walls and holes:
        plan["through"] = {"walls": walls, "holes": holes}
        refs += ["height"] + [f"{i}.height" for i in walls] + [f"{i}.depth" for i in holes]
    # W235: joints of tiles that shape the height, against the final raw height
    fills = [f"layer:{(L.get('params') or {}).get('name')}.alpha" for L in layers
             if ((L.get("params") or {}).get("height") or {}).get("mode") in ("height_max", "replace", "height_blend")]
    if mat is not None and fills and tile_dims_of(doc):
        final = f"layer:{(layers[-1].get('params') or {}).get('name')}.height"
        hdeps = {u["id"] for u in upstream(doc, doc["outputs"]["height"])}
        for n in doc.get("nodes", []):
            if n["type"] == "tiles" and n["id"] in hdeps:
                g = (n.get("params") or {}).get("gap", 0.005)
                if isinstance(g, (int, float)) and float(g) > 0:
                    plan.setdefault("joints", []).append({"node": n["id"], "type": n["type"], "gap": float(g),
                                                          "edge": f"{n['id']}.edge", "final": final, "fills": fills,
                                                          "relief": (mat.get("params") or {}).get("relief")})
                    refs += [f"{n['id']}.edge", final, *fills]
    return plan, list(dict.fromkeys(refs))


RANGE_INPUTS = ("mask", "density", "source", "length_by")
RANGE_MAX = 32                   # levels/smoothstep/threshold nodes measured per render


def _range_candidates(doc: dict) -> list[dict]:
    """levels, smoothstep and threshold nodes that shape a mask or a density (layer masks, `density=`,
    `source`, `length_by`, any `mask=`), with a measured input: [{node, type, x, lo, hi}]. Colour and
    height curves are left out: a range above the input there only changes a tone."""
    nodes = _nodes(doc)
    shaping: set[str] = set()
    for n in doc.get("nodes", []):
        for k, r in (n.get("inputs") or {}).items():
            if k in RANGE_INPUTS and isinstance(r, str) and _nid(r) not in shaping:
                shaping |= {u["id"] for u in upstream(doc, r)}
    out = []
    for n in doc.get("nodes", []):
        if n["type"] not in SWITCHES or n["id"] not in shaping:
            continue
        x = (n.get("inputs") or {}).get("x")
        if not isinstance(x, str) or _const_ref(nodes, x) or _nid(x) not in nodes:
            continue
        p = n.get("params") or {}
        try:
            if n["type"] == "threshold":
                lo = hi = float(p.get("level", 0.5))
            elif n["type"] == "smoothstep":
                lo, hi = float(p.get("lo", 0.25)), float(p.get("hi", 0.75))
            else:
                lo, hi = float(p.get("in_lo", 0.0)), float(p.get("in_hi", 1.0))
        except (TypeError, ValueError):
            continue                    # a parameter fed by a field: nothing fixed to compare
        if min(lo, hi) <= 0.0 and max(lo, hi) >= 1.0:
            continue                    # a full-range curve or clamp (`levels(0, 1)`), not a cut
        out.append({"node": n["id"], "type": n["type"], "x": x, "lo": min(lo, hi), "hi": max(lo, hi),
                    "rising": hi >= lo})
    return out[:RANGE_MAX]


def _w275(doc, plan, vals, text):
    """A remap range the input (almost) never gets into: above its top (the output stays near its low
    end) or below its bottom (the output is its high end everywhere)."""
    out = []
    nodes = _nodes(doc)
    for c in plan.get("range", []):
        if c["x"] not in vals:
            continue
        X = np.asarray(vals[c["x"]], np.float64)
        if X.ndim == 3 and X.shape[-1] != 1:
            continue                    # a colour input: levels per channel, not a mask
        X = X.reshape(-1)
        top, bot = float(X.max()), float(X.min())   # sparse marks count: a few texels that reach are enough
        if top - bot < 1e-4:
            continue                    # a constant input: a deliberate fixed value
        lo, hi = c["lo"], c["hi"]
        mid = 0.5 * (lo + hi)
        thr = label(doc, c["node"], text)
        rng = f"{lo:.3g}" if lo == hi else f"{lo:.3g}..{hi:.3g}"
        what = "edge" if lo == hi else "range"
        if top < mid or (lo == hi and top <= lo):
            side = "above"
            msg = (f"{thr}: its {what} {rng} lies above what its input {label(doc, c['x'], text)} reaches "
                   f"(at most {top:.3g}), so it is {'empty' if top <= lo else 'nearly empty'}"
                   if c["rising"] else
                   f"{thr}: its {what} {rng} lies above what its input {label(doc, c['x'], text)} reaches "
                   f"(at most {top:.3g}), so it stays near its high end everywhere")
        elif bot >= hi and lo != hi or (lo == hi and bot > lo):
            side = "below"
            msg = (f"{thr}: its {what} {rng} lies below what its input {label(doc, c['x'], text)} reaches "
                   f"(at least {bot:.3g}), so it is {'full' if c['rising'] else 'empty'} everywhere")
        else:
            continue
        p50, p99 = float(np.percentile(X, 50)), float(np.percentile(X, 99))
        hint = (f"the input runs {bot:.3g}..{top:.3g} (median {p50:.3g}, p99 {p99:.3g}); move the "
                f"{nodes[c['node']]['type']} {what} into that span, or stretch the input first "
                f"(`.auto_levels()` or a levels on it)")
        out.append({"code": "W275", "severity": "warning", "message": msg, "node": c["node"], "hint": hint,
                    "data": {"side": side, "lo": round(lo, 4), "hi": round(hi, 4), "input_min": round(bot, 4),
                             "input_max": round(top, 4), "input_p50": round(p50, 4)}})
    return out


def drop_w275_under_w210(doc: dict, warnings: list[dict]) -> list[dict]:
    """A W275 on a factor of the mask of a layer W210 already reports (its hint names the same cut) is
    left out. Factors: the cuts reached from the mask through arithmetic only (a cut that feeds a
    scatter density is not one: W210 does not explain it)."""
    nodes = _nodes(doc)
    under = set()
    for w in warnings:
        L = nodes.get(w.get("node") or "") if w.get("code") == "W210" else None
        todo = [((L or {}).get("inputs") or {}).get("mask")]
        for _ in range(64):
            if not todo:
                break
            n = nodes.get(_nid(todo.pop() or ""))
            if n is None:
                continue
            if n["type"] in SWITCHES:
                under.add(n["id"])
            elif n["type"] in ("mul", "min", "max", "add", "sub", "clamp"):
                todo += [r for r in (n.get("inputs") or {}).values() if isinstance(r, str)]
    return [w for w in warnings if not (w.get("code") == "W275" and w.get("node") in under)]


def _sum_terms(nodes: dict, ref: str, sign: int = 1, depth: int = 0) -> list[tuple[str, int]]:
    """``a + b - c`` -> [(a, 1), (b, 1), (c, -1)] (constants left out); anything else -> [(ref, sign)]."""
    n = nodes.get(_nid(ref))
    if n is None or n["type"] not in ("add", "sub") or depth > 16:
        return [] if _const_ref(nodes, ref) else [(ref, sign)]
    out = []
    for k in ("a", "b"):
        r = (n.get("inputs") or {}).get(k)
        if r is not None:
            out += _sum_terms(nodes, r, -sign if (k == "b" and n["type"] == "sub") else sign, depth + 1)
    return out


def _noise_candidates(doc: dict) -> list[dict]:
    """Thresholds (threshold, smoothstep, levels) in a layer mask whose input is a sum of two or more
    terms: [{node, type, x, terms, edge}]."""
    nodes = _nodes(doc)
    in_masks: dict[str, str] = {}
    for L in doc.get("nodes", []):
        if L["type"] != "layer":
            continue
        m = (L.get("inputs") or {}).get("mask")
        if m:
            for n in upstream(doc, m):
                in_masks.setdefault(n["id"], (L.get("params") or {}).get("name", "?"))
    users: dict[str, list[str]] = {}
    for n in doc.get("nodes", []):
        for r in (n.get("inputs") or {}).values():
            if isinstance(r, str):
                users.setdefault(_nid(r), []).append(n["id"])

    def gated(nid: str) -> str:
        """The product the threshold ends up in (``ring * near``): follow single mul/min users up."""
        ref = f"{nid}.out"
        for _ in range(16):
            u = users.get(_nid(ref), [])
            if len(u) != 1 or nodes[u[0]]["type"] not in ("mul", "min"):
                break
            ref = f"{u[0]}.out"
        return ref

    out = []
    for nid, lname in in_masks.items():
        n = nodes[nid]
        if n["type"] not in SWITCHES:
            continue
        x = (n.get("inputs") or {}).get("x")
        xn = nodes.get(_nid(x or ""))
        if xn is None or xn["type"] not in ("add", "sub"):
            continue
        signed = list(dict.fromkeys(_sum_terms(nodes, x)))
        terms = list(dict.fromkeys(t for t, _ in signed))
        if len(terms) < 2:
            continue
        p = n.get("params") or {}
        if n["type"] == "threshold":
            edge = float(p.get("level", 0.5))
        elif n["type"] == "smoothstep":
            edge = 0.5 * (float(p.get("lo", 0.0)) + float(p.get("hi", 1.0)))
        else:
            edge = 0.5 * (float(p.get("in_lo", 0.0)) + float(p.get("in_hi", 1.0)))
        g = gated(nid)
        out.append({"node": nid, "type": n["type"], "x": x, "terms": terms, "edge": edge, "layer": lname,
                    "positive": [t for t, sg in signed if sg > 0 and (t, -1) not in signed],
                    "gated": g if g != f"{nid}.out" else None})
    return out[:NOISE_MAX]


def _w273(doc, plan, vals, text):
    out = []
    # Terms recur across candidates (one noise sum feeding several layers' thresholds): each term is
    # sorted once and its p1 and p99 come from the sorted copy (np.percentile's numbers,
    # patina.core.quantile); only the main term is converted to float64, and only when it is used.
    arr64: dict[str, np.ndarray] = {}
    p1p99: dict[str, tuple] = {}

    def as64(r: str, shape) -> np.ndarray:
        a = arr64.get(r)
        if a is None:
            a = arr64[r] = np.asarray(vals[r], np.float64).reshape(shape)
        return a

    def pcts(t: str) -> tuple:
        p = p1p99.get(t)
        if p is None:
            s = Sorted(vals[t], np.float64)     # sorted as float32, then widened: same as sorting float64
            p = p1p99[t] = (s.percentile(1), s.percentile(99))
        return p

    for c in plan.get("noise", []):
        if c["x"] not in vals or any(t not in vals for t in c["terms"]):
            continue
        xs = np.shape(vals[c["x"]])
        shape = xs[:2]
        n = int(np.prod(shape))
        # a sum or term of another size fails here, as its reshape to the sum's first two axes would
        if np.size(vals[c["x"]]) != n or any(np.size(vals[t]) != n for t in c["terms"]):
            raise ValueError(f"W273 {c['node']}: values of different sizes")
        amp = {t: float(pcts(t)[1] - pcts(t)[0]) for t in c["terms"]}
        main = max(amp, key=amp.get)
        if amp[main] < 0.05 or main not in c.get("positive", c["terms"]):
            continue                    # a subtracted main term (`blur(m) - m`, `1 - d`): off is where it passes
        lo = float(pcts(main)[0])
        Tm = as64(main, shape)
        off = Tm <= lo + NOISE_OFF * amp[main]
        if float(np.mean(off)) < NOISE_OFF_SHARE:
            continue                    # the main term is on almost everywhere: no "away from it"
        rest = [t for t in amp if t != main]
        if sum(amp[t] for t in rest) >= amp[main]:
            continue                    # not a main term plus a smaller noise: a mix of equals
        X = np.asarray(vals[c["x"]], np.float64).reshape(shape)
        passed = X > c["edge"]
        if c.get("gated"):
            if c["gated"] not in vals:
                continue
            passed &= np.asarray(vals[c["gated"]], np.float64).reshape(X.shape) > 0.1   # gated off: no spot
        alone = passed & off
        share, total = float(np.mean(alone)), float(np.mean(passed))
        if share < NOISE_SHARE or share < NOISE_PART * total:
            continue
        others = X[off] - Tm[off]          # what the other terms and the constants add up to there
        o_hi = float(np.percentile(others, 99))
        node = _nodes(doc)[c["node"]]
        thr = label(doc, c["node"], text)
        msg = (f"{thr} in layer '{c['layer']}' is passed on {100 * share:.1f}% of the tile where its main term "
               f"{label(doc, main, text)} is off: the smaller terms alone cross it ({100 * share / max(total, 1e-9):.0f}% "
               f"of where it is passed)")
        hint = (f"{', '.join(label(doc, t, text) for t in rest)} add up to {o_hi:.3g} (p99) away from the main term, "
                f"above the {node['type']} edge {c['edge']:.3g}, so the noise meant to break up the edge makes "
                f"spots all over the tile; keep the noise under the edge there (a smaller factor, or subtract its "
                f"middle: `0.3 * (noise - 0.5)`), or gate the sum near the main term "
                f"(`* main.blur(0.02).smoothstep(0.01, 0.06)`); ignore this if the spots are meant")
        out.append({"code": "W273", "severity": "warning", "message": msg, "node": c["node"], "hint": hint,
                    "data": {"layer": c["layer"], "share_pct": round(100 * share, 2),
                             "passed_pct": round(100 * total, 2), "main": main, "others_p99": round(o_hi, 4),
                             "edge": round(c["edge"], 4)}})
    return out


def _lin_to_srgb(x):
    x = np.clip(np.asarray(x, np.float64), 0.0, 1.0)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * np.power(x, 1 / 2.4) - 0.055)


def _fmt_rgb(v) -> str:
    v = np.asarray(v, np.float64).reshape(-1)[:3]
    if np.allclose(v, v[0], atol=0.005):
        return f"{v[0]:.2f}"
    return "(" + ", ".join(f"{x:.2f}" for x in v) + ")"


def advice_warnings(doc: dict, plan: dict, vals: dict, text: str | None = None) -> list[dict]:
    """W251, W233, W232, W273, W275 from the values ``advice_refs`` asked for. Never raises."""
    out: list[dict] = []
    try:
        out += _w251(doc, plan, vals, text)
        out += _w233(doc, plan, vals, text)
        out += _w234(doc, plan, vals, text)
        out += _w235(doc, plan, vals, text)
        out += _w293(doc, plan, vals, text)
        out += _w232(doc, plan, vals, text)
        out += _w273(doc, plan, vals, text)
        out += _w275(doc, plan, vals, text)
    except Exception:  # noqa: BLE001 - advice must never turn a render into a failure
        pass
    return out


def _w251(doc, plan, vals, text):
    out = []
    nodes = _nodes(doc)
    for m in plan["multiply"]:
        if m["alpha"] not in vals or m["albedo"] not in vals:
            continue
        a = np.asarray(vals[m["alpha"]], np.float64)
        a = a.reshape(a.shape[:2])
        c = np.asarray(vals[m["albedo"]], np.float64)
        c = c[..., :3] if c.ndim == 3 else np.repeat(c[..., None], 3, axis=-1)
        lum = c @ LUMA_W
        eff = 1.0 + a * (lum - 1.0)          # what the luminance below is multiplied by
        dark = eff < MULTIPLY_DARK
        share = float(np.mean(dark))
        if share <= MULTIPLY_SHARE:
            continue
        factor = np.median(c[dark], axis=0)
        srgb = _lin_to_srgb(factor)
        hex_now = srgb_hex(factor)
        hex_meant = srgb_hex(srgb)          # the hex whose linear value is the number the hex shows
        const = _const_ref(nodes, m["albedo"])
        what = (f"its albedo {hex_now} is sRGB, so as a factor it is {_fmt_rgb(factor)} in linear, not "
                f"{_fmt_rgb(srgb)}" if const else
                f"its albedo there is about {hex_now} (sRGB), a factor of {_fmt_rgb(factor)} in linear")
        msg = (f"multiply layer '{m['layer']}' darkens the albedo under it to less than a fifth on "
               f"{100 * share:.1f}% of the tile")
        hint = (f"{what}: hex colours are sRGB and a multiply factor is linear, so dark hex values multiply by "
                f"far less than they read; to multiply by about {_fmt_rgb(srgb)} write {hex_meant}; light tints "
                f"for damp, stains and dirt films are factors of about 0.6 to 0.8 (#cbcbcb to #e7e7e7, or a tinted "
                f"colour of that lightness); for a stain meant to look this dark (water on wood), use a normal blend "
                f"of the stain colour at partial opacity (layer(..., opacity=0.3 to 0.6), blend_albedo left at "
                f"normal): it darkens and the grain still shows; to turn a colour grey (damp on green paint), a "
                f"normal blend of grey at partial opacity (multiply only darkens, it cannot remove a hue); a dark "
                f"deposit that hides the surface is a normal blend at full strength")
        out.append({"code": "W251", "severity": "warning", "message": msg, "node": m["node"], "hint": hint,
                    "data": {"layer": m["layer"], "share_pct": round(100 * share, 2),
                             "factor_linear": [round(float(x), 4) for x in factor],
                             "albedo_srgb": hex_now, "suggested_srgb": hex_meant}})
    return out


def _w233(doc, plan, vals, text):
    """W233 only for the scale term pushing a layer out of the stack's range: ``scale * p`` (with p = 1
    when the surface sets no height, or a surface height counted on top of a level) puts the layer far
    above everything under it (or below), while the level alone would not. A level that is far above on
    its own (a plaster coat, ``replace(level=1.4, scale=0)``) or a fill that reaches into the range (caulk
    in plank seams) is meant, and stays quiet."""
    out = []
    for s in plan["slab"]:
        if s["alpha"] not in vals or s["below"] not in vals:
            continue
        H = np.asarray(vals[s["below"]], np.float64)
        H = H.reshape(H.shape[:2])
        a = np.asarray(vals[s["alpha"]], np.float64).reshape(H.shape)
        sel = a > 0.5
        if float(np.mean(sel)) < 0.001:
            continue
        no_p = not (s.get("profile") and s["profile"] in vals)
        p = np.ones_like(H) if no_p else np.asarray(vals[s["profile"]], np.float64).reshape(H.shape)
        hp = s["params"]
        level, scale = float(hp.get("level", 0.0)), float(hp.get("scale", 1.0))
        if scale == 0.0 or hp.get("follow"):
            continue                    # a flat level written on purpose, or one that counts from the surface below
        hc = level + scale * p
        h_lo, h_hi = (float(x) for x in np.percentile(H, [1, 99]))      # the whole tile under the layer
        rng = max(h_hi - h_lo, 0.02)
        c_lo, c_mid, c_hi = (float(x) for x in np.percentile(hc[sel], [5, 50, 95]))
        if c_hi - c_lo > SLAB_FLAT * rng:
            continue                    # the layer has its own shape (stamps, a profile): not a slab

        def outside(x: float) -> float:     # signed distance outside the range under the layer, 0 inside
            return x - h_hi if x > h_hi else (x - h_lo if x < h_lo else 0.0)

        d_c, d_l = outside(c_mid), outside(level)
        if abs(d_c) < max(SLAB_STEP, SLAB_REL * rng):
            continue                    # it reaches into the range under it: a fill, a flush piece, a coat
        if abs(d_l) > 0.5 * abs(d_c) and d_l * d_c > 0:
            continue                    # the level alone is out there already: meant (a thick coat, a pit)
        term = float(np.median(scale * p[sel]))
        hb_lo, hb_mid, hb_hi = (float(x) for x in np.percentile(H[sel], [1, 50, 99]))
        where = "above" if d_c > 0 else "below"
        top = "highest" if d_c > 0 else "lowest"
        msg = (f"layer '{s['layer']}' is a flat slab {abs(d_c):.3g} height units {where} the {top} point under it: "
               f"scale * p adds {term:.3g} to its level={level:.3g}")
        pwhy = (f"p is 1 (its surface sets no height), so scale={scale:.3g} adds {term:.3g}" if no_p else
                f"p is its surface height (about {float(np.median(p[sel])):.3g}), so the level and the surface "
                f"height are added")
        why = (f"{s['mode']}(level={level:.3g}, scale={scale:.3g}): its height is level + scale * p = {c_mid:.3g}; "
               f"{pwhy}; the height under it is {h_lo:.3g}..{h_hi:.3g} over the tile ({hb_lo:.3g}..{hb_hi:.3g} "
               f"under its mask)")
        if no_p:
            fix = f"for a flat level write {s['mode']}(level={level:.3g}, scale=0)"
        else:
            fix = (f"for a flat level write {s['mode']}(level={level:.3g}, scale=0); to follow the surface height "
                   f"write {s['mode']}(level=0, scale=1)")
        modes = (f"a fill in seams or gaps up to the surface around it: height_max(level=<a height in "
                 f"{h_lo:.3g}..{h_hi:.3g}>, scale=0); a coat over it (plaster, render): replace(level=<above "
                 f"{h_hi:.3g}>, scale=0); flush pieces: height=keep() or replace(level={hb_mid:.3g}, scale=0)")
        out.append({"code": "W233", "severity": "warning", "message": msg, "node": s["node"],
                    "hint": f"{why}; {fix}; {modes}",
                    "data": {"layer": s["layer"], "mode": s["mode"], "step": round(c_mid - hb_mid, 4),
                             "outside": round(d_c, 4), "scale_term": round(term, 4),
                             "height_below": [round(hb_lo, 4), round(hb_hi, 4)],
                             "height_below_tile": [round(h_lo, 4), round(h_hi, 4)],
                             "layer_height": [round(c_lo, 4), round(c_hi, 4)],
                             "suggested_level": round(hb_mid, 4)}})
    return out


SCALED_P = 0.5            # W234: the layer surface's height under its mask stays below this (p99.9) ...
SCALED_SHARE = 0.002      # ... where the mask is over half on at least this share of the tile


def _w234(doc, plan, vals, text):
    """W234: an add/subtract layer whose surface height p stays well below 1 under its mask, so
    thickness/depth (multiplied by p) changes the height far less than the number written."""
    out = []
    dims = tile_dims_of(doc)
    relief = None
    for n in doc.get("nodes", []):
        if n["type"] == "material":
            r = (n.get("params") or {}).get("relief")
            relief = float(r) if isinstance(r, (int, float)) else None
    for s in plan.get("scaled", []):
        if s["alpha"] not in vals or s["profile"] not in vals:
            continue
        a = np.asarray(vals[s["alpha"]], np.float64)
        a = a.reshape(a.shape[:2])
        sel = a > 0.5
        if float(np.mean(sel)) < SCALED_SHARE:
            continue
        P = np.asarray(vals[s["profile"]], np.float64).reshape(a.shape)
        pa = np.abs(P[sel])
        p5, p50, p95, ptop = (float(x) for x in np.percentile(pa, [5, 50, 95, 99.9]))
        if ptop >= SCALED_P:
            continue                    # p reaches 1-ish somewhere: a shape (a gouge, scratches), not a scaled texture
        amt = s["amount"]
        verb = "raises" if s["mode"] == "add" else "lowers"
        knob = "thickness" if s["mode"] == "add" else "depth"
        lo, mid, hi = amt * p5, amt * p50, amt * p95
        real = ""
        if dims and relief:
            mm = 1000.0 * dims[0] * relief
            real = f" ({lo * mm:.2g}..{hi * mm:.2g} mm, median {mid * mm:.2g} mm)"
        msg = (f"layer '{s['layer']}': {s['mode']}({knob}={amt:.3g}) {verb} the height by only {lo:.3g}..{hi:.3g} "
               f"raw units{real} where its mask is over half (median {mid:.3g}): {knob} is multiplied by the "
               f"surface's own height p, which is {p5:.3g}..{p95:.3g} there, not 1")
        want = amt / max(p50, 1e-3)
        hint = (f"{s['mode']} computes H {'+' if s['mode'] == 'add' else '-'} m * {knob} * p, p = {label(doc, s['profile'], text)}; "
                f"for the full {knob} where the mask is on, stretch the surface height to reach about 1 "
                f"(`.levels(0, {max(p95, 1e-3):.2g})` or `.auto_levels()` on it), or write {knob}={want:.3g} for a median change of {amt:.3g}; "
                f"a surface with no height counts as p = 1")
        out.append({"code": "W234", "severity": "warning", "message": msg, "node": s["node"], "hint": hint,
                    "data": {"layer": s["layer"], "mode": s["mode"], knob: amt,
                             "p_under_mask": [round(p5, 4), round(p50, 4), round(p95, 4)],
                             "change_raw": [round(lo, 4), round(mid, 4), round(hi, 4)]}})
    return out


WALLS = ("masonry", "tiles", "ashlar", "hex", "planks")
THROUGH = 0.6             # W293: the height follows the wall's pattern at least this closely, outside and inside the opening


def _w293(doc, plan, vals, text):
    """W293: the pattern of a wall shows at the back of an opening (or on a pillar) cut from the same height."""
    todo, out = plan.get("through"), []
    if not todo or "height" not in vals:
        return out
    H = np.asarray(vals["height"], np.float64)
    H = H.reshape(H.shape[:2])

    n = max(H.shape[0] // 24, 8)                        # patches, so that frames and other openings do not hide the wall
    m = H.shape[0] // n

    def cut(x):
        return x[:n * m, :n * m].reshape(m, n, m, n).swapaxes(1, 2).reshape(m * m, n * n)

    def follows(a, b):
        """Median over the patches: how closely height a follows the pattern b, and how much a varies there."""
        a0, b0 = a - a.mean(1, keepdims=True), b - b.mean(1, keepdims=True)
        sa, sb = a0.std(1), b0.std(1)
        ok = sb > 1e-6
        if ok.sum() < 4:
            return 0.0, 0.0
        return float(np.median((a0 * b0).mean(1)[ok] / (np.maximum(sa, 1e-12) * sb)[ok])), float(np.median(np.ptp(a[ok], axis=1)))

    depths = {h: np.asarray(vals[f"{h}.depth"], np.float64).reshape(H.shape) for h in todo["holes"]}
    face = (cut(sum(depths.values())) <= 0).all(1)
    if face.sum() < 4:
        return out
    Hc = cut(H)
    for h, D in depths.items():
        back = (cut(D) > 0.999).all(1)
        if back.sum() < 4:
            continue
        for w in todo["walls"]:
            P = cut(np.asarray(vals[f"{w}.height"], np.float64).reshape(H.shape))
            (inside, _), (outside, varies) = follows(Hc[back], P[back]), follows(Hc[face], P[face])
            step = abs(float(np.median(Hc[back]) - np.median(Hc[face])))
            if inside < THROUGH or outside < THROUGH or step < varies:
                continue
            wall, hole = (label(doc, x, text) for x in (w, h))
            name = hole.strip("'")
            out.append({"code": "W293", "severity": "warning", "node": h,
                        "message": f"the joints of {wall} run on through {hole}, as if the wall were one deep block",
                        "hint": f"what lies at another depth is another surface: give it a pattern of its own and join the two with the mask, "
                                f"`mix(wall, back - 25 * {name}.depth, {name}.mask)`, and the ids with `mix_id(...)`; or leave the back plain",
                        "data": {"wall": w, "opening": h, "inside": round(inside, 3), "outside": round(outside, 3)}})
    return out


JOINT_DEEP = 0.9          # W235: joints at least this many times as deep as they are wide


def _w235(doc, plan, vals, text):
    """W235: tile or brick joints about as deep as they are wide (or deeper) at the material's relief:
    raking light and AO turn them into black lines (real grout sits a little below the faces)."""
    out = []
    for j in plan.get("joints", []):
        if j["edge"] not in vals or j["final"] not in vals or not isinstance(j["relief"], (int, float)):
            continue
        H = np.asarray(vals[j["final"]], np.float64)
        H = H.reshape(H.shape[:2])
        E = np.asarray(vals[j["edge"]], np.float64).reshape(H.shape)
        joint, face = E > 0.99, E < 0.01
        if float(np.mean(joint)) < 0.002 or float(np.mean(face)) < 0.05:
            continue
        # only joints filled by a layer (grout, mortar): an open gap (setts in sand, panel grooves) is meant deep
        filled = [f for f in j["fills"] if f in vals
                  and float(np.mean(np.asarray(vals[f], np.float64).reshape(H.shape)[joint] > 0.5)) > 0.5]
        if not filled:
            continue
        hf, hj = float(np.median(H[face])), float(np.median(H[joint]))
        relief = float(j["relief"])
        depth = (hf - hj) * relief                  # tile fractions
        width = j["gap"]
        if depth < JOINT_DEEP * width:
            continue
        dims = tile_dims_of(doc)
        mm = 1000.0 * dims[0]
        size = f"{depth * mm:.3g} mm deep and {width * mm:.3g} mm wide"
        fill = filled[0].partition(":")[2].rpartition(".")[0]
        name = label(doc, f"{j['node']}.edge", text).replace(".edge", "")
        target = 0.4 * width / relief               # raw units: a joint a little below the faces
        msg = (f"the joints of {name}, filled by layer '{fill}', are {size} (about {depth / width:.2g} times their "
               f"width): in raking light and AO they read as black lines")
        hint = (f"the faces sit at about {hf:.3g} and the joints at {hj:.3g} raw height units, at relief={relief:g}; "
                f"grout or mortar a little below the faces (about {100 * 0.4:.0f}% of the joint width deep) is a fill at "
                f"about level {hf - target:.3g} (`height_max(level={hf - target:.2g}, scale=0)` or a surface height "
                f"there), or a lower relief; ignore this for a recessed joint meant to look dark (raked-out "
                f"mortar on old brick); the relief is {1000 * relief * dims[0]:.3g} mm per raw unit at this tile_size")
        out.append({"code": "W235", "severity": "warning", "message": msg, "node": j["node"], "hint": hint,
                    "data": {"depth": round(depth, 6), "width": width, "ratio": round(depth / width, 3),
                             "face_height": round(hf, 4), "joint_height": round(hj, 4),
                             "fill": fill, "depth_mm": round(depth * mm, 3), "width_mm": round(width * mm, 3)}})
    return out


def nodes_type(doc: dict, ref: str) -> str:
    n = _nodes(doc).get(_nid(ref))
    return n["type"] if n else "value"


def _w232(doc, plan, vals, text):
    if not plan["clamp"] or "height" not in vals:
        return []
    h = np.asarray(vals["height"], np.float64)
    top = float(np.mean(h >= 1.0 - STUCK_BAND))
    bot = float(np.mean(h <= STUCK_BAND))
    if max(top, bot) <= STUCK_SHARE:
        return []
    end = "top" if top >= bot else "bottom"
    share = max(top, bot)
    causes, found = [], []
    for c in plan["clamp"]:
        if c["height"] not in vals:
            continue
        x = np.asarray(vals[c["height"]], np.float64)
        lo, hi = float(x.min()), float(x.max())
        band = max(hi - lo, 1e-6) * 0.01
        at_m = (x >= hi - band) if end == "top" else (x <= lo + band)
        at = float(np.mean(at_m))
        # what the clamp flattened: where its output sits at the end but its input did not (a plateau that
        # was already in the input, like tile tops, is not the clamp's doing)
        flat = at
        if c.get("input") in vals:
            xi = np.asarray(vals[c["input"]], np.float64)
            if xi.ndim == 3:
                xi = xi.mean(axis=-1)
            ilo, ihi = float(xi.min()), float(xi.max())
            iband = max(ihi - ilo, 1e-6) * 0.01
            in_end = (xi >= ihi - iband) if end == "top" else (xi <= ilo + iband)
            # a clamp inverted by a negative factor flips ends; take the larger of both readings
            in_other = (xi <= ilo + iband) if end == "top" else (xi >= ihi - iband)
            flat = min(float(np.mean(at_m & ~in_end)), float(np.mean(at_m & ~in_other)))
        if at > STUCK_SHARE and flat > FLATTENED_SHARE and hi - lo > 1e-6:
            lab = label(doc, c["clamp"], text)
            if lab.startswith("'"):
                lab += f" (a {nodes_type(doc, c['clamp'])})"
            causes.append(f"{lab} clips the height of {c['owner']} flat at its {end} on "
                          f"{100 * at:.0f}% of the tile")
            found.append({"owner": c["owner"], "clamp": lab, "share_pct": round(100 * at, 1)})
    if not causes:
        return []
    msg = f"the height is within 2% of its {end} on {100 * share:.0f}% of the tile: the relief there is flat"
    hint = ("; ".join(causes) + "; a smoothstep or levels with a narrow input range turns most of a shape into a "
            "plateau: widen it (smoothstep(0, 0.9), levels with in_hi near the input's max), or shape the height "
            "with levels(gamma=...) or curve(...), which keep the relief")
    return [{"code": "W232", "severity": "warning", "message": msg, "node": None, "hint": hint,
             "data": {"end": end, "share_pct": round(100 * share, 1), "causes": found}}]


# --------------------------------------------------------------------------- small layers, thin strokes


def small_layer_strokes(doc: dict, material: dict | None, size: int) -> list[dict]:
    """W210 for a layer marked small=True that covers little because a stroke upstream of its mask is
    under one texel at this size (small=True silences W210 for layers meant to be small, not this)."""
    if not material:
        return []
    nodes = _nodes(doc)
    out = []
    from patina.core.stack import NEARLY_EMPTY

    for L in material.get("layers") or []:
        if not L.get("small") or L.get("coverage", 100.0) >= 100.0 * NEARLY_EMPTY:
            continue
        n = nodes.get(L.get("node"))
        mask = ((n or {}).get("inputs") or {}).get("mask")
        if not mask:
            continue
        causes = thin_strokes(doc, mask, size)
        if not causes:
            continue
        out.append({"code": "W210", "severity": "warning",
                    "message": f"layer '{L['name']}' (small) covers {L['coverage']:.2f}% of the tile and its strokes "
                               f"are too thin to draw at full strength at {size} px",
                    "node": L["node"], "hint": "likely cause: " + "; ".join(causes),
                    "data": {"layer": L["name"], "coverage": L["coverage"], "small": True, "causes": causes}})
    return out


# --------------------------------------------------------------------------- `1 - x` masks, hidden partners


def complement_of(doc: dict, ref: str | None) -> str | None:
    """``1 - x`` or ``invert(x)`` -> x (not a constant); anything else -> None."""
    nodes = _nodes(doc)
    n = nodes.get(_nid(ref or ""))
    if n is None:
        return None
    ins = n.get("inputs") or {}
    x = None
    if n["type"] == "invert":
        x = ins.get("x")
    elif n["type"] == "sub":
        a = nodes.get(_nid(ins.get("a", "")))
        if a is not None and a["type"] == "const_gray" and float((a.get("params") or {}).get("value", 0)) == 1.0:
            x = ins.get("b")
    if not x or _const_ref(nodes, x):
        return None
    return x


def complement_holes(doc: dict, material: dict | None, text: str | None = None) -> list[dict]:
    """W210 for a layer whose mask is ``1 - x`` (or ``invert(x)``) and whose holes x cover almost nothing:
    the layer is nearly whole, so whatever x was meant to cut out (chips, bare spots) barely shows. The
    plain W210 (a layer covering almost nothing) cannot see this. small=True silences it."""
    from patina.core.stack import NEARLY_EMPTY

    if not material:
        return []
    nodes = _nodes(doc)
    out = []
    for L in material.get("layers") or []:
        n = nodes.get(L.get("node") or "")
        x = complement_of(doc, ((n or {}).get("inputs") or {}).get("mask"))
        if x is None or L.get("small"):
            continue
        holes = 100.0 - float(L.get("mask_mean", 100.0))
        if holes >= 100.0 * NEARLY_EMPTY:
            continue
        mask_text = snippet(text, (nodes.get(_nid(n["inputs"]["mask"])) or {}).get("src")) or f"1 - {label(doc, x, text)}"
        out.append({"code": "W210", "severity": "warning",
                    "message": f"layer '{L['name']}' has almost no holes: its mask is `{mask_text}` and "
                               f"{label(doc, x, text)} covers only {holes:.2f}% of the tile, so the layer is "
                               f"{L.get('coverage', 0):.1f}% whole and what should show through its holes barely does",
                    "node": L["node"],
                    "hint": f"check {label(doc, x, text)} (its count, size or threshold); if so few holes are "
                            f"meant, mark the layer small=True",
                    "data": {"layer": L["name"], "complement": x, "holes_pct": round(holes, 3),
                             "coverage": L.get("coverage")}})
    return out


HIDDEN_COVER = 1.0        # percent: a layer covering at least this much ...
HIDDEN_TOP = 0.01         # ... and on top on less than this share of its coverage ...
HIDDEN_TOP_ABS = 0.1      # ... and less than this percent of the tile: its colour never shows


def hidden_by_partner(doc: dict, warnings: list[dict], material: dict | None,
                      evaluate: Callable[[list[str]], dict], text: str | None = None) -> list[dict]:
    """W214 for a layer that sets a colour and covers a real share of the tile but is on top almost
    nowhere: a later layer covers it wherever it shows (W212 misses it when the layer's add/subtract
    height still shows). Names the later layer that covers it most, with a ring hint when both masks
    are ``1 - holes`` and this layer's holes are the dilated ones. Never raises."""
    try:
        if not material:
            return []
        flagged = {w.get("node") for w in warnings or [] if w.get("code") in ("W210", "W212")}
        layers = material.get("layers") or []
        cands = []
        for i, L in enumerate(layers):
            if L.get("node") in flagged or "albedo" not in (L.get("channels") or []):
                continue
            cov, top = float(L.get("coverage") or 0), L.get("on_top")
            if top is None or cov < HIDDEN_COVER or i == len(layers) - 1:
                continue
            if float(top) >= HIDDEN_TOP * cov or float(top) >= HIDDEN_TOP_ABS:
                continue
            cands.append(i)
        if not cands:
            return []
        names = [L["name"] for L in layers]
        nodes = _nodes(doc)

        def covers_colour(j: int) -> bool:   # a later layer that replaces the colour (not multiply)
            n = nodes.get(layers[j].get("node") or "") or {}
            return ("albedo" in (layers[j].get("channels") or [])
                    and (n.get("params") or {}).get("blend_albedo", "normal") != "multiply")

        cands = [i for i in cands if any(covers_colour(j) for j in range(i + 1, len(layers)))]
        if not cands:
            return []
        refs = list(dict.fromkeys(f"layer:{names[j]}.alpha" for i in cands for j in range(i, len(layers))
                                  if j == i or covers_colour(j)))
        vals = evaluate(refs)
        out = []
        for i in cands:
            L = layers[i]
            a = np.asarray(vals[f"layer:{L['name']}.alpha"], np.float64)
            a = a.reshape(a.shape[:2])
            sel = a > 0.5
            if not sel.any():
                continue
            best, share, rest = None, 0.0, np.ones_like(a)
            for j in range(i + 1, len(layers)):
                if not covers_colour(j):
                    continue
                b = np.asarray(vals[f"layer:{names[j]}.alpha"], np.float64).reshape(a.shape)
                rest *= 1.0 - b
                sh = float(np.mean(b[sel] > 0.5))
                if sh > share:
                    best, share = j, sh
            shown = 100.0 * float(np.mean(a * rest))     # where its colour is on top
            if best is None or shown >= HIDDEN_TOP * float(L["coverage"]) or shown >= HIDDEN_TOP_ABS:
                continue
            P = layers[best]
            msg = (f"layer '{L['name']}' covers {L['coverage']:.1f}% of the tile but its colour is on top on only "
                   f"{shown:.3f}%: layer '{P['name']}' covers it on {100 * share:.0f}% of where it shows, so its "
                   f"colour never shows" + (" (only its height does)" if L.get("mode") in ("add", "subtract") else ""))
            hint = (f"give '{L['name']}' a mask that reaches beyond '{P['name']}' (where it should show), lower "
                    f"'{P['name']}' there, or drop '{L['name']}'")
            xi = complement_of(doc, ((nodes.get(L["node"]) or {}).get("inputs") or {}).get("mask"))
            xj = complement_of(doc, ((nodes.get(P["node"]) or {}).get("inputs") or {}).get("mask"))
            if xi and xj:
                xn = nodes.get(_nid(xi))
                if xn is not None and xn["type"] == "dilate" and (xn.get("inputs") or {}).get("x") == xj:
                    hint = (f"both masks are `1 - holes` and '{L['name']}' has the larger (dilated) holes, so "
                            f"'{P['name']}' covers it everywhere; for a ring of '{L['name']}' around the holes in "
                            f"'{P['name']}', swap them: '{L['name']}' mask=1 - {label(doc, xj, text)}, "
                            f"'{P['name']}' mask=1 - {label(doc, xj, text)}.dilate(...) (the layer under shows "
                            f"where the one above has bigger holes)")
            out.append({"code": "W214", "severity": "warning", "message": msg, "node": L["node"], "hint": hint,
                        "data": {"layer": L["name"], "by": P["name"], "coverage": L["coverage"],
                                 "on_top": L["on_top"], "colour_on_top": round(shown, 4),
                                 "covered_pct": round(100 * share, 1)}})
        return out
    except Exception:  # noqa: BLE001 - a second look must never turn a render into a failure
        return []


# --------------------------------------------------------------------------- dark albedo, colour per layer

DARK_FLOOR = 0.02         # linear luminance (sRGB about 39): darker than charcoal, wet asphalt or biotite ...
DARK_SHARE = 0.005        # ... on at least this share of the non-metal area: a readout note (not a warning)


def multiply_layers(doc: dict) -> list[dict]:
    """[{layer, albedo}] of the layers with blend_albedo="multiply" and a surface albedo."""
    nodes = _nodes(doc)
    out = []
    for L in doc.get("nodes", []):
        p = L.get("params") or {}
        if L["type"] != "layer" or p.get("blend_albedo") != "multiply":
            continue
        surf = nodes.get(_nid((L.get("inputs") or {}).get("surface", ""))) or {}
        alb = (surf.get("inputs") or {}).get("albedo")
        if alb:
            out.append({"layer": p.get("name"), "albedo": alb})
    return out


def dark_refs(doc: dict, names: list[str]) -> list[str]:
    """What dark_note and layer_colours read: every layer's alpha and each multiply layer's albedo."""
    return list(dict.fromkeys([f"layer:{n}.alpha" for n in names] + [m["albedo"] for m in multiply_layers(doc)]))


def dark_note(doc: dict, names: list[str], albedo, metallic, vals: dict) -> dict | None:
    """A readout note when the non-metal albedo is under DARK_FLOOR on a noticeable share: how much, the
    darkest value, which layer is on top there and which multiply layers darken it (with their factor
    there). Not a warning: dark materials (tar, wet asphalt, bark fissures) are often meant. Never raises."""
    try:
        alb = np.asarray(albedo, np.float64)
        alb = alb[..., :3] if alb.ndim == 3 else np.repeat(alb[..., None], 3, axis=-1)
        lum = alb @ LUMA_W
        met = np.asarray(metallic, np.float64).reshape(lum.shape)
        diel = met <= 0.1
        if float(np.mean(diel)) < 0.01:
            return None
        dark = diel & (lum < DARK_FLOOR)
        share = float(dark.sum()) / float(diel.sum())
        if share < DARK_SHARE:
            return None
        alphas = [np.asarray(vals[f"layer:{n}.alpha"], np.float64).reshape(lum.shape) for n in names
                  if f"layer:{n}.alpha" in vals]
        by = attribute(dark, layer_tops(alphas), names, alb) if len(alphas) == len(names) and names else []
        mult = []
        for m in multiply_layers(doc):
            ar = f"layer:{m['layer']}.alpha"
            if ar not in vals or m["albedo"] not in vals:
                continue
            a = np.asarray(vals[ar], np.float64).reshape(lum.shape)
            on = dark & (a > 0.05)
            if not on.any():
                continue
            c = np.asarray(vals[m["albedo"]], np.float64)
            cl = c[..., :3] @ LUMA_W if c.ndim == 3 else c.reshape(lum.shape)
            cl = np.broadcast_to(cl, lum.shape)
            eff = 1.0 + a * (cl - 1.0)
            mult.append({"layer": m["layer"], "share_pct": round(100.0 * float(on.sum()) / float(dark.sum()), 1),
                         "factor": round(float(np.median(eff[on])), 3)})
        mult.sort(key=lambda d: -d["share_pct"])
        lo = float(lum[dark].min())
        text = (f"dark albedo: under {DARK_FLOOR:g} linear (sRGB 39) on {100 * share:.1f}% of the non-metal area "
                f"(darkest {lo:.3g})")
        if by:
            text += "; on top there: " + ", ".join(
                f"{'base' if b['layer'] == 'base' else repr(b['layer'])} {b['share_pct']:.0f}% (typical {b['colour']})"
                for b in by[:3])
        if mult:
            text += "; multiply layers over it: " + ", ".join(
                f"'{d['layer']}' on {d['share_pct']:.0f}% of it (factor about {d['factor']:.2g})" for d in mult[:3])
            text += (". Dark materials (tar, wet asphalt, biotite) sit near 0.02-0.04; a multiply over a colour "
                     "that is already dark goes below that: lighten the multiply there or the colour under it")
        else:
            text += (". Dark materials (tar, wet asphalt, biotite) sit near 0.02-0.04: if this is not meant, "
                     "lighten the colour of the layer on top there")
        return {"text": text, "share_pct": round(100 * share, 2), "darkest": round(lo, 5), "by_layer": by,
                "multiply": mult}
    except Exception:  # noqa: BLE001 - a readout nicety
        return None


def layer_colours(names: list[str], albedo, vals: dict) -> dict:
    """{layer (or "base"): (hex sRGB of the mean linear albedo, share %)} where each layer is the uppermost
    one over half (what you see as that layer), for the stats readout. Never raises."""
    try:
        alb = np.asarray(albedo, np.float64)
        alb = alb[..., :3] if alb.ndim == 3 else np.repeat(alb[..., None], 3, axis=-1)
        alphas = [np.asarray(vals[f"layer:{n}.alpha"], np.float64).reshape(alb.shape[:2]) for n in names]
        tops = layer_tops(alphas)
        out = {}
        for i, n in [(-1, "base")] + list(enumerate(names)):
            sel = tops == i
            if sel.any():
                out[n] = (srgb_hex(alb[sel].mean(axis=0)), round(100.0 * float(sel.mean()), 3))
        return out
    except Exception:  # noqa: BLE001
        return {}


# --------------------------------------------------------------------------- W213

FAINT_ALBEDO = 10.0 / 255.0      # sRGB, per channel
FAINT_ROUGH = 0.08
FAINT_TOUCH = 0.05               # alpha above this: texels the layer touches
FAINT_MAX = 8                    # layers looked at per render
FAINT_VISIBLE = 0.5              # percent: only small layers (where W212 used to fire) are looked at


def faint_candidates(material: dict | None, warnings: list[dict]) -> list[dict]:
    """Layers worth a faint check: they show (no W210/W212), set albedo or roughness and no relief, and
    are visible on under 0.5 % of the tile (small marks: scuffs, stains, where "hidden" used to be
    reported). Large soft layers are left alone: subtle films and halos are usually meant."""
    if not material:
        return []
    flagged = {w.get("node") for w in warnings or [] if w.get("code") in ("W210", "W212")}
    layers = material.get("layers") or []
    out = []
    for i, L in enumerate(layers):
        ch = set(L.get("channels") or [])
        if L.get("node") in flagged or not ch & {"albedo", "roughness"}:
            continue
        if "height" in ch and L.get("mode") not in (None, "keep"):
            continue
        cov, vis = float(L.get("coverage") or 0.0), float(L.get("visible") or 0.0)
        if cov < 0.05 or vis < 0.05:
            continue
        if vis >= FAINT_VISIBLE:
            continue                    # a large layer: subtle on purpose (films, halos) as often as not
        below = f"layer:{layers[i - 1]['name']}" if i > 0 else "base"
        out.append({"layer": L, "below": below, "channels": ch})
    return out[:FAINT_MAX]


def explain_faint(doc: dict, warnings: list[dict], material: dict | None,
                  evaluate: Callable[[list[str]], dict]) -> list[dict]:
    """W213 for layers that show but change almost nothing where they do. ``evaluate(refs) -> {ref: array}``
    (one extra evaluation, only when there are candidates). Never raises."""
    try:
        cands = faint_candidates(material, warnings)
        if not cands:
            return []
        refs = []
        for c in cands:
            name = c["layer"]["name"]
            refs += [f"layer:{name}.alpha", f"layer:{name}.albedo", f"{c['below']}.albedo",
                     f"layer:{name}.roughness", f"{c['below']}.roughness"]
        vals = evaluate(list(dict.fromkeys(refs)))
        out = []
        for c in cands:
            L = c["layer"]
            name = L["name"]
            a = np.asarray(vals[f"layer:{name}.alpha"], np.float64)
            a = a.reshape(a.shape[:2])
            touch = a > FAINT_TOUCH
            if not touch.any():
                continue
            ca = np.asarray(vals[f"layer:{name}.albedo"], np.float64)[..., :3]
            cb = np.asarray(vals[f"{c['below']}.albedo"], np.float64)[..., :3]
            d_alb = np.max(np.abs(_lin_to_srgb(ca) - _lin_to_srgb(cb)), axis=-1)[touch]
            ra = np.asarray(vals[f"layer:{name}.roughness"], np.float64).reshape(a.shape)
            rb = np.asarray(vals[f"{c['below']}.roughness"], np.float64).reshape(a.shape)
            d_r = np.abs(ra - rb)[touch]
            p_alb = float(np.percentile(d_alb, 95))
            p_r = float(np.percentile(d_r, 95))
            if p_alb >= FAINT_ALBEDO or p_r >= FAINT_ROUGH:
                continue
            amax = float(np.percentile(a[touch], 99))
            strong = touch & (a >= np.percentile(a[touch], 75))
            col_l = srgb_hex(np.median(ca[strong], axis=0) if "albedo" in c["channels"] else np.median(cb[strong], axis=0))
            col_b = srgb_hex(np.median(cb[strong], axis=0))
            what = f"the albedo by at most {255 * p_alb:.0f}/255 (sRGB) and the roughness by {p_r:.3f}"
            hint = (f"its mask (times opacity) reaches {amax:.2f} at most (p99) on the {100 * float(np.mean(touch)):.2f}% "
                    f"of the tile it touches; there the colour goes from {col_b} (under it) to {col_l}. Raise "
                    f"the mask (levels, a larger factor) or the opacity, or pick a colour further from {col_b}"
                    + ("; a roughness-only change needs 0.1 or more to read in raking light"
                       if "albedo" not in c["channels"] else ""))
            out.append({"code": "W213", "severity": "warning",
                        "message": f"layer '{name}' is too faint to see: where it shows it changes {what} (p95)",
                        "node": L.get("node"), "hint": hint,
                        "data": {"layer": name, "albedo_change_srgb": round(p_alb, 4),
                                 "roughness_change": round(p_r, 4), "alpha_p99": round(amax, 4),
                                 "touch_pct": round(100 * float(np.mean(touch)), 3),
                                 "colour": col_l, "colour_below": col_b}})
        return out
    except Exception:  # noqa: BLE001 - a second look must never turn a render into a failure
        return []


# --------------------------------------------------------------------------- where small layers landed

SPOT_LAYER_MAX = 3.0     # percent visible: layers this small get their spots listed in `stats`
SPOT_LAYERS = 4          # layers per stats call
SPOT_MAX = 8             # spots listed per layer (largest first)
SPOT_PIXELS = 60000      # texels above half beyond this: not a few small marks, skip


def layer_spots(alpha, max_spots: int = SPOT_MAX) -> tuple[int, list[dict]]:
    """Connected patches (8-neighbour, no wrap) where ``alpha`` is above half of its peak (and above
    0.05): (number of patches, the largest ones as {x, y, w, h, texels}) in texels, x right, y down."""
    a = np.asarray(alpha, np.float64)
    a = a.reshape(a.shape[:2])
    peak = float(a.max()) if a.size else 0.0
    if peak <= 0.05:
        return 0, []
    on = a > max(0.5 * peak, 0.05)
    ys, xs = np.nonzero(on)
    if len(ys) > SPOT_PIXELS:
        return -1, []
    h, w = on.shape
    seen = np.zeros_like(on)
    spots = []
    for y0, x0 in zip(ys.tolist(), xs.tolist()):
        if seen[y0, x0]:
            continue
        seen[y0, x0] = True
        stack, pts = [(y0, x0)], []
        while stack:
            y, x = stack.pop()
            pts.append((y, x))
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    yy, xx = y + dy, x + dx
                    if 0 <= yy < h and 0 <= xx < w and on[yy, xx] and not seen[yy, xx]:
                        seen[yy, xx] = True
                        stack.append((yy, xx))
        py = [p[0] for p in pts]
        px = [p[1] for p in pts]
        spots.append({"x": int(round(sum(px) / len(px))), "y": int(round(sum(py) / len(py))),
                      "w": max(px) - min(px) + 1, "h": max(py) - min(py) + 1, "texels": len(pts)})
    spots.sort(key=lambda s: (-s["texels"], s["y"], s["x"]))
    return len(spots), spots[:max_spots]


def crop_for(spot: dict, size: int, zoom: int = 2, width: int = 256) -> tuple[int, int, int, int]:
    """(render size, x, y, w) of a `--crop` around a spot at ``zoom`` times the stats size."""
    n = size * zoom
    w = min(width, n)
    x = min(max(spot["x"] * zoom - w // 2, 0), n - w)
    y = min(max(spot["y"] * zoom - w // 2, 0), n - w)
    return n, x, y, w


# ---- colonies(cover=): what was asked and what it got 

COVER_SHORT = 0.85     # got under this share of the asked cover: say it cannot grow that far


def colonies_cover_plan(doc: dict) -> list[dict]:
    """colonies nodes with cover > 0 whose mask is used: node id, source line, params, the mask ref and
    the density ref (None without density)."""
    out = []
    used = set()
    for n in doc.get("nodes", []):
        for v in (n.get("inputs") or {}).values():
            if isinstance(v, str):
                used.add(v)
    for n in doc.get("nodes", []):
        p = n.get("params") or {}
        if n.get("type") != "colonies" or float(p.get("cover", 0.0) or 0.0) <= 0:
            continue
        if f"{n['id']}.mask" not in used:
            continue
        out.append({"node": n["id"], "line": (n.get("src") or [None])[0], "params": p,
                    "mask": f"{n['id']}.mask", "density": (n.get("inputs") or {}).get("density")})
    return out


def colonies_cover_refs(doc: dict) -> list[str]:
    refs = []
    for c in colonies_cover_plan(doc):
        refs += [c["mask"]] + ([c["density"]] if c["density"] else [])
    return refs


def colonies_cover_notes(doc: dict, vals: dict) -> list[str]:
    """Per colonies(cover=) node: the share asked for (cover x the density's mean, the tile without
    density) and the share its mask got. Shown with a density (where cover reads as a share of the
    tile, which it is not) or when it falls short (the colonies cannot grow that far)."""
    notes = []
    for c in colonies_cover_plan(doc):
        if c["mask"] not in vals or (c["density"] and c["density"] not in vals):
            continue
        p = c["params"]
        cover = float(p["cover"])
        got = float(np.clip(np.asarray(vals[c["mask"]], np.float64), 0, 1).mean())
        dmean = float(np.clip(np.asarray(vals[c["density"]], np.float64), 0, 1).mean()) if c["density"] else 1.0
        asked = cover * dmean
        short = asked > 0 and got < COVER_SHORT * asked
        if not c["density"] and not short:
            continue
        where = f"colonies (line {c['line']})" if c["line"] else "colonies"
        if c["density"]:
            t = (f"{where}: cover={cover:g} is a share of the density's mean ({dmean:.2f}), so it asks for "
                 f"{100 * asked:.0f}% of the tile; it got {100 * got:.0f}%")
        else:
            t = f"{where}: cover={cover:g} asks for {100 * asked:.0f}% of the tile; it got {100 * got:.0f}%"
        if short:
            amt = float(p.get("amount", 0.35))
            fixes = []
            if amt < cover / 2:
                fixes.append(f"amount={min(1.0, round(cover / 2 + 0.05, 2)):g} (at least half the cover)")
            fixes.append("a larger size")
            if c["density"] and float(p.get("follow", 0.5)) > 0.5:
                fixes.append("a lower follow")
            t += (", the most the colonies reach here: they cannot grow that far; try "
                  + ", ".join(fixes))
        elif c["density"] and dmean < 0.999:
            t += (f"; cover=1 would ask for {100 * dmean:.0f}%: for more of the tile raise the density "
                  f"(levels) rather than cover")
        notes.append(t)
    return notes


# ---- thin stamps: the layer's cover depends on the render size 

THIN_STAMP_SHAPES = ("line", "leaf", "tuft")


def stamp_width(p: dict) -> float:
    """Width of the widest line/leaf/tuft stamp, a fraction of the tile: 2 x size x scale hi x aspect."""
    scale = p.get("scale", (0.6, 1.0))
    return 2.0 * float(p.get("size", 0.03)) * float(scale[1]) * float(p.get("aspect", 0.15))


def thin_stamp_notes(doc: dict, size: int) -> list[str]:
    """A readout note per scatter(shape="line"/"leaf"/"tuft") under a layer mask whose stamps are under two
    texels wide at ``size``: scatter widens them to two texels and dims them (reference/scatter.py
    MIN_HALF), so after a threshold or smoothstep the layer covers less at a larger export size (needles 56 % at 256 px, 50 % at 512, 35 % at 1024 in the eval recipe)."""
    nodes = _nodes(doc)
    by_node: dict[str, list[str]] = {}
    for L in doc.get("nodes", []):
        if L.get("type") != "layer":
            continue
        ins = L.get("inputs") or {}
        name = (L.get("params") or {}).get("name")
        for key in ("mask",):
            if not ins.get(key):
                continue
            for n in upstream(doc, ins[key]):
                p = n.get("params") or {}
                if n["type"] == "scatter" and p.get("shape") in THIN_STAMP_SHAPES and \
                        "stamp" not in (n.get("inputs") or {}) and stamp_width(p) * size < 2.0:
                    by_node.setdefault(n["id"], [])
                    if name not in by_node[n["id"]]:
                        by_node[n["id"]].append(name)
    tile = tile_size_of(doc)
    out = []
    for nid, layers in by_node.items():
        n = nodes[nid]
        p = n.get("params") or {}
        w = stamp_width(p)
        line = (n.get("src") or [None])[0]
        real = f", {w * tile * 1000:.2g} mm" if tile else ""
        full = _size_for(w, 2.0)
        out.append(
            f"scatter(shape=\"{p.get('shape')}\")" + (f" (line {line})" if line else "") +
            f": its stamps are {w * size:.2f} texels wide at {size} px (2 x size x aspect{real}); under two "
            f"texels they are drawn two texels wide and fainter, so "
            + ", ".join(f"'{x}'" for x in layers)
            + f" can cover a different share at another size (less at a larger one): check with `patina "
            f"stats FILE --size {max(2048, size * 2)}`" + (f" (drawn at their true width from {full} px up)"
                                                          if full else ""))
    return out
