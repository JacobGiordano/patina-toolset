"""numpy reference for layout (patina/tex/wgsl/pattern/layout.wgsl): parts at exact places, one laid over the other.

A layout is text, one part per line, numbers in ``units`` per tile (256 = the texels of a 256 texture), (0, 0) the top-left corner,
+y down. ``read`` turns it into parts, ``table`` into rows of four numbers for the shader. Every part is a signed distance (negative
inside) and a cross-section; the parts are laid down in the order of the lines, a later one covers what is under it:

1. d = distance to the part's outline, s = -1..1 across it. cover = clamp(0.5 - d, 0, 1), d in texels: a clean edge one texel wide.
2. its top: h, or what lies under it plus ``up``. flat: the edge is broken over ``e`` units by a third of the part's thickness there.
   round: half a cylinder between what is under it and the top. dome: a cap of a sphere (rivets).
3. height, mask, id, edge, uv and dots go over the old ones by cover (ids and uv: where cover is at least one half).
4. color: the c=#rrggbb of the topmost part that covers more than 2 % of the texel, so no other colour shows along its outline; white without c= and where no part is.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

import numpy as np

F32 = np.float32
KINDS = ("box", "bar", "curve", "poly", "disc", "row")
PROFILES = ("flat", "round", "dome")
KEYS = {"box": "", "bar": "w w2 o", "curve": "w w2 o", "poly": "", "disc": "r", "row": "r n step"}
COMMON = "h up e p c copies dx dy"
MAX_PARTS, MAX_ROWS, MAX_POINTS = 10000, 400000, 4000
SAME = {"line": "bar", "stroke": "bar", "path": "curve", "rect": "box", "circle": "disc", "polygon": "poly"}     # other words for a kind
CURVE_STEPS = 8                     # straight pieces between two points of a curve
HEAD = 4                            # rows of four numbers before a part's own geometry
BOX, SEGMENTS, POLY, DOTS = 0, 1, 2, 3
CAP = 0.93                          # a rivet's head is a cap of a sphere, not half of one
CAP0 = math.sqrt(1 - CAP * CAP)


class LayoutError(ValueError):
    """A line that cannot be read. ``line`` counts from 1; ``hint`` says how to write it."""

    def __init__(self, line: int, message: str, hint: str = ""):
        super().__init__(f"line {line}: {message}")
        self.line, self.message, self.hint = line, message, hint


@dataclass
class Part:
    kind: str
    pts: list                       # [(x, y), ...] in units
    line: int
    cut: bool = False
    opt: dict = field(default_factory=dict)


EXAMPLES = {
    "box": "box 0 0 128 22 h=0.4", "bar": "bar 0 108 128 20 w=12 h=0.4", "curve": "curve 40 0 30 60 28 128 w=8 h=0.4",
    "poly": "poly 10 10 40 10 25 30 h=0.4", "disc": "disc 60 60 r=8 h=0.5", "row": "row 5 5 125 5 step=5 r=1 up=0.15",
}


def _num(word: str, line: int, what: str) -> float:
    try:
        x = float(word)
    except ValueError:
        raise LayoutError(line, f"{what} takes a number, got '{word}'") from None
    if not math.isfinite(x) or abs(x) > 1e5:
        raise LayoutError(line, f"{what} = {word} is out of range")
    return x


def read(text: str) -> list[Part]:
    """The parts of a layout text, copies written out. Raises LayoutError."""
    parts: list[Part] = []
    for n, raw in enumerate(str(text).splitlines(), 1):
        words = re.sub(r"(?<!=)#.*", "", raw).replace(",", " ").split()             # c=#rrggbb is no comment
        if not words:
            continue
        cut = words[0] == "cut"
        words = words[1:] if cut else words
        if words and words[0] in SAME:
            words = [SAME[words[0]], *words[1:]]
        if not words or words[0] not in KINDS:
            got = f"'{words[0]}'" if words else "nothing"
            raise LayoutError(n, f"a line starts with a kind of part ({', '.join(KINDS)}), got {got}", "e.g. " + EXAMPLES["box"])
        kind = words[0]
        nums, opt = [], {}
        for w in words[1:]:
            if "=" not in w:
                if opt:
                    raise LayoutError(n, f"'{w}' comes after the options", f"first the positions, then the options: {EXAMPLES[kind]}")
                nums.append(_num(w, n, f"{kind}: position {len(nums) + 1}"))
                continue
            k, v = w.split("=", 1)
            allowed = (KEYS[kind] + " " + COMMON).split()
            if k not in allowed:
                raise LayoutError(n, f"{kind} has no option '{k}'", f"options of {kind}: {' '.join(allowed)}")
            if k == "p":
                if v not in PROFILES:
                    raise LayoutError(n, f"p={v} is no cross-section", "p=flat, p=round (half a cylinder) or p=dome (a rivet)")
                opt[k] = v
            elif k == "c":
                if not re.fullmatch(r"#[0-9a-fA-F]{6}", v):
                    raise LayoutError(n, f"c={v} is no colour", "c=#8a5b42")
                opt[k] = int(v[1:], 16)
            else:
                opt[k] = _num(v, n, f"{kind}: {k}")
        want = {"box": (4, 4), "disc": (2, 2), "row": (4, 4), "bar": (4, 2 * MAX_POINTS), "curve": (4, 2 * MAX_POINTS), "poly": (6, 2 * MAX_POINTS)}[kind]
        if len(nums) % 2 or not want[0] <= len(nums) <= want[1]:
            need = f"{want[0]} numbers" if want[0] == want[1] else f"at least {want[0] // 2} points (x y each)"
            raise LayoutError(n, f"{kind} takes {need}, got {len(nums)} numbers", f"e.g. {EXAMPLES[kind]}")
        for k in ("w", "r"):
            if k in KEYS[kind].split() and opt.get(k, 0) <= 0:
                raise LayoutError(n, f"{kind} needs {k}= (its {'width' if k == 'w' else 'radius'}), above 0", f"e.g. {EXAMPLES[kind]}")
        if kind == "row" and ("n" in opt) == ("step" in opt):
            raise LayoutError(n, "row needs either n= (how many) or step= (how far apart)", f"e.g. {EXAMPLES[kind]}")
        if kind == "row" and (opt.get("n", 1) < 1 or opt.get("step", 1) <= 0):
            raise LayoutError(n, "row: n is 1 or more, step above 0", f"e.g. {EXAMPLES[kind]}")
        if "h" in opt and "up" in opt:
            raise LayoutError(n, "give h= (its height above the ground) or up= (how far it stands on what is under it), not both")
        for k in ("h", "up"):
            if k in opt and not -1 <= opt[k] <= 1:
                raise LayoutError(n, f"{k}={opt[k]:g} is outside -1 to 1", "heights are parts of the whole relief: 1 = the highest")
        pts = [(nums[i], nums[i + 1]) for i in range(0, len(nums), 2)]
        count = int(opt.pop("copies", 1))
        dx, dy = opt.pop("dx", 0.0), opt.pop("dy", 0.0)
        if not 1 <= count <= 500 or (count > 1 and dx == dy == 0):
            raise LayoutError(n, "copies= (1 to 500, the first one counted) needs dx= or dy=, the step to the next one",
                              "e.g. box 10 0 12 40 h=0.4 copies=6 dx=8")
        for c in range(count):
            parts.append(Part(kind, [(x + c * dx, y + c * dy) for x, y in pts], n, cut, dict(opt)))
        if len(parts) > MAX_PARTS:
            raise LayoutError(n, f"more than {MAX_PARTS} parts", "a row of rivets is one part: row 5 5 125 5 step=5 r=1")
    if not parts:
        raise LayoutError(1, "the layout has no parts", "e.g. " + EXAMPLES["box"])
    return parts


def _smooth(pts):
    """A curve through the points (centripetal enough for evenly set points: Catmull-Rom), as short straight pieces."""
    if len(pts) < 3:
        return pts
    p = [(2 * pts[0][0] - pts[1][0], 2 * pts[0][1] - pts[1][1]), *pts, (2 * pts[-1][0] - pts[-2][0], 2 * pts[-1][1] - pts[-2][1])]
    out = []
    for i in range(1, len(p) - 2):
        for k in range(CURVE_STEPS):
            t = k / CURVE_STEPS
            out.append(tuple(0.5 * (2 * p[i][a] + (p[i + 1][a] - p[i - 1][a]) * t + (2 * p[i - 1][a] - 5 * p[i][a] + 4 * p[i + 1][a] - p[i + 2][a]) * t * t
                                    + (3 * p[i][a] - p[i - 1][a] - 3 * p[i + 1][a] + p[i + 2][a]) * t ** 3) for a in (0, 1)))
    return out + [pts[-1]]


def _line(pts, off):
    """A line moved sideways by off (to the right of its way), corners mitred: points, and at each end of a piece the slope of the line
    it shares with its neighbour (None = a free end)."""
    seg = []
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        ln = math.hypot(x1 - x0, y1 - y0)
        if ln > 1e-6:
            seg.append((x0, y0, x1, y1, (x1 - x0) / ln, (y1 - y0) / ln))
    if not seg:
        return []
    joint = []                                                       # half the turn at every inner corner, as a tangent
    for a, b in zip(seg, seg[1:]):
        turn = math.atan2(a[4] * b[5] - a[5] * b[4], a[4] * b[4] + a[5] * b[5])
        joint.append(math.tan(max(-1.33, min(1.33, turn / 2))))      # a corner sharper than 27 degrees is cut off
    out = []
    for i, (x0, y0, x1, y1, tx, ty) in enumerate(seg):
        a = joint[i - 1] if i else 0.0
        b = joint[i] if i < len(joint) else 0.0
        nx, ny = -ty, tx                                             # to the right of its way: image rows run down
        out.append((x0 + nx * off + tx * a * off, y0 + ny * off + ty * a * off, x1 + nx * off - tx * b * off, y1 + ny * off - ty * b * off,
                    a if i else None, b if i < len(joint) else None))
    return out


def table(ctx, p) -> np.ndarray:
    """Rows of four numbers: one row (number of parts), then for each part HEAD rows and its geometry."""
    w, h = ctx.size
    s = w / float(p["units"])                                        # texels per unit
    wrap = {"none": (0, 0), "x": (1, 0), "y": (0, 1), "both": (1, 1)}[p["wrap"]]
    edge = float(p["edge"])
    heads, geo, number = [], [], 0
    for part in read(p["parts"]):
        o = part.opt
        flag = 0
        rows, reach = [], 0.0
        x, y = [a for a, _ in part.pts], [b for _, b in part.pts]
        if part.kind == "box":
            kind = BOX
            x0, x1, y0, y1 = min(x), max(x), min(y), max(y)
            rows = [(x0 * s, y0 * s, x1 * s, y1 * s)]
        elif part.kind in ("bar", "curve"):
            kind = SEGMENTS
            line = _line(_smooth(part.pts) if part.kind == "curve" else part.pts, o.get("o", 0.0))
            if not line:
                raise LayoutError(part.line, f"{part.kind}: its points lie on one spot")
            w0 = o["w"]
            w1 = o.get("w2", w0)
            if w1 <= 0:
                raise LayoutError(part.line, f"{part.kind}: w2 (the width at its end) is above 0")
            total = sum(math.hypot(c - a, d - b) for a, b, c, d, _, _ in line)
            run = 0.0
            for a, b, c, d, ja, jb in line:
                ln = math.hypot(c - a, d - b)
                h0, h1 = (0.5 * s * (w0 + (w1 - w0) * t / total) for t in (run, run + ln))
                rows += [(a * s, b * s, c * s, d * s), (h0, h1, run / total, (run + ln) / total), (ja or 0.0, jb or 0.0, float(ja is None), float(jb is None))]
                run += ln
            reach = 0.5 * max(w0, w1) * 4.2
            x, y = [q for r in line for q in (r[0], r[2])], [q for r in line for q in (r[1], r[3])]
        elif part.kind == "poly":
            kind = POLY
            rows = [(a * s, b * s, c * s, d * s) for (a, b), (c, d) in zip(part.pts, part.pts[1:] + part.pts[:1])]
        else:
            kind, flag = DOTS, 1
            (ax, ay), (bx, by) = part.pts[0], part.pts[-1]
            ln = math.hypot(bx - ax, by - ay)
            n = 1 if part.kind == "disc" else int(o["n"]) if "n" in o else int(math.floor(ln / o["step"] + 1e-4)) + 1
            if "step" in o and ln > 0:                               # exact steps from the first one; n= spreads them over the line
                bx, by = ax + (bx - ax) / ln * o["step"] * (n - 1), ay + (by - ay) / ln * o["step"] * (n - 1)
            if part.kind == "disc":
                flag = 0
            rows = [(ax * s, ay * s, bx * s, by * s), (float(n), o["r"] * s, 0.0, 0.0)]
            reach = o["r"]
        up = "up" in o or (part.kind == "row" and "h" not in o)
        level = o.get("up", 0.12) if up else o.get("h", 0.0 if part.cut else 0.5)
        prof = PROFILES.index(o.get("p", "dome" if part.kind == "row" else "flat"))
        pieces = int(rows[1][0]) if kind == DOTS else 1
        box = ((min(x) - reach) * s - 1, (min(y) - reach) * s - 1, (max(x) + reach) * s + 1, (max(y) + reach) * s + 1)
        for ky in range(-wrap[1], wrap[1] + 1):
            for kx in range(-wrap[0], wrap[0] + 1):
                ox, oy = kx * w, ky * h
                if box[2] + ox < 0 or box[0] + ox > w or box[3] + oy < 0 or box[1] + oy > h:
                    continue
                heads.append([(kind, len(geo), len(rows), number), (level, float(up), max(o.get("e", edge), 0.0) * s, prof),
                              (-1.0 if part.cut else float(o.get("c", 0xffffff)), float(flag), ox, oy), (box[0] + ox, box[1] + oy, box[2] + ox, box[3] + oy)])
        geo += rows
        number += pieces
    first = 1 + HEAD * len(heads)
    if first + len(geo) > MAX_ROWS:
        raise LayoutError(1, f"too much for one layout ({first + len(geo)} rows, {MAX_ROWS} fit)", "split it over two layouts")
    for q in heads:
        q[0] = (q[0][0], q[0][1] + first, q[0][2], q[0][3])
    return np.asarray([(len(heads), 0, 0, 0)] + [r for q in heads for r in q] + geo, F32)


def _part(t, a, n, kind, X, Y):
    """Distance (texels, negative inside), across -1..1, along 0..1, across 0..1, and which piece."""
    zero = np.zeros_like(X)
    if kind == BOX:
        x0, y0, x1, y1 = t[a]
        dx, dy = np.maximum(x0 - X, X - x1), np.maximum(y0 - Y, Y - y1)
        u, v = (X - x0) / max(x1 - x0, F32(1e-3)), (Y - y0) / max(y1 - y0, F32(1e-3))
        lying = (x1 - x0) >= (y1 - y0)                               # along = the longer side
        along, across = (u, v) if lying else (v, u)
        return np.maximum(dx, dy), across * 2 - 1, along, across, zero
    if kind == SEGMENTS:
        best, sa, al, ac = np.full_like(X, 1e9), zero.copy(), zero.copy(), zero.copy()
        for k in range(0, n, 3):
            ax, ay, bx, by = t[a + k]
            h0, h1, t0, t1 = t[a + k + 1]
            j0, j1, free0, free1 = t[a + k + 2]
            ln = max(np.sqrt((bx - ax) ** 2 + (by - ay) ** 2), F32(1e-6))
            tx, ty = (bx - ax) / ln, (by - ay) / ln
            u = (X - ax) * tx + (Y - ay) * ty
            v = -(X - ax) * ty + (Y - ay) * tx
            f = np.clip(u / ln, 0, 1).astype(F32)
            half = h0 + (h1 - h0) * f
            d = np.abs(v) - half
            mine = np.ones(X.shape, bool)                            # an inner corner is no edge: the two pieces share its mitre line
            if free0:
                d = np.maximum(d, -u)
            else:
                mine &= u >= v * j0
            if free1:
                d = np.maximum(d, u - ln)
            else:
                mine &= u <= ln - v * j1
            hit = mine & (d < best)
            best = np.where(hit, d, best)
            sa = np.where(hit, v / half, sa)
            al = np.where(hit, t0 + (t1 - t0) * f, al)
            ac = np.where(hit, 0.5 + 0.5 * v / half, ac)
        return best, sa, al, ac, zero
    if kind == POLY:
        best, inside = np.full_like(X, 1e18), np.zeros(X.shape, bool)
        lo, hi = t[a:a + n, :2].min(0), t[a:a + n, :2].max(0)
        for k in range(n):
            ax, ay, bx, by = t[a + k]
            ex, ey, wx, wy = bx - ax, by - ay, X - ax, Y - ay
            f = np.clip((wx * ex + wy * ey) / max(ex * ex + ey * ey, F32(1e-9)), 0, 1).astype(F32)
            qx, qy = wx - ex * f, wy - ey * f
            best = np.minimum(best, qx * qx + qy * qy)
            c = (Y >= ay) != (Y >= by)
            inside ^= c & ((ex * wy - ey * wx > 0) == (by > ay))
        d = np.sqrt(best) * np.where(inside, F32(-1), F32(1))
        u, v = (X - lo[0]) / max(hi[0] - lo[0], F32(1e-3)), (Y - lo[1]) / max(hi[1] - lo[1], F32(1e-3))
        return d, v * 2 - 1, u, v, zero
    ax, ay, bx, by = t[a]
    count, r = t[a + 1][:2]
    ex, ey = bx - ax, by - ay
    f = np.clip(((X - ax) * ex + (Y - ay) * ey) / max(ex * ex + ey * ey, F32(1e-9)), 0, 1).astype(F32)
    k = np.floor(f * (count - 1) + F32(0.5))
    f = k / max(count - 1, F32(1))
    qx, qy = X - (ax + ex * f), Y - (ay + ey * f)
    q = np.sqrt(qx * qx + qy * qy)
    return q - r, q / r, 0.5 + 0.5 * qx / r, 0.5 + 0.5 * qy / r, k


def layout(ctx, inputs, p):
    w, h = ctx.size
    t = table(ctx, p)
    Y, X = np.mgrid[0:h, 0:w].astype(F32) + F32(0.5)
    H, M, E, D = (np.zeros((h, w), F32) for _ in range(4))
    ID, UV, C = np.zeros((h, w), np.uint32), np.zeros((h, w, 2), F32), np.ones((h, w, 3), F32)
    rim = max(F32(p["rim"]), F32(1.0))                               # Length: arrives in texels
    for i in range(int(t[0, 0])):
        a = 1 + HEAD * i
        (kind, first, n, number), (level, up, bevel, prof), (cut, dots, ox, oy), bb = t[a], t[a + 1], t[a + 2], t[a + 3]
        x0, y0, x1, y1 = max(int(bb[0]) - 1, 0), max(int(bb[1]) - 1, 0), min(int(bb[2]) + 2, w), min(int(bb[3]) + 2, h)
        if x0 >= x1 or y0 >= y1:
            continue
        s = np.s_[y0:y1, x0:x1]
        cut, paint = cut < 0, np.array([int(cut) >> 16 & 255, int(cut) >> 8 & 255, int(cut) & 255] if cut >= 0 else [255] * 3, F32) / 255
        paint = np.where(paint <= 0.04045, paint / F32(12.92), ((paint + F32(0.055)) / F32(1.055)) ** F32(2.4))
        d, sa, al, ac, k = _part(t, int(first), int(n), int(kind), X[s] - ox, Y[s] - oy)
        c = np.clip(F32(0.5) - d, 0, 1).astype(F32)
        below = H[s]
        top = below + level if up else np.full_like(below, level)
        if prof == 0:
            if bevel > 0:
                b = np.clip(1 + d / bevel, 0, 1)
                top = top - (top - below) * b * b / 3
        else:
            q = np.clip(np.abs(sa), 0, 1)
            if prof == 1:
                f = np.sqrt(np.maximum(1 - q * q, 0))
            else:
                f = (np.sqrt(np.maximum(1 - (F32(CAP) * q) ** 2, 0)) - F32(CAP0)) / F32(1 - CAP0)
            top = below + (top - below) * f
        H[s] = below + (np.clip(top, 0, 1) - below) * c
        M[s] = M[s] * (1 - c) if cut else M[s] + (1 - M[s]) * c
        e = np.clip(1 + d / rim, 0, 1)
        E[s] = E[s] + (e - E[s]) * c
        D[s] = D[s] + (dots - D[s]) * c
        C[s] = np.where(c[..., None] > 0.02, paint, C[s])
        hit = c >= F32(0.4995)                                       # an outline through the middle of a texel: the part has it
        ID[s] = np.where(hit, np.uint32(0) if cut else (1 + number + k).astype(np.uint32), ID[s])
        UV[s] = np.where(hit[..., None], np.clip(np.stack([al, ac], -1), 0, 1), UV[s])
    out = {"height": H, "mask": M, "edge": E * M, "dots": D, "uv": UV, "color": np.concatenate([C, np.ones((h, w, 1), F32)], -1)}
    return {**{k: v.astype(F32) for k, v in out.items()}, "id": ID}
