"""``patina look``: what an agent sees and hears of the page of ``patina gui``, with one short command.

It finds the page that is open for the recipe and asks it for a picture of exactly what is in the file now, drawn from the maps the page has
already, in the light the person has set; and for what the person changed and wrote since the last look. Without a page it makes the same
picture itself. The words of the person come in lines of their own; everything that comes out of a recipe is put on one line first.
"""

from __future__ import annotations

import contextlib
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

from patina.gui import history, pages
from patina.gui import models as MO
from patina.gui import session as SE
from patina.gui.picture import PANELS
from patina.gui.talk import one_line

LIGHTS = {"front": (0.0, 0.0), "low": (-0.64, -0.64), "left": (-0.88, 0.0), "right": (0.88, 0.0), "top": (0.0, -0.88), "bottom": (0.0, 0.88)}
WAIT = 100                              # seconds `--wait` waits when it is not told: less than the two minutes many agents allow a command
QUESTION = 900                          # seconds for one answer: a large recipe on the processor


@dataclass
class Answer:
    said: dict
    png: bytes = b""
    page: bool = False                  # it comes from an open page
    remarks: list[str] = field(default_factory=list)


class CannotLook(Exception):
    pass


def _find(file: Path | None, anywhere: bool = False) -> tuple[pages.Page | None, Path | None, list[str]]:
    """(the page to ask, the recipe, what to say when there is none). Without a file it is the page of this folder; anywhere: or any other."""
    found, silent = pages.running()
    same = lambda a, b: os.path.normcase(os.path.realpath(a)) == os.path.normcase(os.path.realpath(b))  # noqa: E731
    hits, other = [], None
    for p in found:
        try:
            d, _ = p.ask("/api/which", {}, 10)
        except OSError:
            continue
        shown = Path(d["file"]) if d.get("file") else None
        if file is None:
            here, root = Path.cwd(), Path(d["root"])
            if shown is not None and (here.is_relative_to(root) or root.is_relative_to(here)):
                hits.append((2, d["watching"] > 0, d["seen"], p, shown))
            elif shown is not None and anywhere:
                hits.append((1, d["watching"] > 0, d["seen"], p, shown))
            elif shown is not None:
                other = shown
        elif shown is not None and same(shown, file):
            hits.append((2, d["watching"] > 0, d["seen"], p, shown))
        elif d["follow"] and file.is_relative_to(Path(d["root"])):
            hits.append((1, d["watching"] > 0, d["seen"], p, file))
        elif shown is not None:
            other = shown
    if hits:
        best = max(hits, key=lambda h: h[:3])
        return best[3], best[4], []
    if silent:
        return None, file, ["frozen", "A page is open on this computer, but this shell cannot reach it: it runs in a sandbox, or the page has ended a moment ago. "
                                      "Run the command outside the sandbox to see what the person sees and wrote. This picture was made without the page."]
    if other is not None and file is not None:
        return None, file, [f"The page that is open shows another recipe ({one_line(other)}), so Patina made this picture by itself."]
    if other is not None and newest(Path.cwd()) is None:
        raise CannotLook(f"which recipe? There is no recipe in this folder; the page that is open shows {one_line(other, 400)}")
    return None, file, []


def newest(folder: Path) -> Path | None:
    ours = lambda p: MO.has_model(p) if MO.is_model(p) else p.suffix == ".pat" and not p.name.endswith(".measured.pat")  # noqa: E731
    files = [p for p in folder.glob("*.*") if ours(p)] or [p for p in folder.glob("*/*.*") if ours(p)]
    return max(files, key=lambda p: p.stat().st_mtime_ns, default=None)


def look(file: str | Path | None = None, size: int = 1024, anywhere: bool = False, lock=None, **want) -> Answer:
    """want: about, only, at, zoom, light, before, show, wait: see ``patina look --help``. lock: held while Patina itself renders here."""
    path = Path(os.path.abspath(file)) if file else None
    if path is not None and not path.is_file():
        raise CannotLook(f"no such file: {path}")
    if path is not None and path.suffix not in (".pat", ".asset"):
        raise CannotLook(f"{path} is not a recipe (.pat or .asset)")
    want = {k: v for k, v in want.items() if v not in (None, "", [], False)}
    page, path, remarks = _find(path, anywhere)
    for _ in range(2 if page else 0):
        try:
            said, png = page.ask("/api/look", want | {"file": str(path)}, QUESTION + float(want.get("wait") or 0))
        except OSError:                                         # it ended while it was asked
            remarks = ["The page ended while it was asked, so Patina made this picture by itself."]
            break
        if said.get("elsewhere"):
            remarks = [f"{said['error']} So Patina made this picture by itself."]
            break
        if said.get("error"):
            raise CannotLook(said["error"])
        return Answer(said, png, True, remarks)
    frozen = remarks[:1] == ["frozen"]
    path = path or newest(Path.cwd())
    if path is None:
        raise CannotLook("which recipe? No page is open for this folder, and there is no recipe in it")
    if want.pop("wait", None):
        remarks.append("There is nobody to wait for: no page is open.")
    try:
        with lock or contextlib.nullcontext():
            s = SE.Session(path.parent, path, None, size, False, alone=True, frozen=frozen)
            job = s.look(want | {"file": str(path)})
        s.agent_has(job)
    except SE.Refused as e:
        raise CannotLook(str(e)) from None
    return Answer(job.said, job.png, False, remarks[1:] if frozen else remarks or ["No page is open for this recipe, so Patina made the picture by itself."])


def save(a: Answer, out: str | Path | None = None) -> Path | None:
    if not a.png:
        return None
    if out:
        p = Path(os.path.abspath(out))
        p.parent.mkdir(parents=True, exist_ok=True)
    else:
        p = history.folder(Path(a.said["file"])) / ("compare.png" if a.said.get("difference") else "look.png")
    tmp = p.with_name(f".{p.name}.{os.getpid()}.tmp")
    tmp.write_bytes(a.png)
    os.replace(tmp, p)
    return p


# --------------------------------------------------------------------------- in words


def _ago(t: float) -> str:
    s = max(time.time() - t, 0)
    return "just now" if s < 5 else f"{s:.0f} s ago" if s < 100 else f"{s / 60:.0f} min ago" if s < 6000 else f"{s / 3600:.0f} h ago"


def _light(p) -> str:
    x, y = p
    if (x * x + y * y) ** 0.5 < 0.15:
        return "light straight from the front"
    side = " ".join(w for w in ("upper" if y < -0.25 else "lower" if y > 0.25 else "", "left" if x < -0.25 else "right" if x > 0.25 else "") if w) or "front"
    return f"{'low ' if (x * x + y * y) ** 0.5 > 0.8 else ''}light from the {side}"


def view_words(v: dict, compares: dict | None = None) -> str:
    if v["shape"] == "model":
        a, side = v["turn"][0], ("the front", "the front right", "the right", "behind right", "behind", "behind left", "the left", "the front left")
        return (("the bare shape" if v["map"] == "clay" else "the model") + f" from {side[round(a / 45) % 8]}" + (", from above" if v["turn"][1] > 35 else "")
                + (f", close up around {', '.join(f'{x:.2f}' for x in v['at'])}" if v["at"] else "") + (f", {v['zoom']:.1f} times as large" if v["zoom"] > 1.2 else "")
                + (f", beside version {compares.get('version')}" if compares else ""))
    x, y = v["at"]
    name = {"lit": "", "colour": "colour only, ", "metal": "the metal map, ", "shading": "the shading in hollows, "}.get(v["map"], f"the {v['map']} map, ")
    if v["shape"] != "flat":
        where = "the ball" if v["shape"] == "ball" else f"the floor view, around {x:.2f},{y:.2f}"
    elif v["whole"]:
        where = "the whole tile"
    else:
        w, h = v["canvas"][0] / v["scale"], v["canvas"][1] / v["scale"]
        where = f"the place around {x:.2f},{y:.2f}, {w:.2f} x {h:.2f} of the tile" if w < 1 else f"the tile {w:.1f} times side by side"
    out = f"{name}{where}, {_light(v['light'])}"
    if abs(v["bright"]) > 0.05:
        out += f", picture made {'brighter' if v['bright'] > 0 else 'darker'}"
    if compares:
        out += ", beside the original" if compares["kind"] == "original" else f", beside version {compares.get('version')}"
    return out


def words(a: Answer, out: Path | None) -> str:
    s, L = a.said, []
    name = one_line(Path(s["file"]).name)
    try:
        same = SE.mark(Path(s["file"]).read_bytes().decode("utf-8")) == s["mark"]
    except (OSError, UnicodeDecodeError):
        same = False
    about = f' "{one_line(s["about"], 80)}"' if s.get("about") else ""
    if s["problems"]:
        still = f" The page still shows version {s['shown']}." if a.page and s.get("shown") else ""
        L.append(f"{name} has a mistake, so there is no new picture.{still}")
        for p in s["problems"][:8]:
            L.append(f"  {f'line {p["line"]}: ' if p.get('line') else ''}{one_line(p['text'], 300)}{f' | {one_line(p["hint"], 300)}' if p.get('hint') else ''}")
    else:
        f = s["frame"]
        what = f"{f['triangles']:,} triangles, {' x '.join(f'{x:.2f}' for x in f['size_m'])} m" if f.get("kind") == "model" else f"{f['size']} x {f['size']}"
        L.append(f"{name}, version {s['version']}{about}: finished, {what}, " + ("exactly what is in the file now." if same else
                 "but the file has been changed again since: look once more."))
        if f["layers"]:
            L.append("Layers, how much each covers / shows on top: " + "; ".join(f"{one_line(x['name'], 40)} {x['covers']:.0f} % / {x['top']:.0f} %" for x in f["layers"]))
        hints = s.get("hints") or []
        L.append("Patina noticed:" if hints else "Patina has nothing to warn about.")
        L += [f"  {f'line {h["line"]}: ' if h.get('line') else ''}{one_line(h['text'], 260)}{f' | {one_line(h["hint"], 200)}' if h.get('hint') else ''}" for h in hints[:8]]
    if s.get("difference"):
        d = s["difference"]
        L.append(f"Against version {d['version']}: {d['share']} % of the picture is different{f', most around {d["most"][0]:.2f},{d["most"][1]:.2f}' if d.get('most') else ''}. "
                 f"In the recipe: {one_line('; '.join(d['changes']) or 'nothing', 400)}")
    elif s.get("changed"):
        L.append(f"Changed since your last look ({_ago(s['looked']['time'])}), by anybody: {one_line('; '.join(s['changed'][:12]), 500)}")
    # ------------------------------------------------------------- the person
    if a.page and s.get("view") and s["watching"]:
        L.append(f"THE PERSON sees now: {view_words(s['view'], s.get('compares'))}.")
    elif a.page and not s["watching"]:
        L.append("The page runs, but no browser has it open at the moment.")
    if s.get("trying"):
        L.append(f"THE PERSON is trying out just now (not in the file yet): {one_line('; '.join(s['trying']))}")
    news = [f"{m['label']} {m['was']} -> {m['now']}" for m in s["mine"].values()] + s["deeds"]
    if news:
        L.append(f"THE PERSON CHANGED on the page: {one_line('; '.join(news), 600)}. It is in the file: read it again before you write, and keep this.")
    for u in s["undone"]:
        L.append(f"Still put back in the file: {one_line(u['label'], 80)} is {one_line(u['was'], 40)}, the person wanted {one_line(u['now'], 40)}." if u.get("told") else
                 f"CAREFUL, somebody put back in the file what THE PERSON had set: {one_line(u['label'], 80)} is {one_line(u['was'], 40)} again, the person wanted {one_line(u['now'], 40)}. "
                 "Set it again, unless you were asked for this.")
    for n in s["notes"]:
        where = f", pointing at {','.join(f'{x:.2f}' for x in n['at'])}{'' if not n.get('there') else ' (a hole)' if n['there'] == ['a hole'] else f' (on top there: {one_line(", ".join(n["there"]), 120)})'}" if n.get("at") else ""
        L.append(f"THE PERSON WROTE, note {n['id']}, {_ago(n['time'])}, version {n['version']}{where}:")
        L += [f"  > {one_line(x, 2000)}" for x in n["text"].split("\n")]
    if a.page and not (news or s["notes"] or s["undone"]):
        L.append("The person has changed and written nothing since your last look." if s.get("looked") else "The person has changed and written nothing on the page yet.")
    if "turned" in s:
        L.append({"yes": "The page turned there and shows your words.", "words": "Your words are on the page.",
                  "later": "Nobody has the page open: your words stand there when it is opened next.", "offered": "The person was just moving the picture: the page shows your words and a button that turns it there.",
                  "no": "Your words are on the page; the browser has not answered yet."}[s["turned"]])
    L += a.remarks
    if out is not None:
        what = s.get("panels")
        L.append(f"LOOK at {out} ({s['wide'][0]} x {s['wide'][1]}): " + (" | ".join(what) if what else "left before, middle now, right what is different."))
    return "\n".join(L).replace("\u2192", "->")


def of_model(file: str | None) -> bool:
    """Is it about a model? Without a file: the one the open page shows, or the newest here."""
    try:
        return MO.is_model(Path(file) if file else _find(None)[1] or newest(Path.cwd()))
    except CannotLook:
        return False


def check_only(names: list[str], model: bool = False) -> list[str]:
    from patina.lang.sig import suggest

    have = MO.PANELS if model else PANELS
    for n in names:
        if n not in have:
            near = suggest(n, list(have))
            raise CannotLook(f"there is no picture '{n}'{f', did you mean {near[0]}?' if near else ''} {'For a model there' if model else 'There'} are: {', '.join(have)}")
    return names


def read_light(text: str | None):
    if text is None:
        return None
    if text in LIGHTS:
        return LIGHTS[text]
    try:
        x, y = (float(v) for v in text.split(","))
    except ValueError:
        raise CannotLook(f"light '{text}': one of {', '.join(LIGHTS)}, or two numbers from -1 to 1, e.g. -0.6,-0.4 (0,0 is straight from the front)") from None
    k = max((x * x + y * y) ** 0.5 / 0.93, 1.0)
    return x / k, y / k

