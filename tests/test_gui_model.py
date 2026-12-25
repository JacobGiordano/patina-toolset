"""Models on the page of `patina gui` and in `patina look`: Patina draws them, the page shows the pictures."""

import io
import json
import shutil
import subprocess
import threading
import time
from pathlib import Path
from urllib.parse import quote

import numpy as np
import pytest
from PIL import Image

from patina.cli import main
from patina.gui import models as MO
from patina.gui import server
from patina.gui import session as SE
from patina.gui import settings as S
from patina.model.view import FRAMES, Drawing, Loaded, Shot, View, distance
from tests.test_gui import Page

WALK = '''# a piece of a walkway
walk = bar_grating(width=0.4, length=0.4)   # lies on the ground
model([walk.at(0, 0, 0.5)])
'''
SEEN = {"shape": "model", "map": "lit", "at": None, "zoom": 1.0, "box": [[-0.3, -0.3, 0.0], [0.3, 0.3, 0.6]], "turn": [25, 60], "canvas": [160, 120], "sun": [-52, 42], "bright": 0}


@pytest.fixture(autouse=True)
def own_cache(tmp_path_factory, monkeypatch):
    monkeypatch.setenv("PATINA_CACHE_DIR", str(tmp_path_factory.mktemp("cache")))


@pytest.fixture
def page(tmp_path):
    f = tmp_path / "walk.asset"
    f.write_text(WALK, encoding="utf-8", newline="\n")
    s = SE.Session(tmp_path, f, None, 512)
    s.start()
    srv = server.Server(s, 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield Page(f, s, srv)
    s.stop(), srv.shutdown(), srv.server_close()


def drawn(page, fid, frames=1, **view):
    c = page.ask("GET", f"/api/drawn/{fid}?frames={frames}&view={quote(json.dumps(SEEN | view))}")
    return c if c[0] != 200 else np.asarray(Image.open(io.BytesIO(c[1])).convert("RGB")).astype(int)


# --------------------------------------------------------------------------- the values


def test_the_settings_of_a_builder():
    g, = S.read(WALK)
    s = {x.id.rpartition("/")[2]: x for x in g.settings}
    assert (g.kind, g.id, g.title, g.note) == ("thing", "thing/walk", "Walk", "lies on the ground")
    assert s["width"].label == "Width (m)" and s["width"].json()["written"] and (s["width"].lo, s["width"].hi) == (0.2, 6), "the whole range"
    assert not s["bent"].json()["written"] and 0 <= s["bent"].value <= 1 and s["seed"].kind == "whole"
    assert S.apply(WALK, {s["width"].id: 0.9}) == WALK.replace("width=0.4", "width=0.9")
    assert "length=0.4, bent=0.9)" in S.apply(WALK, {s["bent"].id: 0.9})


def test_things_in_the_list_itself():
    text = 'wire = 0.5\nmodel([chain_link(width=2, rust=wire), bar_grating(name="walk"), chain_link(width=3)], looks=[("fence_wire", "mine.pat")])\n'
    own, a, b, c = S.read(text)
    assert [g.title for g in (own, a, b, c)] == ["Values", "Chain link 1", "Walk", "Chain link 3"] or own.kind == "own"
    ids = [x.id for g in (a, b, c) for x in g.settings]
    assert len(ids) == len(set(ids)), "each has an address of its own"
    third = next(x for x in c.settings if x.id.endswith("/width"))
    assert S.apply(text, {third.id: 4}) == text.replace("width=3", "width=4")
    assert not any(x.id.endswith("/rust") for x in a.settings), "worked out by the recipe: no slider"


# --------------------------------------------------------------------------- the page


def test_the_page_shows_a_model(page):
    s = page.ready(1)
    f = s["frame"]
    assert s["file"]["model"] and f["kind"] == "model" and f["triangles"] > 100 and f["size_m"][0] == pytest.approx(0.4, abs=0.02) and set(s["profiles"]) == set(MO.PROFILES)
    assert "triangles" in s["status"]["text"]
    assert page.until(lambda s: s["versions"][0]["picture"]), "the small picture for the strip"
    assert page.ask("GET", f"/api/frame/{f['id']}")[0] == 404, "it has no maps for the browser"
    one = drawn(page, f["id"])
    assert one.shape == (120, 160, 3) and one[60, 80].tolist() != one[2, 2].tolist()
    many = drawn(page, f["id"], FRAMES)
    assert np.abs(one - many).mean() > 0.2 and np.abs(drawn(page, f["id"], 5) - many).mean() < 0.01, "it goes on where it was, and never gets worse again"
    assert np.abs(drawn(page, f["id"], 4, turn=[115, 60]) - many).mean() > 1
    assert drawn(page, f["id"], canvas=[80, 60]).shape == (60, 80, 3)
    assert drawn(page, "gone")[0] == 409 and drawn(page, f["id"], map="roughness")[0] == 409 and page.ask("GET", f"/api/drawn/{f['id']}")[0] == 409
    assert page.ask("GET", f"/api/drawn/{f['id']}?frames=1&view=x", headers={})[0] == 403

    wide = "walk/bar_grating/width"
    page.post("change", changes={wide: 0.6}, draft=True)
    s = page.until(lambda s: s["frame"]["draft"])
    assert s["frame"]["size_m"][0] == pytest.approx(0.6, abs=0.02) and page.file.read_text(encoding="utf-8") == WALK
    page.post("change", changes={wide: 0.6})
    s = page.ready(2)
    assert "width=0.6," in page.file.read_text(encoding="utf-8") and s["versions"][-1]["what"] == ["Walk, width (m): 0.4 → 0.6"]
    page.post("compare", **{"with": "version"})
    v = page.until(lambda s: (s["versus"] or {}).get("frame"))["versus"]
    assert v["info"]["size_m"][0] == pytest.approx(0.4, abs=0.02) and np.abs(drawn(page, v["frame"]) - drawn(page, s["frame"]["id"])).mean() > 0.2

    page.file.write_text(WALK.replace("width=0.4", "width=40"), encoding="utf-8")
    s = page.until(lambda s: s["status"]["kind"] == "error")
    assert s["problems"][0]["line"] == 2 and "width" in s["problems"][0]["text"] and s["frame"]["version"] == 2, "the last good picture stays"


def test_a_texture_of_the_model_is_changed(page):
    page.ready(1)
    page.session.follow = False                          # it does not go over to the new texture before the model uses it
    own = page.file.with_name("mine.pat")
    own.write_text('material(albedo="#884422", roughness=0.7, metallic=0.0, height=0.0)\n', encoding="utf-8")
    page.file.write_text(WALK.replace("0.5)])", '0.5)], looks=[("grating_steel", "mine.pat")])'), encoding="utf-8")
    f = page.until(lambda s: s["status"]["kind"] == "ok" and s["frame"] and s["frame"]["version"] == 2)["frame"]
    before = drawn(page, f["id"], FRAMES)
    page.session.follow = True
    own.write_text('material(albedo="#2244ff", roughness=0.7, metallic=0.0, height=0.0)\n', encoding="utf-8")
    g = page.until(lambda s: s["status"]["kind"] == "ok" and s["frame"] and s["frame"]["id"] != f["id"])["frame"]
    assert np.abs(drawn(page, g["id"], FRAMES) - before).mean() > 1
    page.until(lambda s: page.session.seen.get(own) == own.stat().st_mtime_ns)          # the look through the folder has come by
    time.sleep(0.5)
    assert page.session.path == page.file, "the page stays with the model"


def test_a_click_a_note_and_the_export(page, capsys):
    f = page.ready(1)["frame"]
    status, d = page.post("under", view=SEEN, at=[0.01, 0.02])
    assert status == 200 and d["at"] is None and d["open"]
    d = next(h for dx in (0, 0.02, 0.04, 0.06) if (h := page.post("under", view=SEEN, at=[0.5 + dx, 0.4])[1])["at"])          # not through a gap of the grating
    assert d["layers"] == [{"name": "Walk", "group": "thing/walk", "share": 100}] and d["look"] and abs(d["at"][2] - 0.5) < 0.05
    page.post("view", view=SEEN)
    assert page.post("note", text="too rusty", at=d["at"], view=SEEN)[0] == 200
    n, = page.state()["notes"]
    assert n["at"] == d["at"] and n["view"]["turn"] == [25, 60]
    assert main(["look", str(page.file), "-o", str(page.file.with_name("l.png"))]) == 0
    said = capsys.readouterr().out
    assert "too rusty" in said and "(on top there: Walk)" in said and "triangles" in said and "exactly what the person sees now" in said and "note 1, around" in said
    assert Image.open(page.file.with_name("l.png")).size[0] <= 1568
    assert main(["look", str(page.file), "--show", "this bar?", "--at", "0.1,0,0.5", "--only", "close", "-o", str(page.file.with_name("l.png"))]) == 0
    t = page.state()["turn"]["view"]
    assert t["at"] == [0.1, 0, 0.5] and t["zoom"] == pytest.approx(MO.closer(f["lo"], f["hi"])), "the page turns to the same close-up"
    page.post("export", size=512, profile="glb", normal="gl")
    s = page.until(lambda s: s["exported"]["state"] in ("done", "failed"))
    assert s["exported"]["state"] == "done" and list(Path(s["exported"]["folder"]).glob("*.glb")), s["exported"]


# --------------------------------------------------------------------------- without a page


def test_look_without_a_page(tmp_path, capsys, monkeypatch):
    f = tmp_path / "walk.asset"
    f.write_text(WALK, encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    assert main(["look", str(f), "--only", "front,clay", "-o", "a.png"]) == 0
    out = capsys.readouterr().out
    assert "from the front | the shape alone, grey" in out and Image.open("a.png").size[0] <= 1568
    for args, words in ((["--only", "ball"], "For a model there are: page, front, back, close, clay"), (["--at", "0.5,0.5"], "three numbers in metres")):
        assert main(["look", str(f), *args]) == 1
        assert words in capsys.readouterr().err
    f.write_text("walk = bar_grating(width=0.4, rusty=1)\nmodel([walk])\n", encoding="utf-8")
    assert main(["look", str(f)]) == 1
    assert "rust" in capsys.readouterr().out


def test_gui_says_what_it_does_not_show(tmp_path, capsys):
    f = tmp_path / "box.asset"
    f.write_text("mesh([box(1, 1, 1)])\n", encoding="utf-8")
    assert main(["gui", str(f), "--no-browser"]) == 1
    assert "patina sheet" in capsys.readouterr().err


# --------------------------------------------------------------------------- the camera: Patina's, the sums for a click, and the page's own


VIEWS = [dict(turn=[25, 8]), dict(turn=[200, 40], zoom=3.0, at=[0.1, 0.05, 0.5]), dict(turn=[90, -20], canvas=[90, 160])]


@pytest.fixture(scope="module")
def walk():
    m, bad, _ = MO.compiled(WALK, Path("walk.asset"), 256)
    assert not bad
    return m


@pytest.mark.parametrize("more", VIEWS)
def test_a_click_meets_what_is_seen_there(walk, more):
    """Where the picture shows the model, and only there, a click finds something, and what it finds lies under that pixel."""
    v = MO.read_view(SEEN | more)
    (w, h), s = v["canvas"], MO.shot(v)
    view = View.of()
    d, on = Drawing(view, w, h, shadow=64), Loaded(view, walk, 256, plain=True)
    d.aim(on, s)
    d.add(1)
    seen = np.frombuffer(view.device.queue.read_texture({"texture": d.g[0], "mip_level": 0, "origin": (0, 0, 0)}, {"offset": 0, "bytes_per_row": 16 * w, "rows_per_image": h}, (w, h, 1)), np.float32).reshape(h, w, 4)
    d.close(), on.close()
    eye, right, rng = MO.Eye(walk, s, w, h), 0, np.random.default_rng(1)
    for x, y in zip(rng.integers(2, w - 2, 60), rng.integers(2, h - 2, 60)):
        hit = MO.pick(walk, s, w, h, x + 0.5, y + 0.5, near=0)
        right += (hit is not None) == bool(np.abs(seen[y, x, :3]).sum() > 0 and seen[y, x, 3] != 0)
        if hit:
            p = np.array(hit["at"]) - eye.to
            k = h / (2 * np.tan(np.radians(15)) * (eye.far - p @ eye.out))
            assert abs(w / 2 + (p @ eye.x) * k - x - 0.5) < 0.1 and abs(h / 2 - (p @ eye.y) * k - y - 0.5) < 0.1
    assert right >= 54, "but for the pixels at an edge"


@pytest.mark.skipif(not shutil.which("node"), reason="needs node")
@pytest.mark.parametrize("more", VIEWS)
def test_the_page_has_the_same_camera(walk, more):
    v = MO.read_view(SEEN | more)
    (w, h), p = v["canvas"], [0.12, -0.03, 0.5]
    js = (server.WEB / "model.js").read_text(encoding="utf-8") + f'''
    globalThis.document = {{ hidden: false, addEventListener() {{}} }}; globalThis.window = {{ devicePixelRatio: 1 }}; globalThis.ResizeObserver = class {{ observe() {{}} }}; globalThis.requestAnimationFrame = () => 0;
    const m = new ModelViewer({{ getContext: () => ({{}}), clientWidth: {w}, clientHeight: {h} }}, null);
    m.turnTo({json.dumps(v)}); const pad = m.light; if (!m.behind) m.light = pad;
    console.log(JSON.stringify([m.eye().far, m.pixelOf({p}), m.sun, m.view()]));'''
    r = subprocess.run(["node", "--input-type=module"], input=js.encode(), capture_output=True, timeout=60)
    assert r.returncode == 0, r.stderr.decode()
    far, px, sun, view = json.loads(r.stdout)
    s = MO.shot(v)
    eye = MO.Eye(walk, s, w, h)
    d = np.array(p) - eye.to
    k = h / (2 * np.tan(np.radians(15)) * (eye.far - d @ eye.out))
    assert far == pytest.approx(distance(*v["box"], s, w, h)) and px == pytest.approx([w / 2 + (d @ eye.x) * k, h / 2 - (d @ eye.y) * k])
    assert MO.read_view(view) == v and Shot(sun=tuple(sun)).sun[1] == pytest.approx(42)
