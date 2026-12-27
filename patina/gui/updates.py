"""Is there a newer Patina, and what is new in it? Asks GitHub at most once a day, and never when the person has switched it off."""

from __future__ import annotations

import json
import os
import re
import threading
import time
import urllib.request

import patina
from patina.gui import pages

FROM = "https://api.github.com/repos/Kim2091/patina-toolset/releases?per_page=30"
PAGE = "https://github.com/Kim2091/patina-toolset/releases"
DAY, MOST = 86400, 2 << 20
_one = threading.Lock()


def number(v: object) -> tuple[int, ...] | None:
    m = re.fullmatch(r"v?(\d{1,6})\.(\d{1,6})(?:\.(\d{1,6}))?", str(v).strip())
    return tuple(int(g or 0) for g in m.groups()) if m else None


def _read() -> dict:
    try:
        d = json.loads((pages.cache_root() / "updates.json").read_text(encoding="utf-8"))
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def _write(d: dict) -> None:
    f = pages.cache_root() / "updates.json"
    try:
        f.parent.mkdir(parents=True, exist_ok=True)
        t = f.with_name(f"updates.{os.getpid()}.tmp")
        t.write_text(json.dumps(d), encoding="utf-8")
        t.replace(f)
    except OSError:
        pass


def fetch() -> list[dict]:
    """The published versions. Nothing about the person or this computer is sent."""
    q = urllib.request.Request(FROM, headers={"User-Agent": "patina", "Accept": "application/vnd.github+json"})
    with urllib.request.urlopen(q, timeout=6) as r:
        found = json.loads(r.read(MOST))
    return [{"version": ".".join(map(str, number(x["tag_name"]))), "date": str(x.get("published_at") or "")[:10], "notes": str(x.get("body") or "")[:20000]}
            for x in found if not x.get("draft") and not x.get("prerelease") and number(x.get("tag_name"))]


def _quiet(d: dict) -> bool:
    return bool(d.get("off") or os.environ.get("PATINA_NO_UPDATE_CHECK"))


def news(asked: bool = False) -> dict:
    """What the page shows. ``asked``: the person opened the window, so look even if the daily check is off."""
    with _one:
        d, failed, now = _read(), False, time.time()
        if (asked or not _quiet(d)) and not 0 <= now - float(d.get("checked") or 0) < (600 if asked else DAY):
            try:
                d["releases"], d["checked"] = fetch(), now
                _write(d)
            except (OSError, ValueError, KeyError, TypeError, AttributeError):          # no internet, or GitHub answers something else
                failed = True
    here = number(patina.__version__) or (0,)
    every = sorted((r for r in d.get("releases") or [] if number(r.get("version"))), key=lambda r: number(r["version"]), reverse=True)
    newer = [r["version"] for r in every if number(r["version"]) > here]
    show = bool(newer) and not _quiet(d) and d.get("skip") != newer[0] and now >= float(d.get("later") or 0)
    return {"here": patina.__version__, "newer": newer, "show": show, "daily": not d.get("off"), "releases": every, "failed": failed, "page": PAGE}


def choose(what: str, version: str | None = None) -> None:
    """``later``: say it again tomorrow; ``skip``: not again for this version; ``off`` and ``on``: the daily check itself."""
    with _one:
        d = _read()
        if what == "later":
            d["later"] = time.time() + DAY
        elif what == "skip" and number(version):
            d["skip"] = version
        elif what in ("off", "on"):
            d["off"] = what == "off"
            d.pop("later", None)
        else:
            raise ValueError(what)
        _write(d)
