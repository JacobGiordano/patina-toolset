"""What the person at the page and the agent have to tell each other about one recipe.

- notes      what the person wrote (with the spot they pointed at) and what the agent answered
- mine       the values the person changed since the agent last looked, so that the agent does not write over them by mistake
- looked     when the agent last looked, and at which text

It is kept in Patina's cache folder, not beside the recipe: a folder somebody downloads could bring a file with it that puts words into the
person's mouth. Only the page writes here, and only with its key.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from pathlib import Path

from patina.gui import pages

KEEP = 60                       # notes per recipe
LONG = 2000                     # characters of a note


def one_line(s, most: int = 160) -> str:
    """Text out of a recipe or a file name, before it is printed: on one line, without control characters, not endless. So nothing that
    stands in a recipe can look like a line of its own, for example like a note of the person."""
    s = re.sub(r"\s+", " ", re.sub(r"[\x00-\x1f\x7f-\x9f\u2028\u2029\u200b-\u200f\u202a-\u202e\u2066-\u2069]+", " ", str(s))).strip()
    return s if len(s) <= most else s[: most - 3] + "..."


def k_now(values: dict[str, tuple], k: str):
    return values[k][1] if k in values else None


class Talk:
    def __init__(self, recipe: Path, frozen: bool = False):
        self.file, self.kept, self.frozen = None, True, frozen
        self.notes: list[dict] = []             # id, who (you | agent), text, time, at, view, version, seen
        self.mine: dict[str, dict] = {}         # id of a value: label, was, now
        self.deeds: list[str] = []              # what else the person did: went back to a version
        self.undone: list[dict] = []            # values of the person that somebody put back in the file
        self.looked: dict | None = None         # time, version, text
        try:
            name = hashlib.sha256(os.path.normcase(os.path.realpath(recipe)).encode("utf-8", "surrogatepass")).hexdigest()[:24]
            self.file = pages.private_folder("gui-talk") / f"{name}.json"
            d = json.loads(self.file.read_text(encoding="utf-8"))
            self.notes, self.mine, self.deeds, self.undone, self.looked = list(d["notes"]), dict(d["mine"]), list(d["deeds"]), list(d["undone"]), d["looked"]
        except (OSError, ValueError, KeyError, TypeError):
            pass

    def save(self) -> None:
        if self.file is None or self.frozen:
            return
        try:
            pages.write_private(self.file, json.dumps({k: getattr(self, k) for k in ("notes", "mine", "deeds", "undone", "looked")}, ensure_ascii=False))
        except OSError:
            self.kept = False

    # ------------------------------------------------------------- notes

    def add(self, who: str, text: str, **more) -> dict:
        text = re.sub(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]", "", str(text).replace("\r\n", "\n")).strip()[:LONG]
        note = {"id": max((n["id"] for n in self.notes), default=0) + 1, "who": who, "text": text, "time": time.time(), "seen": None} | more
        self.notes = [*self.notes, note][-KEEP:]
        self.save()
        return note

    def remove(self, n: int) -> None:
        self.notes = [x for x in self.notes if x["id"] != n]
        self.save()

    def unseen(self) -> list[dict]:
        return [n for n in self.notes if n["who"] == "you" and not n["seen"]]

    # ------------------------------------------------------------- values

    def person_changed(self, before: dict[str, tuple], after: dict[str, tuple], deed: str | None = None) -> None:
        """before, after: {id of a value: (its words, the value)}"""
        for k, (label, v) in after.items():
            old = before.get(k)
            if old is None or old[1] == v:
                continue
            first = self.mine.get(k, {"was": old[1]})["was"]
            self.mine.pop(k, None)
            if first != v:
                self.mine[k] = {"label": label, "was": first, "now": v}
        self.undone = [u for u in self.undone if after.get(u["id"], (0, u["was"]))[1] == u["was"]]
        if deed:
            self.deeds = [*self.deeds, deed][-5:]
        self.save()

    def file_changed(self, before: dict[str, tuple], after: dict[str, tuple]) -> None:
        """Somebody wrote the file. A value that is exactly what it was before the person changed it was most likely put back by mistake."""
        found = False
        for k, m in list(self.mine.items()):
            if k in before and k in after and before[k][1] == m["now"] and after[k][1] == m["was"]:
                self.undone = [u for u in self.undone if u["id"] != k] + [{"id": k, "label": m["label"], "was": m["was"], "now": m["now"]}]
                del self.mine[k]
                found = True
        for u in list(self.undone):                             # and the other way: it is as the person wanted it again
            if k_now(after, u["id"]) == u["now"]:
                self.undone.remove(u)
                found = True
        if found:
            self.save()

    # ------------------------------------------------------------- the agent

    def news(self) -> bool:
        return bool(self.unseen() or self.mine or self.deeds)

    def agent_looked(self, version: int | None, text: str, notes: list[int], mine: dict, deeds: int, undone: list[str] = ()) -> None:
        """The agent has got an answer with all of this in it. What came since stays new."""
        now = time.time()
        for n in self.notes:
            if n["id"] in notes and not n["seen"]:
                n["seen"] = now
        self.mine = {k: v for k, v in self.mine.items() if mine.get(k) != v}
        self.deeds = self.deeds[deeds:]
        self.undone = [u | {"told": True} if u["id"] in undone else u for u in self.undone]
        self.looked = {"time": now, "version": version, "text": text}
        self.save()
