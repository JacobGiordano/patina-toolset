"""Every version of a recipe that was shown, so that nothing tried is lost.

They lie beside the recipe in ``.patina/<recipe>/``: ``history.jsonl``, one line per version with its text, and small pictures. No ``.pat``
files, so that no tool takes an old version for a recipe of the project. The folder keeps itself out of git; it can be deleted at any time.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

KEEP = 300                  # versions per recipe; the oldest go first
SAME = 20.0                 # seconds in which turning the same value again belongs to the same version


def place(recipe: Path) -> Path:
    """One folder per file: thing.pat and thing.asset may lie side by side."""
    return recipe.parent / ".patina" / (recipe.stem if recipe.suffix == ".pat" else recipe.name)


def folder(recipe: Path) -> Path:
    """Where everything about a recipe lies, made when it is not there yet."""
    d = place(recipe)
    d.mkdir(parents=True, exist_ok=True)
    ignore = d.parent / ".gitignore"
    if not ignore.exists():
        ignore.write_text("*\n", encoding="utf-8")
    return d


class History:
    def __init__(self, recipe: Path, frozen: bool = False):
        """frozen: only read, because a page that cannot be reached from here may be writing it."""
        self.recipe, self.dir = recipe, place(recipe)
        self.file, self.versions = self.dir / "history.jsonl", []
        self.writable, self.frozen = True, frozen
        try:
            for ln in self.file.read_text(encoding="utf-8").splitlines():
                try:
                    v = json.loads(ln)
                    if isinstance(v, dict) and isinstance(v.get("text"), str) and v["text"].strip() and isinstance(v.get("id"), int):
                        self.versions.append(v)
                except ValueError:                  # a line cut off by a crash
                    continue
        except OSError:
            pass
        self.info = self._info()

    # ------------------------------------------------------------- files

    def _folder(self) -> bool:
        if self.frozen:
            return False
        try:
            folder(self.recipe)
        except OSError:                             # a read-only folder: the history then lives as long as the page
            self.writable = False
        return self.writable

    def _save(self) -> None:
        if self._folder():
            tmp = self.file.with_suffix(".tmp")
            try:
                tmp.write_text("".join(json.dumps(v, ensure_ascii=False) + "\n" for v in self.versions), encoding="utf-8")
                tmp.replace(self.file)
            except OSError:
                self.writable = False

    def _info(self) -> dict:
        try:
            d = json.loads((self.dir / "info.json").read_text(encoding="utf-8"))
            return d if isinstance(d, dict) else {}
        except (OSError, ValueError):
            return {}

    def remember(self, **kw) -> None:
        """Small things that belong to the recipe: its original picture, the strength of a layer that is switched off."""
        self.info |= kw
        if self._folder():
            try:
                (self.dir / "info.json").write_text(json.dumps(self.info, ensure_ascii=False, indent=1), encoding="utf-8")
            except OSError:
                self.writable = False

    # ------------------------------------------------------------- versions

    def add(self, text: str, who: str, what: list[str], turned: str | None = None) -> int:
        """who: "you" (changed on the page), "file" (changed by the agent or in the editor), "start". Returns the number of the version."""
        now = time.time()
        last = self.versions[-1] if self.versions else None
        if last is not None and last["text"] == text:
            return last["id"]
        if last is not None and turned and last.get("turned") == turned and who == "you" and now - last["time"] < SAME:
            first = last["what"][0].split(" → ")[0] if last["what"] else ""
            last |= {"text": text, "time": now, "what": [f"{first} → {what[0].split(' → ')[-1]}"] if first and what else what}
            (self.dir / f"{last['id']}.jpg").unlink(missing_ok=True)
            self._save()
            return last["id"]
        n = last["id"] + 1 if last else 1
        self.versions.append({"id": n, "time": now, "who": who, "what": what[:6], "text": text} | ({"turned": turned} if turned else {}))
        for old in self.versions[:-KEEP]:
            (self.dir / f"{old['id']}.jpg").unlink(missing_ok=True)
        self.versions = self.versions[-KEEP:]
        self._save()
        return n

    def get(self, n: int) -> dict | None:
        return next((v for v in self.versions if v["id"] == n), None)

    def of(self, text: str) -> int | None:
        """The newest version with this text."""
        return next((v["id"] for v in reversed(self.versions) if v["text"] == text), None)

    def name(self, n: int, about: str) -> None:
        """A few words of the agent about what this version is."""
        v = self.get(n)
        if v is not None and v.get("about") != about:
            v["about"] = about
            self._save()

    def broken(self, n: int) -> None:
        """This version has a mistake, so there will be no picture of it."""
        v = self.get(n)
        if v is not None and not v.get("broken"):
            v["broken"] = True
            self._save()

    def beside(self, n: int, step: int) -> dict | None:
        i = next((i for i, v in enumerate(self.versions) if v["id"] == n), None)
        return None if i is None or not 0 <= i + step < len(self.versions) else self.versions[i + step]

    # ------------------------------------------------------------- pictures

    def picture(self, n: int) -> Path:
        return self.dir / f"{n}.jpg"

    def set_picture(self, n: int, data: bytes) -> None:
        if self._folder():
            try:
                self.picture(n).write_bytes(data)
            except OSError:
                self.writable = False
