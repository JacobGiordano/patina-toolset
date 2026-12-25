"""The pages of wiki/ as GitHub's wiki wants them.

    python scripts/wiki_export.py                 # only checks every link and picture
    python scripts/wiki_export.py OUT_FOLDER      # and writes the pages, ready to commit in a clone of <repository>.wiki.git

In the repository the pages link to each other as ``Page.md`` and to other files as ``../docs/x.md``, so that they work there too. In the wiki a page is
linked without its ending, and everything outside wiki/ by its address in the repository.
"""

from __future__ import annotations

import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WIKI = ROOT / "wiki"
BLOB, RAW = "https://github.com/Kim2091/patina-toolset/blob/main/", "https://raw.githubusercontent.com/Kim2091/patina-toolset/main/"
LINK = re.compile(r"(!?)\[([^\]]*)\]\(([^)\s]+)\)")


def anchors(text: str) -> set[str]:
    heads = re.findall(r"^#+ +(.+?) *$", re.sub(r"^```.*?^```", "", text, flags=re.M | re.S), re.M)
    return {re.sub(r"[^\w\- ]", "", h.lower()).replace(" ", "-") for h in heads}


def convert(page: Path) -> tuple[str, list[str]]:
    wrong = []

    def one(m: re.Match) -> str:
        picture, words, target = m.groups()
        if re.match(r"https?://|mailto:", target):
            return m.group(0)
        path, _, spot = target.partition("#")
        file = (page.parent / path).resolve() if path else page
        if not file.exists() or not file.is_relative_to(ROOT):
            wrong.append(f"{page.name}: {target} is not there")
        elif spot and file.suffix == ".md" and spot not in anchors(file.read_text(encoding="utf-8")):
            wrong.append(f"{page.name}: {target}: no such heading")
        elif not file.is_relative_to(WIKI):
            target = (RAW if picture else BLOB) + file.relative_to(ROOT).as_posix() + ("#" + spot if spot else "")
        elif file.suffix == ".md" and path:
            target = file.stem + ("#" + spot if spot else "")
        return f"{picture}[{words}]({target})"

    parts = re.split(r"(^```.*?^```)", page.read_text(encoding="utf-8"), flags=re.M | re.S)      # code stays as it is
    return "".join(p if i % 2 else LINK.sub(one, p) for i, p in enumerate(parts)), wrong


def main() -> int:
    pages = sorted(WIKI.glob("*.md"))
    done = {p.name: convert(p) for p in pages}
    wrong = [w for _, ws in done.values() for w in ws]
    listed = (WIKI / "_Sidebar.md").read_text(encoding="utf-8")
    wrong += [f"_Sidebar.md: {p.name} is missing" for p in pages if not p.name.startswith("_") and f"({p.name})" not in listed]
    used = "".join(p.read_text(encoding="utf-8") for p in pages)
    wrong += [f"images/{f.name} is not used" for f in sorted((WIKI / "images").iterdir()) if f"images/{f.name}" not in used]
    print("\n".join(wrong) or f"{len(pages)} pages, every link and picture is there")
    if wrong:
        return 1
    if len(sys.argv) > 1:
        out = Path(sys.argv[1])
        out.mkdir(parents=True, exist_ok=True)
        for name, (text, _) in done.items():
            (out / name).write_text(text, encoding="utf-8")
        shutil.copytree(WIKI / "images", out / "images", dirs_exist_ok=True)
        print(f"written to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
