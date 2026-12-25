"""The website: every page is in the nav of mkdocs.yml, and every link and picture is there (without needing MkDocs)."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NAV = re.findall(r"^ +- [^:]+: (\S+\.md)$", (ROOT / "mkdocs.yml").read_text(encoding="utf-8").split("\nnav:")[1], re.M)


def test_every_page_is_in_the_nav():
    pages = {p.name for p in (ROOT / "wiki").glob("*.md")} | {f"docs/{p.name}" for p in (ROOT / "docs").glob("*.md")}
    assert pages <= set(NAV), pages - set(NAV)
    assert all((ROOT / p).is_file() or (ROOT / "wiki" / p).is_file() for p in NAV)


def test_every_link_and_picture_is_there():
    wrong = []
    for page in (ROOT / "wiki").glob("*.md"):
        text = re.sub(r"^```.*?^```", "", page.read_text(encoding="utf-8"), flags=re.M | re.S)
        wrong += [f"{page.name}: {link}" for link in re.findall(r"\]\(([^)#\s]+)", text) if "://" not in link and not (page.parent / link).exists()]
    assert not wrong, wrong
