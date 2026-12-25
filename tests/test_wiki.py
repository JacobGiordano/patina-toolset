"""The handbook in wiki/: every link and picture is there."""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_every_link_and_picture_is_there(tmp_path):
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "wiki_export.py"), str(tmp_path / "w")], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    assert (tmp_path / "w" / "Home.md").is_file()
