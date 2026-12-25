"""Which pages of ``patina gui`` are open on this computer, and talking to one of them.

A running page writes a small file into Patina's cache folder (only the user can read it) and touches it every few seconds, so that a page
that has died is recognised by its age. The file holds the port, never the key. Before the key is sent to a port, whoever listens there has
to prove that it knows the key already: it answers a random question with a keyed hash over the question and the port. A page that is gone,
and whose port somebody else has taken, cannot do that. Nothing here ever goes anywhere but to 127.0.0.1, and never through a proxy.
"""

from __future__ import annotations

import hashlib
import hmac
import http.client
import json
import os
import secrets
import struct
import time
from dataclasses import dataclass
from pathlib import Path

BEAT, OLD = 4.0, 20.0                       # seconds between two signs of life; after how many without one a page counts as dead
MOST = 64 << 20


def cache_root() -> Path:
    from patina.mesh.client import cache_root as root

    return root()


def private_folder(name: str) -> Path:
    """A folder in the cache that only the user can open (on Windows the user's own folder is that already)."""
    d = cache_root() / name
    d.mkdir(parents=True, exist_ok=True, mode=0o700)
    if os.name != "nt" and d.stat().st_mode & 0o077:
        d.chmod(0o700)
    return d


def write_private(f: Path, text: str) -> None:
    tmp = f.with_name(f"{f.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as h:
            h.write(text)
        for k in range(5):
            try:
                return os.replace(tmp, f)
            except PermissionError:                             # Windows: somebody reads it at this moment
                if k == 4:
                    raise
                time.sleep(0.03)
    finally:
        tmp.unlink(missing_ok=True)


def proof(key: str, question: str, port: int) -> str:
    """The port is part of it: an answer passed on from another page is worth nothing."""
    return hmac.new(key.encode(), f"patina page {port} {question}".encode(), hashlib.sha256).hexdigest()


class Entry:
    """The sign on the door of a running page."""

    def __init__(self, port: int, root: Path):
        self.port, self.root, self.file, self.beat = port, root, None, 0.0
        try:
            self.file = private_folder("gui-pages") / f"{port}.json"
            write_private(self.file, json.dumps({"port": port, "root": str(root), "pid": os.getpid()}))
            self.beat = time.monotonic()
        except OSError:                                         # no folder to write to: the page works, only nobody finds it
            self.file = None
        for f in _files():                                      # the signs of pages that ended without a word
            if f != self.file and _age(f) > 60 * OLD:
                f.unlink(missing_ok=True)

    def alive(self) -> None:
        if self.file is not None and time.monotonic() - self.beat > BEAT:
            self.beat = time.monotonic()
            try:
                os.utime(self.file)
            except FileNotFoundError:                           # somebody emptied the cache
                self.__init__(self.port, self.root)
            except OSError:
                pass

    def remove(self) -> None:
        if self.file is not None:
            try:
                self.file.unlink(missing_ok=True)
            except OSError:
                pass


def _files() -> list[Path]:
    try:
        return sorted((cache_root() / "gui-pages").glob("*.json"))
    except OSError:
        return []


def _age(f: Path) -> float:
    try:
        return time.time() - f.stat().st_mtime
    except OSError:
        return 1e9


@dataclass
class Page:
    port: int
    root: Path
    key: str

    def ask(self, path: str, body: dict, timeout: float = 60.0) -> tuple[dict, bytes]:
        """(the answer, a picture or nothing). Raises OSError when the page is gone."""
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout)
        try:
            c.request("POST", path, json.dumps(body), {"X-Patina-Key": self.key, "Content-Type": "application/json"})
            r = c.getresponse()
            data = r.read()
            if r.getheader("Content-Type", "").startswith("application/json"):
                return json.loads(data), b""
            n = struct.unpack("<I", data[:4])[0]
            return json.loads(data[4:4 + n]), data[4 + n:]
        except (http.client.HTTPException, struct.error, ValueError) as e:
            raise ConnectionError(f"the page gave no proper answer ({e})") from None
        finally:
            c.close()


def _knows_key(port: int, key: str) -> bool | None:
    """None: nobody answers there."""
    question = secrets.token_urlsafe(18)
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        c.request("GET", f"/api/hello?ask={question}")
        r = c.getresponse()
        said = r.read(4096).decode("ascii", "replace").strip()
        return r.status == 200 and hmac.compare_digest(said.encode(), proof(key, question, port).encode())
    except (OSError, http.client.HTTPException):
        return None
    finally:
        c.close()


def running() -> tuple[list[Page], int]:
    """(the pages that answer, how many give signs of life but do not answer)."""
    out, silent = [], 0
    try:
        key = (cache_root() / "gui-key").read_text(encoding="utf-8").strip()
    except OSError:
        return [], 0
    for f in _files():
        if _age(f) > OLD:
            continue
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
            port, root = int(d["port"]), Path(d["root"])
        except (OSError, ValueError, KeyError, TypeError):
            continue
        known = _knows_key(port, key)
        if known:
            out.append(Page(port, root, key))
        elif known is None:
            silent += 1
    return out, silent
