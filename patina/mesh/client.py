"""Client for the Blender worker (internals 5), on the Apache-2.0 side: it never imports bpy.

    with Worker() as w:                      # cold: the CLI starts one worker per call
        resp = w.call("version")

    w = warm_worker()                        # warm: long-lived processes (MCP) share one worker

The worker is a child of this process and exits when this process dies. A crash, a closed socket or an
op timeout raises ``WorkerError`` with code ``E_WORKER_DIED`` / ``E_TIMEOUT``; the worker is killed by
PID and its socket file removed, and the next call starts a fresh worker.
"""

from __future__ import annotations

import atexit
import json
import os
import secrets
import shutil
import signal
import socket
import struct
import subprocess
import threading
import time
from pathlib import Path

import numpy as np

PROTOCOL_VERSION = 1
MAX_FRAME = 64 * 1024 * 1024
WORKER_SCRIPT = Path(__file__).resolve().parent / "blender_worker" / "worker.py"
PINNED_SERIES = (5, 2)
EXIT_VERSION = 3

# per-op timeouts in seconds (internals 5.6); unknown ops get the build timeout
TIMEOUTS = {"ping": 5.0, "version": 5.0, "reset": 10.0, "shutdown": 5.0, "build": 60.0,
            "build_bevel_box": 30.0, "bake_ao": 600.0, "read_usd_mesh": 60.0}
START_TIMEOUT = 60.0


class WorkerError(Exception):
    """A failed worker call. ``code`` is a internals 5.3 code (E_ARG, E_GEOMETRY, E_WORKER_DIED, ...)."""

    def __init__(self, code: str, message: str, where: str | None = None, traceback: str | None = None):
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message
        self.where = where
        self.traceback = traceback


# --------------------------------------------------------------------------- locations


def find_blender() -> Path:
    """The pinned Blender: $PATINA_BLENDER, else toolchain/blender/blender in the repository or a folder above it."""
    env = os.environ.get("PATINA_BLENDER")
    if env:
        p = Path(env)
        if p.is_file():
            return p
        raise WorkerError("E_NO_BLENDER", f"PATINA_BLENDER={env} is not a file")
    here = Path(__file__).resolve()
    for d in here.parents:
        cand = d / "toolchain" / "blender" / "blender"
        if cand.is_file():
            return cand
    raise WorkerError("E_NO_BLENDER", "the pinned Blender was not found; run scripts/fetch_toolchain.sh blender "
                                      "or set PATINA_BLENDER")


def cache_root() -> Path:
    """internals 7.3: $PATINA_CACHE_DIR, else $XDG_CACHE_HOME/patina, else ~/.cache/patina."""
    env = os.environ.get("PATINA_CACHE_DIR")
    if env:
        return Path(env)
    xdg = os.environ.get("XDG_CACHE_HOME")
    return Path(xdg) / "patina" if xdg else Path.home() / ".cache" / "patina"


def runtime_dir() -> Path:
    d = os.environ.get("XDG_RUNTIME_DIR")
    if not d or not os.path.isdir(d):
        raise WorkerError("E_NO_RUNTIME_DIR", "XDG_RUNTIME_DIR is not set or missing; the worker socket lives "
                                              "there (never in /tmp)")
    return Path(d)


# --------------------------------------------------------------------------- framing


def _recv_exact(conn: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = conn.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("worker closed the socket")
        buf += chunk
    return bytes(buf)


def send_frame(conn: socket.socket, obj) -> None:
    body = json.dumps(obj, separators=(",", ":"), allow_nan=False).encode("utf-8")
    if len(body) > MAX_FRAME:
        raise WorkerError("E_PROTO_FRAME", f"request of {len(body)} bytes exceeds {MAX_FRAME}")
    conn.sendall(struct.pack(">I", len(body)) + body)


def recv_frame(conn: socket.socket):
    (n,) = struct.unpack(">I", _recv_exact(conn, 4))
    if n > MAX_FRAME:
        raise WorkerError("E_PROTO_FRAME", f"response of {n} bytes exceeds {MAX_FRAME}")
    return json.loads(_recv_exact(conn, n).decode("utf-8"))


# --------------------------------------------------------------------------- worker


_SPAWNER = None
_SPAWNER_LOCK = threading.Lock()


def spawn(fn):
    """Run ``fn`` (the Popen of a worker) on a thread that lives as long as this process.

    The worker sets PR_SET_PDEATHSIG, and Linux sends that signal when the *thread* that forked the child
    exits, not the process. A worker started from a pool thread (the MCP server runs tool calls on anyio's
    worker threads, which retire after 10 s idle) would be killed with that thread. The main thread lives
    as long as the process; any other caller forks from one long-lived spawner thread."""
    global _SPAWNER
    if threading.current_thread() is threading.main_thread():
        return fn()
    with _SPAWNER_LOCK:
        if _SPAWNER is None:
            from concurrent.futures import ThreadPoolExecutor

            _SPAWNER = ThreadPoolExecutor(max_workers=1, thread_name_prefix="patina-worker-spawner")
    return _SPAWNER.submit(fn).result()


class Worker:
    """One Blender worker process and its socket. Not thread-safe by itself; ``call`` takes a lock."""

    def __init__(self, *, allow_blender_version: bool = False, debug_ops: bool = False,
                 blender: Path | None = None, jobs_root: Path | None = None, env: dict | None = None):
        self.allow_blender_version = allow_blender_version
        self.debug_ops = debug_ops
        self.blender = Path(blender) if blender else None
        self.jobs_root = Path(jobs_root) if jobs_root else cache_root() / "v1" / "jobs"
        self.extra_env = dict(env or {})
        self.proc: subprocess.Popen | None = None
        self.conn: socket.socket | None = None
        self.sock_path: Path | None = None
        self.log_path: Path | None = None
        self._log = None
        self._next_id = 1
        self._lock = threading.RLock()
        self.version: dict | None = None
        self.starts = 0

    # lifecycle ------------------------------------------------------------

    @property
    def pid(self) -> int | None:
        return self.proc.pid if self.proc else None

    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None and self.conn is not None

    def start(self) -> None:
        with self._lock:
            if self.alive():
                return
            self._cleanup()
            blender = self.blender or find_blender()
            self.sock_path = runtime_dir() / f"patina-{os.getpid()}-{secrets.token_hex(4)}.sock"
            self.jobs_root.mkdir(parents=True, exist_ok=True)
            logs = cache_root() / "v1" / "logs"
            logs.mkdir(parents=True, exist_ok=True)
            self.log_path = logs / f"worker-{os.getpid()}-{self.sock_path.stem[-8:]}.log"
            self._log = open(self.log_path, "w", encoding="utf-8")
            cmd = [str(blender), "--background", "--factory-startup", "--python-exit-code", "1",
                   "--python", str(WORKER_SCRIPT), "--", "--socket", str(self.sock_path),
                   "--jobs-root", str(self.jobs_root), "--parent-pid", str(os.getpid())]
            if self.allow_blender_version:
                cmd.append("--allow-blender-version")
            if self.debug_ops:
                cmd.append("--debug-ops")
            env = dict(os.environ, **self.extra_env)
            log = self._log
            self.proc = spawn(lambda: subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=log,
                                                       stderr=subprocess.STDOUT, env=env, start_new_session=False))
            self.starts += 1
            deadline = time.monotonic() + START_TIMEOUT
            while True:
                code = self.proc.poll()
                if code is not None:
                    self._fail_start(code)
                if self.sock_path.exists():
                    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                    try:
                        s.connect(str(self.sock_path))
                        self.conn = s
                        break
                    except (ConnectionRefusedError, FileNotFoundError):
                        s.close()
                if time.monotonic() > deadline:
                    self._kill()
                    raise WorkerError("E_TIMEOUT", f"the Blender worker did not open its socket within "
                                                   f"{START_TIMEOUT:.0f} s (log: {self.log_path})")
                time.sleep(0.01)
            self.version = self._call_raw("version", {}, None)["result"]

    def _fail_start(self, code: int) -> None:
        log = self._read_log()
        self._cleanup()
        if code == EXIT_VERSION:
            raise WorkerError("E_BLENDER_VERSION",
                              "the Blender found is not the pinned 5.2 LTS; pass --allow-blender-version to use "
                              f"it anyway (the version goes into the cache key). {log.strip()[-300:]}")
        raise WorkerError("E_WORKER_DIED", f"the Blender worker exited with code {code} while starting "
                                           f"(log: {self.log_path}): {log.strip()[-400:]}")

    def _read_log(self) -> str:
        try:
            return self.log_path.read_text(errors="replace") if self.log_path else ""
        except OSError:
            return ""

    def _kill(self) -> None:
        """Stop our own worker by PID: SIGTERM, then SIGKILL after 5 s."""
        p = self.proc
        if p is None:
            return
        if p.poll() is None:
            try:
                p.send_signal(signal.SIGTERM)
                p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()
            except ProcessLookupError:
                pass
        self._cleanup()

    def _cleanup(self) -> None:
        if self.conn is not None:
            try:
                self.conn.close()
            except OSError:
                pass
            self.conn = None
        if self.proc is not None and self.proc.poll() is not None:
            self.proc = None
        if self.sock_path is not None and self.proc is None:
            try:
                self.sock_path.unlink()
            except FileNotFoundError:
                pass
        if self._log is not None and self.proc is None:
            self._log.close()
            self._log = None

    def close(self) -> None:
        """Ask the worker to shut down; kill it if it does not."""
        with self._lock:
            if self.alive():
                try:
                    self._call_raw("shutdown", {}, None)
                except (WorkerError, OSError):
                    pass
            if self.proc is not None:
                try:
                    self.proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    pass
            self._kill()
            self._cleanup()

    def __enter__(self) -> "Worker":
        self.start()
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # calls ------------------------------------------------------------------

    def _call_raw(self, op: str, args: dict, job: str | None, timeout: float | None = None) -> dict:
        req = {"v": PROTOCOL_VERSION, "id": self._next_id, "op": op, "args": args}
        if job is not None:
            req["job"] = job
        self._next_id += 1
        t = timeout if timeout is not None else TIMEOUTS.get(op, 60.0)
        try:
            self.conn.settimeout(t)
            send_frame(self.conn, req)
            resp = recv_frame(self.conn)
        except TimeoutError:
            self._kill()
            raise WorkerError("E_TIMEOUT", f"op '{op}' took longer than {t:.0f} s; the worker was stopped and "
                                           "the next call starts a fresh one") from None
        except (ConnectionError, OSError, struct.error, json.JSONDecodeError) as e:
            code = self.proc.poll() if self.proc else None
            time.sleep(0.05)
            log = self._read_log().strip()[-400:]
            self._kill()
            raise WorkerError("E_WORKER_DIED", f"the Blender worker died during '{op}' "
                                               f"(exit code {code}, {type(e).__name__}); the next call starts a "
                                               f"fresh worker. Log tail: {log}") from None
        if resp.get("id") != req["id"]:
            self._kill()
            raise WorkerError("E_PROTO", f"response id {resp.get('id')} does not match request {req['id']}")
        return resp

    def call(self, op: str, args: dict | None = None, job: str | None = None, timeout: float | None = None) -> dict:
        """One request; returns the success response, raises WorkerError on failure. Starts the worker
        (again) when needed."""
        with self._lock:
            if not self.alive():
                self.start()
            resp = self._call_raw(op, args or {}, job, timeout)
            if not resp.get("ok"):
                e = resp.get("error") or {}
                raise WorkerError(e.get("code", "E_PROTO"), e.get("message", "unknown error"), e.get("where"),
                                  e.get("traceback"))
            return resp

    def load_arrays(self, resp: dict, *, remove: bool = True) -> dict[str, np.ndarray]:
        """Load the .npy files a response lists, check dtype and shape, then delete the job folder."""
        job_dir = Path(resp["job_dir"])
        if job_dir.resolve().parent != self.jobs_root.resolve():
            raise WorkerError("E_PROTO", f"job folder {job_dir} is outside {self.jobs_root}")
        out = {}
        try:
            for name, meta in resp.get("arrays", {}).items():
                a = np.load(job_dir / meta["file"], allow_pickle=False)
                if str(a.dtype) != meta["dtype"] or list(a.shape) != list(meta["shape"]):
                    raise WorkerError("E_PROTO", f"array {name}: {a.dtype}{a.shape} does not match the response")
                out[name] = a
        finally:
            if remove:
                shutil.rmtree(job_dir, ignore_errors=True)
        return out


# --------------------------------------------------------------------------- warm worker

_WARM: Worker | None = None
_WARM_LOCK = threading.Lock()


def warm_worker(**kw) -> Worker:
    """One shared worker for long-lived processes (MCP). Restarted on the next call after a crash."""
    global _WARM
    with _WARM_LOCK:
        if _WARM is None:
            _WARM = Worker(**kw)
            atexit.register(close_warm_worker)
        return _WARM


def close_warm_worker() -> None:
    global _WARM
    with _WARM_LOCK:
        if _WARM is not None:
            _WARM.close()
            _WARM = None


def new_job_id(prefix: str = "job") -> str:
    return f"{prefix}-{os.getpid()}-{secrets.token_hex(6)}"
