"""Blender worker: protocol, lifecycle (crash, restart, parent death, version pin) and isolation.

These tests start the real pinned Blender in the background (internals 5). Each test's worker is
stopped by PID at the end; none outlives the test.
"""

from __future__ import annotations

import json
import os
import signal
import socket
import stat
import struct
import subprocess
import sys
import time
from pathlib import Path

import pytest

from mesh_helpers import ROOT, blender_or_skip, cache_dir  # noqa: F401
from patina.mesh.client import Worker, WorkerError, recv_frame, send_frame

pytestmark = pytest.mark.usefixtures("cache_dir")


@pytest.fixture
def worker():
    blender_or_skip()
    w = Worker(debug_ops=True)
    w.start()
    yield w
    w.close()
    assert not w.alive()


def _gone(pid: int, timeout: float = 10.0) -> bool:
    t = time.monotonic()
    while time.monotonic() - t < timeout:
        try:
            os.kill(pid, 0)
            st = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8")
            if st.split(") ")[1].startswith("Z"):
                return True
        except (ProcessLookupError, FileNotFoundError):
            return True
        time.sleep(0.05)
    return False


def test_round_trip_and_socket(worker):
    v = worker.version
    assert v["blender"][:2] == [5, 2] and v["protocol"] == 1 and v["frozen_mesh"] == 1
    assert "build" in v["ops"] and "debug_raise" in v["ops"]
    mode = stat.S_IMODE(os.stat(worker.sock_path).st_mode)
    assert mode == 0o600
    assert str(worker.sock_path).startswith(os.environ["XDG_RUNTIME_DIR"])
    r = worker.call("ping")
    assert r["ok"] and r["result"] == {"pong": True} and r["id"] >= 1
    counts = worker.call("reset")["result"]["datablocks"]
    assert all(v == 0 for v in counts.values()), counts   # also the factory-startup Cube/Light/Camera


def test_unknown_op_and_bad_args(worker):
    with pytest.raises(WorkerError) as e:
        worker.call("exec_python", {"code": "print(1)"})
    assert e.value.code == "E_OP_UNKNOWN"
    with pytest.raises(WorkerError) as e:
        worker.call("build", {"parts": []}, job="ok-job")
    assert e.value.code == "E_ARG"
    for bad in ("../escape", "a/b", "", "x" * 200, "é"):
        with pytest.raises(WorkerError) as e:
            worker.call("build", {"parts": []}, job=bad)
        assert e.value.code == "E_ARG", bad
    assert worker.call("ping")["ok"]


def test_raw_protocol_errors(worker):
    def raw(payload: bytes):
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.settimeout(10)
        s.connect(str(worker.sock_path))
        s.sendall(struct.pack(">I", len(payload)) + payload)
        resp = recv_frame(s)
        return s, resp

    # the client's own connection must be closed first: one client at a time
    worker.conn.close()
    worker.conn = None
    s, resp = raw(b"{not json")
    assert resp["ok"] is False and resp["error"]["code"] == "E_PROTO_JSON"
    s.close()
    s, resp = raw(json.dumps({"v": 99, "id": 5, "op": "ping"}).encode())
    assert resp["error"]["code"] == "E_PROTO_VERSION" and resp["id"] == 5
    send_frame(s, {"v": 1, "id": 6, "op": "ping"})
    assert recv_frame(s)["ok"]
    s.sendall(struct.pack(">I", 65 * 1024 * 1024))
    assert recv_frame(s)["error"]["code"] == "E_PROTO_FRAME"
    s.close()
    # a fresh connection still works
    s, resp = raw(json.dumps({"v": 1, "id": 7, "op": "shutdown"}).encode())
    assert resp["ok"]
    s.close()
    assert worker.proc.wait(timeout=10) == 0
    assert not worker.sock_path.exists()


def test_op_exception_keeps_worker(worker):
    pid = worker.pid
    with pytest.raises(WorkerError) as e:
        worker.call("debug_raise")
    assert e.value.code == "E_OP_FAILED" and "deliberate" in e.value.message and e.value.traceback
    assert worker.call("ping")["ok"] and worker.pid == pid


def test_crash_then_restart(worker):
    pid, sock = worker.pid, worker.sock_path
    with pytest.raises(WorkerError) as e:
        worker.call("debug_exit", {"code": 9})
    assert e.value.code == "E_WORKER_DIED"
    assert _gone(pid) and not sock.exists()
    r = worker.call("ping")                       # the next call starts a fresh worker
    assert r["ok"] and worker.pid != pid and worker.starts == 2


def test_killed_worker_is_restarted(worker):
    """A worker that died between calls is noticed before the next request and replaced quietly."""
    pid, sock = worker.pid, worker.sock_path
    os.kill(pid, signal.SIGKILL)
    worker.proc.wait(timeout=10)                 # fully exited (all threads), as between two MCP calls
    assert worker.call("ping")["ok"] and worker.pid != pid and worker.starts == 2
    assert not sock.exists()                     # the dead worker's socket file is removed by its path


def test_timeout_kills_and_restarts(worker):
    pid = worker.pid
    with pytest.raises(WorkerError) as e:
        worker.call("debug_sleep", {"seconds": 5}, timeout=0.5)
    assert e.value.code == "E_TIMEOUT"
    assert _gone(pid)
    assert worker.call("ping")["ok"]


@pytest.mark.parametrize("poll_only", [False, True])
def test_worker_exits_with_parent(poll_only):
    """A middle process owns the worker; SIGKILL it and the worker must exit and remove its socket
    (PR_SET_PDEATHSIG, and the parent-pid poll alone)."""
    blender_or_skip()
    env = dict(os.environ, PATINA_WORKER_NO_PDEATHSIG="1" if poll_only else "0")
    code = (
        "import sys, time\n"
        "from patina.mesh.client import Worker\n"
        "w = Worker(); w.start()\n"
        "print(w.pid, w.sock_path, flush=True)\n"
        "time.sleep(120)\n"
    )
    mid = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True, env=env, cwd=ROOT)
    try:
        line = mid.stdout.readline().split()
        wpid, sock = int(line[0]), Path(line[1])
        assert sock.exists()
        os.kill(mid.pid, signal.SIGKILL)
        mid.wait()
        assert _gone(wpid, 5.0), "worker outlived its parent"
        t = time.monotonic()
        while sock.exists() and time.monotonic() - t < 2:
            time.sleep(0.05)
        assert not sock.exists()
    finally:
        if mid.poll() is None:
            mid.kill()
            mid.wait()


def test_version_pin():
    blender_or_skip()
    w = Worker(env={"PATINA_WORKER_TEST_PIN": "5.1"})
    with pytest.raises(WorkerError) as e:
        w.start()
    assert e.value.code == "E_BLENDER_VERSION" and "--allow-blender-version" in e.value.message
    assert w.proc is None
    w2 = Worker(env={"PATINA_WORKER_TEST_PIN": "5.1"}, allow_blender_version=True)
    try:
        w2.start()
        assert w2.call("ping")["ok"]
    finally:
        w2.close()


def test_warm_worker_is_shared():
    blender_or_skip()
    from patina.mesh import client

    a = client.warm_worker()
    try:
        assert client.warm_worker() is a
        assert a.call("ping")["ok"]
    finally:
        client.close_warm_worker()
    assert not a.alive()


def test_every_job_starts_empty(worker):
    rec = {"parts": [{"name": "b", "shape": {"op": "box", "args": {"size": [1, 1, 1]}}}]}
    r1 = worker.call("build", rec, job="iso-1")
    worker.load_arrays(r1)
    assert all(v == 0 for v in worker.call("reset")["result"]["datablocks"].values())
    with pytest.raises(WorkerError):
        worker.call("build", {"parts": [{"name": "b", "shape": {"op": "box", "args": {"size": [1, 1, -1]}}}]},
                    job="iso-2")
    assert all(v == 0 for v in worker.call("reset")["result"]["datablocks"].values())
    assert not (worker.jobs_root / "iso-1").exists()      # the client removes job folders once loaded
