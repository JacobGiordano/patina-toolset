"""Error cases that abort the process. Run one per child: python fatal_cases.py <case>.

Used by test_errors.py, which looks at the exit code and the last lines of stderr.
"""

import sys

from patina.core import device
from patina.testing import probe

case = sys.argv[1]
spec = sys.argv[2] if len(sys.argv) > 2 else "cpu"
rec, d = device.open_device(spec)
k = probe.Kernels(d)
tv, th = k.tex(64, "r32float"), k.tex(64, "r32uint")
job = k.noise_job(64, 1, 1, 4, tv, th)
enc = d.create_command_encoder()
cp = enc.begin_compute_pass()
job(cp)
cp.end()
cb = enc.finish()
try:
    if case == "submit_destroyed_texture":
        tv.destroy()
        d.queue.submit([cb])
    elif case == "submit_twice":
        d.queue.submit([cb])
        d.queue.submit([cb])
    elif case == "submit_after_device_destroy":
        d.destroy()
        d.queue.submit([cb])
    elif case == "destroy_texture_after_submit":  # control: must be fine
        d.queue.submit([cb])
        tv.destroy()
    else:
        raise SystemExit(f"unknown case {case}")
    d.queue.on_submitted_work_done_sync()
    print("RESULT survived")
except Exception as e:  # noqa: BLE001
    print("RESULT raised", type(e).__name__)
