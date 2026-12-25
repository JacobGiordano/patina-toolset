"""Turntable and moving-light MP4 preview videos using the wgpu sheet shader + ffmpeg.

Uploads the evaluated PreviewMaterial to the GPU once, renders each frame through SheetRenderer
with all PBR maps active (albedo, normal, roughness, metallic, height POM/shadows, ao, emissive,
opacity), and pipes raw RGB24 frames directly into ffmpeg (H.264, yuv420p, faststart).
"""

from __future__ import annotations

import math
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

from patina.preview import gpu as G
from patina.preview.material import PreviewMaterial

MODES = ("both", "sphere", "plane")


class VideoError(RuntimeError):
    pass


@dataclass
class VideoResult:
    files: dict[str, str]       # {"sphere": path, "plane": path}
    frames: int
    fps: int
    px: int
    render_ms: float


def _encode_frames(frames_iter, px: int, fps: int, out_path: Path) -> None:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise VideoError("ffmpeg not found on PATH; install ffmpeg to write preview videos")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{px}x{px}", "-r", str(fps), "-i", "-",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "medium",
        "-movflags", "+faststart", str(out_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None and proc.stderr is not None
    try:
        for frame in frames_iter:
            proc.stdin.write(frame.tobytes())
        proc.stdin.close()
        err = proc.stderr.read().decode("utf-8", "replace")
        rc = proc.wait()
        if rc != 0:
            raise VideoError(f"ffmpeg failed (exit {rc}): {err.strip()}")
    except BrokenPipeError:
        err = proc.stderr.read().decode("utf-8", "replace")
        proc.wait()
        raise VideoError(f"ffmpeg closed pipe early: {err.strip()}") from None
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()


def _sphere_panels(ts: G.TexSet, pm: PreviewMaterial, px: int, frames: int, ss: int) -> list[G.Panel]:
    out = []
    for i in range(frames):
        t = 2.0 * math.pi * i / frames
        # Smoothly sweep key light across the front hemisphere while the sphere slowly spins 360 deg
        az = 1.25 * math.sin(t)
        el = 0.50 + 0.28 * math.cos(t)
        ce, se = math.cos(el), math.sin(el)
        lx = math.sin(az) * ce
        ly = -se
        lz = math.cos(az) * ce
        out.append(G.Panel(
            0, 0, px, ts, mode=G.MODE_SPHERE, light=(lx, ly, lz), intensity=G.KEY_INTENSITY,
            ambient=G.AMBIENT_KEY, depth=pm.depth, shadows=True, ss=ss, spin=t,
        ))
    return out


def _plane_panels(ts: G.TexSet, pm: PreviewMaterial, px: int, frames: int, ss: int,
                  elev_deg: float) -> list[G.Panel]:
    elev = math.radians(elev_deg)
    ce, se = math.cos(elev), math.sin(elev)
    return [
        G.Panel(
            0, 0, px, ts, mode=G.MODE_LIT,
            light=(math.cos(2.0 * math.pi * i / frames) * ce,
                   math.sin(2.0 * math.pi * i / frames) * ce, se),
            intensity=G.RAKE_INTENSITY, ambient=G.AMBIENT_RAKE,
            depth=pm.depth, shadows=True, ss=ss,
        )
        for i in range(frames)
    ]


def render_videos(pm: PreviewMaterial, out: Path, *, mode: str = "both", px: int = 512,
                  frames: int = 240, fps: int = 30, ss: int = 2, elev_deg: float = 22.0,
                  stem: str | None = None, renderer: G.SheetRenderer | None = None,
                  hdri: str | Path | None = None) -> VideoResult:
    """Render spinning-sphere and/or moving-light-plane MP4 preview videos of a material.

    ``out``: when ``mode == "both"``, a directory (or file path whose parent/stem is used) that
    receives ``<stem>.sphere.mp4`` and ``<stem>.plane.mp4``; for a single mode, either a ``.mp4``
    file path or a directory.
    """
    if pm.kind != "material":
        raise ValueError("preview videos require a material(...) recipe")
    if mode not in MODES:
        raise ValueError(f"unknown video mode {mode!r}; use one of {MODES}")
    if px < 64 or px > 2048 or px % 2 != 0:
        raise ValueError("video pixel size must be an even integer from 64 to 2048")
    if frames < 2 or frames > 1200:
        raise ValueError("frames must be from 2 to 1200")
    if fps < 1 or fps > 120:
        raise ValueError("fps must be from 1 to 120")

    base_stem = stem or Path(pm.name).stem or "material"
    targets: list[tuple[str, Path]] = []
    if mode == "both":
        folder = out.parent if out.suffix.lower() == ".mp4" else out
        if out.suffix.lower() == ".mp4":
            base_stem = out.stem
        targets = [("sphere", folder / f"{base_stem}.sphere.mp4"),
                   ("plane", folder / f"{base_stem}.plane.mp4")]
    else:
        path = out if out.suffix.lower() == ".mp4" else out / f"{base_stem}.{mode}.mp4"
        targets = [(mode, path)]

    r = renderer or G.renderer()
    layers, lo, hi = G.material_layers(pm)
    t0 = time.perf_counter()
    ts = r.upload(layers, lo, hi)
    written: dict[str, str] = {}
    try:
        for m, path in targets:
            panels = (_sphere_panels(ts, pm, px, frames, ss) if m == "sphere"
                      else _plane_panels(ts, pm, px, frames, ss, elev_deg))
            _encode_frames(r.render_frames(px, px, panels, hdri=hdri), px, fps, path)
            written[m] = str(path)
    finally:
        G.SheetRenderer.release(ts)
    return VideoResult(written, frames, fps, px, (time.perf_counter() - t0) * 1e3)
