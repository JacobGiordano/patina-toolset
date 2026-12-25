"""Substance Designer (.sbs) XML package writer and optional sbscooker (.sbsar) compiler.

Writes a valid baked-PBR .sbs graph referencing the exported PNG maps as linked bitmap resources
wired to Substance's standard PBR output nodes (baseColor, normal, roughness, metallic, height,
ambientOcclusion, emissive, opacity). If Adobe's ``sbscooker`` is installed on PATH (or via
PATINA_SBSCOOKER), also compiles ``<name>.sbsar``.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

# (channel -> (Substance identifier, Substance usage, is_color))
SBS_CHANNELS = {
    "albedo": ("basecolor", "baseColor", True),
    "normal": ("normal", "normal", True),
    "roughness": ("roughness", "roughness", False),
    "metallic": ("metallic", "metallic", False),
    "height": ("height", "height", False),
    "ao": ("ambientocclusion", "ambientOcclusion", False),
    "emissive": ("emissive", "emissive", True),
    "opacity": ("opacity", "opacity", False),
}


def _uid(seed: str) -> str:
    """Deterministic positive 31-bit UID string for Substance XML elements."""
    h = hashlib.sha256(seed.encode("utf-8")).digest()
    return str((int.from_bytes(h[:4], "little") & 0x7FFFFFFE) | 1)


def _sub(parent: ET.Element, tag: str, v: str | None = None) -> ET.Element:
    el = ET.SubElement(parent, tag)
    if v is not None:
        el.set("v", str(v))
    return el


def build_sbs_xml(name: str, maps: dict[str, str], *, description: str = "") -> str:
    """Build a well-formed Substance Designer .sbs XML document for ``maps`` ({channel: rel_path})."""
    pkg = ET.Element("package")
    _sub(pkg, "identifier", name)
    _sub(pkg, "formatVersion", "1.1.0.202302")
    _sub(pkg, "updaterVersion", "1.1.0.202302")
    _sub(pkg, "fileUID", _uid(f"pkg|{name}"))
    _sub(pkg, "versionUID", "0")

    content = _sub(pkg, "content")

    # 1. Resources group (linked bitmap PNGs)
    res_group = _sub(content, "group")
    _sub(res_group, "identifier", "Resources")
    _sub(res_group, "uid", _uid(f"group|Resources|{name}"))
    res_content = _sub(res_group, "content")

    ordered = [(ch, maps[ch]) for ch in SBS_CHANNELS if ch in maps]
    for ch, rel_path in ordered:
        sbs_id, _usage, _is_col = SBS_CHANNELS[ch]
        res = _sub(res_content, "resource")
        _sub(res, "identifier", f"{name}_{sbs_id}")
        _sub(res, "uid", _uid(f"res|{name}|{ch}"))
        _sub(res, "type", "BITMAP")
        _sub(res, "format", "png")
        _sub(res, "filename", rel_path.replace("\\", "/"))
        _sub(res, "isEmbedded", "0")

    # 2. Material graph
    graph = _sub(content, "graph")
    _sub(graph, "identifier", name)
    _sub(graph, "uid", _uid(f"graph|{name}"))
    _sub(graph, "graphType", "standard")
    attrs = _sub(graph, "attributes")
    _sub(attrs, "label", name)
    if description:
        _sub(attrs, "description", description)

    graph_outputs = _sub(graph, "graphOutputs")
    comp_nodes = _sub(graph, "compNodes")

    for idx, (ch, _rel_path) in enumerate(ordered):
        sbs_id, usage, is_col = SBS_CHANNELS[ch]
        out_uid = _uid(f"gout|{name}|{ch}")
        bmp_uid = _uid(f"bmp|{name}|{ch}")
        bmp_out_uid = _uid(f"bmpout|{name}|{ch}")
        node_out_uid = _uid(f"nout|{name}|{ch}")
        y_pos = str(idx * 160)

        # Graph output declaration
        go = _sub(graph_outputs, "graphoutput")
        _sub(go, "identifier", sbs_id)
        _sub(go, "uid", out_uid)
        go_attrs = _sub(go, "attributes")
        _sub(go_attrs, "label", sbs_id)
        usages = _sub(go, "usages")
        u = _sub(usages, "usage")
        _sub(u, "name", usage)
        _sub(u, "components", "RGBA" if is_col else "R")

        # Bitmap compNode
        bn = _sub(comp_nodes, "compNode")
        _sub(bn, "uid", bmp_uid)
        gui = _sub(bn, "GUILayout")
        _sub(gui, "gpos", f"-256 {y_pos} 0")
        b_outs = _sub(bn, "compOutputs")
        bo = _sub(b_outs, "compOutput")
        _sub(bo, "uid", bmp_out_uid)
        _sub(bo, "format", "0")
        b_impl = _sub(bn, "compImplementation")
        b_filt = _sub(b_impl, "compFilter")
        _sub(b_filt, "filter", "bitmap")
        params = _sub(b_filt, "parameters")

        p_path = _sub(params, "parameter")
        _sub(p_path, "name", "bitmapresourcepath")
        _sub(p_path, "relativeTo", "0")
        pv = _sub(p_path, "paramValue")
        _sub(_sub(pv, "constantValueString"), "value", f"pkg:///Resources/{name}_{sbs_id}")

        p_col = _sub(params, "parameter")
        _sub(p_col, "name", "colorswitch")
        _sub(p_col, "relativeTo", "0")
        pv2 = _sub(p_col, "paramValue")
        _sub(_sub(pv2, "constantValueBool"), "value", "1" if is_col else "0")

        # Output compNode connected to bitmap node
        on = _sub(comp_nodes, "compNode")
        _sub(on, "uid", node_out_uid)
        ogui = _sub(on, "GUILayout")
        _sub(ogui, "gpos", f"128 {y_pos} 0")
        conns = _sub(on, "connections")
        conn = _sub(conns, "connection")
        _sub(conn, "identifier", "inputNodeOutput")
        _sub(conn, "connRef", bmp_uid)
        _sub(conn, "connRefOutput", bmp_out_uid)
        o_impl = _sub(on, "compImplementation")
        o_out = _sub(o_impl, "compOutputBridge")
        _sub(o_out, "output", out_uid)

    ET.indent(pkg, space="  ")
    return '<?xml version="1.0" encoding="UTF-8"?>\n' + ET.tostring(pkg, encoding="unicode") + "\n"


def find_sbscooker() -> Path | None:
    """Locate Adobe's sbscooker binary via PATINA_SBSCOOKER or PATH."""
    env = os.environ.get("PATINA_SBSCOOKER", "").strip()
    if env and Path(env).is_file():
        return Path(env)
    found = shutil.which("sbscooker")
    return Path(found) if found else None


def cook_sbsar(sbs_path: Path, out_dir: Path, name: str, cooker: Path | None = None) -> Path:
    """Compile ``sbs_path`` into ``out_dir / f'{name}.sbsar'`` using sbscooker."""
    exe = cooker or find_sbscooker()
    if exe is None:
        raise FileNotFoundError("sbscooker not found on PATH or PATINA_SBSCOOKER")
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [str(exe), "--inputs", str(sbs_path), "--output-path", str(out_dir), "--output-name", name]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    out_path = out_dir / f"{name}.sbsar"
    if res.returncode != 0 or not out_path.is_file():
        msg = (res.stderr or res.stdout or "").strip()
        raise RuntimeError(f"sbscooker failed (exit {res.returncode}): {msg}")
    return out_path
