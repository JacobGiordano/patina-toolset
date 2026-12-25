"""The flat JSON IR: canonical form, hashing, node keys, structural validation, colour constants.

Reference implementation of docs/internals.md sections 1.1, 1.2 and 1.4.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from typing import Any

import numpy as np

IR_VERSION = 1

# --------------------------------------------------------------------------- canonical form


def _canon(value: Any, out: list[str]) -> None:
    if value is None:
        out.append("null")
    elif value is True:
        out.append("true")
    elif value is False:
        out.append("false")
    elif isinstance(value, int):
        out.append(str(int(value)))
    elif isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            raise ValueError("NaN and infinities have no canonical form")
        if value == 0.0:
            value = 0.0  # -0.0 is written as 0.0
        out.append(repr(float(value)))
    elif isinstance(value, str):
        out.append(json.dumps(value, ensure_ascii=False))
    elif isinstance(value, (list, tuple)):
        out.append("[")
        for i, v in enumerate(value):
            if i:
                out.append(",")
            _canon(v, out)
        out.append("]")
    elif isinstance(value, dict):
        out.append("{")
        for i, k in enumerate(sorted(value)):  # Python str order is code-point order
            if not isinstance(k, str):
                raise TypeError(f"object keys must be strings, got {k!r}")
            if i:
                out.append(",")
            out.append(json.dumps(k, ensure_ascii=False))
            out.append(":")
            _canon(value[k], out)
        out.append("}")
    elif isinstance(value, (np.floating,)):
        _canon(float(value), out)
    elif isinstance(value, (np.integer,)):
        _canon(int(value), out)
    else:
        raise TypeError(f"no canonical form for {type(value).__name__}")


_STR_JSON: dict[str, str] = {}      # json.dumps of strings seen before (keys, node types, refs)
_STR_JSON_MAX = 100_000


def _canon_fast(value: Any, out: list[str]) -> None:
    """_canon with the common exact types (str, dict, list, float, int) dispatched first and the JSON
    form of strings remembered: the same bytes (sheet speed fix: ir_hash of a large recipe took
    several milliseconds); anything else goes through _canon."""
    t = type(value)
    if t is str:
        s = _STR_JSON.get(value)
        if s is None:
            s = json.dumps(value, ensure_ascii=False)
            if len(_STR_JSON) < _STR_JSON_MAX:
                _STR_JSON[value] = s
        out.append(s)
    elif t is dict:
        out.append("{")
        for i, k in enumerate(sorted(value)):  # Python str order is code-point order
            if type(k) is not str:
                if not isinstance(k, str):
                    raise TypeError(f"object keys must be strings, got {k!r}")
                ks = json.dumps(k, ensure_ascii=False)
            else:
                ks = _STR_JSON.get(k)
                if ks is None:
                    ks = json.dumps(k, ensure_ascii=False)
                    if len(_STR_JSON) < _STR_JSON_MAX:
                        _STR_JSON[k] = ks
            if i:
                out.append(",")
            out.append(ks)
            out.append(":")
            _canon_fast(value[k], out)
        out.append("}")
    elif t is list or t is tuple:
        out.append("[")
        for i, v in enumerate(value):
            if i:
                out.append(",")
            _canon_fast(v, out)
        out.append("]")
    elif t is float:
        if math.isnan(value) or math.isinf(value):
            raise ValueError("NaN and infinities have no canonical form")
        if value == 0.0:
            value = 0.0  # -0.0 is written as 0.0
        out.append(repr(value))
    elif t is int:
        out.append(str(value))
    else:
        _canon(value, out)


def canonical(value: Any) -> bytes:
    """Canonical UTF-8 bytes of a JSON value (internals 1.4)."""
    out: list[str] = []
    _canon_fast(value, out)
    return "".join(out).encode("utf-8")


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def hashable_doc(doc: dict) -> dict:
    """The document without `source`, `names` and every node's `src`/`via`."""
    d = {k: v for k, v in doc.items() if k not in ("source", "names")}
    d["nodes"] = [{k: v for k, v in n.items() if k not in ("src", "via")} for n in doc.get("nodes", [])]
    return d


def ir_hash(doc: dict) -> str:
    return sha256_hex(canonical(hashable_doc(doc)))


def node_keys(doc: dict) -> dict[str, str]:
    """Merkle key per node id: depends only on the node's subgraph, not on ids."""
    keys: dict[str, str] = {}
    for n in doc["nodes"]:
        inputs = {}
        for name, ref in n.get("inputs", {}).items():
            src_id, _, output = ref.partition(".")
            inputs[name] = keys[src_id] + "." + output
        rec = {"type": n["type"], "version": n["version"], "params": n.get("params", {}), "inputs": inputs}
        keys[n["id"]] = sha256_hex(canonical(rec))
    return keys


def dumps_pretty(doc: dict) -> str:
    """Readable JSON (indent 2). Floats use repr like the canonical form."""
    return json.dumps(doc, indent=2, ensure_ascii=False)


# --------------------------------------------------------------------------- validation of IR files

_ID = re.compile(r"^n(0|[1-9][0-9]*)$")
_REF = re.compile(r"^(n(?:0|[1-9][0-9]*))\.([A-Za-z_][A-Za-z0-9_]*)$")


def validate_structure(doc: Any) -> list[str]:
    """Structural checks for an IR document read from a file (`--ir`). Returns problems as text."""
    errs: list[str] = []
    if not isinstance(doc, dict):
        return ["the IR must be a JSON object"]
    if doc.get("patina_ir") != IR_VERSION:
        errs.append(f"patina_ir must be {IR_VERSION}, got {doc.get('patina_ir')!r}")
    if doc.get("kind") not in ("material", "asset"):
        errs.append("kind must be 'material' or 'asset'")
    seed = doc.get("seed")
    if not (isinstance(seed, int) and not isinstance(seed, bool) and 0 <= seed < 2**32):
        errs.append("seed must be an integer from 0 to 2^32-1")
    if not isinstance(doc.get("wrap"), bool):
        errs.append("wrap must be true or false")
    if doc.get("tile", "xy") not in ("xy", "x", "none"):
        errs.append('tile must be "xy", "x" or "none"')
    nodes = doc.get("nodes")
    if not isinstance(nodes, list):
        return errs + ["nodes must be a list"]
    seen: dict[str, dict] = {}
    for i, n in enumerate(nodes):
        if not isinstance(n, dict):
            errs.append(f"nodes[{i}] is not an object")
            continue
        nid = n.get("id")
        if nid != f"n{i}":
            errs.append(f"nodes[{i}].id must be 'n{i}' (dense, in order), got {nid!r}")
        if not isinstance(n.get("type"), str):
            errs.append(f"{nid}: type must be a string")
        if not (isinstance(n.get("version"), int) and not isinstance(n.get("version"), bool)):
            errs.append(f"{nid}: version must be an integer")
        if not isinstance(n.get("params", {}), dict):
            errs.append(f"{nid}: params must be an object")
        inputs = n.get("inputs", {})
        if not isinstance(inputs, dict):
            errs.append(f"{nid}: inputs must be an object")
            inputs = {}
        for name, ref in inputs.items():
            m = _REF.match(ref) if isinstance(ref, str) else None
            if not m:
                errs.append(f"{nid}: input {name!r} must be a reference '<id>.<output>', got {ref!r}")
            elif m.group(1) not in seen:
                errs.append(f"{nid}: input {name!r} refers to {m.group(1)}, which does not come earlier")
        src = n.get("src")
        if src is not None and not (isinstance(src, list) and len(src) == 4 and all(isinstance(x, int) for x in src)):
            errs.append(f"{nid}: src must be [line, col, end_line, end_col]")
        if isinstance(nid, str):
            seen[nid] = n
    for key in ("outputs", "names"):
        table = doc.get(key, {})
        if not isinstance(table, dict):
            errs.append(f"{key} must be an object")
            continue
        for name, ref in table.items():
            if not isinstance(ref, str):
                errs.append(f"{key}[{name!r}] must be a string")
                continue
            target = ref.partition(".")[0]
            if not _ID.match(target) or target not in seen:
                errs.append(f"{key}[{name!r}] refers to {ref!r}, which is not a node")
            elif key == "outputs" and "." not in ref:
                errs.append(f"outputs[{name!r}] must name an output ('<id>.<output>')")
    try:
        canonical(hashable_doc(doc))
    except (ValueError, TypeError) as e:
        errs.append(f"not canonicalisable: {e}")
    return errs


# --------------------------------------------------------------------------- colour constants

_HEX = re.compile(r"^#([0-9a-fA-F]{6}|[0-9a-fA-F]{3})$")


def is_hex_colour(s: str) -> bool:
    return bool(_HEX.match(s))


def srgb_to_linear(c: float) -> float:
    """Exact sRGB EOTF in float64."""
    if c <= 0.04045:
        return c / 12.92
    return ((c + 0.055) / 1.055) ** 2.4


def hex_to_linear(s: str) -> list[float]:
    """'#rrggbb' (or '#rgb') sRGB to linear [r, g, b], float64 curve, rounded to float32."""
    m = _HEX.match(s)
    if not m:
        raise ValueError(f"not a colour: {s!r}")
    h = m.group(1)
    if len(h) == 3:
        h = "".join(ch * 2 for ch in h)
    rgb = [int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4)]
    return [float(np.float32(srgb_to_linear(c))) for c in rgb]
