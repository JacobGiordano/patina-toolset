"""Binary glTF 2.0 (``.glb``) of an exported asset (docs/asset-export.md).

Geometry, base colour, roughness and metallic (plus occlusion when an AO map is given). The normal map is
left out: patina's atlas normals are in Remix's per-triangle ``genTangSpace`` basis, and glTF viewers use
MikkTSpace tangents, so the same map would shade wrongly there. The file says so in ``asset.extras``.

glTF conventions: metres, +Y up, counter-clockwise front faces, UV origin top-left (v down). From patina's
frame (metres, right-handed, +Z up, USD ``st`` with v up): ``(x, y, z) -> (x, z, -y)`` (a rotation, so the
winding is kept) and ``v_gltf = 1 - v``.
"""

from __future__ import annotations

import io
import json
import struct

import numpy as np

GLB_MAGIC = 0x46546C67
CHUNK_JSON = 0x4E4F534A
CHUNK_BIN = 0x004E4942
NORMAL_MAP_NOTE = ("no normal map: patina's atlas normals are in the Remix genTangSpace basis; glTF uses MikkTSpace "
                   "tangents, so the map would shade wrongly in glTF viewers")


def _pad(b: bytes, fill: bytes) -> bytes:
    return b + fill * ((4 - len(b) % 4) % 4)


def png_bytes(img: np.ndarray) -> bytes:
    """An 8-bit PNG in memory (gray, RGB or RGBA). glTF fixes the colour space per slot (base colour sRGB,
    the others linear), so no sRGB chunk is needed."""
    from PIL import Image

    a = np.ascontiguousarray(img, np.uint8)
    m = "L" if a.ndim == 2 else {3: "RGB", 4: "RGBA"}[a.shape[2]]
    buf = io.BytesIO()
    Image.fromarray(a, m).save(buf, "PNG")
    return buf.getvalue()


def to_gltf_frame(points_m: np.ndarray, normals: np.ndarray, uv: np.ndarray):
    p = np.asarray(points_m, np.float64)
    n = np.asarray(normals, np.float64)
    pg = np.stack([p[:, 0], p[:, 2], -p[:, 1]], axis=1).astype(np.float32)
    ng = np.stack([n[:, 0], n[:, 2], -n[:, 1]], axis=1)
    ng = (ng / np.maximum(np.linalg.norm(ng, axis=1, keepdims=True), 1e-12)).astype(np.float32)
    uvg = np.stack([uv[:, 0], 1.0 - np.asarray(uv[:, 1], np.float64)], axis=1).astype(np.float32)
    return pg, ng, uvg


def write_glb(path, name: str, points_m: np.ndarray, normals: np.ndarray, uv: np.ndarray, triangles: np.ndarray,
              *, base_color_png: bytes | None = None, metallic_roughness_png: bytes | None = None,
              occlusion_png: bytes | None = None, generator: str = "patina", extras: dict | None = None) -> int:
    """Write one mesh with one primitive and one material. ``metallic_roughness_png`` follows glTF: G =
    roughness, B = metallic (linear); with ``occlusion_png`` given as the same image, R = AO (ORM packing).
    Returns the file size."""
    pg, ng, uvg = to_gltf_frame(points_m, normals, uv)
    idx = np.ascontiguousarray(np.asarray(triangles, np.uint32).reshape(-1))
    blobs: list[bytes] = []
    views: list[dict] = []

    def add_view(data: bytes, target: int | None = None) -> int:
        off = sum(len(b) for b in blobs)
        blobs.append(_pad(data, b"\x00"))
        v = {"buffer": 0, "byteOffset": off, "byteLength": len(data)}
        if target is not None:
            v["target"] = target
        views.append(v)
        return len(views) - 1

    accessors = []

    def add_acc(arr: np.ndarray, ctype: int, typ: str, target: int, minmax: bool = False) -> int:
        bv = add_view(np.ascontiguousarray(arr).tobytes(), target)
        a = {"bufferView": bv, "componentType": ctype, "count": int(arr.shape[0]), "type": typ}
        if minmax:
            a["min"] = [float(x) for x in arr.min(axis=0)]
            a["max"] = [float(x) for x in arr.max(axis=0)]
        accessors.append(a)
        return len(accessors) - 1

    FLOAT, UINT = 5126, 5125
    ARRAY, ELEMENT = 34962, 34963
    pos = add_acc(pg, FLOAT, "VEC3", ARRAY, minmax=True)
    nrm = add_acc(ng, FLOAT, "VEC3", ARRAY)
    tex = add_acc(uvg, FLOAT, "VEC2", ARRAY)
    ind = add_acc(idx.reshape(-1, 1), UINT, "SCALAR", ELEMENT)
    accessors[ind]["type"] = "SCALAR"
    accessors[ind]["count"] = int(idx.size)

    images, textures = [], []

    def add_image(png: bytes) -> int:
        images.append({"bufferView": add_view(png), "mimeType": "image/png"})
        textures.append({"source": len(images) - 1, "sampler": 0})
        return len(textures) - 1

    pbr: dict = {}
    mat: dict = {"name": name, "pbrMetallicRoughness": pbr, "doubleSided": False}
    if base_color_png is not None:
        pbr["baseColorTexture"] = {"index": add_image(base_color_png)}
    if metallic_roughness_png is not None:
        t = add_image(metallic_roughness_png)
        pbr["metallicRoughnessTexture"] = {"index": t}
        pbr["metallicFactor"] = 1.0
        pbr["roughnessFactor"] = 1.0
        if occlusion_png is metallic_roughness_png:
            mat["occlusionTexture"] = {"index": t}
    if occlusion_png is not None and occlusion_png is not metallic_roughness_png:
        mat["occlusionTexture"] = {"index": add_image(occlusion_png)}

    doc = {
        "asset": {"version": "2.0", "generator": generator,
                  "extras": dict({"normal_map": NORMAL_MAP_NOTE}, **(extras or {}))},
        "scene": 0, "scenes": [{"nodes": [0]}],
        "nodes": [{"name": name, "mesh": 0}],
        "meshes": [{"name": name, "primitives": [{
            "attributes": {"POSITION": pos, "NORMAL": nrm, "TEXCOORD_0": tex},
            "indices": ind, "material": 0, "mode": 4}]}],
        "materials": [mat],
        "accessors": accessors, "bufferViews": views,
        "buffers": [{"byteLength": sum(len(b) for b in blobs)}],
    }
    if textures:
        doc["textures"] = textures
        doc["images"] = images
        # linear filtering with mips, clamped to the edge (atlas UVs stay inside 0..1)
        doc["samplers"] = [{"magFilter": 9729, "minFilter": 9987, "wrapS": 33071, "wrapT": 33071}]
    js = _pad(json.dumps(doc, separators=(",", ":")).encode("utf-8"), b" ")
    binary = b"".join(blobs)
    total = 12 + 8 + len(js) + 8 + len(binary)
    data = (struct.pack("<III", GLB_MAGIC, 2, total) + struct.pack("<II", len(js), CHUNK_JSON) + js
            + struct.pack("<II", len(binary), CHUNK_BIN) + binary)
    with open(path, "wb") as f:
        f.write(data)
    return len(data)


def read_glb(path) -> tuple[dict, bytes]:
    """(JSON document, binary chunk) of a .glb; raises ValueError on a malformed file. For tests and checks."""
    data = open(path, "rb").read()
    magic, version, total = struct.unpack_from("<III", data, 0)
    if magic != GLB_MAGIC or version != 2 or total != len(data):
        raise ValueError("not a glTF 2.0 binary")
    jl, jt = struct.unpack_from("<II", data, 12)
    if jt != CHUNK_JSON:
        raise ValueError("first chunk is not JSON")
    doc = json.loads(data[20:20 + jl])
    off = 20 + jl
    bl, bt = struct.unpack_from("<II", data, off)
    if bt != CHUNK_BIN:
        raise ValueError("second chunk is not BIN")
    return doc, data[off + 8:off + 8 + bl]


def accessor_array(doc: dict, binary: bytes, i: int) -> np.ndarray:
    a = doc["accessors"][i]
    v = doc["bufferViews"][a["bufferView"]]
    dt = {5126: np.float32, 5125: np.uint32}[a["componentType"]]
    n = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[a["type"]]
    arr = np.frombuffer(binary, dt, a["count"] * n, v.get("byteOffset", 0) + a.get("byteOffset", 0))
    return arr.reshape(a["count"], n) if n > 1 else arr


__all__ = ["write_glb", "read_glb", "accessor_array", "png_bytes", "to_gltf_frame", "NORMAL_MAP_NOTE"]
