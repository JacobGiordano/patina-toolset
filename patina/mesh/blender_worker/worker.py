# SPDX-License-Identifier: GPL-3.0-or-later
# patina Blender worker. Runs inside Blender and imports bpy, so this folder is GPL-3.0
# (see LICENSE here); the rest of patina is Apache-2.0 and talks to this process only over the socket protocol in
# docs/internals.md section 5. Nothing in this folder is imported by the Apache-2.0 side.
#
# Launch (patina/mesh/client.py does this):
#   blender --background --factory-startup --python-exit-code 1 --python worker.py -- \
#       --socket $XDG_RUNTIME_DIR/patina-<pid>-<hex>.sock --jobs-root <dir> [--parent-pid PID] \
#       [--allow-blender-version] [--debug-ops]
"""Persistent headless Blender worker: one Unix socket, length-prefixed JSON, a fixed op table.

The `build` op turns a mesh record (internals 5.6, built by patina/lang/asset.py) into the frozen-mesh
arrays of internals 6. Geometry is made with bmesh and the data API; booleans and subdivision go through
modifiers evaluated with the depsgraph. `bake_ao` is the one op that uses bpy.ops (the Cycles bake);
`read_usd_mesh` reads a capture ghost with the bundled pxr. No argument is ever run as code.
"""
import argparse
import ctypes
import json
import math
import os
import signal
import socket
import struct
import sys
import threading
import time
import traceback

import bmesh
import bpy
import numpy as np
from mathutils import Matrix

PROTOCOL_VERSION = 1
FROZEN_MESH_VERSION = 1
PINNED_SERIES = (5, 2)            # Blender 5.2 LTS; patch level is free, it is part of the cache key
MAX_FRAME = 64 * 1024 * 1024      # JSON frames only; arrays go through .npy files
DEFAULT_EDGE_ANGLE = 20.0
MAX_SEGMENTS = 256
MAX_COPIES = 256
MAX_FACES = 2_000_000
MAX_DEPTH = 32

L_MAT = "patina_mat"
L_PART = "patina_part"
L_BEVEL = "patina_bevel"


class OpError(Exception):
    def __init__(self, code, message, where=None):
        super().__init__(message)
        self.code = code
        self.where = where


# --------------------------------------------------------------------------- lifetime

def watch_parent(parent_pid, sock_path):
    """Exit when the parent dies: poll its pid (ppid change or a dead pid). Runs in a daemon thread."""
    while True:
        alive = os.getppid() == parent_pid
        if alive:
            try:
                os.kill(parent_pid, 0)
            except ProcessLookupError:
                alive = False
            except PermissionError:
                pass
        if not alive:
            try:
                os.unlink(sock_path)
            except OSError:
                pass
            os._exit(0)
        time.sleep(0.25)


def set_pdeathsig():
    """Linux belt and braces: SIGTERM when the parent thread exits (the poll above still covers the rest)."""
    try:
        libc = ctypes.CDLL("libc.so.6", use_errno=True)
        libc.prctl(1, 15)  # PR_SET_PDEATHSIG, SIGTERM
    except OSError:
        pass


# --------------------------------------------------------------------------- framing

def recv_exact(conn, n):
    buf = bytearray()
    while len(buf) < n:
        chunk = conn.recv(n - len(buf))
        if not chunk:
            return None
        buf += chunk
    return bytes(buf)


def recv_msg(conn):
    head = recv_exact(conn, 4)
    if head is None:
        return None
    (n,) = struct.unpack(">I", head)
    if n > MAX_FRAME:
        raise OpError("E_PROTO_FRAME", f"frame of {n} bytes exceeds {MAX_FRAME}")
    body = recv_exact(conn, n)
    if body is None:
        return None
    try:
        return json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as e:
        raise OpError("E_PROTO_JSON", f"body is not valid JSON: {e}") from None


def send_msg(conn, obj):
    body = json.dumps(obj, separators=(",", ":")).encode("utf-8")
    conn.sendall(struct.pack(">I", len(body)) + body)


# --------------------------------------------------------------------------- scene reset

def reset_scene():
    """Empty every datablock a job can create, so nothing survives between jobs."""
    scene = bpy.context.scene
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    for coll in (bpy.data.meshes, bpy.data.materials, bpy.data.images, bpy.data.textures,
                 bpy.data.node_groups, bpy.data.cameras, bpy.data.lights, bpy.data.curves):
        for block in list(coll):
            coll.remove(block)
    for c in list(scene.collection.children):
        bpy.data.collections.remove(c)
    bpy.data.orphans_purge(do_local_ids=True, do_linked_ids=True, do_recursive=True)


def datablock_counts():
    return {name: len(getattr(bpy.data, name)) for name in
            ("objects", "meshes", "materials", "images", "node_groups", "collections")}


# --------------------------------------------------------------------------- argument checks

def _isnum(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _num(args, key, default=None, lo=None, hi=None, where="", lo_open=False):
    v = args.get(key, default)
    if v is None:
        raise OpError("E_ARG", f"{where}: '{key}' is required", where)
    if not _isnum(v):
        raise OpError("E_ARG", f"{where}: '{key}' must be a number", where)
    v = float(v)
    if lo is not None and (v < lo or (lo_open and v == lo)):
        raise OpError("E_ARG", f"{where}: '{key}' = {v} must be {'above' if lo_open else 'at least'} {lo}", where)
    if hi is not None and v > hi:
        raise OpError("E_ARG", f"{where}: '{key}' = {v} must be at most {hi}", where)
    return v


def _int(args, key, default, lo, hi, where):
    v = args.get(key, default)
    if not _isnum(v) or v != int(v):
        raise OpError("E_ARG", f"{where}: '{key}' must be a whole number", where)
    v = int(v)
    if not lo <= v <= hi:
        raise OpError("E_ARG", f"{where}: '{key}' = {v} is outside {lo}..{hi}", where)
    return v


def _vec(v, n, key, where, positive=False):
    if not isinstance(v, (list, tuple)) or len(v) != n or not all(_isnum(x) for x in v):
        raise OpError("E_ARG", f"{where}: '{key}' must be {n} numbers", where)
    if positive and not all(x > 0 for x in v):
        raise OpError("E_ARG", f"{where}: '{key}' must be {n} positive numbers (metres)", where)
    return [float(x) for x in v]


def _choice(args, key, default, choices, where):
    v = args.get(key, default)
    if v not in choices:
        raise OpError("E_ARG", f"{where}: '{key}' must be one of {sorted(choices)}", where)
    return v


def _profile(args, where, need_closed=None):
    p = args.get("profile")
    if not isinstance(p, dict) or "points" not in p:
        raise OpError("E_ARG", f"{where}: 'profile' must be a 2D profile", where)
    pts = p["points"]
    if not isinstance(pts, list) or len(pts) < 2 or len(pts) > 4096:
        raise OpError("E_ARG", f"{where}: a profile needs 2 to 4096 points", where)
    pts = np.array([_vec(q, 2, "profile point", where) for q in pts], np.float64)
    closed = p.get("closed", True)
    if not isinstance(closed, bool):
        raise OpError("E_ARG", f"{where}: profile 'closed' must be true or false", where)
    if need_closed is not None and closed != need_closed:
        raise OpError("E_ARG", f"{where}: needs a {'closed' if need_closed else 'open'} profile", where)
    if closed and len(pts) < 3:
        raise OpError("E_ARG", f"{where}: a closed profile needs at least 3 points", where)
    d = np.linalg.norm(np.diff(np.concatenate([pts, pts[:1]]) if closed else pts, axis=0), axis=1)
    if np.any(d < 1e-9):
        raise OpError("E_ARG", f"{where}: the profile has two equal points in a row", where)
    return pts, closed


def _signed_area(pts):
    x, y = pts[:, 0], pts[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


# --------------------------------------------------------------------------- bmesh helpers

def new_bm():
    bm = bmesh.new()
    bm.faces.layers.int.new(L_MAT)
    bm.faces.layers.int.new(L_PART)
    bm.faces.layers.int.new(L_BEVEL)
    return bm


def bm_from(verts, faces):
    bm = new_bm()
    vs = [bm.verts.new(tuple(float(c) for c in v)) for v in verts]
    for f in faces:
        bm.faces.new([vs[i] for i in f])
    bm.verts.index_update()
    bm.faces.index_update()
    bm.normal_update()
    return bm


def set_face_int(bm, layer, value, faces=None):
    lay = bm.faces.layers.int.get(layer) or bm.faces.layers.int.new(layer)
    for f in (bm.faces if faces is None else faces):
        f[lay] = value


def bm_to_mesh(bm, name="tmp"):
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    return me


def append_mesh(dst, me):
    """Append a Mesh's geometry to dst; returns the new verts and faces.

    The new elements are found by tag, not by position in the sequence: after an op that frees
    elements (bevel), from_mesh fills the freed slots first, so the new elements are not the last
    ones in iteration order (a bevelled box with .array/.mirror came out scrambled)."""
    for v in dst.verts:
        v.tag = True
    for f in dst.faces:
        f.tag = True
    dst.from_mesh(me)
    new_v = [v for v in dst.verts if not v.tag]
    new_f = [f for f in dst.faces if not f.tag]
    for v in dst.verts:
        v.tag = False
    for f in dst.faces:
        f.tag = False
    dst.verts.ensure_lookup_table()
    dst.faces.ensure_lookup_table()
    return new_v, new_f


def matrix4(m):
    return Matrix([[float(m[i][j]) for j in range(4)] for i in range(4)])


def _cos_sin(deg):
    """Exact for multiples of 90 degrees, so rotate(90, 0, 0) leaves no 1e-8 noise in the vertices."""
    q = deg / 90.0
    if q == int(q):
        return [(1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0)][int(q) % 4]
    r = math.radians(deg)
    return math.cos(r), math.sin(r)


def trs_matrix(at, rot, scale):
    cx, sx = _cos_sin(rot[0])
    cy, sy = _cos_sin(rot[1])
    cz, sz = _cos_sin(rot[2])
    rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], np.float64)
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], np.float64)
    rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], np.float64)
    r = rz @ ry @ rx                                    # Blender XYZ Euler: X first, then Y, then Z
    m = np.eye(4)
    m[:3, :3] = r @ np.diag(scale)
    m[:3, 3] = at
    return m


def transform(bm, m, verts=None, faces=None):
    """Apply a 4x4 numpy matrix; a mirroring matrix also flips the winding so faces stay outward."""
    verts = list(bm.verts) if verts is None else verts
    bmesh.ops.transform(bm, matrix=matrix4(m), verts=verts)
    if np.linalg.det(m[:3, :3]) < 0:
        bmesh.ops.reverse_faces(bm, faces=list(bm.faces) if faces is None else faces)


def bevel_edges(bm, edges, width, segments):
    if not edges or width <= 0:
        return
    bm.verts.index_update()
    verts = sorted({v for e in edges for v in e.verts}, key=lambda v: v.index)
    res = bmesh.ops.bevel(bm, geom=list(edges) + verts, offset=width, offset_type="OFFSET",
                          segments=segments, profile=0.5, affect="EDGES", clamp_overlap=True)
    set_face_int(bm, L_BEVEL, 1, res.get("faces", []))
    bm.verts.index_update()
    bm.faces.index_update()


def sharp_edges_of(bm, angle_deg):
    lim = math.radians(angle_deg) - 1e-6
    bm.normal_update()
    bm.edges.index_update()
    return [e for e in bm.edges if len(e.link_faces) == 2 and e.calc_face_angle(0.0) >= lim]


def via_modifier(bm, kind, setup, other=None):
    """Evaluate one modifier on bm (and an operand mesh for booleans); return the result as a new bmesh.
    bm and other are freed."""
    me = bm_to_mesh(bm, "op")
    bm.free()
    ob = bpy.data.objects.new("op", me)
    bpy.context.scene.collection.objects.link(ob)
    obj_other = None
    if other is not None:
        me2 = bm_to_mesh(other, "operand")
        other.free()
        obj_other = bpy.data.objects.new("operand", me2)
        bpy.context.scene.collection.objects.link(obj_other)
    mod = ob.modifiers.new("m", kind)
    setup(mod, obj_other)
    dg = bpy.context.evaluated_depsgraph_get()
    out = bpy.data.meshes.new_from_object(ob.evaluated_get(dg), depsgraph=dg)
    res = new_bm()
    res.from_mesh(out)
    bpy.data.objects.remove(ob, do_unlink=True)
    bpy.data.meshes.remove(me)
    bpy.data.meshes.remove(out)
    if obj_other is not None:
        m2 = obj_other.data
        bpy.data.objects.remove(obj_other, do_unlink=True)
        bpy.data.meshes.remove(m2)
    res.verts.index_update()
    res.faces.index_update()
    return res


# --------------------------------------------------------------------------- primitives

ANCHORS = {"center", "bottom_center", "top_center", "min_corner"}


def anchor_offset(anchor, lo, hi):
    """Translation that puts the anchor point of the box [lo, hi] at the origin."""
    lo, hi = np.asarray(lo, np.float64), np.asarray(hi, np.float64)
    c = (lo + hi) / 2
    if anchor == "center":
        p = c
    elif anchor == "bottom_center":
        p = np.array([c[0], c[1], lo[2]])
    elif anchor == "top_center":
        p = np.array([c[0], c[1], hi[2]])
    else:
        p = lo
    return -p


def translate(bm, off):
    off = np.asarray(off, np.float64) + 0.0          # -0.0 -> 0.0
    if np.any(off != 0):
        m = np.eye(4)
        m[:3, 3] = off
        transform(bm, m)


def prim_box(a, w):
    size = _vec(a.get("size", [1, 1, 1]), 3, "size", w, positive=True)
    anchor = _choice(a, "anchor", "center", ANCHORS, w)
    bevel = _num(a, "bevel", 0.0, 0.0, None, w)
    segments = _int(a, "segments", 2, 1, 16, w)
    if bevel >= min(size) / 2:
        raise OpError("E_ARG", f"{w}: bevel {bevel} must be less than half the smallest side ({min(size) / 2})", w)
    x, y, z = (s / 2 for s in size)
    verts = [[-x, -y, -z], [x, -y, -z], [x, y, -z], [-x, y, -z],
             [-x, -y, z], [x, -y, z], [x, y, z], [-x, y, z]]
    faces = [[0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]]
    bm = bm_from(verts, faces)
    if bevel > 0:
        bevel_edges(bm, list(bm.edges), bevel, segments)
    translate(bm, anchor_offset(anchor, [-x, -y, -z], [x, y, z]))
    return bm


def _ring(r, z, n):
    out = []
    for i in range(n):
        c, s = _cos_sin(360.0 * i / n)
        out.append([r * c, r * s, z])
    return out


def prim_cylinder(a, w):
    r = _num(a, "radius", 0.5, 0.0, None, w, lo_open=True)
    hgt = _num(a, "height", 1.0, 0.0, None, w, lo_open=True)
    n = _int(a, "segments", 32, 3, MAX_SEGMENTS, w)
    anchor = _choice(a, "anchor", "bottom_center", ANCHORS, w)
    bevel = _num(a, "bevel", 0.0, 0.0, None, w)
    bseg = _int(a, "bevel_segments", 2, 1, 16, w)
    if bevel > 0 and bevel >= min(r, hgt / 2):
        raise OpError("E_ARG", f"{w}: bevel {bevel} must be less than the radius and half the height", w)
    verts = _ring(r, 0.0, n) + _ring(r, hgt, n)
    faces = [[i, (i + 1) % n, n + (i + 1) % n, n + i] for i in range(n)]
    faces.append(list(range(n, 2 * n)))
    faces.append(list(range(n - 1, -1, -1)))
    bm = bm_from(verts, faces)
    if bevel > 0:
        bevel_edges(bm, sharp_edges_of(bm, 30.0), bevel, bseg)
    translate(bm, anchor_offset(anchor, [-r, -r, 0], [r, r, hgt]))
    return bm


def prim_sphere(a, w):
    r = _num(a, "radius", 0.5, 0.0, None, w, lo_open=True)
    n = _int(a, "segments", 32, 3, MAX_SEGMENTS, w)
    rings = _int(a, "rings", 16, 2, MAX_SEGMENTS, w)
    anchor = _choice(a, "anchor", "center", ANCHORS, w)
    # own UV sphere (poles on Z), so the vertex order is ours and not a Blender default
    verts = [[0.0, 0.0, -r]]
    for j in range(1, rings):
        c, s = _cos_sin(-90.0 + 180.0 * j / rings)
        verts += _ring(r * c, r * s, n)
    verts.append([0.0, 0.0, r])
    top = len(verts) - 1

    def at(j, i):
        return 1 + (j - 1) * n + (i % n)

    faces = []
    for i in range(n):
        faces.append([0, at(1, i + 1), at(1, i)])
        for j in range(1, rings - 1):
            faces.append([at(j, i), at(j, i + 1), at(j + 1, i + 1), at(j + 1, i)])
        faces.append([at(rings - 1, i), at(rings - 1, i + 1), top])
    bm = bm_from(verts, faces)
    translate(bm, anchor_offset(anchor, [-r] * 3, [r] * 3))
    return bm


def prim_plane(a, w):
    size = _vec(a.get("size", [1, 1]), 2, "size", w, positive=True)
    anchor = _choice(a, "anchor", "center", ANCHORS, w)
    x, y = size[0] / 2, size[1] / 2
    bm = bm_from([[-x, -y, 0], [x, -y, 0], [x, y, 0], [-x, y, 0]], [[0, 1, 2, 3]])
    translate(bm, anchor_offset(anchor, [-x, -y, 0], [x, y, 0]))
    return bm


def prim_lathe(a, w):
    pts, closed = _profile(a, w)
    n = _int(a, "segments", 32, 3, MAX_SEGMENTS, w)
    angle = _num(a, "angle", 360.0, 0.0, 360.0, w, lo_open=True)
    if np.any(pts[:, 0] < 0):
        raise OpError("E_ARG", f"{w}: lathe profile points need radius (x) >= 0", w)
    # orientation: the profile, closed along the axis if it is open, must run counter-clockwise in (r, z)
    loop = pts if closed else np.concatenate([pts, [[0.0, pts[-1, 1]], [0.0, pts[0, 1]]]])
    area = _signed_area(loop)
    if abs(area) < 1e-12:
        raise OpError("E_ARG", f"{w}: the lathe profile encloses no area", w)
    if area < 0:
        pts = pts[::-1].copy()
    full = angle >= 360.0
    n_rings = n if full else n + 1
    verts, idx = [], []
    for (rr, z) in pts:
        if rr <= 1e-9:
            idx.append([len(verts)] * n_rings)
            verts.append([0.0, 0.0, z])
        else:
            row = []
            for k in range(n_rings):
                c, s = _cos_sin(angle * k / n)
                row.append(len(verts))
                verts.append([rr * c, rr * s, z])
            idx.append(row)
    m = len(pts)
    faces = []
    for i in range(m if closed else m - 1):
        i2 = (i + 1) % m
        for k in range(n):
            k2 = (k + 1) % n_rings
            f = []
            for v in (idx[i][k], idx[i][k2], idx[i2][k2], idx[i2][k]):
                if v not in f:
                    f.append(v)
            if len(f) >= 3:
                faces.append(f)
    return bm_from(verts, faces)


def prim_extrude(a, w):
    pts, _ = _profile(a, w, need_closed=True)
    depth = _num(a, "depth", None, 0.0, None, w, lo_open=True)
    area = _signed_area(pts)
    if abs(area) < 1e-12:
        raise OpError("E_ARG", f"{w}: the profile encloses no area", w)
    if area < 0:
        pts = pts[::-1].copy()
    n = len(pts)
    verts = [[x, y, 0.0] for x, y in pts] + [[x, y, depth] for x, y in pts]
    faces = [[i, (i + 1) % n, n + (i + 1) % n, n + i] for i in range(n)]
    faces.append(list(range(n, 2 * n)))
    faces.append(list(range(n - 1, -1, -1)))
    return bm_from(verts, faces)


def _fillet_path(p, radius, arc_segments):
    if radius <= 0 or len(p) < 3:
        return p
    out = [p[0]]
    for i in range(1, len(p) - 1):
        a, b, c = p[i - 1], p[i], p[i + 1]
        u, v = a - b, c - b
        lu, lv = np.linalg.norm(u), np.linalg.norm(v)
        u, v = u / lu, v / lv
        theta = math.acos(float(np.clip(np.dot(u, v), -1, 1)))     # interior angle at the corner
        if theta > math.pi - 1e-6 or theta < 1e-6:                    # straight (or reversed): no fillet
            out.append(b)
            continue
        t = min(radius / math.tan(theta / 2), lu * 0.5, lv * 0.5)
        r_eff = t * math.tan(theta / 2)
        p0, p1 = b + u * t, b + v * t
        bis = (u + v) / np.linalg.norm(u + v)
        centre = b + bis * (r_eff / math.sin(theta / 2))
        e0, e1 = p0 - centre, p1 - centre
        sweep = math.acos(float(np.clip(np.dot(e0, e1) / (np.linalg.norm(e0) * np.linalg.norm(e1)), -1, 1)))
        for k in range(arc_segments + 1):
            s = k / arc_segments
            out.append(centre + (math.sin((1 - s) * sweep) * e0 + math.sin(s * sweep) * e1) / math.sin(sweep))
    out.append(p[-1])
    return np.array(out)


def prim_sweep(a, w):
    pts, _ = _profile(a, w, need_closed=True)
    if _signed_area(pts) < 0:
        pts = pts[::-1].copy()
    path = a.get("path")
    if not isinstance(path, list) or len(path) < 2 or len(path) > 4096:
        raise OpError("E_ARG", f"{w}: 'path' needs 2 to 4096 points", w)
    path = np.array([_vec(q, 3, "path point", w) for q in path], np.float64)
    if np.any(np.linalg.norm(np.diff(path, axis=0), axis=1) < 1e-9):
        raise OpError("E_ARG", f"{w}: the path has two equal points in a row", w)
    fillet = _num(a, "fillet", 0.0, 0.0, None, w)
    arc = _int(a, "fillet_segments", 4, 1, 32, w)
    path = _fillet_path(path, fillet, arc)
    seg = np.diff(path, axis=0)
    lens = np.linalg.norm(seg, axis=1)
    keep = np.concatenate([[True], lens >= 1e-9])
    path = path[keep]
    seg = np.diff(path, axis=0)
    d = seg / np.linalg.norm(seg, axis=1)[:, None]
    # first frame: N is the world axis least aligned with the first direction, made perpendicular
    t0 = d[0]
    ax = np.eye(3)[int(np.argmin(np.abs(t0)))]
    n0 = ax - t0 * np.dot(ax, t0)
    n0 /= np.linalg.norm(n0)
    b0 = np.cross(t0, n0)
    rings = [path[0] + pts[:, 0:1] * n0 + pts[:, 1:2] * b0]
    for i in range(1, len(path)):
        # project the previous ring along the segment onto the bisector plane at path[i] (exact mitre)
        dirv = d[i - 1]
        normal = d[i - 1] + d[i] if i < len(d) else d[i - 1]
        nl = np.linalg.norm(normal)
        if nl < 1e-6:
            raise OpError("E_ARG", f"{w}: the path turns back on itself at point {i}", w)
        normal = normal / nl
        s = ((path[i] - rings[-1]) @ normal) / float(np.dot(dirv, normal))
        rings.append(rings[-1] + s[:, None] * dirv)
    m = len(pts)
    verts = np.concatenate(rings)
    faces = []
    for i in range(len(rings) - 1):
        o, o2 = i * m, (i + 1) * m
        for j in range(m):
            j2 = (j + 1) % m
            faces.append([o + j, o + j2, o2 + j2, o2 + j])
    last = (len(rings) - 1) * m
    faces.append(list(range(m - 1, -1, -1)))
    faces.append(list(range(last, last + m)))
    return bm_from(verts, faces)


PRIMITIVES = {
    "box": prim_box,
    "cylinder": prim_cylinder,
    "sphere": prim_sphere,
    "plane": prim_plane,
    "lathe": prim_lathe,
    "extrude": prim_extrude,
    "sweep": prim_sweep,
}
COMBINERS = {"bevel": 1, "subdivide": 1, "boolean": 2}


# --------------------------------------------------------------------------- shape tree

class Builder:
    def __init__(self, edge_angle):
        self.edge_angle = edge_angle
        self.materials = []

    def mat_index(self, name):
        if name not in self.materials:
            self.materials.append(name)
        return self.materials.index(name)

    def shape(self, rec, where, depth=0):
        if depth > MAX_DEPTH:
            raise OpError("E_ARG", f"{where}: shapes nested more than {MAX_DEPTH} deep", where)
        if not isinstance(rec, dict):
            raise OpError("E_ARG", f"{where}: a shape must be an object", where)
        op = rec.get("op")
        args = rec.get("args") or {}
        if not isinstance(args, dict):
            raise OpError("E_ARG", f"{where}: 'args' must be an object", where)
        w = f"{where}: {op}" if isinstance(op, str) else where
        if op in PRIMITIVES:
            mat = rec.get("material") or "default"
            if not isinstance(mat, str):
                raise OpError("E_ARG", f"{w}: material must be a name", where)
            bm = PRIMITIVES[op](args, w)
            set_face_int(bm, L_MAT, self.mat_index(mat))
        elif op in COMBINERS:
            inputs = rec.get("inputs") or []
            need = COMBINERS[op]
            if not isinstance(inputs, list) or len(inputs) != need:
                raise OpError("E_ARG", f"{w}: needs {need} input shape{'s' if need > 1 else ''}", where)
            subs = []
            try:
                for s in inputs:
                    subs.append(self.shape(s, where, depth + 1))
            except Exception:
                for s in subs:
                    s.free()
                raise
            bm = getattr(self, "op_" + op)(args, w, *subs)
        else:
            raise OpError("E_ARG", f"{where}: unknown shape op {op!r}", where)
        try:
            self.apply_transforms(bm, rec, w)
            if len(bm.faces) == 0:
                raise OpError("E_GEOMETRY", f"{w}: the shape has no faces", where)
        except Exception:
            bm.free()
            raise
        return bm

    def apply_transforms(self, bm, rec, w):
        xf = rec.get("xf") or {}
        at = _vec(xf.get("at", [0, 0, 0]), 3, "at", w)
        rot = _vec(xf.get("rotate", [0, 0, 0]), 3, "rotate", w)
        sc = _vec(xf.get("scale", [1, 1, 1]), 3, "scale", w)
        if any(abs(s) < 1e-9 for s in sc):
            raise OpError("E_ARG", f"{w}: scale cannot be 0", w)
        if at != [0, 0, 0] or rot != [0, 0, 0] or sc != [1, 1, 1]:
            transform(bm, trs_matrix(at, rot, sc))
        for p in rec.get("post") or []:
            kind = p.get("op") if isinstance(p, dict) else None
            if kind == "array":
                count = _int(p, "count", 2, 1, MAX_COPIES, w)
                step = np.array(_vec(p.get("step", [0, 0, 0]), 3, "step", w))
                self.copies(bm, [self._tr(step * k) for k in range(1, count)])
            elif kind == "mirror":
                axes = p.get("axes")
                if not isinstance(axes, str) or not axes or any(c not in "xyz" for c in axes) \
                        or len(set(axes)) != len(axes):
                    raise OpError("E_ARG", f"{w}: mirror axes must be letters from 'xyz'", w)
                ctr = np.array(_vec(p.get("center", [0, 0, 0]), 3, "center", w))
                for c in axes:
                    m = np.eye(4)
                    k = "xyz".index(c)
                    m[k, k] = -1.0
                    m[k, 3] = 2.0 * ctr[k]          # the plane through center, not the world origin
                    self.copies(bm, [m])
            elif kind == "radial":
                count = _int(p, "count", 2, 1, MAX_COPIES, w)
                axis = p.get("axis", "z")
                if axis not in ("x", "y", "z"):
                    raise OpError("E_ARG", f"{w}: radial axis must be 'x', 'y' or 'z'", w)
                ctr = np.array(_vec(p.get("center", [0, 0, 0]), 3, "center", w))
                step = _num(p, "step", 360.0 / count, -360.0, 360.0, w)
                mats = []
                for k in range(1, count):
                    rot = [0.0, 0.0, 0.0]
                    rot["xyz".index(axis)] = step * k
                    r = trs_matrix([0, 0, 0], rot, [1, 1, 1])
                    t0, t1 = self._tr(-ctr), self._tr(ctr)
                    mats.append(t1 @ r @ t0)
                self.copies(bm, mats)
            else:
                raise OpError("E_ARG", f"{w}: unknown transform {kind!r}", w)
            if len(bm.faces) > MAX_FACES:
                raise OpError("E_ARG", f"{w}: more than {MAX_FACES} faces after array/mirror/radial", w)

    @staticmethod
    def _tr(v):
        m = np.eye(4)
        m[:3, 3] = v
        return m

    @staticmethod
    def copies(bm, mats):
        """Keep bm's geometry and append one transformed copy per matrix."""
        me = bm_to_mesh(bm, "copy")
        try:
            for m in mats:
                vs, fs = append_mesh(bm, me)
                transform(bm, m, verts=vs, faces=fs)
        finally:
            bpy.data.meshes.remove(me)
        bm.verts.index_update()
        bm.faces.index_update()

    # combiners -----------------------------------------------------------

    def op_bevel(self, a, w, bm):
        width = _num(a, "width", None, 0.0, None, w, lo_open=True)
        segments = _int(a, "segments", 2, 1, 16, w)
        angle = _num(a, "angle", 30.0, 1.0, 179.0, w)
        bevel_edges(bm, sharp_edges_of(bm, angle), width, segments)
        return bm

    def op_subdivide(self, a, w, bm):
        levels = _int(a, "levels", 1, 1, 4, w)
        smooth = a.get("smooth", True)
        if not isinstance(smooth, bool):
            raise OpError("E_ARG", f"{w}: smooth must be true or false", w)
        if len(bm.faces) * 4 ** levels > MAX_FACES:
            raise OpError("E_ARG", f"{w}: subdivision would make more than {MAX_FACES} faces", w)

        def setup(mod, _):
            mod.subdivision_type = "CATMULL_CLARK" if smooth else "SIMPLE"
            mod.levels = levels
            mod.render_levels = levels
            mod.quality = 3
            mod.use_limit_surface = True

        return via_modifier(bm, "SUBSURF", setup)

    def op_boolean(self, a, w, bm_a, bm_b):
        operation = _choice(a, "operation", "difference", {"difference", "union", "intersect"}, w)
        solver = _choice(a, "solver", "manifold", {"manifold", "exact", "float"}, w)

        def setup(mod, other):
            mod.operation = operation.upper()
            mod.object = other
            mod.solver = solver.upper()

        res = via_modifier(bm_a, "BOOLEAN", setup, other=bm_b)
        if len(res.faces) == 0:
            res.free()
            raise OpError("E_GEOMETRY", f"{w}: the boolean {operation} left nothing (do the shapes overlap, "
                                        "and are both closed?)", w)
        return res


# --------------------------------------------------------------------------- freeze

def bevel_groups(bm, angle_deg):
    """Union-find over sharp edges (internals 6 sharp_group): the two opposite sharp rails of a bevel quad
    belong to one strip, so the bake can treat a bevel strip as one edge group; and sharp edges that continue
    through a vertex with a turn under 30 degrees are one feature line (a lathe rim). Keyed by sorted vertex
    pairs, which triangulation does not change."""
    lay = bm.faces.layers.int.get(L_BEVEL)
    parent = {}

    def find(x):
        root = x
        while parent.get(root, root) != root:
            root = parent[root]
        while parent.get(x, x) != root:
            parent[x], x = root, parent[x]
        return root

    lim = math.radians(angle_deg) - 1e-6
    bm.verts.index_update()
    bm.edges.index_update()
    bm.normal_update()

    def sharp(e):
        return len(e.link_faces) == 2 and e.calc_face_angle(0.0) >= lim

    for f in bm.faces:
        if lay is None or f[lay] != 1 or len(f.loops) != 4:
            continue
        ls = list(f.loops)
        for i in (0, 1):
            e1, e2 = ls[i].edge, ls[i + 2].edge
            if not (sharp(e1) and sharp(e2)):
                continue
            d1 = e1.verts[1].co - e1.verts[0].co
            d2 = e2.verts[1].co - e2.verts[0].co
            if d1.length < 1e-12 or d2.length < 1e-12:
                continue
            if abs(d1.normalized().dot(d2.normalized())) < 0.999:
                continue
            k1 = tuple(sorted((e1.verts[0].index, e1.verts[1].index)))
            k2 = tuple(sorted((e2.verts[0].index, e2.verts[1].index)))
            r1, r2 = find(k1), find(k2)
            if r1 != r2:
                parent[max(r1, r2)] = min(r1, r2)
    # a feature line continues through a vertex (a lathe rim or a cylinder's bevelled rim is many short edges
    # in a ring): join two sharp edges that meet at a vertex and turn by less than 30 degrees
    cont = math.cos(math.radians(30.0))
    for v in bm.verts:
        rails = [e for e in v.link_edges if sharp(e)]
        if len(rails) < 2:
            continue
        rails.sort(key=lambda e: e.index)
        for i in range(len(rails)):
            for j in range(i + 1, len(rails)):
                e1, e2 = rails[i], rails[j]
                d1 = e1.other_vert(v).co - v.co
                d2 = e2.other_vert(v).co - v.co
                if d1.length < 1e-12 or d2.length < 1e-12:
                    continue
                if d1.normalized().dot(d2.normalized()) > -cont:
                    continue
                k1 = tuple(sorted((e1.verts[0].index, e1.verts[1].index)))
                k2 = tuple(sorted((e2.verts[0].index, e2.verts[1].index)))
                r1, r2 = find(k1), find(k2)
                if r1 != r2:
                    parent[max(r1, r2)] = min(r1, r2)
    return find


def freeze(me, edge_angle, group_of):
    """Frozen-mesh arrays (internals 6) and topology statistics."""
    me.calc_loop_triangles()
    n_corners = len(me.loops)
    corner_vert = np.empty(n_corners, np.int64)
    me.loops.foreach_get("vertex_index", corner_vert)
    co32 = np.empty(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get("co", co32)
    co32 = co32.reshape(-1, 3)
    co = co32.astype(np.float64)
    cn = np.empty(n_corners * 3, np.float32)
    me.corner_normals.foreach_get("vector", cn)
    cn = cn.reshape(-1, 3)

    nt = len(me.loop_triangles)
    tri_corners = np.empty(nt * 3, np.int64)
    me.loop_triangles.foreach_get("loops", tri_corners)
    tri_corners = tri_corners.reshape(-1, 3)
    tri_poly = np.empty(nt, np.int64)
    me.loop_triangles.foreach_get("polygon_index", tri_poly)

    # split vertices: unique (vertex index, quantised normal); positions stay exact
    key = np.concatenate([corner_vert[:, None].astype(np.float64), np.round(cn.astype(np.float64), 5) + 0.0], 1)
    uniq, inverse = np.unique(key, axis=0, return_inverse=True)
    inverse = inverse.reshape(-1)
    first = np.zeros(len(uniq), np.int64)
    first[inverse[::-1]] = np.arange(n_corners)[::-1]
    position = co32[corner_vert[first]]
    normal = cn[first]
    tris = inverse[tri_corners].astype(np.uint32)

    n_poly = len(me.polygons)

    def face_attr(name):
        a = me.attributes.get(name)
        out = np.zeros(n_poly, np.int64)
        if a is not None and a.domain == "FACE" and n_poly:
            buf = np.empty(n_poly, np.int32)
            a.data.foreach_get("value", buf)
            out = buf.astype(np.int64)
        return out

    part = face_attr(L_PART)[tri_poly]
    mat = face_attr(L_MAT)[tri_poly]

    # triangle geometry in float64 on the welded vertices
    tv = corner_vert[tri_corners]                       # T x 3 source vertex ids
    a, b, c = co[tv[:, 0]], co[tv[:, 1]], co[tv[:, 2]]
    cr = np.cross(b - a, c - a)
    area2 = np.linalg.norm(cr, axis=1)
    tn = cr / np.where(area2 > 0, area2, 1.0)[:, None]
    centroid = (a + b + c) / 3

    # edges of the welded triangle mesh
    e = np.sort(np.concatenate([tv[:, [0, 1]], tv[:, [1, 2]], tv[:, [2, 0]]]), axis=1)
    e_tri = np.concatenate([np.arange(nt)] * 3)
    order = np.lexsort((e_tri, e[:, 1], e[:, 0]))
    e, e_tri = e[order], e_tri[order]
    ukeys, start, counts = np.unique(e, axis=0, return_index=True, return_counts=True)
    two = counts == 2
    mk, f1, f2 = ukeys[two], e_tri[start[two]], e_tri[start[two] + 1]
    dots = np.einsum("ij,ij->i", tn[f1], tn[f2])
    sharp = dots <= math.cos(math.radians(edge_angle)) + 1e-9
    sk, s1, s2 = mk[sharp], f1[sharp], f2[sharp]
    convex = np.einsum("ij,ij->i", centroid[s2] - co[sk[:, 0]], tn[s1]) < 0

    groups = np.empty(len(sk), np.uint32)
    seen = {}
    for i, (v0, v1) in enumerate(sk.tolist()):
        root = group_of((v0, v1))
        groups[i] = seen.setdefault(root, len(seen))

    arrays = {
        "position": position.astype(np.float32),
        "normal": normal.astype(np.float32),
        "triangles": tris,
        "tri_part": part.astype(np.uint32),
        "tri_material": mat.astype(np.uint32),
        "sharp_segments": np.concatenate([co32[sk[:, 0]], co32[sk[:, 1]]], 1).astype(np.float32).reshape(-1, 6),
        "sharp_convex": convex.astype(np.uint32),
        "sharp_part": part[s1].astype(np.uint32),
        "sharp_normals": np.concatenate([tn[s1], tn[s2]], 1).astype(np.float32).reshape(-1, 6),
        "sharp_group": groups,
    }
    stats = {
        "boundary_edges": int(np.sum(counts == 1)),
        "nonmanifold_edges": int(np.sum(counts > 2)),
        "degenerate_triangles": int(np.sum(area2 < 1e-12)),
        "source_vertices": len(me.vertices),
        "sharp_groups": len(seen),
    }
    stats["manifold"] = stats["boundary_edges"] == 0 and stats["nonmanifold_edges"] == 0
    return arrays, stats


def write_arrays(job_dir, arrays):
    os.makedirs(job_dir, exist_ok=True)
    out = {}
    for name, a in arrays.items():
        np.save(os.path.join(job_dir, name + ".npy"), np.ascontiguousarray(a), allow_pickle=False)
        out[name] = {"file": name + ".npy", "dtype": str(a.dtype), "shape": list(a.shape)}
    return out


def finish(bm, edge_angle, parts, materials, job_dir):
    """Triangulate, set normals, freeze. Frees bm."""
    try:
        if len(bm.faces) == 0:
            raise OpError("E_GEOMETRY", "the mesh has no faces")
        bm.verts.index_update()
        group_of = bevel_groups(bm, edge_angle)
        bmesh.ops.triangulate(bm, faces=list(bm.faces), quad_method="BEAUTY", ngon_method="BEAUTY")
        if len(bm.faces) > MAX_FACES:
            raise OpError("E_ARG", f"the mesh has more than {MAX_FACES} triangles")
        bm.normal_update()
        me = bm_to_mesh(bm, "frozen")
    finally:
        bm.free()
    me.shade_smooth()
    me.set_sharp_from_angle(angle=math.radians(edge_angle))
    arrays, stats = freeze(me, edge_angle, group_of)
    bpy.data.meshes.remove(me)
    header = {"frozen_mesh": FROZEN_MESH_VERSION, "units": "m", "up": "+Z", "handedness": "right",
              "winding": "ccw", "edge_angle_deg": edge_angle,
              "counts": {"V": int(len(arrays["position"])), "T": int(len(arrays["triangles"])),
                         "E": int(len(arrays["sharp_convex"]))},
              "parts": parts, "materials": materials, "blender": bpy.app.version_string}
    result = {"mesh": header, "stats": stats, "vertices": header["counts"]["V"],
              "triangles": header["counts"]["T"], "sharp_edges": header["counts"]["E"]}
    return result, write_arrays(job_dir, arrays)


# --------------------------------------------------------------------------- ops

def op_ping(args, job_dir):
    return {"pong": True}, {}


def op_version(args, job_dir):
    return {"blender": list(bpy.app.version), "blender_string": bpy.app.version_string,
            "python": sys.version.split()[0], "numpy": np.__version__, "protocol": PROTOCOL_VERSION,
            "frozen_mesh": FROZEN_MESH_VERSION, "ops": sorted(OPS)}, {}


def op_reset(args, job_dir):
    reset_scene()
    return {"datablocks": datablock_counts()}, {}


def op_build_bevel_box(args, job_dir):
    """The smallest build there is: one bevelled box."""
    rec = {"op": "box", "args": {"size": args.get("size", [1, 1, 1]), "bevel": args.get("bevel", 0.05),
                                 "segments": args.get("segments", 2)}}
    return op_build({"parts": [{"name": "box", "shape": rec}]}, job_dir)


def op_build(args, job_dir):
    if job_dir is None:
        raise OpError("E_ARG", "build needs a 'job' id")
    edge_angle = _num(args, "edge_angle", DEFAULT_EDGE_ANGLE, 1.0, 179.0, "mesh")
    parts = args.get("parts")
    if not isinstance(parts, list) or not parts:
        raise OpError("E_ARG", "mesh: 'parts' must be a non-empty list")
    if len(parts) > 4096:
        raise OpError("E_ARG", "mesh: more than 4096 parts")
    b = Builder(edge_angle)
    names = []
    final = new_bm()
    try:
        for pi, p in enumerate(parts):
            if not isinstance(p, dict) or not isinstance(p.get("name"), str) or not p["name"]:
                raise OpError("E_ARG", f"part {pi}: needs a name")
            name = p["name"]
            if name in names:
                raise OpError("E_ARG", f"part '{name}' is listed twice", name)
            names.append(name)
            try:
                bm = b.shape(p.get("shape"), name)
            except OpError as e:
                e.where = name                     # the client maps errors to the part's span by name
                raise
            set_face_int(bm, L_PART, pi)
            me = bm_to_mesh(bm, "part")
            bm.free()
            append_mesh(final, me)
            bpy.data.meshes.remove(me)
            if len(final.faces) > MAX_FACES:
                raise OpError("E_ARG", f"the mesh has more than {MAX_FACES} faces")
    except Exception:
        final.free()
        raise
    return finish(final, edge_angle, names, b.materials, job_dir)


def op_shutdown(args, job_dir):
    return {"bye": True}, {}


# --------------------------------------------------------------------------- bakes

AO_UNBAKED = -1.0          # texels Cycles did not write keep this value (the client fills them, docs/mesh-bake.md)
MAX_BAKE_SIZE = 4096
MAX_BAKE_SAMPLES = 4096


def _load_input(job_dir, name, dtype, ncols=None):
    """An input array the client wrote into the job folder (internals 5.4): plain file name, checked dtype."""
    if not isinstance(name, str) or "/" in name or ".." in name or not name.endswith(".npy"):
        raise OpError("E_ARG", f"input file name {name!r} must be a plain .npy name in the job folder")
    path = os.path.join(job_dir, name)
    if not os.path.isfile(path):
        raise OpError("E_ARG", f"input {name} is missing from the job folder")
    a = np.load(path, allow_pickle=False)
    if a.dtype != np.dtype(dtype):
        raise OpError("E_ARG", f"input {name} must be {dtype}, not {a.dtype}")
    if ncols is not None and (a.ndim != 2 or a.shape[1] != ncols):
        raise OpError("E_ARG", f"input {name} must have shape (n, {ncols}), not {a.shape}")
    if a.dtype.kind == "f" and not np.all(np.isfinite(a)):
        raise OpError("E_ARG", f"input {name} holds NaN or Inf")
    return a


def mesh_from_arrays(name, position, triangles, uv=None, normal=None):
    """A Blender mesh with exactly these triangles, in this order (no welding, no re-triangulation).
    `uv` and `normal` are per vertex; normals become custom split normals."""
    V, T = len(position), len(triangles)
    me = bpy.data.meshes.new(name)
    me.vertices.add(V)
    me.vertices.foreach_set("co", position.astype(np.float32).ravel())
    me.loops.add(3 * T)
    me.loops.foreach_set("vertex_index", triangles.astype(np.int32).ravel())
    me.polygons.add(T)
    me.polygons.foreach_set("loop_start", np.arange(0, 3 * T, 3, dtype=np.int32))
    me.update(calc_edges=True)
    if uv is not None:
        layer = me.uv_layers.new(name="UVMap")
        layer.data.foreach_set("uv", uv[triangles.astype(np.int64)].astype(np.float32).ravel())
    if normal is not None:
        me.shade_smooth()
        me.normals_split_custom_set_from_vertices(normal.astype(np.float32).tolist())
    return me


def op_bake_ao(args, job_dir):
    """Cycles AO of the frozen triangles into their xatlas UVs: CPU device, fixed seed and sample
    count, bake margin 0, float image. Inputs in the job folder: position, normal (V x 3 float32), triangles
    (T x 3 uint32), uv (V x 2 float32, USD convention). Output `ao.npy`: float32 (size, size), row 0 = top
    (internals 3.2); texels Cycles did not bake hold -1."""
    if job_dir is None:
        raise OpError("E_ARG", "bake_ao needs a 'job' id with its input arrays")
    size = _int(args, "size", None, 16, MAX_BAKE_SIZE, "bake_ao")
    samples = _int(args, "samples", 128, 1, MAX_BAKE_SAMPLES, "bake_ao")
    seed = _int(args, "seed", 0, 0, 2 ** 31 - 1, "bake_ao")
    distance = _num(args, "distance", 0.2, 0.0, 1000.0, "bake_ao", lo_open=True)
    threads = _int(args, "threads", 0, 0, 1024, "bake_ao")
    pos = _load_input(job_dir, args.get("position", "position.npy"), np.float32, 3)
    nrm = _load_input(job_dir, args.get("normal", "normal.npy"), np.float32, 3)
    tri = _load_input(job_dir, args.get("triangles", "triangles.npy"), np.uint32, 3)
    uv = _load_input(job_dir, args.get("uv", "uv.npy"), np.float32, 2)
    if not (len(pos) == len(nrm) == len(uv)) or len(tri) == 0 or int(tri.max()) >= len(pos):
        raise OpError("E_ARG", "bake_ao: position, normal and uv need one row per vertex, and triangles must "
                               "index them")
    if len(tri) > MAX_FACES:
        raise OpError("E_ARG", f"bake_ao: more than {MAX_FACES} triangles")

    scene = bpy.context.scene
    made_world = scene.world is None
    if made_world:
        scene.world = bpy.data.worlds.new("patina_bake_world")
    me = mesh_from_arrays("bake", pos, tri, uv, nrm)
    ob = bpy.data.objects.new("bake", me)
    scene.collection.objects.link(ob)
    img = bpy.data.images.new("ao", size, size, alpha=False, float_buffer=True, is_data=True)
    img.pixels.foreach_set(np.full(size * size * 4, AO_UNBAKED, np.float32))
    mat = bpy.data.materials.new("bake")
    mat.use_nodes = True
    node = mat.node_tree.nodes.new("ShaderNodeTexImage")
    node.image = img
    mat.node_tree.nodes.active = node
    me.materials.append(mat)

    r = scene.render
    c = scene.cycles
    r.engine = "CYCLES"
    c.device = "CPU"
    c.samples = samples
    c.seed = seed
    c.use_animated_seed = False
    c.use_adaptive_sampling = False
    c.use_denoising = False
    c.bake_type = "AO"
    r.threads_mode = "FIXED" if threads else "AUTO"
    if threads:
        r.threads = threads
    scene.world.light_settings.distance = distance
    r.bake.margin = 0
    r.bake.use_clear = False
    r.bake.target = "IMAGE_TEXTURES"
    for o in scene.objects:
        o.select_set(o is ob)
    bpy.context.view_layer.objects.active = ob
    try:
        res = bpy.ops.object.bake(type="AO", margin=0, use_clear=False)
        if res != {"FINISHED"}:
            raise OpError("E_OP_FAILED", f"the Cycles bake returned {sorted(res)}")
        px = np.empty(size * size * 4, np.float32)
        img.pixels.foreach_get(px)
    finally:
        if made_world:
            w = scene.world
            scene.world = None
            bpy.data.worlds.remove(w)
    ao = np.ascontiguousarray(px.reshape(size, size, 4)[::-1, :, 0])      # Blender row 0 is the bottom
    if r.bake.use_clear:  # pragma: no cover - set above; guards a silent API change
        raise OpError("E_OP_FAILED", "bake use_clear is on")
    baked = int(np.count_nonzero(ao != AO_UNBAKED))
    result = {"size": size, "samples": samples, "seed": seed, "distance": distance, "device": "CPU",
              "baked_texels": baked, "unbaked_value": AO_UNBAKED, "threads": threads}
    return result, write_arrays(job_dir, {"ao": ao})


MAX_GHOST_POINTS = 4_000_000


def op_read_usd_mesh(args, job_dir):
    """Read one mesh prim of a USD file (a capture ghost) with the pxr that ships with Blender; no bpy.
    Input: the file copied into the job folder (`file`, a plain name). Optional `prim` (absolute path; default:
    the first mesh prim in traversal order). Points are the prim's own local points (`space` "local") or with
    its local-to-world transform applied ("world"). Faces are fan-triangulated. Returns `points` (N x 3
    float32, the file's units), `triangles` (T x 3 uint32) and the stage's upAxis / metersPerUnit."""
    if job_dir is None:
        raise OpError("E_ARG", "read_usd_mesh needs a 'job' id")
    name = args.get("file")
    if not isinstance(name, str) or "/" in name or ".." in name or \
            not name.lower().endswith((".usd", ".usda", ".usdc")):
        raise OpError("E_ARG", f"read_usd_mesh: file {name!r} must be a plain .usd/.usda/.usdc name in the job folder")
    path = os.path.join(job_dir, name)
    if not os.path.isfile(path):
        raise OpError("E_ARG", f"read_usd_mesh: {name} is missing from the job folder")
    space = _choice(args, "space", "local", {"local", "world"}, "read_usd_mesh")
    from pxr import Usd, UsdGeom

    try:
        stage = Usd.Stage.Open(path, Usd.Stage.LoadAll)
    except Exception as e:  # pxr raises Tf.ErrorException for a file it cannot parse
        first = str(e).strip().splitlines()[-1][-300:] if str(e).strip() else type(e).__name__
        raise OpError("E_GEOMETRY", f"{name} is not a USD file pxr can open ({first.strip()})") from None
    if stage is None:
        raise OpError("E_GEOMETRY", f"{name} is not a USD file pxr can open")
    meshes = [p for p in stage.Traverse() if p.IsA(UsdGeom.Mesh)]
    paths = [str(p.GetPath()) for p in meshes]
    want = args.get("prim")
    if want is not None:
        if not isinstance(want, str):
            raise OpError("E_ARG", "read_usd_mesh: prim must be a path string")
        prim = stage.GetPrimAtPath(want)
        if not prim or not prim.IsValid():
            raise OpError("E_GEOMETRY", f"no prim at {want}; mesh prims: {paths[:20]}")
        if not prim.IsA(UsdGeom.Mesh):
            raise OpError("E_GEOMETRY", f"{want} is a {prim.GetTypeName() or 'typeless prim'}, not a Mesh; "
                                        f"mesh prims: {paths[:20]}")
    else:
        if not meshes:
            raise OpError("E_GEOMETRY", f"{name} has no mesh prim")
        prim = meshes[0]
    mesh = UsdGeom.Mesh(prim)
    t = Usd.TimeCode.Default()
    pts_attr = mesh.GetPointsAttr()
    if not pts_attr.HasAuthoredValue() and pts_attr.GetNumTimeSamples():
        t = Usd.TimeCode(pts_attr.GetTimeSamples()[0])
    pts = pts_attr.Get(t)
    counts = mesh.GetFaceVertexCountsAttr().Get(t)
    idx = mesh.GetFaceVertexIndicesAttr().Get(t)
    if pts is None or counts is None or idx is None or len(pts) == 0:
        raise OpError("E_GEOMETRY", f"{prim.GetPath()} has no points or faces")
    if len(pts) > MAX_GHOST_POINTS:
        raise OpError("E_ARG", f"{prim.GetPath()} has more than {MAX_GHOST_POINTS} points")
    P = np.array(pts, np.float64).reshape(-1, 3)
    if space == "world":
        m = np.array(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(t), np.float64)   # row vectors
        P = np.concatenate([P, np.ones((len(P), 1))], 1) @ m
        P = P[:, :3] / P[:, 3:4]
    counts = np.array(counts, np.int64)
    idx = np.array(idx, np.int64)
    if counts.sum() != len(idx) or np.any(counts < 3) or idx.min() < 0 or idx.max() >= len(P):
        raise OpError("E_GEOMETRY", f"{prim.GetPath()} has malformed faces")
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    tris = []
    for s, c in zip(starts.tolist(), counts.tolist()):
        for k in range(1, c - 1):
            tris.append((idx[s], idx[s + k], idx[s + k + 1]))
    orient = mesh.GetOrientationAttr().Get() or "rightHanded"
    T = np.array(tris, np.uint32).reshape(-1, 3)
    if orient == "leftHanded":
        T = T[:, [0, 2, 1]]
    up = UsdGeom.GetStageUpAxis(stage)
    result = {"prim": str(prim.GetPath()), "mesh_prims": paths[:200], "mesh_prim_count": len(paths),
              "up_axis": str(up), "meters_per_unit": float(UsdGeom.GetStageMetersPerUnit(stage)),
              "meters_per_unit_authored": bool(stage.HasAuthoredMetadata("metersPerUnit")),
              "up_axis_authored": bool(stage.HasAuthoredMetadata("upAxis")),
              "orientation": str(orient), "space": space, "points": int(len(P)), "triangles": int(len(T))}
    return result, write_arrays(job_dir, {"points": P.astype(np.float32), "triangles": T})


def op_debug_raise(args, job_dir):
    raise RuntimeError("debug_raise: deliberate failure inside an op")


def op_debug_exit(args, job_dir):
    os._exit(int(args.get("code", 7)))


def op_debug_sleep(args, job_dir):
    time.sleep(float(args.get("seconds", 1.0)))
    return {"slept": True}, {}


OPS = {
    "ping": op_ping,
    "version": op_version,
    "reset": op_reset,
    "build": op_build,
    "build_bevel_box": op_build_bevel_box,
    "bake_ao": op_bake_ao,
    "read_usd_mesh": op_read_usd_mesh,
    "shutdown": op_shutdown,
}
DEBUG_OPS = {"debug_raise": op_debug_raise, "debug_exit": op_debug_exit, "debug_sleep": op_debug_sleep}
NO_RESET = {"ping", "version", "shutdown", "debug_sleep", "debug_exit"}


# --------------------------------------------------------------------------- main loop

def handle(req, jobs_root):
    rid = req.get("id") if isinstance(req, dict) else None
    t0 = time.perf_counter()

    def ms():
        return round((time.perf_counter() - t0) * 1000, 3)

    try:
        if not isinstance(req, dict):
            raise OpError("E_PROTO_JSON", "a request must be a JSON object")
        if req.get("v") != PROTOCOL_VERSION:
            raise OpError("E_PROTO_VERSION", f"protocol {req.get('v')} not supported (want {PROTOCOL_VERSION})")
        op = req.get("op")
        if not isinstance(op, str) or op not in OPS:
            raise OpError("E_OP_UNKNOWN", f"unknown op {op!r}; known: {sorted(OPS)}")
        job_dir = None
        if req.get("job") is not None:
            job = str(req["job"])
            if not job or len(job) > 128 or not job.isascii() \
                    or not job.replace("-", "").replace("_", "").isalnum():
                raise OpError("E_ARG", "job id must be 1-128 characters from A-Z a-z 0-9 - _")
            job_dir = os.path.join(jobs_root, job)
        args = req.get("args") or {}
        if not isinstance(args, dict):
            raise OpError("E_ARG", "'args' must be an object")
        if op not in NO_RESET:
            reset_scene()                      # every job starts from an empty scene
        result, arrays = OPS[op](args, job_dir)
        if op not in NO_RESET:
            reset_scene()                      # and leaves nothing behind
        return {"v": PROTOCOL_VERSION, "id": rid, "ok": True, "result": result, "arrays": arrays,
                "job_dir": job_dir, "ms": ms()}
    except OpError as e:
        try:
            reset_scene()
        except Exception:
            pass
        err = {"code": e.code, "message": str(e)}
        if e.where:
            err["where"] = e.where
        return {"v": PROTOCOL_VERSION, "id": rid, "ok": False, "error": err, "ms": ms()}
    except Exception as e:  # an op bug: report it, keep the worker alive, but clean the scene
        try:
            reset_scene()
        except Exception:
            pass
        return {"v": PROTOCOL_VERSION, "id": rid, "ok": False,
                "error": {"code": "E_OP_FAILED", "message": f"{type(e).__name__}: {e}",
                          "traceback": traceback.format_exc(limit=8)},
                "ms": ms()}


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser(prog="patina-blender-worker")
    ap.add_argument("--socket", required=True)
    ap.add_argument("--jobs-root", required=True)
    ap.add_argument("--parent-pid", type=int, default=os.getppid())
    ap.add_argument("--allow-blender-version", action="store_true")
    ap.add_argument("--debug-ops", action="store_true", help="tests only: debug_raise, debug_exit, debug_sleep")
    a = ap.parse_args(argv)

    pinned = PINNED_SERIES
    test_pin = os.environ.get("PATINA_WORKER_TEST_PIN")          # tests: pretend another series is pinned
    if test_pin:
        pinned = tuple(int(x) for x in test_pin.split("."))[:2]
    if tuple(bpy.app.version[:2]) != pinned and not a.allow_blender_version:
        print(f"patina worker: Blender {bpy.app.version_string} is not the pinned "
              f"{'.'.join(map(str, pinned))}; pass --allow-blender-version to override", file=sys.stderr)
        sys.stderr.flush()
        os._exit(3)
    if a.debug_ops:
        OPS.update(DEBUG_OPS)

    def on_term(signum, frame):
        try:
            os.unlink(a.socket)
        except OSError:
            pass
        os._exit(0)

    signal.signal(signal.SIGTERM, on_term)
    if os.environ.get("PATINA_WORKER_NO_PDEATHSIG") != "1":   # test hook: exercise the pid poll alone
        set_pdeathsig()
    threading.Thread(target=watch_parent, args=(a.parent_pid, a.socket), daemon=True).start()

    if os.path.exists(a.socket):
        os.unlink(a.socket)
    old = os.umask(0o177)                       # socket file mode 0600
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        srv.bind(a.socket)
    finally:
        os.umask(old)
    os.chmod(a.socket, 0o600)
    srv.listen(1)
    print(f"patina worker ready on {a.socket}", flush=True)
    try:
        while True:
            conn, _ = srv.accept()
            with conn:
                while True:
                    try:
                        req = recv_msg(conn)
                    except OpError as e:
                        send_msg(conn, {"v": PROTOCOL_VERSION, "id": None, "ok": False,
                                        "error": {"code": e.code, "message": str(e)}})
                        break
                    if req is None:
                        break
                    resp = handle(req, a.jobs_root)
                    send_msg(conn, resp)
                    if isinstance(req, dict) and req.get("op") == "shutdown":
                        return
    finally:
        srv.close()
        try:
            os.unlink(a.socket)
        except OSError:
            pass


main()
