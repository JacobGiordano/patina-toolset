"""3D contact sheet of a mesh (docs/mesh-bake.md).

    from patina.preview import mesh3d
    img = mesh3d.render_views(scene, mode="clay", width=1536).image    # PIL image: six views + labels

Six views (front, right, back, top, two three-quarter) of one mode, or ``mode="all"``: one three-quarter view
per mode. Modes:

| mode | shows |
|---|---|
| ``clay`` | grey clay, key + fill light |
| ``wire`` | clay with every triangle edge (plain wire, v1) |
| ``normals`` | the frozen mesh's split normals as ``n * 0.5 + 0.5`` (world space), with the wire |
| ``uv_checker`` | a checker over the atlas (cells of ``atlas / checker`` texels), tinted by u (red) and v (green): stretching, seams and orientation |
| ``parts`` | a colour per part (the ``part_id`` colours of the 2D previews) |
| ``textured`` | a texture on the atlas UVs (a bake map such as AO, or any image), unlit or lit |
| ``uv_layout`` | the atlas itself: islands in their colours, every triangle edge, overlapping texels in red |
| ``ghost`` | clay mesh with the capture ghost as a translucent orange shell and wire, both bounding boxes and both pivots |
| ``material`` | an atlas material: albedo, roughness, metallic, AO and the normal map, decoded in the runtime's per-triangle tangent frame (``genTangSpace``: T from dP/du, B with the mirror sign), lit |
| ``material_normals`` | the same normal map decoded to world space and shown as ``n * 0.5 + 0.5``: a seam or a frame error shows as a colour step |

The two material modes need ``Scene3D.material`` (``patina.tex.atlas.evaluate_asset`` fields); they are
not part of ``mode="all"``.

Every 3D view has a ground grid (0.1 m, 1 m major lines) and an axis gizmo; an optional 1.8 m figure stands
beside the mesh for scale. The front/right/back/top views are orthographic, so sizes read off the grid; the
three-quarter views use a perspective camera. Rendering is a wgpu render pipeline with a depth buffer and
4x MSAA (lavapipe in tests); labels, bounding boxes, pivots and the gizmo are drawn over it with PIL.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

SHADER = Path(__file__).with_name("mesh3d.wgsl")
MODES = ("clay", "wire", "normals", "uv_checker", "parts", "textured", "uv_layout", "ghost")
MATERIAL_MODES = ("material", "material_normals")
VIEWS = ("front", "right", "back", "top", "three_quarter_front", "three_quarter_back")
VIEW_TITLES = {"front": "front (-Y)", "right": "right (+X)", "back": "back (+Y)", "top": "top (+Z)",
               "three_quarter_front": "3/4 front-left", "three_quarter_back": "3/4 back-right"}
M_CLAY, M_NORMALS, M_CHECKER, M_IDS, M_TEX, M_GRID, M_GHOST_FILL, M_WIRE_ONLY, M_UV_ISLANDS, M_MATERIAL, \
    M_MATERIAL_NORMALS = range(11)
SAMPLES = 4
BG = (0.105, 0.11, 0.12)
CLAY = (0.50, 0.50, 0.48)
FIGURE = (0.30, 0.38, 0.52)
GHOST = (1.0, 0.45, 0.08)
FIGURE_HEIGHT = 1.8
STRIDE = 22            # floats per vertex: pos 3, normal 3, uv 2, bary 3, ids 4, pad 1, raw T 3, raw B 3


@dataclass
class Mesh3D:
    """Triangles to draw. ``uv``/``part``/``material``/``island`` may be None (zeros are used)."""
    position: np.ndarray                 # (V, 3)
    triangles: np.ndarray                # (T, 3)
    normal: np.ndarray | None = None     # (V, 3) per vertex; None = flat face normals
    uv: np.ndarray | None = None         # (V, 2) USD convention
    tri_part: np.ndarray | None = None
    tri_material: np.ndarray | None = None
    tri_island: np.ndarray | None = None

    @property
    def lo(self) -> np.ndarray:
        return self.position.astype(np.float64).min(axis=0)

    @property
    def hi(self) -> np.ndarray:
        return self.position.astype(np.float64).max(axis=0)

    @classmethod
    def from_frozen(cls, m) -> "Mesh3D":
        return cls(m.position, m.triangles, m.normal, m.uv, m.tri_part, m.tri_material, m.tri_island)

    def vertex_data(self) -> np.ndarray:
        """Non-indexed vertex records (T * 3, STRIDE) float32."""
        tri = self.triangles.astype(np.int64)
        T = len(tri)
        p = self.position.astype(np.float32)[tri]                                  # (T, 3, 3)
        if self.normal is not None:
            n = self.normal.astype(np.float32)[tri]
        else:
            fn = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
            fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-20)
            n = np.repeat(fn[:, None], 3, axis=1)
        out = np.zeros((T, 3, STRIDE), np.float32)
        out[..., 0:3] = p
        out[..., 3:6] = n
        if self.uv is not None:
            out[..., 6:8] = self.uv.astype(np.float32)[tri]
        out[:, 0, 8] = 1.0
        out[:, 1, 9] = 1.0
        out[:, 2, 10] = 1.0
        for k, ids in ((11, self.tri_part), (12, self.tri_material)):
            if ids is not None:
                out[..., k] = (ids.astype(np.float32) + 1)[:, None]
        if self.tri_island is not None:
            out[..., 13] = self.tri_island.astype(np.float32)[:, None]
        if self.uv is not None:
            rt, rb = raw_frames(p.astype(np.float64), self.uv.astype(np.float64)[tri])
            out[..., 16:19] = rt.astype(np.float32)[:, None]
            out[..., 19:22] = rb.astype(np.float32)[:, None]
        return out.reshape(T * 3, STRIDE)


def raw_frames(p: np.ndarray, uv: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per triangle dP/du and dP/dv' (v' = 1 - v, down the image), unit length: the runtime's raw
    tangent and bitangent (genTangSpace). p (T, 3, 3), uv (T, 3, 2) USD st. Degenerate: zeros."""
    du1, du2 = uv[:, 1, 0] - uv[:, 0, 0], uv[:, 2, 0] - uv[:, 0, 0]
    dv1, dv2 = -(uv[:, 1, 1] - uv[:, 0, 1]), -(uv[:, 2, 1] - uv[:, 0, 1])
    e1, e2 = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
    det = du1 * dv2 - du2 * dv1
    ok = np.abs(det) > 1e-20
    inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)[:, None]
    t = (dv2[:, None] * e1 - dv1[:, None] * e2) * inv
    b = (-du2[:, None] * e1 + du1[:, None] * e2) * inv
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-30)
    b /= np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-30)
    return t, b


@dataclass
class Scene3D:
    """What one contact sheet shows."""
    mesh: Mesh3D
    ghost: Mesh3D | None = None
    figure: bool = False
    texture: np.ndarray | None = None          # (h, w, 3|4) display values 0..1, row 0 = top (v = 1)
    texture_lit: bool = False
    texture_name: str = ""
    atlas_size: int = 1024                     # for the checker cell size
    checker_texels: int = 32                   # checker cell size in atlas texels
    overlap: np.ndarray | None = None          # (h, w) triangles per texel centre (uv_layout)
    material: dict | None = None               # atlas material fields: albedo (linear rgb), normal (unit DX
                                               # tangent xyz), roughness, metallic, ao; row 0 = top (v = 1)
    focus: tuple | None = None                 # (lo, hi) metres: a close-up; only `mesh` triangles are drawn,
                                               # so set mesh to the focused sub-mesh (focus_mesh)
    caps: bool = False                         # draw back faces (inside a mesh cut open by focus) as a flat
                                               # neutral cap colour instead of unlit black
    frame: tuple | None = None                 # (lo, hi) metres: frame every view on this box (A/B sheets
                                               # share one frame so the two sides line up)


@dataclass
class Rendered:
    image: object                              # PIL.Image (RGB)
    ms: dict = field(default_factory=dict)


# --------------------------------------------------------------------------- the figure


def figure_mesh(x: float, y: float = 0.0, z: float = 0.0, height: float = FIGURE_HEIGHT) -> Mesh3D:
    """A plain 1.8 m mannequin (lathe body with an elliptic cross-section and a head), standing at (x, y, z)."""
    s = height / 1.8
    prof = [(0.0, 0.0), (0.13, 0.0), (0.13, 0.06), (0.10, 0.45), (0.12, 0.55), (0.17, 0.92), (0.15, 1.05),
            (0.19, 1.30), (0.21, 1.44), (0.07, 1.52), (0.06, 1.56), (0.0, 1.56)]
    seg = 24
    verts, tris = [], []
    for r, h in prof:
        for k in range(seg):
            a = 2 * math.pi * k / seg
            verts.append((x + r * math.cos(a) * s, y + r * 0.62 * math.sin(a) * s, z + h * s))
    m = len(prof)
    for i in range(m - 1):
        for k in range(seg):
            k2 = (k + 1) % seg
            a, b, c, d = i * seg + k, i * seg + k2, (i + 1) * seg + k2, (i + 1) * seg + k
            tris += [(a, b, c), (a, c, d)]
    base = len(verts)
    rings, hr, hc = 10, 0.115 * s, 1.68 * s
    for j in range(rings + 1):
        phi = -math.pi / 2 + math.pi * j / rings
        for k in range(seg):
            a = 2 * math.pi * k / seg
            verts.append((x + hr * math.cos(phi) * math.cos(a), y + hr * 0.9 * math.cos(phi) * math.sin(a),
                          z + hc + hr * math.sin(phi)))
    for j in range(rings):
        for k in range(seg):
            k2 = (k + 1) % seg
            a, b = base + j * seg + k, base + j * seg + k2
            c, d = base + (j + 1) * seg + k2, base + (j + 1) * seg + k
            tris += [(a, b, c), (a, c, d)]
    P = np.array(verts, np.float32)
    T = np.array(tris, np.uint32)
    # smooth normals from the faces
    fn = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]])
    N = np.zeros_like(P)
    for c in range(3):
        np.add.at(N, T[:, c], fn)
    N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-20)
    return Mesh3D(P, T, N)


# --------------------------------------------------------------------------- cameras


@dataclass
class Camera:
    name: str
    view_proj: np.ndarray        # 4x4, column vectors (clip = M @ [p, 1])
    eye: np.ndarray              # position (perspective) or direction to the viewer (ortho)
    ortho: bool
    right: np.ndarray
    up: np.ndarray
    forward: np.ndarray          # from the camera into the scene

    def project(self, p: np.ndarray, px: int) -> np.ndarray:
        """World points (N, 3) -> panel pixel coordinates (N, 2), y down."""
        p = np.asarray(p, np.float64).reshape(-1, 3)
        h = np.concatenate([p, np.ones((len(p), 1))], axis=1) @ self.view_proj.T
        ndc = h[:, :2] / h[:, 3:4]
        return np.stack([(ndc[:, 0] + 1) * 0.5 * px, (1 - ndc[:, 1]) * 0.5 * px], axis=1)


def _look(eye, target, up):
    f = target - eye
    f /= np.linalg.norm(f)
    r = np.cross(f, up)
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    v = np.eye(4)
    v[0, :3], v[1, :3], v[2, :3] = r, u, -f
    v[:3, 3] = -v[:3, :3] @ eye
    return v, r, u, f


VIEW_DIRS = {   # direction from the target to the camera, and the up vector
    "front": ((0.0, -1.0, 0.0), (0, 0, 1)),
    "right": ((1.0, 0.0, 0.0), (0, 0, 1)),
    "back": ((0.0, 1.0, 0.0), (0, 0, 1)),
    "top": ((0.0, 0.0, 1.0), (0, 1, 0)),
    "three_quarter_front": ((-0.62, -0.78, 0.55), (0, 0, 1)),
    "three_quarter_back": ((0.78, 0.62, 0.55), (0, 0, 1)),
}


def camera(name: str, centre: np.ndarray, radius: float, half_extent: np.ndarray | None = None,
           fit_box: bool = False) -> Camera:
    d, up = VIEW_DIRS[name]
    d = np.array(d, np.float64)
    d /= np.linalg.norm(d)
    up = np.array(up, np.float64)
    ortho = not name.startswith("three_quarter")
    r = max(radius, 1e-3)
    if ortho:
        dist = r * 4 + 1.0
        eye = centre + d * dist
        v, rr, uu, f = _look(eye, centre, up)
        # fit the projected box, not the sphere, so flat props fill the view
        if half_extent is not None:
            corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * half_extent
            s = max(np.abs(corners @ rr).max(), np.abs(corners @ uu).max()) * 1.12
        else:
            s = r * 1.1
        s = max(s, 1e-3)
        near, far = 0.01, dist + r * 4
        p = np.zeros((4, 4))
        p[0, 0] = 1 / s
        p[1, 1] = 1 / s
        p[2, 2] = -1 / (far - near)
        p[2, 3] = -near / (far - near)
        p[3, 3] = 1
        return Camera(name, p @ v, d, True, rr, uu, f)
    fov = math.radians(30.0)
    dist = r / math.sin(fov / 2) * 1.04
    t = 1 / math.tan(fov / 2)
    near_fit = None
    if fit_box and half_extent is not None:
        # close-ups: fit the projected box corners, not the bounding sphere, so a long thin region fills
        # the view (a few fixed-point steps; the box stays in front of the near plane)
        corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * half_extent
        _, rr0, uu0, f0 = _look(centre + d * dist, centre, up)
        for _ in range(6):
            depth = dist + corners @ f0                          # distance along the view axis
            depth = np.maximum(depth, 1e-6)
            m = max(np.abs(corners @ rr0 / depth).max(), np.abs(corners @ uu0 / depth).max()) * t
            m = max(m, 1e-6)
            min_d = float((corners @ -f0).max())                 # how far the box reaches towards the eye
            dist = max(dist * m / 0.92, min_d * 1.05 + 1e-3)
        depth = dist + corners @ f0
        near_fit = (max(float(depth.min()) * 0.8, 1e-4), float(depth.max()) * 1.2 + 1e-3)
    eye = centre + d * dist
    v, rr, uu, f = _look(eye, centre, up)
    near, far = near_fit if near_fit is not None else (max(dist - r * 2, 1e-3), dist + r * 2)
    p = np.zeros((4, 4))
    p[0, 0] = t
    p[1, 1] = t
    p[2, 2] = far / (near - far)
    p[2, 3] = near * far / (near - far)
    p[3, 2] = -1
    return Camera(name, p @ v, eye, False, rr, uu, f)


# --------------------------------------------------------------------------- renderer


class MeshRenderer:
    """Compiled pipelines for one device (kept for the process)."""

    _cache: dict = {}

    def __init__(self, device):
        import wgpu

        self.device = device
        mod = device.create_shader_module(label="patina-mesh3d", code=SHADER.read_text())
        S = wgpu.ShaderStage
        self.bgl = device.create_bind_group_layout(entries=[
            {"binding": 0, "visibility": S.VERTEX | S.FRAGMENT, "buffer": {"type": wgpu.BufferBindingType.uniform}},
            {"binding": 1, "visibility": S.FRAGMENT, "texture": {"sample_type": wgpu.TextureSampleType.float,
                                                                 "view_dimension": "2d"}},
            {"binding": 2, "visibility": S.FRAGMENT, "sampler": {"type": wgpu.SamplerBindingType.filtering}},
            {"binding": 3, "visibility": S.FRAGMENT, "texture": {"sample_type": wgpu.TextureSampleType.float,
                                                                 "view_dimension": "2d"}},
            {"binding": 4, "visibility": S.FRAGMENT, "texture": {"sample_type": wgpu.TextureSampleType.float,
                                                                 "view_dimension": "2d"}},
        ])
        layout = device.create_pipeline_layout(bind_group_layouts=[self.bgl])
        attrs = [{"format": "float32x3", "offset": 0, "shader_location": 0},
                 {"format": "float32x3", "offset": 12, "shader_location": 1},
                 {"format": "float32x2", "offset": 24, "shader_location": 2},
                 {"format": "float32x3", "offset": 32, "shader_location": 3},
                 {"format": "float32x4", "offset": 44, "shader_location": 4},
                 {"format": "float32x3", "offset": 64, "shader_location": 5},
                 {"format": "float32x3", "offset": 76, "shader_location": 6}]
        vbuf = [{"array_stride": STRIDE * 4, "step_mode": "vertex", "attributes": attrs}]

        def pipe(blend: bool, depth_write: bool, depth_compare="less-equal"):
            target = {"format": "rgba8unorm"}
            if blend:
                target["blend"] = {"color": {"src_factor": "src-alpha", "dst_factor": "one-minus-src-alpha",
                                             "operation": "add"},
                                   "alpha": {"src_factor": "one", "dst_factor": "one-minus-src-alpha",
                                             "operation": "add"}}
            return device.create_render_pipeline(
                layout=layout,
                vertex={"module": mod, "entry_point": "vs_main", "buffers": vbuf},
                primitive={"topology": "triangle-list", "cull_mode": "none"},
                depth_stencil={"format": "depth32float", "depth_write_enabled": depth_write,
                               "depth_compare": depth_compare},
                multisample={"count": SAMPLES},
                fragment={"module": mod, "entry_point": "fs_main", "targets": [target]})

        self.opaque = pipe(False, True)      # draw() picks these by name
        self.blend = pipe(True, False)
        self.sampler = device.create_sampler(mag_filter="linear", min_filter="linear", mipmap_filter="linear",
                                             address_mode_u="clamp-to-edge", address_mode_v="clamp-to-edge")
        self.white = self._texture(np.ones((1, 1, 4), np.float32))
        self.white_linear = self._texture(np.ones((1, 1, 4), np.float32), srgb=False)

    @classmethod
    def for_device(cls, device) -> "MeshRenderer":
        r = cls._cache.get(id(device))
        if r is None or r.device is not device:
            r = cls(device)
            cls._cache[id(device)] = r
        return r

    def _texture(self, img: np.ndarray, srgb: bool = True, mips: bool = False):
        """Upload display values 0..1 (sRGB-encoded storage when ``srgb``: the shader reads linear).
        ``mips``: a box-filtered mip chain (atlas materials seen from afar), computed in linear values."""
        import wgpu

        a = np.asarray(img, np.float32)
        if a.ndim == 2:
            a = np.repeat(a[..., None], 3, axis=2)
        if a.shape[2] == 3:
            a = np.concatenate([a, np.ones(a.shape[:2] + (1,), np.float32)], axis=2)
        levels = [a]
        if mips:
            lin = a.copy()
            if srgb:
                lin[..., :3] = _linear(lin[..., :3])
            levels = [lin]
            while min(levels[-1].shape[:2]) > 1 and all(n % 2 == 0 for n in levels[-1].shape[:2]):
                x = levels[-1]
                levels.append(0.25 * (x[0::2, 0::2] + x[1::2, 0::2] + x[0::2, 1::2] + x[1::2, 1::2]))
            levels[0] = a
        h, w = a.shape[:2]
        t = self.device.create_texture(size=(w, h, 1), format="rgba8unorm-srgb" if srgb else "rgba8unorm",
                                       mip_level_count=len(levels),
                                       usage=wgpu.TextureUsage.TEXTURE_BINDING | wgpu.TextureUsage.COPY_DST)
        for i, x in enumerate(levels):
            if srgb and i > 0:   # filtered in linear light, stored sRGB-encoded like level 0
                x = x.copy()
                x[..., :3] = _srgb(x[..., :3])
            b = np.round(np.clip(x, 0, 1) * 255).astype(np.uint8)
            lh, lw = b.shape[:2]
            self.device.queue.write_texture({"texture": t, "mip_level": i, "origin": (0, 0, 0)},
                                            np.ascontiguousarray(b), {"offset": 0, "bytes_per_row": 4 * lw},
                                            (lw, lh, 1))
        return t

    def vbuffer(self, data: np.ndarray):
        import wgpu

        return self.device.create_buffer_with_data(data=np.ascontiguousarray(data, np.float32).tobytes(),
                                                   usage=wgpu.BufferUsage.VERTEX)

    def render(self, px: int, draws: list[dict]) -> np.ndarray:
        """Render draws into a px x px panel; returns (px, px, 4) uint8. A draw is
        {"vbuf", "count", "uniform" (bytes), "pipe": "opaque"|"blend", "texture"?}."""
        import wgpu

        d = self.device
        U = wgpu.TextureUsage
        msaa = d.create_texture(size=(px, px, 1), format="rgba8unorm", usage=U.RENDER_ATTACHMENT,
                                sample_count=SAMPLES)
        out = d.create_texture(size=(px, px, 1), format="rgba8unorm", usage=U.RENDER_ATTACHMENT | U.COPY_SRC)
        depth = d.create_texture(size=(px, px, 1), format="depth32float", usage=U.RENDER_ATTACHMENT,
                                 sample_count=SAMPLES)
        bg = tuple(float(x) for x in _srgb(np.array(BG)))
        enc = d.create_command_encoder(label="mesh3d")
        rp = enc.begin_render_pass(
            color_attachments=[{"view": msaa.create_view(), "resolve_target": out.create_view(),
                                "clear_value": (*bg, 1.0), "load_op": "clear", "store_op": "discard"}],
            depth_stencil_attachment={"view": depth.create_view(), "depth_clear_value": 1.0,
                                      "depth_load_op": "clear", "depth_store_op": "discard"})
        keep = []
        for dr in draws:
            ub = d.create_buffer_with_data(data=dr["uniform"], usage=wgpu.BufferUsage.UNIFORM)
            tex = dr.get("texture") or self.white
            bgp = d.create_bind_group(layout=self.bgl, entries=[
                {"binding": 0, "resource": {"buffer": ub, "offset": 0, "size": ub.size}},
                {"binding": 1, "resource": tex.create_view()},
                {"binding": 2, "resource": self.sampler},
                {"binding": 3, "resource": (dr.get("texture_n") or self.white_linear).create_view()},
                {"binding": 4, "resource": (dr.get("texture_orm") or self.white_linear).create_view()}])
            keep.append((ub, bgp))
            rp.set_pipeline(getattr(self, dr.get("pipe", "opaque")))
            rp.set_bind_group(0, bgp)
            rp.set_vertex_buffer(0, dr["vbuf"])
            rp.draw(dr["count"])
        rp.end()
        d.queue.submit([enc.finish()])
        data = d.queue.read_texture({"texture": out, "mip_level": 0, "origin": (0, 0, 0)},
                                    {"offset": 0, "bytes_per_row": 4 * px}, (px, px, 1))
        img = np.frombuffer(data, np.uint8).reshape(px, px, 4).copy()
        for t in (msaa, out, depth):
            t.destroy()
        for ub, _ in keep:
            ub.destroy()
        return img


def _srgb(c):
    c = np.clip(np.asarray(c, np.float64), 0, 1)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)


def _linear(c):
    c = np.clip(np.asarray(c, np.float64), 0, 1)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def uniform(cam: Camera | None, mode: int, base=(0.6, 0.6, 0.6), alpha=1.0, wire=False, lit=True, uvmode=False,
            checker=32.0, wire_strength=0.85, grid=(0.1, 1.0), grid_axes=((1, 0, 0), (0, 1, 0)),
            caps: bool = False) -> bytes:
    vp = cam.view_proj if cam is not None else np.eye(4)
    if cam is not None:
        # key from the upper left of the view, slightly towards the viewer; fill from the lower right
        to_viewer = -cam.forward
        key = -0.55 * cam.right + 0.65 * cam.up + 0.55 * to_viewer
        fill = 0.6 * cam.right - 0.25 * cam.up + 0.5 * to_viewer
        key /= np.linalg.norm(key)
        fill /= np.linalg.norm(fill)
        eye = cam.eye
    else:
        key = fill = np.array([0, 0, 1.0])
        eye = np.array([0, 0, 1.0])
    buf = np.zeros(16 + 4 * 8, np.float32)
    buf[0:16] = vp.T.astype(np.float32).ravel()           # WGSL mat4x4 is column-major
    buf[16:19] = eye
    buf[19] = 1.0 if (cam is not None and cam.ortho) else 0.0
    buf[20:23] = key
    buf[23] = 1.05
    buf[24:27] = fill
    buf[27] = 0.22
    buf[28:31] = base
    buf[31] = alpha
    m = buf[32:36].view(np.uint32)
    m[:] = [mode, 1 if wire else 0, 1 if lit else 0, 1 if uvmode else 0]
    buf[36:40] = [checker, wire_strength, grid[0], grid[1]]
    buf[40:43] = grid_axes[0]
    buf[44:47] = grid_axes[1]
    buf[47] = 1.0 if caps else 0.0
    return buf.tobytes()


# --------------------------------------------------------------------------- one panel


def _quad(corners) -> np.ndarray:
    c = np.asarray(corners, np.float32)
    v = np.zeros((6, STRIDE), np.float32)
    for i, k in enumerate((0, 1, 2, 0, 2, 3)):
        v[i, 0:3] = c[k]
        v[i, 8 + (i % 3)] = 1.0
    n = np.cross(c[1] - c[0], c[2] - c[0])
    v[:, 3:6] = n / np.linalg.norm(n)
    return v


def _grid_draw(r: MeshRenderer, cam: Camera, lo, hi, view: str) -> dict:
    """A grid plane behind the object for the axis views, and the ground plane for top and 3/4 views."""
    ext = float(np.max(hi - lo))
    big = max(ext * 6, 2.0)
    c = (lo + hi) / 2
    pad = max(ext * 0.02, 1e-3)
    if view in ("front", "back"):
        y = hi[1] + pad if view == "front" else lo[1] - pad
        corners = [(c[0] - big, y, c[2] - big), (c[0] + big, y, c[2] - big), (c[0] + big, y, c[2] + big),
                   (c[0] - big, y, c[2] + big)]
        axes = ((1, 0, 0), (0, 0, 1))
    elif view == "right":
        x = lo[0] - pad
        corners = [(x, c[1] - big, c[2] - big), (x, c[1] + big, c[2] - big), (x, c[1] + big, c[2] + big),
                   (x, c[1] - big, c[2] + big)]
        axes = ((0, 1, 0), (0, 0, 1))
    else:
        z = min(0.0, lo[2]) - (pad if view == "top" else 0.0)
        corners = [(c[0] - big, c[1] - big, z), (c[0] + big, c[1] - big, z), (c[0] + big, c[1] + big, z),
                   (c[0] - big, c[1] + big, z)]
        axes = ((1, 0, 0), (0, 1, 0))
    step = 0.1 if ext < 4 else 1.0
    return {"vbuf": r.vbuffer(_quad(corners)), "count": 6,
            "uniform": uniform(cam, M_GRID, base=(0.07, 0.075, 0.085), grid=(step, step * 10), grid_axes=axes)}


def panel_draws(r: MeshRenderer, scene: Scene3D, cam: Camera, mode: str, view: str, bufs: dict,
                lo, hi) -> list[dict]:
    draws = [_grid_draw(r, cam, lo, hi, view)]
    mv, mn = bufs["mesh"]
    checker = scene.atlas_size / max(scene.checker_texels, 1)
    if scene.figure and "figure" in bufs:
        fv, fn = bufs["figure"]
        draws.append({"vbuf": fv, "count": fn, "uniform": uniform(cam, M_CLAY, base=FIGURE)})
    if mode == "clay":
        draws.append({"vbuf": mv, "count": mn, "uniform": uniform(cam, M_CLAY, base=CLAY)})
    elif mode == "wire":
        draws.append({"vbuf": mv, "count": mn, "uniform": uniform(cam, M_CLAY, base=CLAY, wire=True)})
    elif mode == "normals":
        draws.append({"vbuf": mv, "count": mn, "uniform": uniform(cam, M_NORMALS, wire=True, lit=False,
                                                                  wire_strength=0.35)})
    elif mode == "uv_checker":
        draws.append({"vbuf": mv, "count": mn, "uniform": uniform(cam, M_CHECKER, checker=checker)})
    elif mode == "parts":
        draws.append({"vbuf": mv, "count": mn, "uniform": uniform(cam, M_IDS, wire=True, wire_strength=0.25)})
    elif mode == "textured":
        draws.append({"vbuf": mv, "count": mn, "texture": bufs.get("texture"),
                      "uniform": uniform(cam, M_TEX, lit=scene.texture_lit)})
    elif mode in MATERIAL_MODES:
        if "mat_albedo" not in bufs:
            draws.append({"vbuf": mv, "count": mn, "uniform": uniform(cam, M_CLAY, base=CLAY)})
        else:
            draws.append({"vbuf": mv, "count": mn, "texture": bufs["mat_albedo"], "texture_n": bufs["mat_normal"],
                          "texture_orm": bufs["mat_orm"],
                          "uniform": uniform(cam, M_MATERIAL if mode == "material" else M_MATERIAL_NORMALS)})
    elif mode == "ghost":
        draws.append({"vbuf": mv, "count": mn, "uniform": uniform(cam, M_CLAY, base=CLAY)})
        if "ghost" in bufs:
            gv, gn = bufs["ghost"]
            draws.append({"vbuf": gv, "count": gn, "pipe": "blend",
                          "uniform": uniform(cam, M_CLAY, base=GHOST, alpha=0.22)})
            draws.append({"vbuf": gv, "count": gn, "pipe": "blend",
                          "uniform": uniform(cam, M_WIRE_ONLY, base=GHOST, alpha=0.9)})
    else:
        raise ValueError(f"unknown mode {mode!r}")
    if scene.caps:
        for dr in draws:
            if dr["vbuf"] is mv:          # the mesh, not the grid, figure or ghost: back faces become caps
                u = np.frombuffer(dr["uniform"], np.float32).copy()
                u[47] = 1.0
                dr["uniform"] = u.tobytes()
    return draws


# --------------------------------------------------------------------------- overlays (PIL)


def _font(size: int):
    from patina.preview.sheet import _font as f

    return f(size)


def _box_edges(lo, hi):
    c = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    e = [(0, 1), (2, 3), (4, 5), (6, 7), (0, 2), (1, 3), (4, 6), (5, 7), (0, 4), (1, 5), (2, 6), (3, 7)]
    return c, e


def draw_overlays(img, cam: Camera, px: int, scene: Scene3D, mode: str, ox: int, oy: int, title: str):
    from PIL import ImageDraw

    dr = ImageDraw.Draw(img)
    f = _font(max(11, px // 34))

    def P(p):
        q = cam.project(np.asarray(p, np.float64)[None], px)[0]
        return (ox + float(q[0]), oy + float(q[1]))

    if mode == "ghost" and scene.ghost is not None:
        for (lo, hi, colour) in ((scene.ghost.lo, scene.ghost.hi, (255, 140, 40)),
                                 (scene.mesh.lo, scene.mesh.hi, (120, 200, 255))):
            c, e = _box_edges(lo, hi)
            for a, b in e:
                dr.line([P(c[a]), P(c[b])], fill=colour, width=max(1, px // 400))
        # pivot (the shared origin): a cross; the mesh's bottom centre and the ghost's
        s = float(np.max(scene.mesh.hi - scene.mesh.lo)) * 0.06
        o = np.zeros(3)
        for ax in range(3):
            d = np.zeros(3)
            d[ax] = s
            dr.line([P(o - d), P(o + d)], fill=(255, 255, 255), width=max(1, px // 300))
        for p, colour in ((_bottom(scene.ghost), (255, 140, 40)), (_bottom(scene.mesh), (120, 200, 255))):
            x, y = P(p)
            rr = max(3, px // 120)
            dr.ellipse([x - rr, y - rr, x + rr, y + rr], outline=colour, width=max(1, px // 300))
    # axis gizmo, bottom left
    g0 = np.array([ox + px * 0.09, oy + px * 0.91])
    L = px * 0.06
    for ax, colour, name in ((0, (230, 70, 70), "X"), (1, (90, 200, 90), "Y"), (2, (90, 140, 255), "Z")):
        w = np.zeros(3)
        w[ax] = 1.0
        sx, sy = float(w @ cam.right), -float(w @ cam.up)
        if abs(sx) + abs(sy) < 1e-3:
            dr.ellipse([g0[0] - 3, g0[1] - 3, g0[0] + 3, g0[1] + 3], outline=colour)
            dr.text((g0[0] + 5, g0[1] - 5), name, fill=colour, font=f)
            continue
        end = (g0[0] + sx * L, g0[1] + sy * L)
        dr.line([tuple(g0), end], fill=colour, width=max(2, px // 256))
        dr.text((end[0] + 2, end[1] - 6), name, fill=colour, font=f)
    dr.text((ox + 6, oy + 4), title, fill=(220, 220, 220), font=f)


def _bottom(m: Mesh3D):
    lo, hi = m.lo, m.hi
    return np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]])


# --------------------------------------------------------------------------- uv layout


def uv_layout_image(r: MeshRenderer, scene: Scene3D, px: int) -> np.ndarray:
    """The atlas square: islands in their colours with every triangle edge; overlapping texels red."""
    mv, mn = scene_buffers(r, scene)["mesh"]
    img = r.render(px, [{"vbuf": mv, "count": mn,
                         "uniform": uniform(None, M_UV_ISLANDS, uvmode=True, wire=True, lit=False,
                                            wire_strength=0.9)}])
    if scene.overlap is not None and np.any(scene.overlap > 1):
        ov = scene.overlap > 1
        from PIL import Image

        m = np.asarray(Image.fromarray(ov.astype(np.uint8) * 255).resize((px, px), Image.NEAREST)) > 0
        img[m, :3] = (255, 30, 30)
    return img


# --------------------------------------------------------------------------- sheets


_BUFS: dict = {}


def scene_buffers(r: MeshRenderer, scene: Scene3D) -> dict:
    key = (id(r), id(scene))
    hit = _BUFS.get(key)
    if hit is not None and hit[0] is scene:
        return hit[1]
    d = scene.mesh.vertex_data()
    bufs = {"mesh": (r.vbuffer(d), len(d))}
    if scene.ghost is not None:
        g = scene.ghost.vertex_data()
        bufs["ghost"] = (r.vbuffer(g), len(g))
    if scene.figure:
        lo, hi = scene.mesh.lo, scene.mesh.hi
        gap = max(0.35, float(np.max(hi - lo)) * 0.3)
        fig = figure_mesh(hi[0] + gap, hi[1] + gap, min(0.0, lo[2]))     # diagonal: beside the mesh in every view
        fd = fig.vertex_data()
        bufs["figure"] = (r.vbuffer(fd), len(fd))
        bufs["figure_mesh"] = fig
    if scene.texture is not None:
        bufs["texture"] = r._texture(scene.texture)
    if scene.material is not None:
        m = scene.material
        alb = np.asarray(m["albedo"], np.float32)[..., :3]
        bufs["mat_albedo"] = r._texture(_srgb(alb), mips=True)
        n = np.asarray(m["normal"], np.float32)[..., :3]
        bufs["mat_normal"] = r._texture(n * 0.5 + 0.5, srgb=False, mips=True)
        g = [np.asarray(m.get(k, np.full(alb.shape[:2], d, np.float32)), np.float32) for k, d in
             (("roughness", 0.5), ("metallic", 0.0), ("ao", 1.0))]
        bufs["mat_orm"] = r._texture(np.stack([x if x.ndim == 2 else x[..., 0] for x in g], -1), srgb=False,
                                     mips=True)
    _BUFS.clear()
    _BUFS[key] = (scene, bufs)
    return bufs


def focus_mesh(m: Mesh3D, part: int | None = None, box=None) -> tuple[Mesh3D, np.ndarray, np.ndarray]:
    """The triangles of one part (part index) or those overlapping a box ((lo, hi) metres), as a Mesh3D
    sharing the vertex arrays, and the box to frame: the part's bounds, or the box itself."""
    tri = m.triangles.astype(np.int64)
    p = m.position.astype(np.float64)
    if part is not None:
        sel = np.asarray(m.tri_part) == part
    else:
        lo, hi = (np.asarray(x, np.float64) for x in box)
        tl, th = p[tri].min(1), p[tri].max(1)
        sel = np.all(th >= lo, 1) & np.all(tl <= hi, 1)
    sub = Mesh3D(m.position, m.triangles[sel], m.normal, m.uv,
                 None if m.tri_part is None else m.tri_part[sel],
                 None if m.tri_material is None else m.tri_material[sel],
                 None if m.tri_island is None else m.tri_island[sel])
    if part is not None:
        v = p[np.unique(tri[sel])] if sel.any() else np.zeros((1, 3))
        return sub, v.min(0), v.max(0)
    return clip_to_box(sub, lo, hi), lo, hi


def clip_to_box(m: Mesh3D, lo, hi) -> Mesh3D:
    """The mesh cut to the box [lo, hi] (Sutherland-Hodgman per triangle, attributes interpolated), so the
    geometry outside a close-up does not hide it. Triangles inside stay as they are."""
    lo, hi = np.asarray(lo, np.float64), np.asarray(hi, np.float64)
    P = m.position.astype(np.float64)
    tri = m.triangles.astype(np.int64)
    tl, th = P[tri].min(1), P[tri].max(1)
    inside = np.all(tl >= lo, 1) & np.all(th <= hi, 1)
    keep = tri[inside]
    attrs = [P, None if m.normal is None else m.normal.astype(np.float64),
             None if m.uv is None else m.uv.astype(np.float64)]
    new_v = [[], [], []]
    new_t, src = [], []
    base = len(P)
    for t in np.nonzero(~inside)[0]:
        poly = [tuple(a[i] if a is not None else None for a in attrs) for i in tri[t]]
        for ax in range(3):
            for bound, sign in ((lo[ax], 1.0), (hi[ax], -1.0)):
                if not poly:
                    break
                out = []
                for j in range(len(poly)):
                    a, b = poly[j], poly[(j + 1) % len(poly)]
                    da, db = sign * (a[0][ax] - bound), sign * (b[0][ax] - bound)
                    if da >= 0:
                        out.append(a)
                    if (da >= 0) != (db >= 0):
                        f = da / (da - db)
                        out.append(tuple(None if x is None else x + (y - x) * f for x, y in zip(a, b)))
                poly = out
        if len(poly) < 3:
            continue
        first = base + len(new_v[0])
        for v in poly:
            for k in range(3):
                new_v[k].append(v[k] if v[k] is not None else np.zeros(3 if k < 2 else 2))
        for j in range(1, len(poly) - 1):
            new_t.append([first, first + j, first + j + 1])
            src.append(t)
    if not new_t:
        tris = keep
        ids = np.nonzero(inside)[0]
        pos, nrm, uv = m.position, m.normal, m.uv
    else:
        pos = np.concatenate([P, np.array(new_v[0])]).astype(np.float32)
        nrm = None if m.normal is None else np.concatenate([attrs[1], np.array(new_v[1])]).astype(np.float32)
        uv = None if m.uv is None else np.concatenate([attrs[2], np.array(new_v[2])]).astype(np.float32)
        tris = np.concatenate([keep, np.array(new_t, np.int64)])
        ids = np.concatenate([np.nonzero(inside)[0], np.array(src, np.int64)])

    def pick(a):
        return None if a is None else np.asarray(a)[ids]

    return Mesh3D(pos, tris.astype(np.uint32), nrm, uv, pick(m.tri_part), pick(m.tri_material),
                  pick(m.tri_island))


def _frame(scene: Scene3D, bufs: dict, mode: str):
    if scene.frame is not None:
        lo, hi = (np.asarray(x, np.float64) for x in scene.frame)
        pad = np.maximum((hi - lo) * 0.03, 1e-4)
        return lo - pad, hi + pad
    if scene.focus is not None:
        lo, hi = (np.asarray(x, np.float64) for x in scene.focus)
        pad = np.maximum((hi - lo) * 0.03, 1e-4)
        return lo - pad, hi + pad
    los = [scene.mesh.lo]
    his = [scene.mesh.hi]
    if mode == "ghost" and scene.ghost is not None:
        los.append(scene.ghost.lo)
        his.append(scene.ghost.hi)
    if scene.figure and "figure_mesh" in bufs:
        los.append(bufs["figure_mesh"].lo)
        his.append(bufs["figure_mesh"].hi)
    lo = np.min(los, axis=0)
    hi = np.max(his, axis=0)
    if mode == "ghost":   # keep the pivot in view
        lo = np.minimum(lo, 0.0)
        hi = np.maximum(hi, 0.0)
    return lo, hi


def render_panel(r: MeshRenderer, scene: Scene3D, mode: str, view: str, px: int):
    bufs = scene_buffers(r, scene)
    lo, hi = _frame(scene, bufs, mode)
    centre = (lo + hi) / 2
    radius = float(np.linalg.norm(hi - lo)) / 2
    close = scene.focus is not None or scene.frame is not None
    cam = camera(view, centre, radius, (hi - lo) / 2, fit_box=close)
    img = r.render(px, panel_draws(r, scene, cam, mode, view, bufs, lo, hi))
    return img, cam


def view_scales(scene: Scene3D, px: int, mode: str = "clay") -> dict:
    """Pixels per millimetre on the object in each flat (orthographic) view of a panel px wide, for the
    readout of a close-up: front, right, back and top fit their own two axes of the framed box."""
    lo, hi = _frame(scene, {}, mode)
    centre = (lo + hi) / 2
    radius = float(np.linalg.norm(hi - lo)) / 2
    out = {}
    for v in ("front", "right", "top"):
        cam = camera(v, centre, radius, (hi - lo) / 2)
        out[v] = float(np.linalg.norm(cam.view_proj[0, :3])) * px / 2 / 1000.0
    return out


def frame_of(scene: Scene3D, mode: str = "clay") -> tuple[np.ndarray, np.ndarray]:
    """The box a sheet of this scene frames (without the padding), for sharing one frame between scenes."""
    bufs: dict = {}
    if scene.figure:
        lo, hi = scene.mesh.lo, scene.mesh.hi
        gap = max(0.35, float(np.max(hi - lo)) * 0.3)
        bufs["figure_mesh"] = figure_mesh(hi[0] + gap, hi[1] + gap, min(0.0, lo[2]))
    lo, hi = _frame(scene, bufs, mode)
    if scene.frame is None and scene.focus is not None:
        pad = np.maximum((np.asarray(scene.focus[1]) - np.asarray(scene.focus[0])) * 0.03, 1e-4)
        lo, hi = lo + pad, hi - pad
    return lo, hi


AB_VIEWS = ("three_quarter_front", "front", "right", "three_quarter_back")


def ab_difference(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Two rendered panels (h, w, 3|4 uint8) -> (a picture of what changed: B dimmed to grey with the change
    in red, 4x, share of pixels that changed by more than 8/255, mean change in 0..1)."""
    fa = a[..., :3].astype(np.float32) / 255.0
    fb = b[..., :3].astype(np.float32) / 255.0
    d = np.abs(fa - fb).max(-1)
    grey = fb.mean(-1, keepdims=True) * 0.35
    out = np.repeat(grey, 3, -1)
    heat = np.clip(d * 4.0, 0, 1)
    out[..., 0] = np.maximum(out[..., 0], heat)
    out[..., 1] *= 1 - heat
    out[..., 2] *= 1 - heat
    return (np.clip(out, 0, 1) * 255 + 0.5).astype(np.uint8), float((d > 8 / 255).mean()), float(d.mean())


def render_ab_views(scene_a: Scene3D, scene_b: Scene3D, mode: str = "material", width: int = 1536, device=None,
                    title: str = "", lines: list[tuple[str, tuple]] | None = None, views=AB_VIEWS,
                    label_a: str = "A", label_b: str = "B") -> tuple["Rendered", dict]:
    """An A/B contact sheet: one row per view, columns A (the earlier recipe), B (this one) and what
    changed (B in grey, the change in red). Both scenes are framed on one shared box so the panels line
    up. Returns the sheet and {view: {"changed": share, "mean": mean change}}."""
    from PIL import Image, ImageDraw

    if mode not in MODES + MATERIAL_MODES or mode == "uv_layout":
        raise ValueError(f"A/B sheets take one 3D mode, not {mode!r}")
    if device is None:
        from patina.core.evaluator import get_evaluator

        device = get_evaluator()[0].device
    r = MeshRenderer.for_device(device)
    if scene_a.frame is None or scene_b.frame is None:
        la, ha = frame_of(scene_a, mode)
        lb, hb = frame_of(scene_b, mode)
        shared = (np.minimum(la, lb), np.maximum(ha, hb))
        scene_a.frame = scene_b.frame = shared
    t0 = time.perf_counter()
    cols = 3
    px = width // cols
    panels: dict = {}
    for side, sc in (("a", scene_a), ("b", scene_b)):
        for v in views:
            panels[(side, v)] = render_panel(r, sc, mode, v, px)
    head = 28
    sheet = Image.new("RGB", (cols * px, head + len(views) * px), tuple(int(x * 255) for x in _srgb(np.array(BG))))
    stats = {}
    placed = []
    for row, v in enumerate(views):
        (ia, ca), (ib, cb) = panels[("a", v)], panels[("b", v)]
        diff, share, mean = ab_difference(ia, ib)
        stats[v] = {"changed": round(share, 4), "mean": round(mean, 4)}
        oy = head + row * px
        for col, (arr, cam, sc, lab) in enumerate(((ia, ca, scene_a, f"{label_a}: {VIEW_TITLES[v]}"),
                                                    (ib, cb, scene_b, f"{label_b}: {VIEW_TITLES[v]}"),
                                                    (diff, None, None, f"changed: {share:.1%} of the panel"))):
            sheet.paste(Image.fromarray(arr[..., :3], "RGB"), (col * px, oy))
            placed.append((cam, sc, col * px, oy, lab))
    gpu_ms = (time.perf_counter() - t0) * 1000
    dr = ImageDraw.Draw(sheet)
    for cam, sc, ox, oy, lab in placed:
        if cam is None:
            dr.text((ox + 6, oy + 4), lab, fill=(255, 190, 170), font=_font(max(11, px // 34)))
        else:
            draw_overlays(sheet, cam, px, sc, mode, ox, oy, lab)
        dr.rectangle([ox, oy, ox + px - 1, oy + px - 1], outline=(40, 42, 46))
    dr.text((8, 6), title, fill=(235, 235, 235), font=_font(16))
    if lines:
        from patina.preview.sheet import _wrap

        f = _font(14)
        wrapped = _wrap(lines, f, sheet.width - 16)
        lh = 18
        out = Image.new("RGB", (sheet.width, sheet.height + 12 + lh * len(wrapped) + 8), (24, 25, 28))
        out.paste(sheet, (0, 0))
        d2 = ImageDraw.Draw(out)
        y = sheet.height + 10
        for text, colour in wrapped:
            d2.text((8, y), text, fill=colour, font=f)
            y += lh
        sheet = out
    return Rendered(sheet, {"render": round(gpu_ms, 1)}), stats


def render_views(scene: Scene3D, mode: str = "clay", width: int = 1536, device=None, title: str = "",
                 lines: list[tuple[str, tuple]] | None = None) -> Rendered:
    """The contact sheet: six views of one mode (3 x 2), or ``mode="all"``: the 3/4 view of every mode (4 x 2).
    ``uv_layout`` is one large atlas panel. ``lines`` is the readout under the views."""
    from PIL import Image

    if device is None:
        from patina.core.evaluator import get_evaluator

        device = get_evaluator()[0].device
    r = MeshRenderer.for_device(device)
    t0 = time.perf_counter()
    if mode == "all":
        cols, rows = 4, 2
        px = width // cols
        panels = [(m, "three_quarter_front") for m in MODES]
    elif mode == "uv_layout":
        cols, rows = 1, 1
        px = min(width, 2048)
        panels = [("uv_layout", "")]
    elif mode in MODES or mode in MATERIAL_MODES:
        cols, rows = 3, 2
        px = width // cols
        panels = [(mode, v) for v in VIEWS]
    else:
        raise ValueError(f"unknown mode {mode!r}; modes: {', '.join(MODES + MATERIAL_MODES)}, all")
    head = 28
    sheet = Image.new("RGB", (cols * px, head + rows * px), tuple(int(x * 255) for x in _srgb(np.array(BG))))
    placed = []
    for i, (m, v) in enumerate(panels):
        ox, oy = (i % cols) * px, head + (i // cols) * px
        if m == "uv_layout":
            arr = uv_layout_image(r, scene, px)
            sheet.paste(Image.fromarray(arr[..., :3], "RGB"), (ox, oy))
            placed.append((None, m, v, ox, oy))
        else:
            arr, cam = render_panel(r, scene, m, v, px)
            sheet.paste(Image.fromarray(arr[..., :3], "RGB"), (ox, oy))
            placed.append((cam, m, v, ox, oy))
    gpu_ms = (time.perf_counter() - t0) * 1000
    from PIL import ImageDraw

    dr = ImageDraw.Draw(sheet)
    for cam, m, v, ox, oy in placed:
        label = (m if mode == "all" else VIEW_TITLES.get(v, v)) if m != "uv_layout" else \
            f"UV layout ({scene.atlas_size} px atlas)"
        if m == "textured" and scene.texture_name:
            label += f": {scene.texture_name}"
        if m == "textured" and scene.texture is None:
            label += " (no texture given)"
        if m in MATERIAL_MODES and scene.material is None:
            label += " (no material)"
        if m == "ghost" and scene.ghost is None:
            label += " (no capture in the recipe)"
        if cam is None:
            dr.text((ox + 6, oy + 4), label, fill=(230, 230, 230), font=_font(max(12, px // 40)))
        else:
            draw_overlays(sheet, cam, px, scene, m, ox, oy, label)
        dr.rectangle([ox, oy, ox + px - 1, oy + px - 1], outline=(40, 42, 46))
    dr.text((8, 6), title, fill=(235, 235, 235), font=_font(16))
    if lines:
        from patina.preview.sheet import _wrap

        f = _font(14)
        wrapped = _wrap(lines, f, sheet.width - 16)
        lh = 18
        out = Image.new("RGB", (sheet.width, sheet.height + 12 + lh * len(wrapped) + 8), (24, 25, 28))
        out.paste(sheet, (0, 0))
        d2 = ImageDraw.Draw(out)
        y = sheet.height + 10
        for text, colour in wrapped:
            d2.text((8, y), text, fill=colour, font=f)
            y += lh
        sheet = out
    return Rendered(sheet, {"render": round(gpu_ms, 1)})


__all__ = ["Mesh3D", "Scene3D", "focus_mesh", "clip_to_box", "render_views", "render_ab_views", "view_scales",
           "frame_of", "MODES", "MATERIAL_MODES", "VIEWS", "figure_mesh", "camera",
           "MeshRenderer", "raw_frames"]
