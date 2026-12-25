"""Small probes of what wgpu and the driver really do: layouts, formats, errors, timings. Used by the tests.

Each probe_* function returns plain JSON-able data. bench/probe_wgpu.py runs
them all and writes bench/results/probe-<device>.json; tests/ assert the parts
patina relies on.

Bind-group convention used here (and pinned in docs/internals.md):
- @group(0): binding 0 = Ctx uniform, binding 1 = node Params uniform,
  binding 2 = optional read-only storage buffer (constant tables).
- @group(1): inputs, sampled textures read with textureLoad, binding i = input i.
- @group(2): outputs, write-only storage textures, binding j = output j.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from patina.core import uniforms
from patina.core.gpu_timing import GpuTimer
from patina.core.wgpu_errors import WgpuLogCollector

WGSL_DIR = Path(__file__).resolve().parent.parent / "tex" / "wgsl"
RNG_WGSL = (WGSL_DIR / "rng.wgsl").read_text()
WG = 8  # workgroup edge

CTX_STRUCT = uniforms.wgsl_struct("Ctx", uniforms.CTX_FIELDS)

NOISE_PARAMS = [("freq", "u32"), ("node_seed", "u32")]
BLUR_PARAMS = [("dir", "vec2<i32>"), ("radius", "i32")]

_FMT_TYPE = {"r32float": "f32", "rgba32float": "f32", "r32uint": "u32"}


def noise_wgsl(wg=WG) -> str:
    return f"""
{RNG_WGSL}
{CTX_STRUCT}
{uniforms.wgsl_struct("Params", NOISE_PARAMS)}
@group(0) @binding(0) var<uniform> ctx: Ctx;
@group(0) @binding(1) var<uniform> params: Params;
@group(2) @binding(0) var out_val: texture_storage_2d<r32float, write>;
@group(2) @binding(1) var out_hash: texture_storage_2d<r32uint, write>;

@compute @workgroup_size({wg}, {wg})
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) {{ return; }}
    let f = params.freq;
    let s = hash_seed(ctx.seed, params.node_seed);
    // Texel centres; u, v in lattice cells. Exact for power-of-two sizes.
    let u = (f32(gid.x) + 0.5) * f32(f) / f32(ctx.size.x);
    let v = (f32(gid.y) + 0.5) * f32(f) / f32(ctx.size.y);
    let iu = floor(u);
    let iv = floor(v);
    let tx = u - iu;
    let ty = v - iv;
    let x0 = u32(iu) % f;
    let y0 = u32(iv) % f;
    let x1 = (x0 + 1u) % f;
    let y1 = (y0 + 1u) % f;
    let a = u01(hash2(s, x0, y0));
    let b = u01(hash2(s, x1, y0));
    let c = u01(hash2(s, x0, y1));
    let d = u01(hash2(s, x1, y1));
    let sx = tx * tx * (3.0 - 2.0 * tx);
    let sy = ty * ty * (3.0 - 2.0 * ty);
    let val = mix(mix(a, b, sx), mix(c, d, sx), sy);
    let p = vec2<i32>(gid.xy);
    textureStore(out_val, p, vec4<f32>(val, 0.0, 0.0, 1.0));
    textureStore(out_hash, p, vec4<u32>(hash2(s, gid.x, gid.y), 0u, 0u, 0u));
}}
"""


def blur_wgsl(fmt="r32float", wg=WG) -> str:
    return f"""
{CTX_STRUCT}
{uniforms.wgsl_struct("Params", BLUR_PARAMS)}
@group(0) @binding(0) var<uniform> ctx: Ctx;
@group(0) @binding(1) var<uniform> params: Params;
@group(0) @binding(2) var<storage, read> weights: array<f32>;
@group(1) @binding(0) var src: texture_2d<f32>;
@group(2) @binding(0) var dst: texture_storage_2d<{fmt}, write>;

@compute @workgroup_size({wg}, {wg})
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) {{ return; }}
    let size = vec2<i32>(ctx.size);
    let p = vec2<i32>(gid.xy);
    var acc = vec4<f32>(0.0);
    for (var k = -params.radius; k <= params.radius; k++) {{
        let q = ((p + params.dir * k) % size + size) % size;   // periodic wrap
        acc += weights[u32(k + params.radius)] * textureLoad(src, q, 0);
    }}
    textureStore(dst, p, acc);
}}
"""


def gaussian_weights(sigma_frac: float, size: int) -> np.ndarray:
    """Normalised float32 taps; sigma is a fraction of the tile width."""
    sigma = max(sigma_frac * size, 1e-6)
    r = max(1, int(np.ceil(3.0 * sigma)))
    k = np.arange(-r, r + 1, dtype=np.float64)
    w = np.exp(-0.5 * (k / sigma) ** 2)
    return (w / w.sum()).astype(np.float32)


# ----------------------------------------------------------------- numpy refs


def ref_noise(size: int, seed: int, node_seed: int, freq: int):
    from patina.tex.reference import rng

    s = rng.hash_seed(seed, node_seed)
    xs = np.arange(size, dtype=np.uint32)
    gx, gy = np.meshgrid(xs, xs, indexing="xy")
    raw = rng.hash2(s, gx, gy)
    f32 = np.float32
    u = (xs.astype(f32) + f32(0.5)) * f32(freq) / f32(size)
    iu = np.floor(u)
    t = u - iu
    i0 = iu.astype(np.uint32) % np.uint32(freq)
    i1 = (i0 + np.uint32(1)) % np.uint32(freq)
    sm = t * t * (f32(3.0) - f32(2.0) * t)
    X0, Y0 = np.meshgrid(i0, i0, indexing="xy")
    X1, Y1 = np.meshgrid(i1, i1, indexing="xy")
    SX, SY = np.meshgrid(sm, sm, indexing="xy")
    a = rng.u01(rng.hash2(s, X0, Y0))
    b = rng.u01(rng.hash2(s, X1, Y0))
    c = rng.u01(rng.hash2(s, X0, Y1))
    d = rng.u01(rng.hash2(s, X1, Y1))
    top = a + (b - a) * SX
    bot = c + (d - c) * SX
    val = top + (bot - top) * SY
    return val.astype(np.float32), raw


def ref_blur(img: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Separable periodic blur in float32, same tap order as the shader."""
    r = (len(w) - 1) // 2
    out = img
    for axis in (1, 0):  # x pass (dir=(1,0)) then y pass
        acc = np.zeros_like(out, dtype=np.float32)
        for i, k in enumerate(range(-r, r + 1)):
            acc += w[i] * np.roll(out, -k, axis=axis)
        out = acc
    return out


# ------------------------------------------------------------- GPU harness


class Kernels:
    """Pipelines and layouts for the probe kernels on one device."""

    def __init__(self, device, wg=WG):
        import wgpu

        self.wgpu = wgpu
        self.device = device
        self.wg = wg
        d = device
        S = wgpu.ShaderStage.COMPUTE
        self.bgl_uniform = d.create_bind_group_layout(
            entries=[
                {"binding": 0, "visibility": S, "buffer": {"type": "uniform"}},
                {"binding": 1, "visibility": S, "buffer": {"type": "uniform"}},
            ]
        )
        self.bgl_uniform_tab = d.create_bind_group_layout(
            entries=[
                {"binding": 0, "visibility": S, "buffer": {"type": "uniform"}},
                {"binding": 1, "visibility": S, "buffer": {"type": "uniform"}},
                {"binding": 2, "visibility": S, "buffer": {"type": "read-only-storage"}},
            ]
        )
        self.bgl_empty = d.create_bind_group_layout(entries=[])
        self.bgl_in1 = d.create_bind_group_layout(
            entries=[
                {
                    "binding": 0,
                    "visibility": S,
                    "texture": {"sample_type": "unfilterable-float", "view_dimension": "2d"},
                }
            ]
        )

        def out_bgl(fmts):
            return d.create_bind_group_layout(
                entries=[
                    {
                        "binding": i,
                        "visibility": S,
                        "storage_texture": {
                            "access": "write-only",
                            "format": f,
                            "view_dimension": "2d",
                        },
                    }
                    for i, f in enumerate(fmts)
                ]
            )

        self.bgl_out_noise = out_bgl(["r32float", "r32uint"])
        self.bgl_out = {f: out_bgl([f]) for f in ("r32float", "rgba32float")}

        t0 = time.perf_counter()
        self.noise = d.create_compute_pipeline(
            layout=d.create_pipeline_layout(
                bind_group_layouts=[self.bgl_uniform, self.bgl_empty, self.bgl_out_noise]
            ),
            compute={"module": d.create_shader_module(code=noise_wgsl(wg)), "entry_point": "main"},
        )
        self.compile_ms_first = (time.perf_counter() - t0) * 1e3
        self.blur = {}
        for f in ("r32float", "rgba32float"):
            self.blur[f] = d.create_compute_pipeline(
                layout=d.create_pipeline_layout(
                    bind_group_layouts=[self.bgl_uniform_tab, self.bgl_in1, self.bgl_out[f]]
                ),
                compute={"module": d.create_shader_module(code=blur_wgsl(f, wg)), "entry_point": "main"},
            )

    # -- resources
    def tex(self, size, fmt):
        U = self.wgpu.TextureUsage
        return self.device.create_texture(
            size=(size, size, 1),
            format=fmt,
            usage=U.STORAGE_BINDING | U.TEXTURE_BINDING | U.COPY_SRC | U.COPY_DST,
        )

    def ubuf(self, data: bytes):
        B = self.wgpu.BufferUsage
        return self.device.create_buffer_with_data(data=data, usage=B.UNIFORM)

    def ctx_bytes(self, size, seed, wrap=1):
        return uniforms.pack(
            uniforms.CTX_FIELDS,
            {"size": (size, size), "seed": seed, "wrap": wrap, "texel_density": 0.0,
             "has_coverage": 0, "has_island_id": 0},
        )

    # -- dispatch builders: return closures that record into a compute pass
    def noise_job(self, size, seed, node_seed, freq, out_val, out_hash):
        d = self.device
        bg0 = d.create_bind_group(
            layout=self.bgl_uniform,
            entries=[
                {"binding": 0, "resource": {"buffer": self.ubuf(self.ctx_bytes(size, seed))}},
                {"binding": 1, "resource": {"buffer": self.ubuf(
                    uniforms.pack(NOISE_PARAMS, {"freq": freq, "node_seed": node_seed}))}},
            ],
        )
        bg1 = d.create_bind_group(layout=self.bgl_empty, entries=[])
        bg2 = d.create_bind_group(
            layout=self.bgl_out_noise,
            entries=[
                {"binding": 0, "resource": out_val.create_view()},
                {"binding": 1, "resource": out_hash.create_view()},
            ],
        )
        n = (size + self.wg - 1) // self.wg

        def rec(cp):
            cp.set_pipeline(self.noise)
            cp.set_bind_group(0, bg0)
            cp.set_bind_group(1, bg1)
            cp.set_bind_group(2, bg2)
            cp.dispatch_workgroups(n, n, 1)

        return rec

    def blur_job(self, size, fmt, src, dst, weights, direction):
        d = self.device
        r = (len(weights) - 1) // 2
        B = self.wgpu.BufferUsage
        wbuf = d.create_buffer_with_data(data=weights.tobytes(), usage=B.STORAGE)
        bg0 = d.create_bind_group(
            layout=self.bgl_uniform_tab,
            entries=[
                {"binding": 0, "resource": {"buffer": self.ubuf(self.ctx_bytes(size, 0))}},
                {"binding": 1, "resource": {"buffer": self.ubuf(
                    uniforms.pack(BLUR_PARAMS, {"dir": direction, "radius": r}))}},
                {"binding": 2, "resource": {"buffer": wbuf}},
            ],
        )
        bg1 = d.create_bind_group(layout=self.bgl_in1, entries=[{"binding": 0, "resource": src.create_view()}])
        bg2 = d.create_bind_group(layout=self.bgl_out[fmt], entries=[{"binding": 0, "resource": dst.create_view()}])
        n = (size + self.wg - 1) // self.wg

        def rec(cp):
            cp.set_pipeline(self.blur[fmt])
            cp.set_bind_group(0, bg0)
            cp.set_bind_group(1, bg1)
            cp.set_bind_group(2, bg2)
            cp.dispatch_workgroups(n, n, 1)

        return rec

    def run(self, jobs, timer: GpuTimer | None = None):
        """jobs: list of (label, rec). One compute pass per job, one submit."""
        enc = self.device.create_command_encoder()
        for label, rec in jobs:
            tw = timer.pass_writes(label) if timer is not None else None
            cp = enc.begin_compute_pass(timestamp_writes=tw) if tw else enc.begin_compute_pass()
            rec(cp)
            cp.end()
        if timer is not None:
            timer.resolve(enc)
        self.device.queue.submit([enc.finish()])

    def read(self, tex, size, fmt):
        bpp = {"r32float": 4, "r32uint": 4, "rgba32float": 16}[fmt]
        dtype = np.uint32 if fmt == "r32uint" else np.float32
        ch = 4 if fmt == "rgba32float" else 1
        data = self.device.queue.read_texture(
            {"texture": tex, "mip_level": 0, "origin": (0, 0, 0)},
            {"offset": 0, "bytes_per_row": bpp * size},
            (size, size, 1),
        )
        a = np.frombuffer(data, dtype=dtype).reshape(size, size, ch)
        return a[..., 0] if ch == 1 else a

    def write(self, tex, arr, fmt):
        size = arr.shape[0]
        bpp = {"r32float": 4, "r32uint": 4, "rgba32float": 16}[fmt]
        self.device.queue.write_texture(
            {"texture": tex, "mip_level": 0, "origin": (0, 0, 0)},
            np.ascontiguousarray(arr),
            {"offset": 0, "bytes_per_row": bpp * size},
            (size, size, 1),
        )


# ------------------------------------------------------------------ probes


def probe_noise_blur(device, sizes=(512, 2048, 4096), seed=42, node_seed=3, freq=8,
                     sigma_frac=0.004, compare_blur_max=2048):
    """End-to-end: noise -> blur x -> blur y (ping-pong), readback, compare to numpy."""
    k = Kernels(device)
    out = {"compile_ms_first_pipeline": k.compile_ms_first, "sizes": {}}
    for size in sizes:
        with WgpuLogCollector() as logs:
            tv = k.tex(size, "r32float")
            th = k.tex(size, "r32uint")
            tb = k.tex(size, "r32float")
            w = gaussian_weights(sigma_frac, size)
            k.run([
                ("noise", k.noise_job(size, seed, node_seed, freq, tv, th)),
                ("blur_x", k.blur_job(size, "r32float", tv, tb, w, (1, 0))),
            ])
            val = k.read(tv, size, "r32float")
            raw = k.read(th, size, "r32uint")
            # ping-pong: tv is free again, y pass writes back into it
            k.run([("blur_y", k.blur_job(size, "r32float", tb, tv, w, (0, 1)))])
            blurred = k.read(tv, size, "r32float")
        rv, rraw = ref_noise(size, seed, node_seed, freq)
        rec = {
            "hash_bit_exact": bool(np.array_equal(raw, rraw)),
            "noise_bit_exact": bool(np.array_equal(val.view(np.uint32), rv.view(np.uint32))),
            "noise_max_abs_err": float(np.max(np.abs(val - rv))),
            "noise_range": [float(val.min()), float(val.max())],
            "blur_taps": int(len(w)),
            "wgpu_log": logs.messages(),
        }
        # seam check: the step across the wrap seam is no bigger than interior steps
        interior = float(np.max(np.abs(np.diff(val, axis=1))))
        seam = float(np.max(np.abs(val[:, 0] - val[:, -1])))
        rec["seam_step_vs_interior_max"] = [seam, interior]
        rec["seamless"] = seam <= interior * 1.0001
        if size <= compare_blur_max:
            rb = ref_blur(val, w)
            rec["blur_max_abs_err"] = float(np.max(np.abs(blurred - rb)))
            rec["blur_bit_exact"] = bool(np.array_equal(blurred.view(np.uint32), rb.view(np.uint32)))
        out["sizes"][str(size)] = rec
    return out


def probe_colour_blur(device, size=256):
    """rgba32float as sampled input (textureLoad) and write-only storage output."""
    k = Kernels(device)
    rng = np.random.default_rng(1)
    img = rng.random((size, size, 4), dtype=np.float32)
    with WgpuLogCollector() as logs:
        a = k.tex(size, "rgba32float")
        b = k.tex(size, "rgba32float")
        k.write(a, img, "rgba32float")
        w = gaussian_weights(0.01, size)
        k.run([("bx", k.blur_job(size, "rgba32float", a, b, w, (1, 0))),
               ("by", k.blur_job(size, "rgba32float", b, a, w, (0, 1)))])
        got = k.read(a, size, "rgba32float")
    ref = np.stack([ref_blur(img[..., c], w) for c in range(4)], axis=-1)
    return {"max_abs_err": float(np.max(np.abs(got - ref))), "wgpu_log": logs.messages()}


# -------------------------------------------------- formats and access modes

STORAGE_FORMATS = ["r32float", "r32uint", "r32sint", "rgba32float", "rg32float",
                   "rgba16float", "rgba8unorm"]
ACCESS = ["write-only", "read-only", "read-write"]
_WGSL_ACCESS = {"write-only": "write", "read-only": "read", "read-write": "read_write"}


def _scalar(fmt):
    if fmt.endswith("uint"):
        return "u32"
    if fmt.endswith("sint"):
        return "i32"
    return "f32"


def try_storage(device, fmt, access) -> str:
    """Return 'ok' or the first line of the error."""
    import wgpu

    S = wgpu.ShaderStage.COMPUTE
    sc = _scalar(fmt)
    acc = _WGSL_ACCESS[access]
    body = []
    if access != "write-only":
        body.append("let v = textureLoad(t, vec2<i32>(0, 0));")
    else:
        body.append(f"let v = vec4<{sc}>({sc}(1));")
    if access != "read-only":
        body.append("textureStore(t, vec2<i32>(1, 0), v);")
    else:
        body.append("_ = v;")
    code = f"""
@group(0) @binding(0) var t: texture_storage_2d<{fmt}, {acc}>;
@compute @workgroup_size(1) fn main() {{ {' '.join(body)} }}
"""
    try:
        with WgpuLogCollector() as logs:
            bgl = device.create_bind_group_layout(entries=[{
                "binding": 0, "visibility": S,
                "storage_texture": {"access": access, "format": fmt, "view_dimension": "2d"}}])
            pl = device.create_compute_pipeline(
                layout=device.create_pipeline_layout(bind_group_layouts=[bgl]),
                compute={"module": device.create_shader_module(code=code), "entry_point": "main"})
            tex = device.create_texture(size=(4, 4, 1), format=fmt,
                                        usage=wgpu.TextureUsage.STORAGE_BINDING)
            bg = device.create_bind_group(layout=bgl, entries=[{"binding": 0, "resource": tex.create_view()}])
            enc = device.create_command_encoder()
            cp = enc.begin_compute_pass()
            cp.set_pipeline(pl)
            cp.set_bind_group(0, bg)
            cp.dispatch_workgroups(1)
            cp.end()
            device.queue.submit([enc.finish()])
            device.queue.on_submitted_work_done_sync()
        if logs.records:
            return "logged: " + logs.messages()[0].splitlines()[0][:200]
        return "ok"
    except Exception as e:  # noqa: BLE001 - we record what wgpu raises
        msg = " ".join(str(e).split())
        return f"raised {type(e).__name__}: {msg[:300]}"


def try_sampled(device, fmt, sample_type, use_sampler: bool) -> str:
    import wgpu

    S = wgpu.ShaderStage.COMPUTE
    sc = _scalar(fmt)
    out_fmt = "r32uint" if sc == "u32" else "r32float"
    if use_sampler:
        code = """
@group(0) @binding(0) var t: texture_2d<f32>;
@group(0) @binding(1) var s: sampler;
@group(0) @binding(2) var o: texture_storage_2d<r32float, write>;
@compute @workgroup_size(1) fn main() {
  let v = textureSampleLevel(t, s, vec2<f32>(0.3, 0.3), 0.0);
  textureStore(o, vec2<i32>(0, 0), v); }"""
    else:
        code = f"""
@group(0) @binding(0) var t: texture_2d<{sc}>;
@group(0) @binding(2) var o: texture_storage_2d<{out_fmt}, write>;
@compute @workgroup_size(1) fn main() {{
  let v = textureLoad(t, vec2<i32>(1, 1), 0);
  textureStore(o, vec2<i32>(0, 0), v); }}"""
    try:
        with WgpuLogCollector() as logs:
            entries = [{"binding": 0, "visibility": S,
                        "texture": {"sample_type": sample_type, "view_dimension": "2d"}},
                       {"binding": 2, "visibility": S,
                        "storage_texture": {"access": "write-only", "format": out_fmt, "view_dimension": "2d"}}]
            if use_sampler:
                entries.append({"binding": 1, "visibility": S, "sampler": {"type": "filtering"}})
            bgl = device.create_bind_group_layout(entries=entries)
            pl = device.create_compute_pipeline(
                layout=device.create_pipeline_layout(bind_group_layouts=[bgl]),
                compute={"module": device.create_shader_module(code=code), "entry_point": "main"})
            U = wgpu.TextureUsage
            tex = device.create_texture(size=(4, 4, 1), format=fmt, usage=U.TEXTURE_BINDING | U.COPY_DST)
            o = device.create_texture(size=(1, 1, 1), format=out_fmt, usage=U.STORAGE_BINDING)
            res = [{"binding": 0, "resource": tex.create_view()},
                   {"binding": 2, "resource": o.create_view()}]
            if use_sampler:
                res.append({"binding": 1, "resource": device.create_sampler(
                    mag_filter="linear", min_filter="linear")})
            bg = device.create_bind_group(layout=bgl, entries=res)
            enc = device.create_command_encoder()
            cp = enc.begin_compute_pass()
            cp.set_pipeline(pl)
            cp.set_bind_group(0, bg)
            cp.dispatch_workgroups(1)
            cp.end()
            device.queue.submit([enc.finish()])
            device.queue.on_submitted_work_done_sync()
        if logs.records:
            return "logged: " + logs.messages()[0].splitlines()[0][:200]
        return "ok"
    except Exception as e:  # noqa: BLE001
        msg = " ".join(str(e).split())
        return f"raised {type(e).__name__}: {msg[:300]}"


# ------------------------------------------------------------- error probes


def _attempt(fn):
    """Run fn under a log collector; report raise vs log."""
    raised = None
    with WgpuLogCollector() as logs:
        try:
            fn()
        except Exception as e:  # noqa: BLE001
            raised = f"{type(e).__name__}: {' '.join(str(e).split())[:240]}"
    return {"raised": raised, "logged": [m.splitlines()[0][:240] for m in logs.messages()]}


def probe_errors(device, run_fatal=False):
    """run_fatal=True also runs cases that abort the process; use a child process."""
    import wgpu

    d = device
    S = wgpu.ShaderStage.COMPUTE
    k = Kernels(d)
    out = {}

    out["wgsl_syntax_error"] = _attempt(lambda: d.create_shader_module(
        code="@compute @workgroup_size(1) fn main() { let x = ; }"))
    out["wgsl_type_error"] = _attempt(lambda: d.create_shader_module(
        code="@compute @workgroup_size(1) fn main() { let x: u32 = 1.5; }"))

    def bad_layout():
        # shader expects r32float storage at binding 0; layout says rgba32float
        bgl = d.create_bind_group_layout(entries=[{"binding": 0, "visibility": S, "storage_texture": {
            "access": "write-only", "format": "rgba32float", "view_dimension": "2d"}}])
        m = d.create_shader_module(code="""
@group(0) @binding(0) var t: texture_storage_2d<r32float, write>;
@compute @workgroup_size(1) fn main() { textureStore(t, vec2<i32>(0,0), vec4<f32>(1.0)); }""")
        d.create_compute_pipeline(layout=d.create_pipeline_layout(bind_group_layouts=[bgl]),
                                  compute={"module": m, "entry_point": "main"})
    out["pipeline_layout_mismatch"] = _attempt(bad_layout)

    def bad_bind_group():
        t = d.create_texture(size=(4, 4, 1), format="rgba32float",
                             usage=wgpu.TextureUsage.STORAGE_BINDING)
        d.create_bind_group(layout=k.bgl_out["r32float"], entries=[{"binding": 0, "resource": t.create_view()}])
    out["bind_group_wrong_format"] = _attempt(bad_bind_group)

    def missing_bind_group():
        enc = d.create_command_encoder()
        cp = enc.begin_compute_pass()
        cp.set_pipeline(k.noise)
        cp.dispatch_workgroups(1, 1, 1)
        cp.end()
        d.queue.submit([enc.finish()])
    out["dispatch_missing_bind_group"] = _attempt(missing_bind_group)

    def too_many_workgroups():
        size = 64
        tv, th = k.tex(size, "r32float"), k.tex(size, "r32uint")
        rec = k.noise_job(size, 1, 1, 4, tv, th)
        enc = d.create_command_encoder()
        cp = enc.begin_compute_pass()
        rec(cp)
        cp.dispatch_workgroups(d.limits["max-compute-workgroups-per-dimension"] + 1, 1, 1)
        cp.end()
        d.queue.submit([enc.finish()])
    out["dispatch_over_limit"] = _attempt(too_many_workgroups)

    def destroyed_texture():
        size = 64
        tv, th = k.tex(size, "r32float"), k.tex(size, "r32uint")
        rec = k.noise_job(size, 1, 1, 4, tv, th)
        enc = d.create_command_encoder()
        cp = enc.begin_compute_pass()
        rec(cp)
        cp.end()
        cb = enc.finish()
        tv.destroy()
        d.queue.submit([cb])
        d.queue.on_submitted_work_done_sync()
    # Submitting a destroyed texture aborts the whole process: wgpu-native
    # panics inside wgpuQueueSubmit. Only run it in a child process.
    if run_fatal:
        out["submit_destroyed_texture"] = _attempt(destroyed_texture)

    def write_oob():
        t = k.tex(16, "r32float")
        d.queue.write_texture({"texture": t, "mip_level": 0, "origin": (8, 8, 0)},
                              np.zeros((16, 16), np.float32), {"offset": 0, "bytes_per_row": 64},
                              (16, 16, 1))
        d.queue.on_submitted_work_done_sync()
    out["queue_write_texture_out_of_bounds"] = _attempt(write_oob)

    def big_storage_binding():
        n = d.limits["max-storage-buffer-binding-size"] + 256
        if n > d.limits["max-buffer-size"]:
            raise RuntimeError("skip: binding limit equals buffer limit")
        buf = d.create_buffer(size=n, usage=wgpu.BufferUsage.STORAGE)
        bgl = d.create_bind_group_layout(entries=[{"binding": 0, "visibility": S,
                                                   "buffer": {"type": "read-only-storage"}}])
        d.create_bind_group(layout=bgl, entries=[{"binding": 0, "resource": {"buffer": buf}}])
    out["storage_binding_over_limit"] = _attempt(big_storage_binding)

    # repeated identical error: does wgpu-py keep logging it?
    try:
        import logging
        h = WgpuLogCollector()
        logging.getLogger("wgpu").addHandler(h)  # no dedup reset on purpose
        for _ in range(12):
            try:
                missing_bind_group()
            except Exception:  # noqa: BLE001
                pass
        logging.getLogger("wgpu").removeHandler(h)
        out["repeat_12x_records_without_reset"] = len(h.records)
    except Exception as e:  # noqa: BLE001
        out["repeat_12x_records_without_reset"] = f"error {e}"
    return out


# ---------------------------------------------------------- uniform layout


def probe_uniform_layout(device):
    """Echo every field of a generated struct back through a storage buffer."""
    import struct as st

    import wgpu

    fields = [("a", "f32"), ("b", "vec2<f32>"), ("c", "u32"), ("d", "vec4<f32>"),
              ("e", "i32"), ("f", "vec2<u32>"), ("g", "f32"), ("h", "vec4<i32>")]
    vals = {"a": 1.5, "b": (2.5, 3.5), "c": 7, "d": (4.0, 5.0, 6.0, 7.0), "e": -3,
            "f": (11, 12), "g": 9.25, "h": (-1, -2, -3, -4)}
    members, size = uniforms.layout(fields)
    # Shader writes each component as raw u32 bits, in member order.
    stores = []
    i = 0
    for name, ty, _ in members:
        n = 1 if "vec" not in ty else int(ty[3])
        for c in range(n):
            comp = f"p.{name}" if n == 1 else f"p.{name}[{c}]"
            stores.append(f"o[{i}] = bitcast<u32>({comp});")
            i += 1
    code = f"""
{uniforms.wgsl_struct("P", fields)}
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read_write> o: array<u32>;
@compute @workgroup_size(1) fn main() {{ {' '.join(stores)} }}"""
    S = wgpu.ShaderStage.COMPUTE
    B = wgpu.BufferUsage
    with WgpuLogCollector() as logs:
        bgl = device.create_bind_group_layout(entries=[
            {"binding": 0, "visibility": S, "buffer": {"type": "uniform"}},
            {"binding": 1, "visibility": S, "buffer": {"type": "storage"}}])
        pl = device.create_compute_pipeline(
            layout=device.create_pipeline_layout(bind_group_layouts=[bgl]),
            compute={"module": device.create_shader_module(code=code), "entry_point": "main"})
        ub = device.create_buffer_with_data(data=uniforms.pack(fields, vals), usage=B.UNIFORM)
        ob = device.create_buffer(size=4 * i, usage=B.STORAGE | B.COPY_SRC)
        bg = device.create_bind_group(layout=bgl, entries=[
            {"binding": 0, "resource": {"buffer": ub}}, {"binding": 1, "resource": {"buffer": ob}}])
        enc = device.create_command_encoder()
        cp = enc.begin_compute_pass()
        cp.set_pipeline(pl)
        cp.set_bind_group(0, bg)
        cp.dispatch_workgroups(1)
        cp.end()
        device.queue.submit([enc.finish()])
        got = np.frombuffer(device.queue.read_buffer(ob), dtype=np.uint32)
    expect = []
    for name, ty, _ in members:
        v = vals[name]
        v = v if isinstance(v, tuple) else (v,)
        ch = {"f": "f", "i": "i", "u": "I"}[ty.split("<")[-1][0] if "vec" in ty else ty[0]]
        expect += list(np.frombuffer(st.pack("<" + ch * len(v), *v), dtype=np.uint32))
    return {"struct_size": size, "offsets": {n: o for n, _, o in members},
            "echo_match": bool(np.array_equal(got, np.array(expect, dtype=np.uint32))),
            "wgpu_log": logs.messages()}


# --------------------------------------------------------------- limits
