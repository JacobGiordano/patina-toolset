"""Property-test harness: every registered node gets these checks for free.

See docs/internals.md, section 2.3. Each ``check_*`` function takes a node
declaration and an ``Evaluator`` (or a device) and raises ``PropertyFailure``
with a readable message when the node breaks the property. ``tests/test_node_properties.py``
parametrises them over ``get_registry()``; ``tests/test_harness_selftest.py``
proves that they fail on deliberately broken nodes.

| Check | Applies to | Property |
|---|---|---|
| ``check_lint`` | every node | the node's WGSL declares no Params/Ctx struct, binding or RNG of its own |
| ``check_param_echo`` | every kernel | the generated Params struct and the packer agree, member by member, with what each parameter type promises (GPU echo) |
| ``check_reference`` | nodes with ``reference`` | WGSL output matches the numpy reference within ``tests.reference_tol + tests.reference_rtol * abs(ref)`` |
| ``check_seam`` | tileable generators | the last-to-first column/row step looks like an interior step; same for the first derivative |
| ``check_roll`` | tileable nodes with inputs | ``f(roll(x, k)) == roll(f(x), k)`` within ``tests.roll_tol`` for random shifts; optional inputs bound in half the cases |
| ``check_determinism`` | every node | same params: bit-identical; other seed: different (seeded nodes); unrelated nodes rendered in the same evaluation: no change |
| ``check_fresh_process`` | every node | a fresh Python process renders the same bytes |
| ``check_ranges`` | every node | no NaN/Inf; outputs inside ``ranges`` for 20 fuzzed in-range parameter sets |
| ``check_resolution`` | ``res_stable`` nodes | 2048 box-downsampled to 512 vs a direct 512 render, defaults and each parameter's upper end: mean abs difference under ``tests.res_tol`` and ``tests.res_rel_tol`` x what the node does |

Inputs for filters: uniform noise in [0, 1] (seeded) for roll, reference and
range checks; a smooth periodic function sampled at the texel centres for the
resolution check (16-32 cycles per tile, so 512 and 2048 see the same signal). Id inputs are small
integer cells. Declared ranges are promises for inputs in [0, 1].
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import struct
import subprocess
import sys

import numpy as np

from patina.core import registry as R
from patina.core import uniforms
from patina.core.evaluator import FEED_TYPE, EvaluationError, Evaluator

DEFAULT_SEED = 1234
PREFIX_OUTPUT = "__prefix_"   # outputs node_doc adds for the prefix nodes
RANGE_SAMPLES = 20


class PropertyFailure(AssertionError):
    pass


def fail(decl, check, msg):
    raise PropertyFailure(f"[{getattr(decl, 'label', decl.name)}] {check}: {msg}")


# --------------------------------------------------------------------------
# Cases: one per node, or one per tested resolution of a polymorphic node


def case_id(decl, types: dict) -> str:
    if not types:
        return decl.name
    return f"{decl.name}[{','.join(str(types[n]) for n in decl.poly_inputs() if n in types)}]"


def cases(registry) -> list[tuple[str, object]]:
    """(id, declaration) pairs the harness runs: a plain node once; a polymorphic node once per
    ``NodeDecl.test_resolutions()``, specialised (ids like ``levels[Color]``, ``add[Gray,Color]``).
    Hidden internal nodes (the layer stack's) are included."""
    out = []
    for d in registry.all_nodes():
        if not d.polymorphic:
            out.append((d.name, d))
            continue
        for types in d.test_resolutions():
            out.append((case_id(d, types), d.specialise(types)))
    return out


def concrete(decl):
    """A generic polymorphic declaration -> its first tested resolution (others pass through)."""
    if getattr(decl, "polymorphic", False):
        return decl.specialise(decl.test_resolutions()[0])
    return decl


def lookup_case(registry, cid: str):
    """The declaration for a case id from ``cases``."""
    name, _, rest = cid.partition("[")
    d = registry.lookup_internal(name)   # hidden internal nodes too
    if not rest:
        return d
    names = [n for n in d.poly_inputs() if n in d.inputs]
    return d.specialise(dict(zip(names, rest.rstrip("]").split(","))))


# --------------------------------------------------------------------------
# Building single-node graphs


def noise_input(ftype, size, rng) -> np.ndarray:
    w, h = size
    if ftype == "Id":
        cells = rng.integers(1, 16, size=(8, 8)).astype(np.uint32)
        return np.repeat(np.repeat(cells, -(-h // 8), 0), -(-w // 8), 1)[:h, :w].copy()
    ch = {"Gray": 1, "Vec2": 2, "Color": 4, "Vec3": 4}[str(ftype)]
    a = rng.random((h, w, ch), dtype=np.float32)
    if ftype == "Color":
        a[..., 3] = 1.0
    if ftype == "Vec3":
        a[..., 3] = 0.0
    return a[..., 0].copy() if ch == 1 else a


def smooth_input(ftype, size, salt=0) -> np.ndarray:
    """A smooth periodic signal sampled at texel centres; the same function at every size."""
    w, h = size
    u = (np.arange(w, dtype=np.float64) + 0.5) / w
    v = (np.arange(h, dtype=np.float64) + 0.5) / h
    U, V = np.meshgrid(u, v, indexing="xy")
    rng = np.random.default_rng(1000 + salt)

    def chan():
        # 16-32 cycles per tile: 16-32 texels per cycle at 512, so a texel-sized kernel shows
        a, b, c, d = rng.integers(16, 33, 4)
        p, q = rng.random(2) * 2 * np.pi
        return (0.5 + 0.25 * np.sin(2 * np.pi * (a * U + b * V) + p)
                + 0.2 * np.cos(2 * np.pi * (c * U - d * V) + q)).astype(np.float32)

    if ftype == "Id":
        return (1 + (np.floor(U * 4) + 4 * np.floor(V * 4))).astype(np.uint32)
    ch = {"Gray": 1, "Vec2": 2, "Color": 4, "Vec3": 4}[str(ftype)]
    a = np.stack([chan() for _ in range(ch)], axis=-1)
    if ftype == "Color":
        a[..., 3] = 1.0
    if ftype == "Vec3":
        a[..., 3] = 0.0
    return a[..., 0].copy() if ch == 1 else a


def node_doc(decl, params, input_names, seed=DEFAULT_SEED, prefix=()):
    """IR doc: upload nodes for the given inputs, then the node; outputs = all its outputs."""
    nodes = [{k: v for k, v in n.items() if k != "output"} for n in prefix]
    feeds_ids = {}
    for name in input_names:
        nid = f"n{len(nodes)}"
        nodes.append({"id": nid, "type": FEED_TYPE, "version": 1, "params": {}, "inputs": {}})
        feeds_ids[name] = nid
    tid = f"n{len(nodes)}"
    nodes.append({"id": tid, "type": decl.name, "version": decl.version,
                  "params": dict(params),
                  "inputs": {n: f"{feeds_ids[n]}.out" for n in input_names}})
    doc = {"patina_ir": 1, "kind": "material", "seed": seed, "wrap": True, "nodes": nodes,
           "outputs": {o: f"{tid}.{o}" for o in decl.outputs}}
    # Evaluation is lazy: prefix nodes run only when an output asks for them.
    for n in prefix:
        doc["outputs"][PREFIX_OUTPUT + n["id"]] = f"{n['id']}.{n.get('output', 'out')}"
    return doc, feeds_ids


def run_node(ev: Evaluator, decl, params, inputs: dict, size, seed=DEFAULT_SEED, prefix=()):
    """Render one node with numpy arrays as inputs. Returns {output: array}."""
    doc, ids = node_doc(decl, params, list(inputs), seed, prefix)
    types = decl.all_inputs()
    feeds = {ids[n]: {"out": (a, str(types[n])) if not R.is_generic(types[n]) else a}
             for n, a in inputs.items()}
    return ev.evaluate(doc, size=size, feeds=feeds, allow_internal=True).fields


def make_inputs(decl, size, rng, bind_optional=False, smooth=False, salt=0):
    names = list(decl.inputs) + (list(decl.optional_inputs) if bind_optional else [])
    types = concrete(decl).all_inputs()
    if smooth:
        return {n: smooth_input(types[n], size, salt + i) for i, n in enumerate(names)}
    return {n: noise_input(types[n], size, rng) for n in names}


def fuzz_params(decl, rng) -> dict:
    out = {}
    for p in decl.params:
        f = decl.tests.fuzz_overrides.get(p.name)
        out[p.name] = f(rng) if f is not None else p.sample(rng)
    return decl.full_params(out)


def _ctx(size, seed=DEFAULT_SEED, decl=None):
    types = ()
    if decl is not None:
        types = tuple((n, str(t)) for n, t in {**decl.all_inputs(), **decl.outputs}.items())
    return R.Context(size=tuple(size), seed=seed, wrap=True, types=types)


def _skip(decl, check):
    return check in decl.tests.skip


# --------------------------------------------------------------------------
# Checks


_LINT = re.compile(r"^\s*(struct\s+(Params|Ctx)\b|@group\s*\(|@binding\s*\(|fn\s+(lowbias32|hash_seed|hash2|u01)\b)",
                   re.M)


# ((p % n) + n) % n: signed % of a negative value is wrong on the NVIDIA driver; use wrap_coord.
_SIGNED_MOD = re.compile(r"\(\s*\(\s*[\w.]+\s*%\s*[\w.]+\s*\)\s*\+\s*[\w.]+\s*\)\s*%")


def lint_wgsl(text: str) -> list[str]:
    code = "\n".join(line.split("//", 1)[0] for line in text.splitlines())
    return ([m.group(0).strip() for m in _LINT.finditer(code)]
            + [m.group(0).strip() + " (use wrap_coord)" for m in _SIGNED_MOD.finditer(code)])


def check_lint(decl):
    decl = concrete(decl)
    for k in decl.kernels():
        bad = lint_wgsl(k.node_source())
        if bad:
            fail(decl, "lint", f"kernel {k.name} ({k.wgsl}) declares {bad}; the generator writes "
                               "Params, Ctx, bindings and the RNG (internals 2.2/2.3)")
        if "@workgroup_size(8, 8)" not in k.node_source().replace(" ", "").replace(",", ", "):
            fail(decl, "lint", f"kernel {k.name}: entry must use @workgroup_size(8, 8)")


# What each parameter type promises to put in its uniform slot, independent of
# the packer: struct format characters per component.
_PROMISE = {"Float": "f", "Length": "f", "Int": "i", "Seed": "I", "Bool": "I", "Enum": "I",
            "Vec2Param": "ff", "IntVec2Param": "ii", "ColorParam": "ffff",
            "Vec3Param": "ffff"}
_WGSL_FMT = {"f32": "f", "i32": "i", "u32": "I", "vec2<f32>": "ff", "vec2<i32>": "ii",
             "vec2<u32>": "II", "vec4<f32>": "ffff", "vec4<i32>": "iiii", "vec4<u32>": "IIII"}


def _echo(device, k: R.Kernel, packed: bytes, nwords_by_member: list[tuple[str, int]]):
    import wgpu

    members, _ = uniforms.layout(k.params)
    stores, i = [], 0
    for name, ty, _ in members:
        n = len(_WGSL_FMT[ty])
        for c in range(n):
            comp = f"params.{name}" if n == 1 else f"params.{name}[{c}]"
            stores.append(f"echo[{i}] = bitcast<u32>({comp});")
            i += 1
    if not stores:
        stores.append("echo[0] = params._unused.x;")
        i = 1
    code = "\n".join([
        uniforms.wgsl_struct("Ctx", uniforms.CTX_FIELDS),
        uniforms.wgsl_struct("Params", k.params),
        "@group(0) @binding(1) var<uniform> params: Params;",
        "@group(0) @binding(3) var<storage, read_write> echo: array<u32>;",
        "@compute @workgroup_size(1) fn main() {", *stores, "}"])
    S = wgpu.ShaderStage.COMPUTE
    B = wgpu.BufferUsage
    bgl = device.create_bind_group_layout(entries=[
        {"binding": 1, "visibility": S, "buffer": {"type": "uniform"}},
        {"binding": 3, "visibility": S, "buffer": {"type": "storage"}}])
    pipe = device.create_compute_pipeline(
        layout=device.create_pipeline_layout(bind_group_layouts=[bgl]),
        compute={"module": device.create_shader_module(code=code), "entry_point": "main"})
    ub = device.create_buffer_with_data(data=packed, usage=B.UNIFORM)
    ob = device.create_buffer(size=4 * i, usage=B.STORAGE | B.COPY_SRC)
    bg = device.create_bind_group(layout=bgl, entries=[
        {"binding": 1, "resource": {"buffer": ub}}, {"binding": 3, "resource": {"buffer": ob}}])
    enc = device.create_command_encoder()
    cp = enc.begin_compute_pass()
    cp.set_pipeline(pipe)
    cp.set_bind_group(0, bg)
    cp.dispatch_workgroups(1)
    cp.end()
    device.queue.submit([enc.finish()])
    return list(np.frombuffer(device.queue.read_buffer(ob), dtype=np.uint32))


def _words(fmt: str, value) -> list[int]:
    v = value if isinstance(value, (tuple, list)) else (value,)
    if len(v) != len(fmt):
        return []
    return list(np.frombuffer(struct.pack("<" + fmt, *v), dtype=np.uint32))


def check_param_echo(decl, device, rng=None):
    """GPU echo of every Params member against the declared parameter types."""
    decl = concrete(decl)
    rng = rng or np.random.default_rng(7)
    ctx = _ctx((256, 256))
    if decl.passes is None:
        k = decl.kernel()
        params = fuzz_params(decl, rng)
        bound = {n for n in decl.optional_inputs if rng.random() < 0.5}
        expect = []
        for p in decl.params:
            if not p.wgsl:  # list parameters travel in the table, not in Params
                continue
            fmt = _PROMISE.get(p.type)
            if fmt is None:
                fail(decl, "param_echo", f"parameter type {p.type} has no layout promise")
            kv = p.kernel_value(params[p.name], ctx)
            if p.type in ("Bool",):
                kv = 1 if kv else 0
            if p.type == "Enum":
                kv = p.choices.index(kv)
            expect += _words(fmt, kv) or [None] * len(fmt)
        for n in decl.optional_inputs:
            expect.append(1 if n in bound else 0)
        packed = k.pack_params(decl.pack_values(params, ctx, bound))
        kernels = [(k, packed, expect)]
    else:
        kernels = []
        for k in decl.kernels():
            vals, expect = {}, []
            for name, ty in k.params:
                fmt = _WGSL_FMT[ty]
                comps = tuple(float(rng.uniform(-8, 8)) if c == "f" else
                              int(rng.integers(-1000, 1000)) if c == "i" else
                              int(rng.integers(0, 2**32)) for c in fmt)
                vals[name] = comps if len(comps) > 1 else comps[0]
                expect += _words(fmt, comps)
            kernels.append((k, k.pack_params(vals), expect))
    for k, packed, expect in kernels:
        got = _echo(device, k, packed, [])
        if not k.params:
            continue
        if [int(x) for x in got] != [None if e is None else int(e) for e in expect]:
            fail(decl, "param_echo",
                 f"kernel {k.name}: uniform words read back {[hex(x) for x in got]} but the "
                 f"declared parameter types promise {[None if e is None else hex(e) for e in expect]}; "
                 f"the Params struct ({k.params}) and the packed bytes disagree")


def check_reference(decl, ev, rng=None, samples=3, sizes=None):
    decl = concrete(decl)
    ref = decl.reference_fn()
    if ref is None:
        fail(decl, "reference", "no numpy reference declared (reference=module:function)")
    rng = rng or np.random.default_rng(11)
    tol = decl.tests.reference_tol
    rtol = getattr(decl.tests, "reference_rtol", 0.0)
    sizes = sizes or (64, decl.tests.size)
    for size in sizes:
        cases = [decl.full_params({})] + [fuzz_params(decl, rng) for _ in range(samples)]
        for i, params in enumerate(cases):
            sz = (size, size)
            ins = make_inputs(decl, sz, rng, bind_optional=bool(i % 2))
            got = run_node(ev, decl, params, ins, sz)
            ctx = _ctx(sz, decl=decl)
            want = ref(ctx, ins, decl.kernel_values(params, ctx))
            if not isinstance(want, dict):
                want = {decl.default_output: want}
            for o in decl.outputs:
                g, w = got[o], np.asarray(want[o])
                if g.shape != w.shape:
                    fail(decl, "reference", f"{o}: shape {g.shape} vs reference {w.shape}")
                share = getattr(decl.tests, "reference_id_share", 0.0)
                if decl.outputs[o] == "Id" and share > 0.0:
                    # a float choice between two near-equal distances (TestSpec.reference_id_share)
                    off = float(np.mean(g != w))
                    if off > share:
                        fail(decl, "reference", f"{o} at {size}px, params {params}: {off:.3%} of texels "
                             f"differ from numpy (limit {share:.3%})")
                    continue
                # Absolute plus relative: |gpu - ref| <= tol + rtol * |ref| (rtol is 0 unless the
                # node opts in; see TestSpec.reference_rtol).
                diff = np.abs(g.astype(np.float64) - w.astype(np.float64))
                excess = diff - rtol * np.abs(w.astype(np.float64))
                err = float(excess.max())
                if np.mean(~(excess <= tol)) <= getattr(decl.tests, "reference_tie_share", {}).get(o, 0.0):
                    continue      # near-ties (TestSpec.reference_tie_share)
                if not err <= tol:
                    yx = np.unravel_index(np.argmax(excess), g.shape)
                    what = (f"max abs error {err:.3g} > {tol:g}" if not rtol else
                            f"error {float(diff[yx]):.3g} > {tol:g} + {rtol:.3g} x |ref|")
                    fail(decl, "reference",
                         f"{o} at {size}px, params {params}: {what} "
                         f"(first worst texel y,x={yx[:2]}: gpu {g[yx]}, numpy {w[yx]})")


def _seam_ratio(a, axis):
    a = a.astype(np.float64)
    if a.ndim == 3:
        a = a.reshape(a.shape[0], a.shape[1], -1)
    else:
        a = a[..., None]
    d = np.abs(np.diff(a, axis=axis))
    interior = d.mean()
    first = np.take(a, 0, axis=axis)
    last = np.take(a, -1, axis=axis)
    seam = np.abs(first - last).mean()
    return seam, interior


def check_seam(decl, ev, rng=None, samples=2):
    """Seam step <= 1.5 x mean interior step, on the field and its derivative."""
    decl = concrete(decl)
    rng = rng or np.random.default_rng(13)
    size = decl.tests.size
    for params in [decl.full_params({})] + [fuzz_params(decl, rng) for _ in range(samples)]:
        out = run_node(ev, decl, params, make_inputs(decl, (size, size), rng), (size, size))
        for o, a in out.items():
            a = a.astype(np.float64)
            for axis, what in ((1, "columns"), (0, "rows")):
                for deriv in (False, True):
                    f = (np.roll(a, -1, axis=axis) - a) if deriv else a
                    seam, inner = _seam_ratio(f, axis)
                    if seam > 1.5 * inner + 1e-6:
                        fail(decl, "seam",
                             f"{o}{' derivative' if deriv else ''}: step across the {what} seam "
                             f"{seam:.4g} > 1.5 x interior step {inner:.4g} (params {params})")


def check_roll(decl, ev, rng=None, samples=3):
    """f(roll(x, k)) == roll(f(x), k): the filter treats the image as a torus."""
    decl = concrete(decl)
    rng = rng or np.random.default_rng(17)
    size = decl.tests.size
    sz = (size, size)
    cases = [decl.full_params({})] + [fuzz_params(decl, rng) for _ in range(samples)]
    for i, params in enumerate(cases):
        ins = make_inputs(decl, sz, rng, bind_optional=bool(i % 2))
        base = run_node(ev, decl, params, ins, sz)
        kv = decl.kernel_values(params, _ctx(sz))
        for shift in [(int(rng.integers(1, size)), int(rng.integers(1, size))), (size // 2, 3)]:
            rolled = {n: np.roll(a, shift, axis=(0, 1)) for n, a in ins.items()}
            got = run_node(ev, decl, params, rolled, sz)
            tol = decl.tests.roll_tol
            tol = tol(kv, size, shift) if callable(tol) else tol
            for o in decl.outputs:
                want = np.roll(base[o], shift, axis=(0, 1))
                err = float(np.abs(got[o].astype(np.float64) - want).max())
                if not err <= tol:
                    fail(decl, "roll",
                         f"{o}: shifting the input by {shift} changed the output by {err:.3g} "
                         f"(> {tol:g}) beyond the same shift; params {params}. The node does not "
                         "wrap (check every textureLoad goes through load_wrapped/wrap_coord)")


def _bytes(fields):
    return {k: hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest()
            for k, v in sorted(fields.items())}


def determinism_case(decl, size=64):
    """The fixed render used by the determinism checks (also in the fresh process)."""
    rng = np.random.default_rng(23)
    params = fuzz_params(decl, rng)
    ins = make_inputs(decl, (size, size), rng)
    return params, ins


def _unrelated_prefix(ev, decl):
    reg = ev.registry
    out = []
    for name in ("perlin", "const_gray", "const_color"):
        d = reg.lookup(name)
        if d is not None and d.name != decl.name:
            out.append({"id": f"n{len(out)}", "type": name, "version": d.version,
                        "params": fuzz_params(d, np.random.default_rng(len(out))), "inputs": {},
                        "output": d.default_output})
    return out


def check_determinism(decl, ev):
    decl = concrete(decl)
    size = 64
    params, ins = determinism_case(decl, size)
    sz = (size, size)
    a = run_node(ev, decl, params, ins, sz)
    b = run_node(ev, decl, params, ins, sz)
    if _bytes(a) != _bytes(b):
        fail(decl, "determinism", "two renders with the same parameters differ")
    if decl.has_seed():
        for p in decl.params:
            if isinstance(p, R.Seed):
                q = dict(params)
                q[p.name] = (params[p.name] + 1) & 0xFFFFFFFF
                c = run_node(ev, decl, q, ins, sz)
                if _bytes(c) == _bytes(a):
                    fail(decl, "determinism", f"changing seed param {p.name!r} did not change the output")
        c = run_node(ev, decl, params, ins, sz, seed=DEFAULT_SEED + 1)
        if _bytes(c) == _bytes(a):
            fail(decl, "determinism", "changing the recipe seed (ctx.seed) did not change the output")
    prefix = _unrelated_prefix(ev, decl)
    c = run_node(ev, decl, params, ins, sz, prefix=prefix)
    ran = [k for k in c if k.startswith(PREFIX_OUTPUT)]
    if len(ran) != len(prefix):
        fail(decl, "determinism", f"the unrelated prefix did not run ({len(ran)} of {len(prefix)} outputs)")
    c = {k: v for k, v in c.items() if not k.startswith(PREFIX_OUTPUT)}
    if _bytes(c) != _bytes(a):
        fail(decl, "determinism", f"adding unrelated nodes {[n['type'] for n in prefix]} in front "
                                  "of the node changed its output")


def fresh_process_hashes(names: list[str]) -> dict:
    """Render determinism_case for each node in a new Python process; returns {name: hashes}."""
    code = ("import json,sys;from patina.testing.properties import _hashes_main;"
            "print(json.dumps(_hashes_main(sys.argv[1:])))")
    env = dict(os.environ)
    env.setdefault("PATINA_DEVICE", "cpu")
    r = subprocess.run([sys.executable, "-c", code, *names], capture_output=True, text=True,
                       env=env, timeout=300)
    if r.returncode != 0:
        raise PropertyFailure(f"fresh process failed ({r.returncode}):\n{r.stderr[-3000:]}")
    return json.loads(r.stdout.strip().splitlines()[-1])


def _hashes_main(names):
    from patina.core.device import default_device
    from patina.core.evaluator import get_evaluator
    from patina.core.registry import get_registry

    spec = os.environ.get("PATINA_DEVICE", "cpu")
    # 64 px renders: the usual 2 GiB guard would send this process to the CPU while the suite itself holds the GPU
    record = default_device(spec, need_mib=256)[0]
    ev, _ = get_evaluator(None, spec=spec)
    reg = get_registry()
    out = {"device": record.device}
    for n in names:
        d = lookup_case(reg, n)
        params, ins = determinism_case(d)
        out[n] = _bytes(run_node(ev, d, params, ins, (64, 64)))
    return out


def check_fresh_process(decl, ev, fresh: dict):
    decl = concrete(decl)
    params, ins = determinism_case(decl)
    here = _bytes(run_node(ev, decl, params, ins, (64, 64)))
    from patina.core.device import default_device
    mine = default_device(os.environ.get("PATINA_DEVICE", "cpu"))[0].device
    if fresh["device"] != mine:
        fail(decl, "determinism", f"the fresh process ran on {fresh['device']}, this one on {mine} (too little free video "
                                  "memory?): nothing was compared")
    if fresh.get(getattr(decl, "label", decl.name)) != here:
        fail(decl, "determinism", "a fresh process rendered different bytes for the same parameters")


def check_ranges(decl, ev, rng=None, samples=RANGE_SAMPLES):
    decl = concrete(decl)
    rng = rng or np.random.default_rng(29)
    size = 64
    sz = (size, size)
    for i in range(samples):
        params = decl.full_params({}) if i == 0 else fuzz_params(decl, rng)
        ins = make_inputs(decl, sz, rng, bind_optional=bool(i % 2))
        try:
            out = run_node(ev, decl, params, ins, sz)
        except EvaluationError as e:  # the evaluator raises E501 for NaN/Inf before we see the array
            if any(d["code"] == "E501" for d in e.diagnostics):
                fail(decl, "ranges", f"NaN/Inf for params {params} ({e})")
            raise
        ranges = decl.output_ranges(params) or {}
        for o, a in out.items():
            if a.dtype.kind == "f" and not np.isfinite(a).all():
                fail(decl, "ranges", f"{o}: NaN/Inf for params {params}")
            if o in ranges and ranges[o] is not None:
                lo, hi = ranges[o]
                eps = 1e-5 * max(1.0, abs(lo), abs(hi))
                vals = a[..., :3] if decl.outputs[o] in ("Color", "Vec3") else a  # A / W are not data
                if vals.min() < lo - eps or vals.max() > hi + eps:
                    fail(decl, "ranges", f"{o}: values [{vals.min():.6g}, {vals.max():.6g}] leave "
                                         f"the declared range [{lo}, {hi}] for params {params}")


def box_down(a: np.ndarray, f: int) -> np.ndarray:
    h, w = a.shape[:2]
    a = a.astype(np.float64).reshape(h // f, f, w // f, f, *a.shape[2:])
    return a.mean(axis=(1, 3))


def resolution_cases(decl) -> list[dict]:
    """Defaults, plus each numeric parameter at the upper end of its range (``res_limits`` caps it)."""
    cases = [decl.full_params({})]
    for p in decl.params:
        if p.type not in ("Float", "Length", "Int"):
            continue
        top = min(p.max, decl.tests.res_limits.get(p.name, p.max))
        if top != p.default:
            cases.append(decl.full_params({p.name: top}))
    return cases


def check_resolution(decl, ev, lo=512, hi=2048):
    """2048 box-downsampled vs a direct 512 render, for the defaults and each parameter's upper end.

    The input has 16-32 cycles per tile. The mean difference must stay under ``res_tol`` (absolute)
    and under ``res_rel_tol`` times what the node does at 512: ``|f(x) - x|`` for a filter whose
    output has the input's shape, the output's mean deviation otherwise. The floor is twice the
    input's own downsampling difference (a point sample is not a box average) plus 1e-4.
    """
    decl = concrete(decl)
    xs = make_inputs(decl, (lo, lo), None, smooth=True)
    xb = make_inputs(decl, (hi, hi), None, smooth=True)
    floor = 1e-4 + 2 * max([float(np.abs(box_down(xb[n], hi // lo) - xs[n]).mean())
                            for n in xs if decl.all_inputs()[n] != "Id"] + [0.0])
    first = next((xs[n] for n in decl.inputs if decl.all_inputs()[n] != "Id"), None)
    for params in resolution_cases(decl):
        small = run_node(ev, decl, params, xs, (lo, lo))
        big = run_node(ev, decl, params, xb, (hi, hi))
        for o in decl.outputs:
            if decl.outputs[o] == "Id":
                continue
            s = small[o].astype(np.float64)
            d = float(np.abs(box_down(big[o], hi // lo) - s).mean())
            if first is not None and first.shape == s.shape:
                scale, what = float(np.abs(s - first).mean()), "|f(x) - x|"
            else:
                scale, what = float(np.abs(s - s.mean()).mean()), "the output's mean deviation"
            rel = decl.tests.res_rel_tol * scale + floor
            if o in decl.tests.res_tol_outputs:
                if d <= decl.tests.res_tol_outputs[o]:
                    continue
                fail(decl, "resolution", f"{o}: {hi} downsampled vs {lo} differ by mean {d:.4g} (limit for "
                     f"this output {decl.tests.res_tol_outputs[o]:g}); params {params}")
            if not d <= decl.tests.res_tol or not d <= rel:
                fail(decl, "resolution",
                     f"{o}: {hi} downsampled vs {lo} differ by mean {d:.4g} (limits: {decl.tests.res_tol:g} "
                     f"absolute, {rel:.4g} = {decl.tests.res_rel_tol:g} x {what} {scale:.4g} + floor "
                     f"{floor:.2g}); params {params}. Lengths and frequencies must be tile-relative, "
                     "not texels")


# Which checks apply to a node: (check name, applies?, reason if not)
def applicable(decl, check: str) -> tuple[bool, str]:
    if _skip(decl, check):
        return False, decl.tests.skip_reason or "skipped in the declaration"
    if check == "reference":
        return (decl.reference is not None, "no reference declared")
    if check == "seam":
        return (decl.tileable and decl.is_generator, "only tileable generators")
    if check == "roll":
        return (decl.tileable and not decl.is_generator, "only tileable nodes with inputs")
    if check == "resolution":
        return (decl.res_stable, "not res_stable")
    return True, ""


CHECKS = R.CHECKS
