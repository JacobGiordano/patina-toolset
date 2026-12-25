# Adding a node to patina

This is the complete guide for adding a texture node, for people and for AI agents. It stands on its own: everything a node needs is here, and the test harness tells you when something is wrong.

The binding specification is `docs/internals.md` (sections 1-4 and 8).
Where this guide and docs/internals.md disagree, docs/internals.md wins; report the difference.

## 1. What a node is

A node is one entry in the registry: a typed declaration, a WGSL compute shader (or a fixed list of shader
passes), and a numpy reference that computes the same thing on the CPU. The evaluator runs the WGSL; the tests
compare it with the reference and check the properties every texture node must have (it tiles, it is
deterministic, it stays in range, it looks the same at 512 and 2048).

## 2. The three files (and nothing else)

| File | Holds |
|---|---|
| `patina/tex/nodes/<name>.py` | The `@node(...)` declaration (and, for multi-pass nodes, the `kernel(...)` objects and the `passes` function). |
| `patina/tex/wgsl/<category>/<name>.wgsl` | Helper functions and the `main` entry point. Nothing else (section 5). |
| `patina/tex/reference/<name>.py` | The numpy reference function, and any host maths shared with the node module. |

- One module per node. The registry imports every module in `patina/tex/nodes/` by itself; there is no list
  to edit, so two people adding nodes never touch the same file.
- Tests are generated from the registry (`tests/test_node_properties.py`). You do not write property tests.
  Add a node-specific test file only for behaviour the generic checks cannot see (for example "JFA within
  1 texel of brute force").
- Do not edit `patina/core/`, `patina/tex/wgsl/rng.wgsl`, `common.wgsl`, `patina/tex/wgsl/lib/` or
  `tests/test_node_properties.py` from a node branch. Use the shared helpers there (section 5.1) instead of
  copying them. If you need a new shared helper, put it in your node's WGSL file and mention it in your
  report so it can be moved to `common.wgsl` or a `lib/` file once.

Checklist:

1. Pick the name (lower snake case, the recipe function name), category, inputs, outputs, parameters.
2. Write the reference first (it is the specification), then the WGSL, then the declaration.
3. Run `PATINA_DEVICE=cpu .venv/bin/python -m pytest -q -n 4 -k <name>` until it is green.
4. Run the whole suite once (`-n auto`), commit the three files.

## 3. The declaration

```python
from patina.core.registry import node, Gray, Float, Int, Seed

@node(
    "perlin", category="noise", version=1,
    inputs={},                       # required field inputs, name -> field type, in binding order
    optional_inputs={},              # inputs that may be unbound (a has_<name> flag is generated)
    outputs={"out": Gray}, default_output="out",
    params={                         # order = uniform order; every param needs a doc
        "freq": Int(1, 256, default=8, doc="lattice cells per tile; an integer, so the noise wraps"),
        "seed": Seed(),
    },
    tileable=True, res_stable=True,
    neighbourhood=False,             # True for every filter that reads neighbouring texels
    wgsl="noise/perlin.wgsl", entry="main",
    reference="patina.tex.reference.perlin:perlin",
    ranges={"out": (0.0, 1.0)},      # promised output range for inputs in [0, 1]
    doc="Smooth periodic gradient (Perlin) noise around 0.5, in [0, 1]; freq cells across the tile.",
)
def perlin(ctx, freq, seed): ...     # body is not called; keep it `...`
```

| Field | Rules |
|---|---|
| `name` | Unique, lower snake case, `^[a-z][a-z0-9_]*$`. |
| `category` | One of `noise`, `pattern`, `shape`, `filter`, `tone`, `colour`, `height`, `distance`, `id`, `math`, `stack`, `mesh`. |
| `version` | Start at 1. Bump it whenever the output pixels change for the same parameters (it is part of the cache key). |
| `inputs`, `optional_inputs`, `outputs` | Names lower snake case. Reserved: `ctx`, `params`, `table`, `coverage`, `island_id`. A parameter and an input cannot share a name. |
| `default_output` | What `x` means when the recipe writes `x` instead of `x.name`. Defaults to the first output. |
| `params` | Typed (table below). Order is the uniform-struct order. Names cannot start with `has_`. |
| `tileable` | The output wraps when every input wraps. Almost every node: `True`. |
| `res_stable` | The output at 512 matches 2048 downsampled. True unless the node is defined in texels on purpose. |
| `neighbourhood` | `True` for filters that read other texels (blur, warp, edge detect). It adds the `coverage` and `island_id` bindings atlas mode needs later (section 5.5). Point operations (levels, invert) are `False`. |
| `ranges` | `{output: (lo, hi)}`, or a function of the IR params returning that, or `None` (unbounded). A promise for inputs in [0, 1]; the harness checks it with fuzzed parameters. |
| `doc` | One or two plain sentences: what it does and the units of its main parameters. This text becomes the user-facing node docs. |
| `tests` | Optional `TestSpec(...)`, section 7.3. |

### 3.1 Field types

| Type | Texture format | WGSL input binding | numpy array | Notes |
|---|---|---|---|---|
| `Gray` | `r32float` | `texture_2d<f32>` | `(h, w)` float32 | read `.r` |
| `Color` | `rgba32float` | `texture_2d<f32>` | `(h, w, 4)` float32 | linear RGB, write A = 1 |
| `Vec2` | `rg32float` | `texture_2d<f32>` | `(h, w, 2)` float32 | slopes, warp vectors (texels or tile fractions: say which in `doc`) |
| `Vec3` | `rgba32float` | `texture_2d<f32>` | `(h, w, 4)` float32 | write W = 0 |
| `Id` | `r32uint` | `texture_2d<u32>` | `(h, w)` uint32 | 0 = none; never filtered or interpolated |

### 3.1.1 Polymorphic nodes: `GrayOrColor` and `Like("x")`

A node that does the same thing to a Gray and to a Color field (tone curves, blurs, arithmetic)
declares a **union** input and a **`Like`** output instead of being written twice:

```python
from patina.core.registry import Float, GrayOrColor, Like, node

@node("invert", category="tone", inputs={"x": GrayOrColor}, outputs={"out": Like("x")}, ...)
```

| Declared type | Meaning |
|---|---|
| `GrayOrColor` | input accepts Gray or Color |
| `Numeric` | input accepts Gray, Color, Vec2 or Vec3 (arithmetic) |
| `GrayOrId` | input accepts an Id field or a Gray id in [0, 1) (worley); read it with the generated `key_<input>(p) -> u32` (see `tile_random`) |
| `Like("x")` | output has the type of input `x` |
| `Like("a", "b")` | output has the wider type: Gray widens to the other one (Gray + Color = Color); Color with Vec2 is an error |

How it runs: the compiler and the evaluator resolve the types per node instance, and the node is
**specialised** (`decl.specialise({"x": Color})`): one generated prelude, one pipeline and one
test case per resolved type. Your WGSL file is the same for every type. For each input and output
the specialised prelude adds:

- `fetch_<input>(p: vec2<i32>) -> vec4<f32>`: wrapped load, widened to four channels
  (Gray `v` -> `(v, v, v, 1)`, Color `(r, g, b, 1)`, Vec2 `(x, y, 0, 0)`, Vec3 `(x, y, z, 0)`);
- `store_<output>(p, v: vec4<f32>)`: `textureStore` that writes the right form for the output type
  (Gray: `v.r`; Color: A = 1; Vec3: W = 0);
- `const <input>_channels: u32` and `const out_<output>_channels: u32` (1 Gray, 3 Color, 2 Vec2, 3 Vec3).

So most polymorphic shaders compute on `vec4` and never look at the type:

```wgsl
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let p = vec2<i32>(gid.xy);
    store_out(p, vec4<f32>(1.0) - fetch_x(p));   // A is reset by store_out
}
```

Branch on `x_channels == 1u` only to save work or keep a Gray result bit-identical to a scalar version
(see `tone/levels.wgsl`). The numpy reference mirrors the helpers with `patina.tex.reference.poly`
(`fetch`, `store`, `type_of(ctx, "x", array)`; `ctx.type_of(name)` gives the resolved type). Multi-pass
nodes declare their kernels with the same types (`inputs={"src": GrayOrColor}, outputs={"dst": Like("src")}`);
`plan.dispatch` specialises a kernel on the handles you bind, and `plan.temp(src.type)` (or
`plan.temp(Like("x"))`) makes a temporary of the input's type. See `blur.py`.

The harness runs a polymorphic node once per tested resolution (`-k "levels"` runs `levels[Gray]` and
`levels[Color]`; two-input nodes also run the Gray-broadcast case such as `add[Gray,Color]`). Print a
specialised shader with `get_registry().lookup("levels").specialise({"x": "Color"}).kernel().source()`.

### 3.1.2 List parameters

`Points(default=((0, 0), (1, 1)), lo=, hi=, min_len=, max_len=)` (control points, x strictly
increasing; IR `[[x, y], ...]`) and `ColorStops(default=("#000000", "#ffffff"))` (gradient stops; IR
`[[pos, r, g, b], ...]` linear; the compiler accepts hex colours, evenly spaced, or `(pos, "#hex")`
pairs), `Positions(...)` (spots in the tile, `[[x, y], ...]` in 0..1, any order; `points`) and
`Cells(default=(), hi=, min_len=, max_len=)` (grid cells `[[column, row], ...]`, whole numbers from 0,
may be empty; `pick_cells`) are not uniforms: they have no WGSL member. Turn them into the node's `table`
(`table=fn(ctx, params)`, `table_type="vec4<f32>"`); the shader reads `arrayLength(&table)` for the
count. See `curve` and `ramp`.

`Color` is linear. Never convert to sRGB inside a node unless the node is explicitly perceptual (then say so
in `doc`, use `linear_to_srgb`/`srgb_to_linear` from `common.wgsl`, and convert back before writing).

### 3.2 Parameter types

| Type | Declaration | IR value | WGSL member | What the shader (and the reference) sees |
|---|---|---|---|---|
| `Float(lo, hi, default=, doc=)` | ranged float | float | `f32` | the value |
| `Length(lo, hi, default=, doc=)` | a distance | fraction of the tile width (tiling) | `f32` | **texels**: `L * ctx.size.x` (the host converts, internals 4.3) |
| `Int(lo, hi, default=, doc=)` | ranged integer | int | `i32` | the value |
| `Seed(default=0)` | node random stream | u32 | `u32` | the value |
| `Bool(default=False)` | flag | bool | `u32` | 0 or 1 (reference gets a Python bool) |
| `Enum("a", "b", default="a")` | choice | the name | `u32` | index in declared order (reference gets the name) |
| `Vec2Param(lo, hi, default=(x, y))` | float pair | `[x, y]` | `vec2<f32>` | the pair |
| `IntVec2Param(lo, hi, default=(x, y))` | integer pair | `[x, y]` | `vec2<i32>` | the pair |
| `Vec3Param(lo, hi, default=(x, y, z))` | float triple (a direction) | `[x, y, z]` | `vec4<f32>` | `(x, y, z, 0)` |
| `ColorParam(default="#rrggbb" or (r, g, b))` | colour | linear `[r, g, b]` | `vec4<f32>` | `(r, g, b, 1)` linear |

Rules that follow from the uniform layout (internals 2.3):

- There is no `vec3` member and no array in Params. A colour is a `vec4`. Constant tables (weights, gradient
  stops, palettes) go in the `table` storage buffer (section 6).
- Frequencies of 2D generators are `Int` counts per tile, never floats: an integer number of cells per tile
  is what makes the result wrap.
- Every distance is a `Length` (or a `Float` that is clearly a fraction of the tile, if it never needs texels).
  Never a raw texel count: the node must look the same at every resolution.
- Ranges are what the writer of a recipe can use without breaking the node. The compiler rejects values
  outside them, and the harness fuzzes inside them, so every in-range combination must give finite output.

## 4. The numpy reference

```python
def levels(ctx, inputs, params):
    x = inputs["x"].astype(np.float32)
    ...
    return {"out": result.astype(np.float32)}
```

- Signature: `fn(ctx, inputs, params) -> {output name: ndarray}` (a bare array is accepted for one output).
  - `ctx`: `patina.core.registry.Context` with `size = (w, h)`, `seed` (the recipe seed), `wrap`,
    `length_scale`.
  - `inputs`: numpy arrays by input name (shapes per 3.1). An unbound optional input is absent from the dict.
  - `params`: the values the shader sees (table in 3.2: lengths in texels, enum as its name, colour as
    `(r, g, b, 1)`).
- Mirror the shader step by step in float32 (`np.float32` scalars, `.astype(np.float32)`), in the same
  operation order. The default tolerance is 1e-5 max abs (plus an opt-in relative part, 7.3); float maths is not bit-exact across devices
  (fused multiply-add, `pow`, `sin`), integer hashing is.
- Use `patina.tex.reference.rng` (`hash_seed`, `hash2`, `hash3`, `u01`, `lowbias32`) for randomness. It is the
  bit-exact mirror of `rng.wgsl`. Never `np.random` in a reference.
- Use `np.roll` for wrapped neighbours (`np.roll(a, -k, axis=1)[y, x] == a[y, x + k]`).
- Host maths shared by the node and the reference (tap weights, plan of passes) lives in the reference
  module and is imported by the node module, so both always use the same numbers (see `blur`).

## 5. The WGSL file

### 5.1 What the generator puts in front of your file

At pipeline build time the generator concatenates, in this order (internals 2.2):

1. `patina/tex/wgsl/rng.wgsl`:
   `lowbias32(v: u32) -> u32`, `hash_seed(seed: u32, node_seed: u32) -> u32`,
   `hash2(s: u32, x: u32, y: u32) -> u32`, `hash3(s, x, y, z) -> u32`, `u01(h: u32) -> f32` (top 24 bits to [0, 1)).
2. `patina/tex/wgsl/common.wgsl`:
   - `wrap_coord(p: i32, n: i32) -> i32`, `wrap_coord2(p: vec2<i32>, n: vec2<i32>) -> vec2<i32>`, `clamp_coord2(p, n)`
   - `load_wrapped(t: texture_2d<f32>, p: vec2<i32>, n: vec2<i32>) -> vec4<f32>`, `load_clamped(...)`,
     `load_wrapped_u(t: texture_2d<u32>, p, n) -> vec4<u32>` (n is the texture size: `vec2<i32>(ctx.size)`)
   - `bilinear_wrap(t, uv: vec2<f32>) -> vec4<f32>`, `bilinear_clamp(t, uv)` (the only sampling path; there are no samplers)
   - `bilinear_wrap_texel(t, c: vec2<f32>)` (wrapped bilinear at continuous texel coordinates, centres at integers),
     `sample_off(t, p: vec2<i32>, o: vec2<f32>, n: vec2<i32>)` (wrapped bilinear at texel `p` plus offset `o`)
   - `wrap_delta(d: i32, n: i32) -> i32` (signed periodic difference in (-n/2, n/2]),
     `seed_d2(p, c: vec2<i32>, n: vec2<i32>) -> i32` (squared periodic texel distance)
   - `frac1(x: f32)` (`x - floor(x)`), `fmod_floor(x, y)` (floor modulo)
   - `texel_uv(gid: vec2<u32>, size: vec2<u32>) -> vec2<f32>` (texel centre in [0, 1])
   - `fade_cubic(t)`, `fade_quintic(t)`, `srgb_to_linear(c: vec3<f32>)`, `linear_to_srgb(c)`, `luminance(c)`
   - `gray4(v: f32) -> vec4<f32>` (value for a Gray `textureStore`)
3. The shared libraries your file asks for, each once, with a comment line such as
   `// #include "lib/noise.wgsl"` anywhere in your file (only files under `patina/tex/wgsl/lib/`):
   - `lib/noise.wgsl`: `noise_lattice_offset`, `noise_perlin_grad`/`noise_perlin_at` (axis-aligned perlin),
     `noise_bspline_w`/`noise_value_bspline`/`noise_value_at` (value noise), `noise_metric`/`noise_worley_at`,
     `noise_octave_weight(k, fk, n, density)`, and fbm's tilted lattice (`noise_tilted`, `noise_tilted_key`,
     `noise_tilted_hash`, `noise_perlin_tilted`, `noise_value_tilted`, `noise_floordiv`).
   - `lib/pattern.wgsl`: `exact_phase`, `wave_shape`, `periodic_sq`/`periodic_rho`, `sd_box`, `sd_star`.
   - `lib/morph.wgsl`: `morph_op` (erode/dilate).
   - `lib/fractal.wgsl`: `fr_noise`/`fr_noise2` (octaves of gradient noise around 0 that fade at the texel), `fr_smooth`.
   - `lib/detail.wgsl`: `dt_holes`, `dt_bumps` (a share of cells holds one), `dt_hairline` (cracks), `dt_pink` (equal contrast at
     every size).
   Like `common.wgsl`, a library cannot use `ctx`, `params` or a binding: pass values in.
4. `struct Ctx` and your generated `struct Params`, bound as `ctx` and `params`:
   - `ctx.size: vec2<u32>` (w, h of this pass), `ctx.seed: u32`, `ctx.wrap: u32` (1 tiling), `ctx.texel_density: f32`,
     `ctx.has_coverage: u32`, `ctx.has_island_id: u32`.
   - `params.<name>` for each parameter, then `params.has_<input>` (u32 0/1) for each optional input.
5. The bindings: each input as a variable with the **input's name** (`x`, `mask`); each output as
   `out_<name>` (`out_out`, `out_height`), `texture_storage_2d<FORMAT, write>`; `table` if declared; and for
   `neighbourhood=True` nodes also `coverage: texture_2d<f32>` and `island_id: texture_2d<u32>`.
6. Your file.

Your file must not declare `struct Params`, `struct Ctx`, any `@group`/`@binding`, or the RNG functions. The
lint check rejects them, and they would not compile anyway (duplicate declarations).

### 5.2 The entry point

```wgsl
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let p = vec2<i32>(gid.xy);
    ...
    textureStore(out_out, p, gray4(value));
}
```

- Workgroup size is always 8 x 8; the evaluator dispatches `ceil(w / 8) x ceil(h / 8)`. Keep the bounds check.
- Every output texel must be written by every invocation that passes the bounds check (no early return after
  it): pool textures are reused, so a texel you skip holds the previous node's data.
- Read inputs with `textureLoad` (or the helpers). There is no `textureSample`, no sampler, no derivatives
  (`dpdx`), no workgroup barriers across texels you did not load yourself, no atomics, no read-write storage.
- An output is never also an input in the same pass. Nodes that need several steps are multi-pass (section 6).

### 5.3 Coordinates and wrapping (internals 3.2)

- Texel (0, 0) is the top-left, y grows down. The centre of texel (x, y) is `(x + 0.5, y + 0.5)`.
- Normalised coordinate: `uv = texel_uv(gid.xy, ctx.size)`.
- Lattice maths at the texel centre: `u = (f32(gid.x) + 0.5) * f32(freq) / f32(ctx.size.x)`; cell index
  `u32(floor(u)) % freq`, next cell `(i + 1u) % freq`. That `% freq` is what makes a generator wrap.
- Neighbours: always `load_wrapped(t, p + offset, vec2<i32>(ctx.size))`. For any integer that can be negative
  use `wrap_coord(p, n)`: never `%` on a signed value that can be negative, not even the `((p % n) + n) % n`
  idiom. WGSL `%` keeps the sign of the dividend, and on the NVIDIA Vulkan driver signed `%` with a negative
  dividend is simply wrong (`-1 % 6` gives 3); with power-of-two sizes and counts the error hides, so the
  harness at 64/128 px does not catch it. `u32 % u32` on non-negative values is safe everywhere. The lint
  check rejects the idiom.
- For a field of another size (decimated passes) use `vec2<i32>(textureDimensions(t))` as `n`.
- Cell choices must come out the same on every device (lavapipe, NVIDIA, AMD), also for a texel that sits
  exactly on a border. Tiles are square powers of two, so texel centres `(x + 0.5) / n` and `u * count` are
  exact in f32; keep every value a decision depends on exact too:
  - compare exact quantities: an offset from the texel centre (`xp - (k + 0.5)`, exact) against a small
    random offset, not `xp` against `k + 0.5 + offset` (one ulp of `k`, and fma contraction rounds it
    differently per device);
  - when a choice compares two float expressions that are equal in real arithmetic at some texels (hexagon
    edges and vertices, `PITCH * PITCH` for 3/4), do it in integers on the texel centre's exact rational
    form (`tile_hex` in `pattern/tiles.wgsl`);
  - break ties the same way in the reference and the shader (strict `<` in a fixed loop order: the first,
    lowest candidate wins).
  Continuous outputs (distances, uv, heights) can stay float; only discontinuous ones (ids, which cell)
  need this. GPU runs (`PATINA_DEVICE=gpu`) check it.

### 5.4 Randomness

- A node's stream: `let s = hash_seed(ctx.seed, params.seed);` (needs a `Seed()` parameter).
- Per lattice point: `hash2(s, ix, iy)`; per point and layer: `hash3(s, ix, iy, k)`; sub-streams: `hash_seed(s, k)`.
- To a float in [0, 1): `u01(h)`. Do not derive randomness from texel coordinates when the node is meant to be
  resolution-stable: hash lattice coordinates (cells), not texels.
- Results never depend on evaluation order or on other nodes, so adding a node to a recipe never changes
  another node's output.

### 5.5 Optional inputs and atlas bindings

- An unbound optional input is a 1 x 1 dummy and `params.has_<name> == 0u`. Check the flag before reading:
  `var m = 1.0; if (params.has_mask == 1u) { m = textureLoad(mask, p, 0).r; }`.
- `neighbourhood=True` nodes get `coverage` and `island_id`. In tiling materials (`ctx.wrap == 1u`) they are
  dummies and `ctx.has_coverage == 0u`; they are for mesh atlases (island-aware filtering); declaring
  them now keeps the shader signature stable.

## 6. Multi-pass nodes

Separable filters, decimation and jump flooding need several dispatches with intermediate textures. Declare
the kernels and a `passes` function. The worked example is `patina/tex/nodes/blur.py`.

```python
from patina.core.registry import Gray, Length, TestSpec, kernel, node
from patina.tex.reference.blur import blur_plan, gaussian_weights

BLUR_AXIS = kernel(
    "blur_axis", "filter/blur_axis.wgsl",
    params=[("axis", "vec2<i32>"), ("radius", "i32")],   # raw WGSL types, uniform order
    inputs={"src": Gray}, outputs={"dst": Gray},         # bound as `src` and `out_dst`
    table="f32", neighbourhood=True)                     # `table: array<f32>` at group 0 binding 2

def blur_passes(plan):
    f, sigma = blur_plan(plan.params["sigma"], plan.ctx.size[0])   # params: shader values (texels)
    w = gaussian_weights(sigma)
    src, out = plan.input("x"), plan.output("out")
    t = plan.temp(Gray)                                            # pool texture, lives for this node
    plan.dispatch(BLUR_AXIS, params={"axis": (1, 0), "radius": len(w) // 2},
                  inputs={"src": src}, outputs={"dst": t}, table=w, label="blur_x")
    plan.dispatch(BLUR_AXIS, params={"axis": (0, 1), "radius": len(w) // 2},
                  inputs={"src": t}, outputs={"dst": out}, table=w, label="blur_y")

@node("blur", category="filter", ..., passes=blur_passes, kernels=(BLUR_AXIS, BLUR_DOWN, BLUR_UP))
def blur(ctx, x, sigma): ...
```

`PassPlan` API:

| Call | Meaning |
|---|---|
| `plan.ctx` | `Context` (`size`, `seed`, `wrap`, `length_scale`) |
| `plan.params` | the node's params as the shader would see them (Length in texels, Enum name, Bool, `(r, g, b, 1)`) |
| `plan.input(name)` | handle of an input; `None` for an unbound optional input |
| `plan.output(name)` | handle of an output (full size) |
| `plan.temp(type, size=None)` | a pool texture of that type and size (default: full size) |
| `plan.dispatch(kernel, params=, inputs=, outputs=, size=None, table=None, label=)` | one compute pass; `size` defaults to the first output's size and becomes `ctx.size` inside the kernel |
| `plan.warn(code, message, hint=None, data=None)` | a render-time warning for this node (a `W` code from `patina/core/diagnostics.py`); the evaluator returns it in `EvalResult.warnings` with the node id, and `render`, `inspect` and `sheet` print it. `waves` reports W260 this way. |

- Every kernel the function can dispatch must be listed in `kernels=` (the lint and echo checks use it).
- Kernel input and output names are free (`src`, `dst`); the output variable is `out_<name>`.
- A kernel that needs a different binding set needs its own WGSL file (each file is compiled with its own
  kernel's prelude).
- `passes` runs on the host for every evaluation: keep it cheap (no numpy over whole images).
- The `table` is a float32 array (`f32`: 1-D; `vec4<f32>`: shape `(n, 4)`), never empty.
- A reduction whose result is a few numbers (a min/max, a sum) declares a fixed-size output with
  `output_sizes={"range": (1, 1)}`; `plan.output("range")` then has that size, and the evaluator reads
  it back as a `(1, 1, ...)` array. Roll and resolution checks do not apply to such an output: skip them
  with a reason and test the values directly (see `stack_hnorm` in `patina/tex/nodes/stack_internal.py`).
- Single-pass nodes can also have a table: `table=fn(ctx, params) -> ndarray`, `table_type="f32"`.

## 7. What the harness checks, and how to read failures

`tests/test_node_properties.py` runs these for every registered node (`patina/testing/properties.py`).

| Test | Applies to | Passes when | Typical cause of a failure |
|---|---|---|---|
| `test_lint` | all | the WGSL declares no Params/Ctx/binding/RNG and uses `@workgroup_size(8, 8)` | copied a probe shader with its own struct |
| `test_param_echo` | all kernels | a GPU shader reads every Params member back and the bits equal what the parameter types promise | a new parameter type, a hand-packed value, or a type whose WGSL member does not match its packing |
| `test_reference` | nodes with `reference` | WGSL vs numpy error `<= reference_tol + reference_rtol * \|ref\|` (`reference_rtol` is 0 unless declared) at 64 and 128 px, defaults plus 3 fuzzed parameter sets, optional inputs bound in half the cases | different operation order, f64 in numpy, off-by-half-texel, `mix` vs `a + (b - a) * t` near the tolerance |
| `test_seam` | tileable generators | the step across the right/left (and bottom/top) border is at most 1.5x the mean interior step, for the field and its first derivative | lattice index without `% freq`, float frequency, texel-space hashing |
| `test_roll` | tileable nodes with inputs | `f(roll(x, k)) == roll(f(x), k)` within `roll_tol` for random shifts, defaults plus 3 fuzzed parameter sets, optional inputs bound in half the cases | a `textureLoad` without wrapping, clamping at the border, position-dependent maths |
| `test_determinism` | all | same parameters give identical bytes; changing a `Seed` param or the recipe seed changes the output; adding unrelated nodes before it (rendered in the same evaluation, so their textures go through the pool) does not | reading uninitialised texels, using texel order, ignoring `ctx.seed` |
| `test_fresh_process` | all | a new Python process renders identical bytes | hidden global state on the host side |
| `test_ranges` | all | no NaN/Inf, and outputs inside `ranges`, for defaults plus 19 fuzzed in-range parameter sets (inputs uniform in [0, 1]) | `pow` of a negative base, division by a parameter that can be 0, `log(0)`, a range that is too tight |
| `test_resolution` | `res_stable` nodes | 2048 (box-downsampled x4) vs 512, inputs with 16-32 cycles per tile, for the defaults and each Float/Length/Int parameter at the top of its range: mean abs difference `<= res_tol` and `<= res_rel_tol` x what the node does at 512 (`\|f(x) - x\|` for filters, the output's mean deviation for generators) plus a small floor | a length, radius or frequency in texels instead of tile fractions |

Limit of `test_param_echo` for multi-pass nodes: each kernel is packed from its own declared `params=[...]`
list with random values, so the check proves the struct and the packer agree, but never sees the values
your `passes()` function actually sends. A wrong value in `plan.dispatch(..., params={...})` (texels vs tile
fractions, a swapped axis) is caught only by `test_reference`, `test_roll` and `test_resolution`, so give
multi-pass nodes a numpy reference.

Failure messages start with `[<node>] <check>:` and say what differed, by how much, and with which parameters,
for example:

```
[bad_blur_clamp] roll: out: shifting the input by (61, 52) changed the output by 0.324 (> 1e-05) beyond the
same shift; params {'radius': 3}. The node does not wrap (check every textureLoad goes through load_wrapped/wrap_coord)
[bad_layout] param_echo: kernel bad_layout: uniform words read back ['0x271', '0x3f65afce'] but the declared
parameter types promise ['0x3f200642', '0x3f65afce']; ...
[bad_noise_nowrap] seam: out: step across the columns seam 0.264 > 1.5 x interior step 0.01879 (params {'freq': 8, 'seed': 0})
```

Reproduce one case by hand:

```python
from patina.core.evaluator import get_evaluator
from patina.core.registry import get_registry
from patina.testing import properties as P
ev, _ = get_evaluator(None, spec="cpu")
d = get_registry().lookup("levels")
out = P.run_node(ev, d, d.full_params({"gamma": 2.0}), {"x": my_gray_array}, (128, 128))
```

Any record on the `wgpu` logger fails the test too (the plugin in `patina/testing/pytest_plugin.py`); the
message is the wgpu validation text. Errors from the evaluator are `EvaluationError` with internals 8.2
diagnostics: `E502` (WGSL or pipeline error; the message has the compiler's line and column, counted in the
generated source: print `kernel.source()` to see it), `E501` (NaN/Inf, names the node).

### 7.1 Seeing the generated shader

```python
from patina.core.registry import get_registry
print(get_registry().lookup("perlin").kernel().source())       # single-pass
print(get_registry().lookup("levels").specialise({"x": "Color"}).kernel().source())  # polymorphic
print(get_registry().lookup("blur").kernels()[0].specialise({"src": "Gray"}).source())  # one pass kernel
```

### 7.2 Running

```bash
PATINA_DEVICE=cpu .venv/bin/python -m pytest -q -n 4 -k levels      # one node
PATINA_DEVICE=cpu .venv/bin/python -m pytest -q -n auto               # everything
```

- `PATINA_DEVICE=cpu` is lavapipe, the test device of record.
- `-n` (pytest-xdist) runs tests in worker processes. A wgpu error at `queue.submit` aborts the whole process
  (it cannot be caught); with `-n`, that fails one test and the run goes on. Use `-n 4` or `-n auto`. Without
  `-n`, the same abort ends the run with no report.
- Keep test sizes small (the harness uses 64-128 px; only the resolution check renders 512 and 2048).
- The suite must stay under 2 minutes on lavapipe. A node whose checks take more than a few seconds needs a
  cheaper default or a smaller `TestSpec.size`.

### 7.3 `TestSpec`: per-node knobs

```python
tests=TestSpec(reference_tol=1e-4, reference_rtol=0.0, roll_tol=blur_roll_tol, res_tol=0.01, res_rel_tol=0.1,
               res_limits={"freq": 128}, size=128,
               skip=(), skip_reason="", fuzz_overrides={"freq": lambda rng: int(rng.integers(1, 32))})
```

- `reference_tol` (default 1e-5): raise it only for long accumulations (blur uses 1e-4) and say why in a comment.
- `reference_rtol` (default 0): a relative part added to `reference_tol`. A texel passes when
  `|gpu - ref| <= reference_tol + reference_rtol * |ref|`. Use it only when the output can be large (hundreds
  and up) and comes from an operation GPUs do not round exactly: WGSL allows `a / b` to be off by 2.5 ulp, and
  NVIDIA computes it through a reciprocal, so a quotient of 2000 is off by 1-2 ulp (1e-4) there while
  lavapipe and numpy agree to the bit. The value is `4 * FP32_EPS` (4 ulp of fp32, `FP32_EPS = 2**-23` from
  `patina.core.registry`), never more; `div` and `remap` use it. A large relative error (a wrong cell, a
  wrong operation order) still fails, and nodes with outputs around 1 gain nothing from it.
- `reference_tie_share` (default none): the same for float outputs that jump where a near-tie decides which
  shape is on top (`weave`: the shade of the topmost fibre), as `{output: share}`. The output that decides (the
  height) must keep the tolerance everywhere.
- `reference_id_share` (default 0, exact): the largest share of texels of an `Id` output that may differ from
  numpy. Only for ids picked by comparing two float distances (the nearer crack or cell), where a texel on a
  near-tie flips between devices however the comparison is written; first make the distances as
  device-stable as you can (no finite difference of a large value), then show in the node's own tests that
  every flip is a near-tie (the distance output agrees there). `fractures` uses 0.001: 8 flips in 4.9 M
  texels over 300 fuzzed cases on an NVIDIA GPU. Float outputs keep their tolerance.
- `roll_tol`: a float or `fn(params, size, shift) -> float` (params as the shader sees them). Approximate paths
  that are not exactly shift-invariant (decimation) return a looser bound for shifts that are not multiples
  of their factor; see `blur_roll_tol`.
- `res_tol` (default 0.01 mean abs) and `res_rel_tol` (default 0.1, relative to `|f(x) - x|` or the output's
  spread): white-noise-like outputs at a fixed lattice are fine; anything defined per texel is not
  res-stable, declare `res_stable=False` instead of raising these.
- `res_limits`: param name -> the largest value the resolution check uses, for values that a 512 px render
  cannot resolve (perlin caps `freq` at 128: 256 cells are 2 texels each at 512). Say why in a comment.
- `skip` + `skip_reason`: only when a check cannot apply (for example roll invariance for a node that is
  deliberately position-dependent, which must then be `tileable=False`). Never skip to get green. The names are the
  tests of the table above without `test_`; any other name is an error.
- `fuzz_overrides`: restrict fuzzing to a meaningful sub-range when the full declared range is valid but too
  slow for tests (huge frequencies). Prefer tightening the declared range.

## 8. Worked example: `levels` (single-pass point filter)

This is a Gray-only form of `levels`, the simplest shape to start from. The file in the
repository is now its polymorphic version (section 3.1.1: `GrayOrColor` -> `Like("x")`, `fetch_x` /
`store_out`, reference through `patina.tex.reference.poly`); its Gray results are bit-identical to this one.

Reference, `patina/tex/reference/levels.py`:

```python
F32 = np.float32

def levels(ctx, inputs, params):
    x = inputs["x"].astype(F32)
    in_lo, in_hi = F32(params["in_lo"]), F32(params["in_hi"])
    out_lo, out_hi = F32(params["out_lo"]), F32(params["out_hi"])
    d = max(in_hi - in_lo, F32(1e-6))
    t = np.clip((x - in_lo) / d, F32(0.0), F32(1.0))
    with np.errstate(divide="ignore"):
        c = np.where(t > 0, np.power(t, F32(1.0) / F32(params["gamma"])), F32(0.0)).astype(F32)
    return {"out": (out_lo + (out_hi - out_lo) * c).astype(F32)}

def levels_range(params):
    lo, hi = params["out_lo"], params["out_hi"]
    return {"out": (min(lo, hi), max(lo, hi))}
```

Shader, `patina/tex/wgsl/tone/levels.wgsl`:

```wgsl
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let p = vec2<i32>(gid.xy);
    let v = textureLoad(x, p, 0).r;               // input binding is named after the input
    let d = max(params.in_hi - params.in_lo, 1e-6);
    let t = clamp((v - params.in_lo) / d, 0.0, 1.0);
    var c = 0.0;                                  // pow(0, y) is undefined in WGSL
    if (t > 0.0) {
        c = pow(t, 1.0 / params.gamma);
    }
    textureStore(out_out, p, gray4(params.out_lo + (params.out_hi - params.out_lo) * c));
}
```

Declaration, `patina/tex/nodes/levels.py`:

```python
from patina.core.registry import Float, Gray, node
from patina.tex.reference.levels import levels_range

@node(
    "levels", category="tone", version=1,
    inputs={"x": Gray},
    outputs={"out": Gray}, default_output="out",
    params={
        "in_lo": Float(0.0, 1.0, default=0.0, doc="input value that maps to out_lo"),
        "in_hi": Float(0.0, 1.0, default=1.0, doc="input value that maps to out_hi"),
        "gamma": Float(0.1, 10.0, default=1.0, doc="midtone curve; above 1 brightens"),
        "out_lo": Float(0.0, 1.0, default=0.0, doc="output for inputs at or below in_lo"),
        "out_hi": Float(0.0, 1.0, default=1.0, doc="output for inputs at or above in_hi"),
    },
    tileable=True, res_stable=True,
    wgsl="tone/levels.wgsl", entry="main",
    reference="patina.tex.reference.levels:levels",
    ranges=levels_range,
    doc="Remaps x: values from in_lo to in_hi stretch to out_lo..out_hi (clamped), with a gamma curve.",
)
def levels(ctx, x, in_lo, in_hi, gamma, out_lo, out_hi): ...
```

What made it pass, and what would have failed:

- `pow(t, ...)` at `t == 0`: guarded, otherwise `test_ranges` can see NaN on some drivers.
- `in_hi < in_lo` is inside the declared ranges, so the fuzz hits it: `max(in_hi - in_lo, 1e-6)` plus the
  clamp keeps it finite.
- `ranges` is a function because the output range depends on `out_lo`/`out_hi`.
- `levels` reads only its own texel, so `neighbourhood=False` and roll invariance holds exactly.

The other exemplars: `perlin` (generator: lattice, `% freq`, seed stream, quintic fade, a per-stream
sub-cell lattice offset so related noises do not share lattice lines;
`patina/tex/nodes/perlin.py`) and `blur` (multi-pass, table, decimation path, custom roll tolerance;
`patina/tex/nodes/blur.py`, `patina/tex/reference/blur.py`). `const_gray`/`const_color` are the minimal case.

## 9. Pitfalls

- WGSL `%` keeps the sign of the dividend; `u32` arithmetic wraps silently; `i32(f)` truncates toward zero
  (use `floor` first for negative values).
- `pow(x, y)` is undefined for `x < 0` and for `x == 0, y <= 0`; `log(0)` is `-inf`; `sqrt` of a negative is NaN;
  `normalize(vec2(0))` is NaN. Guard all of them.
- `mix(a, b, t)` is `a * (1 - t) + b * t`; numpy `a + (b - a) * t` differs in the last bits (fine within 1e-5,
  not bit-exact).
- numpy promotes `float32 * python float` to float32 but `float32 * np.float64` to float64: wrap constants in
  `np.float32(...)`.
- Gray outputs: `textureStore(out_x, p, gray4(v))`. Colour outputs: `vec4(rgb, 1.0)`. Vec3: `vec4(v, 0.0)`.
  Id outputs: `vec4<u32>(id, 0u, 0u, 0u)`.
- Lengths arrive in texels; frequencies are integers per tile. A constant like `radius = 3` texels makes the
  node resolution-dependent (and `test_resolution` fails).
- The reference must not import from `patina.tex.nodes` (circular imports); the node imports from the reference.
- Do not keep state between calls in the node module (`passes` must be a pure function of `plan`).

## 10. Before you commit

- `PATINA_DEVICE=cpu .venv/bin/python -m pytest -q -n auto` is green, with no new skips except ones that
  carry a real `skip_reason`.
- The declaration `doc` and every parameter `doc` are filled in, in plain words, with units.
- Regenerate the node reference: `PATINA_DEVICE=cpu .venv/bin/python -m patina.docs_gen` (rewrites
  `docs/nodes.md` and renders `docs/nodes/img/<node>.png`); `tests/test_docs_gen.py` fails until you do.
- Commit only your three files plus `docs/nodes.md` and your node's picture (stage them by name).
