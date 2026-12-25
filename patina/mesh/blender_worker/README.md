# Blender worker (GPL-3.0)

Everything in this folder runs inside Blender and imports `bpy`, so it is licensed GPL-3.0-or-later
(`LICENSE`). The rest of patina is Apache-2.0 and only talks to it over the socket protocol in
`docs/internals.md` (section 5); it never imports these files.

| File | What |
|---|---|
| `worker.py` | The persistent worker: Unix socket (0600) in `$XDG_RUNTIME_DIR`, length-prefixed JSON, a fixed op table (`ping`, `version`, `reset`, `build`, `build_bevel_box`, `shutdown`; debug ops only with `--debug-ops`), arrays as `.npy` in a job folder, an empty scene per job, exits when its parent dies. `build` makes the frozen mesh of internals 6 from a mesh record with bmesh, the data API and modifiers (boolean, subdivision); no `bpy.ops`. |

Client (Apache-2.0 side): `patina/mesh/client.py`; builds and the cache: `patina/mesh/build.py`; user docs:
`docs/mesh.md`.
