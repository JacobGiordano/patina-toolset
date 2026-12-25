# Asset library

Game-ready prop recipes in `presets/assets/`: each `.asset` builds its mesh, packs one atlas, bakes AO and edge
distance, paints the atlas from 3D noise, the world position, the mesh maps and triplanar tiles, and exports a Remix
mesh replacement plus a GLB. The tiles they project (`presets/assets/tiles/*.pat`) are ordinary tiling recipes
and can be used by other assets.

```
patina check  presets/assets/crate.asset                     # compile and print diagnostics
patina mesh   presets/assets/crate.asset                     # build in Blender: triangles, parts, sharp edges
patina render presets/assets/crate.asset -o out/crate        # every channel as PNG, plus the seam check
patina sheet  presets/assets/crate.asset --mode material     # lit 3D views of the textured mesh
patina export presets/assets/crate.asset -o out/crate_mod    # mod.usda + asset.usda + material.usda + crate.glb + DDS
```

All three are in metres, +Z up, at a 2048 atlas packed at the largest texel density that fits. They replace no
particular game mesh: `export(replaces="mesh_<hash>")` or `--replaces` points one at a captured mesh (without it
the export warns W614 and writes a placeholder hash).

| Recipe | What it is | Size | Triangles | Atlas density |
|---|---|---|---|---|
| `crate.asset` | steel military ammunition crate, worn olive drab: lid with an overhanging lip, two lever latches, folding bar handles, stamped ribs, two skids, a sprayed yellow identification band | 0.60 x 0.33 x 0.32 m body | 2740 | about 974 px/m |
| `barrel.asset` | 55-gallon steel oil drum in faded blue enamel: two swaged rolling hoops, rolled chimes, a recessed top head with 2-inch and 3/4-inch bung caps | 0.588 m across, 0.851 m tall | 5472 | about 883 px/m |
| `pipe.asset` | 6-inch steel process pipe, brushed grey paint: a 0.95 m spool with weld-neck flanges, a blind flange on one end, a bolted joint with a short stub on the other, 8 bolts per joint | 168 mm pipe, 280 mm flanges | 6016 | about 1044 px/m |

A smaller worked example outside the library, `examples/assets/chipped_paint.asset`, shows the chunky
chipped-paint idiom (bites clustered at corners, not an even edge band; [mesh.md](mesh.md)).

The pipe runs along X with its pivot on the pipe axis (a pipe-run piece); the crate and the drum stand on the
ground plane.

## How the wear is placed

Each recipe's header lists its wear story, one layer per line. What they share:

- **Nothing follows the UV islands.** Every mask comes from `fbm3d`/`worley3d` on `prop.position`, from the world
  position or normal, or from the baked maps (`prop.ao`, `prop.edge_convex`, `prop.edge_concave`). Small-scale
  detail (orange peel, speckle, brush marks, scratch fans, rust scale) lives in the triplanar tiles.
- **Wear where it would happen**: chips on exposed convex edges, more on the corners, skids, handles and latches
  (crate); bare steel on the hoop crests and chimes from rolling (barrel); rust at the gasket line, between the
  flanges and in the bolt recesses (pipe). Dust and grime gather in concave corners, under lips and on
  up-facing faces.
- **Runs go down world Z**: a value that is constant down a vertical line (`vec3(P.x, P.y, 0)` fed to a 3D
  noise) gives each streak its own length and strength; the streak then fades with the height below its
  source (a hoop, the top chime, a bolt).
- **Primer and rust rings**: a chip mask grown a little (a lower threshold of the same field) gives the
  primer ring around it; old chips go rust brown, fresh ones stay bright steel.

### World-space masks: `split_vec3` and `vec3`

`split_vec3(v)` splits a Vec3 field into Gray `x`, `y`, `z`; `vec3(x, y, z)` builds one. They make the height,
the side of a box or the distance from an axis available as masks:

```python
P    = split_vec3(prop.position)
N    = split_vec3(prop.normal_ws)
rad  = pow(P.x * P.x + P.y * P.y, 0.5)            # distance from the drum's axis (no sqrt node: pow 0.5)
up   = N.z.smoothstep(0.6, 0.9)                    # faces that look up
low  = (0.10 - P.z).levels(0, 0.10)                # the bottom 10 cm (shift the field: smoothstep and
                                                   # levels take 0..1 constants, not metres)
column = vec3(P.x, P.y, P.z * 0)                   # same value all the way down a vertical line
L    = fbm3d(column, scale=40, seed=4)             # per-streak length for runs down world Z
```

## Checks

`patina render` and the material readout of `patina sheet` print two seam lines for an asset:

- every UV cut: the difference across the cut over the difference within one texel. Colour steps on creases
  (AO dirt, a triplanar face change at a 90° edge) are real and score higher, so 3-7 in albedo and roughness
  is normal on a box-like prop.
- **cuts on smooth surfaces only** (no crease sharper than the mesh's `edge_angle`): any step here is a real
  seam, so about 1 is required. On the crate every cut lies on a crease and the line says so.

`tests/test_asset_library.py` holds every recipe to: compiles without errors, builds under its triangle budget
with zero UV overlap, renders finite channels with seam ratios about 1 on smooth cuts (below 1.8) and a bounded
normal slope (below 2) on all cuts, and exports every file with no warning other than W320 (island density
spread) and W614 (placeholder hash). It is skipped when the pinned Blender is missing.

## Writing a new library asset

- Keep tiles small-scale only (0.25-0.5 m, nothing that reads as a repeat); put tone changes, fading, wear and
  dirt in the asset, where they can follow the geometry.
- Start a thresholded `fbm3d` well below the texel limit and add octaves: a high base scale shows its lattice as
  a regular grid of dots once it is cut by `smoothstep`.
- Scratches thinner than about 1.5 texels of the tile render vanish; the tile renders at `scale` times the atlas
  density (next power of two).
- Cylinders with long faces: add a support ring next to every sharp profile change, or smooth shading
  tilts the long faces' normals and shows a diagonal shading band.
- Compare against a scan at the same texel density with 1:1 crops before calling a material done
  ([authoring.md](authoring.md)).
