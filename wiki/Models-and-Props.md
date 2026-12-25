# Models and props

Besides textures and [detailed meshes](Detailed-Meshes.md), a file ending in `.asset` can make two kinds of thing:

- **Ready-made models**: fences, nets and gratings. No Blender needed.
- **Props** such as crates, barrels and pipes, with their own UV layout and textures. These are built with Blender, on Linux only.

## Fences, nets and gratings

These builders make a whole thing out of real triangles: wires that hook into each other, bars with rivets and welds. No see-through pictures on flat cards. They bring their own textures.

Save this as `yard.asset`:

```python
fence = chain_link(width=3, height=1.8, tear=0.35, broken=6, posts="left")
last  = chain_link(width=3, height=1.8, posts="both", seed=4)
model([fence.array(2, step=(3, 0, 0)), last.at(6, 0, 0)])
```

```
patina check yard.asset
patina mesh yard.asset                                # size and triangles
patina sheet yard.asset -o yard.png                   # front, back and close-ups
patina gui yard.asset                                 # turn it and drag its sliders
patina export yard.asset -o yard --format usda+glb    # glTF and an RTX Remix mod (can take several minutes)
```

![A chain-link fence: front, back and two close-ups](images/mesh-fence.png)

The settings are in metres and degrees, z is up. `.array` makes copies in a row, `.at` places one. Put panels side by side with `posts="left"` and end the row with one that has both posts.

The builders:

| Builder | What it makes |
|---|---|
| `chain_link` | chain-link fence panel, may be torn, bent or topped with barbed wire |
| `field_fence` | woven field fence on wooden posts |
| `barbed_fence` | strands of barbed wire on posts |
| `chicken_wire` | hexagonal wire netting |
| `bar_grating` | walkway grating of flat bars |
| `riveted_grating` | older riveted grating with hexagons |
| `expanded_metal` | slit and stretched steel sheet in a frame |

List them with `patina ops --group model`, and see one in full with `patina describe chain_link`. All settings: [docs/models.md](../docs/models.md).

Wire fences have very many triangles (the row above has over 600,000, and `check` warns with W410). `detail=0.5` about halves that, and larger `opening` costs less. The exported files are large too: the glTF of the row above is about 140 MB.

## Props (Linux only)

A prop is a mesh with one set of textures painted onto it. Patina builds the mesh with its own copy of Blender, in the background. Fetch it once:

```
bash scripts/fetch_toolchain.sh blender
```

Three props come with Patina in [presets/assets](../presets/assets):

| File | What it is |
|---|---|
| `crate.asset` | a military ammo crate in worn olive drab |
| `barrel.asset` | an old blue oil drum with rust at the hoops |
| `pipe.asset` | a flanged process pipe with peeling grey paint |

```
patina check presets/assets/crate.asset
patina mesh presets/assets/crate.asset
patina sheet presets/assets/crate.asset --mode textured --size 512 -o crate.png
patina export presets/assets/crate.asset -o crate_out --size 512
```

Copy one to change it, and copy the `tiles` folder beside it too, because the props use textures from there.

A prop recipe first builds parts (boxes, sweeps and so on) into a mesh, then paints it with the same language as a texture. It adds masks that follow the shape, such as `prop.ao` (dirt in corners) and `prop.edge_convex` (wear on edges). A small example to read: [examples/assets/chipped_paint.asset](../examples/assets/chipped_paint.asset).

More: [patina/guide_mesh.md](../patina/guide_mesh.md), [docs/mesh.md](../docs/mesh.md) and [docs/asset-library.md](../docs/asset-library.md).
