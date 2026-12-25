"""Models: finished meshes with their own textures, made by builders (docs/models.md).

    fence = chain_link(width=3, height=1.8, torn=0.3)
    model([fence])

A builder is a function that makes the real thing out of triangles: bent wire, welded bars, blades of grass, leaves. It needs no Blender and no
UV atlas: its parts carry texture coordinates for tiling recipes (``looks``). ``registry`` holds the builders and their settings, ``build`` turns a
recipe's ``model(...)`` into triangles, ``check`` finds what is wrong with them, ``view`` draws them, ``export`` writes them.
"""
