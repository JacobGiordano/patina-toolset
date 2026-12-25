"""numpy reference for normal_from_height.

dHdu = slope_x(H) * N, dHdv = -slope_y(H) * N (v points up the image),
n = normalize(-R dHdu, -R dHdv, 1) with R = relief (one height unit as a fraction
of the tile width); a tile that is not square has dHdv divided by aspect (its height /
its width); DirectX negates n.y. Encoded 0.5 + 0.5 n into RGB, A = 1.
The slope is per texel (see slope()), so normals have the same strength at every
resolution.
"""

from __future__ import annotations

import numpy as np

from patina.tex.reference.spatial import F32, roll_get


def slope(h: np.ndarray):
    """(gx, gy) per texel, +x right, +y down: the plain central difference.

    Measured on five materials at 512 against the same recipe rendered at 2048 and shrunk (share of the slope kept in details under
    3 texels; mean angle to the true normal, degrees), cobblestones / old brick wall / pavement / moss beds / worn path:
    Scharr 3 x 3, used before      .43 .40 .31 .23 .70    2.2 3.3 8.4 14.4 13.1
    this one                       .67 .70 .48 .39 1.14   1.9 3.3 7.8 14.3 14.3
    5 taps, no overshoot allowed   .83 .91 .63 .50 1.44   1.8 3.5 7.5 14.6 16.3
    Wider filters bring back more, but amplify what the texels cannot hold. For crisp maps render at twice the size and shrink."""
    h = np.asarray(h, dtype=F32)
    return ((roll_get(h, 0, 1) - roll_get(h, 0, -1)) * F32(0.5)).astype(F32), ((roll_get(h, 1, 0) - roll_get(h, -1, 0)) * F32(0.5)).astype(F32)


def normal_from_height(ctx, inputs, params):
    gx, gy = slope(inputs["height"])
    n = F32(ctx.size[0])
    r = F32(params["relief"])
    dhdu = gx * n
    dhdv = -gy * n / F32(params.get("aspect", 1.0))
    nx = -r * dhdu
    ny = -r * dhdv
    nz = np.ones_like(nx)
    inv = F32(1.0) / np.sqrt(nx * nx + ny * ny + nz * nz)
    nx, ny, nz = nx * inv, ny * inv, nz * inv
    if params["convention"] == "dx":
        ny = -ny
    out = np.stack([nx * F32(0.5) + F32(0.5), ny * F32(0.5) + F32(0.5),
                    nz * F32(0.5) + F32(0.5), np.ones_like(nx)], axis=-1)
    return {"out": out.astype(F32)}
