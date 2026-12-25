"""numpy reference for mix_id (patina/tex/wgsl/id/mix_id.wgsl): the id a where t is below a half, else the id b under new numbers, so that
stone 5 of one wall and stone 5 of the other do not look alike. 0 (no piece) stays 0."""

import numpy as np

from patina.tex.reference import rng

U32 = np.uint32


def mix_id(ctx, inputs, params):
    a, b = np.asarray(inputs["a"]).astype(U32), np.asarray(inputs["b"]).astype(U32)
    new = np.where(b == 0, U32(0), rng.hash2(b, U32(1949), U32(7)) | U32(1))
    return {"id": np.where(np.asarray(inputs["t"]) >= 0.5, new.reshape(a.shape), a).astype(U32)}
