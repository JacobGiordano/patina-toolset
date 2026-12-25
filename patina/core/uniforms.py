"""Generated WGSL uniform structs and their Python packer.

One rule set, used both to write the WGSL struct text and to pack the bytes,
so the two cannot drift. patina/testing/probe.py proves the rules on lavapipe by echoing
every field back from the GPU (tests/test_uniform_layout.py).

Rules (WGSL uniform address space, no extensions):

- Allowed member types: f32, i32, u32, vec2<f32|i32|u32>, vec4<f32|i32|u32>.
  vec3 is not allowed (use vec4 and ignore w). Arrays are not allowed in
  uniforms (constant tables go in a read-only storage buffer).
- Alignment: 4 for scalars, 8 for vec2, 16 for vec4. Size equals alignment.
- Members keep declaration order. Each member's offset is the previous
  member's end rounded up to its alignment. The generator never reorders.
- The struct size is rounded up to 16 (uniform buffers need a multiple of 16
  and the struct alignment is at most 16).
- Bool parameters travel as u32 (0 or 1). Enum parameters travel as u32 index
  in declared order. Colours travel as vec4<f32> linear RGB, alpha 1.
"""

from __future__ import annotations

import struct

_TYPES = {
    # wgsl type: (align, size, struct format char per component, components)
    "f32": (4, 4, "f", 1),
    "i32": (4, 4, "i", 1),
    "u32": (4, 4, "I", 1),
    "vec2<f32>": (8, 8, "f", 2),
    "vec2<i32>": (8, 8, "i", 2),
    "vec2<u32>": (8, 8, "I", 2),
    "vec4<f32>": (16, 16, "f", 4),
    "vec4<i32>": (16, 16, "i", 4),
    "vec4<u32>": (16, 16, "I", 4),
}


def _round_up(x: int, a: int) -> int:
    return (x + a - 1) // a * a


def layout(fields: list[tuple[str, str]]) -> tuple[list[tuple[str, str, int]], int]:
    """Return ([(name, type, offset)], size) for (name, wgsl_type) fields."""
    out = []
    off = 0
    for name, ty in fields:
        if ty not in _TYPES:
            raise ValueError(f"uniform member {name!r}: type {ty!r} not allowed")
        align, size, _, _ = _TYPES[ty]
        off = _round_up(off, align)
        out.append((name, ty, off))
        off += size
    return out, max(16, _round_up(off, 16))


def wgsl_struct(struct_name: str, fields: list[tuple[str, str]]) -> str:
    lines = [f"struct {struct_name} {{"]
    for name, ty in fields:
        lines.append(f"    {name}: {ty},")
    if not fields:
        lines.append("    _unused: vec4<u32>,")
    lines.append("};")
    return "\n".join(lines)


def pack(fields: list[tuple[str, str]], values: dict) -> bytes:
    members, size = layout(fields)
    buf = bytearray(size)
    for name, ty, off in members:
        _, _, ch, n = _TYPES[ty]
        v = values[name]
        if n == 1:
            v = (v,)
        if len(v) != n:
            raise ValueError(f"{name}: expected {n} components, got {len(v)}")
        struct.pack_into("<" + ch * n, buf, off, *v)
    return bytes(buf)


# The context struct every node sees at @group(0) @binding(0).
CTX_FIELDS = [
    ("size", "vec2<u32>"),   # (w, h) in texels
    ("seed", "u32"),         # global recipe seed
    ("wrap", "u32"),         # 1 = tiling (wrap=True), 0 = atlas (wrap=False)
    ("texel_density", "f32"),  # atlas: nominal texels per metre; tiling: 0
    ("has_coverage", "u32"),   # 1 if the coverage input is bound with real data
    ("has_island_id", "u32"),  # 1 if the island_id input is bound with real data
]
