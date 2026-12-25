"""Fixed registries for the language tests.

The snapshot and golden tests must not change every time a node is added to the real registry
(did-you-mean lists, signatures), so they compile against these. They mirror the real
`patina.core.registry` API surface the compiler reads (`lookup`, `names`, `NodeDecl` fields,
`Param.type/default/min/max/choices/doc`).

- `REGISTRY_SMALL`: a handful of nodes (perlin, levels, blur, const_gray, const_color).
- `REGISTRY_FULL`: plus stand-ins for other nodes (arithmetic, fbm, worley, tiles, mix,
  surface/layer/material/below, ...), so material recipes compile end to end.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class P:
    type: str
    default: object = None
    min: object = None
    max: object = None
    choices: tuple | None = None
    doc: str = ""
    name: str = ""


def Float(lo, hi, default=None, doc=""):
    return P("Float", float(lo if default is None else default), float(lo), float(hi), doc=doc)


def Length(lo, hi, default=None, doc=""):
    return P("Length", float(lo if default is None else default), float(lo), float(hi), doc=doc)


def Int(lo, hi, default=None, doc=""):
    return P("Int", int(lo if default is None else default), int(lo), int(hi), doc=doc)


def Seed():
    return P("Seed", 0, 0, 2**32 - 1, doc="random stream of this node")


def Bool(default=False):
    return P("Bool", bool(default))


def Enum(*names, default=None):
    return P("Enum", names[0] if default is None else default, choices=tuple(names))


def Vec2(lo, hi, default):
    return P("Vec2Param", tuple(default), float(lo), float(hi))


def IntVec2(lo, hi, default):
    return P("IntVec2Param", tuple(default), int(lo), int(hi))


def ColorP(default):
    return P("ColorParam", default)


@dataclass
class Decl:
    name: str
    category: str
    inputs: dict = field(default_factory=dict)
    optional_inputs: dict = field(default_factory=dict)
    outputs: dict = field(default_factory=lambda: {"out": "Gray"})
    default_output: str = "out"
    params: tuple = ()
    version: int = 1
    tileable: bool = True
    res_stable: bool = True
    doc: str = ""


class FakeRegistry:
    def __init__(self, decls):
        self._nodes = {d.name: d for d in decls}
        self.own = {}

    def lookup(self, name):
        return self._nodes.get(name)

    def names(self):
        return sorted(self._nodes)


def _decl(name, category, params=None, **kw):
    ps = []
    for pname, p in (params or {}).items():
        p.name = pname
        ps.append(p)
    return Decl(name, category, params=tuple(ps), **kw)


def _base():
    return [
        _decl("perlin", "noise", {"freq": Int(1, 256, 8, "cells per tile"), "seed": Seed()},
              doc="Periodic gradient noise on an integer lattice."),
        _decl("levels", "tone", {"in_lo": Float(0, 1, 0.0), "in_hi": Float(0, 1, 1.0), "gamma": Float(0.1, 10, 1.0),
                                 "out_lo": Float(0, 1, 0.0), "out_hi": Float(0, 1, 1.0)},
              inputs={"x": "Gray"}, doc="Remaps x from in_lo..in_hi to out_lo..out_hi."),
        _decl("blur", "filter", {"sigma": Length(0, 0.25, 0.01)}, inputs={"x": "Gray"},
              doc="Gaussian blur, wrapped."),
        _decl("const_gray", "math", {"value": P("Float", 0.0, -3.4e38, 3.4e38)}, doc="constant"),
        _decl("const_color", "math", {"value": ColorP((0.5, 0.5, 0.5))}, outputs={"out": "Color"}, doc="constant"),
    ]


def _full():
    ds = _base()
    for n in ("add", "sub", "mul", "div", "min", "max"):
        ds.append(_decl(n, "math", inputs={"a": "Gray", "b": "Gray"}))
    ds.append(_decl("neg", "math", inputs={"a": "Gray"}))
    ds += [
        _decl("fbm", "noise", {"scale": Int(1, 256, 4), "octaves": Int(1, 12, 6), "gain": Float(0, 1, 0.5),
                               "mode": Enum("fbm", "ridged", "billow", "turbulence"), "seed": Seed()}),
        _decl("worley", "noise", {"scale": Int(1, 256, 8), "jitter": Float(0, 1, 1.0),
                                  "metric": Enum("euclid", "manhattan", "chebyshev"), "seed": Seed()},
              outputs={"f1": "Gray", "f2": "Gray", "id": "Id"}, default_output="f1"),
        _decl("aniso_noise", "noise", {"scale": Vec2(1, 512, (4, 64)), "seed": Seed()}),
        _decl("waves", "pattern", {"freq": IntVec2(-64, 64, (0, 8)),
                                   "shape": Enum("sine", "triangle", "saw", "square"), "phase": Float(0, 1, 0.0)}),
        _decl("tiles", "pattern", {"count": IntVec2(1, 64, (4, 4)), "gap": Length(0, 0.5, 0.01),
                                   "bevel": Length(0, 0.5, 0.0), "seed": Seed()},
              outputs={"height": "Gray", "id": "Id", "edge": "Gray"}, default_output="height"),
        _decl("warp", "noise", {"amount": Length(0, 0.5, 0.02), "seed": Seed()}, inputs={"x": "Gray"}),
        _decl("mix", "colour", inputs={"a": "Color", "b": "Color", "mask": "Gray"}, outputs={"out": "Color"}),
        _decl("grayscale", "colour", inputs={"x": "Color"}),
        _decl("tile_random", "id", {"seed": Seed()}, inputs={"x": "Id"}),
        _decl("tint", "colour", {"color": ColorP((1.0, 1.0, 1.0)), "strength": Float(0, 1, 1.0)},
              inputs={"x": "Color"}, outputs={"out": "Color"}),
        _decl("invert", "tone", inputs={"x": "Gray"}),
        _decl("cavity", "height", {"radius": Length(0, 0.25, 0.02)}, inputs={"x": "Gray"}),
        _decl("edge_wear_node", "height", {"radius": Length(0, 0.25, 0.01), "amount": Float(0, 1, 0.5)},
              inputs={"x": "Gray"}, optional_inputs={"breakup": "Gray"}),
        _decl("normal_from_height", "height", {"strength": Float(0, 10, 1.0)}, inputs={"x": "Gray"},
              outputs={"out": "Vec3"}),
        _decl("surface", "stack"),
        _decl("layer", "stack"),
        _decl("material", "stack"),
        _decl("below", "stack"),
    ]
    return ds


REGISTRY_SMALL = FakeRegistry(_base())
REGISTRY_FULL = FakeRegistry(_full())
