"""The builders of models and their settings.

    @builder("chain_link", group="fences", doc="...", settings=dict(width=num(3, 0.3, 30, "m", "how long the panel is"), ...))
    def chain_link(width, height, ..., seed, detail): return [Piece(...), ...]

The settings are the signature in the recipe language, the sliders of the page and the table in docs/models.md, so everything about one is said here once.
Every builder gets ``seed`` and ``detail`` by itself.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

MODULES = ("wire", "nets", "bars")                # patina/model/<name>.py: the files with builders, in the order of the docs


@dataclass(frozen=True)
class Setting:
    kind: str                             # num, int, bool, choice
    default: Any
    doc: str
    lo: float | None = None
    hi: float | None = None
    unit: str = ""
    choices: tuple[str, ...] = ()

    @property
    def lang_kind(self) -> str:
        """The kind as patina.lang.asset knows it."""
        return "choice:" + ",".join(self.choices) if self.kind == "choice" else self.kind


def num(default: float, lo: float, hi: float, unit: str, doc: str) -> Setting:
    return Setting("num", float(default), doc, lo, hi, unit)


def whole(default: int, lo: int, hi: int, doc: str) -> Setting:
    return Setting("int", int(default), doc, lo, hi, "count")


def switch(default: bool, doc: str) -> Setting:
    return Setting("bool", default, doc)


def choice(default: str, choices: tuple[str, ...], doc: str) -> Setting:
    return Setting("choice", default, doc, choices=tuple(choices))


SEED = Setting("int", 0, "another number gives another one of the same kind", 0, 2**31 - 1, "any")
DETAIL = Setting("num", 1.0, "how finely round things are cut: 0.5 has about half the triangles", 0.2, 3.0, "factor")


@dataclass(frozen=True)
class Builder:
    name: str
    group: str
    doc: str
    settings: dict[str, Setting]
    fn: Callable
    example: str = ""


@dataclass
class Piece:
    """Triangles with one look. Metres, right-handed, +Z up, the ground at z = 0; triangles counter-clockwise seen from outside.

    look  the name of its texture (patina/model/looks)
    UV    in repeats of the look's picture: u to the right, v DOWN (0 = its top edge)
    tell  values the builder gives the look's recipe, for names that it sets at its top level: {"hooks": 8}
    C     optional tint per corner, 0 to 1, multiplied with the colour. For dirt, age and breaking up a repeat, never for shade
    W     optional sway in the wind per corner, 0 (stands still) to 1 (tip of a blade)
    """

    look: str
    P: np.ndarray
    N: np.ndarray
    UV: np.ndarray
    T: np.ndarray
    C: np.ndarray | None = None
    W: np.ndarray | None = None
    name: str = ""
    tell: dict = field(default_factory=dict)


_BUILDERS: dict[str, Builder] = {}


def builder(name: str, *, group: str, doc: str, settings: dict[str, Setting], example: str = ""):
    def keep(fn: Callable) -> Callable:
        _BUILDERS[name] = Builder(name, group, " ".join(doc.split()), {**settings, "detail": DETAIL, "seed": SEED}, fn, example)
        return fn
    return keep


def builders() -> dict[str, Builder]:
    """All builders, name -> Builder."""
    for m in MODULES:
        importlib.import_module(f"patina.model.{m}")
    return _BUILDERS


__all__ = ["Builder", "Piece", "Setting", "builder", "builders", "choice", "num", "switch", "whole"]
