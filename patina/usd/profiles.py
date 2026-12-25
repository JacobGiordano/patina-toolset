"""Export profiles: how patina's frame (metres, right-handed, +Z up) maps to a game's (internals 9).

The Remix runtime ignores ``metersPerUnit`` and ``upAxis`` when it loads a mod (only the game capturer writes
them), so a profile converts the points themselves. The stage metadata is still written for other tools.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Profile:
    name: str
    units_per_metre: float
    up_axis: str = "Z"                  # "Z" or "Y"
    orientation: str = "rightHanded"    # always authored: a missing orientation means left-handed
    double_sided: bool = False
    remix: bool = True                  # writes mod.usda (a mesh replacement)

    @property
    def meters_per_unit(self) -> float:
        return 1.0 / self.units_per_metre

    def stage_metadata(self) -> str:
        return (f'    upAxis = "{self.up_axis}"\n'
                f"    metersPerUnit = {self.meters_per_unit:.12g}\n")

    def points(self, p_m: np.ndarray) -> np.ndarray:
        """Positions in metres (patina frame) -> the profile's units and axes (float64)."""
        p = np.asarray(p_m, np.float64) * self.units_per_metre
        return _axes(p, self.up_axis)

    def vectors(self, n: np.ndarray) -> np.ndarray:
        """Directions (normals): the same rotation, no scale."""
        return _axes(np.asarray(n, np.float64), self.up_axis)


def _axes(v: np.ndarray, up: str) -> np.ndarray:
    if up == "Z":
        return v
    # Z-up -> Y-up, a proper rotation of -90 degrees about X: (x, y, z) -> (x, z, -y). Keeps winding.
    return np.stack([v[:, 0], v[:, 2], -v[:, 1]], axis=1)


PROFILES: dict[str, Profile] = {
    # Fallout 4: 70 units per metre, Z up (internals 9; the capture ghost uses the same numbers).
    "remix:fallout4": Profile("remix:fallout4", 70.0, "Z"),
    # Plain metres, Z up: a Remix mod for a game whose units are metres, or for inspection in other tools.
    "remix:metres": Profile("remix:metres", 1.0, "Z"),
}


def get_profile(name: str) -> Profile:
    try:
        return PROFILES[name]
    except KeyError:
        raise KeyError(f"unknown export profile {name!r}; profiles: {', '.join(PROFILES)}") from None


__all__ = ["Profile", "PROFILES", "get_profile"]
