"""Length and angle units. Base units are meters and radians."""

import math
from dataclasses import dataclass

__all__ = ["unitconversions", "Scales", "scales", "DEFAULT_UNITS"]

DEFAULT_UNITS = {"length": "m", "angle": "rad"}

# Base units per named unit.
unitconversions = {
    "length": {
        # Metric
        "km":   1000,
        "m":    1,
        "cm":   0.01,
        "mm":   0.001,

        # US
        "in":   0.0254,
        "ft":   0.3048,
        "yd":   0.9144,
        "mi":   1609.344,
        "mil":  0.0000254,

        "ly":   9460730472580800,
        "lns":  0.299792458,
    },
    "angle": {
        "rad":      1,
        "mrad":     0.001,
        "urad":     0.000001,

        "deg":      math.pi / 180,
        "arcmin":   math.pi / 180 / 60,
        "arcsec":   math.pi / 180 / 60 / 60,

        "grad":     math.pi / 200,
        "turn":     2 * math.pi,
    },
}


@dataclass(frozen=True)
class Scales:
    length: float   # base units (m) per current length unit
    angle: float    # radians per current angle unit


def scales(units: dict) -> Scales:
    return Scales(float(unitconversions["length"][units["length"]]),
                  float(unitconversions["angle"][units["angle"]]))
