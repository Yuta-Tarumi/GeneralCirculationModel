"""Model parameter containers."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ShallowWaterParameters:
    """Physical and numerical parameters for the shallow-water model."""

    gravity: float = 9.81
    mean_depth: float = 1000.0
    coriolis_f0: float = 0.0
    coriolis_beta: float = 2.0e-11
    viscosity: float = 0.0
    diffusivity: float = 0.0

    def coriolis_parameter(self, y: float, y0: float) -> float:
        """Return the Coriolis parameter at latitude coordinate ``y``.

        Parameters
        ----------
        y:
            Meridional coordinate in meters.
        y0:
            Reference latitude in meters.
        """

        return self.coriolis_f0 + self.coriolis_beta * (y - y0)
