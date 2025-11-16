"""Grid utilities for the shallow-water general circulation model."""

from __future__ import annotations

from dataclasses import dataclass

import jax.numpy as jnp


@dataclass(frozen=True)
class Grid:
    """Uniform two-dimensional grid on a rectangular beta-plane domain.

    Parameters
    ----------
    nx, ny:
        Number of grid cells in the zonal (x) and meridional (y) directions.
    length_x, length_y:
        Physical size of the domain in meters.
    """

    nx: int
    ny: int
    length_x: float
    length_y: float

    def __post_init__(self) -> None:
        if self.nx <= 0 or self.ny <= 0:
            raise ValueError("grid dimensions must be positive")
        if self.length_x <= 0.0 or self.length_y <= 0.0:
            raise ValueError("domain lengths must be positive")

    @property
    def dx(self) -> float:
        """Grid spacing in the x direction."""

        return self.length_x / float(self.nx)

    @property
    def dy(self) -> float:
        """Grid spacing in the y direction."""

        return self.length_y / float(self.ny)

    @property
    def x(self) -> jnp.ndarray:
        """Cell-centered zonal coordinates."""

        return jnp.linspace(0.0, self.length_x, num=self.nx, endpoint=False)

    @property
    def y(self) -> jnp.ndarray:
        """Cell-centered meridional coordinates."""

        return jnp.linspace(0.0, self.length_y, num=self.ny, endpoint=False)

    @property
    def xy(self) -> tuple[jnp.ndarray, jnp.ndarray]:
        """Meshgrid of cell-centered coordinates with shape ``(ny, nx)``."""

        y2d, x2d = jnp.meshgrid(self.y, self.x, indexing="ij")
        return x2d, y2d

    def zeros(self) -> jnp.ndarray:
        """Convenience helper returning a zero field on the grid."""

        return jnp.zeros((self.ny, self.nx))
