"""Terrain generation utilities."""

from __future__ import annotations

import jax.numpy as jnp

from .grid import Grid


def gaussian_mountain(
    grid: Grid,
    height: float,
    width: float,
    center_x: float | None = None,
    center_y: float | None = None,
) -> jnp.ndarray:
    """Return a Gaussian bump representing bottom topography.

    Parameters
    ----------
    grid:
        Target grid for the terrain field.
    height:
        Peak height of the mountain in meters.
    width:
        E-folding radius of the mountain in meters.
    center_x, center_y:
        Optional coordinates for the mountain center. Defaults to the
        domain center when not provided.
    """

    x, y = grid.xy
    cx = center_x if center_x is not None else 0.5 * grid.length_x
    cy = center_y if center_y is not None else 0.5 * grid.length_y
    r2 = ((x - cx) ** 2 + (y - cy) ** 2) / (width ** 2)
    return height * jnp.exp(-0.5 * r2)

