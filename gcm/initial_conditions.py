"""Convenience functions for setting up initial states."""

from __future__ import annotations

import jax.numpy as jnp

from .grid import Grid
from .state import ShallowWaterState


def resting_atmosphere(grid: Grid) -> ShallowWaterState:
    """Return a state at rest with zero height perturbation."""

    zeros = grid.zeros()
    return ShallowWaterState(u=zeros, v=zeros, eta=zeros)


def gaussian_perturbation(
    grid: Grid,
    amplitude: float,
    width: float,
    center_x: float | None = None,
    center_y: float | None = None,
) -> ShallowWaterState:
    """Return a resting state with a Gaussian height perturbation."""

    x, y = grid.xy
    cx = center_x if center_x is not None else 0.5 * grid.length_x
    cy = center_y if center_y is not None else 0.5 * grid.length_y
    r2 = ((x - cx) ** 2 + (y - cy) ** 2) / (width ** 2)
    eta = amplitude * jnp.exp(-0.5 * r2)
    zeros = jnp.zeros_like(eta)
    return ShallowWaterState(u=zeros, v=zeros, eta=eta)
