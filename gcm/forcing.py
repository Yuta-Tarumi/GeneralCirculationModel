"""Forcing utilities for the shallow-water model."""

from __future__ import annotations

from typing import Callable

import jax.numpy as jnp

from .grid import Grid
from .state import ShallowWaterState


ForcingFn = Callable[[float, ShallowWaterState, Grid], ShallowWaterState]


def zero_forcing(_: float, state: ShallowWaterState, __: Grid) -> ShallowWaterState:
    """Return a forcing state with all components equal to zero."""

    return state.zeros_like()


def thermal_relaxation(
    target_height: jnp.ndarray,
    timescale: float,
) -> ForcingFn:
    """Newtonian relaxation towards a prescribed height field.

    Parameters
    ----------
    target_height:
        Array with the same shape as ``eta`` describing the equilibrium
        free-surface height anomaly.
    timescale:
        Relaxation timescale in seconds.
    """

    def forcing(t: float, state: ShallowWaterState, grid: Grid) -> ShallowWaterState:
        del t, grid
        tendency = (target_height - state.eta) / timescale
        zeros = jnp.zeros_like(tendency)
        return ShallowWaterState(u=zeros, v=zeros, eta=tendency)

    return forcing
