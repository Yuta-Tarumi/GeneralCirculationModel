"""Diagnostic helper functions."""

from __future__ import annotations

import jax.numpy as jnp

from .parameters import ShallowWaterParameters
from .state import ShallowWaterState


def total_energy(state: ShallowWaterState, params: ShallowWaterParameters) -> float:
    """Return the domain-mean total mechanical energy."""

    ke = jnp.mean(state.kinetic_energy())
    pe = 0.5 * params.gravity * jnp.mean(state.eta ** 2)
    return ke + pe
