"""Integration smoke tests for the shallow-water model."""

from __future__ import annotations

import jax.numpy as jnp

from gcm.grid import Grid
from gcm.initial_conditions import gaussian_perturbation
from gcm.model import ShallowWaterModel
from gcm.parameters import ShallowWaterParameters


def test_model_run_produces_finite_values():
    grid = Grid(nx=16, ny=8, length_x=1.0e7, length_y=5.0e6)
    params = ShallowWaterParameters(
        gravity=9.81,
        mean_depth=5000.0,
        coriolis_f0=1.0e-4,
        coriolis_beta=2.0e-11,
        viscosity=100.0,
        diffusivity=100.0,
    )

    initial_state = gaussian_perturbation(grid, amplitude=1.0, width=1.0e6)

    model = ShallowWaterModel(grid, params)

    result = model.run(initial_state, dt=600.0, num_steps=20, output_interval=5)

    assert result.times.shape[0] == 4
    assert jnp.all(jnp.isfinite(result.kinetic_energy))
    assert jnp.all(jnp.isfinite(result.potential_energy))
    assert result.states.u.shape == (4, grid.ny, grid.nx)
