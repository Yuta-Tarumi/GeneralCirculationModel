"""Tests for topographic forcing in the shallow-water model."""

from __future__ import annotations

import jax.numpy as jnp

from gcm import Grid, ShallowWaterModel, ShallowWaterParameters
from gcm.dynamics import shallow_water_tendencies
from gcm.forcing import zero_forcing
from gcm.initial_conditions import resting_atmosphere


def test_topography_forces_zonal_flow() -> None:
    grid = Grid(nx=6, ny=4, length_x=1.0e6, length_y=1.0e6)
    params = ShallowWaterParameters(mean_depth=1000.0, gravity=9.81)

    slope = jnp.linspace(0.0, 100.0, grid.nx)
    topography = jnp.stack([slope] * grid.ny, axis=0)

    state = resting_atmosphere(grid)
    forcing_state = zero_forcing(0.0, state, grid)

    tendencies = shallow_water_tendencies(state, grid, params, forcing_state, topography)

    assert not jnp.allclose(tendencies.u, 0.0)
    assert jnp.allclose(tendencies.v, 0.0)
    assert jnp.allclose(tendencies.eta, 0.0)


def test_model_accepts_topography() -> None:
    grid = Grid(nx=8, ny=8, length_x=1.0e6, length_y=1.0e6)
    params = ShallowWaterParameters()
    topography = jnp.zeros((grid.ny, grid.nx))

    model = ShallowWaterModel(grid, params, topography=topography)

    assert model.topography is not None
    assert model.topography.shape == (grid.ny, grid.nx)
