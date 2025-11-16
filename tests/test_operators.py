"""Tests for finite-difference operators."""

from __future__ import annotations

import jax.numpy as jnp

from gcm.grid import Grid
from gcm import operators


def test_laplacian_of_constant_is_zero():
    grid = Grid(nx=16, ny=8, length_x=1.0, length_y=1.0)
    field = jnp.ones((grid.ny, grid.nx))
    result = operators.laplacian(field, grid)
    assert jnp.allclose(result, 0.0)


def test_divergence_of_rotational_flow_is_zero():
    grid = Grid(nx=32, ny=32, length_x=2.0, length_y=2.0)
    x, y = grid.xy
    u = -y
    v = x
    div = operators.divergence(u, v, grid)
    assert jnp.max(jnp.abs(div)) < 1e-6
