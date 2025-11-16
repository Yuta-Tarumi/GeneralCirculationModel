"""Finite-difference operators for the shallow-water equations."""

from __future__ import annotations

import jax.numpy as jnp

from .grid import Grid


def _roll(field: jnp.ndarray, shift: int, axis: int) -> jnp.ndarray:
    """Roll helper that keeps JIT-friendly semantics."""

    return jnp.roll(field, shift=shift, axis=axis)


def ddx(field: jnp.ndarray, grid: Grid) -> jnp.ndarray:
    """Centered finite-difference derivative in the x direction."""

    return (_roll(field, -1, axis=1) - _roll(field, 1, axis=1)) / (2.0 * grid.dx)


def ddy(field: jnp.ndarray, grid: Grid) -> jnp.ndarray:
    """Centered finite-difference derivative in the y direction."""

    return (_roll(field, -1, axis=0) - _roll(field, 1, axis=0)) / (2.0 * grid.dy)


def divergence(u: jnp.ndarray, v: jnp.ndarray, grid: Grid) -> jnp.ndarray:
    """Compute the divergence of a vector field."""

    return ddx(u, grid) + ddy(v, grid)


def laplacian(field: jnp.ndarray, grid: Grid) -> jnp.ndarray:
    """Two-dimensional Laplacian with periodic boundaries."""

    term_x = _roll(field, -1, axis=1) - 2.0 * field + _roll(field, 1, axis=1)
    term_y = _roll(field, -1, axis=0) - 2.0 * field + _roll(field, 1, axis=0)
    return term_x / (grid.dx ** 2) + term_y / (grid.dy ** 2)


def advective_derivative(field: jnp.ndarray, u: jnp.ndarray, v: jnp.ndarray, grid: Grid) -> jnp.ndarray:
    """Material derivative of ``field`` under velocity ``(u, v)``."""

    return u * ddx(field, grid) + v * ddy(field, grid)
