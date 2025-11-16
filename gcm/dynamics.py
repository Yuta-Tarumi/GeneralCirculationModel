"""Time tendencies for the shallow-water equations."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from . import operators
from .grid import Grid
from .parameters import ShallowWaterParameters
from .state import ShallowWaterState


def coriolis_parameter(grid: Grid, params: ShallowWaterParameters) -> jnp.ndarray:
    """Return the Coriolis parameter on the grid."""

    _, y = grid.xy
    y0 = 0.5 * grid.length_y
    return params.coriolis_parameter(y, y0)


def shallow_water_tendencies(
    state: ShallowWaterState,
    grid: Grid,
    params: ShallowWaterParameters,
    forcing: ShallowWaterState,
    topography: jnp.ndarray | None = None,
) -> ShallowWaterState:
    """Return the time tendencies for the shallow-water equations."""

    u, v, eta = state.u, state.v, state.eta

    topo = jnp.zeros_like(eta) if topography is None else topography

    du_dx = operators.ddx(u, grid)
    du_dy = operators.ddy(u, grid)
    dv_dx = operators.ddx(v, grid)
    dv_dy = operators.ddy(v, grid)
    deta_dx = operators.ddx(eta, grid)
    deta_dy = operators.ddy(eta, grid)
    dtopo_dx = operators.ddx(topo, grid)
    dtopo_dy = operators.ddy(topo, grid)

    adv_u = u * du_dx + v * du_dy
    adv_v = u * dv_dx + v * dv_dy

    f_cor = coriolis_parameter(grid, params)

    lap_u = operators.laplacian(u, grid)
    lap_v = operators.laplacian(v, grid)
    lap_eta = operators.laplacian(eta, grid)

    div_uv = operators.divergence(u, v, grid)
    adv_eta = u * deta_dx + v * deta_dy
    adv_topo = u * dtopo_dx + v * dtopo_dy

    du_dt = (
        -adv_u
        + f_cor * v
        - params.gravity * deta_dx
        + params.gravity * dtopo_dx
        + params.viscosity * lap_u
        + forcing.u
    )
    dv_dt = (
        -adv_v
        - f_cor * u
        - params.gravity * deta_dy
        + params.gravity * dtopo_dy
        + params.viscosity * lap_v
        + forcing.v
    )
    deta_dt = (
        -(params.mean_depth + eta - topo) * div_uv
        - adv_eta
        + adv_topo
        + params.diffusivity * lap_eta
        + forcing.eta
    )

    return ShallowWaterState(u=du_dt, v=dv_dt, eta=deta_dt)


shallow_water_tendencies_jit = jax.jit(
    shallow_water_tendencies, static_argnames=("grid", "params")
)
