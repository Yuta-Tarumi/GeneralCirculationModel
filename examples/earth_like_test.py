"""Earth-like SPEEDY-inspired shallow-water test case.

This example mirrors the SPEEDY model's default resolution (8 vertical levels,
48 latitude points, 96 longitude points) while using the repository's
single-layer shallow-water core.  Orography, sea surface temperature, and
explicit diurnal solar forcing are omitted, but the thermal relaxation forcing
and beta-plane dynamics follow the SPEEDY spirit on a flat planet with an
Earth-like equatorial circumference of 40,000 km.
"""

from __future__ import annotations

import jax.numpy as jnp

from gcm import Grid, ShallowWaterModel, ShallowWaterParameters
from gcm.forcing import thermal_relaxation
from gcm.initial_conditions import gaussian_perturbation


def main() -> None:
    # Horizontal grid matches the SPEEDY spectral truncation's native grid
    # (96 longitude points and 48 latitude points).  A nominal eight-layer
    # vertical structure is represented only in the diagnostics for this
    # barotropic shallow-water configuration.
    vertical_levels = 8
    grid = Grid(nx=96, ny=48, length_x=4.0e7, length_y=2.0e7)

    # Earth-like parameter choices on a beta-plane without mountains or SST
    # variations.
    params = ShallowWaterParameters(
        gravity=9.81,
        mean_depth=8000.0,
        coriolis_f0=0.0,
        coriolis_beta=2.3e-11,
        viscosity=400.0,
        diffusivity=400.0,
    )

    # A weak equatorial perturbation seeds wave activity that is relaxed toward
    # a meridional height contrast reminiscent of a baroclinic thermal wind.
    initial_state = gaussian_perturbation(
        grid,
        amplitude=12.0,
        width=8.0e5,
        center_x=0.25 * grid.length_x,
        center_y=0.5 * grid.length_y,
    )

    _, y = grid.xy
    latitude = (y - 0.5 * grid.length_y) / (0.5 * grid.length_y) * (0.5 * jnp.pi)
    target_height = 80.0 * jnp.sin(latitude) * jnp.cos(latitude)
    forcing = thermal_relaxation(target_height=target_height, timescale=10.0 * 24 * 3600.0)

    model = ShallowWaterModel(grid, params, forcing_fn=forcing)
    # A very short integration keeps runtime modest when running without the
    # accelerated JAX backend while still exercising the SPEEDY-like
    # horizontal resolution.
    result = model.run(initial_state, dt=900.0, num_steps=2, output_interval=1)

    print(f"Running {vertical_levels}-level equivalent shallow-water test:")
    for t, ke, pe in zip(result.times, result.kinetic_energy, result.potential_energy):
        days = t / 86400.0
        print(f"t = {days:6.2f} days | KE = {ke:.3e} | PE = {pe:.3e}")


if __name__ == "__main__":
    main()
