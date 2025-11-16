"""Example integration of the shallow-water GCM."""

from __future__ import annotations

import jax.numpy as jnp

from gcm import Grid, ShallowWaterModel, ShallowWaterParameters
from gcm.forcing import thermal_relaxation
from gcm.initial_conditions import gaussian_perturbation


def main() -> None:
    grid = Grid(nx=64, ny=32, length_x=2.0e7, length_y=1.0e7)
    params = ShallowWaterParameters(
        gravity=9.81,
        mean_depth=5000.0,
        coriolis_f0=1.0e-4,
        coriolis_beta=2.0e-11,
        viscosity=200.0,
        diffusivity=200.0,
    )

    initial_state = gaussian_perturbation(grid, amplitude=5.0, width=1.0e6)

    x, y = grid.xy
    jet_profile = 2.0 * jnp.sin(jnp.pi * y / grid.length_y)
    target = 0.1 * jet_profile
    forcing = thermal_relaxation(target_height=target, timescale=5.0 * 24 * 3600.0)

    model = ShallowWaterModel(grid, params, forcing_fn=forcing)

    result = model.run(initial_state, dt=120.0, num_steps=200, output_interval=10)

    for t, ke, pe in zip(result.times, result.kinetic_energy, result.potential_energy):
        print(f"t = {t/86400.0:.2f} days | KE = {ke:.3e} | PE = {pe:.3e}")


if __name__ == "__main__":
    main()
