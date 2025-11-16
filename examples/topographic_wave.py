"""Barotropic wave over topography with Matplotlib visualization."""

from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib import animation
import numpy as np
from pathlib import Path
import jax.numpy as jnp

from gcm import Grid, ShallowWaterModel, ShallowWaterParameters, gaussian_mountain
from gcm.forcing import thermal_relaxation
from gcm.initial_conditions import gaussian_perturbation


def main() -> None:
    figure_dir = Path(__file__).resolve().parent.parent / "figure"
    figure_dir.mkdir(parents=True, exist_ok=True)

    grid = Grid(nx=96, ny=48, length_x=3.0e7, length_y=1.5e7)
    params = ShallowWaterParameters(
        gravity=9.81,
        mean_depth=8000.0,
        coriolis_f0=1.0e-4,
        coriolis_beta=1.6e-11,
        viscosity=100.0,
        diffusivity=100.0,
    )

    mountain = gaussian_mountain(
        grid, height=1500.0, width=6.0e5, center_x=0.35 * grid.length_x
    )

    x, y = grid.xy
    jet_height = 150.0 * jnp.cos(2.0 * jnp.pi * (y - 0.5 * grid.length_y) / grid.length_y)
    relaxation = thermal_relaxation(target_height=jet_height, timescale=8.0 * 24 * 3600.0)

    initial_state = gaussian_perturbation(
        grid, amplitude=3.0, width=5.0e5, center_x=0.3 * grid.length_x
    )

    model = ShallowWaterModel(
        grid,
        params,
        forcing_fn=relaxation,
        topography=mountain,
    )

    result = model.run(initial_state, dt=180.0, num_steps=360, output_interval=12)
    final_eta = result.states.eta[-1]

    eta_series = [np.asarray(eta) for eta in result.states.eta]

    x_km = grid.x / 1000.0
    y_km = grid.y / 1000.0
    X, Y = jnp.meshgrid(x_km, y_km, indexing="ij")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5), sharex=True, sharey=True)

    eta_plot = np.asarray(final_eta)
    mountain_plot = np.asarray(mountain)

    levels_eta = jnp.linspace(jnp.min(final_eta), jnp.max(final_eta), 21)
    contour_eta = ax1.contourf(
        X, Y, eta_plot.T, levels=levels_eta, cmap="RdBu_r"
    )
    ax1.contour(X, Y, mountain_plot.T, colors="k", linewidths=0.6, levels=10)
    fig.colorbar(contour_eta, ax=ax1, label="Surface height anomaly (m)")
    ax1.set_title("Final surface height")
    ax1.set_xlabel("x (km)")
    ax1.set_ylabel("y (km)")

    contour_topo = ax2.contourf(
        X, Y, mountain_plot.T, levels=15, cmap="Greens"
    )
    fig.colorbar(contour_topo, ax=ax2, label="Topography (m)")
    ax2.set_title("Prescribed mountain")
    ax2.set_xlabel("x (km)")

    fig.suptitle(
        "Barotropic wave forced by Newtonian relaxation over topography", fontsize=12
    )
    fig.tight_layout()
    output_path = figure_dir / "topographic_wave.png"
    fig.savefig(output_path, dpi=150)
    print(f"Saved visualization to {output_path.relative_to(Path.cwd())}")

    fig_anim, ax_anim = plt.subplots(figsize=(6, 4))
    topo_anim = [
        ax_anim.contour(
            X, Y, mountain_plot.T, colors="k", linewidths=0.6, levels=10
        )
    ]
    contour_anim = [
        ax_anim.contourf(
            X, Y, eta_series[0].T, levels=levels_eta, cmap="RdBu_r"
        )
    ]
    fig_anim.colorbar(contour_anim[0], ax=ax_anim, label="Surface height anomaly (m)")
    ax_anim.set_title("Surface height anomaly")
    ax_anim.set_xlabel("x (km)")
    ax_anim.set_ylabel("y (km)")

    def update(frame: int):
        contour_anim[0].remove()
        topo_anim[0].remove()
        contour_anim[0] = ax_anim.contourf(
            X, Y, eta_series[frame].T, levels=levels_eta, cmap="RdBu_r"
        )
        topo_anim[0] = ax_anim.contour(
            X, Y, mountain_plot.T, colors="k", linewidths=0.6, levels=10
        )
        return []

    anim = animation.FuncAnimation(
        fig_anim, update, frames=len(eta_series), interval=50, blit=False
    )
    animation_path = figure_dir / "topographic_wave.mp4"
    anim.save(animation_path, dpi=150, fps=10)
    print(f"Saved animation to {animation_path.relative_to(Path.cwd())}")


if __name__ == "__main__":
    main()
