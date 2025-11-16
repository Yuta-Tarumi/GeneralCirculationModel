"""High-level shallow-water general circulation model."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import jax
import jax.numpy as jnp

from .dynamics import shallow_water_tendencies_jit
from .forcing import ForcingFn, zero_forcing
from .grid import Grid
from .parameters import ShallowWaterParameters
from .state import ShallowWaterState


@dataclass
class IntegrationResult:
    """Container for model trajectory output."""

    times: jnp.ndarray
    states: ShallowWaterState
    kinetic_energy: jnp.ndarray
    potential_energy: jnp.ndarray


class ShallowWaterModel:
    """Finite-difference shallow-water model on a beta-plane."""

    def __init__(
        self,
        grid: Grid,
        params: ShallowWaterParameters,
        forcing_fn: ForcingFn | None = None,
        topography: jnp.ndarray | None = None,
    ) -> None:
        self.grid = grid
        self.params = params
        self.forcing_fn = forcing_fn or zero_forcing
        if topography is not None:
            if topography.shape != (grid.ny, grid.nx):
                raise ValueError("topography shape must match grid dimensions")
            self.topography = jnp.asarray(topography)
        else:
            self.topography = None

        self._step_fn = jax.jit(self._rk4_step)

    def tendencies(self, state: ShallowWaterState, t: float) -> ShallowWaterState:
        forcing = self.forcing_fn(t, state, self.grid)
        return shallow_water_tendencies_jit(
            state, self.grid, self.params, forcing, self.topography
        )

    def _rk4_step(self, state: ShallowWaterState, t: float, dt: float) -> ShallowWaterState:
        """Advance the state using fourth-order Runge--Kutta."""

        k1 = self.tendencies(state, t)
        k2 = self.tendencies(state.replace(
            u=state.u + 0.5 * dt * k1.u,
            v=state.v + 0.5 * dt * k1.v,
            eta=state.eta + 0.5 * dt * k1.eta,
        ), t + 0.5 * dt)
        k3 = self.tendencies(state.replace(
            u=state.u + 0.5 * dt * k2.u,
            v=state.v + 0.5 * dt * k2.v,
            eta=state.eta + 0.5 * dt * k2.eta,
        ), t + 0.5 * dt)
        k4 = self.tendencies(state.replace(
            u=state.u + dt * k3.u,
            v=state.v + dt * k3.v,
            eta=state.eta + dt * k3.eta,
        ), t + dt)

        return ShallowWaterState(
            u=state.u + (dt / 6.0) * (k1.u + 2.0 * k2.u + 2.0 * k3.u + k4.u),
            v=state.v + (dt / 6.0) * (k1.v + 2.0 * k2.v + 2.0 * k3.v + k4.v),
            eta=state.eta + (dt / 6.0) * (k1.eta + 2.0 * k2.eta + 2.0 * k3.eta + k4.eta),
        )

    def step(self, state: ShallowWaterState, t: float, dt: float) -> ShallowWaterState:
        """Advance the model state by one time step."""

        return self._step_fn(state, t, dt)

    def _diagnostics(self, state: ShallowWaterState) -> tuple[jnp.ndarray, jnp.ndarray]:
        ke = jnp.mean(state.kinetic_energy())
        pe = 0.5 * self.params.gravity * jnp.mean(state.eta ** 2)
        return ke, pe

    def run(
        self,
        initial_state: ShallowWaterState,
        dt: float,
        num_steps: int,
        output_interval: Optional[int] = None,
        start_time: float = 0.0,
    ) -> IntegrationResult:
        """Integrate the model and collect diagnostics."""

        if num_steps <= 0:
            raise ValueError("num_steps must be positive")
        if dt <= 0.0:
            raise ValueError("time-step size must be positive")

        output_interval = output_interval or 1
        if output_interval <= 0:
            raise ValueError("output_interval must be positive")

        def scan_step(carry, step_idx):
            state, t = carry
            new_state = self.step(state, t, dt)
            new_time = t + dt
            ke, pe = self._diagnostics(new_state)
            return (new_state, new_time), (new_state, new_time, ke, pe)

        (_, _), (states, times, kes, pes) = jax.lax.scan(
            scan_step,
            (initial_state, start_time),
            jnp.arange(num_steps),
        )

        start = output_interval - 1
        states_out = ShallowWaterState(
            u=states.u[start::output_interval],
            v=states.v[start::output_interval],
            eta=states.eta[start::output_interval],
        )
        times_out = times[start::output_interval]
        kes_out = kes[start::output_interval]
        pes_out = pes[start::output_interval]

        return IntegrationResult(
            times=times_out,
            states=states_out,
            kinetic_energy=kes_out,
            potential_energy=pes_out,
        )
