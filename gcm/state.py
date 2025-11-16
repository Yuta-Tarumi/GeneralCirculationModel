"""State containers and helper functions for the shallow-water model."""

from __future__ import annotations

from dataclasses import dataclass

import jax.numpy as jnp
from jax import tree_util


@tree_util.register_pytree_node_class
@dataclass(frozen=True)
class ShallowWaterState:
    """Model prognostic variables.

    Attributes
    ----------
    u, v:
        Zonal and meridional velocity components with shape ``(ny, nx)``.
    eta:
        Free-surface height anomaly relative to the mean depth with shape
        ``(ny, nx)``.
    """

    u: jnp.ndarray
    v: jnp.ndarray
    eta: jnp.ndarray

    def tree_flatten(self):
        return (self.u, self.v, self.eta), None

    @classmethod
    def tree_unflatten(cls, aux, children):
        return cls(*children)

    def replace(self, **kwargs) -> "ShallowWaterState":
        """Return a new state with specified fields replaced."""

        return ShallowWaterState(**{**self.__dict__, **kwargs})

    @property
    def shape(self) -> tuple[int, int]:
        """Return the spatial shape of the prognostic fields."""

        return self.u.shape

    def zeros_like(self) -> "ShallowWaterState":
        """Return a state with fields of zeros matching the current shape."""

        return ShallowWaterState(
            u=jnp.zeros_like(self.u),
            v=jnp.zeros_like(self.v),
            eta=jnp.zeros_like(self.eta),
        )

    def kinetic_energy(self) -> jnp.ndarray:
        """Grid-cell kinetic energy density."""

        return 0.5 * (self.u ** 2 + self.v ** 2)
