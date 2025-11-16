"""Simple general circulation model components built with JAX.

This package exposes utilities for creating finite-difference shallow-water
models on a beta-plane domain.  It is intended as an educational starting point
for experimenting with dynamical cores written in JAX.
"""

from .grid import Grid
from .state import ShallowWaterState
from .parameters import ShallowWaterParameters
from .model import ShallowWaterModel
from .terrain import gaussian_mountain
from . import operators

__all__ = [
    "Grid",
    "ShallowWaterParameters",
    "ShallowWaterModel",
    "ShallowWaterState",
    "gaussian_mountain",
    "operators",
]
