"""Lightweight local stub of the :mod:`jax` package for environments without JAX."""
from __future__ import annotations

from . import numpy  # noqa: F401  (re-exported as a submodule)
from . import lax  # noqa: F401
from . import tree_util  # noqa: F401

Array = numpy.Array

def jit(func=None, *, static_argnames=()):
    """Dummy :func:`jax.jit` decorator that returns the original function."""

    del static_argnames

    if func is None:
        def decorator(fn):
            return fn

        return decorator

    return func
