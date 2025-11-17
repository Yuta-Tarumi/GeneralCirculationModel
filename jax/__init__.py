"""Lightweight local stub of :mod:`jax` with automatic passthrough when available."""

from __future__ import annotations

import importlib.metadata as importlib_metadata
import importlib.util
import sys
from pathlib import Path


def _load_real_jax_if_available() -> bool:
    """Load the installed :mod:`jax` package if it exists in the environment."""

    try:
        dist = importlib_metadata.distribution("jax")
    except importlib_metadata.PackageNotFoundError:
        return False

    module_path = Path(dist.locate_file("jax/__init__.py"))
    if not module_path.exists():
        return False

    spec = importlib.util.spec_from_file_location(__name__, module_path)
    if spec is None or spec.loader is None:
        return False

    module = importlib.util.module_from_spec(spec)
    sys.modules[__name__] = module
    spec.loader.exec_module(module)
    return True


if not _load_real_jax_if_available():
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
