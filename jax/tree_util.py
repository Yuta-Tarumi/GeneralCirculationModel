"""Minimal :mod:`jax.tree_util` compatibility layer."""
from __future__ import annotations


def register_pytree_node_class(cls):
    """Return the class unchanged; decorator shim for compatibility."""

    return cls
