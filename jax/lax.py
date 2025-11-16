"""Subset of :mod:`jax.lax` primitives for local testing."""
from __future__ import annotations

from collections.abc import Iterable
from typing import Any, Callable, Sequence, Tuple

from . import numpy as jnp


def _is_sequence(value: Any) -> bool:
    return isinstance(value, (list, tuple))


def _init_storage(template: Any) -> Any:
    from gcm.state import ShallowWaterState

    if isinstance(template, ShallowWaterState):
        return {"__state__": True, "u": [], "v": [], "eta": []}
    if _is_sequence(template):
        return type(template)(_init_storage(item) for item in template)
    return []


def _append(storage: Any, value: Any) -> None:
    from gcm.state import ShallowWaterState

    if isinstance(storage, dict) and storage.get("__state__"):
        storage["u"].append(value.u)
        storage["v"].append(value.v)
        storage["eta"].append(value.eta)
    elif isinstance(storage, tuple):
        for slot, item in zip(storage, value):
            _append(slot, item)
    else:
        storage.append(value)


def _stack(storage: Any) -> Any:
    from gcm.state import ShallowWaterState

    if isinstance(storage, dict) and storage.get("__state__"):
        return ShallowWaterState(
            u=jnp.stack(storage["u"], axis=0),
            v=jnp.stack(storage["v"], axis=0),
            eta=jnp.stack(storage["eta"], axis=0),
        )
    if isinstance(storage, list):
        return jnp.array(storage)
    if isinstance(storage, tuple):
        return type(storage)(_stack(item) for item in storage)
    return jnp.array(storage)


def scan(
    f: Callable[[Any, Any], Tuple[Any, Any]],
    init: Any,
    xs: Sequence[Any] | Iterable[Any],
) -> Tuple[Any, Any]:
    """Pure-Python implementation of :func:`jax.lax.scan` for small problems."""

    if isinstance(xs, jnp.Array):
        iterator = list(xs.data)
    else:
        iterator = list(xs)

    carry = init
    outputs = None

    for x in iterator:
        carry, y = f(carry, x)
        if outputs is None:
            outputs = _init_storage(y)
        _append(outputs, y)

    if outputs is None:
        outputs = ()

    stacked_outputs = _stack(outputs)
    return carry, stacked_outputs
