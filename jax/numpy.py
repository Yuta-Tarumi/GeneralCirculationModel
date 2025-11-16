"""Pure-Python subset of :mod:`jax.numpy` for offline testing.

This module implements just enough functionality for the shallow-water
model tests without depending on an external ``numpy`` installation.
The ``Array`` class provides elementwise arithmetic similar to ``numpy``
arrays but backed by nested Python tuples.
"""
from __future__ import annotations

import builtins
import math
import numbers
import operator
from dataclasses import dataclass
from typing import Any, Iterable, Sequence, Tuple

Number = float | int


def _to_tuple(data: Any) -> Any:
    if isinstance(data, Array):
        return data.data
    if isinstance(data, tuple):
        return tuple(_to_tuple(item) for item in data)
    if isinstance(data, list):
        return tuple(_to_tuple(item) for item in data)
    if isinstance(data, bool):
        return data
    if isinstance(data, numbers.Real):
        return float(data)
    return data


def _infer_shape(data: Any) -> Tuple[int, ...]:
    if isinstance(data, tuple):
        if not data:
            return (0,)
        return (len(data),) + _infer_shape(data[0])
    return ()


def _map_unary(data: Any, fn) -> Any:
    if isinstance(data, tuple):
        return tuple(_map_unary(item, fn) for item in data)
    return fn(data)


def _map_binary(lhs: Any, rhs: Any, fn) -> Any:
    if isinstance(lhs, tuple):
        if isinstance(rhs, tuple):
            return tuple(_map_binary(x, y, fn) for x, y in zip(lhs, rhs))
        return tuple(_map_binary(x, rhs, fn) for x in lhs)
    if isinstance(rhs, tuple):
        return tuple(_map_binary(lhs, y, fn) for y in rhs)
    return fn(lhs, rhs)


def _flatten(data: Any) -> Iterable[Any]:
    if isinstance(data, tuple):
        for item in data:
            yield from _flatten(item)
    else:
        yield data


def _fill(shape: Sequence[int], value: float | int | bool) -> Any:
    if not shape:
        return value
    return tuple(_fill(shape[1:], value) for _ in range(shape[0]))


def _product(values: Sequence[int]) -> int:
    result = 1
    for v in values:
        result *= v
    return result


@dataclass(frozen=True)
class Array:
    data: Any

    def __post_init__(self) -> None:
        object.__setattr__(self, "data", _to_tuple(self.data))
        object.__setattr__(self, "shape", _infer_shape(self.data))

    def __iter__(self):
        return iter(self.data)

    def __len__(self) -> int:
        return len(self.data)

    def _binary(self, other: Any, fn) -> "Array":
        return Array(_map_binary(self.data, _to_tuple(other), fn))

    def _unary(self, fn) -> "Array":
        return Array(_map_unary(self.data, fn))

    def __add__(self, other: Any) -> "Array":
        return self._binary(other, operator.add)

    def __radd__(self, other: Any) -> "Array":
        return self.__add__(other)

    def __sub__(self, other: Any) -> "Array":
        return self._binary(other, operator.sub)

    def __rsub__(self, other: Any) -> "Array":
        return Array(_map_binary(_to_tuple(other), self.data, operator.sub))

    def __mul__(self, other: Any) -> "Array":
        return self._binary(other, operator.mul)

    def __rmul__(self, other: Any) -> "Array":
        return self.__mul__(other)

    def __truediv__(self, other: Any) -> "Array":
        return self._binary(other, operator.truediv)

    def __rtruediv__(self, other: Any) -> "Array":
        return Array(_map_binary(_to_tuple(other), self.data, operator.truediv))

    def __pow__(self, power: Any) -> "Array":
        return self._binary(power, operator.pow)

    def __neg__(self) -> "Array":
        return self._unary(operator.neg)

    def __getitem__(self, item: Any) -> Any:
        result = self.data[item]
        if isinstance(result, tuple):
            return Array(result)
        return result

    def tolist(self) -> list[Any]:
        if isinstance(self.data, tuple):
            return [Array(x).tolist() if isinstance(x, tuple) else x for x in self.data]
        return [self.data]

    def __repr__(self) -> str:  # pragma: no cover - debugging helper
        return f"Array(shape={self.shape}, data={self.data})"


def array(data: Any) -> Array:
    return Array(data)


def asarray(data: Any) -> Array:
    return array(data)


def zeros(shape: Sequence[int] | int) -> Array:
    if isinstance(shape, int):
        shape = (shape,)
    return Array(_fill(tuple(shape), 0.0))


def ones(shape: Sequence[int] | int) -> Array:
    if isinstance(shape, int):
        shape = (shape,)
    return Array(_fill(tuple(shape), 1.0))


def full(shape: Sequence[int] | int, value: float | int | bool) -> Array:
    if isinstance(shape, int):
        shape = (shape,)
    return Array(_fill(tuple(shape), value))


def zeros_like(a: Array) -> Array:
    return Array(_fill(a.shape, 0.0))


def ones_like(a: Array) -> Array:
    return Array(_fill(a.shape, 1.0))


def full_like(a: Array, value: float | int | bool) -> Array:
    return Array(_fill(a.shape, value))


def linspace(start: Number, stop: Number, num: int, endpoint: bool = True) -> Array:
    if num <= 0:
        return Array(())
    if num == 1:
        return Array((float(start),))
    start_f = float(start)
    stop_f = float(stop)
    count = num - 1 if endpoint else num
    step = (stop_f - start_f) / (count if count != 0 else 1)
    values = []
    current = start_f
    for i in range(num):
        values.append(current)
        current += step
    if endpoint:
        values[-1] = stop_f
    return Array(tuple(values))


def arange(start: Number, stop: Number | None = None, step: Number = 1) -> Array:
    if stop is None:
        stop = float(start)
        start = 0.0
    else:
        start = float(start)
        stop = float(stop)
    step = float(step)
    values = []
    x = start
    if step > 0:
        while x < stop:
            values.append(x)
            x += step
    elif step < 0:
        while x > stop:
            values.append(x)
            x += step
    return Array(tuple(values))


def meshgrid(y: Array, x: Array, indexing: str = "xy") -> tuple[Array, Array]:
    y_vals = list(_flatten(y.data))
    x_vals = list(_flatten(x.data))
    if indexing == "ij":
        yy = tuple(tuple(y_vals[i] for _ in x_vals) for i in range(len(y_vals)))
        xx = tuple(tuple(x_vals[j] for j in range(len(x_vals))) for _ in y_vals)
    else:
        xx = tuple(tuple(x_vals[j] for j in range(len(x_vals))) for _ in y_vals)
        yy = tuple(tuple(y_vals[i] for _ in x_vals) for i in range(len(y_vals)))
    return Array(yy), Array(xx)


def roll(a: Array, shift: int, axis: int) -> Array:
    data = a.data
    if axis == 0:
        length = len(data)
        shift = shift % length
        rolled = data[-shift:] + data[:-shift]
        return Array(rolled)
    if axis == 1:
        rows = []
        for row in data:
            length = len(row)
            s = shift % length
            rows.append(row[-s:] + row[:-s])
        return Array(tuple(rows))
    raise ValueError("axis out of range")


def exp(a: Array) -> Array:
    return Array(_map_unary(a.data, math.exp))


def sqrt(a: Array) -> Array:
    return Array(_map_unary(a.data, math.sqrt))


def sin(a: Array) -> Array:
    return Array(_map_unary(a.data, math.sin))


def cos(a: Array) -> Array:
    return Array(_map_unary(a.data, math.cos))


def abs(a: Array | float) -> Array | float:
    if isinstance(a, Array):
        return Array(_map_unary(a.data, builtins_abs))
    return builtins_abs(a)


def max(a: Array) -> float:
    return builtins_max(_flatten(a.data))


def min(a: Array) -> float:
    return builtins_min(_flatten(a.data))


def sum(a: Array | Iterable[float]) -> float:
    if isinstance(a, Array):
        values = _flatten(a.data)
    else:
        values = a
    total = 0.0
    for val in values:
        total += val
    return total


def mean(a: Array) -> float:
    flat = list(_flatten(a.data))
    if not flat:
        return 0.0
    return builtins.sum(flat) / len(flat)


def stack(arrays: Sequence[Array], axis: int = 0) -> Array:
    arrays = [array(a) for a in arrays]
    if axis != 0:
        raise NotImplementedError("only axis=0 supported in this stub")
    stacked = tuple(arr.data for arr in arrays)
    return Array(stacked)


def allclose(a: Array, b: Array, rtol: float = 1e-5, atol: float = 1e-8) -> bool:
    flat_a = list(_flatten(array(a).data))
    flat_b = list(_flatten(array(b).data))
    return all(
        builtins_abs(val_a - val_b) <= atol + rtol * builtins_abs(val_b)
        for val_a, val_b in zip(flat_a, flat_b)
    )


def isfinite(a: Array) -> Array:
    return Array(_map_unary(a.data, math.isfinite))


def all(a: Array | Iterable[Any]) -> bool:  # type: ignore[override]
    if isinstance(a, Array):
        return builtins.all(val for val in _flatten(a.data))
    return builtins.all(a)


def any(a: Array | Iterable[Any]) -> bool:  # type: ignore[override]
    if isinstance(a, Array):
        return builtins.any(val for val in _flatten(a.data))
    return builtins.any(a)


pi = math.pi


builtins_abs = builtins.abs
builtins_max = builtins.max
builtins_min = builtins.min
