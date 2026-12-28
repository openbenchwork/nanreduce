"""Independent slice-validity oracle for nanreduce.

This module deliberately does not call NumPy's ``nan*`` reductions. It walks
each output slice with plain Python loops, counts non-NaN elements with
``math.isnan``, and computes expected missing/present outcomes from the valid
elements. Even the output array storage is only a container.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from typing import Any, Iterator

import numpy as np

from .validation import normalize_axes, reduced_shape, resolve_function


@dataclass(frozen=True)
class OracleResult:
    function: str
    axes: tuple[int, ...]
    shape: tuple[int, ...]
    valid_counts: np.ndarray
    expected_missing: np.ndarray
    expected_values: np.ndarray


def iter_output_indices(shape: tuple[int, ...]) -> Iterator[tuple[int, ...]]:
    if not shape:
        yield ()
        return
    yield from itertools.product(*(range(int(n)) for n in shape))


def _slice_values(
    arr: np.ndarray, out_idx: tuple[int, ...], axes: tuple[int, ...], keepdims: bool
) -> list[float]:
    ndim = arr.ndim
    base = [0] * ndim
    if keepdims:
        for i in range(ndim):
            if i not in axes:
                base[i] = int(out_idx[i])
    else:
        j = 0
        for i in range(ndim):
            if i in axes:
                continue
            base[i] = int(out_idx[j])
            j += 1
    reduced_shape = [arr.shape[ax] for ax in axes]
    values: list[float] = []
    for combo in itertools.product(*(range(n) for n in reduced_shape)):
        idx = list(base)
        for ax, pos in zip(axes, combo):
            idx[ax] = pos
        values.append(float(arr[tuple(idx)]))
    return values


def _python_value(function: str, values: list[float]) -> float:
    if not values:
        return math.nan
    if function == "nansum":
        return math.fsum(values)
    if function == "nanprod":
        product = 1.0
        for value in values:
            product *= value
        return product
    if function == "nanmean":
        return math.fsum(values) / len(values)
    if function in ("nanvar", "nanstd"):
        mean = math.fsum(values) / len(values)
        variance = math.fsum((value - mean) ** 2 for value in values) / len(values)
        return math.sqrt(variance) if function == "nanstd" else variance
    if function == "nanmin":
        return min(values)
    if function == "nanmax":
        return max(values)
    raise ValueError(f"unknown function {function!r}")


def oracle_reduce(
    array: Any,
    function: Any = "nansum",
    axis: Any = None,
    keepdims: bool = False,
) -> OracleResult:
    """Compute per-slice valid counts and expected missing/present outcomes."""
    arr = np.asarray(array)
    name, _ = resolve_function(function)
    axes = normalize_axes(axis, arr.ndim)
    out_shape = reduced_shape(arr.shape, axes, keepdims)
    counts: list[int] = []
    missing: list[bool] = []
    values: list[float] = []
    for out_idx in iter_output_indices(out_shape):
        raw_values = _slice_values(arr, out_idx, axes, keepdims)
        valid = [value for value in raw_values if not math.isnan(value)]
        counts.append(len(valid))
        missing.append(len(valid) == 0)
        values.append(_python_value(name, valid))
    arr_counts = np.asarray(counts, dtype=np.intp).reshape(out_shape)
    arr_missing = np.asarray(missing, dtype=bool).reshape(out_shape)
    arr_values = np.asarray(values, dtype=np.float64).reshape(out_shape)
    return OracleResult(
        function=name,
        axes=axes,
        shape=out_shape,
        valid_counts=arr_counts,
        expected_missing=arr_missing,
        expected_values=arr_values,
    )
