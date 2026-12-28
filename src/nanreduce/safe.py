"""All-NaN-aware safe reductions preserving partial/finite results exactly."""

from __future__ import annotations

import warnings
from typing import Any, NamedTuple

import numpy as np

from .validation import (
    as_supported_array,
    call_axis,
    normalize_axes,
    resolve_function,
)


class SafeResult(NamedTuple):
    """Explicit result object: ``values`` plus per-slice ``valid_counts``."""

    values: Any
    valid_counts: np.ndarray


def safe_reduce(
    array: Any,
    function: Any = "nansum",
    axis: Any = None,
    keepdims: bool = False,
    with_counts: bool = False,
) -> Any:
    """Reduce with NumPy, replacing all-NaN slice outputs with NaN.

    Supported dtypes are float16/float32/float64; supported functions are the
    seven NumPy nan reductions in ``SUPPORTED_FUNCTION_NAMES``. Unsupported
    dtypes, functions, objects, 0-d arrays and invalid axes raise
    ``UnsupportedReductionError`` / ``InvalidAxisError`` (never a definitive
    result).
    """
    arr = as_supported_array(array)
    name, fn = resolve_function(function)
    axes = normalize_axes(axis, arr.ndim)
    call_args_axis = call_axis(axis, axes)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        raw = fn(arr, axis=call_args_axis, keepdims=keepdims)
    raw_arr = np.asarray(raw)
    valid_counts_raw = np.sum(
        ~np.isnan(arr),
        axis=call_args_axis,
        keepdims=keepdims,
        dtype=np.intp,
    )
    valid_counts = np.asarray(valid_counts_raw, dtype=np.intp)
    if valid_counts.shape != raw_arr.shape:
        raise RuntimeError(
            f"valid_counts shape {valid_counts.shape} != result shape {raw_arr.shape}"
        )
    all_nan_mask = valid_counts == 0
    if np.any(all_nan_mask):
        if raw_arr.ndim == 0:
            if bool(all_nan_mask.item()):
                values: Any = raw_arr.dtype.type(np.nan)
            else:
                values = raw
        else:
            result_arr = raw_arr.copy(order="K")
            result_arr[all_nan_mask] = np.nan
            values = result_arr
    else:
        values = raw
    if with_counts:
        return SafeResult(values=values, valid_counts=valid_counts)
    return values


def safe_nansum(
    array: Any,
    axis: Any = None,
    keepdims: bool = False,
    with_counts: bool = False,
) -> Any:
    """Safe ``np.nansum``: all-NaN slices become NaN, never silent 0."""
    return safe_reduce(
        array, "nansum", axis=axis, keepdims=keepdims, with_counts=with_counts
    )


def safe_nanprod(
    array: Any,
    axis: Any = None,
    keepdims: bool = False,
    with_counts: bool = False,
) -> Any:
    """Safe ``np.nanprod``: all-NaN slices become NaN, never silent 1."""
    return safe_reduce(
        array, "nanprod", axis=axis, keepdims=keepdims, with_counts=with_counts
    )
