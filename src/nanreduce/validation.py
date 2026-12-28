"""Supported API contract, function resolution and axis normalization."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from .errors import InvalidAxisError, UnsupportedReductionError

SUPPORTED_FUNCTION_NAMES = (
    "nansum",
    "nanprod",
    "nanmean",
    "nanstd",
    "nanvar",
    "nanmin",
    "nanmax",
)

FUNCTIONS: dict[str, Callable[..., Any]] = {
    "nansum": np.nansum,
    "nanprod": np.nanprod,
    "nanmean": np.nanmean,
    "nanstd": np.nanstd,
    "nanvar": np.nanvar,
    "nanmin": np.nanmin,
    "nanmax": np.nanmax,
}

SUPPORTED_DTYPE_NAMES = ("float16", "float32", "float64")
SUPPORTED_DTYPES = tuple(np.dtype(name) for name in SUPPORTED_DTYPE_NAMES)

MISSING_IDENTITY: dict[str, float] = {"nansum": 0.0, "nanprod": 1.0}


def resolve_function(function: Any) -> tuple[str, Callable[..., Any]]:
    """Resolve a supported function name or NumPy callable to ``(name, fn)``."""
    if isinstance(function, str):
        name = function
        if name in FUNCTIONS:
            return name, FUNCTIONS[name]
        raise UnsupportedReductionError(
            f"unsupported reduction function {function!r}; supported: {', '.join(SUPPORTED_FUNCTION_NAMES)}"
        )
    if callable(function):
        for name, fn in FUNCTIONS.items():
            if function is fn:
                return name, fn
        raise UnsupportedReductionError(
            f"unsupported reduction function {function!r}; only NumPy {', '.join(SUPPORTED_FUNCTION_NAMES)} are supported"
        )
    raise UnsupportedReductionError(
        f"unsupported reduction function {function!r}; expected a supported name or NumPy nan function"
    )


def as_supported_array(array: Any) -> np.ndarray:
    """Convert to an ndarray and reject unsupported dtypes/objects/0-d inputs."""
    try:
        arr = np.asarray(array)
    except Exception as exc:  # ragged lists, generators that fail conversion, etc.
        raise UnsupportedReductionError(f"unsupported array-like object: {exc}") from exc
    if arr.dtype not in SUPPORTED_DTYPES:
        raise UnsupportedReductionError(
            f"unsupported dtype {arr.dtype}; supported floating dtypes: {', '.join(SUPPORTED_DTYPE_NAMES)}"
        )
    if arr.ndim < 1:
        raise UnsupportedReductionError("0-d arrays are unsupported; provide at least a 1D array")
    return arr


def normalize_axes(axis: Any, ndim: int) -> tuple[int, ...]:
    """Normalize ``None``/int/tuple axis to a sorted tuple of distinct axes."""
    if axis is None:
        return tuple(range(ndim))
    if isinstance(axis, bool):
        raise InvalidAxisError("axis must be an integer or tuple of integers, not bool")
    if isinstance(axis, (int, np.integer)):
        raw = (int(axis),)
    elif isinstance(axis, (tuple, list)):
        raw = tuple(axis)
    else:
        raise InvalidAxisError(f"invalid axis {axis!r}; expected None, int or tuple of ints")
    if not raw:
        raise InvalidAxisError("empty axis tuple is unsupported")
    normalized: list[int] = []
    for item in raw:
        if isinstance(item, bool) or not isinstance(item, (int, np.integer)):
            raise InvalidAxisError(f"invalid axis entry {item!r}")
        value = int(item)
        if value < 0:
            value += ndim
        if value < 0 or value >= ndim:
            raise InvalidAxisError(f"axis {item} is out of bounds for array of dimension {ndim}")
        if value in normalized:
            raise InvalidAxisError(f"duplicate axis {item}")
        normalized.append(value)
    return tuple(sorted(normalized))


def reduced_shape(
    shape: tuple[int, ...], axes: tuple[int, ...], keepdims: bool
) -> tuple[int, ...]:
    if keepdims:
        return tuple(1 if i in axes else int(dim) for i, dim in enumerate(shape))
    return tuple(int(dim) for i, dim in enumerate(shape) if i not in axes)


def call_axis(axis: Any, axes: tuple[int, ...]) -> Any:
    """Return an axis argument suitable for NumPy matching normalized axes."""
    if axis is None:
        return None
    if isinstance(axis, (int, np.integer)):
        return axes[0]
    return axes
