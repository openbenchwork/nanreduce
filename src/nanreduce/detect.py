"""Execute real NumPy reductions and detect silent finite all-NaN outputs."""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np

from .oracle import iter_output_indices, oracle_reduce
from .validation import (
    FUNCTIONS,
    MISSING_IDENTITY,
    SUPPORTED_FUNCTION_NAMES,
    as_supported_array,
    call_axis,
    normalize_axes,
    resolve_function,
)


def call_numpy_reduction(
    array: Any,
    function: Any = "nansum",
    axis: Any = None,
    keepdims: bool = False,
) -> Any:
    """Call the real pinned NumPy nan function with warnings captured (ignored)."""
    arr = as_supported_array(array)
    name, fn = resolve_function(function)
    axes = normalize_axes(axis, arr.ndim)
    call_args_axis = call_axis(axis, axes)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        result = fn(arr, axis=call_args_axis, keepdims=keepdims)
    return result


def _scalar_value(value: Any) -> float:
    return float(np.asarray(value).item())


def detect_silent(
    array: Any,
    function: Any = "nansum",
    axis: Any = None,
    keepdims: bool = False,
    raw_result: Any = None,
) -> dict[str, Any]:
    """Detect all-NaN output slices whose real NumPy result is finite.

    The oracle is independent of NumPy's nan reductions for validity counts and
    expected missing/present classification. A silent finite output is flagged
    whenever a slice has zero valid elements but NumPy returned a finite value
    (for nansum/nanprod the monoid identity 0/1, or any other finite value).
    """
    arr = as_supported_array(array)
    name, _ = resolve_function(function)
    normalize_axes(axis, arr.ndim)
    oracle = oracle_reduce(arr, name, axis=axis, keepdims=keepdims)
    if raw_result is None:
        raw_result = call_numpy_reduction(arr, name, axis=axis, keepdims=keepdims)
    raw_arr = np.asarray(raw_result)
    if raw_arr.shape != oracle.shape:
        raise ValueError(
            f"reduction shape {raw_arr.shape} does not match oracle shape {oracle.shape}"
        )
    slices: list[dict[str, Any]] = []
    silent_slices = 0
    identity_slices = 0
    all_nan_slices = 0
    for out_idx in iter_output_indices(oracle.shape):
        valid_count = int(oracle.valid_counts[out_idx])
        expected_missing = bool(oracle.expected_missing[out_idx])
        actual = _scalar_value(raw_arr[out_idx])
        actual_missing = bool(np.isnan(actual))
        actual_finite = bool(np.isfinite(actual))
        if expected_missing:
            all_nan_slices += 1
        silent_finite = bool(expected_missing and actual_finite)
        identity = bool(
            silent_finite
            and name in MISSING_IDENTITY
            and actual == MISSING_IDENTITY[name]
        )
        oracle_agrees = bool(
            (expected_missing and actual_missing)
            or ((not expected_missing) and actual_finite)
        )
        if silent_finite:
            silent_slices += 1
        if identity:
            identity_slices += 1
        slices.append(
            {
                "index": list(out_idx),
                "valid_count": valid_count,
                "expected": "missing" if expected_missing else "present",
                "expected_missing": expected_missing,
                "actual": actual,
                "actual_missing": actual_missing,
                "actual_finite": actual_finite,
                "oracle_agrees": oracle_agrees,
                "silent_finite": silent_finite,
                "identity": identity,
            }
        )
    return {
        "function": name,
        "shape": list(oracle.shape),
        "dtype": str(raw_arr.dtype),
        "all_nan_slices": all_nan_slices,
        "silent_slices": silent_slices,
        "identity_slices": identity_slices,
        "silent": bool(silent_slices > 0),
        "slices": slices,
        "oracle_agrees": bool(all(item["oracle_agrees"] for item in slices)),
        "oracle_slice_agreements": sum(1 for item in slices if item["oracle_agrees"]),
        "oracle_slice_checks": len(slices),
        "raw_shape": list(raw_arr.shape),
        "raw_dtype": str(raw_arr.dtype),
        "raw_values": [_encode_float(_scalar_value(raw_arr[idx])) for idx in iter_output_indices(oracle.shape)],
    }


def _encode_float(value: float) -> Any:
    if np.isnan(value):
        return "NaN"
    if np.isposinf(value):
        return "Infinity"
    if np.isneginf(value):
        return "-Infinity"
    if value == 0.0 and np.signbit(value):
        return "-0.0"
    return float(value)


def scan_array(
    array: Any,
    functions: list[str] | tuple[str, ...] | None = None,
    axes: list[Any] | None = None,
    keepdims_options: tuple[bool, ...] = (False, True),
) -> list[dict[str, Any]]:
    """Run real reductions and detector across functions/axes/keepdims."""
    arr = as_supported_array(array)
    function_names = list(functions) if functions is not None else list(SUPPORTED_FUNCTION_NAMES)
    if axes is None:
        axes = [None, *range(arr.ndim)]
    results: list[dict[str, Any]] = []
    for name in function_names:
        if name not in FUNCTIONS:
            resolve_function(name)  # raises UnsupportedReductionError with context
        for axis in axes:
            normalized = normalize_axes(axis, arr.ndim)
            for keepdims in keepdims_options:
                raw = call_numpy_reduction(arr, name, axis=axis, keepdims=keepdims)
                detection = detect_silent(
                    arr, name, axis=axis, keepdims=keepdims, raw_result=raw
                )
                encoded_axis: Any
                if axis is None:
                    encoded_axis = None
                elif isinstance(axis, (tuple, list)):
                    encoded_axis = list(normalized)
                else:
                    encoded_axis = normalized[0]
                results.append(
                    {
                        "function": name,
                        "axis": encoded_axis,
                        "keepdims": bool(keepdims),
                        **detection,
                    }
                )
    return results
