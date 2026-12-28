"""Unit tests for safe all-NaN-aware reductions and their rejection contract."""

from __future__ import annotations

import numpy as np
import pytest

from nanreduce import (
    InvalidAxisError,
    SafeResult,
    UnsupportedReductionError,
    safe_nanprod,
    safe_nansum,
    safe_reduce,
)
from nanreduce.detect import call_numpy_reduction


def test_safe_nansum_marks_all_nan_slices_missing():
    arr = np.asarray([[np.nan, np.nan], [1.0, np.nan], [-0.0, 0.0]])
    result = safe_nansum(arr, axis=1, with_counts=True)
    assert isinstance(result, SafeResult)
    assert np.isnan(result.values[0])
    assert result.values[1] == 1.0
    assert result.values[2] == 0.0
    assert result.valid_counts.tolist() == [0, 1, 2]


def test_safe_nanprod_marks_all_nan_slices_missing_not_one():
    arr = np.asarray(
        [[np.nan, np.nan, 2.0], [np.nan, np.nan, np.nan], [0.0, np.nan, 3.0]]
    )
    values = safe_nanprod(arr, axis=0)
    assert values[0] == 0.0
    assert np.isnan(values[1])
    assert values[1] != 1.0
    assert values[2] == 6.0
    values2, counts = safe_nanprod(arr, axis=0, with_counts=True)
    assert np.isnan(values2[1])
    assert counts.tolist() == [1, 0, 2]


def test_safe_reduce_preserves_finite_and_partial_results_all_functions():
    arr = np.asarray(
        [[[1.0, 2.0], [np.nan, np.nan]], [[-0.0, 0.0], [3.0, np.nan]]]
    )
    for function in ("nansum", "nanprod", "nanmean", "nanstd", "nanvar", "nanmin", "nanmax"):
        for axis in (None, 0, 1, 2, (0, 2)):
            for keepdims in (False, True):
                raw = call_numpy_reduction(arr, function, axis=axis, keepdims=keepdims)
                safe = safe_reduce(arr, function, axis=axis, keepdims=keepdims)
                raw_arr = np.asarray(raw)
                safe_arr = np.asarray(safe)
                assert safe_arr.shape == raw_arr.shape
                assert safe_arr.dtype == raw_arr.dtype
                valid = np.asarray(
                    np.sum(~np.isnan(arr), axis=axis, keepdims=keepdims, dtype=np.intp)
                )
                all_nan_mask = valid == 0
                if raw_arr.ndim == 0:
                    if bool(all_nan_mask.item()):
                        assert np.isnan(safe_arr)
                    else:
                        assert safe_arr.tobytes() == raw_arr.tobytes()
                else:
                    missing = safe_arr[all_nan_mask]
                    assert np.all(np.isnan(missing))
                    assert np.array_equal(
                        safe_arr[~all_nan_mask], raw_arr[~all_nan_mask]
                    )
                    assert np.array_equal(
                        np.signbit(safe_arr[~all_nan_mask]),
                        np.signbit(raw_arr[~all_nan_mask]),
                    )


def test_safe_reduce_preserves_dtypes_and_scalar_shape():
    for dtype in (np.float16, np.float32, np.float64):
        arr = np.asarray([np.nan, 2.0], dtype=dtype)
        with_counts = safe_nansum(arr, with_counts=True)
        assert isinstance(with_counts.values, np.floating)
        assert with_counts.values.dtype == np.dtype(dtype)
        assert np.asarray(with_counts.values).shape == ()
        assert with_counts.valid_counts.shape == ()
        assert int(with_counts.valid_counts) == 1
        arr_all_nan = np.asarray([np.nan, np.nan], dtype=dtype)
        result = safe_nansum(arr_all_nan)
        assert isinstance(result, np.floating)
        assert result.dtype == np.dtype(dtype)
        assert np.isnan(result)


def test_safe_reduce_preserves_negative_zero_signbit():
    arr = np.asarray([-0.0], dtype=np.float64)
    raw = np.nanprod(arr)
    safe = safe_nanprod(arr)
    assert bool(np.signbit(raw)) is True
    assert bool(np.signbit(safe)) is True
    assert safe.tobytes() == raw.tobytes()
    # A non-all-NaN -0.0 slice is not turned into missing.
    assert not np.isnan(safe)


def test_safe_reduce_supports_keepdims_and_axis_tuples():
    arr = np.asarray(
        [[np.nan, np.nan, 1.0], [np.nan, np.nan, 2.0]], dtype=np.float32
    )
    col_values, col_counts = safe_nansum(arr, axis=0, keepdims=True, with_counts=True)
    assert col_values.shape == (1, 3)
    assert col_counts.shape == (1, 3)
    assert np.isnan(col_values[0, 0]) and np.isnan(col_values[0, 1])
    assert col_values[0, 2] == 3.0
    assert col_counts.tolist() == [[0, 0, 2]]


def test_safe_reduce_shape_order_and_all_nan_with_counts_match():
    arr = np.arange(24, dtype=np.float64).reshape(2, 3, 4)
    arr[:, 0, :] = np.nan
    values, counts = safe_nanprod(arr, axis=0, with_counts=True)
    assert values.shape == (3, 4)
    assert counts.shape == (3, 4)
    assert np.all(np.isnan(values[0, :]))
    assert np.all(counts[0, :] == 0)
    assert np.all(counts[1:, :] == 2)
    assert not np.isnan(values[1:, :]).any()
    assert values.flags.c_contiguous


@pytest.mark.parametrize(
    "dtype",
    [
        np.complex64,
        np.complex128,
        np.int32,
        np.int64,
        np.bool_,
        np.longdouble,
        object,
        "U3",
    ],
)
def test_safe_reduce_rejects_unsupported_dtypes(dtype):
    if dtype is object:
        arr = np.asarray([1.0, None], dtype=object)
    elif dtype == "U3":
        arr = np.asarray(["a", "b"])
    elif dtype is np.bool_:
        arr = np.asarray([True, False], dtype=bool)
    elif dtype in (np.complex64, np.complex128):
        arr = np.asarray([1.0 + 2.0j], dtype=dtype)
    else:
        arr = np.asarray([1, 2], dtype=dtype)
    with pytest.raises(UnsupportedReductionError):
        safe_nansum(arr)


@pytest.mark.parametrize(
    "function",
    [np.sum, np.prod, np.nanmedian, np.nanquantile, np.mean, "median", None, lambda x: x],
)
def test_safe_reduce_rejects_unsupported_functions(function):
    with pytest.raises(UnsupportedReductionError):
        safe_reduce(np.asarray([1.0, np.nan]), function)


@pytest.mark.parametrize(
    "obj",
    [
        [[1.0, 2.0], [3.0]],
        {"a": 1.0},
        "not-an-array",
        (x for x in [1.0, 2.0]),
        1.0,
        ["a", "b"],
        {1.0, 2.0},
    ],
)
def test_safe_reduce_rejects_unsupported_objects(obj):
    with pytest.raises(UnsupportedReductionError):
        safe_nansum(obj)


@pytest.mark.parametrize(
    "axis",
    [2, -3, (0, 0), (), True, "0"],
)
def test_safe_reduce_rejects_invalid_axes(axis):
    arr = np.asarray([[1.0, np.nan], [2.0, 3.0]])
    with pytest.raises(InvalidAxisError):
        safe_nansum(arr, axis=axis)


def test_error_hierarchy_is_value_error():
    assert issubclass(UnsupportedReductionError, ValueError)
    assert issubclass(InvalidAxisError, ValueError)
    with pytest.raises(ValueError):
        safe_nansum(np.asarray([1, 2]))
