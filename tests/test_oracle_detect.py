"""Unit tests for the independent oracle, detector and scan_array."""

from __future__ import annotations

import numpy as np

from nanreduce import detect_silent, oracle_reduce, scan_array


def test_oracle_counts_valid_and_missing_slices_independently():
    arr = np.asarray(
        [[np.nan, np.nan, 1.0], [np.nan, 2.0, 3.0], [np.nan, np.nan, np.nan]]
    )
    axis0 = oracle_reduce(arr, "nansum", axis=0)
    assert axis0.valid_counts.tolist() == [0, 1, 2]
    assert axis0.expected_missing.tolist() == [True, False, False]
    axis1 = oracle_reduce(arr, "nanmean", axis=1)
    assert axis1.valid_counts.tolist() == [1, 2, 0]
    assert axis1.expected_missing.tolist() == [False, False, True]
    none = oracle_reduce(arr, "nanprod", axis=None)
    assert int(none.valid_counts) == 3
    assert bool(none.expected_missing) is False


def test_oracle_axis_tuple_keepdims_and_negative_axis():
    arr = np.arange(24, dtype=np.float64).reshape(2, 3, 4)
    arr[0, :, :] = np.nan
    tuple_result = oracle_reduce(arr, "nansum", axis=(0, 2), keepdims=True)
    assert tuple_result.shape == (1, 3, 1)
    assert tuple_result.valid_counts.shape == (1, 3, 1)
    assert tuple_result.expected_missing.tolist() == [[[False], [False], [False]]]
    negative = oracle_reduce(arr, "nansum", axis=-1)
    assert negative.valid_counts.shape == (2, 3)
    assert negative.expected_missing[0].all()
    assert not negative.expected_missing[1].any()


def test_oracle_handles_dtypes_and_negative_zero():
    for dtype in (np.float16, np.float32, np.float64):
        arr = np.asarray([-0.0, np.nan, 2.0], dtype=dtype)
        result = oracle_reduce(arr, "nansum")
        assert int(result.valid_counts) == 2
        assert bool(result.expected_missing) is False
        assert result.expected_values.dtype == np.float64


def test_detector_reproduces_all_nan_identity_for_nansum_nanprod():
    arr = np.asarray([[np.nan, np.nan], [np.nan, np.nan], [1.0, np.nan]])
    for function in ("nansum", "nanprod"):
        for axis in (0, 1):
            for keepdims in (False, True):
                result = detect_silent(arr, function, axis=axis, keepdims=keepdims)
                assert result["silent"] is True
                assert result["silent_slices"] >= 1
                assert result["identity_slices"] >= 1
                assert result["all_nan_slices"] >= 1
                assert any(item["identity"] for item in result["slices"])
        all_nan = np.asarray([np.nan, np.nan])
        scalar_result = detect_silent(all_nan, function, axis=None, keepdims=False)
        assert scalar_result["silent"] is True
        assert scalar_result["identity_slices"] == 1


def test_detector_does_not_flag_nanmean_std_var_minmax_when_nan():
    arr = np.asarray([[np.nan, np.nan], [1.0, np.nan]])
    for function in ("nanmean", "nanstd", "nanvar", "nanmin", "nanmax"):
        result = detect_silent(arr, function, axis=1)
        assert result["all_nan_slices"] == 1
        assert result["silent"] is False
        assert result["silent_slices"] == 0


def test_detector_has_no_false_positives_on_finite_and_partial_controls():
    controls = [
        np.asarray([1.0, 2.0, 3.0]),
        np.asarray([np.nan, 2.0, np.nan]),
        np.asarray([[1.0, np.nan], [2.0, 3.0]]),
        np.full((2, 3), -0.0),
    ]
    for arr in controls:
        for function in ("nansum", "nanprod", "nanmean", "nanstd", "nanvar", "nanmin", "nanmax"):
            for axis in [None, *range(arr.ndim)]:
                result = detect_silent(arr, function, axis=axis)
                assert result["all_nan_slices"] == 0
                assert result["silent"] is False


def test_detector_can_flag_any_finite_all_nan_output_independent_of_identity():
    arr = np.asarray([np.nan, np.nan])
    fake = np.asarray(7.0)
    result = detect_silent(arr, "nanmean", raw_result=fake)
    assert result["silent"] is True
    assert result["silent_slices"] == 1
    assert result["identity_slices"] == 0


def test_detector_and_oracle_agree_on_negative_zero_slices():
    arr = np.asarray([[-0.0, -0.0], [np.nan, np.nan]])
    result = detect_silent(arr, "nanprod", axis=1)
    assert result["all_nan_slices"] == 1
    assert result["silent"] is True
    assert result["slices"][0]["valid_count"] == 2
    assert result["slices"][0]["actual_finite"] is True
    assert result["slices"][0]["expected"] == "present"


def test_scan_array_reports_deterministic_case_grid():
    arr = np.asarray([[np.nan, np.nan], [1.0, np.nan]])
    first = scan_array(arr, functions=("nansum", "nanprod"), axes=(None, 0, 1))
    second = scan_array(arr, functions=("nansum", "nanprod"), axes=(None, 0, 1))
    assert first == second
    assert len(first) == 2 * 3 * 2
    assert all(item["function"] in ("nansum", "nanprod") for item in first)
    assert sum(1 for item in first if item["silent"]) >= 4
