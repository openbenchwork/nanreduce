"""Deterministic evidence corpus and real NumPy reduction suite."""

from __future__ import annotations

from typing import Any

import numpy as np

from . import __version__
from .detect import call_numpy_reduction, detect_silent
from .errors import UnsupportedReductionError
from .oracle import oracle_reduce
from .report import analyse_evidence
from .safe import safe_reduce
from .validation import (
    SUPPORTED_FUNCTION_NAMES,
    as_supported_array,
    normalize_axes,
)


def _encode_float(value: Any) -> Any:
    number = float(value)
    if np.isnan(number):
        return "NaN"
    if np.isposinf(number):
        return "Infinity"
    if np.isneginf(number):
        return "-Infinity"
    if number == 0.0 and np.signbit(number):
        return "-0.0"
    return number


def _encode_values(array: Any) -> list[Any]:
    arr = np.asarray(array)
    flat = arr.reshape(-1)
    return [_encode_float(item) for item in flat]


def _encode_axis(axis: Any, axes: tuple[int, ...]) -> Any:
    if axis is None:
        return None
    if isinstance(axis, (int, np.integer)):
        return axes[0]
    return list(axes)


def _base(shape: tuple[int, ...], dtype: Any = np.float64, offset: int = 0) -> np.ndarray:
    size = int(np.prod(shape))
    values = np.asarray(
        [(((i * 7 + offset) % 19) - 9) / 2.0 for i in range(size)], dtype=dtype
    )
    return values.reshape(shape)


def _make_2d(
    rows: int,
    cols: int,
    nan_rows: tuple[int, ...],
    nan_cols: tuple[int, ...],
    dtype: Any = np.float64,
    offset: int = 0,
) -> np.ndarray:
    arr = _base((rows, cols), dtype=dtype, offset=offset)
    for row in nan_rows:
        arr[row, :] = np.nan
    for col in nan_cols:
        arr[:, col] = np.nan
    return arr


def _make_partial_2d(rows: int, cols: int, dtype: Any = np.float64) -> np.ndarray:
    arr = _base((rows, cols), dtype=dtype)
    for i in range(rows):
        arr[i, i % cols] = np.nan
        arr[i, (i + 1) % cols] = np.nan
    arr[rows - 1, cols - 1] = 0.5  # ensure last row/col has a finite value
    return arr


def _make_3d_mixed(
    shape: tuple[int, int, int],
    axis0_cells: tuple[tuple[int, int], ...],
    axis1_cells: tuple[tuple[int, int], ...],
    axis2_cells: tuple[tuple[int, int], ...],
    dtype: Any = np.float64,
) -> np.ndarray:
    arr = _base(shape, dtype=dtype)
    for j, k in axis0_cells:
        if j < shape[1] and k < shape[2]:
            arr[:, j, k] = np.nan
    for i, k in axis1_cells:
        if i < shape[0] and k < shape[2]:
            arr[i, :, k] = np.nan
    for i, j in axis2_cells:
        if i < shape[0] and j < shape[1]:
            arr[i, j, :] = np.nan
    arr[0, 0, 0] = -0.0 if not np.isnan(arr[0, 0, 0]) else arr[0, 0, 0]
    return arr


def _make_partial_3d(shape: tuple[int, int, int], dtype: Any = np.float64) -> np.ndarray:
    arr = _base(shape, dtype=dtype)
    a, b, c = shape
    for i in range(a):
        for j in range(b):
            arr[i, j, (i + j) % c] = np.nan
    arr[a - 1, b - 1, c - 1] = 0.25
    return arr


def build_corpus() -> list[dict[str, Any]]:
    """Return deterministic 1D/2D/3D arrays with NaN/-0.0/all-finite patterns."""
    all_nan_1d_f64 = np.asarray([np.nan, np.nan, np.nan], dtype=np.float64)
    all_nan_1d_f32 = np.asarray([np.nan, np.nan], dtype=np.float32)
    all_nan_1d_f16 = np.asarray([np.nan, np.nan], dtype=np.float16)
    partial_1d = np.asarray([np.nan, 4.0, np.nan], dtype=np.float64)
    finite_1d = np.asarray([1.5, -2.0, 0.0], dtype=np.float64)
    neg_zero_1d = np.asarray([-0.0, -0.0], dtype=np.float64)

    all_nan_2d = np.full((3, 4), np.nan, dtype=np.float64)
    mixed_2d_f64 = _make_2d(5, 6, (0, 2), (1, 4), dtype=np.float64)
    mixed_2d_f32 = _make_2d(4, 5, (1,), (0, 3), dtype=np.float32, offset=3)
    finite_2d_f32 = _base((3, 4), dtype=np.float32, offset=2)
    partial_2d = _make_partial_2d(4, 5, dtype=np.float64)
    neg_zero_2d = np.full((3, 3), -0.0, dtype=np.float64)
    neg_zero_2d[0, 1] = 1.0
    neg_zero_2d[2, 2] = np.nan  # still no all-NaN row/column

    all_nan_3d = np.full((2, 3, 2), np.nan, dtype=np.float64)
    mixed_3d_f64 = _make_3d_mixed(
        (4, 5, 6),
        ((1, 2), (3, 4), (0, 5)),
        ((0, 0), (2, 3), (3, 5)),
        ((0, 3), (1, 1), (2, 4)),
        dtype=np.float64,
    )
    mixed_3d_f32 = _make_3d_mixed(
        (3, 4, 5),
        ((1, 2), (2, 4)),
        ((0, 0), (2, 3)),
        ((0, 3), (1, 1)),
        dtype=np.float32,
    )
    finite_3d_f64 = _base((2, 3, 4), dtype=np.float64, offset=5)
    partial_3d = _make_partial_3d((3, 4, 5), dtype=np.float64)
    neg_zero_3d = np.full((2, 2, 3), -0.0, dtype=np.float64)
    neg_zero_3d[0, 1, 2] = 2.0
    neg_zero_3d[1, 0, 0] = np.nan

    return [
        {
            "id": "1d_all_nan_f64",
            "role": "all_nan",
            "description": "1D all-NaN float64 slice",
            "array": all_nan_1d_f64,
        },
        {
            "id": "1d_all_nan_f32",
            "role": "all_nan",
            "description": "1D all-NaN float32 slice",
            "array": all_nan_1d_f32,
        },
        {
            "id": "1d_all_nan_f16",
            "role": "all_nan",
            "description": "1D all-NaN float16 slice",
            "array": all_nan_1d_f16,
        },
        {
            "id": "1d_partial_nan_f64",
            "role": "partial_nan",
            "description": "1D partial-NaN slice with finite elements",
            "array": partial_1d,
        },
        {
            "id": "1d_all_finite_f64",
            "role": "all_finite",
            "description": "1D all-finite slice with positive/negative/zero values",
            "array": finite_1d,
        },
        {
            "id": "1d_neg_zero_f64",
            "role": "neg_zero",
            "description": "1D negative-zero slice",
            "array": neg_zero_1d,
        },
        {
            "id": "2d_all_nan_f64",
            "role": "all_nan",
            "description": "2D all-NaN array",
            "array": all_nan_2d,
        },
        {
            "id": "2d_mixed_nan_f64",
            "role": "mixed_nan",
            "description": "2D array with two all-NaN rows and two all-NaN columns",
            "array": mixed_2d_f64,
        },
        {
            "id": "2d_mixed_nan_f32",
            "role": "mixed_nan",
            "description": "2D float32 array with all-NaN row and columns",
            "array": mixed_2d_f32,
        },
        {
            "id": "2d_all_finite_f32",
            "role": "all_finite",
            "description": "2D all-finite float32 array",
            "array": finite_2d_f32,
        },
        {
            "id": "2d_partial_nan_f64",
            "role": "partial_nan",
            "description": "2D partial-NaN array with no all-NaN row or column",
            "array": partial_2d,
        },
        {
            "id": "2d_neg_zero_f64",
            "role": "neg_zero",
            "description": "2D negative-zero array with finite and partial-NaN cells",
            "array": neg_zero_2d,
        },
        {
            "id": "3d_all_nan_f64",
            "role": "all_nan",
            "description": "3D all-NaN array",
            "array": all_nan_3d,
        },
        {
            "id": "3d_mixed_nan_f64",
            "role": "mixed_nan",
            "description": "3D array with all-NaN lines along each axis plus -0.0 cell",
            "array": mixed_3d_f64,
        },
        {
            "id": "3d_mixed_nan_f32",
            "role": "mixed_nan",
            "description": "3D float32 array with all-NaN lines along each axis",
            "array": mixed_3d_f32,
        },
        {
            "id": "3d_all_finite_f64",
            "role": "all_finite",
            "description": "3D all-finite float64 array",
            "array": finite_3d_f64,
        },
        {
            "id": "3d_partial_nan_f64",
            "role": "partial_nan",
            "description": "3D partial-NaN array with no all-NaN line",
            "array": partial_3d,
        },
        {
            "id": "3d_neg_zero_f64",
            "role": "neg_zero",
            "description": "3D negative-zero array with finite/NaN cells and no all-NaN line",
            "array": neg_zero_3d,
        },
    ]


def axes_for_array(arr: np.ndarray) -> list[Any]:
    if arr.ndim == 1:
        return [None, 0]
    if arr.ndim == 2:
        return [None, 0, 1, (0, 1)]
    return [None, 0, 1, 2, (0, 2)]


def _same_encoded_value(left: Any, right: Any) -> bool:
    if isinstance(left, str) or isinstance(right, str):
        return left == right
    return float(left) == float(right) and (
        not (float(left) == 0.0 and np.signbit(float(left)) != np.signbit(float(right)))
    )


def _repair_details(
    arr: np.ndarray,
    function: str,
    axis: Any,
    keepdims: bool,
    raw_result: Any,
    oracle: Any,
) -> dict[str, Any]:
    result = safe_reduce(
        arr, function, axis=axis, keepdims=keepdims, with_counts=True
    )
    values = result.values
    valid_counts = result.valid_counts
    raw_arr = np.asarray(raw_result)
    values_arr = np.asarray(values)
    actual_encoded = _encode_values(raw_arr)
    repair_encoded = _encode_values(values_arr)
    valid_counts_list = [int(item) for item in np.asarray(valid_counts).reshape(-1)]
    nonmissing_changed = 0
    all_nan_marked_missing = 0
    for index, (raw_value, repair_value) in enumerate(
        zip(actual_encoded, repair_encoded)
    ):
        # Determine whether this output slice is all-NaN from the oracle row.
        flat_index = np.unravel_index(index, oracle.shape) if oracle.shape else ()
        expected_missing = bool(oracle.expected_missing[flat_index])
        if expected_missing:
            if repair_value == "NaN":
                all_nan_marked_missing += 1
        elif not _same_encoded_value(raw_value, repair_value):
            nonmissing_changed += 1
    shape_preserved = values_arr.shape == raw_arr.shape
    dtype_preserved = values_arr.dtype == raw_arr.dtype
    valid_counts_ok = bool(
        np.array_equal(
            np.asarray(valid_counts),
            oracle.valid_counts,
        )
    )
    exact = (
        shape_preserved
        and dtype_preserved
        and valid_counts_ok
        and nonmissing_changed == 0
        and all_nan_marked_missing == int(oracle.expected_missing.sum())
    )
    return {
        "shape": list(values_arr.shape),
        "dtype": str(values_arr.dtype),
        "values": repair_encoded,
        "valid_counts": valid_counts_list,
        "exact": bool(exact),
        "nonmissing_changed": nonmissing_changed,
        "all_nan_marked_missing": all_nan_marked_missing,
        "shape_preserved": bool(shape_preserved),
        "dtype_preserved": bool(dtype_preserved),
        "valid_counts_match_oracle": bool(valid_counts_ok),
    }


def _unsupported_attempts() -> list[dict[str, Any]]:
    attempts: list[dict[str, Any]] = []
    unsupported_arrays = [
        (
            "complex64",
            np.asarray([1.0 + 2.0j, complex(np.nan, 0.0)], dtype=np.complex64),
        ),
        (
            "complex128",
            np.asarray([1.0 + 2.0j, complex(np.nan, 0.0)], dtype=np.complex128),
        ),
        ("int32", np.asarray([1, 2], dtype=np.int32)),
        ("int64", np.asarray([1, 2], dtype=np.int64)),
        ("bool", np.asarray([True, False], dtype=bool)),
        ("longdouble", np.asarray([1.0, np.nan], dtype=np.longdouble)),
        ("object", np.asarray([1.0, None], dtype=object)),
        ("unicode", np.asarray(["a", "b"])),
    ]
    for dtype_name, array in unsupported_arrays:
        for function in SUPPORTED_FUNCTION_NAMES:
            attempts.append(
                {
                    "id": f"unsupported_dtype_{dtype_name}_{function}",
                    "kind": "dtype",
                    "description": f"dtype {dtype_name} passed to {function}",
                    "array": array,
                    "function": function,
                }
            )
    float_arr = np.asarray([[1.0, np.nan], [2.0, 3.0]], dtype=np.float64)
    for label, function in [
        ("np_sum", np.sum),
        ("np_prod", np.prod),
        ("np_nanmedian", np.nanmedian),
        ("np_nanquantile", np.nanquantile),
        ("np_mean", np.mean),
        ("string_median", "median"),
        ("none_function", None),
        ("lambda_nansum", lambda value: np.nansum(value)),
    ]:
        attempts.append(
            {
                "id": f"unsupported_function_{label}",
                "kind": "function",
                "description": f"unsupported reduction function {label}",
                "array": float_arr,
                "function": function,
            }
        )
    unsupported_objects = [
        ("ragged_list", [[1.0, 2.0], [3.0]]),
        ("dict_object", {"a": 1.0}),
        ("string_object", "not-an-array"),
        ("generator_object", (x for x in [1.0, 2.0])),
        ("scalar_0d", 1.0),
        ("string_list", ["a", "b"]),
        ("set_object", {1.0, 2.0}),
    ]
    for label, obj in unsupported_objects:
        attempts.append(
            {
                "id": f"unsupported_object_{label}",
                "kind": "object",
                "description": f"unsupported object input {label}",
                "array": obj,
                "function": "nansum",
            }
        )
    return attempts


def _run_abstain_attempts() -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for attempt in _unsupported_attempts():
        row = {
            "id": attempt["id"],
            "kind": attempt["kind"],
            "description": attempt["description"],
            "rejected": False,
            "error": None,
        }
        try:
            safe_reduce(attempt["array"], attempt["function"])
        except UnsupportedReductionError as exc:
            row["rejected"] = True
            row["error"] = type(exc).__name__
        except Exception as exc:  # unexpected non-rejection; record honestly
            row["rejected"] = False
            row["error"] = type(exc).__name__
        else:
            row["rejected"] = False
            row["error"] = None
        results.append(row)
    return results


def build_evidence_report() -> dict[str, Any]:
    """Run real NumPy reductions, oracle, detector, safe repair and abstain checks."""
    corpus = build_corpus()
    arrays_info = []
    cases = []
    case_counter = 0
    for item in corpus:
        arr = as_supported_array(item["array"])
        arr = arr.copy()
        arrays_info.append(
            {
                "id": item["id"],
                "role": item["role"],
                "description": item["description"],
                "shape": list(arr.shape),
                "dtype": str(arr.dtype),
            }
        )
        axes = axes_for_array(arr)
        for function in SUPPORTED_FUNCTION_NAMES:
            for axis in axes:
                normalized = normalize_axes(axis, arr.ndim)
                for keepdims in (False, True):
                    case_counter += 1
                    case_id = f"case_{case_counter:04d}"
                    row: dict[str, Any] = {
                        "id": case_id,
                        "array": item["id"],
                        "array_role": item["role"],
                        "shape": list(arr.shape),
                        "dtype": str(arr.dtype),
                        "function": function,
                        "axis": _encode_axis(axis, normalized),
                        "keepdims": bool(keepdims),
                        "error": None,
                    }
                    try:
                        raw = call_numpy_reduction(
                            arr, function, axis=axis, keepdims=keepdims
                        )
                        oracle = oracle_reduce(
                            arr, function, axis=axis, keepdims=keepdims
                        )
                        detection = detect_silent(
                            arr,
                            function,
                            axis=axis,
                            keepdims=keepdims,
                            raw_result=raw,
                        )
                        repair = _repair_details(
                            arr,
                            function,
                            axis=axis,
                            keepdims=keepdims,
                            raw_result=raw,
                            oracle=oracle,
                        )
                        raw_arr = np.asarray(raw)
                        row.update(
                            {
                                "actual": {
                                    "shape": list(raw_arr.shape),
                                    "dtype": str(raw_arr.dtype),
                                    "is_scalar": bool(np.ndim(raw) == 0),
                                    "values": _encode_values(raw_arr),
                                },
                                "oracle": {
                                    "shape": list(oracle.shape),
                                    "valid_counts": [
                                        int(item)
                                        for item in oracle.valid_counts.reshape(-1)
                                    ],
                                    "expected_missing": [
                                        bool(item)
                                        for item in oracle.expected_missing.reshape(-1)
                                    ],
                                    "expected_values": _encode_values(
                                        oracle.expected_values
                                    ),
                                },
                                "detector": {
                                    "silent": detection["silent"],
                                    "silent_slices": detection["silent_slices"],
                                    "identity_slices": detection["identity_slices"],
                                    "all_nan_slices": detection["all_nan_slices"],
                                },
                                "slices": [
                                    {
                                        "index": item_slice["index"],
                                        "valid_count": item_slice["valid_count"],
                                        "expected": item_slice["expected"],
                                        "actual": _encode_float(
                                            item_slice["actual"]
                                        ),
                                        "actual_missing": item_slice["actual_missing"],
                                        "actual_finite": item_slice["actual_finite"],
                                        "oracle_agrees": item_slice["oracle_agrees"],
                                        "silent_finite": item_slice["silent_finite"],
                                        "identity": item_slice["identity"],
                                    }
                                    for item_slice in detection["slices"]
                                ],
                                "repair": repair,
                            }
                        )
                    except Exception as exc:  # record errors fail-closed, never hide
                        row["error"] = f"{type(exc).__name__}: {exc}"
                    cases.append(row)

    report: dict[str, Any] = {
        "format": "nanreduce-evidence-v1",
        "tool": {
            "name": "nanreduce",
            "version": __version__,
            "numpy": np.__version__,
        },
        "corpus": {"arrays": arrays_info},
        "cases": cases,
        "abstain": _run_abstain_attempts(),
    }
    report["analysis"] = analyse_evidence(report)
    return report


def summary_markdown(report: dict[str, Any]) -> str:
    """Render deterministic human-readable summary from evidence report rows."""
    analysis = analyse_evidence(report)
    lines = [
        "# nanreduce evidence summary",
        "",
        f"Pinned NumPy: `{report['tool']['numpy']}`; corpus arrays: {len(report['corpus']['arrays'])}; "
        f"reduction cases: {len(report['cases'])}.",
        "",
        "## Gate metrics (recomputed from evidence rows)",
        "",
        "| Metric | Value |",
        "|---|---:|",
    ]
    for section in ("reductions", "oracle", "findings", "detector", "controls", "repair", "abstain"):
        for key, value in analysis[section].items():
            lines.append(f"| `{section}.{key}` | {value} |")
    lines.append("")
    lines.append("## Corpus")
    lines.append("")
    lines.append("| Array | Role | Shape | Dtype | Description |")
    lines.append("|---|---|---|---|---|")
    for array in report["corpus"]["arrays"]:
        lines.append(
            f"| `{array['id']}` | {array['role']} | {array['shape']} | "
            f"`{array['dtype']}` | {array['description']} |"
        )
    lines.append("")
    lines.append("## Unsupported / abstain cases")
    lines.append("")
    lines.append(f"Total: {analysis['abstain']['total']}; rejected: {analysis['abstain']['rejected']}; "
                 f"incorrectly accepted: {analysis['abstain']['incorrectly_accepted']}.")
    lines.append("")
    lines.append(
        "All values above are deterministic functions of the checked-in rows in "
        "`reports/evidence.json`; regenerate with `python experiments/run_experiments.py`."
    )
    lines.append("")
    return "\n".join(lines)
