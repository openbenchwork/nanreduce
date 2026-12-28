"""Deterministic CLI for nanreduce scan and safe sum."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

from . import __version__
from .detect import scan_array
from .errors import NanReduceError
from .safe import safe_reduce
from .validation import normalize_axes, resolve_function


class CLIError(ValueError):
    """User-facing CLI/input error."""


def _convert_leaves(value: Any) -> Any:
    if isinstance(value, list):
        return [_convert_leaves(item) for item in value]
    if value is None:
        return float("nan")
    if isinstance(value, bool):
        raise CLIError("boolean values are unsupported in JSON arrays")
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        token = value.strip().lower()
        if token in ("nan", "none", "null", "missing"):
            return float("nan")
        if token in ("inf", "+inf", "infinity", "+infinity"):
            return float("inf")
        if token in ("-inf", "-infinity"):
            return float("-inf")
        raise CLIError(f"unsupported string value {value!r}")
    raise CLIError(f"unsupported JSON value {value!r}")


def _extract_raw_arrays(data: Any) -> list[Any]:
    if isinstance(data, dict):
        if "array" in data:
            return [data["array"]]
        if "arrays" in data and isinstance(data["arrays"], list):
            arrays = []
            for item in data["arrays"]:
                if isinstance(item, dict) and "array" in item:
                    arrays.append(item["array"])
                else:
                    arrays.append(item)
            return arrays
        raise CLIError("JSON object must contain 'array' or 'arrays'")
    if isinstance(data, list):
        return [data]
    raise CLIError("JSON input must be an array or an object with 'array'/'arrays'")


def load_json_arrays(source: str) -> list[np.ndarray]:
    try:
        text = sys.stdin.read() if source == "-" else Path(source).read_text(encoding="utf-8")
    except OSError as exc:
        raise CLIError(f"cannot read input: {exc}") from exc
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise CLIError(f"invalid JSON input: {exc}") from exc
    arrays: list[np.ndarray] = []
    for raw in _extract_raw_arrays(data):
        converted = _convert_leaves(raw)
        try:
            with np.errstate(all="ignore"):
                arr = np.asarray(converted, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise CLIError(f"input is not a rectangular numeric array: {exc}") from exc
        if arr.ndim < 1:
            raise CLIError("input arrays must be at least 1D")
        arrays.append(arr)
    if not arrays:
        raise CLIError("no input arrays")
    return arrays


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


def _encode_nested(value: Any) -> Any:
    arr = np.asarray(value)
    if arr.ndim == 0:
        return _encode_float(arr.item())
    return [_encode_nested(item) for item in arr]


def _encode_counts(value: Any) -> Any:
    arr = np.asarray(value)
    if arr.ndim == 0:
        return int(arr.item())
    return [_encode_counts(item) for item in arr]


def _parse_axis(raw: str | None) -> Any:
    if raw is None or raw.strip().lower() in ("none", "all", ""):
        return None
    parts = [part.strip() for part in raw.split(",") if part.strip()]
    try:
        axes = tuple(int(part, 10) for part in parts)
    except ValueError as exc:
        raise CLIError(f"invalid axis {raw!r}") from exc
    if not axes:
        raise CLIError("empty axis")
    if len(axes) == 1:
        return axes[0]
    return axes


def _scan_report(arrays: list[np.ndarray]) -> dict[str, Any]:
    array_reports: list[dict[str, Any]] = []
    total_cases = 0
    total_silent_cases = 0
    total_affected = 0
    total_identity = 0
    for index, arr in enumerate(arrays):
        raw_results = scan_array(arr)
        cases: list[dict[str, Any]] = []
        silent_cases = 0
        affected_slices = 0
        identity_values = 0
        for result in raw_results:
            total_cases += 1
            affected = int(result["all_nan_slices"])
            silent_slices = int(result["silent_slices"])
            identities = int(result["identity_slices"])
            affected_slices += affected
            identity_values += identities
            if result["silent"]:
                silent_cases += 1
                total_silent_cases += 1
            total_affected += affected
            total_identity += identities
            silent_detail = [
                {
                    "index": item["index"],
                    "valid_count": item["valid_count"],
                    "expected": item["expected"],
                    "actual": _encode_float(item["actual"]),
                    "identity": bool(item["identity"]),
                }
                for item in result["slices"]
                if item["silent_finite"]
            ]
            cases.append(
                {
                    "function": result["function"],
                    "axis": result["axis"],
                    "keepdims": result["keepdims"],
                    "all_nan_slices": affected,
                    "silent": bool(result["silent"]),
                    "silent_slices": silent_slices,
                    "identity_slices": identities,
                    "silent_slice_details": silent_detail,
                }
            )
        array_reports.append(
            {
                "index": index,
                "shape": list(arr.shape),
                "dtype": str(arr.dtype),
                "cases": cases,
                "totals": {
                    "cases": len(cases),
                    "silent_cases": silent_cases,
                    "affected_slices": affected_slices,
                    "identity_values": identity_values,
                },
            }
        )
    return {
        "format": "nanreduce-scan-v1",
        "tool": {"name": "nanreduce", "version": __version__, "numpy": np.__version__},
        "arrays": array_reports,
        "totals": {
            "arrays": len(arrays),
            "cases": total_cases,
            "silent_cases": total_silent_cases,
            "affected_slices": total_affected,
            "identity_values": total_identity,
        },
    }


def _sum_report(
    arr: np.ndarray,
    function: str,
    axis: Any,
    keepdims: bool,
) -> dict[str, Any]:
    name, _ = resolve_function(function)
    axes = normalize_axes(axis, arr.ndim)
    result = safe_reduce(
        arr, name, axis=axis, keepdims=keepdims, with_counts=True
    )
    values = result.values
    valid_counts = np.asarray(result.valid_counts)
    encoded_axis: Any
    if axis is None:
        encoded_axis = None
    elif isinstance(axis, (tuple, list)):
        encoded_axis = list(axes)
    else:
        encoded_axis = axes[0]
    return {
        "format": "nanreduce-sum-v1",
        "tool": {"name": "nanreduce", "version": __version__, "numpy": np.__version__},
        "function": name,
        "input_shape": list(arr.shape),
        "input_dtype": str(arr.dtype),
        "axis": encoded_axis,
        "keepdims": bool(keepdims),
        "shape": list(np.asarray(values).shape),
        "dtype": str(np.asarray(values).dtype),
        "values": _encode_nested(values),
        "valid_counts": _encode_counts(valid_counts),
        "all_nan_slices": int(np.sum(valid_counts == 0)),
    }


def _render(report: dict[str, Any], fmt: str) -> str:
    if fmt == "json":
        return json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    if fmt == "markdown":
        if report["format"] == "nanreduce-scan-v1":
            lines = [
                "# nanreduce scan",
                "",
                f"Arrays: {report['totals']['arrays']}; cases: {report['totals']['cases']}; "
                f"silent cases: {report['totals']['silent_cases']}; "
                f"affected slices: {report['totals']['affected_slices']}; "
                f"identity values: {report['totals']['identity_values']}",
                "",
                "| Array | Shape | Function | Axis | keepdims | All-NaN slices | Silent | Identity |",
                "|---:|---|---|---|---|---:|---|---:|",
            ]
            for array in report["arrays"]:
                for case in array["cases"]:
                    if not case["silent"] and case["all_nan_slices"] == 0:
                        continue
                    lines.append(
                        f"| {array['index']} | {tuple(array['shape'])} | `{case['function']}` | "
                        f"{case['axis']} | {case['keepdims']} | {case['all_nan_slices']} | "
                        f"{'yes' if case['silent'] else 'no'} | {case['identity_slices']} |"
                    )
            lines.append("")
            return "\n".join(lines)
        lines = [
            "# nanreduce sum",
            "",
            f"Function: `{report['function']}`; axis: {report['axis']}; "
            f"keepdims: {report['keepdims']}; shape: {report['shape']}",
            "",
            f"values: `{json.dumps(report['values'], ensure_ascii=False)}`",
            f"valid_counts: `{json.dumps(report['valid_counts'], ensure_ascii=False)}`",
            "",
        ]
        return "\n".join(lines)
    raise CLIError(f"unsupported format {fmt!r}")


def _write_output(text: str, output: str | None) -> None:
    if output:
        Path(output).write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="nanreduce",
        description="Detect silent all-NaN NumPy reductions and run safe nan-aware reductions.",
    )
    parser.add_argument("--version", action="version", version=f"nanreduce {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    scan = subparsers.add_parser("scan", help="scan JSON array(s) for silent all-NaN reductions")
    scan.add_argument("input", help="JSON file path or '-' for stdin")
    scan.add_argument("--format", choices=("json", "markdown"), default="json")
    scan.add_argument("--output", help="write deterministic report to file")

    total = subparsers.add_parser("sum", help="safe nansum/nanprod over a JSON array")
    total.add_argument("input", help="JSON file path or '-' for stdin")
    total.add_argument("--function", "--op", dest="function", choices=("nansum", "nanprod"), default="nansum")
    total.add_argument("--axis", default=None, help="axis index, comma-separated axes, or 'none'")
    total.add_argument("--keepdims", action="store_true")
    total.add_argument("--format", choices=("json", "markdown", "text"), default="json")
    total.add_argument("--output", help="write deterministic report to file")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        arrays = load_json_arrays(args.input)
        if args.command == "scan":
            report = _scan_report(arrays)
            text = _render(report, args.format)
            _write_output(text, args.output)
            return 1 if report["totals"]["silent_cases"] > 0 else 0
        if args.command == "sum":
            if len(arrays) != 1:
                raise CLIError("sum accepts a single array")
            axis = _parse_axis(args.axis)
            report = _sum_report(arrays[0], args.function, axis, args.keepdims)
            fmt = "markdown" if args.format == "text" else args.format
            text = _render(report, fmt)
            _write_output(text, args.output)
            return 0
        raise CLIError(f"unknown command {args.command!r}")
    except NanReduceError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except CLIError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
