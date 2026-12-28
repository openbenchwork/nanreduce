"""Analysis of checked-in evidence rows for reports and the gate."""

from __future__ import annotations

from typing import Any

from .validation import MISSING_IDENTITY

NONFINITE_TOKENS = ("NaN", "Infinity", "-Infinity")


def is_encoded_nan(value: Any) -> bool:
    return value == "NaN"


def is_encoded_finite(value: Any) -> bool:
    return value not in NONFINITE_TOKENS


def decode_number(value: Any) -> float:
    if isinstance(value, str):
        if value == "NaN":
            return float("nan")
        if value == "Infinity":
            return float("inf")
        if value == "-Infinity":
            return float("-inf")
        return float(value)
    return float(value)


def analyse_evidence(report: dict[str, Any]) -> dict[str, Any]:
    """Recompute every gate metric from the detailed evidence rows."""
    cases = list(report.get("cases", []))
    reductions_executed = len(cases)
    reductions_errors = 0
    oracle_agreements = 0
    silent_cases = 0
    silent_cases_detected = 0
    affected_slices = 0
    identity_values = 0
    controls_total = 0
    controls_false_positives = 0
    repair_exact = 0
    nonmissing_changed = 0
    all_nan_marked_missing = 0
    shape_changed = 0
    dtype_changed = 0

    for case in cases:
        if case.get("error") is not None:
            reductions_errors += 1
            continue
        actual = case.get("actual") or {}
        oracle = case.get("oracle") or {}
        detector = case.get("detector") or {}
        actual_values = list(actual.get("values", []))
        expected_missing = [bool(value) for value in oracle.get("expected_missing", [])]
        valid_counts = [int(value) for value in oracle.get("valid_counts", [])]
        function = case.get("function")
        role = case.get("array_role")
        if len(actual_values) != len(expected_missing) or len(valid_counts) != len(
            expected_missing
        ):
            # Malformed row counts as an execution error / oracle disagreement.
            reductions_errors += 1
            continue

        row_agrees = True
        row_has_identity = False
        for index, missing in enumerate(expected_missing):
            value = actual_values[index]
            actual_missing = is_encoded_nan(value)
            actual_finite = is_encoded_finite(value)
            agrees = (missing and actual_missing) or ((not missing) and actual_finite)
            if not agrees:
                row_agrees = False
            if missing:
                affected_slices += 1
                if actual_finite:
                    if function in MISSING_IDENTITY:
                        if decode_number(value) == MISSING_IDENTITY[function]:
                            identity_values += 1
                            row_has_identity = True
        if row_agrees:
            oracle_agreements += 1
        if row_has_identity:
            silent_cases += 1
            if detector.get("silent") is True:
                silent_cases_detected += 1
        if role in ("all_finite", "partial_nan", "neg_zero") and not any(expected_missing):
            controls_total += 1
            if detector.get("silent") is True:
                controls_false_positives += 1

        repair = case.get("repair")
        if not isinstance(repair, dict):
            continue
        repair_values = list(repair.get("values", []))
        repair_valid_counts = [int(value) for value in repair.get("valid_counts", [])]
        row_shape_ok = repair.get("shape") == actual.get("shape")
        row_dtype_ok = repair.get("dtype") == actual.get("dtype")
        if not row_shape_ok:
            shape_changed += 1
        if not row_dtype_ok:
            dtype_changed += 1
        if len(repair_values) != len(expected_missing):
            shape_changed += 1
            continue
        row_nonmissing_changed = 0
        row_all_nan_marked = 0
        row_all_nan_ok = True
        for index, missing in enumerate(expected_missing):
            repaired = repair_values[index]
            if missing:
                if is_encoded_nan(repaired):
                    row_all_nan_marked += 1
                else:
                    row_all_nan_ok = False
            else:
                if repaired != actual_values[index]:
                    row_nonmissing_changed += 1
        nonmissing_changed += row_nonmissing_changed
        all_nan_marked_missing += row_all_nan_marked
        valid_counts_ok = repair_valid_counts == valid_counts
        exact = (
            row_shape_ok
            and row_dtype_ok
            and valid_counts_ok
            and row_nonmissing_changed == 0
            and row_all_nan_ok
        )
        if exact:
            repair_exact += 1

    abstain_rows = list(report.get("abstain", []))
    abstain_total = len(abstain_rows)
    abstain_rejected = sum(1 for row in abstain_rows if row.get("rejected") is True)
    abstain_incorrectly_accepted = abstain_total - abstain_rejected

    recall = (
        silent_cases_detected / silent_cases if silent_cases else 0.0
    )
    false_positive_rate = (
        controls_false_positives / controls_total if controls_total else 1.0
    )
    return {
        "reductions": {
            "executed": reductions_executed,
            "errors": reductions_errors,
        },
        "oracle": {
            "agreements": oracle_agreements,
        },
        "findings": {
            "silent_cases": silent_cases,
            "affected_slices": affected_slices,
            "identity_values": identity_values,
        },
        "detector": {
            "recall": recall,
            "silent_cases": silent_cases,
            "detected_silent_cases": silent_cases_detected,
        },
        "controls": {
            "total": controls_total,
            "false_positives": controls_false_positives,
            "false_positive_rate": false_positive_rate,
        },
        "repair": {
            "exact": repair_exact,
            "nonmissing_changed": nonmissing_changed,
            "all_nan_marked_missing": all_nan_marked_missing,
            "shape_changed": shape_changed,
            "dtype_changed": dtype_changed,
        },
        "abstain": {
            "total": abstain_total,
            "rejected": abstain_rejected,
            "incorrectly_accepted": abstain_incorrectly_accepted,
        },
    }
