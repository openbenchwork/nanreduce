"""Unit tests for the deterministic nanreduce CLI scan|sum."""

from __future__ import annotations

import json
import subprocess
import sys


def run_cli(*args: str, stdin: str | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "nanreduce.cli", *args],
        input=stdin,
        capture_output=True,
        text=True,
        check=False,
    )


def test_cli_scan_detects_all_nan_identity_and_is_deterministic(tmp_path):
    payload = [[1.0, None, 2.0], [None, None, None]]
    input_path = tmp_path / "arr.json"
    input_path.write_text(json.dumps(payload), encoding="utf-8")
    first = run_cli("scan", str(input_path), "--format", "json")
    second = run_cli("scan", str(input_path), "--format", "json")
    assert first.returncode == 1
    assert first.stdout == second.stdout
    report = json.loads(first.stdout)
    assert report["format"] == "nanreduce-scan-v1"
    assert report["totals"]["silent_cases"] > 0
    assert report["totals"]["identity_values"] > 0
    assert report["arrays"][0]["shape"] == [2, 3]


def test_cli_scan_exits_zero_on_all_finite_array(tmp_path):
    input_path = tmp_path / "finite.json"
    input_path.write_text("[[1, 2], [3, 4]]", encoding="utf-8")
    proc = run_cli("scan", str(input_path), "--format", "json")
    assert proc.returncode == 0
    report = json.loads(proc.stdout)
    assert report["totals"]["silent_cases"] == 0
    assert report["totals"]["affected_slices"] == 0


def test_cli_scan_markdown_and_array_object_input(tmp_path):
    input_path = tmp_path / "obj.json"
    input_path.write_text(
        json.dumps({"arrays": [[[1.0, "NaN"], ["NaN", "NaN"]]]}), encoding="utf-8"
    )
    proc = run_cli("scan", str(input_path), "--format", "markdown")
    assert proc.returncode == 1
    assert "# nanreduce scan" in proc.stdout
    assert "nansum" in proc.stdout


def test_cli_sum_marks_all_nan_slice_missing():
    proc = run_cli("sum", "-", "--format", "json", stdin="[NaN, NaN]")
    assert proc.returncode == 0
    report = json.loads(proc.stdout)
    assert report["format"] == "nanreduce-sum-v1"
    assert report["function"] == "nansum"
    assert report["values"] == "NaN"
    assert report["valid_counts"] == 0
    assert report["all_nan_slices"] == 1


def test_cli_sum_partial_and_axis_keepdims():
    proc = run_cli(
        "sum",
        "-",
        "--axis",
        "1",
        "--keepdims",
        "--format",
        "json",
        stdin="[[1, null], [null, null], [2, 3]]",
    )
    assert proc.returncode == 0
    report = json.loads(proc.stdout)
    assert report["values"] == [[1.0], ["NaN"], [5.0]]
    assert report["valid_counts"] == [[1], [0], [2]]
    assert report["shape"] == [3, 1]
    assert report["all_nan_slices"] == 1


def test_cli_sum_nanprod_all_nan_is_nan_not_one():
    proc = run_cli(
        "sum", "-", "--function", "nanprod", "--axis", "1", "--format", "json",
        stdin="[[null, null], [2, null]]",
    )
    assert proc.returncode == 0
    report = json.loads(proc.stdout)
    assert report["function"] == "nanprod"
    assert report["values"] == ["NaN", 2.0]
    assert report["valid_counts"] == [0, 1]


def test_cli_sum_text_output_deterministic():
    first = run_cli("sum", "-", "--format", "text", stdin="[1, null, 3]")
    second = run_cli("sum", "-", "--format", "text", stdin="[1, null, 3]")
    assert first.returncode == 0
    assert first.stdout == second.stdout
    assert "valid_counts" in first.stdout


def test_cli_writes_output_file(tmp_path):
    input_path = tmp_path / "in.json"
    output_path = tmp_path / "out.json"
    input_path.write_text("[1, null, 3]", encoding="utf-8")
    proc = run_cli("sum", str(input_path), "--output", str(output_path))
    assert proc.returncode == 0
    assert proc.stdout == ""
    report = json.loads(output_path.read_text(encoding="utf-8"))
    assert report["values"] == 4.0


def test_cli_rejects_invalid_inputs(tmp_path):
    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not json", encoding="utf-8")
    proc = run_cli("sum", str(bad_json))
    assert proc.returncode == 2
    assert "error:" in proc.stderr
    ragged = tmp_path / "ragged.json"
    ragged.write_text("[[1, 2], [3]]", encoding="utf-8")
    assert run_cli("sum", str(ragged)).returncode == 2
    boolean = tmp_path / "bool.json"
    boolean.write_text("[true, false]", encoding="utf-8")
    assert run_cli("sum", str(boolean)).returncode == 2


def test_cli_input_accepts_nan_strings_and_null():
    proc = run_cli("sum", "-", "--axis", "0", stdin='{"array": [[1, "NaN"], [null, 4]]}')
    assert proc.returncode == 0
    report = json.loads(proc.stdout)
    assert report["values"] == [1.0, 4.0]
    assert report["valid_counts"] == [1, 1]
    assert report["shape"] == [2]
