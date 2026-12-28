"""Live real-NumPy evidence integration tests (pinned NumPy 2.5.5)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from nanreduce.evidence import build_evidence_report, summary_markdown
from nanreduce.report import analyse_evidence

pytestmark = pytest.mark.live

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_pinned_numpy_version_is_2_5_5():
    assert np.__version__ == "2.5.5"


def test_live_evidence_meets_all_pre_registered_thresholds():
    report = build_evidence_report()
    analysis = analyse_evidence(report)
    assert analysis["reductions"]["executed"] >= 160
    assert analysis["reductions"]["errors"] == 0
    assert analysis["oracle"]["agreements"] >= 160
    assert analysis["findings"]["silent_cases"] >= 60
    assert analysis["findings"]["affected_slices"] >= 200
    assert analysis["findings"]["identity_values"] >= 60
    assert analysis["detector"]["recall"] == 1.0
    assert analysis["controls"]["total"] >= 60
    assert analysis["controls"]["false_positive_rate"] <= 0.02
    assert analysis["repair"]["exact"] >= 60
    assert analysis["repair"]["nonmissing_changed"] == 0
    assert analysis["repair"]["all_nan_marked_missing"] >= 60
    assert analysis["abstain"]["total"] >= 25
    assert analysis["abstain"]["incorrectly_accepted"] == 0


def test_live_evidence_is_deterministic_and_path_free():
    first = build_evidence_report()
    second = build_evidence_report()
    first_json = json.dumps(first, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    second_json = json.dumps(second, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    assert first_json == second_json
    assert str(REPO_ROOT) not in first_json
    assert summary_markdown(first) == summary_markdown(second)


def test_checked_in_evidence_matches_live_run():
    fresh = build_evidence_report()
    checked_in = json.loads(
        (REPO_ROOT / "reports" / "evidence.json").read_text(encoding="utf-8")
    )
    assert checked_in == fresh
    checked_summary = (REPO_ROOT / "reports" / "summary.md").read_text(encoding="utf-8")
    assert checked_summary == summary_markdown(fresh)


def test_live_evidence_has_no_execution_errors_and_abstains_on_all_unsupported():
    report = build_evidence_report()
    assert all(case.get("error") is None for case in report["cases"])
    assert len(report["abstain"]) >= 25
    assert all(row.get("rejected") is True for row in report["abstain"])
    assert len(report["corpus"]["arrays"]) == 18
    assert report["tool"]["numpy"] == "2.5.5"
