#!/usr/bin/env python3
"""Recompute the pre-registered nanreduce gate from real runs and checked-in evidence.

Reads reports/evidence.json, reports/summary.md and reports/findings.md, reruns
the deterministic real-NumPy suite to verify the checked-in evidence is fresh,
recomputes every criterion from the evidence rows, writes reports/gate.json,
and fails closed on missing/malformed/stale/tampered evidence.

Usage:
  uv run python experiments/check_gate.py            # write reports/gate.json
  uv run python experiments/check_gate.py --check    # verify freshness only
  uv run python experiments/check_gate.py --root DIR # evaluate another checkout
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from nanreduce import __version__  # noqa: E402
from nanreduce.evidence import build_evidence_report, summary_markdown  # noqa: E402
from nanreduce.report import analyse_evidence  # noqa: E402

EVIDENCE_FILES = [
    "reports/evidence.json",
    "reports/summary.md",
    "reports/findings.md",
]

CRITERIA_SOURCE = {
    "path": "proposals/batch-12-local.md",
    "section": "§11 nanreduce — Pre-registered release gate",
    "proposal_lines": "619-630",
    "gate_md": "GATE.md",
}


class GateEvidenceError(RuntimeError):
    """Raised when an evidence file is missing, malformed or unusable."""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class Evidence:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.raw: dict[str, bytes] = {}
        self.hashes: dict[str, str] = {}
        self.missing: list[str] = []
        for rel in EVIDENCE_FILES:
            path = root / rel
            if not path.is_file():
                self.missing.append(rel)
                continue
            data = path.read_bytes()
            self.raw[rel] = data
            self.hashes[rel] = sha256_bytes(data)
        self._evidence_json: Any = None
        self._evidence_error: str | None = None
        self._loaded = False

    def evidence_report(self) -> dict[str, Any]:
        if not self._loaded:
            self._loaded = True
            if "reports/evidence.json" not in self.raw:
                self._evidence_error = "missing evidence: reports/evidence.json"
            else:
                try:
                    parsed = json.loads(self.raw["reports/evidence.json"].decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                    self._evidence_error = f"invalid JSON in reports/evidence.json: {exc}"
                else:
                    if not isinstance(parsed, dict):
                        self._evidence_error = "reports/evidence.json is not a JSON object"
                    else:
                        self._evidence_json = parsed
        if self._evidence_error is not None:
            raise GateEvidenceError(self._evidence_error)
        return self._evidence_json

    def text(self, rel: str) -> str:
        if rel not in self.raw:
            raise GateEvidenceError(f"missing evidence: {rel}")
        try:
            return self.raw[rel].decode("utf-8")
        except UnicodeDecodeError as exc:
            raise GateEvidenceError(f"invalid UTF-8 in {rel}: {exc}") from exc


def _freshness_check(
    evidence: Evidence,
    fresh_report: dict[str, Any] | None,
    fresh_error: str | None,
) -> tuple[bool, list[str]]:
    errors: list[str] = []
    if fresh_error is not None:
        errors.append(f"fresh experiment run failed: {fresh_error}")
        return False, errors
    if fresh_report is None:
        errors.append("fresh experiment run produced no report")
        return False, errors
    try:
        loaded = evidence.evidence_report()
    except GateEvidenceError as exc:
        errors.append(str(exc))
        return False, errors
    if loaded != fresh_report:
        errors.append("checked-in reports/evidence.json differs from deterministic fresh run")
    if "reports/summary.md" not in evidence.raw:
        errors.append("missing evidence: reports/summary.md")
    else:
        try:
            expected_summary = summary_markdown(fresh_report)
        except Exception as exc:
            errors.append(f"fresh summary render failed: {exc}")
        else:
            if evidence.text("reports/summary.md") != expected_summary:
                errors.append("checked-in reports/summary.md differs from deterministic fresh run")
    return not errors, errors


def evaluate_gate(
    root: Path,
    fresh_builder: Callable[[], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    builder = fresh_builder or build_evidence_report
    evidence = Evidence(root)
    errors: list[str] = []

    fresh_report: dict[str, Any] | None = None
    fresh_error: str | None = None
    try:
        fresh_report = builder()
    except Exception as exc:
        fresh_error = f"{type(exc).__name__}: {exc}"

    fresh_ok, fresh_errors = _freshness_check(evidence, fresh_report, fresh_error)
    for message in fresh_errors:
        if message not in errors:
            errors.append(message)

    def run_criterion(
        cid: str,
        description: str,
        threshold: str,
        fn: Callable[[], tuple[dict[str, Any], bool]],
    ) -> dict[str, Any]:
        try:
            observed, passed = fn()
        except Exception as exc:
            message = f"{cid}: {exc}"
            if message not in errors:
                errors.append(message)
            observed = {"error": str(exc)}
            passed = False
        return {
            "id": cid,
            "description": description,
            "threshold": threshold,
            "observed": observed,
            "passed": bool(passed),
        }

    def run_kill(
        kid: str,
        description: str,
        fn: Callable[[], tuple[dict[str, Any], bool]],
    ) -> dict[str, Any]:
        try:
            observed, triggered = fn()
        except Exception as exc:
            message = f"{kid}: {exc}"
            if message not in errors:
                errors.append(message)
            observed = {"error": str(exc)}
            triggered = True  # fail-closed: cannot rule out a kill criterion
        return {
            "id": kid,
            "description": description,
            "observed": observed,
            "triggered": bool(triggered),
        }

    def loaded_analysis() -> dict[str, Any]:
        report = evidence.evidence_report()
        return analyse_evidence(report)

    criteria = [
        run_criterion(
            "S1_real_reductions_and_oracle",
            "Execute at least 160 real NumPy reductions over NaN-pattern arrays with "
            "independent slice-validity oracle.",
            "reductions.executed >= 160 and reductions.errors == 0 and oracle.agreements >= 160",
            lambda: _criterion_s1(loaded_analysis()),
        ),
        run_criterion(
            "S2_silent_identity_reproduction",
            "Reproduce at least 60 all-NaN reductions returning silent finite identity values "
            "(nansum=0 or nanprod=1) across at least 200 affected slices.",
            "findings.silent_cases >= 60 and findings.affected_slices >= 200 and "
            "findings.identity_values >= 60",
            lambda: _criterion_s2(loaded_analysis()),
        ),
        run_criterion(
            "S3_detector_recall_and_controls",
            "Detect all silent all-NaN identity cases with false alarms <=2% on at least 60 "
            "all-finite/partial-NaN controls.",
            "detector.recall == 1.0 and controls.total >= 60 and "
            "controls.false_positive_rate <= 0.02",
            lambda: _criterion_s3(loaded_analysis()),
        ),
        run_criterion(
            "S4_repair_exact_and_abstain",
            "Safe reduction marks all all-NaN slices missing and preserves every finite/partial "
            "result exactly/shape/order on at least 60 cases, abstaining/rejecting at least 25 "
            "unsupported cases.",
            "repair.exact >= 60 and repair.nonmissing_changed == 0 and "
            "repair.all_nan_marked_missing >= 60 and abstain.total >= 25 and "
            "abstain.incorrectly_accepted == 0",
            lambda: _criterion_s4(loaded_analysis()),
        ),
    ]
    kill_criteria = [
        run_kill(
            "K1_no_silent_identity_reproduced",
            "Kill if no silent all-NaN identity reduction is reproduced on pinned NumPy.",
            lambda: _kill_k1(loaded_analysis(), evidence),
        ),
        run_kill(
            "K2_repair_changes_nonmissing_or_shape",
            "Kill if any repair changes a non-all-NaN result/shape.",
            lambda: _kill_k2(loaded_analysis()),
        ),
        run_kill(
            "K3_unsupported_definitive_reduction",
            "Kill if an unsupported dtype/function receives a definitive reduction.",
            lambda: _kill_k3(loaded_analysis()),
        ),
    ]

    all_success_passed = all(item["passed"] for item in criteria)
    kill_triggered = any(item["triggered"] for item in kill_criteria)
    fail_closed_triggered = bool(errors or evidence.missing or not fresh_ok)
    gate_passed = bool(
        all_success_passed and not kill_triggered and not fail_closed_triggered
    )

    numpy_version: str | None = None
    try:
        numpy_version = str(evidence.evidence_report()["tool"]["numpy"])
    except Exception:
        if fresh_report is not None:
            numpy_version = str(fresh_report.get("tool", {}).get("numpy"))
        else:
            numpy_version = np.__version__

    return {
        "format": "nanreduce-gate-v1",
        "tool": {
            "name": "nanreduce",
            "version": __version__,
            "numpy": numpy_version,
        },
        "criteria_source": CRITERIA_SOURCE,
        "criteria": criteria,
        "kill_criteria": kill_criteria,
        "all_success_passed": all_success_passed,
        "kill_triggered": kill_triggered,
        "gate_passed": gate_passed,
        "fail_closed": True,
        "fail_closed_triggered": fail_closed_triggered,
        "errors": errors,
        "flags": {
            "evidence_complete": not evidence.missing,
            "evidence_fresh_matches_real_run": fresh_ok,
            "all_success_passed": all_success_passed,
            "kill_triggered": kill_triggered,
            "fail_closed_policy": True,
            "fail_closed_triggered": fail_closed_triggered,
            "external_adoption_clauses_in_gate": False,
            "local_evidence_only": True,
        },
        "evidence": {
            "algorithm": "sha256",
            "files": dict(sorted(evidence.hashes.items())),
            "missing": sorted(evidence.missing),
        },
    }


def _criterion_s1(analysis: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    executed = int(analysis["reductions"]["executed"])
    errors = int(analysis["reductions"]["errors"])
    agreements = int(analysis["oracle"]["agreements"])
    observed = {
        "reductions.executed": executed,
        "reductions.errors": errors,
        "oracle.agreements": agreements,
    }
    passed = executed >= 160 and errors == 0 and agreements >= 160
    return observed, passed


def _criterion_s2(analysis: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    silent_cases = int(analysis["findings"]["silent_cases"])
    affected_slices = int(analysis["findings"]["affected_slices"])
    identity_values = int(analysis["findings"]["identity_values"])
    observed = {
        "findings.silent_cases": silent_cases,
        "findings.affected_slices": affected_slices,
        "findings.identity_values": identity_values,
    }
    passed = silent_cases >= 60 and affected_slices >= 200 and identity_values >= 60
    return observed, passed


def _criterion_s3(analysis: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    recall = float(analysis["detector"]["recall"])
    controls_total = int(analysis["controls"]["total"])
    controls_fp = int(analysis["controls"]["false_positives"])
    fp_rate = float(analysis["controls"]["false_positive_rate"])
    observed = {
        "detector.recall": recall,
        "controls.total": controls_total,
        "controls.false_positives": controls_fp,
        "controls.false_positive_rate": fp_rate,
    }
    passed = recall == 1.0 and controls_total >= 60 and fp_rate <= 0.02
    return observed, passed


def _criterion_s4(analysis: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    exact = int(analysis["repair"]["exact"])
    nonmissing_changed = int(analysis["repair"]["nonmissing_changed"])
    all_nan_marked = int(analysis["repair"]["all_nan_marked_missing"])
    abstain_total = int(analysis["abstain"]["total"])
    incorrectly_accepted = int(analysis["abstain"]["incorrectly_accepted"])
    observed = {
        "repair.exact": exact,
        "repair.nonmissing_changed": nonmissing_changed,
        "repair.all_nan_marked_missing": all_nan_marked,
        "abstain.total": abstain_total,
        "abstain.incorrectly_accepted": incorrectly_accepted,
    }
    passed = (
        exact >= 60
        and nonmissing_changed == 0
        and all_nan_marked >= 60
        and abstain_total >= 25
        and incorrectly_accepted == 0
    )
    return observed, passed


def _kill_k1(analysis: dict[str, Any], evidence: Evidence) -> tuple[dict[str, Any], bool]:
    silent_cases = int(analysis["findings"]["silent_cases"])
    identity_values = int(analysis["findings"]["identity_values"])
    report = evidence.evidence_report()
    observed = {
        "numpy": str(report.get("tool", {}).get("numpy")),
        "findings.silent_cases": silent_cases,
        "findings.identity_values": identity_values,
    }
    triggered = silent_cases == 0 or identity_values == 0
    return observed, triggered


def _kill_k2(analysis: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    nonmissing_changed = int(analysis["repair"]["nonmissing_changed"])
    shape_changed = int(analysis["repair"]["shape_changed"])
    dtype_changed = int(analysis["repair"]["dtype_changed"])
    observed = {
        "repair.nonmissing_changed": nonmissing_changed,
        "repair.shape_changed": shape_changed,
        "repair.dtype_changed": dtype_changed,
    }
    triggered = nonmissing_changed > 0 or shape_changed > 0 or dtype_changed > 0
    return observed, triggered


def _kill_k3(analysis: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    total = int(analysis["abstain"]["total"])
    incorrectly_accepted = int(analysis["abstain"]["incorrectly_accepted"])
    observed = {
        "abstain.total": total,
        "abstain.incorrectly_accepted": incorrectly_accepted,
    }
    triggered = incorrectly_accepted > 0
    return observed, triggered


def check_freshness(root: Path, fresh: dict[str, Any]) -> list[str]:
    gate_path = root / "reports" / "gate.json"
    issues: list[str] = []
    if not gate_path.is_file():
        return [f"missing checked-in gate file: {gate_path}"]
    try:
        stored = json.loads(gate_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return [f"cannot parse {gate_path}: {exc}"]
    if not isinstance(stored, dict):
        return ["checked-in gate.json is not a JSON object"]
    if stored.get("evidence", {}).get("files") != fresh["evidence"]["files"]:
        issues.append("evidence sha256 hashes are stale or tampered")
        stored_map = stored.get("evidence", {}).get("files", {})
        fresh_map = fresh["evidence"]["files"]
        if isinstance(stored_map, dict):
            for rel in sorted(set(stored_map) | set(fresh_map)):
                if stored_map.get(rel) != fresh_map.get(rel):
                    issues.append(
                        f"evidence hash mismatch {rel}: "
                        f"checked_in={stored_map.get(rel)} fresh={fresh_map.get(rel)}"
                    )
    if stored.get("evidence", {}).get("missing") != fresh["evidence"]["missing"]:
        issues.append("evidence.missing differs from fresh evaluation")
    if stored.get("gate_passed") is not True:
        issues.append("checked-in gate.json gate_passed is not true")
    if fresh.get("gate_passed") is not True:
        issues.append("fresh gate evaluation gate_passed is not true")
    if stored != fresh:
        issues.append("gate.json is stale or tampered: recomputed fields differ")
        for top_key in sorted(set(stored) | set(fresh)):
            if stored.get(top_key) != fresh.get(top_key):
                issues.append(f"differs: {top_key}")
        old_ids = {item.get("id"): item for item in stored.get("criteria", [])}
        new_ids = {item.get("id"): item for item in fresh.get("criteria", [])}
        for cid in sorted(set(old_ids) | set(new_ids)):
            if old_ids.get(cid) != new_ids.get(cid):
                issues.append(f"differs: criterion {cid}")
        old_kills = {item.get("id"): item for item in stored.get("kill_criteria", [])}
        new_kills = {item.get("id"): item for item in fresh.get("kill_criteria", [])}
        for kid in sorted(set(old_kills) | set(new_kills)):
            if old_kills.get(kid) != new_kills.get(kid):
                issues.append(f"differs: kill criterion {kid}")
    return issues


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=ROOT,
        help="checkout directory containing reports/ (default: this repo)",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="verify reports/gate.json is fresh; do not rewrite it",
    )
    args = parser.parse_args(argv)
    root = args.root.resolve()
    doc = evaluate_gate(root)
    if args.check:
        issues = check_freshness(root, doc)
        if issues:
            for issue in issues:
                print(f"GATE FRESHNESS FAIL: {issue}", file=sys.stderr)
            return 1
        print("gate freshness OK: evidence hashes and recomputed fields match reports/gate.json")
        return 0
    out = root / "reports" / "gate.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {out}")
    for criterion in doc["criteria"]:
        status = "PASS" if criterion["passed"] else "FAIL"
        print(f"  [{status}] {criterion['id']}")
    for kill in doc["kill_criteria"]:
        status = "TRIGGERED" if kill["triggered"] else "not triggered"
        print(f"  [kill {status}] {kill['id']}")
    print(
        f"gate_passed={doc['gate_passed']} fail_closed_triggered={doc['fail_closed_triggered']}"
    )
    return 0 if doc["gate_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
