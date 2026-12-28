"""Freshness, tamper and missing-evidence tests for the nanreduce gate."""

from __future__ import annotations

import importlib.util
import json
import shutil
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_check_gate():
    path = REPO_ROOT / "experiments" / "check_gate.py"
    spec = importlib.util.spec_from_file_location("nanreduce_check_gate", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


check_gate = _load_check_gate()


def copy_evidence(tmp_path: Path) -> Path:
    for rel in check_gate.EVIDENCE_FILES:
        source = REPO_ROOT / rel
        target = tmp_path / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        if source.is_file():
            shutil.copy2(source, target)
    gate = REPO_ROOT / "reports" / "gate.json"
    if gate.is_file():
        target = tmp_path / "reports" / "gate.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(gate, target)
    return tmp_path


def test_gate_json_is_fresh_and_passes():
    stored = json.loads((REPO_ROOT / "reports" / "gate.json").read_text(encoding="utf-8"))
    fresh = check_gate.evaluate_gate(REPO_ROOT)
    assert stored == fresh
    assert fresh["gate_passed"] is True
    assert fresh["all_success_passed"] is True
    assert fresh["kill_triggered"] is False
    assert fresh["fail_closed_triggered"] is False
    assert fresh["fail_closed"] is True
    assert fresh["flags"]["evidence_fresh_matches_real_run"] is True


def test_gate_check_cli_passes_on_fresh_repo():
    assert check_gate.main(["--root", str(REPO_ROOT), "--check"]) == 0


def test_tampered_evidence_fails_gate_and_freshness(tmp_path):
    root = copy_evidence(tmp_path)
    evidence_path = root / "reports" / "evidence.json"
    report = json.loads(evidence_path.read_text(encoding="utf-8"))
    report["cases"][0]["actual"]["values"][0] = 12345.0
    evidence_path.write_text(json.dumps(report), encoding="utf-8")

    assert check_gate.main(["--root", str(root), "--check"]) == 1
    assert check_gate.main(["--root", str(root)]) == 1
    doc = json.loads((root / "reports" / "gate.json").read_text(encoding="utf-8"))
    assert doc["gate_passed"] is False
    assert doc["fail_closed_triggered"] is True
    assert doc["flags"]["evidence_fresh_matches_real_run"] is False
    assert any("evidence.json" in error for error in doc["errors"])


def test_tampered_gate_json_fails_freshness(tmp_path):
    root = copy_evidence(tmp_path)
    gate_path = root / "reports" / "gate.json"
    doc = json.loads(gate_path.read_text(encoding="utf-8"))
    doc["criteria"][0]["passed"] = False
    gate_path.write_text(json.dumps(doc), encoding="utf-8")
    assert check_gate.main(["--root", str(root), "--check"]) == 1


def test_missing_evidence_fails_closed(tmp_path):
    root = copy_evidence(tmp_path)
    (root / "reports" / "evidence.json").unlink()
    assert check_gate.main(["--root", str(root)]) == 1
    doc = json.loads((root / "reports" / "gate.json").read_text(encoding="utf-8"))
    assert doc["gate_passed"] is False
    assert doc["all_success_passed"] is False
    assert doc["kill_triggered"] is True  # fail-closed kill evaluation on missing evidence
    assert doc["fail_closed"] is True
    assert doc["fail_closed_triggered"] is True
    assert "reports/evidence.json" in doc["evidence"]["missing"]
    assert any("reports/evidence.json" in error for error in doc["errors"])
    assert check_gate.main(["--root", str(root), "--check"]) == 1


def test_missing_findings_and_tampered_findings_are_detected(tmp_path):
    root = copy_evidence(tmp_path)
    findings = root / "reports" / "findings.md"
    findings.write_text(findings.read_text(encoding="utf-8") + "\nedited\n", encoding="utf-8")
    assert check_gate.main(["--root", str(root), "--check"]) == 1
    findings.unlink()
    assert check_gate.main(["--root", str(root)]) == 1
    doc = json.loads((root / "reports" / "gate.json").read_text(encoding="utf-8"))
    assert doc["gate_passed"] is False
    assert doc["fail_closed_triggered"] is True
    assert "reports/findings.md" in doc["evidence"]["missing"]
