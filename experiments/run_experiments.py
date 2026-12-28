#!/usr/bin/env python3
"""Regenerate deterministic nanreduce evidence reports from real pinned NumPy runs."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nanreduce.evidence import build_evidence_report, summary_markdown  # noqa: E402


def main() -> int:
    report = build_evidence_report()
    reports = ROOT / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    evidence_path = reports / "evidence.json"
    evidence_path.write_text(
        json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    summary_path = reports / "summary.md"
    summary_path.write_text(summary_markdown(report), encoding="utf-8")
    analysis = report["analysis"]
    print(
        "wrote reports/evidence.json and reports/summary.md: "
        f"{analysis['reductions']['executed']} reductions, "
        f"{analysis['findings']['silent_cases']} silent cases, "
        f"{analysis['repair']['exact']} repairs exact, "
        f"{analysis['abstain']['total']} abstain cases"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
