# Changelog

All notable changes to nanreduce are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [0.1.0] - 2026-12-28

First public release: detect silent all-NaN NumPy reductions and provide
explicit all-NaN-aware safe reductions. Pinned Python 3.12, NumPy 2.5.5,
CPU-only, no network at runtime.

### Added

- **Supported contract** (`src/nanreduce/validation.py`): float16/float32/float64
  arrays >=1D; the seven real NumPy nan-reductions (`nansum`, `nanprod`,
  `nanmean`, `nanstd`, `nanvar`, `nanmin`, `nanmax`); `axis=None`/int/tuple,
  `keepdims`; explicit `UnsupportedReductionError`/`InvalidAxisError` rejection
  for unsupported dtypes, functions, objects, 0-d inputs and invalid axes.
- **Independent slice-validity oracle** (`oracle.py`): pure-Python per-slice
  valid counts, expected missing/present outcomes and Python numeric reductions
  without calling NumPy nan-reductions.
- **Real reduction detector** (`detect.py`): executes pinned NumPy reductions,
  flags all-NaN slices yielding any finite output (identity 0/1 or other),
  records per-slice classification, `scan_array` grid, and deterministic CLI
  `nanreduce scan`.
- **Safe repair API** (`safe.py`): `safe_nansum`, `safe_nanprod`, generic
  `safe_reduce` and `SafeResult(values, valid_counts)`; all-NaN slices become
  `NaN`, partial/finite values/signed zero/dtype/shape/order preserved exactly.
- **Deterministic evidence suite** (`evidence.py`, `experiments/run_experiments.py`):
  18 arrays (1D/2D/3D all-NaN/partial-NaN/all-finite/-0.0/mixed patterns) ×
  7 functions × axes/keepdims = 924 real reductions; oracle comparison,
  detector/controls, repair exactness and 71 unsupported abstain attempts.
  Outputs path-free deterministic `reports/evidence.json` + `reports/summary.md`.
- **CLI** (`nanreduce scan|sum`): JSON arrays (numbers/null/"NaN"/"Infinity"
  strings or `{"array": ...}`/`{"arrays": [...]}`), deterministic JSON/Markdown/
  text reports, exit codes 0/1/2.
- **Gate-first release** (`GATE.md` verbatim proposal gate, `experiments/check_gate.py`,
  `reports/gate.json`): recomputes real runs + evidence rows, SHA-256 evidence
  hashes, fail-closed on missing/malformed/stale/tampered evidence, `--check`
  freshness; 4 success criteria + 3 kill criteria.
- **Tests**: 67 total (unit contract, oracle/detector, CLI, gate
  freshness/tamper/missing, live real-NumPy evidence integration).
- **Docs/tooling**: `README.md`, `docs/methodology.md`, `AGENTS.md`,
  `Makefile` (`make gate`), Apache-2.0 `LICENSE`, GitHub Actions CI running
  ruff, tests, deterministic report/gate regeneration diff and build.
- **Examples**: `fixtures/example.json` and `fixtures/finite.json` for CLI.

### Gate result (2026-12-28)

- `gate_passed: true`, `kill_triggered: false`, no fail-closed errors.
- Observed vs pre-registered thresholds: 924 reductions executed (≥160),
  0 errors, 824 oracle agreements (≥160); 100 silent identity cases (≥60),
  798 affected slices (≥200), 228 identity values (≥60); detector recall 1.0,
  462 controls (≥60), false-positive rate 0.0 (≤0.02); repair exact 924 (≥60),
  nonmissing changed 0, all-NaN marked missing 798 (≥60), 71 abstain attempts
  (≥25) with 0 incorrectly accepted.
- Kill criteria not triggered: silent all-NaN identity reproduced on pinned
  NumPy 2.5.5; repair changes no non-all-NaN result/shape/dtype; all unsupported
  dtypes/functions/objects rejected.
- Findings: NumPy `nansum`/`nanprod` return silent `0`/`1` on all-NaN slices
  (no warning); `nanmean`/`nanstd`/`nanvar`/`nanmin`/`nanmax` return `NaN` with
  warnings. Prior art: NumPy docs, masked arrays/NaN-aware libraries; bounded
  search found no standalone real-reduction audit + independent oracle + safe
  repair with abstention. Limitations: narrow supported contract, synthetic
  corpus, no network/GPU/broker, warnings ignored for deterministic reports.
