# AGENTS.md — nanreduce

Detect silent all-NaN NumPy reductions (`nansum`/`nanprod` identity 0/1) and
provide all-NaN-aware safe reductions with explicit missing markers. Public
Apache-2.0 repo `openbenchwork/nanreduce`.

## Commands

```bash
uv lock                                  # regenerate uv.lock (NumPy pinned 2.5.5)
uv sync --extra dev                      # Python 3.12 env
uv run ruff check .                      # lint
uv run pytest -q                         # 67 tests (unit + live real-NumPy evidence)
uv run pytest -m "not live" -q           # unit/CLI/gate tests only
uv run python experiments/run_experiments.py   # regenerate reports/evidence.json + summary.md
uv run python experiments/check_gate.py        # recompute reports/gate.json from real runs
uv run python experiments/check_gate.py --check # gate freshness/hash check (fail-closed)
make gate                                # recompute gate + verify freshness
uv build                                 # wheel + sdist
```

## Stack and layout

- Python 3.12 package `src/nanreduce` (setuptools, `uv.lock`), pinned
  `numpy==2.5.5`, CPU-only; no network/GPU/paid APIs at runtime.
- Modules: `validation.py` (supported contract/function/axis), `oracle.py`
  (independent pure-Python slice-validity oracle), `detect.py` (real NumPy
  calls + silent finite all-NaN detector/scan), `safe.py` (`safe_nansum`,
  `safe_nanprod`, generic `safe_reduce`, `SafeResult`), `evidence.py`
  (deterministic corpus/evidence suite/abstain attempts), `report.py`
  (row-based metric recomputation), `cli.py` (`nanreduce scan|sum`).
- Supported contract: float16/float32/float64 >=1D; 7 NumPy nan functions;
  `axis=None`/int/tuple; `keepdims`; non-all-NaN values/dtype/shape/order
  preserved exactly; all-NaN slices become NaN; unsupported dtypes/functions/
  objects/0-d/invalid axes raise `UnsupportedReductionError`/`InvalidAxisError`.
- `GATE.md` begins with the proposal batch-12 §11 gate copied verbatim before
  implementation; appended implementation mapping does not weaken thresholds.
- `reports/evidence.json` (3MB detailed rows), `reports/summary.md` generated;
  `reports/findings.md` hand-written narrative; `reports/gate.json` gate output.
- CI: `.github/workflows/ci.yml` runs ruff, all tests, deterministic report +
  gate regeneration (`git diff --exit-code`), gate freshness, and build.

## Gotchas

- **Never hand-edit evidence numbers.** Edit corpus/experiment code, rerun
  `experiments/run_experiments.py`, rerun `experiments/check_gate.py`, and
  commit refreshed reports. `reports/evidence.json` and `summary.md` must be
  byte-deterministic and path-free (no timestamps, absolute paths, random
  state, warning text).
- **Gate freshness**: `reports/gate.json` records SHA-256 hashes of
  `reports/evidence.json`, `reports/summary.md`, `reports/findings.md`.
  `--check` recomputes the real-NumPy suite and rejects stale/tampered evidence
  or gate fields; missing/malformed evidence fails closed. `tests/test_gate.py`
  covers freshness, tamper and missing cases. After editing findings/reports,
  regenerate gate.json.
- **Oracle independence**: `oracle.py` must not call NumPy `nan*` reductions;
  it uses Python loops and `math.isnan`. The detector uses oracle validity and
  real NumPy outputs. Safe wrapper uses real NumPy + `~np.isnan` counts and
  only overwrites all-NaN positions, preserving signed zero (`-0.0`).
- **Abstention**: unsupported dtypes (complex/int/bool/longdouble/object/
  unicode), functions (`np.sum`, `np.nanmedian`, lambdas, strings), objects
  (ragged lists, dicts, generators, sets, 0-d scalars) must raise, never return
  a result; `abstain.incorrectly_accepted == 0` is a gate/kill requirement.
- **Determinism**: JSON reports use `sort_keys=True`; non-finite/signed-zero
  values encoded as `"NaN"`, `"Infinity"`, `"-Infinity"`, `"-0.0"`. CLI scan
  exits 1 when silent findings exist, 0 when none, 2 on errors; sum exits 0.
- **Honesty**: behavior is documented NumPy semantics (all-NaN `nansum`=0,
  `nanprod`=1, warnings for others); prior-art search was bounded and stated in
  `reports/findings.md`; do not claim a new NumPy bug.
- **Pinned version in sync**: `pyproject.toml`, `uv.lock`, evidence `tool.numpy`
  and tests assert NumPy `2.5.5` / Python 3.12. No network at runtime.
