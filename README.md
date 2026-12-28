# nanreduce

**Detect silent all-NaN NumPy reductions where `nansum`/`nanprod` return identity values (`0`/`1`) instead of missing, and provide an explicit all-NaN-aware reduction wrapper.**

Pinned to **Python 3.12** and **NumPy 2.5.5** (CPU-only, no network at runtime).

NumPy's `nansum`/`nanprod` skip NaNs, but an entirely NaN slice returns the monoid identity `0` or `1` rather than a missing marker. A real zero/one slice looks identical, so hidden missing slices can be counted as zero loss or unit product. `nanreduce`:

- executes real NumPy `nansum`, `nanprod`, `nanmean`, `nanstd`, `nanvar`, `nanmin`, `nanmax` over deterministic 1D/2D/3D float arrays with all-NaN, partial-NaN, all-finite and `-0.0` slices;
- computes valid counts and expected missing/present outcomes with an **independent pure-Python slice-validity oracle** (no NumPy nan-reductions inside the oracle);
- detects every all-NaN output slice whose real NumPy result is finite (`0`/`1` identity or any other finite value);
- provides `safe_nansum`, `safe_nanprod` and generic `safe_reduce`: all-NaN slices become `NaN`, while every partial/finite result, signed zero, dtype, shape and order is preserved exactly;
- rejects unsupported dtypes, functions, objects, 0-d arrays and invalid axes with explicit errors rather than returning a definitive result;
- ships a deterministic `nanreduce scan|sum` CLI over JSON arrays and checked-in evidence reports.

## Gate (pre-registered, passed)

The pre-registered gate in [`GATE.md`](GATE.md) is recomputed from real runs and
the checked-in evidence by [`experiments/check_gate.py`](experiments/check_gate.py)
into [`reports/gate.json`](reports/gate.json), with fail-closed evidence hashes.
The verbatim proposal criteria remain at the top of `GATE.md`; thresholds were
not weakened.

| Criterion | Observed | Threshold |
|---|---:|---:|
| S1 real reductions / oracle | 924 reductions, 0 errors, 824 oracle agreements | ≥160 / 0 / ≥160 |
| S2 silent identity findings | 100 silent cases, 798 affected slices, 228 identity values | ≥60 / ≥200 / ≥60 |
| S3 detector / controls | recall 1.0, 462 controls, 0.0 false-positive rate | 1.0 / ≥60 / ≤0.02 |
| S4 repair / abstain | 924 exact, 0 nonmissing changed, 798 all-NaN marked missing, 71 abstain cases (0 incorrectly accepted) | ≥60 / 0 / ≥60 / ≥25 / 0 |

Kill criteria K1–K3 are not triggered; `gate_passed: true`. See
[`reports/findings.md`](reports/findings.md) for the narrative, prior art and
limitations, and [`reports/summary.md`](reports/summary.md) for the generated
evidence summary.

## Quick start

```bash
uv sync --extra dev
uv run pytest -q                         # 67 tests: unit + live real-NumPy integration
uv run python experiments/run_experiments.py
uv run python experiments/check_gate.py --check
make gate                                # recompute + verify gate freshness
```

## API

```python
import numpy as np
from nanreduce import safe_nansum, safe_nanprod, safe_reduce, oracle_reduce, detect_silent

arr = np.array([[np.nan, np.nan], [1.0, np.nan], [-0.0, 0.0]])

safe_nansum(arr, axis=1)
# array([nan,  1.,  0.]) — the all-NaN row becomes NaN, not silent 0.0

values, valid_counts = safe_nanprod(arr, axis=1, with_counts=True)
# values:        array([nan,  1., -0.])
# valid_counts:  array([0, 1, 2])

safe_nansum(arr, axis=1, with_counts=True)   # SafeResult(values=..., valid_counts=...)

oracle_reduce(arr, "nansum", axis=1)          # independent valid counts / expected missing
detect_silent(arr, "nansum", axis=1)["silent"]  # True
```

### Supported contract

- **Dtypes**: `float16`, `float32`, `float64` only (at least 1D input).
- **Functions**: `nansum`, `nanprod`, `nanmean`, `nanstd`, `nanvar`, `nanmin`, `nanmax` (names or the exact NumPy callables).
- **Axes**: `axis=None`, an integer, or a tuple/list of distinct integers (negative axes normalized); `keepdims` supported.
- **Return semantics**: without counts, the same scalar/ndarray shape and dtype as the real NumPy reduction, with every all-NaN output slice replaced by `NaN` and all other values left exactly as NumPy produced them (including `-0.0` sign). With `with_counts=True`, returns `SafeResult(values, valid_counts)` (tuple-unpackable, shapes match).
- **Abstention/rejection**: unsupported dtypes (`complex*`, `int*`, `bool`, `longdouble`, `object`, unicode, etc.), unsupported functions/objects, 0-d arrays and invalid axes raise `UnsupportedReductionError` or `InvalidAxisError` (both `ValueError` subclasses). They never receive a definitive result.

## CLI

```bash
# Scan a JSON array (or {"array": ...} / {"arrays": [...]}) for silent all-NaN outputs
uv run nanreduce scan fixtures/example.json --format json   # exit 1 if silent findings, 0 if none
uv run nanreduce scan fixtures/example.json --format markdown

# Safe sum/product over a JSON array
uv run nanreduce sum fixtures/example.json --axis 1 --keepdims
uv run nanreduce sum fixtures/example.json --function nanprod --axis 0
echo '[1, null, 3]' | uv run nanreduce sum - --format json
```

JSON input accepts numbers, `null` (missing/NaN), and strings `"NaN"`,
`"Infinity"`, `"-Infinity"`; booleans/strings/ragged arrays are rejected with
exit code 2. Reports are deterministic, path-free JSON/Markdown and never
contain timestamps or absolute paths. `scan` returns exit code 1 when it
detects silent all-NaN cases (0 when none), 2 on input/contract errors; `sum`
returns 0 on success.

## Repository layout

```text
src/nanreduce/          package: validation, oracle, detect, safe, evidence, report, cli
experiments/            run_experiments.py (regenerate reports), check_gate.py (gate evaluator)
fixtures/               example JSON arrays for CLI examples
reports/                checked-in deterministic evidence.json, summary.md, findings.md, gate.json
docs/methodology.md     exact semantics, oracle, detector, safe wrapper, gate rules, limits
GATE.md                 verbatim pre-registered proposal gate + implementation mapping
tests/                  67 tests: gate freshness/tamper/missing, unit contract, CLI, live evidence
Makefile                sync, lint, test, reports, gate, build, verify
```

## Development

```bash
uv lock
uv sync --extra dev
uv run ruff check .
uv run pytest -q
uv run pytest -m "not live" -q
uv run python experiments/run_experiments.py
uv run python experiments/check_gate.py --check
uv build
```

CI (`.github/workflows/ci.yml`) runs ruff, all tests (unit + live), regenerates
the deterministic reports and gate, asserts `git diff --exit-code` over
`reports/evidence.json`, `reports/summary.md` and `reports/gate.json`, verifies
gate freshness, and builds the package. No network, GPU, model weights or paid
APIs are used at runtime.

## Prior art, novelty limits and limitations

- Known NumPy behavior: `nansum` returns `0` on all-NaN slices and `nansum`/
  `nanprod` do not warn for all-NaN identities; `nanmean`/`nanstd`/`nanvar`/
  `nanmin`/`nanmax` warn/return `NaN` on empty/All-NaN slices. `np.ma` masked
  arrays and pandas skipna reductions are established missing-data APIs.
  nanreduce does not claim a new NumPy bug; it provides a standalone audit that
  executes real reductions against an independent missing oracle, reports
  silent finite identity leaks, and wraps reductions with verified all-NaN
  repair and explicit abstention. Prior-art search was bounded.
- Only the narrow supported contract above is handled; unsupported inputs are
  rejected rather than approximated. The synthetic corpus is deterministic and
  small, not production data. No broker/broker-like services, GPU, network or
  paid APIs are involved.

## License

Apache-2.0. See [`LICENSE`](LICENSE).
