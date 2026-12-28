# nanreduce methodology

This document describes the exact supported contract, independent oracle,
detector, safe-reduction semantics, deterministic evidence suite and gate
evaluation. All checked-in numbers are regenerated deterministically with
`uv run python experiments/run_experiments.py` and verified by
`experiments/check_gate.py`.

## 1. Scope and contract

nanreduce is a CPU-only Python 3.12 package pinned to NumPy 2.5.5. It handles
real NumPy nan-reductions over small synthetic/JSON arrays.

Supported:

- dtypes `float16`, `float32`, `float64`; arrays with ndim >= 1;
- functions `nansum`, `nanprod`, `nanmean`, `nanstd`, `nanvar`, `nanmin`,
  `nanmax` (string names or exact NumPy callables);
- `axis=None`, integer or tuple/list of distinct integers (negative axes
  normalized); `keepdims` booleans.

Everything else is rejected: other dtypes (complex, integer, boolean,
longdouble/float128, object, unicode), unsupported functions/objects, ragged
input, 0-d arrays and invalid axes. Rejections raise
`UnsupportedReductionError` or `InvalidAxisError` (subclasses of
`NanReduceError`/`ValueError`). No unsupported case returns a definitive
reduction.

## 2. Independent slice-validity oracle

`nanreduce.oracle.oracle_reduce(array, function, axis=None, keepdims=False)`
does **not** call NumPy nan-reductions. It:

1. normalizes axes and computes the output shape with the same shape rules as
   NumPy reductions;
2. for every output index, walks the corresponding input slice with plain
   Python loops (`itertools.product`), extracting values;
3. counts valid elements using `math.isnan` (NaN = missing; finite values
   including `-0.0` are valid), and records `expected_missing = valid_count == 0`;
4. computes an independent Python expected value for present slices (using
   `math.fsum`, product, mean, population variance/std, min/max; `NaN` for
   missing slices), stored as `expected_values`.

The oracle returns `OracleResult(function, axes, shape, valid_counts,
expected_missing, expected_values)`. It is the ground truth for per-slice
missing/present classification and valid counts; NumPy is never used to decide
whether a slice is all-NaN.

## 3. Real reductions and detector

`nanreduce.detect.call_numpy_reduction` executes the real pinned NumPy function
with `RuntimeWarning` captured/ignored so evidence generation is deterministic;
it does not suppress or simulate results. `detect_silent`:

- calls the real reduction and checks the output shape matches the oracle;
- for every output slice compares the oracle's `expected_missing` with the
  actual result classification: `NaN` is missing, finite is finite, infinities
  are non-finite;
- flags `silent_finite` whenever an all-NaN slice (`valid_count == 0`) produced
  a finite result (`0`/`1` identity for `nansum`/`nanprod`, or any other finite
  value if a future implementation returned one);
- records `identity` for all-NaN finite outputs equal to `0` (`nansum`) or `1`
  (`nanprod`);
- reports `oracle_agrees` per slice and reduction, plus aggregate counts and
  detailed slice records.

`scan_array` runs real reductions + detector across a requested grid of
functions/axes/keepdims. The CLI `scan` uses it and reports silent cases and
their all-NaN slice details.

## 4. Safe reduction semantics

`safe_nansum`, `safe_nanprod` and generic `safe_reduce`:

1. validate the array/function/axes with the supported contract;
2. execute the real NumPy nan-reduction (warnings captured/ignored);
3. compute per-output-slice valid counts with `np.sum(~np.isnan(array), axis=…,
   keepdims=…, dtype=np.intp)`;
4. if any output slice has `valid_counts == 0`, replace exactly those output
   positions with `NaN` (same dtype); otherwise return the original result
   unchanged. The copy uses preserved order and shape;
5. with `with_counts=True`, return `SafeResult(values, valid_counts)` where
   `valid_counts` is an `intp` array/scalar with the same shape as `values`;
   without counts return `values` (NumPy scalar type preserved for scalar
   reductions).

Because non-all-NaN output positions are copied from the real NumPy result
without arithmetic, partial/finite results — including signed zero bits — are
preserved bit-for-bit. All-NaN slices become `NaN` (including `nansum`/`nanprod`
which otherwise return `0`/`1`). The repair never changes shape or dtype.

## 5. Deterministic evidence suite

`nanreduce.evidence.build_evidence_report()` constructs fixed arrays (no
randomness, no timestamps, no paths) in 1D/2D/3D with roles:

- `all_nan`, `partial_nan`, `all_finite`, `neg_zero`, `mixed_nan` (arrays with
  all-NaN rows/columns/lines along axes), across float16/32/64.

For each array × 7 functions × axes (`None`, single axes, tuple `(0,1)` for 2D
or `(0,2)` for 3D) × both `keepdims` values, it records:

- the real reduction output (`actual.values` encoded path-free, with `NaN`,
  `Infinity`, `-Infinity` and `-0.0` tokens);
- oracle `valid_counts`, `expected_missing`, `expected_values`;
- detector result and per-slice classification/silent/identity records;
- repair result values, valid counts and exactness checks.

It also runs 71 unsupported attempts (dtypes × functions, functions, objects)
through `safe_reduce` and records whether each was rejected.

Encoded values in JSON use strings `"NaN"`, `"Infinity"`, `"-Infinity"`,
`"-0.0"` for non-standard/signed values; ordinary floats are JSON numbers.
Reports are written with `sort_keys=True` and stable formatting so regeneration
is byte-identical.

## 6. Gate evaluation and fail-closed behavior

`experiments/check_gate.py`:

1. reads and SHA-256-hashes `reports/evidence.json`, `reports/summary.md`,
   `reports/findings.md`;
2. reruns the deterministic real-NumPy suite in memory and compares the
   checked-in `reports/evidence.json` and `reports/summary.md` structurally/
   byte-for-byte with the fresh run;
3. recomputes all criterion metrics from the checked-in evidence rows via
   `nanreduce.report.analyse_evidence` (not from hardcoded expected values):
   - S1: `reductions.executed >= 160`, `reductions.errors == 0`,
     `oracle.agreements >= 160`;
   - S2: `findings.silent_cases >= 60`, `findings.affected_slices >= 200`,
     `findings.identity_values >= 60`;
   - S3: `detector.recall == 1.0`, `controls.total >= 60`,
     `controls.false_positive_rate <= 0.02`;
   - S4: `repair.exact >= 60`, `repair.nonmissing_changed == 0`,
     `repair.all_nan_marked_missing >= 60`, `abstain.total >= 25`,
     `abstain.incorrectly_accepted == 0`;
4. evaluates kill criteria:
   - K1 triggered if no silent all-NaN identity is reproduced
     (`silent_cases == 0` or `identity_values == 0`);
   - K2 triggered if any repair changes a non-missing value, shape or dtype;
   - K3 triggered if any unsupported attempt is accepted (not rejected);
5. writes `reports/gate.json` with per-criterion `{id, description, threshold,
   observed, passed}`, kill criteria `{id, description, observed, triggered}`,
   `all_success_passed`, `kill_triggered`, `gate_passed`, `fail_closed`,
   `fail_closed_triggered`, `errors`, `flags`, and `evidence` SHA-256 hashes;
6. `--check` verifies the stored `reports/gate.json` matches the recomputed
   gate exactly and all evidence hashes match. Missing, malformed, stale or
   tampered evidence makes the gate fail closed (`gate_passed: false`, nonzero
   exit, errors recorded; kill criteria conservatively count as triggered when
   they cannot be evaluated).

## 7. Limits

- No broker, GPU, network, model weights, paid APIs or production data.
- Synthetic tiny arrays are deterministic evidence, not a statistical sample.
- Supported dtypes/functions are narrow by design; unsupported inputs are
  rejected explicitly.
- Warnings from NumPy are captured/ignored for deterministic reporting; real
  return values and NaN semantics are preserved/recorded.
- Detection is an audit of observed NumPy outputs against an independent
  validity oracle; it does not patch NumPy itself.
