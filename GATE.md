## 11. `nanreduce`

**Detect silent all-NaN reductions where NumPy `nansum`/`nanprod` return identity values (0/1) instead of missing, and provide an explicit all-NaN-aware reduction wrapper.**

**AI/ML-related:** Yes — loss/metric aggregation with missing values.

### Problem and impact

Masked losses and metric arrays often contain NaN for absent samples. NumPy's
`nansum`/`nanprod` skip NaNs, but when an entire slice is NaN they return the
monoid identity `0` or `1` (rather than missing/NaN), while a non-empty slice
with a true zero/one looks identical. Hidden missing slices can therefore be
counted as zero loss or unit product, silently lowering reported averages or
making masks nonempty. The repair wraps reductions to return an explicit
missing marker (NaN + valid-count/mask) whenever all elements in a slice are
NaN, preserving partial/finite slices exactly.

### Closest prior art and gap

NumPy docs describe `nansum` all-NaN behavior returning 0 and `nanmean` empty
warning; NaN-aware packages provide masked arrays. Bounded search found no
standalone audit/wrapper that executes real NumPy reductions, compares
all-NaN slices against an explicit missing oracle, reports silently finite
identity outputs, and provides verified all-NaN-aware reductions with bypass
semantics.

### MVP

- Generate deterministic 1D/2D/3D arrays with all-NaN, partial-NaN, all-finite
  and `-0.0` slices; execute real NumPy `nansum`, `nanprod`, `nanmean`,
  `nanstd`, `nanvar`, `nanmin`, `nanmax` across axes/keepdims.
- Independent oracle computes per-slice valid counts and expected missing/
  finite outcomes; report exact all-NaN slices where identity/any finite value
  hides missingness.
- Provide `safe_nansum`/`safe_nanprod` (and generic wrapper) returning NaN for
  all-NaN slices or an explicit `(values, valid_counts)` object with dtype/
  shape rules, preserving every partial/finite result; abstain/reject
  unsupported dtypes/functions/objects.
- CLI `nanreduce scan|sum` over JSON arrays; deterministic reports.

### Pre-registered release gate

| Success criterion | Automated verification |
|---|---|
| Execute at least 160 real NumPy reductions over NaN-pattern arrays with independent slice-validity oracle | `reductions.executed >= 160` and `reductions.errors == 0` and `oracle.agreements >= 160` |
| Reproduce at least 60 all-NaN reductions returning silent finite identity values (nansum=0 or nanprod=1) across at least 200 affected slices | `findings.silent_cases >= 60` and `findings.affected_slices >= 200` and `findings.identity_values >= 60` |
| Detect all silent all-NaN identity cases with false alarms <=2% on at least 60 all-finite/partial-NaN controls | `detector.recall == 1.0` and `controls.total >= 60` and `controls.false_positive_rate <= 0.02` |
| Safe reduction marks all all-NaN slices missing and preserves every finite/partial result exactly/shape/order on at least 60 cases, abstaining/rejecting at least 25 unsupported cases | `repair.exact >= 60` and `repair.nonmissing_changed == 0` and `repair.all_nan_marked_missing >= 60` and `abstain.incorrectly_accepted == 0` |

**Kill criteria.** Kill if no silent all-NaN identity reduction is reproduced on
pinned NumPy; if any repair changes a non-all-NaN result/shape; or if an
unsupported dtype/function receives a definitive reduction.

### Machine fit

CPU-only pinned NumPy on tiny synthetic arrays; no model weights, GPU, paid APIs,
or network at runtime.

---

## Implementation and gate-check mapping (added after verbatim copy)

The section above is the pre-registered proposal gate copied verbatim before
implementation. This implementation does not weaken any threshold. The
automated evaluator is `experiments/check_gate.py`; it reruns the deterministic
real-NumPy evidence suite (`nanreduce.evidence.build_evidence_report`), verifies
the checked-in reports match that fresh run, recomputes all observed values
from the evidence rows, and writes `reports/gate.json` fail-closed.

| Gate metric | Evidence source / recomputation |
|---|---|
| `reductions.executed`, `reductions.errors`, `oracle.agreements` | Counted over every case row in `reports/evidence.json`; each row is one real pinned NumPy reduction; errors count rows with an execution/analysis error; `oracle.agreements` counts reductions where every output slice's classification agrees with the independent pure-Python slice-validity oracle. |
| `findings.silent_cases`, `findings.affected_slices`, `findings.identity_values` | Recomputed from row `actual.values` and oracle `expected_missing`/`valid_counts`: silent cases are `nansum`/`nanprod` reductions with at least one all-NaN finite identity output (0/1); affected slices are all all-NaN output slices across all executed reductions; identity values are all-NaN `nansum`/`nanprod` output slices returning 0/1. |
| `detector.recall`, `controls.total`, `controls.false_positive_rate` | Recomputed from `detector.silent` on case rows versus ground-truth silent identity cases and all-finite/partial-NaN/neg-zero cases with zero all-NaN slices. |
| `repair.exact`, `repair.nonmissing_changed`, `repair.all_nan_marked_missing`, `abstain.total`, `abstain.incorrectly_accepted` | Recomputed from `repair.values`/`repair.valid_counts` against `actual.values` and oracle valid counts, plus the `abstain` row list where every unsupported dtype/function/object attempt must be rejected. |

Kill criteria are evaluated locally from the same rows: K1 triggers if no
silent all-NaN identity reduction is reproduced; K2 if any repair changes a
non-all-NaN value, shape or dtype; K3 if any unsupported dtype/function/object
is accepted (definitive result). Missing, malformed, stale or tampered
evidence files (`reports/evidence.json`, `reports/summary.md`,
`reports/findings.md`) make the gate fail closed (`gate_passed: false`,
`fail_closed_triggered: true`, non-zero exit, errors recorded). Evidence
SHA-256 hashes are stored in `reports/gate.json`; `--check` rejects any stale
or tampered evidence or gate file. `tests/test_gate.py` covers freshness,
tamper and missing-evidence fail-closed behavior.
