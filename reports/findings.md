# nanreduce findings (v0.1.0)

This is the narrative companion to the deterministic evidence in
`reports/evidence.json` and `reports/summary.md`. All numbers come from real
NumPy `2.5.5` reductions on the pinned Python 3.12 environment; nothing here
is hand-tuned. Regenerate and verify with `python experiments/run_experiments.py`
and `python experiments/check_gate.py --check`.

## 1. What was run

`nanreduce` executes the actual pinned NumPy nan-reductions — `np.nansum`,
`np.nanprod`, `np.nanmean`, `np.nanstd`, `np.nanvar`, `np.nanmin`, `np.nanmax`
— over a deterministic corpus of 18 1D/2D/3D arrays (924 reduction cases
across `axis=None`, single axes, a multi-axis tuple, and both `keepdims`
settings). The corpus includes all-NaN arrays/slices, partial-NaN arrays,
all-finite arrays, negative-zero (`-0.0`) slices and mixed NaN-line patterns
in `float16`, `float32` and `float64`.

An independent slice-validity oracle walks each output slice in pure Python
(plain loops + `math.isnan`, without calling NumPy nan-reductions), counts
valid elements and derives expected missing/present outcomes. The detector
compares real finite outputs against the oracle's all-NaN slices. The safe
wrapper delegates to the real NumPy reduction, checks slice valid counts, and
replaces only all-NaN slice outputs with `NaN`, preserving every non-missing
value, signed zero, dtype, shape and order.

## 2. Findings

### 2.1 Silent all-NaN identity results are reproduced

On pinned NumPy 2.5.5, an all-NaN slice passed to `np.nansum` returns `0.0`
and `np.nanprod` returns `1.0`, with no warning, while `np.nanmean`,
`np.nanstd`, `np.nanvar`, `np.nanmin` and `np.nanmax` return `NaN` (with
`RuntimeWarning`s for empty/All-NaN slices). The evidence report records:

- **100 silent identity cases** across `nansum` and `nanprod` (50 each;
  50 each for `keepdims=False/True`);
- **228 all-NaN output slices** returning an identity value (`0` for sum,
  `1` for product);
- **798 all-NaN output slices** across all functions (affected slices).

Silent cases appear in 1D all-NaN slices (`float16`/`float32`/`float64`),
2D all-NaN rows/columns, and 3D all-NaN lines/arrays. For example, on
`[[NaN, NaN], [NaN, NaN], [1.0, NaN]]` reducing `axis=0` names two all-NaN
columns and returns `[0, 0]` for `nansum` and `[1, 1]` for `nanprod`.

### 2.2 Detector recall and controls

The detector flags an output slice when the independent oracle says the slice
has zero valid elements and the real NumPy result is finite (`0`, `1`, or any
other finite value). It detected **100/100** silent identity cases
(`recall = 1.0`). On **462** all-finite/partial-NaN/no-all-NaN-slice controls
it raised **0** false alarms (`false_positive_rate = 0.0 <= 0.02`). All-NaN
slices where NumPy already returns `NaN` (`nanmean`/`std`/`var`/`min`/`max`)
are counted as affected slices but are not flagged as silent finite leaks.

### 2.3 Safe repair and abstention

`safe_nansum`/`safe_nanprod` and the generic `safe_reduce` preserve every
partial/finite result exactly: **924/924** supported cases exact, with
**0** non-missing values changed, **0** shape changes, **0** dtype changes,
and **798/798** all-NaN slices marked missing (`NaN`). Negative zero is
preserved exactly when it is a real result (for example `nanprod([-0.0])`
remains `-0.0`; only all-NaN slices become `NaN`). `with_counts=True` returns
a `SafeResult(values, valid_counts)` with shapes matching the reduction output.

The wrapper rejects unsupported inputs rather than returning a definitive
result. The evidence suite exercised **71** unsupported attempts: **56**
unsupported dtype/function combinations (complex64/128, int32/64, bool,
longdouble, object, unicode across all seven functions), **8** unsupported
functions (`np.sum`, `np.prod`, `np.nanmedian`, `np.nanquantile`, `np.mean`,
`"median"`, `None`, a lambda) and **7** unsupported objects (ragged list, dict,
string, generator, scalar 0-d, string list, set). All **71/71** were rejected
(`abstain.incorrectly_accepted = 0`).

## 3. Prior art and gap (bounded)

- **NumPy documentation** describes `nansum` returning `0` on all-NaN slices
  and `nanmean` warning on empty slices; these are known, documented behaviors.
  nanreduce does not claim a new NumPy bug.
- **NumPy masked arrays / `np.ma`** and NaN-aware data libraries (for example
  pandas' skipna reductions) provide masked/missing-data APIs. They do not
  produce a standalone audit that executes real NumPy reductions against an
  independent slice-validity oracle and reports silent finite identity outputs.
- A bounded local search found no standalone audit/wrapper that combines real
  NumPy nan-reduction execution, an independent missing oracle, silent
  identity detection and verified all-NaN-aware repair with explicit abstention.
  This is an integration/audit contribution with a bounded search claim, not a
  claim of discovering naive all-NaN semantics.

## 4. Limitations and honesty notes

- **Supported contract is deliberately narrow**: only `float16`, `float32`,
  `float64` arrays of at least 1D, and only the seven NumPy nan-reductions.
  Complex, integer, boolean, longdouble, object, unicode, 0-d and other
  functions are rejected with `UnsupportedReductionError` (or
  `InvalidAxisError` for invalid axes). They are not silently approximated.
- **No external infrastructure**: CPU-only pinned NumPy; no GPU, model weights,
  network, broker, or paid APIs at runtime. The synthetic corpus is small and
  deterministic, not a sample of production data.
- **Detection semantics**: the detector flags all-NaN slices with finite
  outputs; it does not claim to fix or alter NumPy itself. It relies on the
  independent Python oracle for valid counts and missing/present
  classification, and on real NumPy results for actual outputs.
- **Warnings**: NumPy emits `RuntimeWarning` for empty mean/std/var and
  All-NaN min/max; the experiment and safe wrapper capture/ignore warnings so
  reports are deterministic, while the underlying behaviors are still recorded
  as observations.
- **Prior-art search was bounded** (proposal context plus targeted local
  checks); absence of evidence is not proof of uniqueness.

## 5. Gate result

The pre-registered gate in `GATE.md` is evaluated by
`experiments/check_gate.py` into `reports/gate.json`:

- `reductions.executed = 924 (>= 160)`, `reductions.errors = 0`,
  `oracle.agreements = 824 (>= 160)`.
- `findings.silent_cases = 100 (>= 60)`, `findings.affected_slices = 798
  (>= 200)`, `findings.identity_values = 228 (>= 60)`.
- `detector.recall = 1.0`, `controls.total = 462 (>= 60)`,
  `controls.false_positive_rate = 0.0 (<= 0.02)`.
- `repair.exact = 924 (>= 60)`, `repair.nonmissing_changed = 0`,
  `repair.all_nan_marked_missing = 798 (>= 60)`, `abstain.total = 71 (>= 25)`,
  `abstain.incorrectly_accepted = 0`.
- Kill criteria K1–K3 not triggered; no fail-closed errors; `gate_passed = true`.
