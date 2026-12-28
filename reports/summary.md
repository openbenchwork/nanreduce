# nanreduce evidence summary

Pinned NumPy: `2.5.5`; corpus arrays: 18; reduction cases: 924.

## Gate metrics (recomputed from evidence rows)

| Metric | Value |
|---|---:|
| `reductions.executed` | 924 |
| `reductions.errors` | 0 |
| `oracle.agreements` | 824 |
| `findings.silent_cases` | 100 |
| `findings.affected_slices` | 798 |
| `findings.identity_values` | 228 |
| `detector.recall` | 1.0 |
| `detector.silent_cases` | 100 |
| `detector.detected_silent_cases` | 100 |
| `controls.total` | 462 |
| `controls.false_positives` | 0 |
| `controls.false_positive_rate` | 0.0 |
| `repair.exact` | 924 |
| `repair.nonmissing_changed` | 0 |
| `repair.all_nan_marked_missing` | 798 |
| `repair.shape_changed` | 0 |
| `repair.dtype_changed` | 0 |
| `abstain.total` | 71 |
| `abstain.rejected` | 71 |
| `abstain.incorrectly_accepted` | 0 |

## Corpus

| Array | Role | Shape | Dtype | Description |
|---|---|---|---|---|
| `1d_all_nan_f64` | all_nan | [3] | `float64` | 1D all-NaN float64 slice |
| `1d_all_nan_f32` | all_nan | [2] | `float32` | 1D all-NaN float32 slice |
| `1d_all_nan_f16` | all_nan | [2] | `float16` | 1D all-NaN float16 slice |
| `1d_partial_nan_f64` | partial_nan | [3] | `float64` | 1D partial-NaN slice with finite elements |
| `1d_all_finite_f64` | all_finite | [3] | `float64` | 1D all-finite slice with positive/negative/zero values |
| `1d_neg_zero_f64` | neg_zero | [2] | `float64` | 1D negative-zero slice |
| `2d_all_nan_f64` | all_nan | [3, 4] | `float64` | 2D all-NaN array |
| `2d_mixed_nan_f64` | mixed_nan | [5, 6] | `float64` | 2D array with two all-NaN rows and two all-NaN columns |
| `2d_mixed_nan_f32` | mixed_nan | [4, 5] | `float32` | 2D float32 array with all-NaN row and columns |
| `2d_all_finite_f32` | all_finite | [3, 4] | `float32` | 2D all-finite float32 array |
| `2d_partial_nan_f64` | partial_nan | [4, 5] | `float64` | 2D partial-NaN array with no all-NaN row or column |
| `2d_neg_zero_f64` | neg_zero | [3, 3] | `float64` | 2D negative-zero array with finite and partial-NaN cells |
| `3d_all_nan_f64` | all_nan | [2, 3, 2] | `float64` | 3D all-NaN array |
| `3d_mixed_nan_f64` | mixed_nan | [4, 5, 6] | `float64` | 3D array with all-NaN lines along each axis plus -0.0 cell |
| `3d_mixed_nan_f32` | mixed_nan | [3, 4, 5] | `float32` | 3D float32 array with all-NaN lines along each axis |
| `3d_all_finite_f64` | all_finite | [2, 3, 4] | `float64` | 3D all-finite float64 array |
| `3d_partial_nan_f64` | partial_nan | [3, 4, 5] | `float64` | 3D partial-NaN array with no all-NaN line |
| `3d_neg_zero_f64` | neg_zero | [2, 2, 3] | `float64` | 3D negative-zero array with finite/NaN cells and no all-NaN line |

## Unsupported / abstain cases

Total: 71; rejected: 71; incorrectly accepted: 0.

All values above are deterministic functions of the checked-in rows in `reports/evidence.json`; regenerate with `python experiments/run_experiments.py`.
