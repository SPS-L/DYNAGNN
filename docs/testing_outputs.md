# Testing Output Layout

Reference for what test evaluation writes under:

- `data/training/<study_name>/<task>/test_outputs/`

Tasks are `voltage` and `spower`.

## Files written

- `test_metrics.json`
- `test_predictions.csv`
- `test_per_class_metrics.csv`
- `test_activity_subset_per_class_metrics.csv`
- `test_confusion_matrix.csv`
- `test_error_offset_distribution.csv`
- `test_error_offset_by_true_class.csv`
- `test_under_over_by_true_class.csv`
- `test_under_over_summary.csv`

## Decoder convention

Three decode paths are produced internally:

- `class`
- `gated`
- `log_kpi`

One is selected as `selected_output` for reporting/deployment.

In `test_metrics.json`:

- `full_class` corresponds to `full_class_<selected_output>`
- `activity_subset` corresponds to `activity_<selected_output>`

## `test_metrics.json` schema

Top-level keys:

- `selected_output`
- `full_class`
- `activity_subset`

### `full_class`

Metrics over all supervised labels (`0..num_classes-1`, including the flag class).

Includes:

- `total`, `correct`
- `accuracy`, `balanced_accuracy`, `macro_f1`, `weighted_f1`
- `within_one_accuracy`
- `mae`, `rmse`, `mean_signed_error`
- `under_count`, `under_rate`, `over_count`, `over_rate`
- `under_gt1_count`, `under_gt1_rate`, `over_gt1_count`, `over_gt1_rate`
- `under_gt2_count`, `over_gt2_count`
- `class_correct`, `class_accuracy`, `class_precision`, `class_recall`, `class_f1`
- `class_support`, `class_predicted`
- `error_offset_count`, `error_offset_rate`
- `confusion_matrix`
- `selection_score`

Scenario-level metrics are attached to full-class decode views
(`full_class_class`, `full_class_gated`, `full_class_log_kpi`) and therefore
appear in:

- `full_class` inside `test_metrics.json` (selected decode view)
- `selected_test_full_class` in returned training summaries

Keys:

- `avg_scenario_macro_f1`
- `p10_scenario_macro_f1`
- `n_scenarios`

Definition:

- Scenario = one unique `(operating_point, contingency)` pair.
- For each decode view, compute macro-F1 per scenario from that scenario confusion matrix.
- Report mean and 10th percentile across scenarios.

### `activity_subset`

Same metric keys as `full_class`, but computed on the activity-focused subset view for `activity_<selected_output>`.

## `test_predictions.csv` columns

Base columns:

- `operating_point`
- `contingency`
- `node_token`
- `true_class`
- `class_prediction`
- `gated_prediction`
- `log_kpi_prediction`
- `class_error_offset`
- `gated_error_offset`
- `log_kpi_error_offset`
- `class_probability_0 ... class_probability_<C-1>`

Added before final write:

- `selected_prediction`
- `selected_error_offset`

## Other CSV outputs

- `test_per_class_metrics.csv`: per-class rows from `full_class`
- `test_activity_subset_per_class_metrics.csv`: per-class rows from `activity_subset`
- `test_confusion_matrix.csv`: confusion matrix of `full_class` (rows=true, cols=pred)
- `test_error_offset_distribution.csv`: global `(pred - true)` distribution
- `test_error_offset_by_true_class.csv`: offset distribution by true class
- `test_under_over_by_true_class.csv`: under/over/exact by true class
- `test_under_over_summary.csv`: compact under/over summary from `full_class`
