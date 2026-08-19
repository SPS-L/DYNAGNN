# `src/training.py`

End-to-end **pair-aware GINE training**: build a shared PyG dataset (voltage + spower labels), append electrical-distance features, attach pair-aware targets, train/val/test split, scaler fitting, independent Optuna studies per task, and deployment checkpoint export.

## Invoked by

- `main.py` (fifth pipeline stage)

## Inputs

| Source | Content |
|--------|---------|
| `data/Dataset/Dataset_Voltage.csv`, `Dataset_Spower.csv` | Class labels (`0 … num_classes−1`) |
| `data/Dataset/train_val_test_split.csv` | Train/validation/test split (built by `split`) |
| `data/KPI/KPI_voltage.csv`, `KPI_spower.csv` | Raw KPI values (for log-KPI regression targets) |
| `data/op_graphs/*.pt` | Graph structure and metadata |
| `data/op_electric_distance/*.csv` | `dz_fault` feature |
| `config.yaml` | `training.*` (incl. `pair_aware`), `optuna.*`, `model.num_classes`, `kpi.class_bins.*.cuts`, `network.country_filter` |

## Outputs

| Path | Content |
|------|---------|
| `data/model/<study_name>/x_scaler.pkl`, `edge_attr_scaler.pkl` | Feature scalers (train-fit only) |
| `data/model/<study_name>/voltage_best_model.pt`, `spower_best_model.pt` | Deployment checkpoints |
| `data/model/<study_name>/voltage_best_hparams.json`, `spower_best_hparams.json` | Checkpoint metadata (hparams, vocabs, cuts, …) |
| `data/model/<study_name>/training_summary.json` | Best-trial summary for both tasks |
| `data/training/<study_name>/voltage/`, `…/<study_name>/spower/` | Per-task Optuna SQLite/CSV, `optuna_trials/trial_N/` (incl. mid-trial `resume.pt`), `test_outputs/` (`test_predictions.csv`, `test_node_predictions.csv`, metrics), and `plots/` (`optuna.study_name`). `loss_curve.png` is one multi-subplot figure (total + classification / regression / gate / ordinal; train blue / val orange) from the best trial’s `history.csv` via [`training_plots`](../modules/training_plots.md). Exact `test_outputs` layout (including scenario macro-F1 mean/P10) is in [`testing_outputs.md`](../testing_outputs.md). |

## Main entry point

| Function | Description |
|----------|-------------|
| `main()` | Full training flow (shared graph build → voltage Optuna → spower Optuna) |

## Flow (summary)

1. Load class-label datasets and the split CSV (must already exist from dataset construction).
2. Build shared `graph_dataset` with `y_voltage` / `y_spower` masks; resolve each row’s **Contingency** on the graph and set `fault_on` (see [Event lookup](#event-lookup-and-fault_on-placement)).
3. Append log electrical distance from fault to each node (`dz_fault`).
4. Attach pair-aware tensors via `attach_pair_aware_targets()`: shared node/contingency vocabularies, event masks, log-KPI targets.
5. Fit feature scalers on the **train** split only; scale all splits.
6. `run_voltage_training()` then `run_spower_training()` — each runs its own Optuna study maximizing the validation [selection score](#training-selection-score), then **retrains** the winning hparams on train+val for `best_epoch` epochs and evaluates that model on the held-out test set. Studies are independent: a crash mid-Spower does not undo a finished Voltage study (see [Mid-trial Optuna resume](#mid-trial-optuna-resume)).

Set `model.num_classes` to **`len(cuts) + 2`** (must be >= 2): `len(cuts)` KPI activity classes plus one flag class (disconnected/controlled). The pipeline validates `len(kpi.class_bins.<task>.cuts) == num_classes - 2`.

## Model (pair-aware residual GINE)

DYNAGNN uses one model family: **`PairAwareGINE`** (`modules/pair_aware_gine.py`). There is no architecture selector and no legacy GAT-CORAL path.

The model predicts activity classes **directly** (`0 … num_classes−1`) and uses:

- residual edge-aware **GINE** message passing;
- concatenation of the initial node representation and all GINE-layer outputs (jumping knowledge);
- **target-component** and **contingency** identity embeddings;
- event encoding and explicit target–contingency pair interactions;
- graph mean/max context;
- a multi-class head, a class-0 (inactive) gate, and an auxiliary log-KPI regression head.

Operating-point information enters through node/edge electrical features and graph-level pooling. A separate OP-context encoder is **not** used.

Task entry points:

- [`voltage_training`](../modules/voltage_training.md) → buses (`bus_node_mask`)
- [`spower_training`](../modules/spower_training.md) → generators (`gen_node_mask`)

Both call [`pair_aware_training.run_task_training()`](../modules/pair_aware_training.md).

### Loss (fixed under `training.pair_aware`)

| Weight key | Role |
|------------|------|
| `classification_weight` | Cross-entropy over all configured classes |
| `regression_weight` | Smooth L1 on standardized log-KPI (finite KPI targets only; flag class has none) |
| `inactive_gate_weight` | BCE gate for class 0 vs active |
| `ordinal_weight` | Ordinal CDF consistency on class logits |

Also fixed: `class_weight_mode`, `inactive_gate_pos_weight_mode`, `inactive_gate_threshold`, `epsilon`, `selection_output` (`auto` / `class` / `gated` / `log_kpi`), and `selection_score.*`.

### Optuna (`optuna.hparams`)

Tunable capacity and optimizer settings only:

`hidden_dim`, `node_id_dim`, `contingency_id_dim`, `type_dim`, `pair_dim`, `num_gnn_layers`, `decoder_hidden_dim`, `dropout`, `lr`, `weight_decay`.

Voltage and Spower each get an independent Optuna study named `<study_name>__pair_aware_<task>` (e.g. `nordic_v1__pair_aware_voltage`). Artifacts are stored under `data/training/<study_name>/<task>/` and `data/model/<study_name>/`.

Each task uses Optuna `study.optimize(objective, n_trials=...)` (pruned trials count toward `n_trials`). Re-entering the training stage first finishes any incomplete on-disk `trial_*` from mid-epoch `resume.pt`, then asks only for the remaining trials so the study does not grow by another full `n_trials`.

## Mid-trial Optuna resume

Training is single-process (no parallel Optuna workers). After every epoch, each active trial writes `data/training/<study_name>/<task>/optuna_trials/trial_N/resume.pt` (model, optimizer, scheduler, history, best validation state). On restart of the same task:

1. Incomplete `trial_*` folders with `resume.pt` continue the **same** Optuna trial number from the next epoch (not FAIL’d into a new trial).
2. Then `study.optimize` asks for the remaining trials until the study has `n_trials` total (Optuna semantics; pruned counts).
3. Voltage and Spower keep separate SQLite DBs and trial trees, so resume is **per task**.

Example: Voltage already complete; Spower killed at trial 3 / epoch 23 → Spower resumes trial 3 from epoch 24; Voltage is left alone.

The final train+val retrain under `…/<task>/final_retrain/` uses the same `resume.pt` mechanism if interrupted. Details: [`pair_aware_training.md`](../modules/pair_aware_training.md#mid-trial-resume).

## Event lookup and `fault_on` placement

For each **Contingency** (dataset column 2), `_find_event_location` resolves a graph location and sets `fault_on = 1.0`. Inference uses the same rules — see [`inference.md`](inference.md#event-lookup-and-fault_on-placement).

| Event id matches | Location | `fault_on` set on |
|----------------|----------|-------------------|
| Node `id` (voltage level) | node | `data.x[..., fault_on]` |
| `busbarSectionIds` entry (NODE_BREAKER) | node | `data.x[..., fault_on]` |
| `busIds` entry (BUS_BREAKER) | node | `data.x[..., fault_on]` |
| Edge `id` (line, transformer, HVDC, connection, …) | edge | `data.edge_attr[..., fault_on]` on **both** directed half-edges |

Edge endpoint fields (`bus1`, `bus2` in edge metadata) are **not** used for event resolution — only equipment **edge `id`**.

Ids are matched exactly when possible, then via canonical normalization and safe substring fallbacks.

## Training selection score

Per-epoch checkpoints and the winning Optuna trial maximize:

```text
score = w_ba·balanced_accuracy + w_f1·macro_f1 + w_acc·accuracy + w_w1·within_one_accuracy
```

with weights from `training.pair_aware.selection_score` (`balanced_accuracy_weight` / `macro_f1_weight` / `accuracy_weight` / `within_one_weight`; defaults `0.40 / 0.30 / 0.20 / 0.10`). Computed on validation predictions for the configured multi-class task. The score is **not** backpropagated; gradients come from the multi-term pair-aware loss only.

`selection_output` chooses which decoding path is scored when set to `auto` (best among `class` / `gated` / `log_kpi` on validation) or a fixed mode.

## Final train+val retrain

After Optuna, the deployment checkpoint is **not** the winning trial’s train-only weights. The best hparams and decode path are used to retrain on **train+val** for exactly the trial’s `best_epoch` epochs. That model is saved as `<task>_best_model.pt` and scored on test. Optuna SQLite/CSV and the train/val loss/score plots still come from the best trial’s `history.csv` (`loss_curve.png` = one multi-subplot PNG; see [`training_plots`](../modules/training_plots.md)).

## Related modules

- [`pair_aware_gine`](../modules/pair_aware_gine.md), [`pair_aware_training`](../modules/pair_aware_training.md), [`training_plots`](../modules/training_plots.md), [`voltage_training`](../modules/voltage_training.md), [`spower_training`](../modules/spower_training.md)
- [`graph_construction`](../modules/graph_construction.md), [`electric_distance`](../modules/electric_distance.md)
