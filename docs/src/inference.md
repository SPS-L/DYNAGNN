# `DYNAGNN.py`

**Inference** on a single operating point: optional Dynawo initialization, graph build, per-scenario fault injection, and pair-aware GINE voltage / spower predictions.

Not part of `main.py`; run standalone after training.

For **scenario `.dsl` → IIDM model reduction** (switch retention), use the separate **`AMS/`** / **`dynagnn-ams`** package instead — see [`AMS/README.md`](../../AMS/README.md). `DYNAGNN.py` exports prediction CSVs; AMS updates the IIDM in place.

## Command

```bash
python3 DYNAGNN.py --case-dir /path/to/operating_point --events-csv /path/to/events.csv
python3 DYNAGNN.py --case-dir /path/to/operating_point --events-csv /path/to/events.csv \
  --with-map tools/nordic_substations_coordinates.json
```

`--with-map` is omitted by default. When a coordinates JSON is passed, each scenario folder also gets a component-level `map.html` coloured by the two prediction CSVs (see [`prediction_map`](../modules/prediction_map.md)). For the bundled Nordic case use [`tools/nordic_substations_coordinates.json`](../../tools/nordic_substations_coordinates.json).

## Inputs

| Source | Content |
|--------|---------|
| `--case-dir` | One OP folder (IIDM, `.dyd`, `.jobs`, …) |
| `--events-csv` | One row per scenario (see below) |
| `--with-map` | Optional path to a substation coordinates JSON. Writes `map.html` in each `scenario_<id>/` folder |
| `config.yaml` | `data.path`, `model.num_classes`, `network.country_filter`, `inference.initialization_duration`, `dynawo.path` |
| `<data.path>/model/<study_name>/` | `voltage_best_model.pt`, `spower_best_model.pt`, scalers (`optuna.study_name`) |

## `events.csv`

| Column | Description |
|--------|-------------|
| `scenario_id` | Integer label (output subfolder `scenario_<id>/`) |
| `Event` | Fault component id on the graph |

Accepted column names for the event field (case-insensitive): `Event`, `event`, `component`, `component_name`, `contingency`, `event_id`.

Use the **same id namespace** as training: `contingencies.csv` **Fault name** and column 2 of `Dataset_Voltage.csv` / `Dataset_Spower.csv`.

Example:

| scenario_id | Event |
|-------------|-------|
| `1` | `<fault_component_id_1>` |
| `2` | `<fault_component_id_2>` |

## `--with-map` coordinates JSON

Optional. Omit `--with-map` to skip the map. Pass a JSON path to write `scenario_<id>/map.html` (component-level graph coloured by the two prediction CSVs).

Nordic example file: [`tools/nordic_substations_coordinates.json`](../../tools/nordic_substations_coordinates.json).

```bash
python3 DYNAGNN.py --case-dir /path/to/operating_point --events-csv /path/to/events.csv \
  --with-map tools/nordic_substations_coordinates.json
```

**Schema** — object keyed by **IIDM substation id** (same ids as in the case `.xiidm` / `.iidm`). Each value is an object with a plot position:

| Field | Required | Notes |
|-------|----------|--------|
| `latitude` or `lat` or `y` | yes | Vertical plot coordinate |
| `longitude` or `lon` or `x` | yes | Horizontal plot coordinate |
| other keys (`area`, …) | no | Ignored |
| keys starting with `_` (e.g. `_comment`) | — | Ignored |

Plot uses `x = longitude`, `y = latitude`. Values may be geographic lat/lon **or** schematic one-line coordinates (Nordic uses schematic numbers in those fields, not real geography). At least one JSON key must match a substation on the graph (`S_4011` also matches `4011` and vice versa).

```json
{
  "_comment": "optional; ignored",
  "S_4011": {"latitude": 10.0, "longitude": 2.6},
  "S_4012": {"latitude": 8.4, "longitude": 2.6},
  "S_1013": {"y": 9.2, "x": 4.6}
}
```

GeoJSON `FeatureCollection` is also accepted (`properties.station_code` / `code` / `id` plus lat/lon). Full Nordic file and layout notes: [`prediction_map`](../modules/prediction_map.md), [`tools/README.md`](../../tools/README.md).

## Outputs

Under `<case-dir>/dynagnn_output/`:

| Path | Content |
|------|---------|
| `electrical_distance.csv` | Pairwise electrical distances for this case |
| `scenario_<id>/prediction_voltage.csv` | Bus-level predicted severity class (one class per component) |
| `scenario_<id>/prediction_spower.csv` | Generator-level predicted severity class (one class per component) |
| `scenario_<id>/map.html` | Component-level predicted-class graph (**only** with `--with-map COORDS_JSON`) |

## Flow (summary)

1. Optional **initialization** when `inference.initialization_duration` > 0 (updates IIDM in place).
2. Compute **electrical distance** CSV from the case IIDM.
3. **Build graph** (`graph_construction.build_graph`, compact).
4. Load **scalers** and **pair-aware GINE** checkpoints from `<data.path>/model/<study_name>/` (`optuna.study_name` in `config.yaml`).
5. For each `events.csv` row: clone the base graph, resolve the event, set `fault_on`, append `dz_fault`, scale features, attach node/contingency tokens and event masks from the checkpoint vocabularies, run voltage and spower forward passes, decode to one class per target component.
6. If `--with-map COORDS_JSON`: write `scenario_<id>/map.html` from the two prediction CSVs (component-level schematic; see [`prediction_map`](../modules/prediction_map.md)).

Decoding follows the checkpoint’s `selected_output` (`class`, `gated`, or `log_kpi`). The flag class is learned by the model — there is no deterministic post-hoc override from disconnection flags at inference time.

## Event lookup and `fault_on` placement

Each scenario’s **Event** id is resolved on the graph via `event_lookup` (built from graph metadata). `_find_event_location` returns a location; `_inject_single_event_fault` sets `fault_on = 1.0`:

| Event id matches | Location | `fault_on` set on |
|----------------|----------|-------------------|
| Node `id` (voltage level) | node | `data.x[..., fault_on]` |
| `busbarSectionIds` entry (NODE_BREAKER) | node | `data.x[..., fault_on]` |
| `busIds` entry (BUS_BREAKER) | node | `data.x[..., fault_on]` |
| Edge `id` (line, transformer, HVDC, connection, …) | edge | `data.edge_attr[..., fault_on]` on **both** directed half-edges |

Edge endpoint fields (`bus1`, `bus2` in edge metadata) are **not** used for event resolution — only equipment **edge `id`**.

Ids are matched exactly when possible, then via canonical normalization and safe substring fallbacks. If the id is not found, inference raises an error for that scenario.

After `fault_on` is set, **log electrical distance** (`dz_fault`) is appended from the fault anchors to every node, then the same scalers as training are applied before the model forward pass.

Training uses the same lookup and fault rules — see [`training.md`](training.md#event-lookup-and-fault_on-placement).

## Related modules

- [`pair_aware_inference`](../modules/pair_aware_inference.md), [`pair_aware_gine`](../modules/pair_aware_gine.md)
- [`prediction_map`](../modules/prediction_map.md) (`--with-map COORDS_JSON`)
- [`graph_construction`](../modules/graph_construction.md), [`electric_distance`](../modules/electric_distance.md), [`initialization`](../modules/initialization.md), [`dynawo_runner`](../modules/dynawo_runner.md)
