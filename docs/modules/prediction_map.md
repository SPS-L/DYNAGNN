# `prediction_map.py`

Optional **component-level** Plotly map written by `DYNAGNN.py --with-map COORDS_JSON`.

## Used by

- `DYNAGNN.py` (when `--with-map` is given a coordinates JSON)

## Output

One HTML file per scenario:

```text
<case-dir>/dynagnn_output/scenario_<id>/map.html
```

Buses are coloured from `prediction_voltage.csv`, generators from `prediction_spower.csv`. Loads stay gray (no class). The resolved event node or line/transformer is highlighted.

The figure matches the component-level layout used by the Nordic true-vs-pred schematic: substation anchors, vertical voltage-level stacks, load/generator stubs.

## Coordinates JSON (`--with-map`)

`--with-map path/to/coords.json` is required to draw the map. Keys must be **IIDM substation ids**. Each entry supplies a plot position:

```json
{
  "_comment": "ignored",
  "S_4011": {"latitude": 10.0, "longitude": 2.6},
  "S_1013": {"y": 9.2, "x": 4.6}
}
```

Accepted position keys: `latitude` / `lat` / `y` and `longitude` / `lon` / `x`. Extra fields are ignored. Plot `x` is longitude, `y` is latitude (geographic **or** schematic; Nordic is schematic). `S_4011` matches graph id `4011` and the reverse.

Nordic one-line file: [`tools/nordic_substations_coordinates.json`](../../tools/nordic_substations_coordinates.json).

```bash
python3 DYNAGNN.py --case-dir ... --events-csv ... \
  --with-map tools/nordic_substations_coordinates.json
```

## Main API

| Function | Description |
|----------|-------------|
| `ensure_plotly()` | Fail fast if Plotly is not installed |
| `load_substation_coords(path)` | Parse a coordinates JSON |
| `resolve_substation_coords(...)` | Load and check the JSON against graph substations |
| `prepare_component_map_layout(...)` | Place nodes/edges once per operating point |
| `write_scenario_prediction_map(...)` | Colour the layout from the two prediction CSVs and write `map.html` |

## Dependency

- **plotly** — interactive HTML (`pip install plotly`; also in `requirements.txt`)

## Related modules

- [`src/inference.md`](../src/inference.md), [`graph_construction`](graph_construction.md)
