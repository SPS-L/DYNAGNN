# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Sustainable Power Systems Laboratory (https://sps-lab.org/)
# Part of DYNAGNN: component-level predicted-class map (Plotly HTML)
"""Component-level predicted-class map for ``DYNAGNN.py --with-map COORDS_JSON``.

Writes ``map.html`` next to ``prediction_voltage.csv`` / ``prediction_spower.csv``.
Buses are coloured from the voltage CSV, generators from the spower CSV.
Loads stay gray. The event site is highlighted from the resolved graph location.
"""
from __future__ import annotations

import json
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import pandas as pd

CLASS_COLORS: Dict[int, str] = {
    0: "#0000ff",
    1: "#3366ff",
    2: "#33b3ff",
    3: "#66d933",
    4: "#ffd633",
    5: "#ff0000",
}
MISSING_COLOR = "#9e9e9e"
LOAD_COLOR = "#bdbdbd"
EVENT_EDGE_COLOR = "#c000c0"
EVENT_MARKER_COLOR = "#9e9e9e"
EDGE_COLOR = "#888888"
CONNECTION_COLOR = "#c0c0c0"
EDGE_WIDTH = 2.2
EDGE_OPACITY = 1.0
TRANSFORMER_MARKER_SIZE = 7
TRANSFORMER_MARKER_COLOR = "#666666"

FIG_WIDTH = 1400
FIG_HEIGHT = 1000
FIG_MARGIN = dict(l=40, r=210, t=80, b=40)
FIG_LEGEND = dict(
    orientation="v",
    x=1.02,
    y=1.0,
    xanchor="left",
    yanchor="top",
    bgcolor="rgba(255,255,255,0.92)",
    bordercolor="#dddddd",
    borderwidth=1,
    itemsizing="constant",
    tracegroupgap=4,
)


def ensure_plotly() -> None:
    try:
        import plotly.graph_objects  # noqa: F401
        import plotly.io  # noqa: F401
    except ModuleNotFoundError as e:
        raise SystemExit(
            "Missing dependency: 'plotly' (required for --with-map). "
            "Install with: pip install plotly"
        ) from e


def _normalize_key(value: object) -> str:
    return str(value).strip()


def color_for_class(cls: Optional[int], max_class: int) -> str:
    if cls is None or cls < 0 or cls > max_class:
        return MISSING_COLOR
    return CLASS_COLORS.get(int(cls), MISSING_COLOR)


def resolve_coord(
    substation_id: str,
    coords: Mapping[str, Tuple[float, float]],
) -> Optional[Tuple[float, float]]:
    """Return ``(x, y)`` = ``(longitude, latitude)`` for a substation id."""
    if substation_id in coords:
        return coords[substation_id]
    if substation_id.startswith("S_") and substation_id[2:] in coords:
        return coords[substation_id[2:]]
    dotted = f"S_{substation_id}" if not substation_id.startswith("S_") else None
    if dotted and dotted in coords:
        return coords[dotted]
    return None


def load_substation_coords(json_path: Path) -> Dict[str, Tuple[float, float]]:
    """Load substation schematic/geo coords.

    Accepts either ``latitude``/``longitude`` or ``y``/``x`` keys.
    Returns ``{id: (x, y)}`` with ``x=longitude`` / ``y=latitude``.
    """
    coords: Dict[str, Tuple[float, float]] = {}
    with json_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    entries: List[Tuple[str, dict]] = []
    if isinstance(data, dict) and "features" not in data:
        entries = [(str(code), entry) for code, entry in data.items() if isinstance(entry, dict)]
    else:
        for feat in data.get("features", []):
            props = feat.get("properties", {})
            code = props.get("station_code") or props.get("code") or props.get("id")
            if code:
                entries.append((str(code), props))

    for code, entry in entries:
        if code.startswith("_"):
            continue
        lat = entry.get("latitude", entry.get("lat", entry.get("y")))
        lon = entry.get("longitude", entry.get("lon", entry.get("x")))
        if lat is not None and lon is not None:
            coords[code] = (float(lon), float(lat))

    if not coords:
        raise FileNotFoundError(f"No coordinates found in {json_path}")
    return coords


def _graph_substation_ids(metadata: Mapping[str, Any]) -> Set[str]:
    ids: Set[str] = set()
    for raw in (metadata.get("node_metadata") or {}).values():
        if not isinstance(raw, Mapping):
            continue
        sub = str(raw.get("substationId", "") or "").strip()
        if sub:
            ids.add(sub)
    return ids


def _coords_overlap(coords: Mapping[str, Tuple[float, float]], substations: Set[str]) -> bool:
    if not coords or not substations:
        return False
    for sub in substations:
        if resolve_coord(sub, coords) is not None:
            return True
    return False


def resolve_substation_coords(
    *,
    coords_path: Path,
    metadata: Mapping[str, Any],
) -> Tuple[Dict[str, Tuple[float, float]], str]:
    """Load substation coordinates from the JSON given to ``--with-map``."""
    path = Path(coords_path)
    if not path.exists():
        raise FileNotFoundError(f"--with-map coordinates not found: {path}")
    coords = load_substation_coords(path)
    if not _coords_overlap(coords, _graph_substation_ids(metadata)):
        raise ValueError(
            f"No substation ids from the graph match coordinates in {path}. "
            "JSON keys should be IIDM substation ids (latitude/longitude or x/y)."
        )
    return coords, str(path)


def load_prediction_class_map(csv_path: Path) -> Dict[str, int]:
    if not csv_path.exists():
        return {}
    df = pd.read_csv(csv_path)
    name_col = None
    class_col = None
    col_map = {str(c).strip().lower(): c for c in df.columns}
    for key in ("component_name", "component", "id", "name"):
        if key in col_map:
            name_col = col_map[key]
            break
    for key in ("predicted_class", "predicted_kpi_class", "class", "prediction"):
        if key in col_map:
            class_col = col_map[key]
            break
    if name_col is None or class_col is None:
        raise ValueError(
            f"{csv_path} must contain component_name and predicted_class columns "
            f"(got {list(df.columns)})"
        )
    out: Dict[str, int] = {}
    for _, row in df.iterrows():
        name = _normalize_key(row[name_col])
        if not name:
            continue
        try:
            out[name] = int(row[class_col])
        except (TypeError, ValueError):
            continue
    return out


def _index_to_info(metadata: Mapping[str, Any]) -> Dict[int, dict]:
    node_metadata = metadata.get("node_metadata", {}) or {}
    out: Dict[int, dict] = {}
    if not isinstance(node_metadata, Mapping):
        return out
    for node_key, raw in node_metadata.items():
        if not isinstance(raw, Mapping):
            continue
        idx = raw.get("index")
        if idx is None:
            continue
        idx_i = int(idx)
        out[idx_i] = {
            "index": idx_i,
            "id": str(raw.get("id", "")).strip() or str(node_key).strip(),
            "type": str(raw.get("type", "")).lower(),
            "substationId": str(raw.get("substationId", "") or ""),
            "voltageLevelId": str(raw.get("voltageLevelId", "")).strip(),
        }
    return out


def event_highlight_from_location(
    data,
    metadata: Mapping[str, Any],
    *,
    loc_type: str,
    loc_idx: int,
    loc_id: str,
) -> Tuple[str, List[int], List[Tuple[int, int]], str, List[str], List[str]]:
    """Return fault_type, event nodes, event edges, static_id, node labels, substations."""
    info = _index_to_info(metadata)
    event_nodes: List[int] = []
    event_edges: List[Tuple[int, int]] = []
    fault_type = "unknown"
    loc_type = str(loc_type).strip().lower()
    loc_idx = int(loc_idx)
    static_id = str(loc_id).strip()

    if loc_type == "node":
        node = info.get(loc_idx, {})
        fault_type = str(node.get("type") or "bus")
        event_nodes = [loc_idx]
    elif loc_type == "edge":
        edge_index = data.edge_index
        if 0 <= loc_idx < int(edge_index.shape[1]):
            src = int(edge_index[0, loc_idx].item())
            dst = int(edge_index[1, loc_idx].item())
            event_edges = [tuple(sorted((src, dst)))]
        edge_meta = metadata.get("edge_metadata", []) or []
        if isinstance(edge_meta, list) and 0 <= loc_idx < len(edge_meta) and isinstance(edge_meta[loc_idx], Mapping):
            fault_type = str(edge_meta[loc_idx].get("type") or "line").lower()
        else:
            fault_type = "line"

    labels: List[str] = []
    for idx in event_nodes:
        if idx in info:
            labels.append(info[idx]["id"])
    if fault_type in {"line", "transformer"} and event_edges and not labels:
        for a, b in event_edges[:1]:
            for idx in (a, b):
                if idx in info:
                    labels.append(info[idx]["id"])

    subs: List[str] = []
    seen: Set[str] = set()
    idxs = list(event_nodes)
    for a, b in event_edges:
        idxs.extend([a, b])
    for idx in idxs:
        sub = str(info.get(idx, {}).get("substationId") or "")
        if sub and sub not in seen:
            seen.add(sub)
            subs.append(sub)
    return fault_type, event_nodes, event_edges, static_id, labels, subs


def format_event_title_bit(
    contingency: str,
    *,
    fault_type: str,
    static_id: str,
    event_subs: Sequence[str] = (),
    event_node_labels: Sequence[str] = (),
) -> str:
    fault = _normalize_key(contingency)
    if fault_type == "line" and len(event_subs) >= 2:
        sub_txt = "–".join(s.replace("S_", "") for s in event_subs)
        return f"event line {sub_txt} [{fault}]"
    if fault_type == "transformer" and event_node_labels:
        return f"event transformer {'–'.join(event_node_labels)} [{fault}]"
    if fault_type == "transformer" and event_subs:
        return f"event transformer {'–'.join(s.replace('S_', '') for s in event_subs)} [{fault}]"
    if event_node_labels:
        label = "–".join(event_node_labels)
        if fault_type == "generator" and static_id and static_id != fault:
            return f"event {label} [{fault}→{static_id}]"
        return f"event {label} [{fault}]"
    if event_subs:
        sub_txt = "–".join(s.replace("S_", "") for s in event_subs)
        if fault_type == "generator" and static_id and static_id != fault:
            return f"event {sub_txt} [{fault}→{static_id}]"
        return f"event {sub_txt} [{fault}]"
    return f"event ? [{fault}]"


def build_component_edges(data, metadata: Mapping[str, Any]) -> List[dict]:
    edge_metadata = metadata.get("edge_metadata", [])
    edges: List[dict] = []
    if isinstance(edge_metadata, list) and edge_metadata:
        seen = set()
        for e in edge_metadata:
            if not isinstance(e, Mapping):
                continue
            src = e.get("source")
            dst = e.get("target")
            if src is None or dst is None:
                continue
            i, j = int(src), int(dst)
            key = tuple(sorted((i, j)))
            if key in seen:
                continue
            seen.add(key)
            edges.append(
                {
                    "src": i,
                    "dst": j,
                    "id": str(e.get("id", "")),
                    "type": str(e.get("type", "unknown")),
                }
            )
        return edges

    ei = data.edge_index
    seen = set()
    for k in range(int(ei.shape[1])):
        i = int(ei[0, k].item())
        j = int(ei[1, k].item())
        if i == j:
            continue
        key = tuple(sorted((i, j)))
        if key in seen:
            continue
        seen.add(key)
        edges.append({"src": i, "dst": j, "id": "", "type": "unknown"})
    return edges


def build_component_layout(
    metadata: Mapping[str, Any],
    edges: Sequence[dict],
    substation_coords: Mapping[str, Tuple[float, float]],
) -> List[dict]:
    """Place components on the schematic with vertical VL stacks.

    Hub bus on the substation anchor; other VL buses stack straight down.
    Loads prefer left / generators right of their attached bus, but flip side
    if that stub would sit too near a foreign edge.
    """
    node_metadata = metadata.get("node_metadata", {})
    if not isinstance(node_metadata, Mapping):
        return []

    by_sub: Dict[str, List[dict]] = defaultdict(list)
    for node_key, raw in node_metadata.items():
        if not isinstance(raw, Mapping):
            continue
        idx = raw.get("index")
        if idx is None:
            continue
        sub = str(raw.get("substationId", "") or "UNKNOWN")
        by_sub[sub].append(
            {
                "index": int(idx),
                "id": str(raw.get("id", "")).strip() or str(node_key).strip(),
                "type": str(raw.get("type", "")).lower(),
                "substationId": sub,
                "voltageLevelId": str(raw.get("voltageLevelId", "")).strip(),
            }
        )

    neighbors: Dict[int, List[int]] = defaultdict(list)
    edge_segments: List[Tuple[int, int]] = []
    for e in edges:
        i, j = int(e["src"]), int(e["dst"])
        neighbors[i].append(j)
        neighbors[j].append(i)
        if i != j:
            edge_segments.append((i, j))

    def _vl_rank(vl: str) -> int:
        if "_400" in vl or vl.endswith("400"):
            return 0
        if "_220" in vl or vl.endswith("220"):
            return 1
        if "_130" in vl or vl.endswith("130"):
            return 2
        if "___20" in vl or vl.endswith("20"):
            return 3
        if "__15" in vl or vl.endswith("15"):
            return 4
        return 5

    def _attached_bus_idx(idx: int, bus_indices: Set[int]) -> Optional[int]:
        for nb in neighbors.get(idx, []):
            if nb in bus_indices:
                return nb
        for nb in neighbors.get(idx, []):
            for nb2 in neighbors.get(nb, []):
                if nb2 in bus_indices:
                    return nb2
        return None

    def _point_seg_dist(px: float, py: float, x0: float, y0: float, x1: float, y1: float) -> float:
        dx, dy = x1 - x0, y1 - y0
        len2 = dx * dx + dy * dy
        if len2 < 1e-18:
            return math.hypot(px - x0, py - y0)
        t = max(0.0, min(1.0, ((px - x0) * dx + (py - y0) * dy) / len2))
        return math.hypot(px - (x0 + t * dx), py - (y0 + t * dy))

    def _side_clearance(px: float, py: float, bus_i: int) -> float:
        clear = 1e9
        for i, j in edge_segments:
            if bus_i in (i, j):
                continue
            if i not in pos or j not in pos:
                continue
            x0, y0 = pos[i]
            x1, y1 = pos[j]
            if math.hypot(x1 - x0, y1 - y0) < step * 1.2:
                continue
            clear = min(clear, _point_seg_dist(px, py, x0, y0, x1, y1))
        return clear if clear < 1e8 else 1.0

    step = 0.35
    stub = 0.28
    min_edge = 0.40
    nodes_out: List[dict] = []
    pos: Dict[int, Tuple[float, float]] = {}
    bus_indices: Set[int] = set()
    peripherals: List[Tuple[dict, float, float]] = []

    for sub, members in by_sub.items():
        base = resolve_coord(sub, substation_coords) or (0.0, 0.0)
        bx, by = float(base[0]), float(base[1])
        buses = sorted(
            [m for m in members if m["type"] == "bus"],
            key=lambda m: (_vl_rank(m["voltageLevelId"]), m["id"]),
        )
        for k, m in enumerate(buses):
            x, y = bx, by - k * step
            pos[m["index"]] = (x, y)
            bus_indices.add(m["index"])
            nodes_out.append({**m, "x": x, "y": y})

        for m in sorted([m for m in members if m["type"] == "generator"], key=lambda m: m["id"]):
            peripherals.append((m, bx, by))
        for m in sorted([m for m in members if m["type"] == "load"], key=lambda m: m["id"]):
            peripherals.append((m, bx, by))
        for m in sorted(
            [m for m in members if m["type"] not in {"bus", "generator", "load"}],
            key=lambda m: m["id"],
        ):
            peripherals.append((m, bx, by))

    for m, bx, by in peripherals:
        bus_i = _attached_bus_idx(m["index"], bus_indices)
        if bus_i is not None and bus_i in pos:
            ax, ay = pos[bus_i]
        else:
            ax, ay = bx, by
            bus_i = -1
        prefer_left = m["type"] == "load"
        left = (ax - stub, ay)
        right = (ax + stub, ay)
        left_c = _side_clearance(left[0], left[1], bus_i)
        right_c = _side_clearance(right[0], right[1], bus_i)
        if prefer_left:
            use_left = left_c >= min_edge or left_c >= right_c
        else:
            use_left = right_c < min_edge and left_c > right_c
        x, y = left if use_left else right
        pos[m["index"]] = (x, y)
        nodes_out.append({**m, "x": x, "y": y})

    nodes_out.sort(key=lambda d: d["index"])
    return nodes_out


def _compute_ranges(
    xs: Sequence[float],
    ys: Sequence[float],
    *,
    pad_frac: float = 0.12,
    pad_abs: float = 0.4,
    zoom: float = 1.0,
    center: Optional[Tuple[float, float]] = None,
):
    if not xs or not ys:
        return None, None
    zoom = max(float(zoom), 1e-6)
    if center is not None:
        x_center, y_center = float(center[0]), float(center[1])
    else:
        x_center = (min(xs) + max(xs)) / 2.0
        y_center = (min(ys) + max(ys)) / 2.0
    max_span = max(max(xs) - min(xs), max(ys) - min(ys), 1.0)
    padding = max_span * pad_frac + pad_abs
    half = (max_span / 2.0 + padding) / zoom
    return (
        [x_center - half, x_center + half],
        [y_center - half, y_center + half],
    )


def _event_view_center(
    pos: Mapping[int, Tuple[float, float]],
    *,
    event_node_indices: Sequence[int] = (),
    event_edge_pairs: Sequence[Tuple[int, int]] = (),
) -> Optional[Tuple[float, float]]:
    for a, b in event_edge_pairs:
        if a in pos and b in pos:
            return (0.5 * (pos[a][0] + pos[b][0]), 0.5 * (pos[a][1] + pos[b][1]))
    for idx in event_node_indices:
        if int(idx) in pos:
            return pos[int(idx)]
    return None


def build_component_figure(
    nodes: Sequence[dict],
    edges: Sequence[dict],
    class_map: Mapping[str, int],
    *,
    title: str,
    max_class: int,
    event_node_indices: Sequence[int] = (),
    event_edge_pairs: Sequence[Tuple[int, int]] = (),
    fault_type: str = "",
):
    import plotly.graph_objects as go

    fig = go.Figure()
    pos = {int(n["index"]): (float(n["x"]), float(n["y"])) for n in nodes}
    event_nodes = {int(i) for i in event_node_indices}
    event_pairs = {tuple(sorted(p)) for p in event_edge_pairs}
    highlight_edge = bool(event_pairs) and str(fault_type).lower() in {"line", "transformer"}

    buckets = {
        "line": {"x": [], "y": []},
        "transformer": {"x": [], "y": [], "mx": [], "my": []},
        "connection": {"x": [], "y": []},
    }
    event_x: List[Optional[float]] = []
    event_y: List[Optional[float]] = []

    def _vl_rank_draw(vl: str) -> int:
        if "_400" in vl or vl.endswith("400"):
            return 0
        if "_220" in vl or vl.endswith("220"):
            return 1
        if "_130" in vl or vl.endswith("130"):
            return 2
        if "___20" in vl or vl.endswith("20"):
            return 3
        if "__15" in vl or vl.endswith("15"):
            return 4
        return 5

    buses_by_sub_draw: Dict[str, List[dict]] = defaultdict(list)
    node_by_idx = {int(n["index"]): n for n in nodes}
    for n in nodes:
        if n.get("type") == "bus":
            buses_by_sub_draw[str(n.get("substationId", ""))].append(n)
    consecutive_tf: Set[Tuple[int, int]] = set()
    for sub_buses in buses_by_sub_draw.values():
        ordered = sorted(
            sub_buses,
            key=lambda m: (_vl_rank_draw(str(m.get("voltageLevelId", ""))), m["id"]),
        )
        for a, b in zip(ordered, ordered[1:]):
            consecutive_tf.add(tuple(sorted((int(a["index"]), int(b["index"])))))

    drawn_tf: Set[Tuple[int, int]] = set()
    for e in edges:
        if e["src"] not in pos or e["dst"] not in pos:
            continue
        x0, y0 = pos[e["src"]]
        x1, y1 = pos[e["dst"]]
        pair = tuple(sorted((e["src"], e["dst"])))
        etype = str(e.get("type", "connection")).lower()
        if etype not in buckets:
            etype = "connection"
        if highlight_edge and pair in event_pairs:
            event_x += [x0, x1, None]
            event_y += [y0, y1, None]
            continue
        if etype == "transformer" and pair not in consecutive_tf:
            src_n = node_by_idx.get(e["src"])
            dst_n = node_by_idx.get(e["dst"])
            if (
                src_n
                and dst_n
                and src_n.get("type") == "bus"
                and dst_n.get("type") == "bus"
                and src_n.get("substationId") == dst_n.get("substationId")
            ):
                continue
        buckets[etype]["x"] += [x0, x1, None]
        buckets[etype]["y"] += [y0, y1, None]
        if etype == "transformer":
            buckets[etype]["mx"].append(0.5 * (x0 + x1))
            buckets[etype]["my"].append(0.5 * (y0 + y1))
            drawn_tf.add(pair)

    for pair in consecutive_tf:
        if pair in drawn_tf or (highlight_edge and pair in event_pairs):
            continue
        i, j = pair
        if i not in pos or j not in pos:
            continue
        x0, y0 = pos[i]
        x1, y1 = pos[j]
        buckets["transformer"]["x"] += [x0, x1, None]
        buckets["transformer"]["y"] += [y0, y1, None]
        buckets["transformer"]["mx"].append(0.5 * (x0 + x1))
        buckets["transformer"]["my"].append(0.5 * (y0 + y1))

    if buckets["line"]["x"]:
        fig.add_trace(
            go.Scatter(
                x=buckets["line"]["x"],
                y=buckets["line"]["y"],
                mode="lines",
                line=dict(width=EDGE_WIDTH, color=EDGE_COLOR),
                opacity=EDGE_OPACITY,
                hoverinfo="none",
                name="Line",
                showlegend=True,
                legendgroup="edges",
            )
        )
    if buckets["connection"]["x"]:
        fig.add_trace(
            go.Scatter(
                x=buckets["connection"]["x"],
                y=buckets["connection"]["y"],
                mode="lines",
                line=dict(width=EDGE_WIDTH, color=CONNECTION_COLOR),
                opacity=EDGE_OPACITY,
                hoverinfo="none",
                name="Connection",
                showlegend=True,
                legendgroup="edges",
            )
        )
    if buckets["transformer"]["x"]:
        fig.add_trace(
            go.Scatter(
                x=buckets["transformer"]["x"],
                y=buckets["transformer"]["y"],
                mode="lines",
                line=dict(width=EDGE_WIDTH, color=EDGE_COLOR),
                opacity=EDGE_OPACITY,
                hoverinfo="none",
                name="Transformer",
                showlegend=False,
                legendgroup="transformer",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=buckets["transformer"]["mx"],
                y=buckets["transformer"]["my"],
                mode="markers",
                marker=dict(
                    size=TRANSFORMER_MARKER_SIZE,
                    color="white",
                    symbol="circle",
                    line=dict(color=TRANSFORMER_MARKER_COLOR, width=1.8),
                ),
                hoverinfo="none",
                name="Transformer",
                showlegend=False,
                legendgroup="transformer",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=[None],
                y=[None],
                mode="lines+markers",
                line=dict(width=EDGE_WIDTH, color=EDGE_COLOR),
                marker=dict(
                    size=TRANSFORMER_MARKER_SIZE,
                    color="white",
                    symbol="circle",
                    line=dict(color=TRANSFORMER_MARKER_COLOR, width=1.8),
                ),
                hoverinfo="none",
                name="Transformer",
                showlegend=True,
                legendgroup="transformer",
            )
        )
    if event_x:
        label = "Event transformer" if str(fault_type).lower() == "transformer" else "Event line"
        fig.add_trace(
            go.Scatter(
                x=event_x,
                y=event_y,
                mode="lines",
                line=dict(width=EDGE_WIDTH + 1.5, color=EVENT_EDGE_COLOR),
                opacity=0.85,
                hoverinfo="text",
                hovertext=[label],
                name=label,
                showlegend=True,
            )
        )

    loads, generators, normal, events = [], [], [], []
    for n in nodes:
        idx = int(n["index"])
        if n["type"] == "load":
            loads.append(n)
        elif (not highlight_edge) and idx in event_nodes:
            events.append(n)
        elif n["type"] == "generator":
            generators.append(n)
        else:
            normal.append(n)

    loads_right, loads_left = [], []
    for n in loads:
        bus_x = None
        for e in edges:
            if int(n["index"]) not in (e["src"], e["dst"]):
                continue
            other = e["dst"] if e["src"] == int(n["index"]) else e["src"]
            on = node_by_idx.get(other)
            if on and on.get("type") == "bus":
                bus_x = float(on["x"])
                break
        if bus_x is not None and float(n["x"]) >= bus_x:
            loads_right.append(n)
        else:
            loads_left.append(n)

    def _trace(
        node_list,
        *,
        name: str,
        symbol: str,
        size_boost: float = 0.0,
        force_gray: bool = False,
        star: bool = False,
        showlegend: bool = True,
    ):
        if not node_list:
            return
        xs, ys, sizes, colors, hovers, texts = [], [], [], [], [], []
        for n in node_list:
            cls = None if force_gray or n["type"] == "load" else class_map.get(n["id"])
            xs.append(n["x"])
            ys.append(n["y"])
            base = 12 if n["type"] == "bus" else 11
            sizes.append(base + size_boost)
            if force_gray or n["type"] == "load":
                colors.append(LOAD_COLOR)
            else:
                colors.append(color_for_class(cls, max_class))
            label = n["id"]
            texts.append(f"★ {label}" if star else label)
            cls_text = "load" if n["type"] == "load" else ("N/A" if cls is None else str(cls))
            hovers.append(
                f"Component: {n['id']}<br>Type: {n['type']}<br>"
                f"VL: {n.get('voltageLevelId', '')}<br>Substation: {n.get('substationId', '')}<br>"
                f"Class: {cls_text}"
            )
        fig.add_trace(
            go.Scatter(
                x=xs,
                y=ys,
                mode="markers+text",
                text=texts,
                textposition="top center",
                textfont=dict(size=8, color="#222222"),
                hoverinfo="text",
                hovertext=hovers,
                marker=dict(
                    size=sizes,
                    color=colors,
                    opacity=1.0,
                    symbol=symbol,
                    line=dict(color="black", width=1),
                ),
                name=name,
                showlegend=showlegend,
                legendgroup="load" if force_gray else None,
            )
        )

    show_load_legend = True
    if loads_right:
        _trace(
            loads_right,
            name="Load (no class)",
            symbol="triangle-right",
            force_gray=True,
            showlegend=show_load_legend,
        )
        show_load_legend = False
    if loads_left:
        _trace(
            loads_left,
            name="Load (no class)",
            symbol="triangle-left",
            force_gray=True,
            showlegend=show_load_legend,
        )
    _trace(generators, name="Generator", symbol="square", showlegend=False)
    _trace(normal, name="Components", symbol="circle", showlegend=False)
    fig.add_trace(
        go.Scatter(
            x=[None],
            y=[None],
            mode="markers",
            marker=dict(
                size=12,
                color=LOAD_COLOR,
                symbol="square",
                line=dict(color="black", width=1),
            ),
            name="Generator",
            hoverinfo="none",
            showlegend=True,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[None],
            y=[None],
            mode="markers",
            marker=dict(
                size=12,
                color=LOAD_COLOR,
                symbol="circle",
                line=dict(color="black", width=1),
            ),
            name="Bus",
            hoverinfo="none",
            showlegend=True,
        )
    )
    _trace(events, name="Event component", symbol="diamond", size_boost=0.0, star=True, showlegend=False)
    if events:
        fig.add_trace(
            go.Scatter(
                x=[None],
                y=[None],
                mode="markers",
                marker=dict(
                    size=12,
                    color=EVENT_MARKER_COLOR,
                    symbol="diamond",
                    line=dict(color="black", width=1),
                ),
                name="Event component",
                hoverinfo="none",
                showlegend=True,
            )
        )

    for cls in range(max_class + 1):
        label = f"Class {cls}" if cls < max_class else f"Class {cls} (flag)"
        fig.add_trace(
            go.Scatter(
                x=[None],
                y=[None],
                mode="markers",
                marker=dict(size=12, color=CLASS_COLORS.get(cls, MISSING_COLOR), line=dict(color="black", width=1)),
                name=label,
                hoverinfo="none",
                showlegend=True,
                legendgroup="class-buckets",
            )
        )

    xs = [n["x"] for n in nodes]
    ys = [n["y"] for n in nodes]
    event_center = _event_view_center(
        pos,
        event_node_indices=list(event_nodes) if not highlight_edge else [],
        event_edge_pairs=list(event_pairs) if highlight_edge else [],
    )
    x_range, y_range = _compute_ranges(
        xs, ys, pad_frac=0.12, pad_abs=0.35, zoom=1.35, center=event_center
    )
    fig.update_layout(
        title=title,
        showlegend=True,
        legend=FIG_LEGEND,
        hovermode="closest",
        dragmode="pan",
        autosize=False,
        width=FIG_WIDTH,
        height=FIG_HEIGHT,
        margin=FIG_MARGIN,
        plot_bgcolor="white",
        paper_bgcolor="white",
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False, range=x_range, autorange=(x_range is None)),
        yaxis=dict(
            showgrid=False,
            zeroline=False,
            showticklabels=False,
            scaleanchor="x",
            scaleratio=1,
            range=y_range,
            autorange=(y_range is None),
        ),
    )
    return fig


def _save_html(fig, out_path: Path) -> Path:
    import plotly.io as pio

    html = pio.to_html(
        fig,
        full_html=True,
        include_plotlyjs="cdn",
        config={"responsive": False, "scrollZoom": True},
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")
    return out_path


@dataclass
class ComponentMapLayout:
    nodes: List[dict]
    edges: List[dict]
    coords_source: str


def prepare_component_map_layout(
    data,
    metadata: Mapping[str, Any],
    substation_coords: Mapping[str, Tuple[float, float]],
    *,
    coords_source: str = "",
) -> ComponentMapLayout:
    edges = build_component_edges(data, metadata)
    nodes = build_component_layout(metadata, edges, substation_coords)
    if not nodes:
        raise RuntimeError("Component map layout is empty (no graph nodes to place).")
    return ComponentMapLayout(nodes=nodes, edges=edges, coords_source=coords_source)


def write_scenario_prediction_map(
    *,
    out_path: Path,
    layout: ComponentMapLayout,
    data,
    metadata: Mapping[str, Any],
    voltage_csv: Path,
    spower_csv: Path,
    scenario_id: int,
    op_name: str,
    event_id: str,
    loc_type: str,
    loc_idx: int,
    loc_id: str,
    max_class: int,
) -> Path:
    """Write ``map.html`` coloured by predicted classes from the two CSVs."""
    ensure_plotly()
    v_map = load_prediction_class_map(voltage_csv)
    s_map = load_prediction_class_map(spower_csv)
    class_map = {**v_map, **s_map}

    fault_type, event_nodes, event_edges, static_id, labels, event_subs = event_highlight_from_location(
        data,
        metadata,
        loc_type=loc_type,
        loc_idx=loc_idx,
        loc_id=loc_id,
    )
    event_bit = format_event_title_bit(
        event_id,
        fault_type=fault_type,
        static_id=static_id,
        event_subs=event_subs,
        event_node_labels=labels,
    )
    title = f"Predicted classes by component (scenario {int(scenario_id)} | {op_name} | {event_bit})"
    fig = build_component_figure(
        layout.nodes,
        layout.edges,
        class_map,
        title=title,
        max_class=int(max_class),
        event_node_indices=event_nodes,
        event_edge_pairs=event_edges,
        fault_type=fault_type,
    )
    return _save_html(fig, Path(out_path))
