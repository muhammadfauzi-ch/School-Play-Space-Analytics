from __future__ import annotations

"""Generate final publication-oriented tables and summary workbooks.

This script consolidates completed outputs from Scripts 09-12 into category-
specific CSV tables plus an optional Excel workbook. It does not rerun video
inference.

Final display labels are fixed as Morning / Afternoon / Evening, while raw
internal period labels remain preserved where useful for provenance.

Important interpretation limits are written into the output tables:
- analytical IDs are within-video measurement identities, not global students;
- movement intensity is a camera-derived body-height-normalized proxy, not MVPA;
- proximity/co-use does not prove social interaction;
- safety outputs are candidate episodes requiring visual confirmation;
- spatial area is relative/projected unless real-world site calibration exists.
"""

from pathlib import Path
import argparse
import json
import math
import re
import shutil

import numpy as np
import pandas as pd
import cv2


DEFAULT_PROJECT_ROOT = Path(__file__).resolve().parents[2]
VALID_ZONES = {"intervention", "edge_circulation", "other_analysis"}
PERIOD_DISPLAY = {
    "morning": "Morning",
    "lunch": "Afternoon",
    "after_school": "Evening",
    "afternoon": "Afternoon",
    "evening": "Evening",
}
PERIOD_ORDER = ["morning", "lunch", "after_school"]


def as_bool(value: object) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"true", "1", "yes", "y"}


def normalize_period(value: object) -> str:
    text = str(value).strip().lower().replace("-", "_").replace(" ", "_")
    if text in {"after", "afterschool", "after_school"}:
        return "after_school"
    if text in {"lunch", "lunch_break"}:
        return "lunch"
    if text in {"morning", "before_class", "before_school"}:
        return "morning"
    return text


def period_display(value: object) -> str:
    raw = normalize_period(value)
    return PERIOD_DISPLAY.get(raw, str(value).replace("_", " ").title())


def normalize_condition(value: object) -> str:
    text = str(value).strip().lower().replace("-", "_").replace(" ", "_")
    return "post" if text.startswith("post") else ("pre" if text.startswith("pre") else text)


def condition_display(value: object) -> str:
    return "Post Day 1" if normalize_condition(value) == "post" else "Pre"


def safe_slug(value: object) -> str:
    text = re.sub(r"[^A-Za-z0-9]+", "_", str(value).strip())
    return text.strip("_") or "item"


def location_code(location_id: object) -> str:
    match = re.match(r"(L\d+)", str(location_id), flags=re.I)
    return match.group(1).upper() if match else str(location_id).split("_")[0]


def read_csv_allow_empty(path: Path, columns: list[str] | None = None) -> pd.DataFrame:
    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame(columns=columns or [])


def read_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def sample_dir(project_root: Path, row: pd.Series) -> Path:
    return (
        project_root / "outputs" / "05_production_tracking"
        / str(row["school_id"]) / str(row["location_id"]) / str(row["sample_id"])
    )


def postprocess_dir(project_root: Path, row: pd.Series) -> Path:
    return sample_dir(project_root, row) / "postprocess"


def resolve_roi_json(project_root: Path, roi_config_id: str) -> Path:
    folder = project_root / "outputs" / "04_roi_configs" / str(roi_config_id)
    if not folder.is_dir():
        raise FileNotFoundError(f"ROI folder missing: {folder}")
    for candidate in sorted(folder.glob("*.json")):
        try:
            data = read_json(candidate)
            if "zones" in data and str(data.get("schema_version", "")).startswith("2"):
                return candidate
        except Exception:
            pass
    raise RuntimeError(f"No schema-v2 ROI JSON found in {folder}")


def source_dimensions(summary: dict, analytical: pd.DataFrame, person: pd.DataFrame) -> tuple[float, float]:
    width_keys = [
        "source_width_px",
        "source_width",
        "video_width_px",
        "video_width",
        "frame_width_px",
        "frame_width",
        "width"
    ]
    height_keys = [
        "source_height_px",
        "source_height",
        "video_height_px",
        "video_height",
        "frame_height_px",
        "frame_height",
        "height"
    ]
    width = np.nan
    height = np.nan
    for key in width_keys:
        if key in summary:
            try:
                value = float(summary[key])
                if np.isfinite(value) and value > 0:
                    width = value
                    break
            except (TypeError, ValueError):
                pass
    for key in height_keys:
        if key in summary:
            try:
                value = float(summary[key])
                if np.isfinite(value) and value > 0:
                    height = value
                    break
            except (TypeError, ValueError):
                pass

    for df in [analytical, person]:
        if not np.isfinite(width) and not df.empty:
            vals = []
            for col in ["x2", "foot_x"]:
                if col in df.columns:
                    vals.append(pd.to_numeric(df[col], errors="coerce").max())
            vals = [float(v) for v in vals if np.isfinite(v)]
            if vals:
                width = max(vals) + 1.0
        if not np.isfinite(height) and not df.empty:
            vals = []
            for col in ["y2", "foot_y"]:
                if col in df.columns:
                    vals.append(pd.to_numeric(df[col], errors="coerce").max())
            vals = [float(v) for v in vals if np.isfinite(v)]
            if vals:
                height = max(vals) + 1.0
    if not np.isfinite(width) or width <= 0:
        width = 1920.0
    if not np.isfinite(height) or height <= 0:
        height = 1080.0
    return width, height


def normalized_polygons(config: dict, zone_name: str) -> list[np.ndarray]:
    output = []
    for polygon in config.get("zones", {}).get(zone_name, {}).get("polygons", []):
        vertices = polygon.get("vertices_normalized", [])
        if len(vertices) >= 3:
            output.append(np.asarray(vertices, dtype=float))
    return output


def rasterize_effective_zone_proportions(config: dict, width: int = 1000, height: int = 600) -> dict[str, float]:
    def mask_for(zone: str) -> np.ndarray:
        mask = np.zeros((height, width), dtype=np.uint8)
        for poly in normalized_polygons(config, zone):
            pts = np.round(np.column_stack([poly[:, 0] * (width - 1), poly[:, 1] * (height - 1)])).astype(np.int32)
            cv2.fillPoly(mask, [pts], 1)
        return mask.astype(bool)

    analysis = mask_for("analysis_area")
    intervention = mask_for("intervention_zone") & analysis
    exclude = mask_for("exclude_zone") & analysis
    intervention &= ~exclude
    edge = mask_for("edge_circulation_zone") & analysis & ~exclude & ~intervention
    other = analysis & ~exclude & ~intervention & ~edge
    n = int(analysis.sum())
    if n <= 0:
        return {
            "analysis_grid_cells": 0,
            "intervention_area_ratio": np.nan,
            "edge_circulation_area_ratio": np.nan,
            "other_analysis_area_ratio": np.nan,
            "exclude_area_ratio_within_analysis": np.nan,
        }
    return {
        "analysis_grid_cells": n,
        "intervention_area_ratio": float(intervention.sum() / n),
        "edge_circulation_area_ratio": float(edge.sum() / n),
        "other_analysis_area_ratio": float(other.sum() / n),
        "exclude_area_ratio_within_analysis": float(exclude.sum() / n),
    }


def add_display_metadata(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "period" in out.columns:
        out.insert(out.columns.get_loc("period") + 1, "observation_period", out["period"].map(period_display))
    elif "period_raw" in out.columns and "observation_period" not in out.columns:
        out["observation_period"] = out["period_raw"].map(period_display)
    if "condition" in out.columns:
        out.insert(
            out.columns.get_loc("condition") + 1,
            "condition_label",
            out["condition"].map(condition_display)
        )
    elif "condition_raw" in out.columns and "condition_label" not in out.columns:
        out["condition_label"] = out["condition_raw"].map(condition_display)
    return out


def shannon_diversity(values: list[float]) -> float:
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr) & (arr > 0)]
    if arr.size == 0:
        return np.nan
    p = arr / arr.sum()
    return float(-(p * np.log(p)).sum())


def symmetric_percent_change(pre: float, post: float) -> float:
    if not np.isfinite(pre) or not np.isfinite(post):
        return np.nan
    den = abs(pre) + abs(post)
    if den <= 1e-12:
        return 0.0
    return float(200.0 * (post - pre) / den)


def build_pair_table(
    sample_table: pd.DataFrame,
    metrics: list[str],
    complete_pair_ids: set[str]
) -> pd.DataFrame:
    required = {"pair_id", "condition"}
    if not required.issubset(sample_table.columns):
        return pd.DataFrame()
    meta_cols = [c for c in [
        "pair_id",
        "school_id",
        "school_name",
        "location_id",
        "location_name",
        "period",
        "observation_period"
    ] if c in sample_table.columns]
    rows = []
    for pair_id, group in sample_table.groupby("pair_id", sort=False):
        if str(pair_id) not in complete_pair_ids:
            continue
        pre = group[group["condition"].map(normalize_condition) == "pre"]
        post = group[group["condition"].map(normalize_condition) == "post"]
        if len(pre) != 1 or len(post) != 1:
            continue
        pre_row, post_row = pre.iloc[0], post.iloc[0]
        row = {col: pre_row[col] for col in meta_cols if col != "condition"}
        for metric in metrics:
            if metric not in sample_table.columns:
                continue
            a = pd.to_numeric(pre_row[metric], errors="coerce")
            b = pd.to_numeric(post_row[metric], errors="coerce")
            row[f"{metric}_pre"] = float(a) if np.isfinite(a) else np.nan
            row[f"{metric}_post"] = float(b) if np.isfinite(b) else np.nan
            row[f"{metric}_absolute_change"] = float(b - a) if np.isfinite(a) and np.isfinite(b) else np.nan
            row[f"{metric}_symmetric_percent_change"] = symmetric_percent_change(float(a), float(b)) if np.isfinite(a) and np.isfinite(b) else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def explicit_analysis_entry_events(analytical: pd.DataFrame) -> int:
    if analytical.empty or not {"analytical_track_id", "spatial_zone"}.issubset(analytical.columns):
        return 0
    total = 0
    sort_cols = [c for c in ["timestamp_s", "frame_index"] if c in analytical.columns]
    for _, group in analytical.groupby("analytical_track_id", sort=False):
        if sort_cols:
            group = group.sort_values(sort_cols)
        previous_valid = None
        for zone in group["spatial_zone"].astype(str):
            current_valid = zone in VALID_ZONES
            if previous_valid is False and current_valid is True:
                total += 1
            previous_valid = current_valid
    return total


def sample_spatial_coverage(
    config: dict,
    person: pd.DataFrame,
    source_w: float,
    source_h: float,
    grid_x: int,
    grid_y: int,
) -> dict[str, float]:
    # Build effective analysis mask on the analysis grid using cell-center rasterization.
    mask = np.zeros((grid_y, grid_x), dtype=np.uint8)
    for poly in normalized_polygons(config, "analysis_area"):
        pts = np.round(np.column_stack([poly[:, 0] * (grid_x - 1), poly[:, 1] * (grid_y - 1)])).astype(np.int32)
        cv2.fillPoly(mask, [pts], 1)
    valid = mask.astype(bool)
    counts = np.zeros((grid_y, grid_x), dtype=float)

    if not person.empty and {"foot_x", "foot_y"}.issubset(person.columns):
        df = person.copy()
        if "spatial_zone" in df.columns:
            df = df[df["spatial_zone"].astype(str).isin(VALID_ZONES)]
        x = pd.to_numeric(df["foot_x"], errors="coerce").to_numpy(dtype=float)
        y = pd.to_numeric(df["foot_y"], errors="coerce").to_numpy(dtype=float)
        good = np.isfinite(x) & np.isfinite(y)
        x = np.clip(x[good] / source_w, 0, 0.999999)
        y = np.clip(y[good] / source_h, 0, 0.999999)
        ix = np.floor(x * grid_x).astype(int)
        iy = np.floor(y * grid_y).astype(int)
        for a, b in zip(ix, iy):
            if 0 <= a < grid_x and 0 <= b < grid_y and valid[b, a]:
                counts[b, a] += 1

    valid_count = int(valid.sum())
    visited = (counts > 0) & valid
    visited_count = int(visited.sum())
    coverage = visited_count / valid_count if valid_count else np.nan
    underused = 1.0 - coverage if np.isfinite(coverage) else np.nan
    values = counts[valid]
    total = values.sum()
    if total > 0 and valid_count > 1:
        p = values[values > 0] / total
        entropy = float(-(p * np.log(p)).sum())
        normalized_entropy = entropy / math.log(valid_count)
    else:
        normalized_entropy = np.nan
    concentration = 1.0 - normalized_entropy if np.isfinite(normalized_entropy) else np.nan
    return {
        "observable_grid_cells": valid_count,
        "visited_grid_cells": visited_count,
        "observable_area_coverage_ratio": coverage,
        "underused_area_ratio": underused,
        "normalized_spatial_entropy": normalized_entropy,
        "spatial_concentration_index": concentration,
    }


def connected_components(nodes: set[int], edges: list[tuple[int, int]]) -> list[set[int]]:
    adjacency = {node: set() for node in nodes}
    for a, b in edges:
        adjacency.setdefault(a, set()).add(b)
        adjacency.setdefault(b, set()).add(a)
    components = []
    seen = set()
    for node in adjacency:
        if node in seen:
            continue
        stack = [node]
        component = set()
        while stack:
            current = stack.pop()
            if current in seen:
                continue
            seen.add(current)
            component.add(current)
            stack.extend(adjacency.get(current, set()) - seen)
        components.append(component)
    return components


def build_network_summary(
    proximity: pd.DataFrame,
    track_metrics: pd.DataFrame,
    sample_ids: list[str]
) -> pd.DataFrame:
    rows = []
    for sample_id in sample_ids:
        edges = proximity[proximity["sample_id"].astype(str) == str(sample_id)].copy() if not proximity.empty and "sample_id" in proximity.columns else pd.DataFrame()
        tracks = track_metrics[track_metrics["sample_id"].astype(str) == str(sample_id)].copy() if not track_metrics.empty and "sample_id" in track_metrics.columns else pd.DataFrame()
        total_tracks = int(tracks["analytical_track_id"].nunique()) if "analytical_track_id" in tracks.columns else int(len(tracks))
        if edges.empty:
            rows.append({
                "sample_id": sample_id,
                "persistent_proximity_edge_count": 0,
                "persistent_proximity_network_nodes": 0,
                "persistent_network_connected_track_ratio": 0.0 if total_tracks > 0 else np.nan,
                "persistent_network_isolated_track_ratio_proxy": 1.0 if total_tracks > 0 else np.nan,
                "largest_persistent_proximity_component_size": 0,
                "mean_nontrivial_component_size": np.nan,
                "mean_proximity_edge_duration_s": np.nan,
                "total_proximity_edge_duration_s": 0.0,
            })
            continue
        edge_pairs = []
        nodes = set()
        for r in edges.itertuples(index=False):
            a = int(r.analytical_track_id_a)
            b = int(r.analytical_track_id_b)
            nodes.update([a, b])
            edge_pairs.append((a, b))
        components = connected_components(nodes, edge_pairs)
        nontrivial = [len(c) for c in components if len(c) >= 2]
        connected_ratio = len(nodes) / total_tracks if total_tracks > 0 else np.nan
        durations = pd.to_numeric(edges.get("proximity_duration_s"), errors="coerce")
        rows.append({
            "sample_id": sample_id,
            "persistent_proximity_edge_count": int(len(edges)),
            "persistent_proximity_network_nodes": int(len(nodes)),
            "persistent_network_connected_track_ratio": float(min(1.0, connected_ratio)) if np.isfinite(connected_ratio) else np.nan,
            "persistent_network_isolated_track_ratio_proxy": float(max(0.0, 1.0 - connected_ratio)) if np.isfinite(connected_ratio) else np.nan,
            "largest_persistent_proximity_component_size": int(max(nontrivial) if nontrivial else 0),
            "mean_nontrivial_component_size": float(np.mean(nontrivial)) if nontrivial else np.nan,
            "mean_proximity_edge_duration_s": float(durations.mean()) if durations.notna().any() else np.nan,
            "total_proximity_edge_duration_s": float(durations.sum()) if durations.notna().any() else 0.0,
        })
    return pd.DataFrame(rows)


def consolidate_safety_episodes(
    candidates: pd.DataFrame,
    sample_intervals: dict[str, float],
    gap_s: float
) -> pd.DataFrame:
    if candidates.empty:
        return pd.DataFrame()
    df = candidates.copy()
    df["timestamp_s"] = pd.to_numeric(df["timestamp_s"], errors="coerce")
    df = df[np.isfinite(df["timestamp_s"])].copy()
    output = []
    for (sample_id, candidate_type), group in df.groupby(["sample_id", "candidate_type"], sort=False):
        group = group.sort_values("timestamp_s").reset_index(drop=True)
        interval = float(sample_intervals.get(str(sample_id), 0.5))
        episode_no = 0
        buckets: list[pd.DataFrame] = []
        start = 0
        for i in range(1, len(group)):
            if float(group.loc[i, "timestamp_s"]) - float(group.loc[i-1, "timestamp_s"]) > gap_s:
                buckets.append(group.iloc[start:i].copy())
                start = i
        buckets.append(group.iloc[start:].copy())

        for bucket in buckets:
            if bucket.empty:
                continue
            episode_no += 1
            start_s = float(bucket["timestamp_s"].min())
            end_s = float(bucket["timestamp_s"].max())
            duration_s = max(interval, end_s - start_s + interval)
            track_tokens = set()
            if "analytical_track_ids" in bucket.columns:
                for value in bucket["analytical_track_ids"].fillna("").astype(str):
                    for token in value.split("|"):
                        token = token.strip()
                        if token:
                            track_tokens.add(token)
            zones = bucket["zone"].dropna().astype(str) if "zone" in bucket.columns else pd.Series(dtype=str)
            mode_zone = zones.mode().iloc[0] if not zones.empty and not zones.mode().empty else ""
            distances = pd.to_numeric(bucket["distance_bl"], errors="coerce") if "distance_bl" in bucket.columns else pd.Series(dtype=float)
            speeds = pd.to_numeric(bucket["speed_bl_s"], errors="coerce") if "speed_bl_s" in bucket.columns else pd.Series(dtype=float)
            output.append({
                "sample_id": sample_id,
                "candidate_type": candidate_type,
                "episode_id": f"{sample_id}_{safe_slug(candidate_type)}_{episode_no:04d}",
                "start_s": start_s,
                "end_s": end_s,
                "candidate_window_duration_s": duration_s,
                "candidate_rows": int(len(bucket)),
                "analytical_track_ids": "|".join(sorted(track_tokens)),
                "n_analytical_tracks_involved": int(len(track_tokens)),
                "dominant_zone": mode_zone,
                "minimum_distance_bl": float(distances.min()) if distances.notna().any() else np.nan,
                "maximum_speed_bl_s": float(speeds.max()) if speeds.notna().any() else np.nan,
                "manual_review_status": "pending",
            })
    return pd.DataFrame(output)


def build_safety_sample_summary(episodes: pd.DataFrame, master: pd.DataFrame) -> pd.DataFrame:
    metadata = master[[c for c in [
        "sample_id",
        "pair_id",
        "school_id",
        "school_name",
        "location_id",
        "location_name",
        "period",
        "observation_period",
        "condition",
        "condition_label",
        "observed_video_duration_min"
    ] if c in master.columns]].drop_duplicates("sample_id")
    if episodes.empty:
        out = metadata.copy()
        out["candidate_episode_count"] = 0
        out["candidate_episode_rate_per_video_min"] = 0.0
        return out
    counts = episodes.groupby(["sample_id", "candidate_type"]).size().unstack(fill_value=0)
    counts.columns = [f"episode_count_{safe_slug(c).lower()}" for c in counts.columns]
    counts["candidate_episode_count"] = counts.sum(axis=1)
    duration = episodes.groupby("sample_id")["candidate_window_duration_s"].sum().rename("total_candidate_window_duration_s")
    counts = counts.join(duration).reset_index()
    out = metadata.merge(counts, on="sample_id", how="left")
    count_cols = [c for c in out.columns if c.startswith("episode_count_")] + ["candidate_episode_count"]
    out[count_cols] = out[count_cols].fillna(0)
    out["total_candidate_window_duration_s"] = out["total_candidate_window_duration_s"].fillna(0.0)
    video_min = pd.to_numeric(out["observed_video_duration_min"], errors="coerce")
    out["candidate_episode_rate_per_video_min"] = np.where(
        video_min > 0,
        out["candidate_episode_count"] / video_min,
        np.nan
    )
    return out


def build_review_priority(episodes: pd.DataFrame, metadata: pd.DataFrame) -> pd.DataFrame:
    if episodes.empty:
        return pd.DataFrame()
    priority = {
        "near_contact_converging": 1,
        "circulation_congestion": 2,
        "crowding": 3,
        "rapid_movement": 4,
    }
    out = episodes.copy()
    out["candidate_type_review_order"] = out["candidate_type"].map(priority).fillna(9).astype(int)
    meta_cols = [c for c in [
        "sample_id",
        "school_id",
        "school_name",
        "location_id",
        "location_name",
        "observation_period",
        "condition_label"
    ] if c in metadata.columns]
    out = out.merge(metadata[meta_cols].drop_duplicates("sample_id"), on="sample_id", how="left")
    out = out.sort_values(
        ["candidate_type_review_order", "candidate_window_duration_s"],
        ascending=[True, False]
    ).reset_index(drop=True)
    out.insert(0, "manual_review_queue_rank", np.arange(1, len(out) + 1))
    return out


def build_c1_table(project_root: Path, manifest: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for roi_id in sorted(set(manifest["roi_config_id"].dropna().astype(str))):
        path = resolve_roi_json(project_root, roi_id)
        config = read_json(path)
        props = rasterize_effective_zone_proportions(config)
        rows.append({
            "roi_config_id": roi_id,
            "school_id": config.get("school_id", ""),
            "location_id": config.get("location_id", ""),
            "roi_condition": config.get("condition", "shared"),
            "camera_view_id": config.get("camera_view_id", ""),
            "reference_image": config.get("reference_image", ""),
            "image_width_px": config.get("image_width_px", np.nan),
            "image_height_px": config.get("image_height_px", np.nan),
            **props,
            "spatial_form_manual": "",
            "supportive_elements_manual": "",
            "constraints_manual": "",
            "area_interpretation": "Relative/projected camera-observable area; not m² without real-world site calibration.",
        })
    return pd.DataFrame(rows)


def build_spatial_derived_table(
    project_root: Path,
    manifest: pd.DataFrame,
    grid_x: int,
    grid_y: int
) -> pd.DataFrame:
    rows = []
    for index, (_, row) in enumerate(manifest.iterrows(), start=1):
        sample_id = str(row["sample_id"])
        pdir = postprocess_dir(project_root, row)
        analytical = read_csv_allow_empty(pdir / "analytical_tracking_roi.csv")
        person = read_csv_allow_empty(pdir / "person_observations_roi.csv")
        summary = read_json(pdir / "postprocess_summary.json")
        config = read_json(resolve_roi_json(project_root, str(row["roi_config_id"])))
        width, height = source_dimensions(summary, analytical, person)
        coverage = sample_spatial_coverage(config, person, width, height, grid_x, grid_y)
        rows.append({
            "sample_id": sample_id,
            "explicit_analysis_area_entry_events": explicit_analysis_entry_events(analytical),
            **coverage,
        })
    return pd.DataFrame(rows)


def write_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8-sig")


def excel_safe_sheet_name(name: str) -> str:
    return re.sub(r"[\\/*?:\[\]]", "_", name)[:31]


def write_excel_workbook(tables: dict[str, pd.DataFrame], path: Path) -> tuple[bool, str]:
    try:
        import openpyxl
        from openpyxl.styles import Font, Alignment, PatternFill, Border, Side
    except ImportError:
        return False, "openpyxl is not installed"
    thin = Side(style="thin", color="808080")
    border = Border(left=thin, right=thin, top=thin, bottom=thin)
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        for name, df in tables.items():
            df.to_excel(writer, sheet_name=excel_safe_sheet_name(name), index=False)
        workbook = writer.book
        for sheet in workbook.worksheets:
            sheet.freeze_panes = "A2"
            sheet.auto_filter.ref = sheet.dimensions
            sheet.row_dimensions[1].height = 30
            for cell in sheet[1]:
                cell.font = Font(bold=True)
                cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
                cell.fill = PatternFill("solid", fgColor="D9EAF7")
                cell.border = border
            for row in sheet.iter_rows(min_row=2):
                for cell in row:
                    cell.border = border
                    cell.alignment = Alignment(vertical="top", wrap_text=True)
                    if isinstance(cell.value, (int, float)) and cell.value is not None:
                        cell.number_format = '0.000'
            for column_cells in sheet.columns:
                max_length = 0
                column_letter = column_cells[0].column_letter
                for cell in column_cells[:2000]:
                    if cell.value is not None:
                        max_length = max(max_length, min(50, len(str(cell.value))))
                sheet.column_dimensions[column_letter].width = max(11, min(32, max_length + 2))
    return True, ""


def run(args: argparse.Namespace) -> None:
    project_root = Path(args.project_root)
    output_root = project_root / "outputs" / "10_tables"
    output_root.mkdir(parents=True, exist_ok=True)

    manifest_path = project_root / "data" / "02_metadata" / "analysis_video_manifest.csv"
    quant_path = project_root / "outputs" / "06_quantitative_metrics" / "sample_quantitative_metrics.csv"
    track_path = project_root / "outputs" / "06_quantitative_metrics" / "track_quantitative_metrics.csv"
    behavior_path = project_root / "outputs" / "07_behavior_social_safety" / "sample_behavior_social_safety.csv"
    proximity_path = project_root / "outputs" / "07_behavior_social_safety" / "proximity_edges.csv"
    safety_path = project_root / "outputs" / "07_behavior_social_safety" / "safety_candidate_frames.csv"
    master_path = project_root / "outputs" / "08_prepost_comparison" / "analysis_results_master.csv"
    pair_long_path = project_root / "outputs" / "08_prepost_comparison" / "paired_prepost_long.csv"
    location_summary_path = project_root / "outputs" / "08_prepost_comparison" / "location_prepost_summary.csv"
    school_summary_path = project_root / "outputs" / "08_prepost_comparison" / "school_prepost_summary.csv"
    overall_summary_path = project_root / "outputs" / "08_prepost_comparison" / "overall_prepost_summary.csv"

    required = [
        manifest_path,
        quant_path,
        track_path,
        behavior_path,
        proximity_path,
        safety_path,
        master_path,
        pair_long_path,
        location_summary_path,
        school_summary_path,
        overall_summary_path
    ]
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(f"Required input missing:\n{path}")

    manifest = pd.read_csv(manifest_path)
    selected = manifest.copy()
    if "video_available" in selected.columns:
        selected = selected[selected["video_available"].map(as_bool)]
    if "analysis_include" in selected.columns:
        selected = selected[selected["analysis_include"].map(as_bool)]

    quant = add_display_metadata(pd.read_csv(quant_path))
    tracks = add_display_metadata(read_csv_allow_empty(track_path))
    behavior = add_display_metadata(pd.read_csv(behavior_path))
    proximity = read_csv_allow_empty(proximity_path)
    safety = read_csv_allow_empty(safety_path)
    master = add_display_metadata(pd.read_csv(master_path))
    pair_long = pd.read_csv(pair_long_path)
    location_summary = pd.read_csv(location_summary_path)
    school_summary = pd.read_csv(school_summary_path)
    overall_summary = pd.read_csv(overall_summary_path)

    complete_pair_ids = set(pair_long["pair_id"].astype(str).unique())
    if args.require_all:
        if len(selected) != 59 or len(master) != 59:
            raise RuntimeError(f"Expected 59 samples; manifest={len(selected)}, master={len(master)}")
        if len(complete_pair_ids) != 29:
            raise RuntimeError(f"Expected 29 complete pairs; found {len(complete_pair_ids)}")
        if master[["school_id", "location_id"]].drop_duplicates().shape[0] != 10:
            raise RuntimeError("Expected 10 school-location combinations.")

    print("\n" + "=" * 104)
    print("SCRIPT 13C — FINAL TABLES AND PRELIMINARY SUMMARY")
    print("=" * 104)
    print(f"Selected samples       : {len(selected)}")
    print(f"Complete PRE-POST pairs: {len(complete_pair_ids)}")
    print(f"Schools                : {master['school_id'].nunique()}")
    print(f"Locations              : {master[['school_id','location_id']].drop_duplicates().shape[0]}")
    print("Observation labels     : Morning / Afternoon / Evening")
    print("=" * 104)

    # Derived spatial and network tables.
    spatial_derived = build_spatial_derived_table(
        project_root,
        selected,
        args.coverage_grid_x,
        args.coverage_grid_y
    )
    network_summary = build_network_summary(proximity, tracks, master["sample_id"].astype(str).tolist())

    master_enriched = master.merge(spatial_derived, on="sample_id", how="left").merge(network_summary, on="sample_id", how="left")

    # C1 — Play Space Characteristics.
    c1 = build_c1_table(project_root, selected)

    # C2 — Space Use Volume.
    c2_cols = [
        "sample_id", "pair_id", "school_id", "school_name", "location_id", "location_name",
        "period", "observation_period", "condition", "condition_label", "observed_video_duration_min",
        "analytical_track_count", "explicit_analysis_area_entry_events",
        "mean_occupancy_valid_analysis", "median_occupancy_valid_analysis", "peak_occupancy_valid_analysis",
        "valid_analysis_person_minutes", "intervention_person_minutes", "edge_circulation_person_minutes", "other_analysis_person_minutes",
        "intervention_use_ratio_person_time", "edge_circulation_use_ratio_person_time", "other_analysis_use_ratio_person_time",
    ]
    c2 = master_enriched[[c for c in c2_cols if c in master_enriched.columns]].copy()
    c2["track_count_interpretation"] = "Within-clip analytical track count; not unique students across clips."
    c2["entry_event_interpretation"] = "Explicit outside-to-valid-zone transitions only; tracks already inside at clip start are not counted as entries."
    c2_pairs = build_pair_table(
        c2,
        [
            c for c in c2_cols
            if c not in {
                "sample_id",
                "pair_id",
                "school_id",
                "school_name",
                "location_id",
                "location_name",
                "period",
                "observation_period",
                "condition",
                "condition_label",
            }
        ],
        complete_pair_ids,
    )

    # C3 — Play Duration.
    c3_cols = [
        "sample_id", "pair_id", "school_id", "school_name", "location_id", "location_name", "period", "observation_period", "condition", "condition_label",
        "analytical_track_count", "mean_valid_analysis_dwell_s", "median_valid_analysis_dwell_s", "p75_valid_analysis_dwell_s",
        "long_stay_threshold_s", "long_stay_valid_analysis_ratio", "valid_analysis_person_minutes",
        "intervention_person_minutes", "edge_circulation_person_minutes", "other_analysis_person_minutes",
        "mean_intervention_dwell_s", "median_intervention_dwell_s",
    ]
    c3 = master_enriched[[c for c in c3_cols if c in master_enriched.columns]].copy()
    c3["duration_interpretation"] = "Observed within-clip dwell/use duration; no dwell is inferred across separate clips or recording gaps."
    c3_pairs = build_pair_table(
        c3,
        [
            c for c in c3_cols
            if c not in {
                "sample_id",
                "pair_id",
                "school_id",
                "school_name",
                "location_id",
                "location_name",
                "period",
                "observation_period",
                "condition",
                "condition_label",
            }
        ],
        complete_pair_ids,
    )

    # C4 — Play Behavior, operationalized as observable behavioral-use states.
    c4 = master_enriched[[c for c in [
        "sample_id", "pair_id", "school_id", "school_name", "location_id", "location_name", "period", "observation_period", "condition", "condition_label",
        "stationary_movement_ratio", "low_movement_ratio", "active_movement_ratio",
        "intervention_engaged_track_ratio", "intervention_persistent_track_ratio", "multi_zone_track_ratio",
        "mean_unique_valid_zones_per_track", "zone_transition_count", "intervention_entry_count",
    ] if c in master_enriched.columns]].copy()
    state_metrics = ["stationary_movement_ratio", "low_movement_ratio", "active_movement_ratio"]
    def dominant_state(row: pd.Series) -> str:
        values = [pd.to_numeric(row.get(c, np.nan), errors="coerce") for c in state_metrics]
        arr = np.asarray(values, dtype=float)
        if not np.isfinite(arr).any():
            return ""
        return ["Stationary", "Low movement", "Active movement"][int(np.nanargmax(arr))]
    c4["dominant_observable_movement_state"] = c4.apply(dominant_state, axis=1)
    c4["behavioral_use_diversity_shannon"] = c4.apply(
        lambda r: shannon_diversity([r.get(c, np.nan) for c in state_metrics]),
        axis=1
    )
    c4["semantic_limit"] = "Does not automatically classify running, chasing, climbing, jumping, imaginative play, or equipment use."
    c4_pairs = build_pair_table(c4, [
        "stationary_movement_ratio", "low_movement_ratio", "active_movement_ratio",
        "intervention_engaged_track_ratio", "intervention_persistent_track_ratio", "multi_zone_track_ratio",
        "behavioral_use_diversity_shannon",
    ], complete_pair_ids)

    # C5 — Physical Activity Level, camera-derived movement proxy.
    c5_cols = [
        "sample_id", "pair_id", "school_id", "school_name", "location_id", "location_name", "period", "observation_period", "condition", "condition_label",
        "movement_classified_duration_s", "stationary_duration_s", "low_movement_duration_s", "active_movement_duration_s",
        "stationary_movement_ratio", "low_movement_ratio", "active_movement_ratio", "mean_speed_bl_s", "median_speed_bl_s",
    ]
    c5 = master_enriched[[c for c in c5_cols if c in master_enriched.columns]].copy()
    c5["activity_interpretation"] = "Camera-derived image-plane body-height-normalized movement proxy; not accelerometer MVPA, metabolic intensity, or health outcome."
    c5_pairs = build_pair_table(
        c5,
        [
            c for c in c5_cols
            if c not in {
                "sample_id",
                "pair_id",
                "school_id",
                "school_name",
                "location_id",
                "location_name",
                "period",
                "observation_period",
                "condition",
                "condition_label",
            }
        ],
        complete_pair_ids,
    )

    # C6 — Movement Pattern in Space.
    c6_cols = [
        "sample_id", "pair_id", "school_id", "school_name", "location_id", "location_name", "period", "observation_period", "condition", "condition_label",
        "mean_track_path_length_bl", "median_track_path_length_bl", "total_path_length_bl", "mean_speed_bl_s",
        "zone_transition_count", "zone_transition_rate_per_video_min", "intervention_entry_count", "intervention_entry_rate_per_video_min",
        "mean_unique_valid_zones_per_track", "observable_grid_cells", "visited_grid_cells", "observable_area_coverage_ratio",
        "underused_area_ratio", "normalized_spatial_entropy", "spatial_concentration_index",
    ]
    c6 = master_enriched[[c for c in c6_cols if c in master_enriched.columns]].copy()
    c6["spatial_scale_interpretation"] = "Coverage is relative camera-observable grid utilization; path length is normalized in body-heights, not metres."
    c6_pairs = build_pair_table(
        c6,
        [
            c for c in c6_cols
            if c not in {
                "sample_id",
                "pair_id",
                "school_id",
                "school_name",
                "location_id",
                "location_name",
                "period",
                "observation_period",
                "condition",
                "condition_label",
            }
        ],
        complete_pair_ids,
    )

    # C7 — proximity-based social co-use.
    c7_cols = [
        "sample_id", "pair_id", "school_id", "school_name", "location_id", "location_name", "period", "observation_period", "condition", "condition_label",
        "simultaneous_multiuser_frame_ratio", "proximity_co_use_frame_ratio", "mean_largest_proximity_group_size",
        "proximity_network_edge_count", "mean_proximity_duration_s",
        "persistent_proximity_edge_count", "persistent_proximity_network_nodes", "persistent_network_connected_track_ratio",
        "persistent_network_isolated_track_ratio_proxy", "largest_persistent_proximity_component_size", "mean_nontrivial_component_size",
        "total_proximity_edge_duration_s",
    ]
    c7 = master_enriched[[c for c in c7_cols if c in master_enriched.columns]].copy()
    c7["social_interpretation"] = "Anonymous spatial proximity/co-use proxy only; proximity does not establish friendship, cooperation, or social interaction."
    c7_pairs = build_pair_table(
        c7,
        [
            c for c in c7_cols
            if c not in {
                "sample_id",
                "pair_id",
                "school_id",
                "school_name",
                "location_id",
                "location_name",
                "period",
                "observation_period",
                "condition",
                "condition_label",
            }
        ],
        complete_pair_ids,
    )

    # C8 — candidate safety episodes, temporally consolidated.
    interval_lookup = {}
    if "sample_interval_s" in master_enriched.columns:
        interval_lookup = {
            str(r.sample_id): float(r.sample_interval_s)
            for r in master_enriched[["sample_id", "sample_interval_s"]].itertuples(index=False)
            if pd.notna(r.sample_interval_s)
        }
    episodes = consolidate_safety_episodes(safety, interval_lookup, args.safety_episode_gap_s)
    if not episodes.empty:
        meta_cols = [c for c in [
            "sample_id",
            "pair_id",
            "school_id",
            "school_name",
            "location_id",
            "location_name",
            "period",
            "observation_period",
            "condition",
            "condition_label"
        ] if c in master_enriched.columns]
        episodes = episodes.merge(
            master_enriched[meta_cols].drop_duplicates("sample_id"),
            on="sample_id",
            how="left"
        )
    c8 = build_safety_sample_summary(episodes, master_enriched)
    c8["safety_interpretation"] = "Temporally consolidated candidate behavioral episodes; not confirmed collision, injury, or unsafe incident without manual video review."
    c8_pairs = build_pair_table(
        c8,
        [c for c in c8.columns if c.startswith("episode_count_") or c in {"candidate_episode_count", "candidate_episode_rate_per_video_min", "total_candidate_window_duration_s"}],
        complete_pair_ids
    )
    review_queue = build_review_priority(episodes, master_enriched)

    # Clean display copies of Script 12 aggregate summaries.
    for df in [pair_long, location_summary, school_summary]:
        if "period" in df.columns and "observation_period" not in df.columns:
            df.insert(df.columns.get_loc("period") + 1, "observation_period", df["period"].map(period_display))

    # Manual/unsupported inputs ledger.
    manual_inputs = pd.DataFrame([
        {
            "item": "C1 spatial form labels and play-supportive asset inventory",
            "status": "manual/contextual input required",
            "reason": "These design attributes are not inferable reliably from the tracking outputs alone.",
        },
        {
            "item": "Real area in m² and children/m² density",
            "status": "not available from camera ROI alone",
            "reason": "Requires site dimensions, calibrated plan, or homography/spatial calibration.",
        },
        {
            "item": "Semantic play types: running/chasing/climbing/jumping/imaginative play/equipment use",
            "status": "not automatically classified in preliminary pipeline",
            "reason": "Requires a validated action classifier or structured manual behavior coding.",
        },
        {
            "item": "Weekday comparison",
            "status": "not evaluated in preliminary PRE-POST Day 1 package",
            "reason": "Equivalent repeated weekday observations are not available in the selected preliminary set.",
        },
        {
            "item": "Monthly/longitudinal comparison",
            "status": "not evaluated in preliminary PRE-POST Day 1 package",
            "reason": "Longitudinal follow-up observations are not part of the current selected preliminary set.",
        },
    ])

    method_notes = pd.DataFrame([
        {
            "topic": "Observation labels",
            "note": "Final reporting labels: Morning, Afternoon, Evening. Raw internal lunch maps to Afternoon; after_school maps to Evening."
        },
        {
            "topic": "PRE-POST pairing",
            "note": "29 matched school-location-period pairs are used for paired change. S01 L02 Evening is POST-only and retained descriptively but excluded from paired change."
        },
        {
            "topic": "Identity",
            "note": "Analytical track IDs are within-video measurement identities, not unique/global students and not linked across clips."
        },
        {
            "topic": "Dwell",
            "note": "Observed dwell is within-clip observed duration only; no dwell is inferred across separate clips or gaps."
        },
        {
            "topic": "Activity",
            "note": "Movement classes are image-plane body-height-normalized behavioral proxies; they are not objective SED/Light/MVPA categories."
        },
        {"topic": "Social", "note": "Proximity/co-use indicators do not prove social interaction."},
        {
            "topic": "Safety",
            "note": "Candidate rows are temporally consolidated into candidate episodes; manual video confirmation is required before incident claims."
        },
        {
            "topic": "Spatial scale",
            "note": "ROI area and coverage outputs are relative/projected unless real-world site calibration is supplied."
        },
    ])

    tables: dict[str, pd.DataFrame] = {
        "C1_PlaySpace": c1,
        "C2_SpaceUse": c2,
        "C2_PREPOST": c2_pairs,
        "C3_Duration": c3,
        "C3_PREPOST": c3_pairs,
        "C4_Behavior": c4,
        "C4_PREPOST": c4_pairs,
        "C5_Activity": c5,
        "C5_PREPOST": c5_pairs,
        "C6_Movement": c6,
        "C6_PREPOST": c6_pairs,
        "C7_SocialCoUse": c7,
        "C7_PREPOST": c7_pairs,
        "C8_Safety": c8,
        "C8_PREPOST": c8_pairs,
        "C8_Episodes": episodes,
        "C8_ReviewQueue": review_queue,
        "PREPOST_28metrics": pair_long,
        "Location_10": location_summary,
        "School_3": school_summary,
        "Overall": overall_summary,
        "MethodNotes": method_notes,
        "ManualInputs": manual_inputs,
    }

    # Write one CSV per table.
    file_index_rows = []
    for name, df in tables.items():
        path = output_root / f"{name}.csv"
        write_csv(df, path)
        file_index_rows.append({
            "table_name": name,
            "rows": len(df),
            "columns": len(df.columns),
            "path": str(path)
        })

    file_index = pd.DataFrame(file_index_rows)
    write_csv(file_index, output_root / "table_index.csv")

    excel_created = False
    excel_error = ""
    excel_path = output_root / "Preliminary_Analysis_Results.xlsx"
    if not args.no_excel:
        excel_created, excel_error = write_excel_workbook(tables, excel_path)
        if not excel_created:
            print(f"[WARN] Excel workbook not created: {excel_error}")

    summary = {
        "status": "PASS",
        "selected_samples": int(len(selected)),
        "complete_prepost_pairs": int(len(complete_pair_ids)),
        "schools": int(master_enriched["school_id"].nunique()),
        "locations": int(master_enriched[["school_id", "location_id"]].drop_duplicates().shape[0]),
        "observation_labels": ["Morning", "Afternoon", "Evening"],
        "tables_created": int(len(tables)),
        "safety_candidate_rows_original": int(len(safety)),
        "safety_candidate_episodes_consolidated": int(len(episodes)),
        "excel_created": bool(excel_created),
        "excel_path": str(excel_path) if excel_created else "",
        "excel_error": excel_error,
        "output_root": str(output_root),
    }
    with (output_root / "table_generation_summary.json").open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)

    print("\n" + "=" * 104)
    print("SCRIPT 13C COMPLETE")
    print("=" * 104)
    print(f"Tables created                    : {summary['tables_created']}")
    print(f"Original safety candidate rows    : {summary['safety_candidate_rows_original']}")
    print(f"Consolidated candidate episodes   : {summary['safety_candidate_episodes_consolidated']}")
    print(f"Excel workbook                    : {'YES' if excel_created else 'NO'}")
    print(f"Output root                       : {output_root}")
    print("=" * 104)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate final category tables and summary workbook for the school CCTV study.")
    parser.add_argument("--project-root", default=str(DEFAULT_PROJECT_ROOT))
    parser.add_argument("--coverage-grid-x", type=int, default=32)
    parser.add_argument("--coverage-grid-y", type=int, default=18)
    parser.add_argument("--safety-episode-gap-s", type=float, default=1.5)
    parser.add_argument("--no-excel", action="store_true")
    parser.add_argument("--require-all", action="store_true")
    args = parser.parse_args()
    if args.coverage_grid_x < 8 or args.coverage_grid_y < 8:
        raise ValueError("Coverage grid is too coarse; use at least 8x8.")
    if args.safety_episode_gap_s <= 0:
        raise ValueError("Safety episode gap must be positive.")
    run(args)


if __name__ == "__main__":
    main()
