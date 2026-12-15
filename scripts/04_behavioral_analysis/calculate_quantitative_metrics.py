from __future__ import annotations

from pathlib import Path
import argparse
import json

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MANIFEST_PATH = PROJECT_ROOT / "data" / "02_metadata" / "analysis_video_manifest.csv"
TRACKING_ROOT = PROJECT_ROOT / "outputs" / "05_production_tracking"
OUTPUT_ROOT = PROJECT_ROOT / "outputs" / "06_quantitative_metrics"

SAMPLE_METRICS_PATH = OUTPUT_ROOT / "sample_quantitative_metrics.csv"
TRACK_METRICS_PATH = OUTPUT_ROOT / "track_quantitative_metrics.csv"
MOVEMENT_SEGMENTS_PATH = OUTPUT_ROOT / "movement_segments.csv"
METRIC_DICTIONARY_PATH = OUTPUT_ROOT / "quantitative_metric_dictionary.csv"
SUMMARY_PATH = OUTPUT_ROOT / "quantitative_metrics_summary.json"

VALID_ANALYSIS_ZONES = {"intervention", "edge_circulation", "other_analysis"}


def as_bool(value) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"true", "1", "yes", "y"}


def safe_divide(numerator: float, denominator: float) -> float:
    if denominator is None or not np.isfinite(denominator) or abs(denominator) <= 1e-12:
        return np.nan
    return float(numerator / denominator)


def percentile_or_nan(values: pd.Series, percentile: float) -> float:
    clean = pd.to_numeric(values, errors="coerce").dropna()
    if clean.empty:
        return np.nan
    return float(np.percentile(clean.to_numpy(), percentile))


def sample_dir(row) -> Path:
    return TRACKING_ROOT / str(row.school_id) / str(row.location_id) / str(row.sample_id)


def postprocess_dir(row) -> Path:
    return sample_dir(row) / "postprocess"


def sample_is_ready(row) -> bool:
    directory = postprocess_dir(row)
    required = [
        directory / "_POSTPROCESS_SUCCESS.json",
        directory / "postprocess_summary.json",
        directory / "analytical_tracking_roi.csv",
        directory / "analytical_track_roi_summary.csv",
        directory / "frame_spatial_occupancy.csv",
        directory / "person_observations_roi.csv",
    ]
    return all(path.is_file() for path in required)


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def read_csv_allow_empty(path: Path, expected_columns: list[str] | None = None) -> pd.DataFrame:
    """Read a CSV while treating a truly empty file as a valid empty table.

    Some CCTV clips can legitimately contain zero analytical tracks. Script 09
    therefore may create an empty analytical-track summary file. This must be
    interpreted as zero tracks, not as a processing failure.
    """
    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame(columns=expected_columns or [])


def collapse_zone_sequence(group: pd.DataFrame) -> list[str]:
    sequence: list[str] = []
    for zone in group["spatial_zone"].astype(str):
        if zone not in VALID_ANALYSIS_ZONES:
            continue
        if not sequence or sequence[-1] != zone:
            sequence.append(zone)
    return sequence


def build_movement_segments(
    analytical: pd.DataFrame,
    max_gap_s: float,
    stationary_speed_bl_s: float,
    active_speed_bl_s: float,
) -> pd.DataFrame:
    """Build observed movement segments in body-heights per second (BL/s).

    Segments crossing raw_track_id boundaries are excluded so conservative
    tracklet stitching can support dwell estimates without introducing
    artificial movement jumps across occlusions.
    """
    columns = [
        "analytical_track_id", "raw_track_id", "frame_index_start", "frame_index_end",
        "timestamp_start_s", "timestamp_end_s", "dt_s", "distance_px",
        "body_height_px", "distance_bl", "speed_bl_s", "movement_class",
        "source_zone", "target_zone",
    ]
    if analytical.empty:
        return pd.DataFrame(columns=columns)

    required = {
        "analytical_track_id", "raw_track_id", "frame_index", "timestamp_s",
        "foot_x", "foot_y", "x1", "y1", "x2", "y2", "spatial_zone",
    }
    missing = required.difference(analytical.columns)
    if missing:
        raise RuntimeError(
            "analytical_tracking_roi.csv is missing movement columns: "
            f"{sorted(missing)}"
        )

    rows = []
    for (analytical_id, raw_id), group in analytical.groupby(
        ["analytical_track_id", "raw_track_id"], sort=False
    ):
        group = group.sort_values(["timestamp_s", "frame_index"]).reset_index(drop=True)
        if len(group) < 2:
            continue

        previous = group.shift(1)
        dt = group["timestamp_s"] - previous["timestamp_s"]
        dx = group["foot_x"] - previous["foot_x"]
        dy = group["foot_y"] - previous["foot_y"]
        distance_px = np.sqrt(dx**2 + dy**2)
        height_current = (group["y2"] - group["y1"]).abs()
        height_previous = (previous["y2"] - previous["y1"]).abs()
        body_height_px = (height_current + height_previous) / 2.0
        valid = dt.notna() & (dt > 0) & (dt <= max_gap_s) & body_height_px.notna() & (body_height_px > 1.0)

        for index in group.index[valid]:
            local_dt = float(dt.loc[index])
            local_distance_px = float(distance_px.loc[index])
            local_body_height = float(body_height_px.loc[index])
            distance_bl = local_distance_px / local_body_height
            speed_bl_s = distance_bl / local_dt

            if speed_bl_s <= stationary_speed_bl_s:
                movement_class = "stationary"
            elif speed_bl_s <= active_speed_bl_s:
                movement_class = "low_movement"
            else:
                movement_class = "active_movement"

            current = group.loc[index]
            prior = previous.loc[index]
            rows.append({
                "analytical_track_id": int(analytical_id),
                "raw_track_id": int(raw_id),
                "frame_index_start": int(prior["frame_index"]),
                "frame_index_end": int(current["frame_index"]),
                "timestamp_start_s": float(prior["timestamp_s"]),
                "timestamp_end_s": float(current["timestamp_s"]),
                "dt_s": local_dt,
                "distance_px": local_distance_px,
                "body_height_px": local_body_height,
                "distance_bl": float(distance_bl),
                "speed_bl_s": float(speed_bl_s),
                "movement_class": movement_class,
                "source_zone": str(prior["spatial_zone"]),
                "target_zone": str(current["spatial_zone"]),
            })

    return pd.DataFrame(rows, columns=columns)


def build_track_metrics(
    analytical: pd.DataFrame,
    track_roi_summary: pd.DataFrame,
    movement_segments: pd.DataFrame,
    fps: float,
    long_stay_s: float,
) -> pd.DataFrame:
    if analytical.empty:
        return pd.DataFrame()

    roi_lookup = {}
    if not track_roi_summary.empty:
        roi_lookup = track_roi_summary.set_index("analytical_track_id").to_dict(orient="index")

    rows = []
    for analytical_id, group in analytical.groupby("analytical_track_id", sort=False):
        group = group.sort_values(["timestamp_s", "frame_index"])
        roi = roi_lookup.get(analytical_id, {})

        observed_duration_s = float(roi.get(
            "observed_duration_s",
            len(group) / fps if fps > 0 else np.nan,
        ))
        valid_duration_s = float(roi.get(
            "valid_analysis_duration_s",
            group["spatial_zone"].isin(VALID_ANALYSIS_ZONES).sum() / fps if fps > 0 else np.nan,
        ))
        intervention_duration_s = float(roi.get(
            "intervention_duration_s",
            (group["spatial_zone"] == "intervention").sum() / fps if fps > 0 else np.nan,
        ))
        edge_duration_s = float(roi.get(
            "edge_circulation_duration_s",
            (group["spatial_zone"] == "edge_circulation").sum() / fps if fps > 0 else np.nan,
        ))
        other_duration_s = (
            (group["spatial_zone"] == "other_analysis").sum() / fps
            if fps > 0 else np.nan
        )

        sequence = collapse_zone_sequence(group)
        transition_count = max(0, len(sequence) - 1)
        intervention_entries = sum(
            1 for previous_zone, current_zone in zip(sequence[:-1], sequence[1:])
            if current_zone == "intervention" and previous_zone != "intervention"
        )
        unique_valid_zones = len(set(sequence))

        track_segments = (
            movement_segments[movement_segments["analytical_track_id"] == analytical_id]
            if not movement_segments.empty else pd.DataFrame()
        )
        classified_duration = float(track_segments["dt_s"].sum()) if not track_segments.empty else 0.0

        def class_duration(label: str) -> float:
            if track_segments.empty:
                return 0.0
            return float(track_segments.loc[track_segments["movement_class"] == label, "dt_s"].sum())

        stationary_duration = class_duration("stationary")
        low_duration = class_duration("low_movement")
        active_duration = class_duration("active_movement")
        path_length_bl = float(track_segments["distance_bl"].sum()) if not track_segments.empty else 0.0

        if not track_segments.empty and track_segments["dt_s"].sum() > 0:
            mean_speed_bl_s = float(np.average(track_segments["speed_bl_s"], weights=track_segments["dt_s"]))
            median_speed_bl_s = float(track_segments["speed_bl_s"].median())
        else:
            mean_speed_bl_s = np.nan
            median_speed_bl_s = np.nan

        rows.append({
            "analytical_track_id": int(analytical_id),
            "raw_tracklet_count": int(group["raw_track_id"].nunique()),
            "observed_duration_s": observed_duration_s,
            "valid_analysis_duration_s": valid_duration_s,
            "intervention_duration_s": intervention_duration_s,
            "edge_circulation_duration_s": edge_duration_s,
            "other_analysis_duration_s": float(other_duration_s),
            "intervention_time_ratio_of_valid": safe_divide(intervention_duration_s, valid_duration_s),
            "edge_time_ratio_of_valid": safe_divide(edge_duration_s, valid_duration_s),
            "long_stay_valid_analysis": bool(np.isfinite(valid_duration_s) and valid_duration_s >= long_stay_s),
            "intervention_engaged": bool(intervention_duration_s > 0),
            "intervention_persistent": bool(intervention_duration_s >= long_stay_s),
            "unique_valid_zones": int(unique_valid_zones),
            "multi_zone_track": bool(unique_valid_zones >= 2),
            "zone_transition_count": int(transition_count),
            "intervention_entry_count": int(intervention_entries),
            "classified_movement_duration_s": classified_duration,
            "stationary_duration_s": stationary_duration,
            "low_movement_duration_s": low_duration,
            "active_movement_duration_s": active_duration,
            "stationary_movement_ratio": safe_divide(stationary_duration, classified_duration),
            "low_movement_ratio": safe_divide(low_duration, classified_duration),
            "active_movement_ratio": safe_divide(active_duration, classified_duration),
            "path_length_bl": path_length_bl,
            "mean_speed_bl_s": mean_speed_bl_s,
            "median_speed_bl_s": median_speed_bl_s,
        })

    return pd.DataFrame(rows)


def build_sample_metrics(
    row,
    frame_spatial: pd.DataFrame,
    track_metrics: pd.DataFrame,
    person_observations: pd.DataFrame,
    postprocess_summary: dict,
    movement_segments: pd.DataFrame,
    long_stay_s: float,
) -> dict:
    fps = float(postprocess_summary["source_fps"])
    if fps <= 0:
        raise RuntimeError(f"Invalid FPS for {row.sample_id}.")

    frame_count = int(len(frame_spatial))
    observed_video_duration_s = frame_count / fps
    observed_video_duration_min = observed_video_duration_s / 60.0

    def frame_metric(column: str, statistic: str) -> float:
        if column not in frame_spatial.columns or frame_spatial.empty:
            return np.nan
        values = pd.to_numeric(frame_spatial[column], errors="coerce")
        if statistic == "mean":
            return float(values.mean())
        if statistic == "median":
            return float(values.median())
        if statistic == "max":
            return float(values.max())
        raise ValueError(statistic)

    zones = person_observations["spatial_zone"].astype(str)
    valid_person_observations = int(zones.isin(VALID_ANALYSIS_ZONES).sum())
    intervention_observations = int((zones == "intervention").sum())
    edge_observations = int((zones == "edge_circulation").sum())
    other_observations = int((zones == "other_analysis").sum())

    valid_person_minutes = valid_person_observations / fps / 60.0
    intervention_person_minutes = intervention_observations / fps / 60.0
    edge_person_minutes = edge_observations / fps / 60.0
    other_person_minutes = other_observations / fps / 60.0

    track_count = int(len(track_metrics))
    if track_count > 0:
        mean_dwell = float(track_metrics["valid_analysis_duration_s"].mean())
        median_dwell = float(track_metrics["valid_analysis_duration_s"].median())
        p75_dwell = percentile_or_nan(track_metrics["valid_analysis_duration_s"], 75)
        mean_intervention_dwell = float(track_metrics["intervention_duration_s"].mean())
        median_intervention_dwell = float(track_metrics["intervention_duration_s"].median())
        long_stay_ratio = float(track_metrics["long_stay_valid_analysis"].mean())
        intervention_engaged_ratio = float(track_metrics["intervention_engaged"].mean())
        intervention_persistent_ratio = float(track_metrics["intervention_persistent"].mean())
        multi_zone_ratio = float(track_metrics["multi_zone_track"].mean())
        mean_unique_zones = float(track_metrics["unique_valid_zones"].mean())
        zone_transitions = int(track_metrics["zone_transition_count"].sum())
        intervention_entries = int(track_metrics["intervention_entry_count"].sum())
        median_track_path_length_bl = float(track_metrics["path_length_bl"].median())
        mean_track_path_length_bl = float(track_metrics["path_length_bl"].mean())
    else:
        mean_dwell = median_dwell = p75_dwell = np.nan
        mean_intervention_dwell = median_intervention_dwell = np.nan
        long_stay_ratio = intervention_engaged_ratio = intervention_persistent_ratio = np.nan
        multi_zone_ratio = mean_unique_zones = np.nan
        zone_transitions = intervention_entries = 0
        median_track_path_length_bl = mean_track_path_length_bl = np.nan

    movement_duration = float(movement_segments["dt_s"].sum()) if not movement_segments.empty else 0.0
    movement_duration_by_class = {
        label: (
            float(movement_segments.loc[movement_segments["movement_class"] == label, "dt_s"].sum())
            if not movement_segments.empty else 0.0
        )
        for label in ["stationary", "low_movement", "active_movement"]
    }

    if not movement_segments.empty and movement_segments["dt_s"].sum() > 0:
        mean_speed_bl_s = float(np.average(movement_segments["speed_bl_s"], weights=movement_segments["dt_s"]))
        median_speed_bl_s = float(movement_segments["speed_bl_s"].median())
    else:
        mean_speed_bl_s = np.nan
        median_speed_bl_s = np.nan

    total_path_length_bl = float(movement_segments["distance_bl"].sum()) if not movement_segments.empty else 0.0

    return {
        "sample_id": row.sample_id,
        "pair_id": row.pair_id,
        "school_id": row.school_id,
        "school_name": row.school_name,
        "location_id": row.location_id,
        "location_name": row.location_name,
        "period": row.period,
        "condition": row.condition,
        "post_day": row.post_day,
        "video_id": row.video_id,
        "roi_config_id": row.roi_config_id,
        "source_fps": fps,
        "observed_video_duration_s": observed_video_duration_s,
        "observed_video_duration_min": observed_video_duration_min,
        "mean_occupancy_all_detected": frame_metric("detected_person_count", "mean"),
        "median_occupancy_all_detected": frame_metric("detected_person_count", "median"),
        "peak_occupancy_all_detected": frame_metric("detected_person_count", "max"),
        "mean_occupancy_valid_analysis": frame_metric("occupancy_valid_analysis", "mean"),
        "median_occupancy_valid_analysis": frame_metric("occupancy_valid_analysis", "median"),
        "peak_occupancy_valid_analysis": frame_metric("occupancy_valid_analysis", "max"),
        "valid_analysis_person_minutes": valid_person_minutes,
        "intervention_person_minutes": intervention_person_minutes,
        "edge_circulation_person_minutes": edge_person_minutes,
        "other_analysis_person_minutes": other_person_minutes,
        "intervention_use_ratio_person_time": safe_divide(intervention_observations, valid_person_observations),
        "edge_circulation_use_ratio_person_time": safe_divide(edge_observations, valid_person_observations),
        "other_analysis_use_ratio_person_time": safe_divide(other_observations, valid_person_observations),
        "raw_track_ids": int(postprocess_summary.get("raw_track_ids", 0)),
        "analytical_track_count": track_count,
        "accepted_stitch_links": int(postprocess_summary.get("accepted_stitch_links", 0)),
        "raw_id_reduction_pct": float(postprocess_summary.get("raw_id_reduction_pct", 0.0)),
        "mean_valid_analysis_dwell_s": mean_dwell,
        "median_valid_analysis_dwell_s": median_dwell,
        "p75_valid_analysis_dwell_s": p75_dwell,
        "mean_intervention_dwell_s": mean_intervention_dwell,
        "median_intervention_dwell_s": median_intervention_dwell,
        "long_stay_threshold_s": long_stay_s,
        "long_stay_valid_analysis_ratio": long_stay_ratio,
        "intervention_engaged_track_ratio": intervention_engaged_ratio,
        "intervention_persistent_track_ratio": intervention_persistent_ratio,
        "multi_zone_track_ratio": multi_zone_ratio,
        "mean_unique_valid_zones_per_track": mean_unique_zones,
        "zone_transition_count": zone_transitions,
        "zone_transition_rate_per_video_min": safe_divide(zone_transitions, observed_video_duration_min),
        "intervention_entry_count": intervention_entries,
        "intervention_entry_rate_per_video_min": safe_divide(intervention_entries, observed_video_duration_min),
        "movement_classified_duration_s": movement_duration,
        "stationary_duration_s": movement_duration_by_class["stationary"],
        "low_movement_duration_s": movement_duration_by_class["low_movement"],
        "active_movement_duration_s": movement_duration_by_class["active_movement"],
        "stationary_movement_ratio": safe_divide(movement_duration_by_class["stationary"], movement_duration),
        "low_movement_ratio": safe_divide(movement_duration_by_class["low_movement"], movement_duration),
        "active_movement_ratio": safe_divide(movement_duration_by_class["active_movement"], movement_duration),
        "mean_speed_bl_s": mean_speed_bl_s,
        "median_speed_bl_s": median_speed_bl_s,
        "total_path_length_bl": total_path_length_bl,
        "mean_track_path_length_bl": mean_track_path_length_bl,
        "median_track_path_length_bl": median_track_path_length_bl,
    }


def metric_dictionary() -> pd.DataFrame:
    rows = [
        (
            'mean_occupancy_valid_analysis',
            'Space Use Volume',
            'persons/frame',
            'Mean number of detected persons in valid analysis zones.',
        ),
        (
            'peak_occupancy_valid_analysis',
            'Space Use Volume',
            'persons',
            'Maximum valid-analysis occupancy in one frame.',
        ),
        (
            'valid_analysis_person_minutes',
            'Space Use Volume',
            'person-min',
            'Integrated detected person-time in valid analysis zones.',
        ),
        (
            'median_valid_analysis_dwell_s',
            'Play Duration',
            's',
            'Median observed within-clip analytical-track dwell in valid analysis zones.',
        ),
        (
            'p75_valid_analysis_dwell_s',
            'Play Duration',
            's',
            '75th percentile observed valid-analysis dwell.',
        ),
        (
            'intervention_use_ratio_person_time',
            'Play Behavior',
            'ratio',
            'Fraction of valid detected person-time in the intervention zone.',
        ),
        (
            'edge_circulation_use_ratio_person_time',
            'Movement Pattern in Space',
            'ratio',
            'Fraction of valid detected person-time in edge/circulation zones.',
        ),
        (
            'zone_transition_rate_per_video_min',
            'Movement Pattern in Space',
            'transitions/min',
            'Observed analytical-track zone transitions per video minute.',
        ),
        (
            'active_movement_ratio',
            'Physical Activity Level',
            'ratio',
            'Exploratory image-plane active-movement proxy; not objective MVPA.',
        ),
        (
            'stationary_movement_ratio',
            'Physical Activity Level',
            'ratio',
            'Exploratory stationary movement proxy.',
        ),
        (
            'mean_speed_bl_s',
            'Movement Pattern in Space',
            'body-heights/s',
            'Image-plane movement speed normalized by bbox height; not m/s.',
        ),
        (
            'mean_track_path_length_bl',
            'Movement Pattern in Space',
            'body-heights',
            'Observed image-plane path length normalized by bbox height.',
        ),
    ]
    return pd.DataFrame(rows, columns=["metric", "framework_category", "unit", "definition"])


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build quantitative preliminary metrics from Script 09 outputs."
    )
    parser.add_argument("--school", choices=["S01", "S02", "S03"], default=None)
    parser.add_argument("--long-stay-s", type=float, default=10.0)
    parser.add_argument("--stationary-speed-bl-s", type=float, default=0.10)
    parser.add_argument("--active-speed-bl-s", type=float, default=0.75)
    parser.add_argument("--max-motion-gap-s", type=float, default=0.50)
    parser.add_argument("--require-all", action="store_true")
    args = parser.parse_args()

    if not MANIFEST_PATH.is_file():
        raise FileNotFoundError(f"Manifest not found:\n{MANIFEST_PATH}")
    if args.stationary_speed_bl_s < 0 or args.active_speed_bl_s <= args.stationary_speed_bl_s:
        raise ValueError("Movement thresholds must satisfy 0 <= stationary < active.")

    manifest = pd.read_csv(MANIFEST_PATH)
    selected = manifest[
        manifest["video_available"].map(as_bool)
        & manifest["analysis_include"].map(as_bool)
    ].copy()
    if args.school:
        selected = selected[selected["school_id"] == args.school]
    selected = selected.sort_values(["school_id", "location_id", "period", "condition"]).reset_index(drop=True)

    ready_mask = selected.apply(sample_is_ready, axis=1)
    ready = selected[ready_mask].copy()
    waiting = selected[~ready_mask].copy()

    if args.require_all and not waiting.empty:
        raise RuntimeError(
            f"Not all selected samples completed Script 09. Ready={len(ready)}, waiting={len(waiting)}."
        )
    if ready.empty:
        raise RuntimeError("No Script 09 completed samples are available.")

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    sample_rows = []
    track_frames = []
    movement_frames = []

    print("\n" + "=" * 92)
    print("SCRIPT 10 — QUANTITATIVE PRELIMINARY METRICS")
    print("=" * 92)
    print(f"Selected samples : {len(selected)}")
    print(f"Ready samples    : {len(ready)}")
    print(f"Waiting          : {len(waiting)}")
    print("=" * 92)

    for index, row in enumerate(ready.itertuples(index=False), start=1):
        directory = postprocess_dir(row)
        print(f"[{index:02d}/{len(ready):02d}] {row.sample_id}")

        summary = load_json(directory / "postprocess_summary.json")
        fps = float(summary["source_fps"])
        analytical = read_csv_allow_empty(
            directory / "analytical_tracking_roi.csv"
        )
        track_roi_summary = read_csv_allow_empty(
            directory / "analytical_track_roi_summary.csv"
        )
        frame_spatial = read_csv_allow_empty(
            directory / "frame_spatial_occupancy.csv"
        )
        person_observations = read_csv_allow_empty(
            directory / "person_observations_roi.csv",
            expected_columns=["spatial_zone"],
        )

        movement_segments = build_movement_segments(
            analytical=analytical,
            max_gap_s=args.max_motion_gap_s,
            stationary_speed_bl_s=args.stationary_speed_bl_s,
            active_speed_bl_s=args.active_speed_bl_s,
        )

        if not movement_segments.empty:
            movement_segments.insert(0, "sample_id", row.sample_id)
            movement_segments.insert(1, "school_id", row.school_id)
            movement_segments.insert(2, "location_id", row.location_id)
            movement_segments.insert(3, "period", row.period)
            movement_segments.insert(4, "condition", row.condition)
            movement_frames.append(movement_segments)

        track_metrics = build_track_metrics(
            analytical=analytical,
            track_roi_summary=track_roi_summary,
            movement_segments=movement_segments,
            fps=fps,
            long_stay_s=args.long_stay_s,
        )

        if not track_metrics.empty:
            track_metrics.insert(0, "sample_id", row.sample_id)
            track_metrics.insert(1, "pair_id", row.pair_id)
            track_metrics.insert(2, "school_id", row.school_id)
            track_metrics.insert(3, "location_id", row.location_id)
            track_metrics.insert(4, "period", row.period)
            track_metrics.insert(5, "condition", row.condition)
            track_frames.append(track_metrics)

        sample_rows.append(build_sample_metrics(
            row=row,
            frame_spatial=frame_spatial,
            track_metrics=track_metrics,
            person_observations=person_observations,
            postprocess_summary=summary,
            movement_segments=movement_segments,
            long_stay_s=args.long_stay_s,
        ))

    sample_metrics = pd.DataFrame(sample_rows)
    track_metrics_all = pd.concat(track_frames, ignore_index=True) if track_frames else pd.DataFrame()
    movement_segments_all = pd.concat(movement_frames, ignore_index=True) if movement_frames else pd.DataFrame()

    sample_metrics.to_csv(SAMPLE_METRICS_PATH, index=False, encoding="utf-8-sig")
    track_metrics_all.to_csv(TRACK_METRICS_PATH, index=False, encoding="utf-8-sig")
    movement_segments_all.to_csv(MOVEMENT_SEGMENTS_PATH, index=False, encoding="utf-8-sig")
    metric_dictionary().to_csv(METRIC_DICTIONARY_PATH, index=False, encoding="utf-8-sig")

    summary = {
        "status": "PASS",
        "selected_samples": int(len(selected)),
        "processed_samples": int(len(sample_metrics)),
        "waiting_for_script09": int(len(waiting)),
        "analytical_tracks": int(len(track_metrics_all)),
        "movement_segments": int(len(movement_segments_all)),
        "thresholds": {
            "long_stay_s": args.long_stay_s,
            "stationary_speed_bl_s": args.stationary_speed_bl_s,
            "active_speed_bl_s": args.active_speed_bl_s,
            "max_motion_gap_s": args.max_motion_gap_s,
        },
        "method_notes": {
            "occupancy": "Based on all person detections in valid ROI zones.",
            "dwell": "Within-clip observed analytical-track duration; not unique-student dwell across clips.",
            "movement": "Image-plane body-height-normalized exploratory proxy; not objective MVPA or metres/second.",
        },
    }
    with SUMMARY_PATH.open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)

    print("\n" + "=" * 92)
    print("SCRIPT 10 COMPLETE")
    print("=" * 92)
    print(f"Samples processed : {len(sample_metrics)}")
    print(f"Tracks summarized : {len(track_metrics_all)}")
    print(f"Movement segments : {len(movement_segments_all)}")
    print(f"\nSample metrics:\n{SAMPLE_METRICS_PATH}")
    print(f"\nTrack metrics:\n{TRACK_METRICS_PATH}")
    print(f"\nMovement segments:\n{MOVEMENT_SEGMENTS_PATH}")
    print("=" * 92)


if __name__ == "__main__":
    main()
