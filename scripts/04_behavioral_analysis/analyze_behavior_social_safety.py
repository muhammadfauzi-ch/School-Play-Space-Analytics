from __future__ import annotations

from pathlib import Path
import argparse
import itertools
import json
import math

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MANIFEST_PATH = PROJECT_ROOT / "data" / "02_metadata" / "analysis_video_manifest.csv"
TRACKING_ROOT = PROJECT_ROOT / "outputs" / "05_production_tracking"
METRICS_ROOT = PROJECT_ROOT / "outputs" / "06_quantitative_metrics"
SAMPLE_METRICS_PATH = METRICS_ROOT / "sample_quantitative_metrics.csv"

OUTPUT_ROOT = PROJECT_ROOT / "outputs" / "07_behavior_social_safety"
SAMPLE_OUTPUT_PATH = OUTPUT_ROOT / "sample_behavior_social_safety.csv"
PROXIMITY_EDGES_PATH = OUTPUT_ROOT / "proximity_edges.csv"
SAFETY_CANDIDATES_PATH = OUTPUT_ROOT / "safety_candidate_frames.csv"
METRIC_DICTIONARY_PATH = OUTPUT_ROOT / "behavior_social_safety_metric_dictionary.csv"
SUMMARY_PATH = OUTPUT_ROOT / "behavior_social_safety_summary.json"

VALID_ANALYSIS_ZONES = {"intervention", "edge_circulation", "other_analysis"}


def as_bool(value) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"true", "1", "yes", "y"}


def safe_divide(numerator: float, denominator: float) -> float:
    if denominator is None or not np.isfinite(denominator) or abs(denominator) <= 1e-12:
        return np.nan
    return float(numerator / denominator)


def postprocess_dir(row) -> Path:
    return (
        TRACKING_ROOT
        / str(row.school_id)
        / str(row.location_id)
        / str(row.sample_id)
        / "postprocess"
    )


def sample_is_ready(row) -> bool:
    directory = postprocess_dir(row)
    required = [
        directory / "_POSTPROCESS_SUCCESS.json",
        directory / "postprocess_summary.json",
        directory / "analytical_tracking_roi.csv",
    ]
    return all(path.is_file() for path in required)


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def add_local_motion_vectors(
    analytical: pd.DataFrame,
    fps: float,
    window_s: float,
) -> pd.DataFrame:
    """Estimate within-track image-plane velocity and BL/s speed."""
    output = analytical.copy()
    output["vx_px_s"] = np.nan
    output["vy_px_s"] = np.nan
    output["speed_bl_s"] = np.nan

    if output.empty:
        return output

    lag_frames = max(1, int(round(fps * window_s)))

    for (_, _), group in output.groupby(
        ["analytical_track_id", "raw_track_id"], sort=False
    ):
        group = group.sort_values(["frame_index", "timestamp_s"])
        shifted = group.shift(lag_frames)
        dt = group["timestamp_s"] - shifted["timestamp_s"]
        dx = group["foot_x"] - shifted["foot_x"]
        dy = group["foot_y"] - shifted["foot_y"]
        height_current = (group["y2"] - group["y1"]).abs()
        height_previous = (shifted["y2"] - shifted["y1"]).abs()
        body_height = (height_current + height_previous) / 2.0

        valid = (
            dt.notna()
            & (dt > 0)
            & (dt <= max(1.0, window_s * 3.0))
            & body_height.notna()
            & (body_height > 1.0)
        )
        indices = group.index[valid]
        if len(indices) == 0:
            continue

        vx = dx.loc[indices] / dt.loc[indices]
        vy = dy.loc[indices] / dt.loc[indices]
        speed_px_s = np.sqrt(vx**2 + vy**2)

        output.loc[indices, "vx_px_s"] = vx
        output.loc[indices, "vy_px_s"] = vy
        output.loc[indices, "speed_bl_s"] = speed_px_s / body_height.loc[indices]

    return output


def connected_components(
    nodes: list[int],
    edges: list[tuple[int, int]],
) -> list[list[int]]:
    adjacency = {node: set() for node in nodes}
    for a, b in edges:
        adjacency.setdefault(a, set()).add(b)
        adjacency.setdefault(b, set()).add(a)

    visited = set()
    components = []

    for node in adjacency:
        if node in visited:
            continue
        stack = [node]
        component = []
        while stack:
            current = stack.pop()
            if current in visited:
                continue
            visited.add(current)
            component.append(current)
            stack.extend(adjacency.get(current, set()) - visited)
        components.append(component)

    return components


def pair_key(id_a: int, id_b: int) -> tuple[int, int]:
    return tuple(sorted((int(id_a), int(id_b))))


def analyze_sample(
    row,
    quantitative_row: pd.Series,
    sample_interval_s: float,
    motion_window_s: float,
    proximity_threshold_bl: float,
    close_threshold_bl: float,
    crowd_group_min: int,
    congestion_group_min: int,
    rapid_speed_bl_s: float,
    active_speed_bl_s: float,
    convergence_speed_bl_s: float,
    min_network_proximity_s: float,
) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    directory = postprocess_dir(row)
    summary = load_json(directory / "postprocess_summary.json")
    fps = float(summary["source_fps"])
    if fps <= 0:
        raise RuntimeError(f"Invalid FPS for {row.sample_id}.")

    analytical_path = directory / "analytical_tracking_roi.csv"
    try:
        analytical = pd.read_csv(analytical_path)
    except pd.errors.EmptyDataError:
        analytical = pd.DataFrame()

    required = {
        "frame_index", "timestamp_s", "analytical_track_id", "raw_track_id",
        "foot_x", "foot_y", "x1", "y1", "x2", "y2", "spatial_zone",
    }
    missing = required.difference(analytical.columns)
    if missing:
        # A postprocessed clip can legitimately contain zero analytical tracks.
        # In that case Script 09 may write an empty/partial-schema CSV because
        # there were no tracked observations to receive ROI columns. Treat that
        # as a valid zero-user sample, not as a pipeline failure.
        if analytical.empty:
            numeric_columns = {
                "frame_index", "timestamp_s", "analytical_track_id", "raw_track_id",
                "foot_x", "foot_y", "x1", "y1", "x2", "y2",
            }
            for column in missing:
                dtype = "float64" if column in numeric_columns else "object"
                analytical[column] = pd.Series(dtype=dtype)
        else:
            raise RuntimeError(
                f"{analytical_path} contains observations but is missing required "
                f"columns: {sorted(missing)}"
            )

    analytical = add_local_motion_vectors(
        analytical=analytical,
        fps=fps,
        window_s=motion_window_s,
    )

    step_frames = max(1, int(round(fps * sample_interval_s)))
    sampled = analytical[(analytical["frame_index"] % step_frames) == 0].copy()
    sampled = sampled[sampled["spatial_zone"].isin(VALID_ANALYSIS_ZONES)].copy()

    pair_stats: dict[tuple[int, int], dict] = {}
    candidate_rows = []
    sampled_frame_ids = sorted(sampled["frame_index"].unique())

    frames_with_valid_users = 0
    frames_with_2plus = 0
    frames_with_proximity = 0
    largest_group_sizes = []

    close_pair_observation_count = 0
    crowding_count = 0
    congestion_count = 0
    rapid_count = 0
    near_contact_count = 0

    for frame_index in sampled_frame_ids:
        frame = sampled[sampled["frame_index"] == frame_index].copy()
        if frame.empty:
            continue

        frames_with_valid_users += 1
        timestamp_s = float(frame["timestamp_s"].median())
        ids = frame["analytical_track_id"].astype(int).tolist()
        frame_lookup = {
            int(r.analytical_track_id): r
            for r in frame.itertuples(index=False)
        }

        proximity_edges = []
        if len(ids) >= 2:
            frames_with_2plus += 1

        for id_a, id_b in itertools.combinations(ids, 2):
            a = frame_lookup[id_a]
            b = frame_lookup[id_b]

            height_a = abs(float(a.y2 - a.y1))
            height_b = abs(float(b.y2 - b.y1))
            body_height = (height_a + height_b) / 2.0
            if body_height <= 1.0:
                continue

            dx = float(b.foot_x - a.foot_x)
            dy = float(b.foot_y - a.foot_y)
            distance_px = math.hypot(dx, dy)
            distance_bl = distance_px / body_height
            key = pair_key(id_a, id_b)

            if distance_bl <= proximity_threshold_bl:
                proximity_edges.append(key)
                stats = pair_stats.setdefault(
                    key,
                    {
                        "proximity_sample_count": 0,
                        "close_sample_count": 0,
                        "minimum_distance_bl": math.inf,
                    },
                )
                stats["proximity_sample_count"] += 1
                stats["minimum_distance_bl"] = min(stats["minimum_distance_bl"], distance_bl)

            if distance_bl <= close_threshold_bl:
                stats = pair_stats.setdefault(
                    key,
                    {
                        "proximity_sample_count": 0,
                        "close_sample_count": 0,
                        "minimum_distance_bl": math.inf,
                    },
                )
                stats["close_sample_count"] += 1
                stats["minimum_distance_bl"] = min(stats["minimum_distance_bl"], distance_bl)
                close_pair_observation_count += 1

            speed_a = float(a.speed_bl_s) if pd.notna(a.speed_bl_s) else np.nan
            speed_b = float(b.speed_bl_s) if pd.notna(b.speed_bl_s) else np.nan

            if (
                distance_bl <= proximity_threshold_bl
                and (
                    (np.isfinite(speed_a) and speed_a >= active_speed_bl_s)
                    or (np.isfinite(speed_b) and speed_b >= active_speed_bl_s)
                )
                and pd.notna(a.vx_px_s)
                and pd.notna(a.vy_px_s)
                and pd.notna(b.vx_px_s)
                and pd.notna(b.vy_px_s)
                and distance_px > 1e-9
            ):
                rel_vx = float(b.vx_px_s - a.vx_px_s)
                rel_vy = float(b.vy_px_s - a.vy_px_s)
                radial_velocity_px_s = ((dx * rel_vx) + (dy * rel_vy)) / distance_px
                radial_velocity_bl_s = radial_velocity_px_s / body_height

                if radial_velocity_bl_s <= -abs(convergence_speed_bl_s):
                    near_contact_count += 1
                    candidate_rows.append({
                        "sample_id": row.sample_id,
                        "school_id": row.school_id,
                        "location_id": row.location_id,
                        "period": row.period,
                        "condition": row.condition,
                        "frame_index": int(frame_index),
                        "timestamp_s": timestamp_s,
                        "candidate_type": "near_contact_converging",
                        "analytical_track_ids": f"{key[0]}|{key[1]}",
                        "zone": f"{a.spatial_zone}|{b.spatial_zone}",
                        "distance_bl": float(distance_bl),
                        "speed_bl_s": float(np.nanmax([speed_a, speed_b])),
                        "details": (
                            "Close-proximity converging trajectory candidate; "
                            "requires visual confirmation."
                        ),
                    })

        if proximity_edges:
            frames_with_proximity += 1

        components = connected_components(ids, proximity_edges)
        largest_group = max((len(component) for component in components), default=1)
        largest_group_sizes.append(largest_group)

        crowd_components = [component for component in components if len(component) >= crowd_group_min]
        if crowd_components:
            crowding_count += 1
            largest_crowd = max(crowd_components, key=len)
            candidate_rows.append({
                "sample_id": row.sample_id,
                "school_id": row.school_id,
                "location_id": row.location_id,
                "period": row.period,
                "condition": row.condition,
                "frame_index": int(frame_index),
                "timestamp_s": timestamp_s,
                "candidate_type": "crowding",
                "analytical_track_ids": "|".join(str(value) for value in sorted(largest_crowd)),
                "zone": "mixed_or_valid_analysis",
                "distance_bl": np.nan,
                "speed_bl_s": np.nan,
                "details": (
                    f"Proximity-connected component size={len(largest_crowd)}; "
                    "candidate only."
                ),
            })

        edge_ids = [
            int(r.analytical_track_id)
            for r in frame.itertuples(index=False)
            if str(r.spatial_zone) == "edge_circulation"
        ]
        edge_set = set(edge_ids)
        edge_proximity_edges = [
            edge for edge in proximity_edges
            if edge[0] in edge_set and edge[1] in edge_set
        ]
        edge_components = connected_components(edge_ids, edge_proximity_edges)
        congested_components = [
            component for component in edge_components
            if len(component) >= congestion_group_min
        ]
        if congested_components:
            congestion_count += 1
            largest_congestion = max(congested_components, key=len)
            candidate_rows.append({
                "sample_id": row.sample_id,
                "school_id": row.school_id,
                "location_id": row.location_id,
                "period": row.period,
                "condition": row.condition,
                "frame_index": int(frame_index),
                "timestamp_s": timestamp_s,
                "candidate_type": "circulation_congestion",
                "analytical_track_ids": "|".join(str(value) for value in sorted(largest_congestion)),
                "zone": "edge_circulation",
                "distance_bl": np.nan,
                "speed_bl_s": np.nan,
                "details": (
                    f"Edge/circulation proximity group size={len(largest_congestion)}; "
                    "candidate only."
                ),
            })

        rapid_rows = frame[
            pd.to_numeric(frame["speed_bl_s"], errors="coerce") >= rapid_speed_bl_s
        ]
        for rapid in rapid_rows.itertuples(index=False):
            rapid_count += 1
            candidate_rows.append({
                "sample_id": row.sample_id,
                "school_id": row.school_id,
                "location_id": row.location_id,
                "period": row.period,
                "condition": row.condition,
                "frame_index": int(frame_index),
                "timestamp_s": timestamp_s,
                "candidate_type": "rapid_movement",
                "analytical_track_ids": str(int(rapid.analytical_track_id)),
                "zone": str(rapid.spatial_zone),
                "distance_bl": np.nan,
                "speed_bl_s": float(rapid.speed_bl_s),
                "details": (
                    "High image-plane movement-speed candidate; not a safety incident "
                    "without visual confirmation."
                ),
            })

    edge_rows = []
    for (id_a, id_b), stats in pair_stats.items():
        proximity_duration_s = stats["proximity_sample_count"] * sample_interval_s
        close_duration_s = stats["close_sample_count"] * sample_interval_s
        if proximity_duration_s < min_network_proximity_s:
            continue
        edge_rows.append({
            "sample_id": row.sample_id,
            "pair_id": row.pair_id,
            "school_id": row.school_id,
            "location_id": row.location_id,
            "period": row.period,
            "condition": row.condition,
            "analytical_track_id_a": id_a,
            "analytical_track_id_b": id_b,
            "proximity_duration_s": proximity_duration_s,
            "close_contact_duration_s": close_duration_s,
            "minimum_distance_bl": float(stats["minimum_distance_bl"]),
            "network_definition": (
                "Anonymous within-clip proximity/co-use edge; not proof of social interaction."
            ),
        })

    proximity_edges_df = pd.DataFrame(edge_rows)
    candidates_df = pd.DataFrame(candidate_rows)
    video_duration_min = float(quantitative_row["observed_video_duration_min"])

    proximity_edge_count = int(len(proximity_edges_df))
    mean_proximity_duration = (
        float(proximity_edges_df["proximity_duration_s"].mean())
        if proximity_edge_count > 0 else np.nan
    )

    behavior_metrics = {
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
        "intervention_engaged_track_ratio": float(quantitative_row["intervention_engaged_track_ratio"]),
        "intervention_persistent_track_ratio": float(quantitative_row["intervention_persistent_track_ratio"]),
        "multi_zone_track_ratio": float(quantitative_row["multi_zone_track_ratio"]),
        "mean_unique_valid_zones_per_track": float(quantitative_row["mean_unique_valid_zones_per_track"]),
        "stationary_movement_ratio": float(quantitative_row["stationary_movement_ratio"]),
        "low_movement_ratio": float(quantitative_row["low_movement_ratio"]),
        "active_movement_ratio": float(quantitative_row["active_movement_ratio"]),
        "mean_speed_bl_s": float(quantitative_row["mean_speed_bl_s"]),
        "sample_interval_s": sample_interval_s,
        "sampled_frames": int(len(sampled_frame_ids)),
        "sampled_frames_with_valid_users": int(frames_with_valid_users),
        "sampled_frames_with_2plus_users": int(frames_with_2plus),
        "simultaneous_multiuser_frame_ratio": safe_divide(frames_with_2plus, frames_with_valid_users),
        "proximity_co_use_frame_ratio": safe_divide(frames_with_proximity, frames_with_2plus),
        "mean_largest_proximity_group_size": (
            float(np.mean(largest_group_sizes)) if largest_group_sizes else np.nan
        ),
        "proximity_network_edge_count": proximity_edge_count,
        "mean_proximity_duration_s": mean_proximity_duration,
        "close_contact_pair_observation_count": int(close_pair_observation_count),
        "close_contact_pair_rate_per_video_min": safe_divide(close_pair_observation_count, video_duration_min),
        "crowding_candidate_frame_count": int(crowding_count),
        "crowding_candidate_rate_per_video_min": safe_divide(crowding_count, video_duration_min),
        "circulation_congestion_candidate_frame_count": int(congestion_count),
        "circulation_congestion_candidate_rate_per_video_min": safe_divide(congestion_count, video_duration_min),
        "rapid_movement_candidate_count": int(rapid_count),
        "rapid_movement_candidate_rate_per_video_min": safe_divide(rapid_count, video_duration_min),
        "near_contact_converging_candidate_count": int(near_contact_count),
        "near_contact_converging_candidate_rate_per_video_min": safe_divide(near_contact_count, video_duration_min),
    }

    return behavior_metrics, proximity_edges_df, candidates_df


def metric_dictionary() -> pd.DataFrame:
    rows = [
        (
            'intervention_engaged_track_ratio',
            'Play Behavior',
            'ratio',
            'Share of analytical tracks with any observed intervention-zone use.',
            'Behavioral engagement indicator.',
        ),
        (
            'intervention_persistent_track_ratio',
            'Play Behavior',
            'ratio',
            'Share of analytical tracks with persistent intervention-zone use.',
            'Persistent engagement indicator.',
        ),
        (
            'active_movement_ratio',
            'Physical Activity Level',
            'ratio',
            'Exploratory image-plane active-movement proxy from Script 10.',
            'Not objective MVPA or health outcome.',
        ),
        (
            'simultaneous_multiuser_frame_ratio',
            'Social Play and Interaction',
            'ratio',
            'Share of sampled valid-user frames containing at least two tracks.',
            'Co-use only; does not establish interaction.',
        ),
        (
            'proximity_co_use_frame_ratio',
            'Social Play and Interaction',
            'ratio',
            'Share of sampled multi-user frames with at least one proximity pair.',
            'Anonymous proximity/co-use proxy.',
        ),
        (
            'crowding_candidate_rate_per_video_min',
            'Safety and Behavioral Constraints',
            'candidate sampled frames/min',
            'Rate of sampled frames with a proximity-connected group at or above the crowd threshold.',
            'Candidate only; visual confirmation required.',
        ),
        (
            'circulation_congestion_candidate_rate_per_video_min',
            'Safety and Behavioral Constraints',
            'candidate sampled frames/min',
            'Rate of sampled frames with a proximity-connected group in circulation zones.',
            'Candidate only; visual confirmation required.',
        ),
        (
            'rapid_movement_candidate_rate_per_video_min',
            'Safety and Behavioral Constraints',
            'candidate person-observations/min',
            'Rate of sampled person observations above the rapid-speed threshold.',
            'Not a safety incident by itself.',
        ),
        (
            'near_contact_converging_candidate_rate_per_video_min',
            'Safety and Behavioral Constraints',
            'candidate pair-observations/min',
            'Rate of close, converging, active movement pair candidates.',
            'Candidate only; visual confirmation required.',
        ),
    ]
    return pd.DataFrame(
        rows,
        columns=["metric", "framework_category", "unit", "definition", "interpretation_limit"],
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Build behavior, activity-proxy, social co-use, and safety candidate "
            "metrics from Script 09/10 outputs."
        )
    )
    parser.add_argument("--school", choices=["S01", "S02", "S03"], default=None)
    parser.add_argument("--sample-interval-s", type=float, default=0.50)
    parser.add_argument("--motion-window-s", type=float, default=0.25)
    parser.add_argument("--proximity-threshold-bl", type=float, default=1.50)
    parser.add_argument("--close-threshold-bl", type=float, default=0.75)
    parser.add_argument("--crowd-group-min", type=int, default=4)
    parser.add_argument("--congestion-group-min", type=int, default=3)
    parser.add_argument("--rapid-speed-bl-s", type=float, default=1.50)
    parser.add_argument("--active-speed-bl-s", type=float, default=0.75)
    parser.add_argument("--convergence-speed-bl-s", type=float, default=0.25)
    parser.add_argument("--min-network-proximity-s", type=float, default=1.0)
    parser.add_argument("--require-all", action="store_true")
    args = parser.parse_args()

    if not MANIFEST_PATH.is_file():
        raise FileNotFoundError(f"Manifest missing:\n{MANIFEST_PATH}")
    if not SAMPLE_METRICS_PATH.is_file():
        raise FileNotFoundError(f"Script 10 sample metrics not found:\n{SAMPLE_METRICS_PATH}")
    if (
        args.sample_interval_s <= 0
        or args.proximity_threshold_bl <= 0
        or args.close_threshold_bl <= 0
        or args.close_threshold_bl >= args.proximity_threshold_bl
    ):
        raise ValueError("Invalid temporal/proximity thresholds.")

    manifest = pd.read_csv(MANIFEST_PATH)
    quantitative = pd.read_csv(SAMPLE_METRICS_PATH)

    selected = manifest[
        manifest["video_available"].map(as_bool)
        & manifest["analysis_include"].map(as_bool)
    ].copy()
    if args.school:
        selected = selected[selected["school_id"] == args.school]

    quantitative_ids = set(quantitative["sample_id"].astype(str))
    ready_rows = []
    waiting_rows = []
    for row in selected.itertuples(index=False):
        if sample_is_ready(row) and str(row.sample_id) in quantitative_ids:
            ready_rows.append(row)
        else:
            waiting_rows.append(row)

    if args.require_all and waiting_rows:
        raise RuntimeError(
            f"Not all selected samples are ready for Script 11. Ready={len(ready_rows)}, waiting={len(waiting_rows)}."
        )
    if not ready_rows:
        raise RuntimeError("No samples are ready for Script 11.")

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    quantitative_lookup = quantitative.set_index("sample_id")
    sample_rows = []
    edge_frames = []
    candidate_frames = []

    print("\n" + "=" * 96)
    print("SCRIPT 11 — BEHAVIOR + SOCIAL CO-USE + SAFETY CANDIDATES")
    print("=" * 96)
    print(f"Ready samples : {len(ready_rows)}")
    print(f"Waiting       : {len(waiting_rows)}")
    print("=" * 96)

    for index, row in enumerate(ready_rows, start=1):
        print(f"[{index:02d}/{len(ready_rows):02d}] {row.sample_id}")
        quantitative_row = quantitative_lookup.loc[row.sample_id]
        sample_result, edges, candidates = analyze_sample(
            row=row,
            quantitative_row=quantitative_row,
            sample_interval_s=args.sample_interval_s,
            motion_window_s=args.motion_window_s,
            proximity_threshold_bl=args.proximity_threshold_bl,
            close_threshold_bl=args.close_threshold_bl,
            crowd_group_min=args.crowd_group_min,
            congestion_group_min=args.congestion_group_min,
            rapid_speed_bl_s=args.rapid_speed_bl_s,
            active_speed_bl_s=args.active_speed_bl_s,
            convergence_speed_bl_s=args.convergence_speed_bl_s,
            min_network_proximity_s=args.min_network_proximity_s,
        )
        sample_rows.append(sample_result)
        if not edges.empty:
            edge_frames.append(edges)
        if not candidates.empty:
            candidate_frames.append(candidates)

    sample_output = pd.DataFrame(sample_rows)
    proximity_output = pd.concat(edge_frames, ignore_index=True) if edge_frames else pd.DataFrame()
    safety_output = pd.concat(candidate_frames, ignore_index=True) if candidate_frames else pd.DataFrame()

    sample_output.to_csv(SAMPLE_OUTPUT_PATH, index=False, encoding="utf-8-sig")
    proximity_output.to_csv(PROXIMITY_EDGES_PATH, index=False, encoding="utf-8-sig")
    safety_output.to_csv(SAFETY_CANDIDATES_PATH, index=False, encoding="utf-8-sig")
    metric_dictionary().to_csv(METRIC_DICTIONARY_PATH, index=False, encoding="utf-8-sig")

    summary = {
        "status": "PASS",
        "processed_samples": int(len(sample_output)),
        "waiting_samples": int(len(waiting_rows)),
        "proximity_network_edges": int(len(proximity_output)),
        "safety_candidate_rows": int(len(safety_output)),
        "thresholds": {
            "sample_interval_s": args.sample_interval_s,
            "motion_window_s": args.motion_window_s,
            "proximity_threshold_bl": args.proximity_threshold_bl,
            "close_threshold_bl": args.close_threshold_bl,
            "crowd_group_min": args.crowd_group_min,
            "congestion_group_min": args.congestion_group_min,
            "rapid_speed_bl_s": args.rapid_speed_bl_s,
            "active_speed_bl_s": args.active_speed_bl_s,
            "convergence_speed_bl_s": args.convergence_speed_bl_s,
            "min_network_proximity_s": args.min_network_proximity_s,
        },
        "method_notes": {
            "social": "Proximity/co-use network is anonymous and within-clip only; proximity does not prove interaction.",
            "safety": "Outputs are safety-related behavioral candidates, not confirmed incidents; visual confirmation is required.",
            "activity": "Movement is an image-plane body-height-normalized behavioral proxy, not objective MVPA or a health outcome.",
        },
    }
    with SUMMARY_PATH.open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)

    print("\n" + "=" * 96)
    print("SCRIPT 11 COMPLETE")
    print("=" * 96)
    print(f"Samples processed      : {len(sample_output)}")
    print(f"Proximity network edges: {len(proximity_output)}")
    print(f"Safety candidate rows  : {len(safety_output)}")
    print(f"\nSample metrics:\n{SAMPLE_OUTPUT_PATH}")
    print(f"\nCandidate timestamps:\n{SAFETY_CANDIDATES_PATH}")
    print("=" * 96)


if __name__ == "__main__":
    main()
