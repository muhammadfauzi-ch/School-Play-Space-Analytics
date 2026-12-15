from __future__ import annotations

from pathlib import Path
import argparse
import json

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MANIFEST_PATH = PROJECT_ROOT / "data" / "02_metadata" / "analysis_video_manifest.csv"
QUANT_PATH = PROJECT_ROOT / "outputs" / "06_quantitative_metrics" / "sample_quantitative_metrics.csv"
BEHAVIOR_PATH = PROJECT_ROOT / "outputs" / "07_behavior_social_safety" / "sample_behavior_social_safety.csv"

OUTPUT_ROOT = PROJECT_ROOT / "outputs" / "08_prepost_comparison"
MASTER_SAMPLE_PATH = OUTPUT_ROOT / "analysis_results_master.csv"
PAIR_LONG_PATH = OUTPUT_ROOT / "paired_prepost_long.csv"
LOCATION_SUMMARY_PATH = OUTPUT_ROOT / "location_prepost_summary.csv"
SCHOOL_SUMMARY_PATH = OUTPUT_ROOT / "school_prepost_summary.csv"
OVERALL_SUMMARY_PATH = OUTPUT_ROOT / "overall_prepost_summary.csv"
IMPACT_MAGNITUDE_PATH = OUTPUT_ROOT / "location_renovation_impact_magnitude.csv"
METRIC_DICTIONARY_PATH = OUTPUT_ROOT / "comparison_metric_dictionary.csv"
SUMMARY_JSON_PATH = OUTPUT_ROOT / "preliminary_comparison_summary.json"
EXPLORATORY_TESTS_PATH = OUTPUT_ROOT / "exploratory_overall_paired_tests.csv"


# metric, framework category, unit, interpretation direction
# interpretation_direction:
#   context
#   higher_engagement
#   higher_activity
#   lower_safety_constraint
METRICS = [
    ("mean_occupancy_valid_analysis", "Space Use Volume", "persons/frame", "context"),
    ("peak_occupancy_valid_analysis", "Space Use Volume", "persons", "context"),
    ("valid_analysis_person_minutes", "Space Use Volume", "person-min", "context"),
    ("median_valid_analysis_dwell_s", "Play Duration", "s", "higher_engagement"),
    ("p75_valid_analysis_dwell_s", "Play Duration", "s", "higher_engagement"),
    ("long_stay_valid_analysis_ratio", "Play Duration", "ratio", "higher_engagement"),
    ("intervention_use_ratio_person_time", "Play Behavior", "ratio", "higher_engagement"),
    ("intervention_engaged_track_ratio", "Play Behavior", "ratio", "higher_engagement"),
    ("intervention_persistent_track_ratio", "Play Behavior", "ratio", "higher_engagement"),
    ("edge_circulation_use_ratio_person_time", "Movement Pattern in Space", "ratio", "context"),
    ("zone_transition_rate_per_video_min", "Movement Pattern in Space", "transitions/min", "context"),
    (
        'intervention_entry_rate_per_video_min',
        'Movement Pattern in Space',
        'entries/min',
        'higher_engagement',
    ),
    ("mean_track_path_length_bl", "Movement Pattern in Space", "body-heights", "higher_activity"),
    ("mean_speed_bl_s", "Movement Pattern in Space", "body-heights/s", "higher_activity"),
    ("stationary_movement_ratio", "Physical Activity Level", "ratio", "context"),
    ("low_movement_ratio", "Physical Activity Level", "ratio", "context"),
    ("active_movement_ratio", "Physical Activity Level", "ratio", "higher_activity"),
    ("multi_zone_track_ratio", "Play Behavior", "ratio", "context"),
    ("mean_unique_valid_zones_per_track", "Movement Pattern in Space", "zones/track", "context"),
    ("simultaneous_multiuser_frame_ratio", "Social Play and Interaction", "ratio", "context"),
    ("proximity_co_use_frame_ratio", "Social Play and Interaction", "ratio", "context"),
    ("mean_largest_proximity_group_size", "Social Play and Interaction", "persons", "context"),
    ("proximity_network_edge_count", "Social Play and Interaction", "edges/clip", "context"),
    (
        'close_contact_pair_rate_per_video_min',
        'Safety and Behavioral Constraints',
        'candidate pair-observations/min',
        'lower_safety_constraint',
    ),
    (
        'crowding_candidate_rate_per_video_min',
        'Safety and Behavioral Constraints',
        'candidate sampled frames/min',
        'lower_safety_constraint',
    ),
    (
        'circulation_congestion_candidate_rate_per_video_min',
        'Safety and Behavioral Constraints',
        'candidate sampled frames/min',
        'lower_safety_constraint',
    ),
    (
        'rapid_movement_candidate_rate_per_video_min',
        'Safety and Behavioral Constraints',
        'candidate person-observations/min',
        'context',
    ),
    (
        'near_contact_converging_candidate_rate_per_video_min',
        'Safety and Behavioral Constraints',
        'candidate pair-observations/min',
        'lower_safety_constraint',
    ),
]


def as_bool(value) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"true", "1", "yes", "y"}


def safe_float(value) -> float:
    try:
        output = float(value)
    except (TypeError, ValueError):
        return np.nan
    return output if np.isfinite(output) else np.nan


def symmetric_percent_change(pre: float, post: float) -> float:
    """Bounded symmetric percent change in [-200, 200]."""
    if not np.isfinite(pre) or not np.isfinite(post):
        return np.nan
    denominator = abs(pre) + abs(post)
    if denominator <= 1e-12:
        return 0.0
    return float(200.0 * (post - pre) / denominator)


def ordinary_percent_change(pre: float, post: float) -> float:
    if not np.isfinite(pre) or not np.isfinite(post) or abs(pre) <= 1e-12:
        return np.nan
    return float((post - pre) / abs(pre) * 100.0)


def favorable_label(direction: str, pre: float, post: float) -> str:
    """Apply directional favorability only where pre-specified."""
    if not np.isfinite(pre) or not np.isfinite(post):
        return ""
    delta = post - pre
    if abs(delta) <= 1e-12:
        return "no_change"
    if direction in {"higher_engagement", "higher_activity"}:
        return "favorable" if delta > 0 else "unfavorable"
    if direction == "lower_safety_constraint":
        return "favorable" if delta < 0 else "unfavorable"
    return "context_dependent"


def build_master_sample_table(
    quantitative: pd.DataFrame,
    behavior: pd.DataFrame,
) -> pd.DataFrame:
    """Merge Script 10 and Script 11 sample-level outputs."""
    duplicate_metadata = [
        "pair_id", "school_id", "school_name", "location_id", "location_name",
        "period", "condition", "post_day", "video_id",
        "intervention_engaged_track_ratio", "intervention_persistent_track_ratio",
        "multi_zone_track_ratio", "mean_unique_valid_zones_per_track",
        "stationary_movement_ratio", "low_movement_ratio", "active_movement_ratio",
        "mean_speed_bl_s",
    ]
    behavior_unique = behavior.drop(
        columns=[column for column in duplicate_metadata if column in behavior.columns]
    )
    return quantitative.merge(
        behavior_unique,
        on="sample_id",
        how="inner",
        validate="one_to_one",
    )


def build_pair_long(
    master: pd.DataFrame,
    manifest: pd.DataFrame,
) -> pd.DataFrame:
    manifest_pairs = (
        manifest[["pair_id", "paired_comparison_available", "comparison_status"]]
        .drop_duplicates()
        .set_index("pair_id")
        .to_dict(orient="index")
    )
    metric_lookup = {
        metric: {
            "framework_category": category,
            "unit": unit,
            "interpretation_direction": direction,
        }
        for metric, category, unit, direction in METRICS
    }

    rows = []
    for pair_id, group in master.groupby("pair_id", sort=False):
        status = manifest_pairs.get(pair_id, {})
        if str(status.get("comparison_status", "")) != "complete_pair":
            continue

        pre = group[group["condition"] == "pre"]
        post = group[group["condition"] == "post"]
        if len(pre) != 1 or len(post) != 1:
            continue

        pre_row = pre.iloc[0]
        post_row = post.iloc[0]

        for metric, meta in metric_lookup.items():
            if metric not in master.columns:
                continue
            pre_value = safe_float(pre_row[metric])
            post_value = safe_float(post_row[metric])
            if not np.isfinite(pre_value) and not np.isfinite(post_value):
                continue

            absolute_change = (
                post_value - pre_value
                if np.isfinite(pre_value) and np.isfinite(post_value)
                else np.nan
            )
            if np.isfinite(absolute_change):
                if absolute_change > 0:
                    change_direction = "increase"
                elif absolute_change < 0:
                    change_direction = "decrease"
                else:
                    change_direction = "no_change"
            else:
                change_direction = ""

            rows.append({
                "pair_id": pair_id,
                "school_id": pre_row["school_id"],
                "school_name": pre_row["school_name"],
                "location_id": pre_row["location_id"],
                "location_name": pre_row["location_name"],
                "period": pre_row["period"],
                "metric": metric,
                "framework_category": meta["framework_category"],
                "unit": meta["unit"],
                "interpretation_direction": meta["interpretation_direction"],
                "pre_value": pre_value,
                "post_value": post_value,
                "absolute_change": absolute_change,
                "percent_change": ordinary_percent_change(pre_value, post_value),
                "symmetric_percent_change": symmetric_percent_change(pre_value, post_value),
                "change_direction": change_direction,
                "favorable_change": favorable_label(
                    meta["interpretation_direction"], pre_value, post_value
                ),
            })

    return pd.DataFrame(rows)


def aggregate_prepost(
    pair_long: pd.DataFrame,
    group_columns: list[str],
) -> pd.DataFrame:
    if pair_long.empty:
        return pd.DataFrame()

    grouping = group_columns + [
        "metric", "framework_category", "unit", "interpretation_direction"
    ]
    rows = []

    for keys, group in pair_long.groupby(grouping, dropna=False, sort=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        key_map = dict(zip(grouping, keys))
        paired = group[
            np.isfinite(group["pre_value"])
            & np.isfinite(group["post_value"])
        ].copy()
        if paired.empty:
            continue

        mean_pre = float(paired["pre_value"].mean())
        mean_post = float(paired["post_value"].mean())
        differences = paired["post_value"] - paired["pre_value"]

        rows.append({
            **key_map,
            "paired_observations": int(len(paired)),
            "mean_pre": mean_pre,
            "mean_post": mean_post,
            "mean_absolute_change": float(differences.mean()),
            "median_absolute_change": float(differences.median()),
            "percent_change_from_group_means": ordinary_percent_change(mean_pre, mean_post),
            "symmetric_percent_change_from_group_means": symmetric_percent_change(mean_pre, mean_post),
            "mean_pairwise_symmetric_percent_change": float(paired["symmetric_percent_change"].mean()),
            "favorable_pair_count": int((paired["favorable_change"] == "favorable").sum()),
            "unfavorable_pair_count": int((paired["favorable_change"] == "unfavorable").sum()),
            "context_dependent_pair_count": int((paired["favorable_change"] == "context_dependent").sum()),
        })

    return pd.DataFrame(rows)


def build_impact_magnitude(location_summary: pd.DataFrame) -> pd.DataFrame:
    """Rank locations by change magnitude, not better/worse outcome."""
    if location_summary.empty:
        return pd.DataFrame()

    rows = []
    group_columns = ["school_id", "school_name", "location_id", "location_name"]
    for keys, group in location_summary.groupby(group_columns, sort=False):
        school_id, school_name, location_id, location_name = keys
        valid = group[
            np.isfinite(group["mean_pairwise_symmetric_percent_change"])
        ].copy()
        if valid.empty:
            continue

        valid["_abs_change"] = valid["mean_pairwise_symmetric_percent_change"].abs()
        domain_magnitudes = (
            valid.groupby("framework_category")["_abs_change"].median().to_dict()
        )
        safety = valid[
            valid["framework_category"] == "Safety and Behavioral Constraints"
        ]

        rows.append({
            "school_id": school_id,
            "school_name": school_name,
            "location_id": location_id,
            "location_name": location_name,
            "metrics_available": int(len(valid)),
            "median_absolute_symmetric_change_pct": float(valid["_abs_change"].median()),
            "mean_absolute_symmetric_change_pct": float(valid["_abs_change"].mean()),
            "space_use_change_magnitude_pct": float(domain_magnitudes.get("Space Use Volume", np.nan)),
            "duration_change_magnitude_pct": float(domain_magnitudes.get("Play Duration", np.nan)),
            "behavior_change_magnitude_pct": float(domain_magnitudes.get("Play Behavior", np.nan)),
            "activity_change_magnitude_pct": float(domain_magnitudes.get("Physical Activity Level", np.nan)),
            "movement_change_magnitude_pct": float(domain_magnitudes.get("Movement Pattern in Space", np.nan)),
            "social_change_magnitude_pct": float(domain_magnitudes.get("Social Play and Interaction", np.nan)),
            "safety_change_magnitude_pct": float(domain_magnitudes.get("Safety and Behavioral Constraints", np.nan)),
            "safety_metrics_more_often_favorable": int(
                (safety["favorable_pair_count"] > safety["unfavorable_pair_count"]).sum()
            ),
            "safety_metrics_more_often_unfavorable": int(
                (safety["unfavorable_pair_count"] > safety["favorable_pair_count"]).sum()
            ),
            "interpretation": (
                "Magnitude ranking only; higher values mean larger observed PRE–POST "
                "change, not necessarily a better renovation outcome."
            ),
        })

    output = pd.DataFrame(rows)
    if not output.empty:
        output = output.sort_values(
            ["median_absolute_symmetric_change_pct", "mean_absolute_symmetric_change_pct"],
            ascending=False,
        ).reset_index(drop=True)
        output.insert(0, "impact_magnitude_rank", np.arange(1, len(output) + 1))
    return output


def metric_dictionary() -> pd.DataFrame:
    return pd.DataFrame(
        METRICS,
        columns=["metric", "framework_category", "unit", "interpretation_direction"],
    )


def run_exploratory_tests(pair_long: pd.DataFrame) -> pd.DataFrame:
    """Optional unadjusted overall Wilcoxon tests; exploratory only."""
    try:
        from scipy.stats import wilcoxon
    except ImportError as error:
        raise RuntimeError("SciPy is required for --run-exploratory-tests.") from error

    rows = []
    for (metric, category, unit), group in pair_long.groupby(
        ["metric", "framework_category", "unit"], sort=False
    ):
        paired = group[
            np.isfinite(group["pre_value"])
            & np.isfinite(group["post_value"])
        ]
        if len(paired) < 5:
            continue

        differences = paired["post_value"] - paired["pre_value"]
        if np.allclose(differences, 0.0):
            statistic = 0.0
            p_value = 1.0
        else:
            result = wilcoxon(
                paired["post_value"],
                paired["pre_value"],
                alternative="two-sided",
                zero_method="wilcox",
            )
            statistic = float(result.statistic)
            p_value = float(result.pvalue)

        rows.append({
            "metric": metric,
            "framework_category": category,
            "unit": unit,
            "paired_n": int(len(paired)),
            "wilcoxon_statistic": statistic,
            "p_value_unadjusted": p_value,
            "interpretation_limit": (
                "Exploratory unadjusted test only; it does not model clustering or "
                "repeated observations within schools/locations."
            ),
        })

    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Compare PRE baseline versus POST Day 1 quantitative, behavior, social "
            "co-use, and safety candidate metrics."
        )
    )
    parser.add_argument("--require-all", action="store_true")
    parser.add_argument("--run-exploratory-tests", action="store_true")
    args = parser.parse_args()

    for path in [MANIFEST_PATH, QUANT_PATH, BEHAVIOR_PATH]:
        if not path.is_file():
            raise FileNotFoundError(f"Required input missing:\n{path}")

    manifest = pd.read_csv(MANIFEST_PATH)
    quantitative = pd.read_csv(QUANT_PATH)
    behavior = pd.read_csv(BEHAVIOR_PATH)
    master = build_master_sample_table(quantitative, behavior)

    selected_count = int(
        (
            manifest["video_available"].map(as_bool)
            & manifest["analysis_include"].map(as_bool)
        ).sum()
    )
    if args.require_all and len(master) != selected_count:
        raise RuntimeError(
            f"Script 12 expected all sample-level outputs. Selected={selected_count}, merged={len(master)}."
        )

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    pair_long = build_pair_long(master, manifest)
    if pair_long.empty:
        raise RuntimeError("No complete PRE–POST metric pairs were available.")

    location_summary = aggregate_prepost(
        pair_long,
        ["school_id", "school_name", "location_id", "location_name"],
    )
    school_summary = aggregate_prepost(
        pair_long,
        ["school_id", "school_name"],
    )
    overall_summary = aggregate_prepost(pair_long, [])
    impact_magnitude = build_impact_magnitude(location_summary)

    master.to_csv(MASTER_SAMPLE_PATH, index=False, encoding="utf-8-sig")
    pair_long.to_csv(PAIR_LONG_PATH, index=False, encoding="utf-8-sig")
    location_summary.to_csv(LOCATION_SUMMARY_PATH, index=False, encoding="utf-8-sig")
    school_summary.to_csv(SCHOOL_SUMMARY_PATH, index=False, encoding="utf-8-sig")
    overall_summary.to_csv(OVERALL_SUMMARY_PATH, index=False, encoding="utf-8-sig")
    impact_magnitude.to_csv(IMPACT_MAGNITUDE_PATH, index=False, encoding="utf-8-sig")
    metric_dictionary().to_csv(METRIC_DICTIONARY_PATH, index=False, encoding="utf-8-sig")

    exploratory_tests_count = 0
    if args.run_exploratory_tests:
        exploratory = run_exploratory_tests(pair_long)
        exploratory.to_csv(EXPLORATORY_TESTS_PATH, index=False, encoding="utf-8-sig")
        exploratory_tests_count = int(len(exploratory))

    complete_pair_ids = int(pair_long["pair_id"].nunique())
    summary = {
        "status": "PASS",
        "selected_manifest_videos": selected_count,
        "sample_level_results_merged": int(len(master)),
        "complete_prepost_pairs_in_results": complete_pair_ids,
        "expected_complete_pairs": 29,
        "pair_metric_rows": int(len(pair_long)),
        "metrics_compared": int(pair_long["metric"].nunique()),
        "locations_summarized": int(
            location_summary[["school_id", "location_id"]].drop_duplicates().shape[0]
            if not location_summary.empty else 0
        ),
        "schools_summarized": int(
            school_summary["school_id"].nunique() if not school_summary.empty else 0
        ),
        "exploratory_tests_generated": exploratory_tests_count,
        "method_notes": {
            "comparison": "PRE baseline versus POST Day 1 within matched school-location-period pairs.",
            "missing_pair": "S01 L02 Dome 2 After School is POST-only and excluded from paired PRE–POST change.",
            "percent_change": "Ordinary and symmetric percent change are both saved; symmetric change is more stable near zero baselines.",
            "impact_ranking": "Location impact ranking measures magnitude of change only, not whether the renovation was better or worse.",
            "safety": "Safety outputs are candidate behavioral indicators and require visual confirmation before incident-level claims.",
        },
    }
    with SUMMARY_JSON_PATH.open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)

    print("\n" + "=" * 96)
    print("SCRIPT 12 — PRE vs POST RENOVATION COMPARISON")
    print("=" * 96)
    print(f"Sample-level results merged : {len(master)}")
    print(f"Complete PRE-POST pairs     : {complete_pair_ids}")
    print(f"Metrics compared            : {pair_long['metric'].nunique()}")
    print(f"Locations summarized        : {summary['locations_summarized']}")
    print(f"Schools summarized          : {summary['schools_summarized']}")
    print(f"\nPair comparison:\n{PAIR_LONG_PATH}")
    print(f"\nLocation summary:\n{LOCATION_SUMMARY_PATH}")
    print(f"\nImpact magnitude:\n{IMPACT_MAGNITUDE_PATH}")
    print("\n[PASS] Descriptive PRE–POST comparison is ready for Script 13 figures/tables.")
    print("=" * 96)


if __name__ == "__main__":
    main()
