from __future__ import annotations
from pathlib import Path
import argparse
import json
import math
import time
import traceback

import cv2
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MANIFEST_PATH = PROJECT_ROOT / 'data' / '02_metadata' / 'analysis_video_manifest.csv'
TRACKING_ROOT = PROJECT_ROOT / 'outputs' / '05_production_tracking'
ROI_ROOT = PROJECT_ROOT / 'outputs' / '04_roi_configs'
STATUS_PATH = TRACKING_ROOT / 'production_postprocess_status.csv'
# Within-clip tracklet linking thresholds used in production.
MAX_GAP_S = 1.0
MAX_NORMALIZED_DISTANCE = 1.5
MAX_SIZE_RATIO = 2.0
MIN_COMBINED_SCORE = 0.65
AMBIGUITY_MARGIN = 0.1
WEIGHT_TEMPORAL = 0.15
WEIGHT_SPATIAL = 0.45
WEIGHT_SIZE = 0.25
WEIGHT_MOTION = 0.15
MOTION_WINDOW = 5
# Ordered spatial labels for the ROI assignment and reporting.
SPATIAL_ZONES = ['excluded', 'intervention', 'edge_circulation', 'other_analysis', 'outside_analysis']

def as_bool(value) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {'true', '1', 'yes', 'y'}

def load_json(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f'JSON file not found:\n{path}')
    with path.open('r', encoding='utf-8') as file:
        return json.load(file)

def sample_dir(row) -> Path:
    return TRACKING_ROOT / str(row.school_id) / str(row.location_id) / str(row.sample_id)

def postprocess_dir(row) -> Path:
    return sample_dir(row) / 'postprocess'

def tracking_is_complete(row) -> bool:
    """Only use fully completed Script 08 samples."""
    directory = sample_dir(row)
    required = [
        directory / '_SUCCESS.json',
        directory / 'tracking.csv',
        directory / 'occupancy_by_frame.csv',
        directory / 'benchmark.json'
    ]
    return all((path.is_file() for path in required))

def postprocess_is_complete(row) -> bool:
    return (postprocess_dir(row) / '_POSTPROCESS_SUCCESS.json').is_file()

def find_roi_json(roi_config_id: str) -> Path:
    """Find the audited ROI JSON for one manifest ROI config."""
    directory = ROI_ROOT / roi_config_id
    if not directory.is_dir():
        raise FileNotFoundError(f'ROI directory missing:\n{directory}')
    expected = directory / f'roi_config_{roi_config_id}.json'
    if expected.is_file():
        return expected
    candidates = sorted(directory.glob('roi_config_*.json'))
    if len(candidates) == 1:
        return candidates[0]
    raise RuntimeError(f'Unable to uniquely resolve ROI JSON for {roi_config_id}.')

def validate_roi(roi: dict) -> None:
    """Validate audited ROI configuration."""
    if str(roi.get('schema_version', '')) != '2.0':
        raise ValueError('ROI schema_version must be 2.0.')
    if not roi.get('geometry_qc', {}).get('passed', False):
        raise ValueError('ROI geometry_qc.passed is not true.')
    for zone in ['analysis_area', 'intervention_zone', 'edge_circulation_zone', 'exclude_zone']:
        if zone not in roi.get('zones', {}):
            raise ValueError(f'Missing ROI zone: {zone}')

def scaled_polygon(
    polygon_data: dict,
    reference_width: int,
    reference_height: int,
    target_width: int,
    target_height: int
) -> np.ndarray:
    """
    Convert ROI polygon to target-video pixel coordinates.

    Normalized vertices are preferred so a validated shared
    camera view can be used across different video resolutions.
    """
    normalized = polygon_data.get('vertices_normalized', [])
    if normalized:
        points = np.asarray(
            [[float(x) * target_width, float(y) * target_height] for x, y in normalized],
            dtype=np.float32
        )
    else:
        pixels = polygon_data.get('vertices_px', [])
        if not pixels:
            raise ValueError('Polygon has no usable vertices.')
        points = np.asarray(
            [
                [
                    float(x) / reference_width * target_width,
                    float(y) / reference_height * target_height
                ] for x,
                y in pixels
            ],
            dtype=np.float32
        )
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 3:
        raise ValueError('Invalid ROI polygon.')
    return points.reshape((-1, 1, 2))

def prepare_roi_polygons(
    roi: dict,
    target_width: int,
    target_height: int
) -> dict[str, list[np.ndarray]]:
    """Scale all ROI polygons to current target video."""
    reference_width = int(roi['image_width_px'])
    reference_height = int(roi['image_height_px'])
    output = {}
    for zone_name, zone_data in roi['zones'].items():
        polygons = []
        for polygon in zone_data.get('polygons', []):
            if not polygon.get('closed', False):
                continue
            if len(polygon.get('vertices_px', [])) < 3:
                continue
            polygons.append(scaled_polygon(
                polygon_data=polygon,
                reference_width=reference_width,
                reference_height=reference_height,
                target_width=target_width,
                target_height=target_height
            ))
        output[zone_name] = polygons
    if not output.get('analysis_area'):
        raise RuntimeError('No analysis-area polygon.')
    if not output.get('intervention_zone'):
        raise RuntimeError('No intervention polygon.')
    if not output.get('edge_circulation_zone'):
        raise RuntimeError('No edge/circulation polygon.')
    return output

def point_in_union(x: float, y: float, polygons: list[np.ndarray]) -> bool:
    """Check whether a point lies inside a polygon union."""
    for polygon in polygons:
        result = cv2.pointPolygonTest(polygon, (float(x), float(y)), False)
        if result >= 0:
            return True
    return False

def spatial_assignment(foot_x: float, foot_y: float, polygons: dict) -> dict:
    """Assign one mutually exclusive spatial zone."""
    inside_analysis = point_in_union(foot_x, foot_y, polygons.get('analysis_area', []))
    inside_intervention = point_in_union(foot_x, foot_y, polygons.get('intervention_zone', []))
    inside_edge = point_in_union(foot_x, foot_y, polygons.get('edge_circulation_zone', []))
    inside_exclude = point_in_union(foot_x, foot_y, polygons.get('exclude_zone', []))
    if inside_exclude:
        zone = 'excluded'
    elif not inside_analysis:
        zone = 'outside_analysis'
    elif inside_intervention:
        zone = 'intervention'
    elif inside_edge:
        zone = 'edge_circulation'
    else:
        zone = 'other_analysis'
    return {
        'inside_analysis_area': inside_analysis,
        'inside_intervention_zone': inside_intervention,
        'inside_edge_circulation_zone': inside_edge,
        'inside_exclude_zone': inside_exclude,
        'spatial_zone': zone
    }

def assign_roi_to_detections(tracking: pd.DataFrame, polygons: dict) -> pd.DataFrame:
    """
    Assign ROI to all person detections.

    All detections are retained for occupancy/space-use metrics,
    including observations without a valid tracker ID.
    """
    output = tracking.copy()
    output['foot_x'] = (output['x1'] + output['x2']) / 2.0
    output['foot_y'] = output['y2']
    assignments = []
    for row in output.itertuples(index=False):
        assignments.append(spatial_assignment(
            foot_x=float(row.foot_x),
            foot_y=float(row.foot_y),
            polygons=polygons
        ))
    if assignments:
        assignment_df = pd.DataFrame(assignments)
        output = pd.concat([output.reset_index(drop=True), assignment_df], axis=1)
    else:
        for column in [
            'inside_analysis_area',
            'inside_intervention_zone',
            'inside_edge_circulation_zone',
            'inside_exclude_zone'
        ]:
            output[column] = pd.Series(dtype=bool)
        output['spatial_zone'] = pd.Series(dtype=str)
    return output

def tracklet_summary(tracked: pd.DataFrame, fps: float) -> pd.DataFrame:
    """Build raw-track endpoint and QC summary."""
    rows = []
    for raw_id, group in tracked.groupby('track_id', sort=True):
        group = group.sort_values(['timestamp_s', 'frame_index'])
        first = group.iloc[0]
        last = group.iloc[-1]
        bbox_width = group['x2'] - group['x1']
        bbox_height = group['y2'] - group['y1']
        first_width = first['x2'] - first['x1']
        first_height = first['y2'] - first['y1']
        last_width = last['x2'] - last['x1']
        last_height = last['y2'] - last['y1']
        span_duration = max(0.0, float(last['timestamp_s'] - first['timestamp_s']))
        observed_duration = len(group) / fps if fps > 0 else np.nan
        expected_frames = int(last['frame_index'] - first['frame_index'] + 1)
        continuity = len(group) / expected_frames if expected_frames > 0 else 1.0
        frame_diffs = group['frame_index'].diff().dropna()
        internal_gap_events = int((frame_diffs > 1).sum())
        rows.append({
            'raw_track_id': int(raw_id),
            'first_frame': int(first['frame_index']),
            'last_frame': int(last['frame_index']),
            'first_timestamp_s': float(first['timestamp_s']),
            'last_timestamp_s': float(last['timestamp_s']),
            'n_observations': int(len(group)),
            'span_duration_s': span_duration,
            'observed_duration_s': observed_duration,
            'continuity_ratio': float(continuity),
            'internal_gap_events': internal_gap_events,
            'mean_confidence': float(group['confidence'].mean()),
            'median_bbox_width': float(bbox_width.median()),
            'median_bbox_height': float(bbox_height.median()),
            'start_center_x': float(first['center_x']),
            'start_center_y': float(first['center_y']),
            'end_center_x': float(last['center_x']),
            'end_center_y': float(last['center_y']),
            'start_width': float(first_width),
            'start_height': float(first_height),
            'end_width': float(last_width),
            'end_height': float(last_height)
        })
    return pd.DataFrame(rows)

def estimate_velocity(group: pd.DataFrame, use_end: bool) -> tuple[float, float] | None:
    """Estimate local image-plane velocity from a track endpoint."""
    group = group.sort_values('timestamp_s')
    if use_end:
        window = group.tail(MOTION_WINDOW)
    else:
        window = group.head(MOTION_WINDOW)
    if len(window) < 2:
        return None
    first = window.iloc[0]
    last = window.iloc[-1]
    dt = float(last['timestamp_s'] - first['timestamp_s'])
    if dt <= 1e-09:
        return None
    vx = float(last['center_x'] - first['center_x']) / dt
    vy = float(last['center_y'] - first['center_y']) / dt
    return (vx, vy)

def size_ratio(a: float, b: float) -> float:
    """Return symmetric positive size ratio."""
    if a <= 0 or b <= 0:
        return math.inf
    return max(a, b) / min(a, b)

def clipped_score(value: float) -> float:
    """Restrict score to 0–1."""
    return float(min(1.0, max(0.0, value)))

def build_link_candidates(tracked: pd.DataFrame, summary: pd.DataFrame) -> pd.DataFrame:
    """Find conservative candidate continuations between raw IDs."""
    if summary.empty:
        return pd.DataFrame()
    groups = {int(raw_id): group.copy() for raw_id, group in tracked.groupby('track_id')}
    rows = []
    summary_records = list(summary.itertuples(index=False))
    for source in summary_records:
        for target in summary_records:
            if source.raw_track_id == target.raw_track_id:
                continue
            gap_s = target.first_timestamp_s - source.last_timestamp_s
            if gap_s <= 0:
                continue
            if gap_s > MAX_GAP_S:
                continue
            endpoint_distance = math.hypot(
                target.start_center_x - source.end_center_x,
                target.start_center_y - source.end_center_y
            )
            height_scale = (source.end_height + target.start_height) / 2.0
            if height_scale <= 0:
                continue
            normalized_distance = endpoint_distance / height_scale
            if normalized_distance > MAX_NORMALIZED_DISTANCE:
                continue
            height_ratio = size_ratio(source.end_height, target.start_height)
            width_ratio = size_ratio(source.end_width, target.start_width)
            if height_ratio > MAX_SIZE_RATIO or width_ratio > MAX_SIZE_RATIO:
                continue
            temporal_score = clipped_score(1.0 - gap_s / MAX_GAP_S)
            spatial_score = clipped_score(1.0 - normalized_distance / MAX_NORMALIZED_DISTANCE)
            height_similarity = clipped_score(1.0 - math.log(height_ratio) / math.log(MAX_SIZE_RATIO))
            width_similarity = clipped_score(1.0 - math.log(width_ratio) / math.log(MAX_SIZE_RATIO))
            size_score = (height_similarity + width_similarity) / 2.0
            source_group = groups[int(source.raw_track_id)]
            target_group = groups[int(target.raw_track_id)]
            source_velocity = estimate_velocity(source_group, use_end=True)
            target_velocity = estimate_velocity(target_group, use_end=False)
            motion_distances = []
            if source_velocity is not None:
                predicted_x = source.end_center_x + source_velocity[0] * gap_s
                predicted_y = source.end_center_y + source_velocity[1] * gap_s
                motion_distances.append(math.hypot(
                    target.start_center_x - predicted_x,
                    target.start_center_y - predicted_y
                ))
            if target_velocity is not None:
                predicted_source_x = target.start_center_x - target_velocity[0] * gap_s
                predicted_source_y = target.start_center_y - target_velocity[1] * gap_s
                motion_distances.append(math.hypot(
                    source.end_center_x - predicted_source_x,
                    source.end_center_y - predicted_source_y
                ))
            if motion_distances:
                motion_distance = float(np.mean(motion_distances))
                motion_normalized = motion_distance / height_scale
            else:
                motion_normalized = normalized_distance
            motion_score = clipped_score(1.0 - motion_normalized / MAX_NORMALIZED_DISTANCE)
            combined_score = WEIGHT_TEMPORAL * temporal_score + WEIGHT_SPATIAL * spatial_score + WEIGHT_SIZE * size_score + WEIGHT_MOTION * motion_score
            rows.append({
                'source_raw_track_id': int(source.raw_track_id),
                'target_raw_track_id': int(target.raw_track_id),
                'gap_s': float(gap_s),
                'endpoint_distance_px': float(endpoint_distance),
                'normalized_distance': float(normalized_distance),
                'height_size_ratio': float(height_ratio),
                'width_size_ratio': float(width_ratio),
                'temporal_score': float(temporal_score),
                'spatial_score': float(spatial_score),
                'size_score': float(size_score),
                'motion_score': float(motion_score),
                'combined_score': float(combined_score)
            })
    return pd.DataFrame(rows)

def add_candidate_decisions(candidates: pd.DataFrame) -> pd.DataFrame:
    """Apply mutual-best and ambiguity constraints."""
    if candidates.empty:
        return pd.DataFrame(columns=[
            'source_raw_track_id',
            'target_raw_track_id',
            'gap_s',
            'normalized_distance',
            'height_size_ratio',
            'width_size_ratio',
            'combined_score',
            'source_best',
            'target_best',
            'source_ambiguous',
            'target_ambiguous',
            'accepted',
            'decision'
        ])
    output = candidates.copy()
    output['source_best'] = False
    output['target_best'] = False
    output['source_ambiguous'] = False
    output['target_ambiguous'] = False
    for source_id, group in output.groupby('source_raw_track_id'):
        ordered = group.sort_values('combined_score', ascending=False)
        best_index = ordered.index[0]
        output.loc[best_index, 'source_best'] = True
        if len(ordered) >= 2:
            margin = ordered.iloc[0]['combined_score'] - ordered.iloc[1]['combined_score']
            if margin < AMBIGUITY_MARGIN:
                output.loc[ordered.index, 'source_ambiguous'] = True
    for target_id, group in output.groupby('target_raw_track_id'):
        ordered = group.sort_values('combined_score', ascending=False)
        best_index = ordered.index[0]
        output.loc[best_index, 'target_best'] = True
        if len(ordered) >= 2:
            margin = ordered.iloc[0]['combined_score'] - ordered.iloc[1]['combined_score']
            if margin < AMBIGUITY_MARGIN:
                output.loc[ordered.index, 'target_ambiguous'] = True
    accepted = output['source_best'] & output['target_best'] & ~output['source_ambiguous'] & ~output['target_ambiguous'] & (output['combined_score'] >= MIN_COMBINED_SCORE)
    output['accepted'] = accepted
    decisions = []
    for row in output.itertuples(index=False):
        if row.accepted:
            decision = 'accepted_conservative_link'
        elif row.combined_score < MIN_COMBINED_SCORE:
            decision = 'below_score_threshold'
        elif row.source_ambiguous:
            decision = 'source_ambiguous'
        elif row.target_ambiguous:
            decision = 'target_ambiguous'
        elif not row.source_best:
            decision = 'not_source_best'
        elif not row.target_best:
            decision = 'not_target_best'
        else:
            decision = 'rejected'
        decisions.append(decision)
    output['decision'] = decisions
    return output.sort_values('combined_score', ascending=False).reset_index(drop=True)

class UnionFind:
    """Minimal union-find implementation."""

    def __init__(self, items):
        self.parent = {item: item for item in items}

    def find(self, item):
        parent = self.parent[item]
        if parent != item:
            self.parent[item] = self.find(parent)
        return self.parent[item]

    def union(self, a, b):
        root_a = self.find(a)
        root_b = self.find(b)
        if root_a != root_b:
            self.parent[root_b] = root_a

def build_analytical_mapping(track_summary: pd.DataFrame, decisions: pd.DataFrame) -> pd.DataFrame:
    """Build one analytical ID per accepted-link component."""
    if track_summary.empty:
        return pd.DataFrame(columns=[
            'raw_track_id',
            'analytical_track_id',
            'tracklet_sequence',
            'component_size'
        ])
    raw_ids = track_summary['raw_track_id'].astype(int).tolist()
    uf = UnionFind(raw_ids)
    accepted = decisions[decisions['accepted']] if not decisions.empty else pd.DataFrame()
    for row in accepted.itertuples(index=False):
        uf.union(int(row.source_raw_track_id), int(row.target_raw_track_id))
    components = {}
    for raw_id in raw_ids:
        root = uf.find(raw_id)
        components.setdefault(root, []).append(raw_id)
    summary_lookup = track_summary.set_index('raw_track_id')
    ordered_components = []
    for component in components.values():
        first_time = min((float(summary_lookup.loc[
            raw_id,
            'first_timestamp_s'
        ]) for raw_id in component))
        ordered_components.append((first_time, component))
    ordered_components.sort(key=lambda item: (item[0], min(item[1])))
    rows = []
    for analytical_id, (_, component) in enumerate(ordered_components, start=1):
        ordered_tracklets = sorted(
            component,
            key=lambda raw_id: (float(summary_lookup.loc[raw_id, 'first_timestamp_s']), raw_id)
        )
        for sequence, raw_id in enumerate(ordered_tracklets, start=1):
            rows.append({
                'raw_track_id': int(raw_id),
                'analytical_track_id': int(analytical_id),
                'tracklet_sequence': int(sequence),
                'component_size': int(len(ordered_tracklets))
            })
    return pd.DataFrame(rows)

def build_analytical_tracking(tracked: pd.DataFrame, mapping: pd.DataFrame) -> pd.DataFrame:
    """Attach analytical identity to tracked observations."""
    output = tracked.rename(columns={'track_id': 'raw_track_id'}).copy()
    if output.empty:
        output['analytical_track_id'] = pd.Series(dtype=int)
        output['tracklet_sequence'] = pd.Series(dtype=int)
        output['component_size'] = pd.Series(dtype=int)
        return output
    output = output.merge(mapping, on='raw_track_id', how='left', validate='many_to_one')
    if output['analytical_track_id'].isna().any():
        raise RuntimeError('Some raw tracks were not assigned an analytical_track_id.')
    output['analytical_track_id'] = output['analytical_track_id'].astype(int)
    return output

def analytical_summary(analytical: pd.DataFrame, fps: float) -> pd.DataFrame:
    """Build analytical-track summary."""
    if analytical.empty:
        return pd.DataFrame(columns=[
            'analytical_track_id',
            'raw_tracklet_count',
            'first_timestamp_s',
            'last_timestamp_s',
            'span_duration_s',
            'observed_duration_s',
            'n_observations'
        ])
    rows = []
    for analytical_id, group in analytical.groupby('analytical_track_id'):
        first_time = float(group['timestamp_s'].min())
        last_time = float(group['timestamp_s'].max())
        rows.append({
            'analytical_track_id': int(analytical_id),
            'raw_tracklet_count': int(group['raw_track_id'].nunique()),
            'first_timestamp_s': first_time,
            'last_timestamp_s': last_time,
            'span_duration_s': float(max(0.0, last_time - first_time)),
            'observed_duration_s': float(len(group) / fps if fps > 0 else np.nan),
            'n_observations': int(len(group)),
            'mean_confidence': float(group['confidence'].mean())
        })
    return pd.DataFrame(rows)

def build_frame_spatial_occupancy(
    person_observations: pd.DataFrame,
    raw_occupancy: pd.DataFrame
) -> pd.DataFrame:
    """
    Build complete frame-level person counts.

    All person detections are used for space-use occupancy.
    """
    frame_table = raw_occupancy.copy()
    frame_table = frame_table.rename(columns={'tracked_person_count': 'tracked_person_count_raw'})
    if person_observations.empty:
        for column in [
            'detected_person_count',
            'occupancy_intervention',
            'occupancy_edge_circulation',
            'occupancy_other_analysis',
            'occupancy_excluded',
            'occupancy_outside_analysis',
            'occupancy_valid_analysis'
        ]:
            frame_table[column] = 0
        return frame_table
    detected = person_observations.groupby('frame_index').size().rename('detected_person_count')
    zone_counts = person_observations.groupby([
        'frame_index',
        'spatial_zone'
    ]).size().unstack(fill_value=0)
    for zone in SPATIAL_ZONES:
        if zone not in zone_counts:
            zone_counts[zone] = 0
    zone_counts = zone_counts[SPATIAL_ZONES]
    zone_counts = zone_counts.rename(columns={
        'excluded': 'occupancy_excluded',
        'intervention': 'occupancy_intervention',
        'edge_circulation': 'occupancy_edge_circulation',
        'other_analysis': 'occupancy_other_analysis',
        'outside_analysis': 'occupancy_outside_analysis'
    })
    frame_table = frame_table.merge(
        detected,
        left_on='frame_index',
        right_index=True,
        how='left',
        validate='one_to_one'
    )
    frame_table = frame_table.merge(
        zone_counts,
        left_on='frame_index',
        right_index=True,
        how='left',
        validate='one_to_one'
    )
    count_columns = [
        'detected_person_count',
        'occupancy_intervention',
        'occupancy_edge_circulation',
        'occupancy_other_analysis',
        'occupancy_excluded',
        'occupancy_outside_analysis'
    ]
    frame_table[count_columns] = frame_table[count_columns].fillna(0).astype(int)
    frame_table['occupancy_valid_analysis'] = frame_table['occupancy_intervention'] + frame_table['occupancy_edge_circulation'] + frame_table['occupancy_other_analysis']
    return frame_table

def build_analytical_roi_summary(analytical_roi: pd.DataFrame, fps: float) -> pd.DataFrame:
    """Summarize analytical-track use of spatial zones."""
    if analytical_roi.empty:
        return pd.DataFrame()
    rows = []
    for analytical_id, group in analytical_roi.groupby('analytical_track_id'):
        group = group.sort_values(['timestamp_s', 'frame_index'])
        valid = group[group['spatial_zone'].isin(['intervention', 'edge_circulation', 'other_analysis'])]
        zone_counts = group['spatial_zone'].value_counts()
        dominant = str(zone_counts.index[0]) if not zone_counts.empty else ''
        rows.append({
            'analytical_track_id': int(analytical_id),
            'raw_tracklet_count': int(group['raw_track_id'].nunique()),
            'n_observations': int(len(group)),
            'observed_duration_s': float(len(group) / fps if fps > 0 else np.nan),
            'valid_analysis_observations': int(len(valid)),
            'valid_analysis_duration_s': float(len(valid) / fps if fps > 0 else np.nan),
            'intervention_observations': int((group['spatial_zone'] == 'intervention').sum()),
            'edge_circulation_observations': int((group['spatial_zone'] == 'edge_circulation').sum()),
            'other_analysis_observations': int((group['spatial_zone'] == 'other_analysis').sum()),
            'outside_analysis_observations': int((group['spatial_zone'] == 'outside_analysis').sum()),
            'intervention_duration_s': float((group['spatial_zone'] == 'intervention').sum() / fps if fps > 0 else np.nan),
            'edge_circulation_duration_s': float((group['spatial_zone'] == 'edge_circulation').sum() / fps if fps > 0 else np.nan),
            'dominant_spatial_zone': dominant
        })
    return pd.DataFrame(rows)

def process_sample(row) -> dict:
    """Run production analytical-track + ROI processing."""
    source_dir = sample_dir(row)
    output_dir = postprocess_dir(row)
    output_dir.mkdir(parents=True, exist_ok=True)
    failed_marker = output_dir / '_POSTPROCESS_FAILED.json'
    if failed_marker.exists():
        failed_marker.unlink()
    tracking = pd.read_csv(source_dir / 'tracking.csv')
    raw_occupancy = pd.read_csv(source_dir / 'occupancy_by_frame.csv')
    benchmark = load_json(source_dir / 'benchmark.json')
    fps = float(benchmark['source_fps'])
    target_width = int(benchmark['resolution_width'])
    target_height = int(benchmark['resolution_height'])
    required_tracking_columns = [
        'frame_index',
        'timestamp_s',
        'track_id',
        'confidence',
        'x1',
        'y1',
        'x2',
        'y2',
        'center_x',
        'center_y'
    ]
    missing = set(required_tracking_columns) - set(tracking.columns)
    if missing:
        raise RuntimeError(f'tracking.csv missing columns: {sorted(missing)}')
    for column in [
        'frame_index',
        'timestamp_s',
        'track_id',
        'confidence',
        'x1',
        'y1',
        'x2',
        'y2',
        'center_x',
        'center_y'
    ]:
        tracking[column] = pd.to_numeric(tracking[column], errors='coerce')
    tracking = tracking.dropna(subset=[
        'frame_index',
        'timestamp_s',
        'x1',
        'y1',
        'x2',
        'y2'
    ]).reset_index(drop=True)
    tracking['frame_index'] = tracking['frame_index'].astype(int)
    tracking['track_id'] = tracking['track_id'].fillna(-1).astype(int)
    roi_json_path = find_roi_json(str(row.roi_config_id))
    roi = load_json(roi_json_path)
    validate_roi(roi)
    polygons = prepare_roi_polygons(roi=roi, target_width=target_width, target_height=target_height)
    person_observations_roi = assign_roi_to_detections(tracking=tracking, polygons=polygons)
    tracked = tracking[tracking['track_id'] >= 0].copy()
    raw_track_summary = tracklet_summary(tracked=tracked, fps=fps)
    candidates = build_link_candidates(tracked=tracked, summary=raw_track_summary)
    decisions = add_candidate_decisions(candidates)
    mapping = build_analytical_mapping(track_summary=raw_track_summary, decisions=decisions)
    analytical = build_analytical_tracking(tracked=tracked, mapping=mapping)
    analytical_summary_df = analytical_summary(analytical=analytical, fps=fps)
    if analytical.empty:
        analytical_roi = analytical.copy()
    else:
        spatial_columns = person_observations_roi[[
            'frame_index',
            'track_id',
            'foot_x',
            'foot_y',
            'inside_analysis_area',
            'inside_intervention_zone',
            'inside_edge_circulation_zone',
            'inside_exclude_zone',
            'spatial_zone'
        ]].copy()
        spatial_columns = spatial_columns[spatial_columns['track_id'] >= 0]
        spatial_columns = spatial_columns.rename(columns={'track_id': 'raw_track_id'})
        analytical_roi = analytical.merge(
            spatial_columns,
            on=['frame_index', 'raw_track_id'],
            how='left',
            validate='one_to_one'
        )
        if analytical_roi['spatial_zone'].isna().any():
            raise RuntimeError('ROI assignment missing for some analytical observations.')
    analytical_roi_summary = build_analytical_roi_summary(analytical_roi=analytical_roi, fps=fps)
    frame_spatial = build_frame_spatial_occupancy(
        person_observations=person_observations_roi,
        raw_occupancy=raw_occupancy
    )
    raw_track_summary.to_csv(output_dir / 'raw_track_qc_summary.csv', index=False)
    candidates.to_csv(output_dir / 'tracklet_link_candidates.csv', index=False)
    decisions.to_csv(output_dir / 'tracklet_link_decisions.csv', index=False)
    accepted_links = decisions[decisions['accepted']].copy() if not decisions.empty else decisions.copy()
    accepted_links.to_csv(output_dir / 'accepted_stitch_links.csv', index=False)
    mapping.to_csv(output_dir / 'analytical_track_mapping.csv', index=False)
    analytical.to_csv(output_dir / 'analytical_tracking.csv', index=False)
    analytical_summary_df.to_csv(output_dir / 'analytical_track_summary.csv', index=False)
    person_observations_roi.to_csv(output_dir / 'person_observations_roi.csv', index=False)
    analytical_roi.to_csv(output_dir / 'analytical_tracking_roi.csv', index=False)
    analytical_roi_summary.to_csv(output_dir / 'analytical_track_roi_summary.csv', index=False)
    frame_spatial.to_csv(output_dir / 'frame_spatial_occupancy.csv', index=False)
    raw_ids = int(tracked['track_id'].nunique())
    analytical_ids = int(analytical['analytical_track_id'].nunique() if not analytical.empty else 0)
    accepted_count = int(len(accepted_links))
    expected_reduction = raw_ids - analytical_ids
    if accepted_count != expected_reduction:
        raise RuntimeError('Analytical-ID reduction does not match accepted stitching links.')
    reference_width = int(roi['image_width_px'])
    reference_height = int(roi['image_height_px'])
    reference_aspect = reference_width / reference_height
    target_aspect = target_width / target_height
    aspect_delta_pct = abs(target_aspect - reference_aspect) / reference_aspect * 100.0
    zone_counts = person_observations_roi['spatial_zone'].value_counts().to_dict() if not person_observations_roi.empty else {}
    summary = {
        'status': 'PASS',
        'sample_id': row.sample_id,
        'school_id': row.school_id,
        'location_id': row.location_id,
        'period': row.period,
        'condition': row.condition,
        'video_id': row.video_id,
        'roi_config_id': row.roi_config_id,
        'roi_json': str(roi_json_path),
        'source_fps': fps,
        'video_width_px': target_width,
        'video_height_px': target_height,
        'roi_reference_width_px': reference_width,
        'roi_reference_height_px': reference_height,
        'roi_scaled_from_normalized_coordinates': target_width != reference_width or target_height != reference_height,
        'aspect_ratio_difference_pct': aspect_delta_pct,
        'all_person_detection_observations': int(len(tracking)),
        'tracked_observations': int(len(tracked)),
        'raw_track_ids': raw_ids,
        'accepted_stitch_links': accepted_count,
        'analytical_track_ids': analytical_ids,
        'raw_id_reduction': int(expected_reduction),
        'raw_id_reduction_pct': float(expected_reduction / raw_ids * 100.0 if raw_ids > 0 else 0.0),
        'zone_observation_counts': {zone: int(zone_counts.get(zone, 0)) for zone in SPATIAL_ZONES},
        'method_notes': {
            'occupancy_and_space_use': 'All person detections are retained; no duration filtering is applied.',
            'dwell_and_movement': 'Use analytical tracks after conservative within-video tracklet stitching.',
            'position': 'foot_x=(x1+x2)/2; foot_y=y2',
            'stitching_threshold': MIN_COMBINED_SCORE,
            'maximum_gap_s': MAX_GAP_S,
            'maximum_normalized_distance': MAX_NORMALIZED_DISTANCE,
            'maximum_size_ratio': MAX_SIZE_RATIO,
            'ambiguity_margin': AMBIGUITY_MARGIN
        }
    }
    with (output_dir / 'postprocess_summary.json').open('w', encoding='utf-8') as file:
        json.dump(summary, file, indent=2)
    with (output_dir / '_POSTPROCESS_SUCCESS.json').open('w', encoding='utf-8') as file:
        json.dump(
            {
                'status': 'SUCCESS',
                'sample_id': row.sample_id,
                'raw_track_ids': raw_ids,
                'analytical_track_ids': analytical_ids,
                'accepted_stitch_links': accepted_count,
                'output_dir': str(output_dir)
            },
            file,
            indent=2
        )
    return summary

def save_status(selected: pd.DataFrame) -> pd.DataFrame:
    """Save current post-process status."""
    rows = []
    for row in selected.itertuples(index=False):
        if postprocess_is_complete(row):
            status = 'POSTPROCESS_COMPLETE'
        elif tracking_is_complete(row):
            status = 'TRACKING_COMPLETE_READY'
        elif (postprocess_dir(row) / '_POSTPROCESS_FAILED.json').is_file():
            status = 'POSTPROCESS_FAILED'
        else:
            status = 'WAITING_FOR_TRACKING'
        rows.append({
            'sample_id': row.sample_id,
            'school_id': row.school_id,
            'location_id': row.location_id,
            'period': row.period,
            'condition': row.condition,
            'roi_config_id': row.roi_config_id,
            'status': status
        })
    output = pd.DataFrame(rows)
    output.to_csv(STATUS_PATH, index=False, encoding='utf-8-sig')
    return output

def main() -> None:
    parser = argparse.ArgumentParser(description='Post-process completed production CCTV tracking samples into analytical tracks and spatial ROI observations.')
    parser.add_argument('--school', choices=['S01', 'S02', 'S03'], default=None)
    parser.add_argument('--sample-id', default=None)
    parser.add_argument('--limit', type=int, default=None)
    parser.add_argument('--force', action='store_true')
    args = parser.parse_args()
    if not MANIFEST_PATH.is_file():
        raise FileNotFoundError(f'Manifest missing:\n{MANIFEST_PATH}')
    manifest = pd.read_csv(MANIFEST_PATH)
    selected = manifest[manifest['video_available'].map(as_bool) & manifest['analysis_include'].map(as_bool)].copy()
    if args.school:
        selected = selected[selected['school_id'] == args.school]
    if args.sample_id:
        selected = selected[selected['sample_id'] == args.sample_id]
    selected = selected.sort_values([
        'school_id',
        'location_id',
        'period',
        'condition'
    ]).reset_index(drop=True)
    ready = []
    for row in selected.itertuples(index=False):
        if not tracking_is_complete(row):
            continue
        if postprocess_is_complete(row) and (not args.force):
            continue
        ready.append(row)
    if args.limit is not None:
        ready = ready[:args.limit]
    print()
    print('=' * 92)
    print('PRODUCTION POST-PROCESSING')
    print('=' * 92)
    print(f'Selected manifest samples : {len(selected)}')
    print(f'Tracking complete now     : {sum((tracking_is_complete(row) for row in selected.itertuples(index=False)))}')
    print(f'Ready for post-processing : {len(ready)}')
    print('=' * 92)
    completed = 0
    failed = 0
    start = time.perf_counter()
    for index, row in enumerate(ready, start=1):
        print()
        print(f'[{index:02d}/{len(ready):02d}] {row.sample_id}')
        try:
            result = process_sample(row)
            completed += 1
            print(f"  PASS | raw IDs={result['raw_track_ids']} | analytical IDs={result['analytical_track_ids']} | stitches={result['accepted_stitch_links']}")
        except Exception as error:
            failed += 1
            output_dir = postprocess_dir(row)
            output_dir.mkdir(parents=True, exist_ok=True)
            with (output_dir / '_POSTPROCESS_FAILED.json').open('w', encoding='utf-8') as file:
                json.dump(
                    {
                        'status': 'FAILED',
                        'sample_id': row.sample_id,
                        'error': str(error),
                        'traceback': traceback.format_exc()
                    },
                    file,
                    indent=2
                )
            print(f'  FAIL | {error}')
    status = save_status(selected)
    elapsed = time.perf_counter() - start
    postprocess_total = int((status['status'] == 'POSTPROCESS_COMPLETE').sum())
    waiting = int((status['status'] == 'WAITING_FOR_TRACKING').sum())
    print()
    print('=' * 92)
    print('POST-PROCESS SUMMARY')
    print('=' * 92)
    print(f'Completed this run       : {completed}')
    print(f'Failed this run          : {failed}')
    print(f'Total postprocessed      : {postprocess_total}/{len(selected)}')
    print(f'Waiting for tracking     : {waiting}')
    print(f'Runtime                  : {elapsed:.1f} s')
    print()
    print(f'Status file:\n{STATUS_PATH}')
    print('=' * 92)
    if len(ready) == 0:
        print()
        print('No new completed tracking samples were available.')
        print('Script 08 can continue running safely. Run Script 09 again later.')
    elif failed == 0:
        print()
        print('[PASS] All currently available completed tracking samples were post-processed.')
        print('[NEXT] Quantitative preliminary metrics can be generated from these completed samples.')
if __name__ == '__main__':
    main()
