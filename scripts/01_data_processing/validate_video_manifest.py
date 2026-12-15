from __future__ import annotations

from pathlib import Path
import json
import cv2
import numpy as np
import pandas as pd

# This checks video readability and PRE/POST metadata compatibility.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
MANIFEST_PATH = PROJECT_ROOT / 'data' / '02_metadata' / 'analysis_video_manifest.csv'
OUTPUT_DIR = PROJECT_ROOT / 'outputs' / '02_manifest_qc'
VIDEO_QC_PATH = OUTPUT_DIR / 'video_metadata_qc.csv'
PAIR_QC_PATH = OUTPUT_DIR / 'pair_metadata_qc.csv'
SUMMARY_PATH = OUTPUT_DIR / 'manifest_qc_summary.json'


def safe_float(value) -> float:
    """Convert a value to finite float."""
    try:
        value = float(value)
    except (TypeError, ValueError):
        return np.nan
    return value if np.isfinite(value) else np.nan


def probe_video(path: Path) -> dict:
    """Read basic video metadata and test representative frames."""
    result = {
        'file_exists': path.is_file(),
        'video_readable': False,
        'fps': np.nan,
        'width_px': np.nan,
        'height_px': np.nan,
        'aspect_ratio': np.nan,
        'frame_count': np.nan,
        'duration_s': np.nan,
        'duration_min': np.nan,
        'first_frame_readable': False,
        'middle_frame_readable': False,
        'last_frame_readable': False
    }
    if not path.is_file():
        return result
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        return result
    fps = safe_float(cap.get(cv2.CAP_PROP_FPS))
    width = safe_float(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = safe_float(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_count = safe_float(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration_s = np.nan
    if np.isfinite(fps) and fps > 0 and np.isfinite(frame_count) and (frame_count > 0):
        duration_s = frame_count / fps
    aspect_ratio = np.nan
    if np.isfinite(width) and np.isfinite(height) and (height > 0):
        aspect_ratio = width / height
    result.update({
        'video_readable': True,
        'fps': fps,
        'width_px': int(width) if np.isfinite(width) else np.nan,
        'height_px': int(height) if np.isfinite(height) else np.nan,
        'aspect_ratio': aspect_ratio,
        'frame_count': int(frame_count) if np.isfinite(frame_count) else np.nan,
        'duration_s': duration_s,
        'duration_min': duration_s / 60.0 if np.isfinite(duration_s) else np.nan
    })
    test_positions = {'first_frame_readable': 0.0, 'middle_frame_readable': 0.5, 'last_frame_readable': 0.98}
    for key, fraction in test_positions.items():
        if not np.isfinite(frame_count) or frame_count <= 1:
            result[key] = False
            continue
        frame_index = int(round(fraction * (frame_count - 1)))
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        success, frame = cap.read()
        result[key] = bool(success and frame is not None and (frame.size > 0))
    cap.release()
    return result


def build_video_qc(manifest: pd.DataFrame) -> pd.DataFrame:
    """Probe all selected videos in the manifest."""
    rows = []
    selected = manifest[manifest['video_available'].astype(bool)].copy()
    total = len(selected)
    for index, row in enumerate(selected.itertuples(index=False), start=1):
        print(f'[{index:02d}/{total:02d}] {row.sample_id}')
        video_path = Path(row.video_path_wsl)
        metadata = probe_video(video_path)
        rows.append({
            'sample_id': row.sample_id,
            'pair_id': row.pair_id,
            'school_id': row.school_id,
            'location_id': row.location_id,
            'location_name': row.location_name,
            'period': row.period,
            'condition': row.condition,
            'post_day': row.post_day,
            'video_id': row.video_id,
            'video_path_wsl': row.video_path_wsl,
            'roi_config_id': row.roi_config_id,
            'roi_strategy': row.roi_strategy,
            'known_camera_view_change': bool(row.known_camera_view_change),
            **metadata
        })
    return pd.DataFrame(rows)


def nearly_equal(value_a: float, value_b: float, relative_tolerance: float) -> bool:
    """Compare two positive numeric values."""
    if not np.isfinite(value_a) or not np.isfinite(value_b):
        return False
    denominator = max(abs(value_a), abs(value_b), 1e-12)
    return abs(value_a - value_b) / denominator <= relative_tolerance


def build_pair_qc(manifest: pd.DataFrame, video_qc: pd.DataFrame) -> pd.DataFrame:
    """Compare PRE and POST metadata for each observation pair."""
    rows = []
    pair_status = manifest[['pair_id', 'comparison_status']].drop_duplicates().set_index('pair_id')['comparison_status'].to_dict()
    for pair_id in manifest['pair_id'].drop_duplicates():
        group = video_qc[video_qc['pair_id'] == pair_id]
        pre = group[group['condition'] == 'pre']
        post = group[group['condition'] == 'post']
        status = pair_status[pair_id]
        if pre.empty or post.empty:
            rows.append({
                'pair_id': pair_id,
                'comparison_status': status,
                'pre_sample_id': pre.iloc[0]['sample_id'] if not pre.empty else '',
                'post_sample_id': post.iloc[0]['sample_id'] if not post.empty else '',
                'same_resolution': False,
                'same_aspect_ratio': False,
                'similar_fps': False,
                'duration_ratio_post_pre': np.nan,
                'known_camera_view_change': False,
                'manual_view_check_required': True,
                'pair_qc_status': 'INCOMPLETE',
                'notes': 'PRE or POST video is unavailable.'
            })
            continue
        pre_row = pre.iloc[0]
        post_row = post.iloc[0]
        same_resolution = int(pre_row['width_px']) == int(post_row['width_px']) and int(pre_row['height_px']) == int(post_row['height_px'])
        same_aspect_ratio = nearly_equal(
            float(pre_row['aspect_ratio']),
            float(post_row['aspect_ratio']),
            relative_tolerance=0.01
        )
        similar_fps = nearly_equal(float(pre_row['fps']), float(post_row['fps']), relative_tolerance=0.1)
        duration_ratio = np.nan
        if np.isfinite(pre_row['duration_s']) and pre_row['duration_s'] > 0 and np.isfinite(post_row['duration_s']):
            duration_ratio = post_row['duration_s'] / pre_row['duration_s']
        known_view_change = bool(pre_row['known_camera_view_change'] or post_row['known_camera_view_change'])
        manual_view_check_required = known_view_change or not same_resolution or (not same_aspect_ratio)
        readable_pair = bool(pre_row['video_readable'] and post_row['video_readable'] and pre_row['middle_frame_readable'] and post_row['middle_frame_readable'])
        pair_qc_status = 'PASS' if readable_pair else 'FAIL'
        notes = []
        if known_view_change:
            notes.append('Known PRE/POST camera-view change.')
        if not same_resolution:
            notes.append('PRE/POST resolution differs.')
        if not same_aspect_ratio:
            notes.append('PRE/POST aspect ratio differs.')
        if not similar_fps:
            notes.append('PRE/POST FPS differs by >10%.')
        if not readable_pair:
            notes.append('One or both videos failed representative-frame QC.')
        if not notes:
            notes.append('Metadata compatible; visual framing check still recommended.')
        rows.append({
            'pair_id': pair_id,
            'comparison_status': status,
            'pre_sample_id': pre_row['sample_id'],
            'post_sample_id': post_row['sample_id'],
            'pre_resolution': f"{int(pre_row['width_px'])}x{int(pre_row['height_px'])}",
            'post_resolution': f"{int(post_row['width_px'])}x{int(post_row['height_px'])}",
            'pre_fps': float(pre_row['fps']),
            'post_fps': float(post_row['fps']),
            'pre_duration_min': float(pre_row['duration_min']),
            'post_duration_min': float(post_row['duration_min']),
            'same_resolution': same_resolution,
            'same_aspect_ratio': same_aspect_ratio,
            'similar_fps': similar_fps,
            'duration_ratio_post_pre': duration_ratio,
            'known_camera_view_change': known_view_change,
            'manual_view_check_required': manual_view_check_required,
            'pair_qc_status': pair_qc_status,
            'notes': ' '.join(notes)
        })
    return pd.DataFrame(rows)


def build_summary(manifest: pd.DataFrame, video_qc: pd.DataFrame, pair_qc: pd.DataFrame) -> dict:
    """Create overall video-manifest QC summary."""
    selected_count = int(manifest['video_available'].astype(bool).sum())
    found_count = int(video_qc['file_exists'].sum())
    readable_count = int(video_qc['video_readable'].sum())
    three_frame_pass = int((video_qc['first_frame_readable'] & video_qc['middle_frame_readable'] & video_qc['last_frame_readable']).sum())
    complete_pairs = int((pair_qc['comparison_status'] == 'complete_pair').sum())
    pair_failures = int((pair_qc['pair_qc_status'] == 'FAIL').sum())
    incomplete_pairs = int((pair_qc['pair_qc_status'] == 'INCOMPLETE').sum())
    resolution_mismatch = int((pair_qc['comparison_status'] == 'complete_pair').where(~pair_qc['same_resolution'], False).sum())
    manual_view_checks = int(pair_qc['manual_view_check_required'].sum())
    overall_pass = found_count == selected_count and readable_count == selected_count and (three_frame_pass == selected_count) and (pair_failures == 0)
    return {
        'overall_status': 'PASS' if overall_pass else 'FAIL',
        'planned_manifest_rows': int(len(manifest)),
        'selected_videos': selected_count,
        'files_found': found_count,
        'videos_readable': readable_count,
        'representative_frame_qc_pass': three_frame_pass,
        'comparison_pairs': int(len(pair_qc)),
        'complete_pre_post_pairs': complete_pairs,
        'incomplete_pairs': incomplete_pairs,
        'pair_qc_failures': pair_failures,
        'resolution_mismatch_pairs': resolution_mismatch,
        'manual_view_check_pairs': manual_view_checks,
        'known_condition_specific_roi_locations': ['S03_L01_dome_1', 'S03_L04_courtyard'],
        'note': 'Resolution mismatch alone does not prove camera-view mismatch. Visual framing QC is required before sharing one ROI between PRE and POST.'
    }


def main() -> None:
    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(f'Manifest not found:\n{MANIFEST_PATH}')
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_csv(MANIFEST_PATH)
    print()
    print('=' * 84)
    print('SELECTED CCTV VIDEO METADATA QC')
    print('=' * 84)
    video_qc = build_video_qc(manifest)
    pair_qc = build_pair_qc(manifest=manifest, video_qc=video_qc)
    summary = build_summary(manifest=manifest, video_qc=video_qc, pair_qc=pair_qc)
    video_qc.to_csv(VIDEO_QC_PATH, index=False, encoding='utf-8-sig')
    pair_qc.to_csv(PAIR_QC_PATH, index=False, encoding='utf-8-sig')
    with SUMMARY_PATH.open('w', encoding='utf-8') as file:
        json.dump(summary, file, indent=2)
    print()
    print('=' * 84)
    print('QC SUMMARY')
    print('=' * 84)
    print(f"Selected videos            : {summary['selected_videos']}")
    print(f"Files found                : {summary['files_found']}/{summary['selected_videos']}")
    print(f"Videos readable            : {summary['videos_readable']}/{summary['selected_videos']}")
    print(f"3-frame QC PASS            : {summary['representative_frame_qc_pass']}/{summary['selected_videos']}")
    print(f"Complete PRE-POST pairs    : {summary['complete_pre_post_pairs']}")
    print(f"Incomplete pairs           : {summary['incomplete_pairs']}")
    print(f"Resolution mismatch pairs  : {summary['resolution_mismatch_pairs']}")
    print(f"Manual view checks required: {summary['manual_view_check_pairs']}")
    print(f"Pair QC failures           : {summary['pair_qc_failures']}")
    print()
    print(f"FINAL MANIFEST VIDEO QC    : {summary['overall_status']}")
    print('=' * 84)
    print()
    print('OUTPUTS')
    print('-' * 84)
    print(VIDEO_QC_PATH)
    print(PAIR_QC_PATH)
    print(SUMMARY_PATH)
if __name__ == '__main__':
    main()
