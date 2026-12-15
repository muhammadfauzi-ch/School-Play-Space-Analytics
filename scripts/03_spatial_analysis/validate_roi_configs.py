from __future__ import annotations

# Audit the final ROI configurations and manifest-to-ROI mapping.

# Geometry checks rely partly on the QC flag saved by the annotator.


from pathlib import Path
import json
import pandas as pd
PROJECT_ROOT = Path(__file__).resolve().parents[2]
MANIFEST_PATH = PROJECT_ROOT / 'data' / '02_metadata' / 'analysis_video_manifest.csv'
ROI_ROOT = PROJECT_ROOT / 'outputs' / '04_roi_configs'
PLAN_PATH = ROI_ROOT / 'roi_annotation_plan.csv'
AUDIT_CSV = ROI_ROOT / 'roi_config_audit.csv'
AUDIT_JSON = ROI_ROOT / 'roi_config_audit_summary.json'
REQUIRED_ZONES = {'analysis_area', 'intervention_zone', 'edge_circulation_zone', 'exclude_zone'}


def load_json(path: Path) -> dict:
    with path.open('r', encoding='utf-8') as file:
        return json.load(file)


def find_roi_json(config_dir: Path, expected_name: str) -> Path | None:
    """Find final ROI JSON."""
    expected_path = config_dir / expected_name
    if expected_path.is_file():
        return expected_path
    candidates = sorted(config_dir.glob('roi_config_*.json'))
    candidates = [path for path in candidates if path.name != 'roi_annotation_metadata.json']
    if len(candidates) == 1:
        return candidates[0]
    return None


def find_preview(config_dir: Path) -> Path | None:
    """Find optional ROI preview image."""
    patterns = ['roi_preview_*.png', 'roi_preview_*.jpg', 'roi_preview_*.jpeg', '*.png', '*.jpg', '*.jpeg']
    for pattern in patterns:
        candidates = sorted(config_dir.glob(pattern))
        if candidates:
            return candidates[0]
    return None


def valid_polygons(zone_data: dict) -> list[dict]:
    """Return valid closed polygons."""
    polygons = []
    for polygon in zone_data.get('polygons', []):
        vertices = polygon.get('vertices_px', [])
        if polygon.get('closed', False) and len(vertices) >= 3:
            polygons.append(polygon)
    return polygons


def audit_one_roi(row) -> dict:
    """Audit one ROI configuration."""
    config_id = row.roi_config_id
    config_dir = ROI_ROOT / config_id
    result = {
        'roi_config_id': config_id,
        'school_id': row.school_id,
        'location_id': row.location_id,
        'roi_condition': row.roi_condition,
        'folder_exists': config_dir.is_dir(),
        'json_found': False,
        'preview_found': False,
        'schema_v2': False,
        'geometry_qc_pass': False,
        'school_match': False,
        'location_match': False,
        'condition_match': False,
        'valid_image_dimensions': False,
        'analysis_area_valid': False,
        'intervention_zone_valid': False,
        'edge_circulation_zone_valid': False,
        'exclude_zone_valid': True,
        'roi_json_path': '',
        'preview_path': '',
        'status': 'FAIL',
        'notes': '',
    }
    notes = []
    if not config_dir.is_dir():
        notes.append('ROI configuration folder missing.')
        result['notes'] = ' '.join(notes)
        return result
    roi_json_path = find_roi_json(config_dir, row.expected_final_json)
    preview_path = find_preview(config_dir)
    result['preview_found'] = preview_path is not None
    if preview_path is not None:
        result['preview_path'] = str(preview_path)
    if roi_json_path is None:
        notes.append('Final ROI JSON not found or multiple ambiguous JSON files exist.')
        result['notes'] = ' '.join(notes)
        return result
    result['json_found'] = True
    result['roi_json_path'] = str(roi_json_path)
    try:
        data = load_json(roi_json_path)
    except Exception as error:
        notes.append(f'JSON could not be read: {error}')
        result['notes'] = ' '.join(notes)
        return result
    result['schema_v2'] = str(data.get('schema_version', '')) == '2.0'
    if not result['schema_v2']:
        notes.append('schema_version is not 2.0.')
    result['geometry_qc_pass'] = bool(data.get('geometry_qc', {}).get('passed', False))
    if not result['geometry_qc_pass']:
        notes.append('geometry_qc.passed is not true.')
    result['school_match'] = str(data.get('school_id', '')) == str(row.school_id)
    result['location_match'] = str(data.get('location_id', '')) == str(row.location_id)
    result['condition_match'] = str(data.get('condition', '')) == str(row.roi_condition)
    if not result['school_match']:
        notes.append('school_id mismatch.')
    if not result['location_match']:
        notes.append('location_id mismatch.')
    if not result['condition_match']:
        notes.append('ROI condition mismatch.')
    try:
        width = int(data.get('image_width_px', 0))
        height = int(data.get('image_height_px', 0))
        result['valid_image_dimensions'] = width > 0 and height > 0
    except (TypeError, ValueError):
        result['valid_image_dimensions'] = False
    if not result['valid_image_dimensions']:
        notes.append('Invalid ROI reference dimensions.')
    zones = data.get('zones', {})
    missing_zones = REQUIRED_ZONES - set(zones.keys())
    if missing_zones:
        notes.append('Missing zone definitions: ' + ', '.join(sorted(missing_zones)))
    analysis_polygons = valid_polygons(zones.get('analysis_area', {}))
    intervention_polygons = valid_polygons(zones.get('intervention_zone', {}))
    edge_polygons = valid_polygons(zones.get('edge_circulation_zone', {}))
    exclude_polygons = valid_polygons(zones.get('exclude_zone', {}))
    result['analysis_area_valid'] = len(analysis_polygons) >= 1
    result['intervention_zone_valid'] = len(intervention_polygons) >= 1
    result['edge_circulation_zone_valid'] = len(edge_polygons) >= 1
    result['exclude_zone_valid'] = True
    if not result['analysis_area_valid']:
        notes.append('No valid analysis-area polygon.')
    if not result['intervention_zone_valid']:
        notes.append('No valid intervention polygon.')
    if not result['edge_circulation_zone_valid']:
        notes.append('No valid edge/circulation polygon.')
    if len(exclude_polygons) == 0:
        notes.append('Exclude zone empty (allowed).')
    if not result['preview_found']:
        notes.append('Preview image not found (warning only; analysis can continue).')
    required_checks = [
        result['folder_exists'],
        result['json_found'],
        result['schema_v2'],
        result['geometry_qc_pass'],
        result['school_match'],
        result['location_match'],
        result['condition_match'],
        result['valid_image_dimensions'],
        result['analysis_area_valid'],
        result['intervention_zone_valid'],
        result['edge_circulation_zone_valid'],
    ]
    result['status'] = 'PASS' if all(required_checks) else 'FAIL'
    result['notes'] = ' '.join(notes)
    return result


def audit_manifest_mapping(manifest: pd.DataFrame, available_roi_ids: set[str]) -> dict:
    """Audit manifest-to-ROI mapping."""
    selected = manifest[manifest['video_available'].astype(bool)].copy()
    missing_roi_mapping = selected[~selected['roi_config_id'].isin(available_roi_ids)]
    return {
        'selected_videos': int(len(selected)),
        'selected_videos_with_valid_roi_mapping': int(len(selected) - len(missing_roi_mapping)),
        'missing_roi_mapping_count': int(len(missing_roi_mapping)),
        'missing_roi_sample_ids': missing_roi_mapping['sample_id'].tolist(),
    }


def main() -> None:
    if not PLAN_PATH.is_file():
        raise FileNotFoundError(f'ROI annotation plan not found:\n{PLAN_PATH}')
    if not MANIFEST_PATH.is_file():
        raise FileNotFoundError(f'Analysis manifest not found:\n{MANIFEST_PATH}')
    plan = pd.read_csv(PLAN_PATH)
    manifest = pd.read_csv(MANIFEST_PATH)
    if len(plan) != 13:
        raise RuntimeError(f'Expected 13 ROI configurations, found {len(plan)}.')
    print()
    print('=' * 92)
    print('FINAL ROI CONFIGURATION AUDIT')
    print('=' * 92)
    results = []
    for index, row in enumerate(plan.itertuples(index=False), start=1):
        result = audit_one_roi(row)
        results.append(result)
        print(f"[{index:02d}/13] {result['status']:<4} | {result['roi_config_id']}")
    audit_df = pd.DataFrame(results)
    passed_ids = set(audit_df.loc[audit_df['status'] == 'PASS', 'roi_config_id'])
    mapping = audit_manifest_mapping(manifest=manifest, available_roi_ids=passed_ids)
    pass_count = int((audit_df['status'] == 'PASS').sum())
    fail_count = int((audit_df['status'] == 'FAIL').sum())
    preview_count = int(audit_df['preview_found'].sum())
    overall_pass = pass_count == 13 and fail_count == 0 and (mapping['selected_videos'] == 59) and (mapping['selected_videos_with_valid_roi_mapping'] == 59) and (mapping['missing_roi_mapping_count'] == 0)
    summary = {
        'overall_status': 'PASS' if overall_pass else 'FAIL',
        'roi_configs_expected': 13,
        'roi_configs_pass': pass_count,
        'roi_configs_fail': fail_count,
        'preview_images_found': preview_count,
        'preview_images_missing': 13 - preview_count,
        **mapping,
        'analysis_ready': bool(overall_pass),
        'note': 'Preview images are documentation only. Missing preview files do not block analysis. Valid geometry-QC-passed ROI JSON files are required.',
    }
    audit_df.to_csv(AUDIT_CSV, index=False, encoding='utf-8-sig')
    with AUDIT_JSON.open('w', encoding='utf-8') as file:
        json.dump(summary, file, indent=2)
    print()
    print('=' * 92)
    print('ROI AUDIT SUMMARY')
    print('=' * 92)
    print(f'ROI configurations PASS      : {pass_count}/13')
    print(f'ROI configurations FAIL      : {fail_count}')
    print(f'Preview images found         : {preview_count}/13')
    print(f"Selected CCTV videos         : {mapping['selected_videos']}")
    print(f"Videos with valid ROI mapping: {mapping['selected_videos_with_valid_roi_mapping']}/{mapping['selected_videos']}")
    print(f"Missing ROI mappings         : {mapping['missing_roi_mapping_count']}")
    print()
    print(f"FINAL ROI AUDIT              : {summary['overall_status']}")
    print(f"ANALYSIS READY               : {summary['analysis_ready']}")
    print('=' * 92)
    print()
    print(f'Audit CSV:\n{AUDIT_CSV}')
    print()
    print(f'Audit JSON:\n{AUDIT_JSON}')
    if not overall_pass:
        print()
        print('[STOP] Fix ROI configuration failures before spatial analysis.')
        print()
        print('FAILED ROI CONFIGURATIONS')
        failed = audit_df[audit_df['status'] == 'FAIL']
        for row in failed.itertuples(index=False):
            print(f'- {row.roi_config_id}: {row.notes}')
        raise SystemExit(1)
    print()
    print('[PASS] All final ROI configurations are ready.')
    print('[NEXT] Start production batch analysis of the 59 selected CCTV videos.')
if __name__ == '__main__':
    main()
