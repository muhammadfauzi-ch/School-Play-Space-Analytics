from __future__ import annotations

from pathlib import Path, PureWindowsPath
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_PATH = PROJECT_ROOT / 'data' / '02_metadata' / 'analysis_video_manifest.csv'
SCHOOL_NAMES = {'S01': 'Wat Duang Kae School', 'S02': 'Wat Muang Kae School', 'S03': 'Wat Suwannaram School'}
# Separate PRE/POST ROI configurations where the camera view differs.
CONDITION_SPECIFIC_ROI = {('S01', 'L02_dome_2'), ('S03', 'L01_dome_1'), ('S03', 'L04_courtyard')}
records: list[dict] = []


def windows_to_wsl(path: str | None) -> str:
    """Convert a Windows C: path to a WSL /mnt/c path."""
    if not path:
        return ''
    path = path.strip()
    if len(path) < 3 or path[1] != ':':
        raise ValueError(f'Invalid Windows path: {path}')
    drive = path[0].lower()
    remainder = path[2:].replace('\\', '/')
    return f'/mnt/{drive}{remainder}'


def get_roi_config_id(school_id: str, location_id: str, condition: str) -> tuple[str, str, bool]:
    """
    Return the locked ROI configuration for a video.

    Condition-specific ROI:
        Separate PRE and POST spatial calibration.

    Shared ROI:
        One validated camera geometry is used for PRE and POST.
    """
    if (school_id, location_id) in CONDITION_SPECIFIC_ROI:
        roi_config_id = f'{school_id}_{location_id}_{condition}'
        return (roi_config_id, 'condition_specific', True)
    roi_config_id = f'{school_id}_{location_id}_shared'
    return (roi_config_id, 'shared', False)


def add_video(
    school_id: str,
    location_id: str,
    location_name: str,
    period: str,
    condition: str,
    path: str | None,
    post_day: int | None=None,
    note: str=''
) -> None:
    """Add one planned CCTV sample to the manifest."""
    if condition not in {'pre', 'post'}:
        raise ValueError(f'Invalid condition: {condition}')
    pair_id = f'{school_id}_{location_id}_{period}'
    sample_id = f'{pair_id}_{condition}'
    if condition == 'post':
        if post_day is None:
            raise ValueError('POST sample requires post_day.')
        sample_id += f'_day{post_day}'
    available = bool(path and path.strip())
    windows_path = path.strip() if available else ''
    wsl_path = windows_to_wsl(windows_path) if available else ''
    video_id = PureWindowsPath(windows_path).stem if available else ''
    roi_config_id, roi_strategy, known_view_change = get_roi_config_id(
        school_id=school_id,
        location_id=location_id,
        condition=condition
    )
    records.append({
        'sample_id': sample_id,
        'pair_id': pair_id,
        'school_id': school_id,
        'school_name': SCHOOL_NAMES[school_id],
        'location_id': location_id,
        'location_name': location_name,
        'period': period,
        'condition': condition,
        'post_day': post_day if condition == 'post' else pd.NA,
        'video_id': video_id,
        'video_path_windows': windows_path,
        'video_path_wsl': wsl_path,
        'video_available': available,
        'analysis_include': available,
        'roi_config_id': roi_config_id,
        'roi_strategy': roi_strategy,
        'known_camera_view_change': known_view_change,
        'paired_comparison_available': False,
        'comparison_status': '',
        'notes': note
    })


def add_pair(
    school_id: str,
    location_id: str,
    location_name: str,
    period: str,
    pre: str | None,
    post: str | None,
    pre_note: str='',
    post_note: str=''
) -> None:
    """Add one PRE and POST Day 1 observation pair."""
    add_video(
        school_id=school_id,
        location_id=location_id,
        location_name=location_name,
        period=period,
        condition='pre',
        path=pre,
        note=pre_note
    )
    add_video(
        school_id=school_id,
        location_id=location_id,
        location_name=location_name,
        period=period,
        condition='post',
        path=post,
        post_day=1,
        note=post_note
    )

def load_private_video_paths(path: Path) -> dict[str, str]:
    """Read the restricted sample-to-video map (never commit this file)."""
    if not path.is_file():
        raise FileNotFoundError(
            f"Private video path map not found: {path}\n"
            "Copy examples/video_paths.template.csv to data/private/video_paths.csv "
            "and enter the 59 source paths locally."
        )
    mapping = pd.read_csv(path, dtype=str, keep_default_na=False)
    required = {"sample_id", "video_path_windows"}
    if not required.issubset(mapping.columns):
        raise ValueError(f"Missing mapping columns: {sorted(required - set(mapping.columns))}")
    if mapping["sample_id"].duplicated().any():
        raise ValueError("Duplicate sample_id in private video path mapping.")
    return dict(zip(mapping["sample_id"], mapping["video_path_windows"]))


VIDEO_PATHS = load_private_video_paths(
    PROJECT_ROOT / "data" / "private" / "video_paths.csv"
)


# S01: Wat Duang Kae School
add_pair(
    'S01', 'L01_dome_1', 'Dome 1', 'morning',
    VIDEO_PATHS.get('S01_L01_dome_1_morning_pre'), VIDEO_PATHS.get('S01_L01_dome_1_morning_post_day1'),
)

add_pair(
    'S01', 'L01_dome_1', 'Dome 1', 'lunch',
    VIDEO_PATHS.get('S01_L01_dome_1_lunch_pre'), VIDEO_PATHS.get('S01_L01_dome_1_lunch_post_day1'),
)

add_pair(
    'S01', 'L01_dome_1', 'Dome 1', 'after_school',
    VIDEO_PATHS.get('S01_L01_dome_1_after_school_pre'), VIDEO_PATHS.get('S01_L01_dome_1_after_school_post_day1'),
)

add_pair(
    'S01', 'L02_dome_2', 'Dome 2', 'morning',
    VIDEO_PATHS.get('S01_L02_dome_2_morning_pre'), VIDEO_PATHS.get('S01_L02_dome_2_morning_post_day1'),
)

add_pair(
    'S01', 'L02_dome_2', 'Dome 2', 'lunch',
    VIDEO_PATHS.get('S01_L02_dome_2_lunch_pre'), VIDEO_PATHS.get('S01_L02_dome_2_lunch_post_day1'),
)

add_pair(
    'S01', 'L02_dome_2', 'Dome 2', 'after_school',
    None, VIDEO_PATHS.get('S01_L02_dome_2_after_school_post_day1'),
    pre_note='No PRE video available.',
    post_note='POST-only descriptive analysis; no paired PRE comparison.',
)

add_pair(
    'S01', 'L03_walkway', 'Walkway', 'morning',
    VIDEO_PATHS.get('S01_L03_walkway_morning_pre'), VIDEO_PATHS.get('S01_L03_walkway_morning_post_day1'),
)

add_pair(
    'S01', 'L03_walkway', 'Walkway', 'lunch',
    VIDEO_PATHS.get('S01_L03_walkway_lunch_pre'), VIDEO_PATHS.get('S01_L03_walkway_lunch_post_day1'),
)

add_pair(
    'S01', 'L03_walkway', 'Walkway', 'after_school',
    VIDEO_PATHS.get('S01_L03_walkway_after_school_pre'), VIDEO_PATHS.get('S01_L03_walkway_after_school_post_day1'),
)


# S02: Wat Muang Kae School
add_pair(
    'S02', 'L01_courtyard', 'Courtyard', 'morning',
    VIDEO_PATHS.get('S02_L01_courtyard_morning_pre'), VIDEO_PATHS.get('S02_L01_courtyard_morning_post_day1'),
)

add_pair(
    'S02', 'L01_courtyard', 'Courtyard', 'lunch',
    VIDEO_PATHS.get('S02_L01_courtyard_lunch_pre'), VIDEO_PATHS.get('S02_L01_courtyard_lunch_post_day1'),
)

add_pair(
    'S02', 'L01_courtyard', 'Courtyard', 'after_school',
    VIDEO_PATHS.get('S02_L01_courtyard_after_school_pre'), VIDEO_PATHS.get('S02_L01_courtyard_after_school_post_day1'),
)

add_pair(
    'S02', 'L02_restroom_front', 'Restroom Front', 'morning',
    VIDEO_PATHS.get('S02_L02_restroom_front_morning_pre'), VIDEO_PATHS.get('S02_L02_restroom_front_morning_post_day1'),
)

add_pair(
    'S02', 'L02_restroom_front', 'Restroom Front', 'lunch',
    VIDEO_PATHS.get('S02_L02_restroom_front_lunch_pre'), VIDEO_PATHS.get('S02_L02_restroom_front_lunch_post_day1'),
)

add_pair(
    'S02', 'L02_restroom_front', 'Restroom Front', 'after_school',
    VIDEO_PATHS.get('S02_L02_restroom_front_after_school_pre'), VIDEO_PATHS.get('S02_L02_restroom_front_after_school_post_day1'),
)

add_pair(
    'S02', 'L03_4th_floor', '4th Floor', 'morning',
    VIDEO_PATHS.get('S02_L03_4th_floor_morning_pre'), VIDEO_PATHS.get('S02_L03_4th_floor_morning_post_day1'),
)

add_pair(
    'S02', 'L03_4th_floor', '4th Floor', 'lunch',
    VIDEO_PATHS.get('S02_L03_4th_floor_lunch_pre'), VIDEO_PATHS.get('S02_L03_4th_floor_lunch_post_day1'),
)

add_pair(
    'S02', 'L03_4th_floor', '4th Floor', 'after_school',
    VIDEO_PATHS.get('S02_L03_4th_floor_after_school_pre'), VIDEO_PATHS.get('S02_L03_4th_floor_after_school_post_day1'),
)


# S03: Wat Suwannaram School
add_pair(
    'S03', 'L01_dome_1', 'Dome 1', 'morning',
    VIDEO_PATHS.get('S03_L01_dome_1_morning_pre'), VIDEO_PATHS.get('S03_L01_dome_1_morning_post_day1'),
)

add_pair(
    'S03', 'L01_dome_1', 'Dome 1', 'lunch',
    VIDEO_PATHS.get('S03_L01_dome_1_lunch_pre'), VIDEO_PATHS.get('S03_L01_dome_1_lunch_post_day1'),
)

add_pair(
    'S03', 'L01_dome_1', 'Dome 1', 'after_school',
    VIDEO_PATHS.get('S03_L01_dome_1_after_school_pre'), VIDEO_PATHS.get('S03_L01_dome_1_after_school_post_day1'),
)

add_pair(
    'S03', 'L02_dome_2', 'Dome 2', 'morning',
    VIDEO_PATHS.get('S03_L02_dome_2_morning_pre'), VIDEO_PATHS.get('S03_L02_dome_2_morning_post_day1'),
)

add_pair(
    'S03', 'L02_dome_2', 'Dome 2', 'lunch',
    VIDEO_PATHS.get('S03_L02_dome_2_lunch_pre'), VIDEO_PATHS.get('S03_L02_dome_2_lunch_post_day1'),
)

add_pair(
    'S03', 'L02_dome_2', 'Dome 2', 'after_school',
    VIDEO_PATHS.get('S03_L02_dome_2_after_school_pre'), VIDEO_PATHS.get('S03_L02_dome_2_after_school_post_day1'),
)

add_pair(
    'S03', 'L03_balcony', 'Balcony', 'morning',
    VIDEO_PATHS.get('S03_L03_balcony_morning_pre'), VIDEO_PATHS.get('S03_L03_balcony_morning_post_day1'),
)

add_pair(
    'S03', 'L03_balcony', 'Balcony', 'lunch',
    VIDEO_PATHS.get('S03_L03_balcony_lunch_pre'), VIDEO_PATHS.get('S03_L03_balcony_lunch_post_day1'),
)

add_pair(
    'S03', 'L03_balcony', 'Balcony', 'after_school',
    VIDEO_PATHS.get('S03_L03_balcony_after_school_pre'), VIDEO_PATHS.get('S03_L03_balcony_after_school_post_day1'),
)

add_pair(
    'S03', 'L04_courtyard', 'Courtyard', 'morning',
    VIDEO_PATHS.get('S03_L04_courtyard_morning_pre'), VIDEO_PATHS.get('S03_L04_courtyard_morning_post_day1'),
)

add_pair(
    'S03', 'L04_courtyard', 'Courtyard', 'lunch',
    VIDEO_PATHS.get('S03_L04_courtyard_lunch_pre'), VIDEO_PATHS.get('S03_L04_courtyard_lunch_post_day1'),
)

add_pair(
    'S03', 'L04_courtyard', 'Courtyard', 'after_school',
    VIDEO_PATHS.get('S03_L04_courtyard_after_school_pre'), VIDEO_PATHS.get('S03_L04_courtyard_after_school_post_day1'),
)


def finalize_pair_status(df: pd.DataFrame) -> pd.DataFrame:
    """Determine PRE–POST availability for every comparison pair."""
    df = df.copy()
    for pair_id, group in df.groupby('pair_id', sort=False):
        pre_available = bool(group.loc[group['condition'] == 'pre', 'video_available'].any())
        post_available = bool(group.loc[group['condition'] == 'post', 'video_available'].any())
        paired = pre_available and post_available
        if paired:
            status = 'complete_pair'
        elif post_available:
            status = 'post_only'
        elif pre_available:
            status = 'pre_only'
        else:
            status = 'no_video'
        mask = df['pair_id'] == pair_id
        df.loc[mask, 'paired_comparison_available'] = paired
        df.loc[mask, 'comparison_status'] = status
    return df


def add_local_file_status(df: pd.DataFrame) -> pd.DataFrame:
    """Check whether selected video files exist locally."""
    df = df.copy()
    exists = []
    for row in df.itertuples(index=False):
        if not row.video_available:
            exists.append(False)
            continue
        exists.append(Path(row.video_path_wsl).is_file())
    df['file_exists_local'] = exists
    return df


def run_manifest_checks(df: pd.DataFrame) -> None:
    """Fail if the locked manifest structure is inconsistent."""
    if len(df) != 60:
        raise RuntimeError(f'Expected 60 planned PRE/POST slots, found {len(df)}.')
    selected_count = int(df['video_available'].sum())
    if selected_count != 59:
        raise RuntimeError(f'Expected 59 selected CCTV videos, found {selected_count}.')
    location_count = df[['school_id', 'location_id']].drop_duplicates().shape[0]
    if location_count != 10:
        raise RuntimeError(f'Expected 10 camera locations, found {location_count}.')
    pair_count = df['pair_id'].nunique()
    if pair_count != 30:
        raise RuntimeError(f'Expected 30 location-period pairs, found {pair_count}.')
    if df['sample_id'].duplicated().any():
        duplicated = df.loc[df['sample_id'].duplicated(keep=False), 'sample_id'].tolist()
        raise RuntimeError(f'Duplicate sample_id detected:\n{duplicated}')
    selected = df[df['video_available']]
    duplicate_path_mask = selected['video_path_windows'].duplicated(keep=False)
    if duplicate_path_mask.any():
        duplicate_paths = selected.loc[duplicate_path_mask, 'video_path_windows'].tolist()
        raise RuntimeError(f'Duplicate selected video paths detected:\n{duplicate_paths}')
    pair_table = df[['pair_id', 'comparison_status']].drop_duplicates()
    complete_pairs = int((pair_table['comparison_status'] == 'complete_pair').sum())
    post_only_pairs = int((pair_table['comparison_status'] == 'post_only').sum())
    if complete_pairs != 29:
        raise RuntimeError(f'Expected 29 complete PRE–POST pairs, found {complete_pairs}.')
    if post_only_pairs != 1:
        raise RuntimeError(f'Expected exactly 1 POST-only pair, found {post_only_pairs}.')
    roi_config_count = df['roi_config_id'].nunique()
    if roi_config_count != 13:
        raise RuntimeError(f'Expected 13 final ROI configurations, found {roi_config_count}.')
    expected_condition_specific = {
        'S01_L02_dome_2_pre',
        'S01_L02_dome_2_post',
        'S03_L01_dome_1_pre',
        'S03_L01_dome_1_post',
        'S03_L04_courtyard_pre',
        'S03_L04_courtyard_post'
    }
    actual_roi_configs = set(df['roi_config_id'].unique())
    missing_specific = expected_condition_specific - actual_roi_configs
    if missing_specific:
        raise RuntimeError(f'Missing condition-specific ROI configurations:\n{sorted(missing_specific)}')


def main() -> None:
    df = pd.DataFrame(records)
    df = finalize_pair_status(df)
    df = add_local_file_status(df)
    run_manifest_checks(df)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_PATH, index=False, encoding='utf-8-sig')
    selected = df[df['video_available']]
    files_found = int(selected['file_exists_local'].sum())
    pair_table = df[['pair_id', 'comparison_status']].drop_duplicates()
    complete_pairs = int((pair_table['comparison_status'] == 'complete_pair').sum())
    incomplete_pairs = int(len(pair_table) - complete_pairs)
    roi_configs = df[['roi_config_id', 'roi_strategy']].drop_duplicates().sort_values('roi_config_id')
    print()
    print('=' * 88)
    print('FINAL ANALYSIS VIDEO MANIFEST CREATED')
    print('=' * 88)
    print(f'Planned PRE/POST slots : {len(df)}')
    print(f'Selected CCTV videos   : {len(selected)}')
    print(f'Files found locally    : {files_found}/{len(selected)}')
    print(f"Schools                : {df['school_id'].nunique()}")
    print(f"Locations              : {df[['school_id', 'location_id']].drop_duplicates().shape[0]}")
    print(f'Observation pairs      : {len(pair_table)}')
    print(f'Complete PRE-POST pairs: {complete_pairs}')
    print(f'Incomplete pairs       : {incomplete_pairs}')
    print(f'Final ROI configs      : {len(roi_configs)}')
    print()
    print('FINAL ROI CONFIGURATION MAP')
    print('-' * 88)
    for row in roi_configs.itertuples(index=False):
        print(f'{row.roi_config_id:<38} | {row.roi_strategy}')
    print()
    print('-' * 88)
    print('Condition-specific PRE/POST ROI:')
    print('  S01 L02 Dome 2')
    print('  S03 L01 Dome 1')
    print('  S03 L04 Courtyard')
    print()
    print(f'Saved manifest:\n{OUTPUT_PATH}')
    print('=' * 88)
    if files_found != len(selected):
        print()
        print('[WARNING] Some selected CCTV videos were not found locally.')
        print('Do not start batch analysis until all selected file paths are resolved.')
    else:
        print()
        print('[PASS] Manifest structure is valid.')
        print('[PASS] 59/59 selected CCTV videos found.')
        print('[PASS] 29/30 PRE-POST comparisons complete.')
        print('[PASS] 13 final ROI configurations locked.')
if __name__ == '__main__':
    main()
