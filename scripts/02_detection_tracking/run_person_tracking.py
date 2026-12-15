from __future__ import annotations
from pathlib import Path
import argparse
import csv
import json
import time
import traceback

import cv2
import pandas as pd
from ultralytics import YOLO


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MANIFEST_PATH = PROJECT_ROOT / 'data' / '02_metadata' / 'analysis_video_manifest.csv'
OUTPUT_ROOT = PROJECT_ROOT / 'outputs' / '05_production_tracking'
STATUS_CSV = OUTPUT_ROOT / 'production_tracking_status.csv'

def as_bool(value) -> bool:
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    return text in {'true', '1', 'yes', 'y'}

def get_video_metadata(video_path: Path) -> dict:
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f'Unable to open video:\n{video_path}')
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    capture.release()
    duration_s = frame_count / fps if fps > 0 else None
    return {
        'fps': fps,
        'frame_count': frame_count,
        'width': width,
        'height': height,
        'duration_s': duration_s
    }

def write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf-8-sig') as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

def output_dir_for_row(row) -> Path:
    return OUTPUT_ROOT / str(row.school_id) / str(row.location_id) / str(row.sample_id)

def success_file_for_row(row) -> Path:
    return output_dir_for_row(row) / '_SUCCESS.json'

def failure_file_for_row(row) -> Path:
    return output_dir_for_row(row) / '_FAILED.json'

def tracking_complete(row) -> bool:
    output_dir = output_dir_for_row(row)
    required = [
        output_dir / 'tracking.csv',
        output_dir / 'occupancy_by_frame.csv',
        output_dir / 'benchmark.json',
        output_dir / '_SUCCESS.json'
    ]
    return all((path.is_file() for path in required))

def build_status_table(selected: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for row in selected.itertuples(index=False):
        output_dir = output_dir_for_row(row)
        success_file = output_dir / '_SUCCESS.json'
        failure_file = output_dir / '_FAILED.json'
        if success_file.is_file():
            status = 'COMPLETE'
        elif failure_file.is_file():
            status = 'FAILED'
        elif (output_dir / 'tracking.csv').is_file():
            status = 'PARTIAL'
        else:
            status = 'PENDING'
        rows.append({
            'sample_id': row.sample_id,
            'school_id': row.school_id,
            'location_id': row.location_id,
            'period': row.period,
            'condition': row.condition,
            'video_id': row.video_id,
            'status': status,
            'output_dir': str(output_dir)
        })
    return pd.DataFrame(rows)

def save_status(selected: pd.DataFrame) -> None:
    """Save current batch status."""
    status = build_status_table(selected)
    status.to_csv(STATUS_CSV, index=False, encoding='utf-8-sig')

def run_one_video(
    row,
    model_name: str,
    tracker_name: str,
    image_size: int,
    confidence: float,
    save_annotated: bool
) -> dict:
    """Run locked production person detection and tracking."""
    video_path = Path(str(row.video_path_wsl))
    if not video_path.is_file():
        raise FileNotFoundError(f'Selected CCTV video not found:\n{video_path}')
    output_dir = output_dir_for_row(row)
    output_dir.mkdir(parents=True, exist_ok=True)
    failed_marker = output_dir / '_FAILED.json'
    if failed_marker.exists():
        failed_marker.unlink()
    metadata = get_video_metadata(video_path)
    print()
    print('=' * 92)
    print('PRODUCTION PERSON DETECTION + TRACKING')
    print('=' * 92)
    print(f'Sample       : {row.sample_id}')
    print(f'School       : {row.school_id}')
    print(f'Location     : {row.location_id}')
    print(f'Period       : {row.period}')
    print(f'Condition    : {row.condition}')
    print(f'Video        : {video_path.name}')
    print(f"Resolution   : {metadata['width']} x {metadata['height']}")
    print(f"FPS          : {metadata['fps']:.3f}")
    if metadata['duration_s'] is not None:
        print(f"Duration     : {metadata['duration_s'] / 60:.2f} min")
    print(f'Model        : {model_name}')
    print(f'Tracker      : {tracker_name}')
    print(f'imgsz        : {image_size}')
    print(f'conf         : {confidence}')
    print('Device       : CPU')
    print(f'Output       : {output_dir}')
    print('=' * 92)
    # Use a fresh model for each clip to keep tracker states independent.
    model = YOLO(model_name)
    writer = None
    annotated_path = output_dir / 'annotated_video.mp4'
    if save_annotated:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(
            str(annotated_path),
            fourcc,
            metadata['fps'],
            (metadata['width'], metadata['height'])
        )
        if not writer.isOpened():
            raise RuntimeError('Unable to create annotated video.')
    tracking_rows = []
    occupancy_rows = []
    start_time = time.perf_counter()
    results = model.track(
        source=str(video_path),
        stream=True,
        persist=True,
        tracker=tracker_name,
        classes=[0],
        conf=confidence,
        imgsz=image_size,
        device='cpu',
        verbose=False
    )
    frame_index = 0
    for result in results:
        boxes = result.boxes
        tracked_person_count = 0
        if boxes is not None and len(boxes) > 0:
            xyxy = boxes.xyxy.cpu().numpy()
            confidences = boxes.conf.cpu().numpy()
            if boxes.id is not None:
                track_ids = boxes.id.int().cpu().tolist()
            else:
                track_ids = [-1] * len(xyxy)
            for box, detection_conf, track_id in zip(xyxy, confidences, track_ids):
                x1, y1, x2, y2 = map(float, box)
                center_x = (x1 + x2) / 2.0
                center_y = (y1 + y2) / 2.0
                tracking_rows.append({
                    'frame_index': frame_index,
                    'timestamp_s': frame_index / metadata['fps'] if metadata['fps'] > 0 else None,
                    'track_id': int(track_id),
                    'confidence': float(detection_conf),
                    'x1': x1,
                    'y1': y1,
                    'x2': x2,
                    'y2': y2,
                    'center_x': center_x,
                    'center_y': center_y
                })
                if track_id >= 0:
                    tracked_person_count += 1
        occupancy_rows.append({
            'frame_index': frame_index,
            'timestamp_s': frame_index / metadata['fps'] if metadata['fps'] > 0 else None,
            'tracked_person_count': tracked_person_count
        })
        if writer is not None:
            writer.write(result.plot())
        frame_index += 1
        if frame_index % 500 == 0:
            elapsed = time.perf_counter() - start_time
            processing_fps = frame_index / elapsed if elapsed > 0 else 0.0
            print(f"[PROGRESS] {row.sample_id} | frame {frame_index}/{metadata['frame_count']} | {elapsed / 60:.1f} min | {processing_fps:.2f} FPS")
    elapsed = time.perf_counter() - start_time
    if writer is not None:
        writer.release()
    tracking_path = output_dir / 'tracking.csv'
    occupancy_path = output_dir / 'occupancy_by_frame.csv'
    benchmark_path = output_dir / 'benchmark.json'
    write_csv(
        tracking_path,
        tracking_rows,
        [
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
    )
    write_csv(occupancy_path, occupancy_rows, ['frame_index', 'timestamp_s', 'tracked_person_count'])
    valid_track_ids = {row_data['track_id'] for row_data in tracking_rows if row_data['track_id'] >= 0}
    occupancy_values = [row_data['tracked_person_count'] for row_data in occupancy_rows]
    mean_occupancy = sum(occupancy_values) / len(occupancy_values) if occupancy_values else 0.0
    peak_occupancy = max(occupancy_values) if occupancy_values else 0
    processing_fps = frame_index / elapsed if elapsed > 0 else None
    real_time_factor = elapsed / metadata['duration_s'] if metadata['duration_s'] and metadata['duration_s'] > 0 else None
    benchmark = {
        'sample_id': row.sample_id,
        'pair_id': row.pair_id,
        'school_id': row.school_id,
        'location_id': row.location_id,
        'period': row.period,
        'condition': row.condition,
        'post_day': None if pd.isna(row.post_day) else int(row.post_day),
        'video_id': row.video_id,
        'video_path': str(video_path),
        'roi_config_id': row.roi_config_id,
        'model': model_name,
        'tracker': tracker_name,
        'device': 'cpu',
        'image_size': image_size,
        'confidence_threshold': confidence,
        'source_fps': metadata['fps'],
        'source_frame_count': metadata['frame_count'],
        'resolution_width': metadata['width'],
        'resolution_height': metadata['height'],
        'video_duration_s': metadata['duration_s'],
        'frames_processed': frame_index,
        'processing_time_s': elapsed,
        'processing_time_min': elapsed / 60.0,
        'processing_fps': processing_fps,
        'real_time_factor': real_time_factor,
        'raw_track_ids_within_clip': len(valid_track_ids),
        'mean_tracked_occupancy_per_frame': mean_occupancy,
        'peak_tracked_occupancy': peak_occupancy,
        'tracking_observations': len(tracking_rows),
        'annotated_video_saved': save_annotated
    }
    with benchmark_path.open('w', encoding='utf-8') as file:
        json.dump(benchmark, file, indent=2)
    success_payload = {
        'status': 'SUCCESS',
        'sample_id': row.sample_id,
        'video_id': row.video_id,
        'frames_processed': frame_index,
        'tracking_observations': len(tracking_rows),
        'processing_time_min': elapsed / 60.0,
        'output_dir': str(output_dir)
    }
    with (output_dir / '_SUCCESS.json').open('w', encoding='utf-8') as file:
        json.dump(success_payload, file, indent=2)
    print()
    print(f'[SUCCESS] {row.sample_id}')
    print(f'Frames           : {frame_index}')
    print(f'Raw track IDs    : {len(valid_track_ids)}')
    print(f'Mean occupancy   : {mean_occupancy:.3f}')
    print(f'Peak occupancy   : {peak_occupancy}')
    print(f'Runtime          : {elapsed / 60:.2f} min')
    return benchmark

def main() -> None:
    parser = argparse.ArgumentParser(description='Production batch person detection and BoT-SORT tracking for selected CCTV videos.')
    parser.add_argument('--manifest', type=Path, default=MANIFEST_PATH)
    parser.add_argument(
        '--school',
        choices=['S01', 'S02', 'S03'],
        default=None,
        help='Optional school filter.'
    )
    parser.add_argument('--sample-id', default=None, help='Optional single sample_id.')
    parser.add_argument('--model', default='yolo11s.pt')
    parser.add_argument('--tracker', default='botsort.yaml')
    parser.add_argument('--imgsz', type=int, default=960)
    parser.add_argument('--conf', type=float, default=0.2)
    parser.add_argument(
        '--save-annotated',
        action=argparse.BooleanOptionalAction,
        default=False,
        help='Annotated videos are disabled by default to save time and storage.'
    )
    parser.add_argument(
        '--force',
        action='store_true',
        help='Reprocess samples that already have a valid success marker.'
    )
    parser.add_argument('--fail-fast', action='store_true', help='Stop immediately if one video fails.')
    parser.add_argument(
        '--limit',
        type=int,
        default=None,
        help='Optional number of samples for testing.'
    )
    args = parser.parse_args()
    manifest_path = args.manifest.expanduser().resolve()
    if not manifest_path.is_file():
        raise FileNotFoundError(f'Manifest not found:\n{manifest_path}')
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_csv(manifest_path)
    selected = manifest[manifest['video_available'].map(as_bool) & manifest['analysis_include'].map(as_bool)].copy()
    if args.school:
        selected = selected[selected['school_id'] == args.school]
    if args.sample_id:
        selected = selected[selected['sample_id'] == args.sample_id]
    period_order = {'morning': 0, 'lunch': 1, 'after_school': 2}
    condition_order = {'pre': 0, 'post': 1}
    selected['_period_order'] = selected['period'].map(period_order).fillna(99)
    selected['_condition_order'] = selected['condition'].map(condition_order).fillna(99)
    selected = selected.sort_values([
        'school_id',
        'location_id',
        '_period_order',
        '_condition_order'
    ]).reset_index(drop=True)
    if args.limit is not None:
        selected = selected.head(args.limit)
    if selected.empty:
        raise RuntimeError('No selected CCTV videos matched the requested filters.')
    print()
    print('=' * 92)
    print('PRODUCTION TRACKING BATCH')
    print('=' * 92)
    print(f'Samples in this run : {len(selected)}')
    print(f'Model               : {args.model}')
    print(f'Tracker             : {args.tracker}')
    print(f'Image size          : {args.imgsz}')
    print(f'Confidence          : {args.conf}')
    print('Device              : CPU')
    print(f'Annotated videos    : {args.save_annotated}')
    print(f'Output root         : {OUTPUT_ROOT}')
    print('=' * 92)
    save_status(selected)
    total = len(selected)
    completed = 0
    skipped = 0
    failed = 0
    batch_start = time.perf_counter()
    for index, row in enumerate(selected.itertuples(index=False), start=1):
        print()
        print(f'\n######## SAMPLE {index}/{total} ########')
        print(row.sample_id)
        if tracking_complete(row) and (not args.force):
            print('[SKIP] Already complete.')
            skipped += 1
            save_status(selected)
            continue
        try:
            run_one_video(
                row=row,
                model_name=args.model,
                tracker_name=args.tracker,
                image_size=args.imgsz,
                confidence=args.conf,
                save_annotated=args.save_annotated
            )
            completed += 1
        except Exception as error:
            failed += 1
            output_dir = output_dir_for_row(row)
            output_dir.mkdir(parents=True, exist_ok=True)
            failure_payload = {
                'status': 'FAILED',
                'sample_id': row.sample_id,
                'video_id': row.video_id,
                'error': str(error),
                'traceback': traceback.format_exc()
            }
            with (output_dir / '_FAILED.json').open('w', encoding='utf-8') as file:
                json.dump(failure_payload, file, indent=2)
            print()
            print(f'[FAILED] {row.sample_id}')
            print(error)
            if args.fail_fast:
                save_status(selected)
                raise
        save_status(selected)
    batch_elapsed = time.perf_counter() - batch_start
    status = build_status_table(selected)
    complete_total = int((status['status'] == 'COMPLETE').sum())
    failed_total = int((status['status'] == 'FAILED').sum())
    print()
    print('=' * 92)
    print('PRODUCTION TRACKING BATCH SUMMARY')
    print('=' * 92)
    print(f'Samples requested  : {total}')
    print(f'Completed this run : {completed}')
    print(f'Skipped existing   : {skipped}')
    print(f'Failed this run     : {failed}')
    print(f'Total COMPLETE      : {complete_total}/{total}')
    print(f'Total FAILED        : {failed_total}')
    print(f'Batch runtime       : {batch_elapsed / 60:.2f} min')
    print(f'Status CSV          : {STATUS_CSV}')
    print('=' * 92)
if __name__ == '__main__':
    main()
