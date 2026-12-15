from __future__ import annotations

"""Prepare ROI annotation workspaces using the selected reference frames."""

from pathlib import Path
import csv
import hashlib
import importlib.util
import json
import shutil
PROJECT_ROOT = Path(__file__).resolve().parents[2]
ANNOTATOR_SCRIPT = PROJECT_ROOT / 'scripts' / '03_spatial_analysis' / 'create_roi_annotator.py'
REFERENCE_ROOT = PROJECT_ROOT / 'outputs' / '03_camera_view_qc'
OUTPUT_ROOT = PROJECT_ROOT / 'outputs' / '04_roi_configs'
PILOT_JSON_CANDIDATES = [
    PROJECT_ROOT / 'outputs' / '01_roi_reference' / 'S01' / 'L01_dome_1' / 'post' / 'roi_config_S01_L01_dome_1_post.json',
    PROJECT_ROOT / 'outputs' / '01_roi_reference' / 'S01_dome1' / 'roi_config_S01_L01_dome_1_post.json',
]
PILOT_PREVIEW_CANDIDATES = [
    PROJECT_ROOT / 'outputs' / '01_roi_reference' / 'S01' / 'L01_dome_1' / 'post' / 'roi_preview_S01_L01_dome_1_post.png',
    PROJECT_ROOT / 'outputs' / '01_roi_reference' / 'S01_dome1' / 'roi_preview_S01_L01_dome_1_post.png',
]
# 10 camera locations; 3 use separate PRE and POST annotations.
ROI_CONFIGS = [
    {
        'roi_config_id': 'S01_L01_dome_1_shared',
        'school_id': 'S01',
        'location_id': 'L01_dome_1',
        'location_name': 'Dome 1',
        'roi_condition': 'shared',
        'reference_condition': 'post',
        'annotation_required': False,
        'status': 'DONE',
        'note': 'Locked pilot ROI. Shared PRE/POST camera geometry.',
    },
    {
        'roi_config_id': 'S01_L02_dome_2_pre',
        'school_id': 'S01',
        'location_id': 'L02_dome_2',
        'location_name': 'Dome 2',
        'roi_condition': 'pre',
        'reference_condition': 'pre',
        'annotation_required': True,
        'status': 'PENDING',
        'note': 'PRE camera geometry differs from POST.',
    },
    {
        'roi_config_id': 'S01_L02_dome_2_post',
        'school_id': 'S01',
        'location_id': 'L02_dome_2',
        'location_name': 'Dome 2',
        'roi_condition': 'post',
        'reference_condition': 'post',
        'annotation_required': True,
        'status': 'PENDING',
        'note': 'POST camera geometry differs from PRE.',
    },
    {
        'roi_config_id': 'S01_L03_walkway_shared',
        'school_id': 'S01',
        'location_id': 'L03_walkway',
        'location_name': 'Walkway',
        'roi_condition': 'shared',
        'reference_condition': 'post',
        'annotation_required': True,
        'status': 'PENDING',
        'note': 'Shared PRE/POST camera geometry.',
    },
    {
        'roi_config_id': 'S02_L01_courtyard_shared',
        'school_id': 'S02',
        'location_id': 'L01_courtyard',
        'location_name': 'Courtyard',
        'roi_condition': 'shared',
        'reference_condition': 'post',
        'annotation_required': True,
        'status': 'PENDING',
        'note': 'Shared PRE/POST camera geometry.',
    },
    {
        'roi_config_id': 'S02_L02_restroom_front_shared',
        'school_id': 'S02',
        'location_id': 'L02_restroom_front',
        'location_name': 'Restroom Front',
        'roi_condition': 'shared',
        'reference_condition': 'post',
        'annotation_required': True,
        'status': 'PENDING',
        'note': 'Shared PRE/POST camera geometry.',
    },
    {
        'roi_config_id': 'S02_L03_4th_floor_shared',
        'school_id': 'S02',
        'location_id': 'L03_4th_floor',
        'location_name': '4th Floor',
        'roi_condition': 'shared',
        'reference_condition': 'post',
        'annotation_required': True,
        'status': 'PENDING',
        'note': 'Shared PRE/POST camera geometry.',
    },
    {
        'roi_config_id': 'S03_L01_dome_1_pre',
        'school_id': 'S03',
        'location_id': 'L01_dome_1',
        'location_name': 'Dome 1',
        'roi_condition': 'pre',
        'reference_condition': 'pre',
        'annotation_required': True,
        'status': 'PENDING',
        'note': 'Known PRE/POST camera-angle change.',
    },
    {
        'roi_config_id': 'S03_L01_dome_1_post',
        'school_id': 'S03',
        'location_id': 'L01_dome_1',
        'location_name': 'Dome 1',
        'roi_condition': 'post',
        'reference_condition': 'post',
        'annotation_required': True,
        'status': 'PENDING',
        'note': 'Known PRE/POST camera-angle change.',
    },
    {
        'roi_config_id': 'S03_L02_dome_2_shared',
        'school_id': 'S03',
        'location_id': 'L02_dome_2',
        'location_name': 'Dome 2',
        'roi_condition': 'shared',
        'reference_condition': 'post',
        'annotation_required': True,
        'status': 'PENDING',
        'note': 'Shared PRE/POST camera geometry.',
    },
    {
        'roi_config_id': 'S03_L03_balcony_shared',
        'school_id': 'S03',
        'location_id': 'L03_balcony',
        'location_name': 'Balcony',
        'roi_condition': 'shared',
        'reference_condition': 'post',
        'annotation_required': True,
        'status': 'PENDING',
        'note': 'Shared PRE/POST camera geometry.',
    },
    {
        'roi_config_id': 'S03_L04_courtyard_pre',
        'school_id': 'S03',
        'location_id': 'L04_courtyard',
        'location_name': 'Courtyard',
        'roi_condition': 'pre',
        'reference_condition': 'pre',
        'annotation_required': True,
        'status': 'PENDING',
        'note': 'Known PRE/POST camera-angle change.',
    },
    {
        'roi_config_id': 'S03_L04_courtyard_post',
        'school_id': 'S03',
        'location_id': 'L04_courtyard',
        'location_name': 'Courtyard',
        'roi_condition': 'post',
        'reference_condition': 'post',
        'annotation_required': True,
        'status': 'PENDING',
        'note': 'Known PRE/POST camera-angle change.',
    },
]



def load_annotator_module():
    """Load the existing ROI annotator generator."""
    if not ANNOTATOR_SCRIPT.exists():
        raise FileNotFoundError(f'ROI annotator script not found:\n{ANNOTATOR_SCRIPT}')
    spec = importlib.util.spec_from_file_location('roi_annotator_v2', ANNOTATOR_SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError('Could not load ROI annotator module.')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    required_functions = ['image_to_data_uri', 'build_html']
    for function_name in required_functions:
        if not hasattr(module, function_name):
            raise RuntimeError(f'Existing ROI annotator does not contain required function: {function_name}')
    return module



def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()



def find_first_existing(candidates: list[Path]) -> Path | None:
    for path in candidates:
        if path.is_file():
            return path
    return None



def get_reference_path(config: dict) -> Path:
    """Get PRE or POST camera reference image."""
    return REFERENCE_ROOT / config['school_id'] / config['location_id'] / f"{config['reference_condition']}_reference.jpg"



def final_json_name(config: dict) -> str:
    return f"roi_config_{config['school_id']}_{config['location_id']}_{config['roi_condition']}.json"



def final_preview_name(config: dict) -> str:
    return f"roi_preview_{config['school_id']}_{config['location_id']}_{config['roi_condition']}.png"



def copy_reference_image(source: Path, destination_dir: Path, reference_condition: str) -> Path:
    """Copy the annotation reference image into the ROI folder."""
    destination = destination_dir / f'reference_{reference_condition}.jpg'
    shutil.copy2(source, destination)
    return destination



def promote_locked_pilot_roi(config: dict, config_dir: Path) -> tuple[Path, Path | None]:
    """
    Convert the existing S01 L01 POST pilot ROI into
    the final shared ROI configuration.
    """
    source_json = find_first_existing(PILOT_JSON_CANDIDATES)
    if source_json is None:
        raise FileNotFoundError('Locked S01 L01 pilot ROI JSON was not found.\n\nExpected one of:\n' + '\n'.join((str(path) for path in PILOT_JSON_CANDIDATES)))
    with source_json.open('r', encoding='utf-8') as file:
        roi_data = json.load(file)
    geometry_qc = roi_data.get('geometry_qc', {})
    if not geometry_qc.get('passed', False):
        raise RuntimeError('Existing S01 L01 pilot ROI does not have geometry_qc.passed = true.')
    roi_data['roi_config_id'] = config['roi_config_id']
    roi_data['condition'] = 'shared'
    roi_data['camera_view_id'] = config['roi_config_id']
    roi_data['roi_strategy'] = 'shared'
    roi_data['source_roi'] = {
        'source_condition': 'post',
        'source_json': str(source_json),
        'note': 'Locked POST pilot ROI promoted to shared PRE/POST ROI after camera-view validation.',
    }
    destination_json = config_dir / final_json_name(config)
    with destination_json.open('w', encoding='utf-8') as file:
        json.dump(roi_data, file, indent=2)
    source_preview = find_first_existing(PILOT_PREVIEW_CANDIDATES)
    destination_preview = None
    if source_preview is not None:
        destination_preview = config_dir / final_preview_name(config)
        shutil.copy2(source_preview, destination_preview)
    return (destination_json, destination_preview)



def create_annotator(annotator, config: dict, config_dir: Path, reference_path: Path) -> Path:
    """Create standalone browser annotator HTML."""
    metadata = {
        'schema_version': '2.0',
        'roi_config_id': config['roi_config_id'],
        'school_id': config['school_id'],
        'location_id': config['location_id'],
        'location_name': config['location_name'],
        'condition': config['roi_condition'],
        'reference_condition': config['reference_condition'],
        'camera_view_id': config['roi_config_id'],
        'reference_image': str(reference_path),
        'reference_image_sha256': file_sha256(reference_path),
    }
    image_data_uri = annotator.image_to_data_uri(reference_path)
    html = annotator.build_html(image_data_uri=image_data_uri, metadata=metadata)
    html_path = config_dir / 'roi_annotator_v2.html'
    html_path.write_text(html, encoding='utf-8')
    return html_path



def save_config_metadata(
    config: dict,
    config_dir: Path,
    reference_path: Path,
    annotator_path: Path | None
) -> Path:
    metadata_path = config_dir / 'roi_annotation_metadata.json'
    payload = {
        'schema_version': '1.0',
        'roi_config_id': config['roi_config_id'],
        'school_id': config['school_id'],
        'location_id': config['location_id'],
        'location_name': config['location_name'],
        'roi_condition': config['roi_condition'],
        'reference_condition': config['reference_condition'],
        'annotation_required': config['annotation_required'],
        'annotation_status': config['status'],
        'reference_image': str(reference_path),
        'reference_image_sha256': file_sha256(reference_path),
        'annotator_path': str(annotator_path) if annotator_path else '',
        'expected_final_json': final_json_name(config),
        'expected_preview_png': final_preview_name(config),
        'note': config['note'],
    }
    with metadata_path.open('w', encoding='utf-8') as file:
        json.dump(payload, file, indent=2)
    return metadata_path



def build_index(rows: list[dict]) -> str:
    """Create one browser page linking all ROI annotators."""
    table_rows = []
    for row in rows:
        if row['annotation_required']:
            action = f'''<a href="{row['relative_html_path']}">Open Annotator</a>'''
        else:
            action = '<strong>Already Completed</strong>'
        css_class = 'done' if row['status'] == 'DONE' else 'pending'
        table_rows.append(f'''\n            <tr>\n                <td>{row['number']}</td>\n                <td>{row['school_id']}</td>\n                <td>{row['location_name']}</td>\n                <td>{row['roi_condition'].upper()}</td>\n                <td>{row['reference_condition'].upper()}</td>\n                <td class="{css_class}">\n                    {row['status']}\n                </td>\n                <td>{action}</td>\n                <td>{row['note']}</td>\n            </tr>\n            ''')
    rows_html = '\n'.join(table_rows)
    return f"""
<!DOCTYPE html>

<html lang="en">

<head>

<meta charset="UTF-8">

<title>
School CCTV ROI Annotation Plan
</title>

<style>

body {{
    font-family: Arial, Helvetica, sans-serif;
    margin: 30px;
    background: #f5f5f5;
    color: #222;
}}

h1 {{
    margin-bottom: 5px;
}}

.summary,
.instructions {{
    background: white;
    padding: 16px;
    border-radius: 8px;
    margin-bottom: 20px;
    line-height: 1.6;
}}

table {{
    border-collapse: collapse;
    width: 100%;
    background: white;
}}

th,
td {{
    border: 1px solid #cccccc;
    padding: 9px;
    text-align: left;
    vertical-align: top;
}}

th {{
    background: #eeeeee;
}}

.done {{
    color: green;
    font-weight: bold;
}}

.pending {{
    color: #b45f06;
    font-weight: bold;
}}

a {{
    font-weight: bold;
}}

</style>

</head>


<body>


<h1>
School CCTV ROI Annotation Plan
</h1>


<div class="summary">

<strong>
Final ROI configurations:
</strong>
13

<br>

<strong>
Already completed:
</strong>
1

<br>

<strong>
Remaining annotations:
</strong>
12

</div>


<table>

<thead>

<tr>
    <th>#</th>
    <th>School</th>
    <th>Location</th>
    <th>ROI</th>
    <th>Reference</th>
    <th>Status</th>
    <th>Action</th>
    <th>Note</th>
</tr>

</thead>


<tbody>

{rows_html}

</tbody>

</table>


<div class="instructions">

<strong>
Polygon rules
</strong>

<br><br>

Blue = Analysis Area

<br>

Green = Intervention Zone

<br>

Orange = Edge / Circulation Zone

<br>

Red = Exclude Zone (optional)

<br><br>

For a SHARED configuration, the POST reference is used
because the intervention footprint is easier to identify.
The resulting ROI will later be mapped to both PRE and POST
after validated camera-view compatibility.

<br><br>

For PRE-specific configurations, the intervention zone means
the physically equivalent footprint that later receives
the intervention. The renovation does not need to be visible
in the PRE image.

<br><br>

Always run Geometry QC and obtain FINAL QC: PASS
before saving the ROI JSON.

</div>


</body>

</html>
"""



def main() -> None:
    annotator = load_annotator_module()
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    plan_rows = []
    print()
    print('=' * 92)
    print('PREPARING FINAL ROI ANNOTATION WORKSPACE')
    print('=' * 92)
    for number, config in enumerate(ROI_CONFIGS, start=1):
        roi_config_id = config['roi_config_id']
        config_dir = OUTPUT_ROOT / roi_config_id
        config_dir.mkdir(parents=True, exist_ok=True)
        reference_path = get_reference_path(config)
        if not reference_path.is_file():
            raise FileNotFoundError(f'Reference image not found:\n{reference_path}')
        copied_reference = copy_reference_image(
            source=reference_path,
            destination_dir=config_dir,
            reference_condition=config['reference_condition']
        )
        annotator_path = None
        if config['annotation_required']:
            annotator_path = create_annotator(
                annotator=annotator,
                config=config,
                config_dir=config_dir,
                reference_path=reference_path
            )
            marker = 'READY'
        else:
            pilot_json, pilot_preview = promote_locked_pilot_roi(config=config, config_dir=config_dir)
            marker = 'DONE'
            print(f'         JSON    : {pilot_json.name}')
            if pilot_preview:
                print(f'         Preview : {pilot_preview.name}')
            else:
                print('         Preview : not found (JSON retained)')
        metadata_path = save_config_metadata(
            config=config,
            config_dir=config_dir,
            reference_path=copied_reference,
            annotator_path=annotator_path
        )
        if annotator_path:
            relative_html_path = annotator_path.relative_to(OUTPUT_ROOT).as_posix()
        else:
            relative_html_path = ''
        plan_rows.append({
            'number': number,
            **config,
            'reference_path': str(copied_reference),
            'annotator_path': str(annotator_path) if annotator_path else '',
            'relative_html_path': relative_html_path,
            'metadata_path': str(metadata_path),
            'expected_final_json': final_json_name(config),
            'expected_preview_png': final_preview_name(config)
        })
        print(f'[{number:02d}/13] {marker:<5} | {roi_config_id}')
    csv_path = OUTPUT_ROOT / 'roi_annotation_plan.csv'
    csv_fields = [
        'number',
        'roi_config_id',
        'school_id',
        'location_id',
        'location_name',
        'roi_condition',
        'reference_condition',
        'annotation_required',
        'status',
        'reference_path',
        'annotator_path',
        'metadata_path',
        'expected_final_json',
        'expected_preview_png',
        'note',
    ]
    with csv_path.open('w', newline='', encoding='utf-8-sig') as file:
        writer = csv.DictWriter(file, fieldnames=csv_fields)
        writer.writeheader()
        for row in plan_rows:
            writer.writerow({field: row[field] for field in csv_fields})
    json_path = OUTPUT_ROOT / 'roi_annotation_plan.json'
    with json_path.open('w', encoding='utf-8') as file:
        json.dump(
            {'schema_version': '1.0', 'total_roi_configurations': 13, 'completed_at_setup': 1, 'remaining_annotations': 12, 'roi_configurations': plan_rows},
            file,
            indent=2
        )
    index_path = OUTPUT_ROOT / 'roi_annotation_index.html'
    index_path.write_text(build_index(plan_rows), encoding='utf-8')
    print()
    print('=' * 92)
    print('ROI ANNOTATION WORKSPACE READY')
    print('=' * 92)
    print('Final ROI configurations : 13')
    print('Already completed        : 1')
    print('Remaining annotations    : 12')
    print()
    print('Master annotation page:')
    print(index_path)
    print()
    print('Plan CSV:')
    print(csv_path)
    print()
    print('Plan JSON:')
    print(json_path)
    print()
    print('Next:')
    print('Open roi_annotation_index.html in Windows Chrome/Edge and complete the 12 PENDING ROI configurations.')
    print('=' * 92)
if __name__ == '__main__':
    main()
