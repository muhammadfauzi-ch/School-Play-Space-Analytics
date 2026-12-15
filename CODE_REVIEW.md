# Curated scientific code: audit trail

## Source-to-public name mapping

| Original / review script | Public script |
|---|---|
| `02_build_analysis_video_manifest.py` | `scripts/01_data_processing/build_video_manifest.py` |
| `03_qc_analysis_video_manifest.py` | `scripts/01_data_processing/validate_video_manifest.py` |
| `08_batch_production_tracking.py` | `scripts/02_detection_tracking/run_person_tracking.py` |
| `09_postprocess_completed_samples.py` | `scripts/02_detection_tracking/postprocess_tracking.py` |
| `00_create_roi_annotator.py` | `scripts/03_spatial_analysis/create_roi_annotator.py` |
| `02_prepare_all_roi_annotators.py` | `scripts/03_spatial_analysis/prepare_roi_annotations.py` |
| `03_audit_all_roi_configs.py` | `scripts/03_spatial_analysis/validate_roi_configs.py` |
| `10_build_quantitative_metrics.py` | `scripts/04_behavioral_analysis/calculate_quantitative_metrics.py` |
| `11_build_behavior_social_safety.py` | `scripts/04_behavioral_analysis/analyze_behavior_social_safety.py` |
| `12_build_prepost_renovation_comparison.py` | `scripts/04_behavioral_analysis/compare_pre_post.py` |
| `13a_generate_core_figures_9LOC_29102026.py` | `scripts/05_visualization/plot_comparative_figures.py` |
| `13b_generate_spatial_atlas_10112026_GRID9_ONLY_NO_TITLE.py` | `scripts/05_visualization/plot_spatial_atlas.py` |
| `13c_generate_tables_and_summary.py` | `scripts/05_visualization/generate_summary_tables.py` |

## Preserved implementation

- Quantitative metric equations, movement and proximity thresholds, ROI classification priorities, PRE–POST calculations, category aggregation, analysis file formats, and CSV/JSON output names are retained.
- Existing `outputs/` paths including legacy/date-stamped figure output directories are intentionally retained. Renaming script filenames does **not** require renaming produced figures or manuscript results.
- The ROI annotator generator still embeds its local reference image into generated HTML; such HTML and the original reference images are private and must not be committed.
- Main production files are read from the same relative research output structure. `PROJECT_ROOT` is resolved from each script's location so a local `/mnt/c/school_analytics` path is no longer hard-coded.

## Deliberate changes beyond formatting

1. The public video manifest script replaces hard-coded 59 private Windows video source paths with a local private CSV lookup (`data/private/video_paths.csv`). Sample metadata, the missing PRE slot, source table layout, and selection logic remain defined in the Python source. Mapping CSV is excluded by `.gitignore`.
2. Windows filename stems are extracted with `PureWindowsPath`. The original Windows basename expression on Linux may have produced full paths in `video_id`; this identifier field may differ after regeneration, with no change to numerical measurements.
3. The ROI workspace generator's reference to the HTML annotator was updated to its new public script path.

## Not yet verified

- No end-to-end reprocessing of the 59 restricted CCTV videos was performed in this package build.
- Exact package versions and production `botsort.yaml` content were not supplied.
- The reason for excluding S03 L04 from the nine-location figures must be made explicit in the manuscript, without misrepresenting the 10-location analysis.
- The 3×3 heatmap color scale is independently normalized per panel; color is not directly comparable as absolute occupancy across schools.
- `C6` coverage grids in the atlas and tables use slightly different rasterization logic. Check any manuscript references to their percentage labels.
- Some descriptive indicators have interpretation limitations: rule-based movement thresholds, noncontinuous proximity duration, and candidate safety episode grouping. Document these limitations rather than silently changing equations.
- Live filenames and relative references to restricted inputs are still required if researchers wish to reproduce detection, tracking, and spatial assignment. For public-only reproduction of aggregate tables and figures, a separate reviewed, de-identified input dataset will be needed.

The package is **ready for internal GitHub-style review**, not a claim that the paper is fully reproducible using public files alone.
