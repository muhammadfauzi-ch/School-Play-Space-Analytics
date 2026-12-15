# Video metadata — public-release candidate

The selected-video CSVs included here are derived from the original study inventory, analysis manifest and video metadata QC. They contain no footage, original CCTV filenames or source paths. Review and obtain project approval before public release. The full 831-video inventory is not included in this starter repository.

## Files

- The internal inventory of 831 listed MP4 files was used to assign public video IDs; the full inventory is omitted here.
- `analysis_video_manifest.csv`: all 60 planned slots, 59 selected videos, 29 matched PRE–POST pairs; the unavailable PRE slot retains a blank video ID. Removed `video_path_windows` and `video_path_wsl`; replaced the original path-derived `video_id` with the corresponding inventory ID. The final ROI mapping is unchanged.
- `video_metadata_qc.csv`: 59 selected clips. Removed `video_path_wsl`; replaced the path-derived `video_id` with the same inventory ID. The original QC ROI columns are preserved as historical QC evidence. Three additional columns suffixed `_final_manifest` show the final manifest assignments. The QC predates or differs from the final ROI mapping: S01 L02 Dome 2 has five selected observations formerly labeled shared, now condition-specific. Across selected clips, 47 ROI strategy strings differ, including 42 shared vs shared_pending_view_qc labels.

`sample_id` is the stable key for selected observations across files. `video_id` is the sanitized inventory identifier retained in the selected metadata. Apply the same public video-ID mapping to subsequent released derivative tables where needed; do not join historical outputs by their original path-derived video ID.

## Audit

- All 59 selected manifest rows matched inventory relative paths one-to-one and QC sample IDs one-to-one.
- Selected frame counts, widths and heights match exactly. FPS differs only by inventory rounding (maximum difference < 0.0005 FPS).
- All 59 QC entries report readable first, middle and last sampled QC frames. This is a sampled readability check, not validation of every frame or detector accuracy.
- Selected clip durations total 15,341.260 seconds (255.688 minutes). PRE: 5,485.474 s; POST: 9,855.786 s. In the 29 matched pairs, POST totals 9,555.966 s versus PRE 5,485.474 s.
- Four clips at S03 L04 Courtyard have approximately 1 FPS; this can limit motion-segment eligibility under the 0.50 s gap default. Verify against actual movement outputs. This location is excluded from the nine-location figure subset, not from the full dataset.
- One inventory filename has a duplicate-like suffix; it was not selected. Content duplication has not been checked.
- Retained original CSV field values were verified unchanged as strings (excluding the deliberate video ID replacement); no rounding, imputation or reclassification of measurement values was performed.

## Reproduction boundary

These are sanitized metadata tables, not direct inputs for raw-video tracking or video-path QC. The original manifest and private video mapping must remain in restricted storage. Public downstream scripts will need to use these safe identifiers and appropriate derived datasets. Original local availability flags describe the historical QC environment, not availability on a reader's computer. Neither trajectories nor footage are included. Site identifiers and observation periods remain for scientific interpretation; release requires approval and privacy review. No video was reopened for this audit.
