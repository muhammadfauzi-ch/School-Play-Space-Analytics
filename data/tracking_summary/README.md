# Production tracking summaries

These four CSV files are candidates for public release, subject to research ethics and data-sharing approval. They contain one row per selected video (59), not individual trajectories. Source files remain unchanged.

| Release file | Original source |
| --- | --- |
| tracking_status.csv | production_tracking_status.csv |
| postprocess_status.csv | production_postprocess_status.csv |
| tracking_benchmark.csv | tracking_benchmark_all.csv |
| postprocess_summary.csv | postprocess_summary_all.csv |

## Transformations
- Removed `video_path`, `output_dir`, and `roi_json` where present. Replaced original `video_id` with the existing VID identifier from the sanitized analysis manifest using `sample_id`.
- Expanded the PowerShell-exported `zone_observation_counts` into five count fields and `method_notes` into eight fields. All 59 rows matched the expected serialization pattern. Original JSON trees were not re-read for every sample.
- All other retained source fields preserved as CSV strings, including numeric precision and missing values. No imputation or recomputation of existing metrics.
- Verified all four sample ID sets, uniqueness, and matching school/location/period/condition/ROI/pair fields where present against the sanitized manifest. Verified zone counts sum to total detections in each sample.

## Audit findings
- 59 completed tracking samples and 59 completed postprocessing samples. 257,985 processed frames; 1,969,863 detection observations; 1,957,583 tracked observations. 23,728 raw IDs, 4,451 accepted links, 19,277 analytical IDs. These are within-clip track identities, not unique individuals.
- 15 samples have zero valid-area detections, including four with no detections anywhere. Ten of the 15 are in the nine-location figure subset. Zero valid observations do not establish absence of people or detector accuracy.
- Nine S02 PRE clips required normalized ROI scaling; aspect ratio difference 2.2222222222222245%. Verify geometric suitability and discuss camera-view limitations.
- All benchmark and postprocess ROI IDs match the final manifest.
- Detection settings and stitching thresholds are recorded consistently across all samples; Ultralytics version and exact tracker YAML contents are not available from these summaries.

These files document processing and QC; they are insufficient to regenerate individual-level metrics or all manuscript figures by themselves. Do not publish original filenames, raw video, camera frames, or detailed trajectories.
