# A zone-aware deep learning (DL) video analysis framework for assessing healthy children’s play-space

## Overview

This repository contains the computational workflow supporting a study of deep learning-assisted post-occupancy evaluation of renovated school play spaces. The study combines person detection, multi-object tracking, functional spatial zoning, and quantitative behavioral analysis to examine changes in children's physical activity (PA)-related use of school environments before and after renovation.

The framework addresses three distinct measurement dimensions: participation, observed duration, and candidate intensity. Participation is represented by camera-visible occupancy and intervention-zone engagement, duration by within-clip dwell and person-time, and candidate intensity by body-height-normalized image-plane movement. The latter is exploratory and does not constitute a validated measure of physiological PA intensity.

| Component | Description |
| --- | --- |
| Study design | Matched pre- and post-renovation (PRE–POST) observations |
| Study sites | Three primary schools in Bangkok, Thailand |
| Manuscript dataset | 53 CCTV recordings from nine locations |
| Matched comparisons | 26 school–location–period pairs |
| Person detection | YOLO11s |
| Multi-object tracking | BoT-SORT and analytical tracklet reconstruction |
| Spatial analysis | Camera-specific regions of interest (ROIs) and functional zones |
| Evaluation | Occupancy, observed dwell, movement, zone engagement, co-use, and safety screening |
| Spatial visualization | Relative observation-density maps |

---

## Research Question

The study addresses the following research question:

> Can DL-based video analysis effectively measure changes in children’s PA-related use of redesigned school play spaces?

The objective is to develop and examine a practical, spatially explicit framework for post-occupancy evaluation and to distinguish measurable camera-derived indicators from outcomes requiring independent behavioral or physiological validation. The contribution is the application of established computer vision methods to play-space evaluation, rather than the development of a new detection or tracking algorithm.

---

## Research Framework

The workflow comprises six stages.

| Stage | Description |
| --- | --- |
| Data preparation | Recording selection, metadata extraction, and video quality checks |
| Functional zoning | Camera-specific analysis, intervention, edge/circulation, other analysis, and exclusion regions |
| Detection and tracking | YOLO11s person detection, BoT-SORT tracking, and conservative tracklet reconstruction |
| Indicator calculation | Occupancy, person-time, dwell duration, normalized movement, zone transitions, proximity, and safety candidates |
| Comparative analysis | Matched PRE–POST differences and location-specific summaries |
| Visualization | Comparative figures, spatial density maps, and summary tables |

---

## Dataset

### Study Sites

| School | Reporting locations |
| --- | --- |
| S01 – Wat Duang Kae School | Dome 1, Dome 2, Walkway |
| S02 – Wat Muang Kae School | Courtyard, Restroom Front, 4th Floor |
| S03 – Wat Suwannaram School | Dome 1, Dome 2, Balcony |

### Observation Design

| Observation period | Sampling window |
| --- | --- |
| Morning | 07:00–08:00 |
| Afternoon (lunch) | 11:30–13:00 |
| Evening (after school) | 16:00–17:00 |

One available recording was selected for each school–location–period–condition combination, where available. Each clip covers only its recorded duration within the designated window; the study does not represent continuous full-day monitoring.

| Dataset characteristic | Production dataset | Manuscript reporting subset |
| --- | ---: | ---: |
| Schools | 3 | 3 |
| Locations | 10 | 9 |
| PRE recordings | 29 | 26 |
| POST recordings | 30 | 27 |
| Total recordings | 59 | 53 |
| Complete matched pairs | 29 | 26 |

S03 L04 Courtyard remains part of the production dataset but is excluded from the manuscript reporting subset. The PRE evening recording at S01 Dome 2 was unavailable; its corresponding POST clip is retained for descriptive reporting but excluded from paired change estimates. The missing recording is not imputed as zero activity.

Across the 26 complete manuscript pairs, the recorded PRE and POST durations were 85.31 and 152.51 min, respectively. Comparisons therefore emphasize occupancy, duration-normalized rates, and proportions with appropriate denominators rather than unadjusted event totals.

---

## Computer Vision Framework

### Person Detection and Multi-object Tracking

YOLO11s detects persons in each recording, and BoT-SORT associates detections within individual clips. The manuscript reports the following configuration.

| Parameter | Value |
| --- | --- |
| Detection model | `yolo11s.pt` |
| Ultralytics version (reported in manuscript) | 8.4.115 |
| Tracker | `botsort.yaml` |
| Input image size | 960 pixels |
| Detection confidence threshold | 0.20 |
| Retained detection class | Person |
| Maximum tracklet-link temporal gap | 1.0 s |
| Maximum normalized endpoint separation | 1.5 |
| Maximum bounding-box size ratio | 2.0 |
| Minimum association score | 0.65 |
| Ambiguity margin | 0.10 |

Compatible raw track fragments are joined into analytical tracks using temporal separation, endpoint distance, size consistency, and movement continuity. Track identifiers are clip-specific and do not represent persistent student identities or counts of unique children.

### Functional Spatial Zoning

The bottom-center point of a detected bounding box is used as an image-plane footpoint. Camera-specific ROIs identify eligible analysis areas and distinguish the intervention zone, adjacent edge or circulation space, and other analysis areas. Exclusion regions are applied where required. Shared or condition-specific ROI definitions account for differences in camera view.

Projected zone areas describe the image plane and are not calibrated physical floor areas.

---

## Evaluation Indicators

| Dimension | Indicator | Interpretation |
| --- | --- | --- |
| Participation | Mean and peak occupancy | Concurrent detected persons in the valid ROI |
| Participation and engagement | Intervention-zone entry rate | Observed entries per recorded minute |
| Observed duration | Person-time | Accumulated valid person observations in person-minutes |
| Observed duration | Median within-clip dwell | Observed track duration in seconds |
| Spatial engagement | Intervention-zone person-time share | Proportion of valid person-time within the intervention zone |
| Candidate intensity | Movement-state composition | Duration-weighted stationary, low, and active image-plane movement shares |
| Movement | Normalized path length | Observed displacement in body lengths (BL) |
| Spatial co-use | Proximity-based indicators | Simultaneous occupation and size-normalized proximity |
| Safety screening | Candidate episode rates | Algorithmic screening events per recorded minute |
| Spatial distribution | Relative observation density | Within-view concentration of valid footpoints |

### Normalized Movement

Movement is estimated from consecutive observations within the same raw track segment. Displacements are normalized by the mean detected bounding-box height, and speed is expressed in body lengths per second (BL/s). Eligible temporal gaps are positive and no greater than 0.50 s, with mean bounding-box height greater than one pixel.

| Movement state | Normalized speed |
| --- | --- |
| Stationary | ≤ 0.10 BL/s |
| Low movement | > 0.10 and ≤ 0.75 BL/s |
| Active movement | > 0.75 BL/s |

Movement-state shares are weighted by classifiable segment duration. These states are operational camera-motion categories, not validated sedentary, light, moderate, or vigorous PA classifications.

### Spatial Density and Safety Screening

Spatial density is estimated on a 64 × 36 image grid, smoothed using a Gaussian kernel with a scale of approximately 1.4 grid cells, and normalized by each map's maximum. Independently normalized maps show relative hotspot locations, not comparable absolute PRE–POST density or persons per square metre.

Safety screening considers crowding, circulation congestion, converging near-contact, and rapid movement. Candidate observations separated by no more than 1.5 s are consolidated into within-clip episodes for the manuscript's safety panel. Episode rates differ from the sampled-frame candidate rates in the initial behavioral outputs. Neither proximity nor candidate episodes establish confirmed social interaction or safety incidents.

---

## PRE–POST Analysis

The primary unit of comparison is a matched school–location–observation period. For each indicator with valid measurements in both conditions:

```text
Paired change = POST value - PRE value
```

Positive, unchanged, and negative changes and their median are reported. Location-level comparisons in Table 1 use means of valid paired differences. Changes in percentage shares are expressed in percentage points (pp). The number of evaluable pairs can vary by indicator.

Overall descriptive figures combine available recordings within each condition using the relevant observational denominators. These figures and the matched-pair results are distinct summaries. Frames and track identifiers are not treated as independent experimental replicates. The design describes observed associations rather than causal renovation effects.

### Main Reported Findings

The following results are reported in the accompanying revised manuscript.

| Indicator | Increased pairs | Evaluable pairs | Median paired change |
| --- | ---: | ---: | ---: |
| Mean occupancy | 22 (84.6%) | 26 | +5.04 persons |
| Peak occupancy | 23 (88.5%) | 26 | +10.50 persons |
| Median within-clip dwell | 18 (78.3%) | 23 | +0.32 s |
| Intervention-zone entry rate | 21 (80.8%) | 26 | +9.41 entries/min |
| Mean normalized path length | 18 (78.3%) | 23 | +0.90 BL/track |
| Intervention-zone person-time share | 10 (58.8%) | 17 | +21.37 pp |
| Active-movement share | 12 (52.2%) | 23 | +0.05 pp |

Increased occupancy and intervention-zone engagement were not consistently accompanied by longer observed dwell or a higher relative share of active movement. The framework can describe camera-visible use and tracked duration, but physiological PA intensity has not been independently validated. The reported outcomes do not establish long-term, causal, or health effects of renovation.

---

## Environment Setup

### Requirements

- Python 3.10 or later, as specified in the research-code package
- Linux or Windows Subsystem for Linux (WSL) for the existing video-path workflow
- Authorized source data and YOLO11s model weights for detection and tracking

From the repository root, create an environment and install the listed dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r environment/requirements.txt
```

| Package | Purpose |
| --- | --- |
| NumPy | Numerical computation |
| Pandas | Data processing and aggregation |
| OpenCV | Video processing and spatial geometry |
| Ultralytics | Person detection and tracking |
| SciPy | Numerical analysis and spatial smoothing |
| Matplotlib | Scientific visualization |
| OpenPyXL | Spreadsheet export |

The dependency list in `environment/requirements.txt` is provisional. Ultralytics 8.4.115 is the version reported in the manuscript; the complete production environment and model-weight provenance have not yet been independently verified. Model weights are not bundled.

---

## Repository Structure

```text
School-Play-Space-Analytics/
|-- data/
|   |-- metadata/
|   |-- tracking_summary/
|   |-- processed/
|   `-- figure_data/
|-- environment/
|   `-- requirements.txt
|-- examples/
|   `-- video_paths.template.csv
|-- scripts/
|   |-- 01_data_processing/
|   |-- 02_detection_tracking/
|   |-- 03_spatial_analysis/
|   |-- 04_behavioral_analysis/
|   `-- 05_visualization/
|-- README.md
`-- .gitignore
```

The current package provides sanitized selected-video metadata and sample-level tracking summaries. The `processed/` and `figure_data/` directories are reserved for the manuscript analysis datasets and privacy-reviewed figure inputs, respectively; these data are not yet included.

---

## Reproducibility Workflow

The project organizes its scripts by research stage. The original analysis scripts retain their production input and output conventions under `data/` and `outputs/`.

### Restricted Full Analysis

The following workflow requires authorized access to the selected CCTV recordings, private video-path mapping, reviewed camera-specific ROI configurations, and supporting camera-reference assets. The sanitized metadata in the repository are for documentation and are not direct substitutes for the private production manifest.

Prepare the private path mapping using `examples/video_paths.template.csv` and save the completed mapping locally as `data/private/video_paths.csv`. The existing manifest workflow converts Windows paths to WSL paths. Other platforms may require local path adaptations.

```bash
# Data preparation
python scripts/01_data_processing/build_video_manifest.py
python scripts/01_data_processing/validate_video_manifest.py

# Spatial annotation and quality checks
# Prepare annotations only when required; retain existing reviewed ROIs.
python scripts/03_spatial_analysis/prepare_roi_annotations.py
# Complete and review annotations before validation.
python scripts/03_spatial_analysis/validate_roi_configs.py

# Detection, tracking, and postprocessing
python scripts/02_detection_tracking/run_person_tracking.py
python scripts/02_detection_tracking/postprocess_tracking.py

# Quantitative and comparative analyses
python scripts/04_behavioral_analysis/calculate_quantitative_metrics.py --require-all
python scripts/04_behavioral_analysis/analyze_behavior_social_safety.py --require-all
python scripts/04_behavioral_analysis/compare_pre_post.py --require-all

# Figures and tables
python scripts/05_visualization/plot_comparative_figures.py --require-all
python scripts/05_visualization/plot_spatial_atlas.py --categories C2 --grid9-only --require-all
python scripts/05_visualization/generate_summary_tables.py --require-all
```

The ROI preparation stage requires the original reference assets and reviewed pilot ROI. Existing locked configurations should be backed up and preserved. Visualization scripts can produce additional outputs beyond the figures selected for the manuscript.

### Manuscript Results

| Manuscript item | Content | Derived inputs required |
| --- | --- | --- |
| Fig. 3 | Functional-zone area composition | Projected zone-area proportions |
| Fig. 4 | Mean and peak occupancy | Occupancy summaries and recorded exposure |
| Fig. 5 | Observed dwell-duration distributions | Privacy-reviewed distribution data |
| Fig. 6 | Movement-state composition | Classifiable duration by movement state |
| Fig. 7 | Normalized path length, intervention entries, safety candidates | Path-length summaries, entry counts, episode counts, and relevant denominators |
| Figs. 8–9 | PRE and POST afternoon spatial density | Aggregated density grids and approved spatial plotting geometry |
| Table 1 | Mean paired changes by location | Valid matched differences for the five reported indicators |

Public-only regeneration of these figures and tables has not yet been implemented and tested. The original scripts are supplied for methodological inspection and authorized reproduction with the required restricted inputs.

---

## Data Availability and Privacy

The CCTV recordings depict schoolchildren and are not distributed in this repository. Identifiable frames, individual bounding boxes and trajectories, private video paths, and original camera-specific ROI configurations are also excluded. Any additional data sharing is subject to applicable privacy requirements and authorization by the research team and relevant institutions.

The current repository supports inspection of the computational methods and selected sample-level metadata and tracking summaries. Full end-to-end reproduction requires restricted research inputs. No claim is made that all manuscript results can currently be regenerated solely from the included public-facing files.

---

## Authors and Affiliations

Peamsook Sanita¹, Panit Pujinda¹, Sakonwan Khaimarn², Muhammad Fauzi³, and Lapyote Prasittisopin³˒⁴*

1. Center of Excellence in Urban Strategies and Healthy Cities, Faculty of Architecture, Chulalongkorn University, Bangkok 10330, Thailand.
2. Healthy Space Forum, Bangkok 10330, Thailand.
3. Department of Materials Science, Faculty of Science, Chulalongkorn University, Bangkok 10330, Thailand.
4. Center of Excellence on Green Tech in Architecture, Chulalongkorn University, Bangkok 10330, Thailand.

Corresponding author: [Lapyote Prasittisopin](mailto:lapyote.p@chula.ac.th).

## Citation

If you use this computational workflow, please cite the accompanying manuscript:

> Sanita, P., Pujinda, P., Khaimarn, S., Fauzi, M., & Prasittisopin, L. *A zone-aware deep learning (DL) video analysis framework for assessing healthy children’s play-space*. Manuscript.

Journal publication details and DOI are not yet provided.

## License

A repository license has not yet been established. Access to the repository does not imply permission for unrestricted reuse of the research code or data. Third-party packages and model weights remain subject to their respective licenses.
