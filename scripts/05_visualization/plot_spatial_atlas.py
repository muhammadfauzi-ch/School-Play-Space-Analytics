from __future__ import annotations

"""Generate the per-sample spatial atlas for the school CCTV study.

One figure is saved to one PNG file at publication resolution. No detector or
tracker is rerun. The script reads Script 09-11 outputs and, when available,
extracts only one representative background frame from each selected video.

Spatial products:
C1  observable boundary + zone overlay per ROI configuration
C2  observation-density + clustering-hotspot maps per sample; pooled overall density
C4  observable movement-state map per sample
C5  movement-intensity path-segment map per sample
C6  trajectory + used/underused-area maps per sample
C7  persistent proximity/co-use network map per sample
C8  safety-candidate hotspot map per sample

Guardrails:
- Density is relative camera-observation density, not children/m².
- Overall density pools observed foot-points from Morning/Afternoon/Evening
  within the same school, location, condition and ROI config; not a whole-day survey.
- Overall density is produced only for groups with all three observation windows.
- Movement is an image-plane body-height-normalized proxy, not m/s or MVPA.
- Proximity/co-use does not prove social interaction.
- Safety maps show candidate screening locations, not confirmed incidents.
"""

from pathlib import Path
import argparse
import json
import math
import re

import numpy as np
import pandas as pd
import cv2

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Patch, Polygon as MplPolygon
from matplotlib.lines import Line2D


DEFAULT_PROJECT_ROOT = Path(__file__).resolve().parents[2]
VALID_ZONES = {"intervention", "edge_circulation", "other_analysis"}
PERIOD_DISPLAY = {
    "morning": "Morning",
    "lunch": "Afternoon",
    "after_school": "Evening",
    "afternoon": "Afternoon",
    "evening": "Evening",
}

PRE_COLOR = "#1677FF"
POST_COLOR = "#E63946"
GREEN = "#20A464"
ORANGE = "#F28E2B"
RED = "#E63946"
BLUE = "#1677FF"
DARK_BLUE = "#0B4F8A"
LIGHT_BLUE = "#D6EAF8"
GRAY = "#B9C0C8"
DARK_GRAY = "#4A4A4A"

ZONE_COLORS = {
    "analysis_area": "#1677FF",
    "intervention_zone": GREEN,
    "edge_circulation_zone": ORANGE,
    "exclude_zone": RED,
}
MOVEMENT_COLORS = {
    "stationary": BLUE,
    "low_movement": GREEN,
    "active_movement": RED,
}
CANDIDATE_STYLES = {
    "near_contact_converging": (RED, "^", "Converging near-contact"),
    "circulation_congestion": (ORANGE, "s", "Circulation congestion"),
    "crowding": (BLUE, "o", "Crowding"),
    "rapid_movement": (GREEN, "x", "Rapid movement"),
}
BLUE_CMAP = LinearSegmentedColormap.from_list(
    "journal_light_blue",
    ["#F7FBFF", "#E3F2FD", "#B9DCF5", "#78BCE8", "#2E86C1", "#0B4F8A"],
)

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".m4v", ".mts", ".m2ts"}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

FINAL_REPORT_LOCATIONS = [
    # Panel order follows the manuscript 3-by-3 layout.
    ("S01", "L01_dome_1"),
    ("S01", "L03_walkway"),
    ("S01", "L02_dome_2"),
    ("S02", "L01_courtyard"),
    ("S02", "L03_4th_floor"),
    ("S02", "L02_restroom_front"),
    ("S03", "L01_dome_1"),
    ("S03", "L03_balcony"),
    ("S03", "L02_dome_2"),
]
FINAL_REPORT_LOCATION_SET = set(FINAL_REPORT_LOCATIONS)


def configure_matplotlib() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "axes.labelweight": "bold",
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.5,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
    })


def as_bool(value: object) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"true", "1", "yes", "y"}


def normalize_period(value: object) -> str:
    text = str(value).strip().lower().replace("-", "_").replace(" ", "_")
    if text in {"after", "afterschool", "after_school"}:
        return "after_school"
    if text in {"lunch", "lunch_break"}:
        return "lunch"
    if text in {"morning", "before_class", "before_school"}:
        return "morning"
    return text


def period_display(value: object) -> str:
    raw = normalize_period(value)
    return PERIOD_DISPLAY.get(raw, str(value).replace("_", " ").title())


def normalize_condition(value: object) -> str:
    text = str(value).strip().lower().replace("-", "_").replace(" ", "_")
    return "post" if text.startswith("post") else ("pre" if text.startswith("pre") else text)


def condition_display(value: object) -> str:
    return "Post" if normalize_condition(value) == "post" else "Pre"


def safe_slug(value: object) -> str:
    text = re.sub(r"[^A-Za-z0-9]+", "_", str(value).strip())
    return text.strip("_") or "item"


def location_code(location_id: object) -> str:
    match = re.match(r"(L\d+)", str(location_id), flags=re.I)
    return match.group(1).upper() if match else str(location_id).split("_")[0]


def is_final_report_location(school_id: object, location_id: object) -> bool:
    return (str(school_id), str(location_id)) in FINAL_REPORT_LOCATION_SET


def panel_location_label(school_id: object, location_id: object, location_name: object) -> str:
    return f"{school_id} | {location_code(location_id)} {location_name}"


def sample_title(row: pd.Series) -> str:
    return (
        f"{row['school_id']} | {location_code(row['location_id'])} {row['location_name']} | "
        f"{period_display(row['period'])} | {condition_display(row['condition'])}"
    )


def sample_dir(project_root: Path, row: pd.Series) -> Path:
    return project_root / "outputs" / "05_production_tracking" / str(row["school_id"]) / str(row["location_id"]) / str(row["sample_id"])


def postprocess_dir(project_root: Path, row: pd.Series) -> Path:
    return sample_dir(project_root, row) / "postprocess"


def read_csv_allow_empty(path: Path, columns: list[str] | None = None) -> pd.DataFrame:
    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame(columns=columns or [])


def read_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def find_existing_path(value: object, extensions: set[str] | None = None) -> Path | None:
    if not isinstance(value, str) or not value.strip():
        return None
    candidate = Path(value.strip())
    if not candidate.is_file():
        return None
    if extensions is not None and candidate.suffix.lower() not in extensions:
        return None
    return candidate


def recursively_find_media_path(obj: object, extensions: set[str]) -> Path | None:
    if isinstance(obj, dict):
        for value in obj.values():
            result = recursively_find_media_path(value, extensions)
            if result is not None:
                return result
    elif isinstance(obj, (list, tuple)):
        for value in obj:
            result = recursively_find_media_path(value, extensions)
            if result is not None:
                return result
    elif isinstance(obj, str):
        result = find_existing_path(obj, extensions)
        if result is not None:
            return result
    return None


def resolve_roi_json(project_root: Path, roi_config_id: str) -> Path:
    folder = project_root / "outputs" / "04_roi_configs" / str(roi_config_id)
    if not folder.is_dir():
        raise FileNotFoundError(f"ROI folder missing: {folder}")
    candidates = sorted(folder.glob("*.json"))
    if not candidates:
        raise FileNotFoundError(f"No ROI JSON in {folder}")
    # Prefer files explicitly named final/config over audit/status JSONs.
    scored = sorted(
        candidates,
        key=lambda p: (
            0 if "roi" in p.name.lower() or "config" in p.name.lower() else 1,
            1 if "audit" in p.name.lower() or "status" in p.name.lower() else 0,
            p.name,
        ),
    )
    for candidate in scored:
        try:
            data = read_json(candidate)
            if "zones" in data and str(data.get("schema_version", "")).startswith("2"):
                return candidate
        except Exception:
            continue
    raise RuntimeError(f"No schema-v2 ROI config JSON found in {folder}")


def resolve_background_source(row: pd.Series, project_root: Path, roi_config: dict) -> tuple[Path | None, str]:
    # First preference: selected source video from manifest.
    preferred_video_cols = [
        "analysis_video_path", "selected_video_path", "video_path", "source_video_path",
        "raw_video_path", "file_path", "filepath", "full_path", "video_file_path",
    ]
    for column in preferred_video_cols:
        if column in row.index:
            path = find_existing_path(row[column], VIDEO_EXTENSIONS)
            if path is not None:
                return path, "video"

    # Search any manifest string field for an existing video/image path.
    for value in row.to_dict().values():
        path = find_existing_path(value, VIDEO_EXTENSIONS)
        if path is not None:
            return path, "video"
    preferred_image_cols = [
        "representative_frame_path", "camera_view_qc_frame", "preview_path",
        "reference_image", "reference_frame_path",
    ]
    for column in preferred_image_cols:
        if column in row.index:
            path = find_existing_path(row[column], IMAGE_EXTENSIONS)
            if path is not None:
                return path, "image"

    # Search sample metadata JSONs for a source video path.
    sdir = sample_dir(project_root, row)
    for json_path in [
        sdir / "benchmark.json",
        sdir / "_SUCCESS.json",
        sdir / "postprocess" / "postprocess_summary.json"
    ]:
        if json_path.is_file():
            try:
                path = recursively_find_media_path(read_json(json_path), VIDEO_EXTENSIONS)
                if path is not None:
                    return path, "video"
            except Exception:
                pass

    # Last fallback: ROI reference image.
    reference = find_existing_path(roi_config.get("reference_image"), IMAGE_EXTENSIONS)
    if reference is not None:
        return reference, "image"

    roi_folder = project_root / "outputs" / "04_roi_configs" / str(row["roi_config_id"])
    for pattern in ["*reference*.jpg", "*reference*.png", "*preview*.jpg", "*preview*.png", "*.jpg", "*.png"]:
        matches = sorted(roi_folder.glob(pattern))
        if matches:
            return matches[0], "image"
    return None, "none"


def load_background(path: Path | None, kind: str, frame_fraction: float) -> np.ndarray:
    if path is None:
        return np.full((1080, 1920, 3), 245, dtype=np.uint8)
    if kind == "image":
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise RuntimeError(f"Could not read background image: {path}")
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video for representative frame: {path}")
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    target = max(0, min(frame_count - 1, int(round(frame_count * frame_fraction)))) if frame_count > 0 else 0
    cap.set(cv2.CAP_PROP_POS_FRAMES, target)
    ok, frame = cap.read()
    if not ok:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        ok, frame = cap.read()
    cap.release()
    if not ok or frame is None:
        raise RuntimeError(f"Could not decode representative frame: {path}")
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


def source_dimensions(
    summary: dict,
    analytical: pd.DataFrame,
    fallback_shape: tuple[int, int]
) -> tuple[float, float]:
    width_keys = [
        "source_width_px",
        "source_width",
        "video_width_px",
        "video_width",
        "frame_width_px",
        "frame_width",
        "width"
    ]
    height_keys = [
        "source_height_px",
        "source_height",
        "video_height_px",
        "video_height",
        "frame_height_px",
        "frame_height",
        "height"
    ]
    width = next(
        (float(summary[k]) for k in width_keys if k in summary and math.isfinite(float(summary[k])) and float(summary[k]) > 0),
        np.nan
    )
    height = next(
        (float(summary[k]) for k in height_keys if k in summary and math.isfinite(float(summary[k])) and float(summary[k]) > 0),
        np.nan
    )
    if not np.isfinite(width) and not analytical.empty:
        candidates = [c for c in ["x2", "foot_x"] if c in analytical.columns]
        if candidates:
            width = float(pd.concat([pd.to_numeric(analytical[c], errors="coerce") for c in candidates]).max()) + 1.0
    if not np.isfinite(height) and not analytical.empty:
        candidates = [c for c in ["y2", "foot_y"] if c in analytical.columns]
        if candidates:
            height = float(pd.concat([pd.to_numeric(analytical[c], errors="coerce") for c in candidates]).max()) + 1.0
    if not np.isfinite(width) or width <= 0:
        width = float(fallback_shape[1])
    if not np.isfinite(height) or height <= 0:
        height = float(fallback_shape[0])
    return width, height


def scale_xy(
    x: np.ndarray,
    y: np.ndarray,
    source_w: float,
    source_h: float,
    target_w: int,
    target_h: int
) -> tuple[np.ndarray, np.ndarray]:
    return x.astype(float) * (target_w / source_w), y.astype(float) * (target_h / source_h)


def polygon_points(config: dict, zone_name: str, width: int, height: int) -> list[np.ndarray]:
    output = []
    for polygon in config.get("zones", {}).get(zone_name, {}).get("polygons", []):
        vertices = polygon.get("vertices_normalized", [])
        if len(vertices) < 3:
            continue
        pts = np.array([[x * width, y * height] for x, y in vertices], dtype=float)
        output.append(pts)
    return output


def add_zone_outlines(
    ax: plt.Axes,
    config: dict,
    width: int,
    height: int,
    fill: bool = False,
    include_analysis: bool = True
) -> None:
    zones = ["analysis_area", "intervention_zone", "edge_circulation_zone", "exclude_zone"]
    for zone in zones:
        if zone == "analysis_area" and not include_analysis:
            continue
        for pts in polygon_points(config, zone, width, height):
            patch = MplPolygon(
                pts,
                closed=True,
                fill=fill,
                facecolor=ZONE_COLORS[zone] if fill else "none",
                edgecolor=ZONE_COLORS[zone],
                linewidth=2.0 if zone == "analysis_area" else 1.6,
                alpha=0.17 if fill else 0.95,
                zorder=5,
            )
            ax.add_patch(patch)


def base_spatial_axes(background: np.ndarray, title: str) -> tuple[plt.Figure, plt.Axes]:
    """Create a clean spatial panel.

    Title may contain ``main_title||metadata``. Only the short analytical
    figure name is shown above the axes; school/location/period/condition are
    placed in a compact white box inside the plot.
    """
    height, width = background.shape[:2]
    aspect = width / max(height, 1)
    fig_width = 6.8
    fig_height = max(4.0, fig_width / aspect + 1.0)
    fig, ax = plt.subplots(figsize=(fig_width, fig_height))
    ax.imshow(background, extent=[0, width, height, 0])
    ax.set_xlim(0, width)
    ax.set_ylim(height, 0)
    ax.set_xlabel("Image x-coordinate (px)", fontweight="bold")
    ax.set_ylabel("Image y-coordinate (px)", fontweight="bold")

    if "||" in title:
        main_title, metadata = [part.strip() for part in title.split("||", 1)]
    else:
        main_title, metadata = title.strip(), ""
    ax.set_title(main_title, fontsize=11.5, fontweight="bold", pad=8)
    if metadata:
        ax.text(
            0.015, 0.975, metadata,
            transform=ax.transAxes,
            ha="left", va="top",
            fontsize=7.8, color="black",
            bbox=dict(
                facecolor="white", edgecolor="black", linewidth=0.7,
                boxstyle="round,pad=0.28", alpha=0.96,
            ),
            zorder=20,
        )

    for side in ["top", "right", "bottom", "left"]:
        ax.spines[side].set_visible(True)
        ax.spines[side].set_linewidth(1.0)
        ax.spines[side].set_color("black")
    return fig, ax


def add_method_note(ax: plt.Axes, text: str) -> None:
    return None


def style_spatial_legend(legend) -> None:
    """Make annotations readable on both CCTV and white backgrounds."""
    if legend is None:
        return
    frame = legend.get_frame()
    frame.set_facecolor("white")
    frame.set_edgecolor("black")
    frame.set_linewidth(0.7)
    frame.set_alpha(0.96)


def build_background_variants(background: np.ndarray, config: dict) -> dict[str, np.ndarray]:
    white = np.full_like(background, 255)
    return {"real": background, "white": white}

def save_figure(
    fig: plt.Figure,
    path: Path,
    dpi: int,
    overwrite: bool,
    log: list[dict],
    code: str,
    sample_id: str,
    description: str
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not overwrite:
        plt.close(fig)
        log.append({
            "code": code,
            "sample_id": sample_id,
            "status": "SKIPPED_EXISTS",
            "path": str(path),
            "description": description,
            "error": ""
        })
        return
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    log.append({
        "code": code,
        "sample_id": sample_id,
        "status": "CREATED",
        "path": str(path),
        "description": description,
        "error": ""
    })


def fail(log: list[dict], code: str, sample_id: str, path: Path, description: str, exc: Exception) -> None:
    log.append({
        "code": code,
        "sample_id": sample_id,
        "status": "FAILED",
        "path": str(path),
        "description": description,
        "error": repr(exc)
    })
    print(f"[WARN] {sample_id} | {code}: {exc}")


def valid_points(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty or not {"foot_x", "foot_y"}.issubset(df.columns):
        return pd.DataFrame(columns=df.columns)
    out = df.copy()
    out["foot_x"] = pd.to_numeric(out["foot_x"], errors="coerce")
    out["foot_y"] = pd.to_numeric(out["foot_y"], errors="coerce")
    out = out[np.isfinite(out["foot_x"]) & np.isfinite(out["foot_y"])]
    if "spatial_zone" in out.columns:
        out = out[out["spatial_zone"].astype(str).isin(VALID_ZONES)]
    return out


def density_grid(
    points_xy: np.ndarray,
    width: int,
    height: int,
    bins_x: int = 64,
    bins_y: int = 36
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if points_xy.size == 0:
        return np.zeros((bins_y, bins_x)), np.linspace(0, width, bins_x + 1), np.linspace(0, height, bins_y + 1)
    x_edges = np.linspace(0, width, bins_x + 1)
    y_edges = np.linspace(0, height, bins_y + 1)
    hist, _, _ = np.histogram2d(points_xy[:, 1], points_xy[:, 0], bins=[y_edges, x_edges])
    hist = cv2.GaussianBlur(hist.astype(np.float32), (0, 0), sigmaX=1.4, sigmaY=1.4)
    if hist.max() > 0:
        hist = hist / hist.max()
    return hist, x_edges, y_edges


def movement_endpoint_points(movement_sample: pd.DataFrame, analytical: pd.DataFrame) -> pd.DataFrame:
    if movement_sample.empty or analytical.empty:
        return pd.DataFrame()
    needed = {"analytical_track_id", "frame_index_end", "movement_class", "speed_bl_s"}
    if not needed.issubset(movement_sample.columns):
        return pd.DataFrame()
    analytical_key = analytical[[c for c in [
        "analytical_track_id",
        "raw_track_id",
        "frame_index",
        "foot_x",
        "foot_y",
        "spatial_zone"
    ] if c in analytical.columns]].copy()
    left_on = ["analytical_track_id", "frame_index_end"]
    right_on = ["analytical_track_id", "frame_index"]
    if "raw_track_id" in movement_sample.columns and "raw_track_id" in analytical_key.columns:
        left_on.insert(1, "raw_track_id")
        right_on.insert(1, "raw_track_id")
    merged = movement_sample.merge(analytical_key, left_on=left_on, right_on=right_on, how="left")
    return valid_points(merged)


def movement_line_segments(movement_sample: pd.DataFrame, analytical: pd.DataFrame) -> pd.DataFrame:
    if movement_sample.empty or analytical.empty:
        return pd.DataFrame()
    key_cols = ["analytical_track_id"]
    if "raw_track_id" in movement_sample.columns and "raw_track_id" in analytical.columns:
        key_cols.append("raw_track_id")
    coords = analytical[key_cols + ["frame_index", "foot_x", "foot_y"]].copy()
    start = coords.rename(columns={
        "frame_index": "frame_index_start",
        "foot_x": "x_start",
        "foot_y": "y_start"
    })
    end = coords.rename(columns={"frame_index": "frame_index_end", "foot_x": "x_end", "foot_y": "y_end"})
    merged = movement_sample.merge(start, on=key_cols + ["frame_index_start"], how="left").merge(end, on=key_cols + ["frame_index_end"], how="left")
    numeric = ["x_start", "y_start", "x_end", "y_end", "speed_bl_s"]
    for col in numeric:
        merged[col] = pd.to_numeric(merged[col], errors="coerce")
    return merged[np.isfinite(merged[["x_start", "y_start", "x_end", "y_end"]]).all(axis=1)].copy()


def draw_density_map(
    background: np.ndarray, config: dict, points: pd.DataFrame,
    source_w: float, source_h: float, title: str, path: Path,
    args, log, sample_id: str, grid_override: np.ndarray | None = None,
) -> None:
    """Density plot with title and axis LABELS removed (ticks and colorbar kept).

    grid_override, when supplied, is a pooled *normalized* density grid for
    the combined three windows. Other atlas plot types are not changed.
    """
    height, width = background.shape[:2]
    points = valid_points(points)
    fig, ax = base_spatial_axes(background, title)
    # Only density panels omit individual titles and axis captions.
    ax.set_title("")
    ax.set_xlabel("")
    ax.set_ylabel("")
    add_zone_outlines(ax, config, width, height, fill=False)

    if grid_override is not None:
        grid = np.asarray(grid_override, dtype=float)
        if grid.shape != (args.density_bins_y, args.density_bins_x):
            raise ValueError(f"Pooled density grid has unexpected dimensions: {grid.shape}")
        has_observations = bool(np.isfinite(grid).any() and np.nanmax(grid) > 0)
    elif not points.empty:
        x, y = scale_xy(
            points["foot_x"].to_numpy(),
            points["foot_y"].to_numpy(),
            source_w,
            source_h,
            width,
            height
        )
        grid, _, _ = density_grid(
            np.column_stack([x, y]),
            width,
            height,
            args.density_bins_x,
            args.density_bins_y
        )
        has_observations = True
    else:
        has_observations = False

    if not has_observations:
        ax.text(
            width/2,
            height/2,
            "No valid person observations",
            ha="center",
            va="center",
            fontsize=11,
            fontweight="bold",
            color=DARK_GRAY
        )
    else:
        masked = np.ma.masked_where(grid <= 0.01, grid)
        im = ax.imshow(
            masked,
            extent=[0, width, height, 0],
            cmap=BLUE_CMAP,
            vmin=0,
            vmax=1,
            alpha=0.68,
            interpolation="bilinear",
            zorder=3
        )
        cbar = fig.colorbar(im, ax=ax, fraction=0.032, pad=0.02)
        cbar.set_label("Relative observation density", fontweight="bold")
    add_method_note(ax, "Relative camera-observation density; not children/m².")
    fig.tight_layout()
    save_figure(
        fig,
        path,
        args.dpi,
        args.overwrite,
        log,
        "C2-DENSITY",
        sample_id,
        "Spatial observation density"
    )


def pooled_density_counts(points: pd.DataFrame, source_w: float, source_h: float, args) -> np.ndarray:
    """Unnormalized counts in a 0..1 camera-coordinate grid for pooling.

    Histogram counts, not per-period max-normalized density maps, are summed.
    This avoids treating a quiet window as equally dense as a busy window.
    Each sample is mapped into the same relative ROI-camera coordinate frame.
    """
    points = valid_points(points)
    shape = (args.density_bins_y, args.density_bins_x)
    if points.empty:
        return np.zeros(shape, dtype=np.float64)
    if not np.isfinite(source_w) or not np.isfinite(source_h) or source_w <= 0 or source_h <= 0:
        raise ValueError("Invalid source dimensions for pooled density")
    x = points["foot_x"].to_numpy(dtype=float) / source_w
    y = points["foot_y"].to_numpy(dtype=float) / source_h
    counts, _, _ = np.histogram2d(
        y, x,
        bins=[np.linspace(0, 1, args.density_bins_y + 1),
              np.linspace(0, 1, args.density_bins_x + 1)],
    )
    return counts


def normalize_pooled_density(counts: np.ndarray) -> np.ndarray:
    """Use exactly the original density_grid() Gaussian smoothing/normalization."""
    grid = cv2.GaussianBlur(counts.astype(np.float32), (0, 0), sigmaX=1.4, sigmaY=1.4)
    if grid.max() > 0:
        grid = grid / grid.max()
    return grid


def draw_density_grid9_figure(
    panels_by_location: dict[tuple[str, str], dict],
    period_label: str,
    condition_label: str,
    path: Path,
    args, log: list[dict], figure_id: str,
) -> None:
    """Make ONE 3x3 multi-panel figure with ONE global colorbar and axis labels.

    Every location retains its existing image-plane heatmap, ROI outlines,
    numeric coordinate ticks and location metadata. Only the presentation
    differs from the standalone C2 plots: no repeated subplot colorbars,
    titles, x-axis names, or y-axis names.

    All subplots have independent local 0..1 density normalization as in the
    existing plotting pipeline. The single colorbar describes that shared
    relative *scale*, not absolute cross-location person counts.
    """
    fig, axes = plt.subplots(3, 3, figsize=(17.2, 11.6), facecolor="white")
    # Reserve a dedicated axis for the shared colorbar.
    fig.subplots_adjust(
        left=0.086, right=0.865, bottom=0.105, top=0.915,
        wspace=0.135, hspace=0.21,
    )

    for index, loc_key in enumerate(FINAL_REPORT_LOCATIONS):
        ax = axes.flat[index]
        panel = panels_by_location.get(loc_key)

        if panel is None:
            school, location = loc_key
            ax.text(
                0.5, 0.53, "No sample available", ha="center", va="center",
                fontsize=9.5, color=DARK_GRAY, transform=ax.transAxes,
            )
            ax.text(
                0.015, 0.97, f"{school} | {location_code(location)}",
                transform=ax.transAxes, ha="left", va="top", fontsize=8.0,
                bbox=dict(facecolor="white", edgecolor="black", linewidth=0.6,
                          boxstyle="round,pad=0.25", alpha=0.96),
            )
            ax.set_xticks([])
            ax.set_yticks([])
        else:
            width, height = int(panel["width"]), int(panel["height"])
            # Preserve the same white background and ROI/colormap styling as
            # the existing standalone density panels. Never alter raw counts.
            ax.set_facecolor("white")
            ax.set_xlim(0, width)
            ax.set_ylim(height, 0)
            add_zone_outlines(ax, panel["config"], width, height, fill=False)

            grid = panel.get("grid_override")
            if grid is None:
                points = valid_points(panel["points"])
                if not points.empty:
                    x, y = scale_xy(
                        points["foot_x"].to_numpy(), points["foot_y"].to_numpy(),
                        panel["source_w"], panel["source_h"], width, height,
                    )
                    grid, _, _ = density_grid(
                        np.column_stack([x, y]), width, height,
                        args.density_bins_x, args.density_bins_y,
                    )

            if grid is not None and np.isfinite(grid).any() and np.nanmax(grid) > 0:
                masked = np.ma.masked_where(grid <= 0.01, grid)
                ax.imshow(
                    masked, extent=[0, width, height, 0], cmap=BLUE_CMAP,
                    vmin=0, vmax=1, alpha=0.68,
                    interpolation="bilinear", zorder=3, aspect="auto",
                )
            else:
                ax.text(
                    width / 2, height / 2, "No valid person observations",
                    ha="center", va="center", fontsize=9.2,
                    fontweight="bold", color=DARK_GRAY,
                )

            ax.text(
                0.012, 0.985,
                panel_location_label(
                    panel["school_id"], panel["location_id"], panel["location_name"]
                ),
                transform=ax.transAxes, ha="left", va="top", fontsize=8.0,
                color="black",
                bbox=dict(facecolor="white", edgecolor="black", linewidth=0.6,
                          boxstyle="round,pad=0.23", alpha=0.96),
                zorder=20,
            )
            ax.tick_params(axis="both", labelsize=7.5, pad=2)
            # Retain numeric ticks; use shared axis captions.
            ax.set_aspect("auto")

        ax.set_title("")
        ax.set_xlabel("")
        ax.set_ylabel("")
        for side in ("top", "right", "bottom", "left"):
            ax.spines[side].set_visible(True)
            ax.spines[side].set_linewidth(0.9)
            ax.spines[side].set_color("black")

    # The multi-panel density figure has no global title.
    # Use one pair of axis captions for the entire figure.
    fig.supxlabel("Image x-coordinate (px)", fontsize=16.0, fontweight="bold", y=0.034)
    fig.supylabel("Image y-coordinate (px)", fontsize=16.0, fontweight="bold", x=0.018)

    # One colorbar spans all three rows.
    colorbar_ax = fig.add_axes([0.896, 0.105, 0.018, 0.810])
    scalar = plt.cm.ScalarMappable(norm=Normalize(vmin=0, vmax=1), cmap=BLUE_CMAP)
    scalar.set_array([])
    colorbar = fig.colorbar(scalar, cax=colorbar_ax)
    colorbar.set_ticks(np.linspace(0, 1, 6))
    colorbar.set_label("Relative observation density", fontweight="bold", fontsize=10.5)
    colorbar.ax.tick_params(labelsize=9.0)

    save_figure(
        fig, path, args.dpi, args.overwrite, log,
        "C2-DENSITY-GRID9", figure_id,
        "Nine-panel spatial-use density: one title, one X/Y caption, one colorbar",
    )


def draw_hotspot_map(
    background: np.ndarray,
    config: dict,
    points: pd.DataFrame,
    source_w: float,
    source_h: float,
    title: str,
    path: Path,
    args,
    log,
    sample_id: str
) -> None:
    height, width = background.shape[:2]
    points = valid_points(points)
    fig, ax = base_spatial_axes(background, title)
    add_zone_outlines(ax, config, width, height, fill=False)
    if points.empty:
        ax.text(
            width/2,
            height/2,
            "No valid person observations",
            ha="center",
            va="center",
            fontsize=11,
            fontweight="bold",
            color=DARK_GRAY
        )
    else:
        x, y = scale_xy(
            points["foot_x"].to_numpy(),
            points["foot_y"].to_numpy(),
            source_w,
            source_h,
            width,
            height
        )
        grid, x_edges, y_edges = density_grid(
            np.column_stack([x, y]),
            width,
            height,
            args.density_bins_x,
            args.density_bins_y
        )
        positive = grid[grid > 0]
        threshold = float(np.quantile(positive, args.hotspot_quantile)) if positive.size else 1.0
        masked = np.ma.masked_where(grid <= 0.02, grid)
        im = ax.imshow(
            masked,
            extent=[0, width, height, 0],
            cmap=BLUE_CMAP,
            vmin=0,
            vmax=1,
            alpha=0.50,
            interpolation="bilinear",
            zorder=3
        )
        x_centers = (x_edges[:-1] + x_edges[1:]) / 2
        y_centers = (y_edges[:-1] + y_edges[1:]) / 2
        if positive.size and threshold < grid.max():
            ax.contour(x_centers, y_centers, grid, levels=[threshold], colors=[RED], linewidths=1.8, zorder=6)
        cbar = fig.colorbar(im, ax=ax, fraction=0.032, pad=0.02)
        cbar.set_label("Relative observation density", fontweight="bold")
        style_spatial_legend(ax.legend(
            handles=[Line2D([0], [0], color=RED, linewidth=2, label=f"High-use hotspot contour (≥Q{int(args.hotspot_quantile*100)})")],
            frameon=True,
            facecolor="white",
            edgecolor="black",
            framealpha=0.96,
            loc="upper right"
        ))
    add_method_note(ax, "Hotspots are recurrent high-observation regions, not semantic play-type labels.")
    fig.tight_layout()
    save_figure(
        fig,
        path,
        args.dpi,
        args.overwrite,
        log,
        "C2-HOTSPOT",
        sample_id,
        "Child-use clustering hotspot"
    )


def draw_behavior_map(
    background: np.ndarray,
    config: dict,
    movement_points: pd.DataFrame,
    source_w: float,
    source_h: float,
    title: str,
    path: Path,
    args,
    log,
    sample_id: str
) -> None:
    height, width = background.shape[:2]
    fig, ax = base_spatial_axes(background, title)
    add_zone_outlines(ax, config, width, height, fill=False)
    if movement_points.empty:
        ax.text(
            width/2,
            height/2,
            "No classified movement observations",
            ha="center",
            va="center",
            fontsize=11,
            fontweight="bold",
            color=DARK_GRAY
        )
    else:
        df = movement_points.copy()
        if len(df) > args.max_scatter_points:
            step = max(1, int(math.ceil(len(df) / args.max_scatter_points)))
            df = df.iloc[::step]
        x, y = scale_xy(df["foot_x"].to_numpy(), df["foot_y"].to_numpy(), source_w, source_h, width, height)
        df = df.assign(plot_x=x, plot_y=y)
        for state, color in MOVEMENT_COLORS.items():
            sub = df[df["movement_class"].astype(str) == state]
            if sub.empty:
                continue
            ax.scatter(
                sub["plot_x"],
                sub["plot_y"],
                s=5.5,
                c=color,
                alpha=0.34,
                edgecolors="none",
                zorder=4,
                label=state.replace("_", " ").title()
            )
        style_spatial_legend(ax.legend(
            frameon=True,
            facecolor="white",
            edgecolor="black",
            framealpha=0.96,
            loc="upper right",
            markerscale=2.0
        ))
    add_method_note(ax, "Observable movement states are tracking-derived behavioral-use proxies.")
    fig.tight_layout()
    save_figure(
        fig,
        path,
        args.dpi,
        args.overwrite,
        log,
        "C4-BEHAVIOR",
        sample_id,
        "Observable movement-state map"
    )


def draw_intensity_segments(
    background: np.ndarray,
    config: dict,
    segments: pd.DataFrame,
    source_w: float,
    source_h: float,
    title: str,
    path: Path,
    args,
    log,
    sample_id: str
) -> None:
    height, width = background.shape[:2]
    fig, ax = base_spatial_axes(background, title)
    add_zone_outlines(ax, config, width, height, fill=False)
    if segments.empty:
        ax.text(
            width/2,
            height/2,
            "No movement segments",
            ha="center",
            va="center",
            fontsize=11,
            fontweight="bold",
            color=DARK_GRAY
        )
    else:
        df = segments.copy()
        if len(df) > args.max_segment_lines:
            step = max(1, int(math.ceil(len(df) / args.max_segment_lines)))
            df = df.iloc[::step]
        x1, y1 = scale_xy(df["x_start"].to_numpy(), df["y_start"].to_numpy(), source_w, source_h, width, height)
        x2, y2 = scale_xy(df["x_end"].to_numpy(), df["y_end"].to_numpy(), source_w, source_h, width, height)
        df = df.assign(px1=x1, py1=y1, px2=x2, py2=y2)
        for state, color in MOVEMENT_COLORS.items():
            sub = df[df["movement_class"].astype(str) == state]
            for r in sub.itertuples(index=False):
                ax.plot([r.px1, r.px2], [r.py1, r.py2], color=color, linewidth=0.65, alpha=0.35, zorder=4)
        style_spatial_legend(ax.legend(
            handles=[Line2D([0], [0], color=c, linewidth=2.4, label=s.replace("_", " ").title()) for s, c in MOVEMENT_COLORS.items()],
            frameon=True,
            facecolor="white",
            edgecolor="black",
            framealpha=0.96,
            loc="upper right"
        ))
    add_method_note(ax, "Body-height-normalized image-plane movement proxy; not MVPA and not m/s.")
    fig.tight_layout()
    save_figure(
        fig,
        path,
        args.dpi,
        args.overwrite,
        log,
        "C5-INTENSITY",
        sample_id,
        "Movement intensity path segments"
    )


def draw_trajectory_map(
    background: np.ndarray,
    config: dict,
    analytical: pd.DataFrame,
    source_w: float,
    source_h: float,
    title: str,
    path: Path,
    args,
    log,
    sample_id: str
) -> None:
    height, width = background.shape[:2]
    fig, ax = base_spatial_axes(background, title)
    add_zone_outlines(ax, config, width, height, fill=False)
    tracks = valid_points(analytical)
    if tracks.empty or "analytical_track_id" not in tracks.columns:
        ax.text(
            width/2,
            height/2,
            "No analytical trajectories",
            ha="center",
            va="center",
            fontsize=11,
            fontweight="bold",
            color=DARK_GRAY
        )
    else:
        for _, group in tracks.groupby("analytical_track_id", sort=False):
            if len(group) < 2:
                continue
            group = group.sort_values([c for c in ["timestamp_s", "frame_index"] if c in group.columns])
            x, y = scale_xy(
                group["foot_x"].to_numpy(),
                group["foot_y"].to_numpy(),
                source_w,
                source_h,
                width,
                height
            )
            ax.plot(x, y, color=BLUE, linewidth=0.65, alpha=0.22, zorder=4)
        style_spatial_legend(ax.legend(
            handles=[Line2D([0], [0], color=BLUE, linewidth=2, label="Within-clip analytical trajectories")],
            frameon=True,
            facecolor="white",
            edgecolor="black",
            framealpha=0.96,
            loc="upper right"
        ))
    add_method_note(
        ax,
        "Trajectory IDs are anonymous within-video measurement identities, not global students."
    )
    fig.tight_layout()
    save_figure(fig, path, args.dpi, args.overwrite, log, "C6-TRAJECTORY", sample_id, "Movement trajectory map")


def analysis_mask(config: dict, width: int, height: int) -> np.ndarray:
    mask = np.zeros((height, width), dtype=np.uint8)
    for pts_float in polygon_points(config, "analysis_area", width, height):
        cv2.fillPoly(mask, [np.round(pts_float).astype(np.int32)], 1)
    return mask.astype(bool)


def draw_used_area_map(
    background: np.ndarray,
    config: dict,
    points: pd.DataFrame,
    source_w: float,
    source_h: float,
    title: str,
    path: Path,
    args,
    log,
    sample_id: str
) -> None:
    height, width = background.shape[:2]
    fig, ax = base_spatial_axes(background, title)
    add_zone_outlines(ax, config, width, height, fill=False)
    points = valid_points(points)
    grid_w, grid_h = args.coverage_grid_x, args.coverage_grid_y
    x_edges = np.linspace(0, width, grid_w + 1)
    y_edges = np.linspace(0, height, grid_h + 1)
    counts = np.zeros((grid_h, grid_w), dtype=float)
    if not points.empty:
        x, y = scale_xy(
            points["foot_x"].to_numpy(),
            points["foot_y"].to_numpy(),
            source_w,
            source_h,
            width,
            height
        )
        counts, _, _ = np.histogram2d(y, x, bins=[y_edges, x_edges])
    mask_full = analysis_mask(config, width, height)
    valid_cells = np.zeros((grid_h, grid_w), dtype=bool)
    for iy in range(grid_h):
        for ix in range(grid_w):
            cx = int(min(width - 1, max(0, round((x_edges[ix] + x_edges[ix+1]) / 2))))
            cy = int(min(height - 1, max(0, round((y_edges[iy] + y_edges[iy+1]) / 2))))
            valid_cells[iy, ix] = bool(mask_full[cy, cx])
    used = (counts > 0) & valid_cells
    coverage = 100.0 * used.sum() / valid_cells.sum() if valid_cells.sum() else np.nan
    relative = counts.astype(float)
    if relative.max() > 0:
        relative /= relative.max()
    relative = np.where(valid_cells, relative, np.nan)
    masked = np.ma.masked_invalid(relative)
    im = ax.imshow(
        masked,
        extent=[0, width, height, 0],
        cmap=BLUE_CMAP,
        vmin=0,
        vmax=1,
        alpha=0.62,
        interpolation="nearest",
        zorder=3
    )
    cbar = fig.colorbar(im, ax=ax, fraction=0.032, pad=0.02)
    cbar.set_label("Relative grid utilization", fontweight="bold")
    ax.text(
        0.02,
        0.04,
        f"Observable-area coverage = {coverage:.1f}%" if np.isfinite(coverage) else "Observable-area coverage = N/A",
        transform=ax.transAxes,
        fontsize=8.5,
        fontweight="bold",
        color="black",
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.78, pad=3)
    )
    add_method_note(ax, "Relative observable-area grid coverage; not physical m² without site calibration.")
    fig.tight_layout()
    save_figure(
        fig,
        path,
        args.dpi,
        args.overwrite,
        log,
        "C6-COVERAGE",
        sample_id,
        "Actually used / underused observable area"
    )


def draw_proximity_network(
    background: np.ndarray,
    config: dict,
    analytical: pd.DataFrame,
    edges: pd.DataFrame,
    source_w: float,
    source_h: float,
    title: str,
    path: Path,
    args,
    log,
    sample_id: str
) -> None:
    height, width = background.shape[:2]
    fig, ax = base_spatial_axes(background, title)
    add_zone_outlines(ax, config, width, height, fill=False)
    points = valid_points(analytical)
    if points.empty or edges.empty:
        ax.text(
            width/2,
            height/2,
            "No persistent proximity/co-use network edges",
            ha="center",
            va="center",
            fontsize=10.5,
            fontweight="bold",
            color=DARK_GRAY
        )
    else:
        centroids = points.groupby("analytical_track_id")[["foot_x", "foot_y"]].median()
        centroids["plot_x"], centroids["plot_y"] = scale_xy(
            centroids["foot_x"].to_numpy(),
            centroids["foot_y"].to_numpy(),
            source_w,
            source_h,
            width,
            height
        )
        use_edges = edges.sort_values("proximity_duration_s", ascending=False).head(args.max_network_edges).copy()
        durations = pd.to_numeric(use_edges["proximity_duration_s"], errors="coerce").fillna(0).to_numpy()
        max_duration = max(float(durations.max()) if len(durations) else 0.0, 1e-9)
        used_nodes: set[int] = set()
        for r in use_edges.itertuples(index=False):
            a = int(r.analytical_track_id_a)
            b = int(r.analytical_track_id_b)
            if a not in centroids.index or b not in centroids.index:
                continue
            used_nodes.update([a, b])
            pa = centroids.loc[a]
            pb = centroids.loc[b]
            linewidth = 0.6 + 3.0 * float(r.proximity_duration_s) / max_duration
            ax.plot(
                [pa.plot_x, pb.plot_x],
                [pa.plot_y, pb.plot_y],
                color=BLUE,
                linewidth=linewidth,
                alpha=0.42,
                zorder=4
            )
        if used_nodes:
            node_df = centroids.loc[list(used_nodes)]
            ax.scatter(
                node_df["plot_x"],
                node_df["plot_y"],
                s=20,
                c=GREEN,
                edgecolors="white",
                linewidths=0.45,
                alpha=0.92,
                zorder=5
            )
        style_spatial_legend(ax.legend(
            handles=[Line2D([0], [0], color=BLUE, linewidth=2, label="Persistent proximity/co-use edge"), Line2D([0], [0], marker="o", linestyle="none", markerfacecolor=GREEN, markeredgecolor="white", markersize=7, label="Anonymous analytical track centroid")],
            frameon=True,
            facecolor="white",
            edgecolor="black",
            framealpha=0.96,
            loc="upper right"
        ))
    add_method_note(
        ax,
        f"Top persistent edges shown (max {args.max_network_edges}); proximity does not prove interaction."
    )
    fig.tight_layout()
    save_figure(
        fig,
        path,
        args.dpi,
        args.overwrite,
        log,
        "C7-NETWORK",
        sample_id,
        "Persistent proximity/co-use network"
    )


def safety_candidate_points(candidates: pd.DataFrame, analytical: pd.DataFrame) -> pd.DataFrame:
    if candidates.empty or analytical.empty or not {"frame_index", "analytical_track_id", "foot_x", "foot_y"}.issubset(analytical.columns):
        return pd.DataFrame()
    analytical_frame_groups = {int(k): g for k, g in analytical.groupby("frame_index", sort=False)}
    rows = []
    for r in candidates.itertuples(index=False):
        frame_index = int(r.frame_index)
        frame = analytical_frame_groups.get(frame_index)
        if frame is None or frame.empty:
            continue
        ids = []
        for token in str(getattr(r, "analytical_track_ids", "")).split("|"):
            token = token.strip()
            if token and token.lstrip("-").isdigit():
                ids.append(int(token))
        if ids:
            selected = frame[frame["analytical_track_id"].astype(int).isin(ids)]
        else:
            selected = frame
        selected = valid_points(selected)
        if selected.empty:
            continue
        rows.append({
            "candidate_type": str(r.candidate_type),
            "frame_index": frame_index,
            "timestamp_s": float(r.timestamp_s),
            "foot_x": float(selected["foot_x"].mean()),
            "foot_y": float(selected["foot_y"].mean()),
        })
    return pd.DataFrame(rows)


def draw_safety_hotspot(
    background: np.ndarray,
    config: dict,
    candidate_points: pd.DataFrame,
    source_w: float,
    source_h: float,
    title: str,
    path: Path,
    args,
    log,
    sample_id: str
) -> None:
    height, width = background.shape[:2]
    fig, ax = base_spatial_axes(background, title)
    add_zone_outlines(ax, config, width, height, fill=False)
    if candidate_points.empty:
        ax.text(
            width/2,
            height/2,
            "No safety-related candidate points",
            ha="center",
            va="center",
            fontsize=10.5,
            fontweight="bold",
            color=DARK_GRAY
        )
    else:
        df = candidate_points.copy()
        x, y = scale_xy(df["foot_x"].to_numpy(), df["foot_y"].to_numpy(), source_w, source_h, width, height)
        df = df.assign(plot_x=x, plot_y=y)
        grid, _, _ = density_grid(
            np.column_stack([x, y]),
            width,
            height,
            args.density_bins_x,
            args.density_bins_y
        )
        masked = np.ma.masked_where(grid <= 0.02, grid)
        im = ax.imshow(
            masked,
            extent=[0, width, height, 0],
            cmap=BLUE_CMAP,
            vmin=0,
            vmax=1,
            alpha=0.48,
            interpolation="bilinear",
            zorder=3
        )
        cbar = fig.colorbar(im, ax=ax, fraction=0.032, pad=0.02)
        cbar.set_label("Relative candidate-location density", fontweight="bold")
        if len(df) > args.max_safety_markers:
            step = max(1, int(math.ceil(len(df) / args.max_safety_markers)))
            marker_df = df.iloc[::step]
        else:
            marker_df = df
        handles = []
        for candidate, (color, marker, label) in CANDIDATE_STYLES.items():
            sub = marker_df[marker_df["candidate_type"].astype(str) == candidate]
            if sub.empty:
                continue
            ax.scatter(
                sub["plot_x"],
                sub["plot_y"],
                s=22,
                c=color,
                marker=marker,
                alpha=0.72,
                linewidths=0.7,
                zorder=6
            )
            handles.append(Line2D(
                [0],
                [0],
                marker=marker,
                linestyle="none",
                color=color,
                markersize=6,
                label=label
            ))
        if handles:
            style_spatial_legend(ax.legend(
                handles=handles,
                frameon=True,
                facecolor="white",
                edgecolor="black",
                framealpha=0.96,
                loc="upper right"
            ))
    add_method_note(
        ax,
        "Candidate screening locations only; manual video confirmation is required before incident claims."
    )
    fig.tight_layout()
    save_figure(fig, path, args.dpi, args.overwrite, log, "C8-SAFETY", sample_id, "Safety candidate hotspot")


def draw_c1_boundary_and_zones(
    config: dict,
    background: np.ndarray,
    roi_id: str,
    output_root: Path,
    args,
    log: list[dict]
) -> None:
    height, width = background.shape[:2]
    title_base = f"{config.get('school_id','')} — {config.get('location_id','')} | ROI: {roi_id}"

    path = output_root / "C1_boundary" / f"C1_boundary_{safe_slug(roi_id)}.png"
    try:
        fig, ax = base_spatial_axes(
            background,
            f"Observable Play-Space Boundary||{config.get('school_id','')} | {config.get('location_id','')} | {roi_id}"
        )
        add_zone_outlines(ax, config, width, height, fill=False, include_analysis=True)
        style_spatial_legend(ax.legend(
            handles=[Line2D([0], [0], color=BLUE, linewidth=2.2, label="Analysis-area boundary")],
            frameon=True,
            facecolor="white",
            edgecolor="black",
            framealpha=0.96,
            loc="upper right"
        ))
        add_method_note(ax, "Camera-observable analysis boundary; not a metrically rectified site plan.")
        fig.tight_layout()
        save_figure(
            fig,
            path,
            args.dpi,
            args.overwrite,
            log,
            "C1-BOUNDARY",
            roi_id,
            "Analysis boundary overlay"
        )
    except Exception as exc:
        fail(log, "C1-BOUNDARY", roi_id, path, "Analysis boundary overlay", exc)

    path = output_root / "C1_zones" / f"C1_zones_{safe_slug(roi_id)}.png"
    try:
        fig, ax = base_spatial_axes(
            background,
            f"Play-Space Zone Division||{config.get('school_id','')} | {config.get('location_id','')} | {roi_id}"
        )
        add_zone_outlines(ax, config, width, height, fill=True, include_analysis=True)
        handles = [
            Patch(facecolor=GREEN, alpha=0.45, label="Intervention zone"),
            Patch(facecolor=ORANGE, alpha=0.45, label="Edge / circulation"),
            Patch(facecolor=RED, alpha=0.45, label="Exclude zone"),
            Line2D([0], [0], color=BLUE, linewidth=2, label="Analysis-area boundary"),
        ]
        style_spatial_legend(ax.legend(
            handles=handles,
            frameon=True,
            facecolor="white",
            edgecolor="black",
            framealpha=0.96,
            loc="upper right"
        ))
        add_method_note(ax, "Zone assignment follows ROI priority and foot-point spatial classification.")
        fig.tight_layout()
        save_figure(fig, path, args.dpi, args.overwrite, log, "C1-ZONES", roi_id, "Zone overlay")
    except Exception as exc:
        fail(log, "C1-ZONES", roi_id, path, "Zone overlay", exc)


def run(args: argparse.Namespace) -> None:
    project_root = Path(args.project_root)
    manifest_path = project_root / "data" / "02_metadata" / "analysis_video_manifest.csv"
    movement_path = project_root / "outputs" / "06_quantitative_metrics" / "movement_segments.csv"
    proximity_path = project_root / "outputs" / "07_behavior_social_safety" / "proximity_edges.csv"
    safety_path = project_root / "outputs" / "07_behavior_social_safety" / "safety_candidate_frames.csv"
    output_root = project_root / "outputs" / "09_figures" / "spatial_atlas_10112026_GRID9_ONLY_NO_TITLE"

    for path in [manifest_path, movement_path, proximity_path, safety_path]:
        if not path.is_file():
            raise FileNotFoundError(f"Required input missing:\n{path}")

    manifest = pd.read_csv(manifest_path)
    selected = manifest.copy()
    if "video_available" in selected.columns:
        selected = selected[selected["video_available"].map(as_bool)]
    if "analysis_include" in selected.columns:
        selected = selected[selected["analysis_include"].map(as_bool)]
    if args.school:
        selected = selected[selected["school_id"].astype(str) == args.school]
    if args.sample_id:
        wanted = set(args.sample_id)
        selected = selected[selected["sample_id"].astype(str).isin(wanted)]

    movements = read_csv_allow_empty(movement_path)
    proximity = read_csv_allow_empty(proximity_path)
    safety = read_csv_allow_empty(safety_path)

    categories = {token.strip().upper() for token in args.categories.split(",") if token.strip()}
    allowed = {"C1", "C2", "C4", "C5", "C6", "C7", "C8"}
    unknown = categories - allowed
    if unknown:
        raise ValueError(f"Unknown categories: {sorted(unknown)}. Allowed: {sorted(allowed)}")

    if args.require_all and args.school is None and not args.sample_id and len(selected) != 59:
        raise RuntimeError(f"Expected 59 selected samples, found {len(selected)}.")

    configure_matplotlib()
    output_root.mkdir(parents=True, exist_ok=True)
    log: list[dict] = []
    # Overall C2 density only; never aggregate PRE with POST or different ROI IDs.
    overall_density_groups: dict[tuple[str, str, str, str], dict] = {}
    overall_density_qc: list[dict] = []
    # Nine-location composite figures use a fixed reporting subset.
    density_grid_panels: dict[tuple[str, str], dict[tuple[str, str], dict]] = {}
    overall_density_grid_panels: dict[str, dict[tuple[str, str], dict]] = {}
    density_grid_qc: list[dict] = []

    print("\n" + "=" * 104)
    print("SCRIPT 13B — SPATIAL ATLAS — GRID9 ONE COLORBAR — 10 NOV 2026")
    print("=" * 104)
    print(f"Samples selected   : {len(selected)}")
    print(f"Categories         : {', '.join(sorted(categories))}")
    print("Observation labels : Morning / Afternoon / Evening")
    print(f"PNG DPI            : {args.dpi}")
    print("=" * 104)

    # C1 only once per unique ROI config.
    if "C1" in categories:
        roi_ids = sorted(set(selected["roi_config_id"].dropna().astype(str)))
        for i, roi_id in enumerate(roi_ids, start=1):
            print(f"[C1 {i:02d}/{len(roi_ids):02d}] {roi_id}")
            try:
                config_path = resolve_roi_json(project_root, roi_id)
                config = read_json(config_path)
                ref_path = find_existing_path(config.get("reference_image"), IMAGE_EXTENSIONS)
                if ref_path is None:
                    roi_folder = config_path.parent
                    candidates = sorted(list(roi_folder.glob("*.jpg")) + list(roi_folder.glob("*.png")))
                    ref_path = candidates[0] if candidates else None
                background = load_background(ref_path, "image" if ref_path else "none", args.frame_fraction)
                draw_c1_boundary_and_zones(
                    config,
                    background,
                    roi_id,
                    output_root / "C1_play_space_characteristics",
                    args,
                    log
                )
            except Exception as exc:
                fail(log, "C1", roi_id, output_root / "C1_play_space_characteristics", "C1 ROI overlays", exc)

    # Per-sample atlas.
    total = len(selected)
    for index, (_, row) in enumerate(selected.iterrows(), start=1):
        sample_id = str(row["sample_id"])
        print(f"[{index:02d}/{total:02d}] {sample_id}")
        try:
            config_path = resolve_roi_json(project_root, str(row["roi_config_id"]))
            config = read_json(config_path)
            pdir = postprocess_dir(project_root, row)
            summary_path = pdir / "postprocess_summary.json"
            analytical_path = pdir / "analytical_tracking_roi.csv"
            person_path = pdir / "person_observations_roi.csv"
            if not summary_path.is_file() or not analytical_path.is_file() or not person_path.is_file():
                raise FileNotFoundError(f"Script 09 outputs missing for {sample_id}")
            summary = read_json(summary_path)
            analytical = read_csv_allow_empty(analytical_path)
            person = read_csv_allow_empty(person_path)

            background_source, background_kind = resolve_background_source(row, project_root, config)
            background = load_background(background_source, background_kind, args.frame_fraction)
            background_variants = build_background_variants(background, config)
            source_w, source_h = source_dimensions(summary, analytical, background.shape[:2])
            title = sample_title(row)
            condition = normalize_condition(row["condition"])
            filename_stub = (
                f"{row['school_id']}_{location_code(row['location_id'])}_"
                f"{safe_slug(row['location_name'])}_{period_display(row['period'])}_{condition_display(condition).replace(' ','_')}"
            )

            movement_sample = movements[movements["sample_id"].astype(str) == sample_id].copy() if "sample_id" in movements.columns else pd.DataFrame()
            proximity_sample = proximity[proximity["sample_id"].astype(str) == sample_id].copy() if "sample_id" in proximity.columns else pd.DataFrame()
            safety_sample = safety[safety["sample_id"].astype(str) == sample_id].copy() if "sample_id" in safety.columns else pd.DataFrame()

            if "C2" in categories:
                period_key = normalize_period(row["period"])
                if period_key in {"morning", "lunch", "after_school"}:
                    group_key = (
                        str(row["school_id"]), str(row["location_id"]),
                        condition, str(row["roi_config_id"]),
                    )
                    if group_key not in overall_density_groups:
                        overall_density_groups[group_key] = {
                            "counts": np.zeros((args.density_bins_y, args.density_bins_x), dtype=float),
                            "periods": set(), "sample_ids": [],
                            "point_count": 0,
                            "location_name": str(row["location_name"]),
                            "config": config,
                            "background_source": background_source,
                            "background_kind": background_kind,
                        }
                    group = overall_density_groups[group_key]
                    # Accumulate the original valid observation counts, NOT PNG pixels
                    # and NOT per-window normalized maps.
                    raw_counts = pooled_density_counts(person, source_w, source_h, args)
                    group["counts"] += raw_counts
                    group["point_count"] += int(raw_counts.sum())
                    group["periods"].add(period_key)
                    group["sample_ids"].append(sample_id)

                # Register the balanced 9-location subset for shared 3x3 density grids.
                loc_key = (str(row["school_id"]), str(row["location_id"]))
                if period_key in {"morning", "lunch", "after_school"} and is_final_report_location(*loc_key):
                    grid_key = (period_key, condition)
                    density_grid_panels.setdefault(grid_key, {})[loc_key] = {
                        "school_id": str(row["school_id"]),
                        "location_id": str(row["location_id"]),
                        "location_name": str(row["location_name"]),
                        "config": config,
                        "points": person.copy(),
                        "source_w": float(source_w),
                        "source_h": float(source_h),
                        "width": int(background.shape[1]),
                        "height": int(background.shape[0]),
                    }

                if not args.grid9_only:
                    for bg_tag, bg_img in background_variants.items():
                        suffix = "" if bg_tag == "real" else "_white"
                        path = output_root / "C2_space_use" / "density" / f"C2_density_{filename_stub}{suffix}.png"
                        try:
                            draw_density_map(
                                bg_img,
                                config,
                                person,
                                source_w,
                                source_h,
                                f"Spatial Use Density||{title}",
                                path,
                                args,
                                log,
                                sample_id
                            )
                        except Exception as exc:
                            fail(log, "C2-DENSITY", sample_id, path, "Spatial density", exc)
                        path = output_root / "C2_space_use" / "hotspots" / f"C2_hotspot_{filename_stub}{suffix}.png"
                        try:
                            draw_hotspot_map(
                                bg_img,
                                config,
                                person,
                                source_w,
                                source_h,
                                f"Child-Use Clustering Hotspots||{title}",
                                path,
                                args,
                                log,
                                sample_id
                            )
                        except Exception as exc:
                            fail(log, "C2-HOTSPOT", sample_id, path, "Clustering hotspot", exc)

            movement_points = pd.DataFrame()
            line_segments = pd.DataFrame()
            if ("C4" in categories or "C5" in categories) and not movement_sample.empty:
                movement_points = movement_endpoint_points(movement_sample, analytical)
                line_segments = movement_line_segments(movement_sample, analytical)

            if "C4" in categories:
                for bg_tag, bg_img in background_variants.items():
                    suffix = "" if bg_tag == "real" else "_white"
                    path = output_root / "C4_behavior" / f"C4_behavior_map_{filename_stub}{suffix}.png"
                    try:
                        draw_behavior_map(
                            bg_img,
                            config,
                            movement_points,
                            source_w,
                            source_h,
                            f"Observable Behavioral-Use Map||{title}",
                            path,
                            args,
                            log,
                            sample_id
                        )
                    except Exception as exc:
                        fail(log, "C4-BEHAVIOR", sample_id, path, "Behavior map", exc)

            if "C5" in categories:
                for bg_tag, bg_img in background_variants.items():
                    suffix = "" if bg_tag == "real" else "_white"
                    path = output_root / "C5_activity" / f"C5_movement_intensity_{filename_stub}{suffix}.png"
                    try:
                        draw_intensity_segments(
                            bg_img,
                            config,
                            line_segments,
                            source_w,
                            source_h,
                            f"Movement-Intensity Path Segments||{title}",
                            path,
                            args,
                            log,
                            sample_id
                        )
                    except Exception as exc:
                        fail(log, "C5-INTENSITY", sample_id, path, "Movement intensity map", exc)

            if "C6" in categories:
                for bg_tag, bg_img in background_variants.items():
                    suffix = "" if bg_tag == "real" else "_white"
                    path = output_root / "C6_movement" / "trajectories" / f"C6_trajectory_{filename_stub}{suffix}.png"
                    try:
                        draw_trajectory_map(
                            bg_img,
                            config,
                            analytical,
                            source_w,
                            source_h,
                            f"Observed Movement Trajectories||{title}",
                            path,
                            args,
                            log,
                            sample_id
                        )
                    except Exception as exc:
                        fail(log, "C6-TRAJECTORY", sample_id, path, "Trajectory map", exc)
                    path = output_root / "C6_movement" / "used_area" / f"C6_used_area_{filename_stub}{suffix}.png"
                    try:
                        draw_used_area_map(
                            bg_img,
                            config,
                            person,
                            source_w,
                            source_h,
                            f"Observable-Area Utilization||{title}",
                            path,
                            args,
                            log,
                            sample_id
                        )
                    except Exception as exc:
                        fail(log, "C6-COVERAGE", sample_id, path, "Used area map", exc)

            if "C7" in categories:
                for bg_tag, bg_img in background_variants.items():
                    suffix = "" if bg_tag == "real" else "_white"
                    path = output_root / "C7_social_couse" / f"C7_proximity_network_{filename_stub}{suffix}.png"
                    try:
                        draw_proximity_network(
                            bg_img,
                            config,
                            analytical,
                            proximity_sample,
                            source_w,
                            source_h,
                            f"Persistent Proximity/Co-Use Network||{title}",
                            path,
                            args,
                            log,
                            sample_id
                        )
                    except Exception as exc:
                        fail(log, "C7-NETWORK", sample_id, path, "Proximity network", exc)

            if "C8" in categories:
                candidate_points = safety_candidate_points(safety_sample, analytical)
                for bg_tag, bg_img in background_variants.items():
                    suffix = "" if bg_tag == "real" else "_white"
                    path = output_root / "C8_safety" / f"C8_safety_hotspot_{filename_stub}{suffix}.png"
                    try:
                        draw_safety_hotspot(
                            bg_img,
                            config,
                            candidate_points,
                            source_w,
                            source_h,
                            f"Safety-Related Candidate Hotspots||{title}",
                            path,
                            args,
                            log,
                            sample_id
                        )
                    except Exception as exc:
                        fail(log, "C8-SAFETY", sample_id, path, "Safety candidate hotspot", exc)

        except Exception as exc:
            fail(log, "SAMPLE", sample_id, output_root, "Sample-level atlas initialization", exc)

    # Overall density: pool raw observation counts across the three selected
    # time windows for a matching school/location/condition/ROI configuration.
    # Different ROI/camera views cannot be merged without geometric registration.
    # Only C2 density gets an OVERALL product; other C1–C8 figures are unchanged.
    if "C2" in categories:
        required_periods = {"morning", "lunch", "after_school"}
        for (school, location_id, condition, roi_id), group in sorted(overall_density_groups.items()):
            available = set(group["periods"])
            missing = sorted(required_periods - available)
            overall_id = f"{school}_{location_code(location_id)}_{condition}_{safe_slug(roi_id)}_overall"
            status = "SKIPPED_INCOMPLETE" if missing else "READY"
            overall_density_qc.append({
                "school_id": school, "location_id": location_id,
                "condition": condition, "roi_config_id": roi_id,
                "windows_present": ",".join(sorted(available)),
                "windows_missing": ",".join(missing),
                "n_sample_clips": len(group["sample_ids"]),
                "n_foot_observations_binned": group["point_count"],
                "sample_ids": " | ".join(group["sample_ids"]),
                "status": status,
            })
            if missing:
                print(f"[OVERALL SKIP] {overall_id}: missing {', '.join(missing)}")
                continue

            # Reuse the reference image and ROI for pooled densities.
            try:
                background = load_background(
                    group["background_source"], group["background_kind"], args.frame_fraction,
                )
                background_variants = build_background_variants(background, group["config"])
                grid = normalize_pooled_density(group["counts"])
                # Keep same school/location/condition metadata but omit the word
                # 'Overall' inside the plot to keep panel labels consistent.
                metadata = (
                    f"{school} | {location_code(location_id)} {group['location_name']} | "
                    f"{condition_display(condition)}"
                )
                file_stub = (
                    f"{school}_{location_code(location_id)}_"
                    f"{safe_slug(group['location_name'])}_OVERALL_"
                    f"{condition_display(condition).replace(' ', '_')}"
                )
                loc_key = (str(school), str(location_id))
                if is_final_report_location(*loc_key):
                    overall_density_grid_panels.setdefault(condition, {})[loc_key] = {
                        "school_id": str(school),
                        "location_id": str(location_id),
                        "location_name": str(group["location_name"]),
                        "config": group["config"],
                        "points": pd.DataFrame(),
                        "source_w": float(background.shape[1]),
                        "source_h": float(background.shape[0]),
                        "width": int(background.shape[1]),
                        "height": int(background.shape[0]),
                        "grid_override": grid,
                    }
                for bg_tag, bg_img in background_variants.items():
                    suffix = "" if bg_tag == "real" else "_white"
                    path = (
                        output_root / "C2_space_use" / "density" / "overall"
                        / f"C2_density_{file_stub}{suffix}.png"
                    )
                    try:
                        draw_density_map(
                            bg_img, group["config"], pd.DataFrame(),
                            float(bg_img.shape[1]), float(bg_img.shape[0]),
                            f"Spatial Use Density||{metadata}",
                            path, args, log, overall_id,
                            grid_override=grid,
                        )
                    except Exception as exc:
                        fail(log, "C2-DENSITY-OVERALL", overall_id, path, "Pooled overall density", exc)
            except Exception as exc:
                fail(log, "C2-DENSITY-OVERALL", overall_id, output_root, "Pooled overall density setup", exc)

    # Shared 3x3 density grids for the nine publication locations.
    if "C2" in categories:
        period_sequence = [
            ("morning", "Morning"),
            ("lunch", "Afternoon"),
            ("after_school", "Evening"),
        ]
        for period_key, period_label in period_sequence:
            for condition in ["pre", "post"]:
                panels = density_grid_panels.get((period_key, condition), {})
                present = [key for key in FINAL_REPORT_LOCATIONS if key in panels]
                missing = [
                    f"{school}|{location_code(location_id)}" for school,
                    location_id in FINAL_REPORT_LOCATIONS if (school, location_id) not in panels
                ]
                density_grid_qc.append({
                    "period": period_key,
                    "condition": condition,
                    "present_panels": len(present),
                    "missing_panels": len(missing),
                    "missing_locations": ", ".join(missing),
                    "status": "READY" if present else "SKIPPED_EMPTY",
                })
                if not present:
                    continue
                grid_id = f"GRID9_{period_key}_{condition}"
                path = output_root / "C2_space_use" / "density_grid9" / f"C2_density_grid9_{period_label}_{condition_display(condition)}.png"
                try:
                    draw_density_grid9_figure(
                        panels,
                        period_label,
                        condition_display(condition),
                        path,
                        args,
                        log,
                        grid_id
                    )
                except Exception as exc:
                    fail(log, "C2-DENSITY-GRID9", grid_id, path, "Nine-panel shared density grid", exc)

        for condition in ["pre", "post"]:
            panels = overall_density_grid_panels.get(condition, {})
            present = [key for key in FINAL_REPORT_LOCATIONS if key in panels]
            missing = [
                f"{school}|{location_code(location_id)}" for school,
                location_id in FINAL_REPORT_LOCATIONS if (school, location_id) not in panels
            ]
            density_grid_qc.append({
                "period": "overall",
                "condition": condition,
                "present_panels": len(present),
                "missing_panels": len(missing),
                "missing_locations": ", ".join(missing),
                "status": "READY" if present else "SKIPPED_EMPTY",
            })
            if not present:
                continue
            grid_id = f"GRID9_overall_{condition}"
            path = output_root / "C2_space_use" / "density_grid9" / "overall" / f"C2_density_grid9_Overall_{condition_display(condition)}.png"
            try:
                draw_density_grid9_figure(
                    panels,
                    "Overall",
                    condition_display(condition),
                    path,
                    args,
                    log,
                    grid_id
                )
            except Exception as exc:
                fail(log, "C2-DENSITY-GRID9", grid_id, path, "Nine-panel shared density grid (overall)", exc)

    pd.DataFrame(overall_density_qc, columns=[
        "school_id", "location_id", "condition", "roi_config_id",
        "windows_present", "windows_missing", "n_sample_clips",
        "n_foot_observations_binned", "sample_ids", "status",
    ]).to_csv(output_root / "overall_density_qc_10112026.csv", index=False, encoding="utf-8-sig")

    pd.DataFrame(density_grid_qc, columns=[
        "period", "condition", "present_panels", "missing_panels", "missing_locations", "status",
    ]).to_csv(output_root / "density_grid9_qc_10112026.csv", index=False, encoding="utf-8-sig")

    log_df = pd.DataFrame(log)
    log_path = output_root / "spatial_atlas_generation_log.csv"
    log_df.to_csv(log_path, index=False, encoding="utf-8-sig")
    failed = int((log_df["status"] == "FAILED").sum()) if not log_df.empty else 0
    summary = {
        "status": "PASS" if failed == 0 else "PASS_WITH_WARNINGS",
        "png_dpi": args.dpi,
        "one_figure_per_png": True,
        "samples_requested": int(len(selected)),
        "categories": sorted(categories),
        "figures_created": int((log_df["status"] == "CREATED").sum()) if not log_df.empty else 0,
        "figures_skipped_existing": int((log_df["status"] == "SKIPPED_EXISTS").sum()) if not log_df.empty else 0,
        "figures_failed": failed,
        "observation_labels": ["Morning", "Afternoon", "Evening", "Overall density (pooled three windows)"],
        "overall_density_groups_ready": sum(r["status"] == "READY" for r in overall_density_qc),
        "overall_density_groups_skipped_incomplete": sum(r["status"] == "SKIPPED_INCOMPLETE" for r in overall_density_qc),
        "density_grid9_figures_ready": sum(r["status"] == "READY" for r in density_grid_qc),
        "method_notes": {
            "density": "Relative image-plane observation density, not children/m². Overall density pools raw camera-normalized observation counts for three windows within the same ROI/condition (not a continuous-day measurement).",
            "movement": "Body-height-normalized camera movement proxy, not objective MVPA or m/s.",
            "social": "Persistent anonymous proximity/co-use network; not proof of social interaction.",
            "safety": "Candidate screening hotspots; manual video confirmation required for incident claims.",
            "asset_map": "Play-supportive asset maps are not generated automatically because no verified asset inventory was supplied.",
        },
    }
    with (output_root / "spatial_atlas_generation_summary.json").open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)

    print("\n" + "=" * 104)
    print("SCRIPT 13B — 10 NOV 2026 COMPLETE")
    print("=" * 104)
    print(f"Figures created : {summary['figures_created']}")
    print(f"Skipped existing: {summary['figures_skipped_existing']}")
    print(f"Failed          : {summary['figures_failed']}")
    print(f"Output root     : {output_root}")
    print(f"Overall density : {sum(r['status'] == 'READY' for r in overall_density_qc)} groups generated (2 PNGs/group)")
    print(f"Overall skipped : {sum(r['status'] == 'SKIPPED_INCOMPLETE' for r in overall_density_qc)} groups (missing window)")
    print(f"Grid-9 figures  : {sum(r['status'] == 'READY' for r in density_grid_qc)} figure(s) created")
    print(f"Generation log  : {log_path}")
    print("=" * 104)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate the one-PNG-per-figure spatial atlas for Categories 1-8.")
    parser.add_argument("--project-root", default=str(DEFAULT_PROJECT_ROOT))
    parser.add_argument("--categories", default="C1,C2,C4,C5,C6,C7,C8")
    parser.add_argument("--school", choices=["S01", "S02", "S03"], default=None)
    parser.add_argument(
        "--sample-id",
        action="append",
        default=None,
        help="Optional sample_id filter; repeat the flag for multiple samples."
    )
    parser.add_argument("--dpi", type=int, default=600)
    parser.add_argument("--frame-fraction", type=float, default=0.30)
    parser.add_argument("--density-bins-x", type=int, default=64)
    parser.add_argument("--density-bins-y", type=int, default=36)
    parser.add_argument("--hotspot-quantile", type=float, default=0.90)
    parser.add_argument("--coverage-grid-x", type=int, default=32)
    parser.add_argument("--coverage-grid-y", type=int, default=18)
    parser.add_argument("--max-scatter-points", type=int, default=12000)
    parser.add_argument("--max-segment-lines", type=int, default=7000)
    parser.add_argument("--max-network-edges", type=int, default=80)
    parser.add_argument("--max-safety-markers", type=int, default=400)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--require-all", action="store_true")
    parser.add_argument(
        "--grid9-only",
        action="store_true",
        help="Generate only the shared 9-panel density grid products (skip standalone C2 PNGs)."
    )
    args = parser.parse_args()
    if args.dpi < 300:
        raise ValueError("DPI below 300 is not allowed for the publication figure pipeline.")
    if not 0 <= args.frame_fraction <= 1:
        raise ValueError("frame-fraction must be in [0,1].")
    if not 0.5 <= args.hotspot_quantile < 1.0:
        raise ValueError("hotspot-quantile must be in [0.5,1).")
    run(args)


if __name__ == "__main__":
    main()
