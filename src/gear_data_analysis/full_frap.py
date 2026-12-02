"""Full-bleach time courses selected for Fig. 4 and Supplementary Fig. 8."""

from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MultipleLocator
from PIL import Image
from scipy import ndimage
from skimage.morphology import disk

from .roi_timecourse_common import create_file_mapping, process_mapped_files


def plot_timecourses(curves, out: Path, *, y_min=0., zero_line=False):
    """Draw measured time courses. Each table provides times, values and optional SEM."""
    with plt.rc_context({"svg.fonttype": "none", "font.family": "sans-serif"}):
        fig, ax = plt.subplots(figsize=(4.3, 3.0), layout="constrained")
        for label, color, table in curves:
            ax.errorbar(table.time_min, table.normalized_intensity, yerr=table.get("sem"),
                        label=label, color=color, marker="o", markersize=3.6,
                        linewidth=1.4, elinewidth=1, capsize=2, clip_on=False)
        if zero_line:
            ax.axhline(0, color=".35", dashes=(2, 2), linewidth=.8, zorder=0)
        ax.set(xlabel="Time (min)", ylabel="Normalized intensity", xlim=(0, 60),
               ylim=(y_min, 1.02), yticks=np.linspace(0, 1, 6))
        ax.xaxis.set_major_locator(MultipleLocator(20))
        ax.xaxis.set_minor_locator(MultipleLocator(5))
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(loc="upper right", frameon=False)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, bbox_inches="tight")
        plt.close(fig)


def _rgb(path):
    with Image.open(path) as image:
        return np.array(image.convert("RGB"))


def _normalize(rows):
    result = pd.DataFrame(rows)
    anchors = result.set_index("Time/min")
    for channel in ("Membrane", "protein"):
        column = f"{channel}_Raw_Intensity"
        pre, post = anchors.loc[0, column], anchors.loc[5, column]
        if not np.isfinite(pre - post) or pre <= post:
            raise ValueError(f"Invalid pre- and post-bleach anchors for {channel}")
        result[f"{channel}_Normalized_Intensity"] = (result[column] - post) / (pre - post)
    return result


def measure_revision(repo, series):
    """Remeasure the two TIFF channels using the saved prebleach mask and tracked shifts."""
    data_dir = Path(repo) / "data/full_frap"
    tracks = pd.read_csv(data_dir / "tracked_frames.csv")
    series_tracks = tracks[tracks.Series.eq(series)]
    if series_tracks.empty or series_tracks.Frame.duplicated().any():
        raise ValueError(f"Missing or duplicate tracked frames for {series}")
    with np.load(data_dir / "roi_masks" / f"{series}.npz") as masks:
        initial_mask = masks["primary"].astype(np.uint8)
    height, width = initial_mask.shape
    rows = []
    for _, track in series_tracks.iterrows():
        translation = np.array([[1, 0, track.ROI_dx_px], [0, 1, track.ROI_dy_px]], np.float32)
        mask = cv2.warpAffine(initial_mask, translation, (width, height),
                              flags=cv2.INTER_NEAREST).astype(bool)
        if mask.sum() != track.ROI_area_px:
            raise ValueError(f"ROI area changed for {series}, frame {track.Frame}")
        membrane = _rgb(data_dir / track.Membrane_file)[..., 0]
        protein = _rgb(data_dir / track.Protein_file)[..., 1]
        rows.append({"Frame": int(track.Frame), "Time/min": track["Time/min"],
                     "Membrane_Raw_Intensity": membrane[mask].mean(),
                     "protein_Raw_Intensity": protein[mask].mean()})
    return _normalize(rows)


def _measure_long_filament(repo):
    """Apply the recorded translations to the initial ROI in the two-filament acquisition."""
    data_dir = repo / "data/full_frap"
    directory = data_dir / "2GEAR-Full-FRAP"
    tracks = pd.read_csv(data_dir / "long_filament_tracks.csv").sort_values("Frame")
    image = _rgb(directory / "2GEAR-Full-FRAP_t01c2.tif")[..., 1]
    # Original acquisition rectangle (x0, y0, x1, y1), with its three-pixel border excluded.
    region = np.zeros(image.shape, bool)
    region[548:985, 655:1085] = True
    labels, count = ndimage.label(region & (image > 0.2 * image[region].max()))
    if count == 0:
        raise ValueError("No prebleach filament inside the recorded long-filament rectangle")
    seed = labels == (1 + np.bincount(labels.ravel())[1:].argmax())
    y, x = np.nonzero(ndimage.binary_dilation(ndimage.binary_fill_holes(seed), structure=disk(3)))
    rows = []
    for _, track in tracks.iterrows():
        if len(x) != track.ROI_area_px:
            raise ValueError("Long-filament mask differs from the recorded area")
        coords = y + int(track.ROI_dy_px), x + int(track.ROI_dx_px)
        prefix = directory / f"2GEAR-Full-FRAP_t{int(track.Frame):02d}"
        rows.append({"Frame": int(track.Frame), "Time/min": track["Time/min"],
                     "Membrane_Raw_Intensity": _rgb(f"{prefix}c1.tif")[..., 0][coords].mean(),
                     "protein_Raw_Intensity": _rgb(f"{prefix}c2.tif")[..., 1][coords].mean()})
    return _normalize(rows)


def _cohort(repo, include_treated):
    records = []
    catalog = pd.read_csv(repo / "Fig4h/00_Fig4h_raw/cohort.csv")
    if not include_treated:
        catalog = catalog[catalog.condition.eq("untreated")]
    for spec in catalog.itertuples(index=False):
        if spec.measurement == "polygon":
            directory = repo / spec.source
            membrane, protein = directory / spec.membrane_dir, directory / spec.protein_dir
            mapping = create_file_mapping(membrane, protein, "protein")
            result = process_mapped_files(mapping, membrane, protein, spec.minutes_per_frame, "protein")
        elif spec.measurement == "translated_mask":
            result = measure_revision(repo, spec.source)
        elif spec.measurement == "long_filament":
            result = _measure_long_filament(repo)
        else:
            raise ValueError(f"Unknown measurement type {spec.measurement}")
        times = np.arange(0, spec.last_time_min + 1, 5)
        result = result[result["Time/min"] <= spec.last_time_min].reset_index(drop=True)
        np.testing.assert_array_equal(result["Time/min"], times, err_msg=spec.panel)
        records.append(result.assign(panel=spec.panel, condition=spec.condition,
                                     time_basis=spec.time_basis))
    return pd.concat(records, ignore_index=True).rename(columns={"Time/min": "time_min"})


def _mean(measurements, count, until):
    values = measurements[measurements.time_min.le(until)]
    by_time = values.groupby("time_min").protein_Normalized_Intensity
    if not by_time.count().eq(count).all() or values.duplicated(["panel", "time_min"]).any():
        raise ValueError(f"Expected {count} distinct replicates per time point")
    return by_time.agg(normalized_intensity="mean", sem="sem", n="count").reset_index()


def generate_full_frap(repo, figure):
    """Remeasure the selected acquisitions and export the final panel curves and their values."""
    repo = Path(repo)
    if figure not in {"Fig4h", "FigS8"}:
        raise ValueError(f"Unknown figure {figure}")
    data = _cohort(repo, include_treated=figure == "Fig4h")
    untreated = data[data.condition.eq("untreated")]
    mean = _mean(untreated, 5, 55)
    output = repo / figure / f"02_{figure}_plot_output"
    output.mkdir(exist_ok=True)
    green, purple, gray = "#19b51a", "#bf00e4", "#6a6a6a"
    tables = []
    if figure == "Fig4h":
        treated = _mean(data[data.condition.eq("puromycin")], 3, 50)
        membrane = untreated[untreated.panel.eq("Fig4g")].rename(
            columns={"Membrane_Normalized_Intensity": "normalized_intensity"}).assign(n=1)
        curves = [("Membrane", purple, membrane), ("MreB", green, mean),
                  ("MreB + puromycin", gray, treated)]
        plot_timecourses(curves, output / "Fig4h.svg")
        for label, _, table in curves:
            tables.append(table.assign(series=label, record="plotted", panel=figure))
        tables.append(data.assign(record="input"))
    else:
        for panel in ["FigS8a", "FigS8b", "FigS8c", "FigS8d"]:
            single = untreated[untreated.panel.eq(panel)].rename(
                columns={"protein_Normalized_Intensity": "normalized_intensity"}).assign(n=1)
            plot_timecourses([("MreB", green, single)], output / f"{panel}.svg",
                             y_min=-.15 if panel == "FigS8c" else -.015,
                             zero_line=panel == "FigS8c")
            tables.append(single.assign(series="MreB", record="individual"))
        plot_timecourses([("MreB (mean, n=5)", green, mean)], output / "FigS8e.svg")
        tables.append(mean.assign(panel="FigS8e", series="MreB", record="mean"))
        tables.append(untreated[untreated.panel.eq("Fig4g")].assign(record="additional_mean_input"))
    result = pd.concat(tables, ignore_index=True, sort=False)
    result.to_csv(output / f"{figure}.csv", index=False)
    return result


def export_representative_frames(repo):
    """Show the measured source pixels in the manuscript's row and time-point order."""
    repo = Path(repo)
    raw = repo / "Fig4g/00_Fig4g_raw"
    frames = pd.read_csv(raw / "display_windows.csv")
    output = repo / "Fig4g/02_Fig4g_plot_output"
    output.mkdir(exist_ok=True)
    fig, axes = plt.subplots(3, 4, figsize=(7, 5.4), layout="constrained")
    conditions = ["Untreated MreB", "Untreated membrane", "Puromycin-treated MreB"]
    for entry in frames.itertuples(index=False):
        row = conditions.index(entry.channel)
        column = [0, 5, 35, 50].index(entry.time_min)
        rgb = _rgb(repo / entry.source_image)
        window = rgb[entry.top:entry.top + entry.size_px, entry.left:entry.left + entry.size_px]
        if window.shape[:2] != (entry.size_px, entry.size_px):
            raise ValueError(f"Display window outside image for {entry.source_image}")
        selected = np.zeros_like(window)
        if entry.channel == "Untreated membrane":
            selected[..., 0] = selected[..., 2] = window[..., 0]
        else:
            selected[..., 1] = window[..., 1]
        ax = axes[row, column]
        ax.imshow(selected, interpolation="antialiased")
        ax.set(xticks=[], yticks=[])
        if column == 0:
            ax.set_ylabel(entry.channel)
        if row == 0:
            ax.set_title("Pre-bleach" if entry.time_min == 0 else f"{entry.time_min} min")
    fig.savefig(output / "Fig4g.png", dpi=150)
    plt.close(fig)
    return frames
