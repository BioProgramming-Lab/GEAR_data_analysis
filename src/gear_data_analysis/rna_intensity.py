"""Measure and plot median-normalized RNA fluorescence for Supplementary Fig. 7c."""

import gzip
import hashlib
import json
import re
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage as ndi

from .czi_timelapse import Czi

SETTING_TAGS = ("Voltage", "Offset", "Power", "Intensity", "Transmission", "Attenuation",
                "PixelTime", "Averaging", "PinholeSizeAiry", "ScanSpeed", "DigitalGain",
                "DigitalOffset", "Wavelength")


def _roi_mask(annotation, label, shape):
    """Use the same inclusive LabelMe polygon rasterization as the original measurements."""
    mask = np.zeros(shape, dtype=np.uint8)
    for item in annotation["shapes"]:
        if item["label"] == label:
            points = np.rint(item["points"]).astype(np.int32).reshape(-1, 1, 2)
            cv2.fillPoly(mask, [points], 1)
            cv2.polylines(mask, [points], True, 1)
    return mask.astype(bool)


def _validate_export(counts, display):
    """Verify the CZI/TIFF pairing at every pixel below the ZEN display ceiling."""
    levels = np.unique(display)
    levels = levels[levels < 254].astype(float)
    indices = np.arange(len(levels))
    gain = np.dot(indices, levels) / np.dot(indices, indices)
    if np.any(np.abs(levels - np.rint(gain * indices)) > 1):
        raise ValueError("Unexpected RNA TIFF display scale")
    usable = display < 254
    if not np.array_equal(np.rint(display[usable] / gain), counts[usable]):
        raise ValueError("Unclipped TIFF pixels disagree with the paired CZI")
    return gain


def _measure(raw, config, filament, acquisition):
    filename = config["czi_file"].format(czi=acquisition)
    with gzip.open(raw / f"{filename}.gz", "rb") as source:
        data = source.read()
    image = Czi.from_bytes(data, filename)
    if not np.allclose(image.pixel_size_um(), config["pixel_size_um"], atol=1e-9, rtol=0):
        raise ValueError(f"Unexpected CZI pixel size in {filename}")
    counts = image.plane(image.channel_names().index(config["czi_rna_channel"]), 0)
    export_dir = raw / "exports" / filament
    with Image.open(export_dir / f"{filament}_c1.tif") as tif:
        display = np.asarray(tif)
    with Image.open(export_dir / f"{filament}_c2.tif") as tif:
        membrane = np.asarray(tif).astype(float)
    if display.shape != counts.shape or membrane.shape != counts.shape:
        raise ValueError(f"TIFF dimensions do not match the CZI acquisition for filament {filament}")
    gain = _validate_export(counts, display)
    annotation = json.loads((raw / "roi" / f"{filament}_c2.json").read_text())
    body = _roi_mask(annotation, "filament", counts.shape)
    excluded = _roi_mask(annotation, "excluded_attached", counts.shape)
    whole = body | excluded
    smooth = ndi.gaussian_filter(membrane, config["membrane_smoothing_sigma_px"])
    median = np.median(smooth)
    mad = 1.4826 * np.median(np.abs(smooth - median))
    bright = smooth > median + config["seed_threshold_mad"] * mad
    ring = ndi.binary_dilation(whole, iterations=config["background_outer_px"])
    ring &= ~ndi.binary_dilation(whole, iterations=config["background_inner_px"])
    ring &= ~ndi.binary_dilation(bright, iterations=3)
    if not body.any() or not ring.any():
        raise ValueError(f"Missing measurement or background pixels in filament {filament}")
    mean_signal = float(counts[body].mean())
    background = float(counts[ring].mean())
    # Include per-plane XML alongside the global XML, as in the acquisition audit.
    metadata = data.decode("latin-1")
    settings = {tag: re.findall(rf"<{tag}>([^<]{{1,40}})</{tag}>", metadata) for tag in SETTING_TAGS}
    return {"filament": int(filament), "czi_file": filename, "czi_sha256": hashlib.sha256(data).hexdigest(),
            "czi_settings_sha1": hashlib.sha1(json.dumps(settings, sort_keys=True).encode()).hexdigest(),
            "area_px": body.sum(), "background_pixels": ring.sum(), "rna_integrated_counts": counts[body].sum(),
            "rna_display_gain": gain, "rna_mean_counts_per_px": mean_signal,
            "rna_background_mean": background, "rna_mean_bg_corrected": mean_signal - background}


def plot_distribution(values, bin_width, output):
    """Plot the fixed-width counts and each filament's normalized intensity."""
    right = np.ceil(values.max() / bin_width) * bin_width
    edges = np.linspace(0, right, int(round(right / bin_width)) + 1)
    teal = "#48c299"
    style = {"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
             "font.size": 7, "svg.fonttype": "none", "axes.spines.top": False,
             "axes.spines.right": False, "axes.linewidth": 0.7}
    with plt.rc_context(style):
        fig, ax = plt.subplots(figsize=(62 / 25.4, 38 / 25.4))
        heights, _, _ = ax.hist(values, edges, color=teal, edgecolor="white", linewidth=0.4)
        peak = heights.max()
        ax.plot(values, np.full(len(values), -0.64), "|", ms=4.2, mew=0.65, color=teal)
        median = np.median(values)
        ax.vlines(median, 0, peak * 1.31, linestyle=(0, (2, 2)), color="black", lw=0.75)
        ax.text(median, peak * 1.32, "median = 1", ha="center", va="bottom")
        ax.text(0.02 * right, peak * 1.20, f"n = {len(values)} GEARs", va="bottom")
        ax.set(xlim=(0, right), ylim=(-1, peak * 1.50), yticks=np.arange(0, peak + 1, 2),
               xlabel="Relative RNA signal (fold of median)", ylabel="Number of GEARs")
        ticks = np.arange(0, right + 0.01, 0.5)
        ax.set_xticks(ticks, labels=[f"{v:g}" for v in ticks])
        ax.spines["left"].set_bounds(0, peak)
        ax.tick_params(length=2.5, width=0.6, pad=2)
        fig.tight_layout(pad=0.35)
        fig.savefig(output)
        plt.close(fig)


def run_figs7c(fig_dir: Path):
    fig_dir = Path(fig_dir)
    raw = fig_dir / "00_FigS7c_raw"
    config = json.loads((fig_dir / "calibration" / "FigS7c_measurement.json").read_text())
    table = pd.DataFrame([_measure(raw, config, filament, czi_id)
                          for filament, czi_id in config["czi_for_folder"].items()])
    if table.czi_settings_sha1.nunique() != 1:
        raise ValueError("CZI acquisition settings differ across filaments")
    table["rna_relative_to_median"] = table.rna_mean_bg_corrected / table.rna_mean_bg_corrected.median()
    output = fig_dir / "02_FigS7c_plot_output"
    output.mkdir(parents=True, exist_ok=True)
    plot_distribution(table.rna_relative_to_median.to_numpy(), config["hist_bin_width_relative"],
                      output / "FigS7c.svg")
    table.to_csv(output / "FigS7c.csv", index=False)
    return table
