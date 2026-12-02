"""Rebuild the Extended Data Fig. 7 calibration and MinC source tables from the ten recordings."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from xml.etree import ElementTree

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage as ndi

from .czi_timelapse import Czi
from .kymograph_common import align_projections_to_center
from .oscillation_period_common import (
    _read_filament_annotation,
    calculate_center_of_mass_trace,
    calculate_fft,
)
from .straightener_common import extract_skeleton_and_longest_path, straighten_polygon_region

CHANNEL = "mCher-T2"
LASER_REFERENCE_PCT = 4.0
RENAMED = ("oscillation-9.czi and oscillation-10.czi arrived with each other's names; renamed on 2026-11-10 "
           "after matching (membrane NCC 0.996 / 0.989 at scale 1 against the oscillation-9 / -10 exports)")


def ladder_match_fraction(rgb: np.ndarray, counts: np.ndarray) -> float:
    """Fraction of unclipped export red pixels (outside white overlays) equal to round(g * count + b)."""
    red = rgb[..., 0]
    white = (rgb[..., 0] == rgb[..., 1]) & (rgb[..., 1] == rgb[..., 2]) & (rgb[..., 0] > 0)
    use = ~ndi.binary_dilation(white, iterations=2) & (red > 0) & (red < 254)
    g, b = np.polyfit(counts[use], red[use], 1)
    exact = np.abs(red[use] - np.rint(g * counts[use] + b)) <= 1
    return float(exact.mean())


def frame_files(directory: Path, channel: str, suffix: str) -> dict[int, Path]:
    pattern = re.compile(rf"_t0*(\d+){channel}\.{suffix}$")
    frames = {}
    for path in directory.iterdir():
        match = pattern.search(path.name)
        if match:
            frame = int(match.group(1))
            if frame in frames:
                raise ValueError(f"Duplicate frame {frame} in {directory}")
            frames[frame] = path
    return frames


def laser_561_pct(czi: Czi) -> float:
    xml = ElementTree.fromstring(czi.xml)
    transmissions = xml.findall(f".//Channel[@Name='{CHANNEL}']//Transmission")
    if len(transmissions) != 1 or transmissions[0].text is None:
        raise ValueError(f"Expected one laser transmission value for {CHANNEL}")
    return round(float(transmissions[0].text) * 100, 6)


def measure_frames(
    sample_dir: Path, czi: Czi, channel: int, crop_xy: tuple[int, int], n_frames: int
) -> tuple[np.ndarray, np.ndarray, float]:
    """Measure the FFT display trace and the calibrated-signal projections on the same outline."""
    c1_annotations = frame_files(sample_dir / "c1_membrane", "c1", "json")
    c2_exports = frame_files(sample_dir / "c2_MinC", "c2", "tif")
    export_columns = []
    count_columns = []
    match_fractions = []
    ox, oy = crop_xy
    for frame in range(1, n_frames + 1):
        annotation, shape = _read_filament_annotation(c1_annotations[frame])
        height, width = annotation["imageHeight"], annotation["imageWidth"]
        with Image.open(c2_exports[frame]) as image:
            if image.size != (width, height):
                raise ValueError(f"{sample_dir.name} frame {frame}: export and annotation dimensions differ")
            rgb = np.asarray(image.convert("RGB"))
        counts = czi.plane(channel, frame - 1)[oy:oy + height, ox:ox + width]
        if counts.shape != (height, width):
            raise ValueError(f"{sample_dir.name} frame {frame}: CZI crop exceeds the image")
        if frame in (1, n_frames):
            match_fractions.append(ladder_match_fraction(rgb.astype(int), counts.astype(int)))

        mask = np.zeros((height, width), np.uint8)
        cv2.fillPoly(mask, [np.asarray(shape["points"], dtype=np.int32)], 255)
        path = extract_skeleton_and_longest_path(mask, "right")
        straight_rgb = straighten_polygon_region(rgb, mask, path)
        export_columns.append(cv2.cvtColor(straight_rgb, cv2.COLOR_RGB2GRAY).sum(axis=0))
        straight_counts = straighten_polygon_region(counts.astype(np.float32), mask, path)
        count_columns.append(straight_counts.sum(axis=0).astype(float))

    if min(match_fractions) < 0.999:
        raise ValueError(f"{sample_dir.name}: the CZI counts do not match the MinC displays")
    export_matrix = np.asarray(align_projections_to_center(export_columns)).T
    count_matrix = np.asarray(align_projections_to_center(count_columns)).T
    return export_matrix, count_matrix, min(match_fractions)


def rebuild_oscillation_sources(figure_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Rebuild the calibration and individual-frame integrated MinC intensities for panels i and j."""
    raw_dir = figure_dir / "00_EDFig7_raw"
    cal_dir = figure_dir / "calibration"
    source = pd.read_csv(raw_dir / "EDFig7i_length_period_source.csv").set_index("sample_id")
    recordings = pd.read_csv(cal_dir / "EDFig7_recordings.csv")
    rows = []
    frame_tables = []
    for recording in recordings.itertuples():
        sample_id = recording.sample_id
        czi_name = recording.czi_file
        ox, oy = recording.crop_x_px, recording.crop_y_px
        prev = source.loc[sample_id]
        group = prev["source_group"]
        n = int(prev["fft_frame_count"])
        czi_path = raw_dir / "czi" / czi_name
        czi = Czi(czi_path)
        channel = czi.channel_names().index(CHANNEL)
        if czi.n_timepoints < n:
            raise ValueError(f"{sample_id}: czi has {czi.n_timepoints} frames, {n} analysed")
        export_matrix, count_matrix, match_fraction = measure_frames(
            raw_dir / sample_id, czi, channel, (ox, oy), n
        )
        stamps = czi.timestamps_s()[:czi.n_timepoints]
        intervals = np.diff(stamps[:n])
        dt = float((stamps[n - 1] - stamps[0]) / (n - 1))
        px = czi.pixel_size_um()[0]
        scale_file = cal_dir / "scale_ref" / f"ref-{int(sample_id[-2:])}.json"
        scale_shape, = json.loads(scale_file.read_text())["shapes"]
        bar_width = np.ptp(np.asarray(scale_shape["points"], dtype=float)[:, 0])
        px_previous = 2.0 / bar_width

        trace = calculate_center_of_mass_trace(export_matrix / export_matrix.max())
        dt_previous = float(prev["frame_interval_s"])
        old_fft = calculate_fft(np.arange(n) * dt_previous, trace)
        if not np.isclose(old_fft["peak_period_s"], prev["oscillation_period_s"], rtol=1e-9):
            raise ValueError(f"{sample_id}: FFT does not reproduce the published period")
        new_fft = calculate_fft(np.arange(n) * dt, trace)
        odd = np.flatnonzero(np.abs(intervals - np.median(intervals)) > 0.15 * np.median(intervals))
        rows.append({
            "sample_id": sample_id, "source_group": group, "czi_file": czi_name,
            "czi_sha256": hashlib.sha256(czi.data).hexdigest(),
            "czi_acquired_utc": czi.tag("AcquisitionDateAndTime"), "czi_frame_count": czi.n_timepoints,
            "analysis_frame_count": n, "czi_frames_used": f"0-{n - 1}", "export_crop_xy_in_czi": f"{ox},{oy}",
            "export_ladder_fraction_exact_min": match_fraction,
            "czi_pixel_size_um": px, "previous_um_per_px_scale_bar_line": px_previous,
            "previous_scale_bar_line_px": bar_width, "length_scale_factor": px / px_previous,
            "previous_gear_length_um": float(prev["gear_length_um"]),
            "gear_length_um": float(prev["gear_length_um"]) * px / px_previous,
            "previous_frame_interval_s": dt_previous, "czi_frame_interval_s": dt,
            "czi_interval_min_s": float(intervals.min()), "czi_interval_max_s": float(intervals.max()),
            "czi_off_schedule_intervals": ";".join(f"{i + 1}->{i + 2}:{intervals[i]:.2f}s" for i in odd),
            "previous_oscillation_period_s": float(prev["oscillation_period_s"]),
            "oscillation_period_s": new_fft["peak_period_s"],
            "fft_peak_bin_index_previous": int(old_fft["peak_index"]), "fft_peak_bin_index": int(new_fft["peak_index"]),
            "fft_peak_frequency_hz": new_fft["peak_frequency_hz"],
            "note": RENAMED if czi_name.startswith("oscillation-") else "",
        })

        # Match the 12-significant-figure pixel size and interval in the exported calibration.
        table_px = float(f"{px:.12g}")
        table_dt = float(f"{dt:.12g}")
        laser_pct = laser_561_pct(czi)
        density = count_matrix * table_px * (LASER_REFERENCE_PCT / laser_pct)
        frame_tables.append(pd.DataFrame({
            "oscillation": group,
            "frame": np.arange(1, n + 1),
            "time_s": np.arange(n) * table_dt,
            "laser_561_pct": laser_pct,
            "minc_total_laser_matched_counts_um2": [
                density[:, index].sum() * table_px for index in range(n)
            ],
        }))

    calibration = pd.DataFrame(rows)
    frames = pd.concat(frame_tables, ignore_index=True)
    output_dir = raw_dir / "minc_kymograph"
    output_dir.mkdir(exist_ok=True)
    calibration.to_csv(cal_dir / "EDFig7_czi_calibration.csv", index=False, float_format="%.12g")
    frames.to_csv(output_dir / "minc_kymograph_per_frame.csv", index=False)
    return calibration, frames
