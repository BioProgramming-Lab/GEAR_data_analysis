"""Individual full-FRAP traces for the two controls in Extended Data Fig. 5."""
from pathlib import Path

import pandas as pd

from .full_frap import measure_revision
from .roi_timecourse_common import create_file_mapping, process_mapped_files


def control_timecourses(root: Path) -> pd.DataFrame:
    """Remeasure both the tracked puromycin series and the annotated purified-protein controls."""
    figure_raw = root / "EDFig5" / "00_EDFig5_raw"
    manifest = pd.read_csv(figure_raw / "series.csv")
    results = []
    for entry in manifest.itertuples(index=False):
        if entry.condition == "Puromycin":
            data = measure_revision(root, entry.recording).rename(columns={
                "protein_Raw_Intensity": "raw_intensity",
                "protein_Normalized_Intensity": "normalized_intensity",
            })
            folder = Path("data/full_frap/revision-fullfrap") / entry.recording
            data["source_image"] = [
                str(folder / f"{entry.recording}_t{frame:02d}c2.tif") for frame in data.Frame
            ]
        else:
            folder = figure_raw / entry.panel
            membrane = folder / "c2_membrane"
            protein = folder / "c1_mBaojin"
            mapping = create_file_mapping(membrane, protein, "mbaojin")
            data = process_mapped_files(
                mapping, membrane, protein, time_per_frame=5,
                secondary_column_key="mbaojin",
                time_from_sorted_order=entry.clock == "ordered_frames",
            )
            data["source_image"] = [
                str((protein / row["secondary_tif"]).relative_to(root)) for row in mapping
            ]
        if list(data["Time/min"]) != list(range(0, entry.last_min + 1, 5)):
            raise ValueError(f"Incomplete time points in {entry.panel}")
        data = data.rename(columns={
            "Time/min": "time_min", "Frame": "frame",
            "mbaojin_Normalized_Intensity": "normalized_intensity",
            "mbaojin_Raw_Intensity": "raw_intensity",
        })
        data["panel"] = entry.panel
        data["recording"] = entry.recording
        data["reporter"] = entry.reporter
        data["condition"] = entry.condition
        last_image_min = 50 if entry.condition == "Puromycin" else 55
        data["shown_in_image_strip"] = data.time_min.isin([0, 5, 15, 25, 35, 45, last_image_min])
        results.append(data[[
            "panel", "recording", "condition", "reporter", "frame", "time_min",
            "raw_intensity", "normalized_intensity", "Membrane_Raw_Intensity",
            "Membrane_Normalized_Intensity", "source_image", "shown_in_image_strip",
        ]])
    return pd.concat(results, ignore_index=True)
