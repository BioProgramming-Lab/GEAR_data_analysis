"""Render the three localized FRAP examples in Supplementary Fig. 10 from CZI planes."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Polygon

from .czi_timelapse import Czi


def render_localized_frap(figure_dir: Path) -> Path:
    """Render the three pre-bleach and post-bleach pairs with their figure overlays."""
    figure_dir = Path(figure_dir)
    calibration = figure_dir / "calibration"
    config = json.loads((calibration / "FigS10_display.json").read_text())
    timings_path = calibration / "FigS10_channel_times.csv"
    with timings_path.open(newline="") as f:
        timings = {(row["recording"], int(row["frame"])): row for row in csv.DictReader(f)}
    output = figure_dir / "02_FigS10_plot_output"
    output.mkdir(parents=True, exist_ok=True)

    with mpl.rc_context({"svg.fonttype": "none", "svg.hashsalt": "FigS10",
                         "font.family": "DejaVu Sans", "font.size": 8}):
        fig, axes = plt.subplots(2, 4, figsize=(9, 5.1))
        try:
            fig.subplots_adjust(left=.02, right=.98, bottom=.02, top=.87, wspace=.13, hspace=.25)
            for ax in axes.flat:
                ax.set_axis_off()
            fig.text(.025, .962, "■ mCherry", color="#e62628", va="center")
            fig.text(.115, .962, "■ FtsZ", color="#31a14c", va="center")

            for sample in config["samples"]:
                czi = Czi(figure_dir / "00_FigS10_raw" / sample["file"])
                px_x, px_y = czi.pixel_size_um()
                np.testing.assert_allclose(px_x, px_y)
                row, col = sample["layout_row_col"]
                for t, (x, y) in enumerate(sample["crop_origins_xy_px"]):
                    width = sample["crop_width_px"]
                    channels = []
                    for name, high in zip(["mCher-T2", "EGFP-T3"], sample["display_upper_counts"]):
                        raw = czi.plane(czi.channel_names().index(name), t)
                        field = raw[y:y + width, x:x + width]
                        if field.shape != (width, width):
                            raise ValueError(f"{sample['file']}: crop outside the acquisition")
                        channels.append(np.clip(field.astype(float) / high, 0., 1.))
                    rgb = np.stack([*channels, np.zeros_like(channels[0])], axis=-1)
                    ax = axes[row, col + t]
                    ax.imshow(rgb, origin="upper", extent=(0, 1, 0, 1), interpolation="antialiased")
                    recorded_time = float(timings[sample["recording"], t + 1]["acquisition_time_after_bleach_s"])
                    if (t == 0) != (recorded_time < 0):
                        raise ValueError(f"{sample['file']}: chosen frames do not bracket the bleach")
                    ax.set_title("Pre-bleach" if t == 0 else "Post-bleach (4.8 s)", pad=3)

                    bar_end = .966
                    bar_start = bar_end - 2 / (px_x * width)
                    ax.plot([bar_start, bar_end], [.044, .044], color="white", lw=2, solid_capstyle="butt")
                    if t == 1:
                        ax.text(bar_end, .075, "2 µm", ha="right", va="bottom", color="white")
                    else:
                        # The displayed outline and the recorded acquisition ROI have separate coordinates.
                        corners = np.array(sample["artwork_rectangle_xy"]) / config["reference_tile_width_px"]
                        corners[:, 1] = 1 - corners[:, 1]
                        ax.add_patch(Polygon(corners, fill=False, edgecolor="white", lw=.65,
                                             linestyle=(0, (1.5, 1.6))))
                        lx, ly = sample["label_xy_fraction"]
                        ax.text(lx, ly, "bleached region", color="white", ha="center", fontsize=7)

            target = output / "FigS10.svg"
            fig.savefig(target, dpi=250, metadata={"Date": None})
            fig.savefig(output / "FigS10.png", dpi=200)
        finally:
            plt.close(fig)
    return target
