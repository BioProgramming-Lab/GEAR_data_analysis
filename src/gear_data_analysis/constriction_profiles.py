"""Axial membrane and FtsZ fluorescence profiles for the three Fig. 5j frames."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .profile_common import calculate_projection_raw, load_single_image, smooth_data
from .straightener_common import build_named_straightened_images


FRAME_IDS = ("t001", "t054", "t084")
CHANNELS = {"Membrane": ("c1", "c1_membrane", "#B200F4"), "FtsZ": ("c3", "c3_FtsZ", "#00C000")}


def _frame_profile(images, frame):
    raw = {}
    for channel, (tag, folder, _) in CHANNELS.items():
        image = images[f"DIVISION-FIG5_{frame}{tag}_{folder}_straight.tif"]
        raw[channel] = calculate_projection_raw(load_single_image(image)).astype(float)
    n = len(raw["Membrane"])
    table = pd.DataFrame({
        "source_frame": frame,
        "bin_index": np.arange(n),
        "n_bins": n,
        "position_normalized": np.linspace(0, 1, n),
    })
    for channel, values in raw.items():
        total = values.sum()
        if not np.isfinite(total) or total <= 0 or (values < 0).any():
            raise ValueError(f"Invalid fluorescence values for {frame}, {channel}")
        table[f"{channel}_raw"] = values
        table[f"{channel}_fraction_of_total"] = values / total
    return table


def _plot_frame(ax, table):
    bins = table["bin_index"].to_numpy()
    for channel, (_, _, color) in CHANNELS.items():
        values = table[f"{channel}_fraction_of_total"].to_numpy()
        x, y = smooth_data(bins, values, smoothing_factor=300)
        ax.plot(x, y, color=color, linewidth=1.15, label=channel)
    ax.set_xlim(bins[0], bins[-1])
    ax.set_ylim(0, 0.05)
    ax.set_yticks(np.linspace(0, 0.05, 6))
    ax.set_xticks([0, len(bins) // 2, bins[-1]], ["Pole 1", "Equator", "Pole 2"])
    ax.set_ylabel("Normalized intensity")
    ax.spines[["right", "top"]].set_visible(False)


def plot_constriction_profiles(figure_dir: Path) -> pd.DataFrame:
    """Straighten the three annotated crops and normalize each native column by its channel total."""
    output = Path(figure_dir) / "02_Fig5j_plot_output"
    output.mkdir(parents=True, exist_ok=True)
    images = build_named_straightened_images("Fig5j")
    profiles = [_frame_profile(images, frame) for frame in FRAME_IDS]
    result = pd.concat(profiles, ignore_index=True)
    result.to_csv(output / "Fig5j.csv", index=False)
    style = {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 8,
        "svg.fonttype": "none",
        "legend.frameon": False,
        "axes.grid": False,
    }
    with plt.rc_context(style):
        fig, axes = plt.subplots(3, 1, figsize=(3.5, 5.3), layout="constrained")
        for ax, table in zip(axes, profiles):
            _plot_frame(ax, table)
        axes[0].legend(loc="upper right")
        fig.savefig(output / "Fig5j.svg")
        plt.close(fig)
    return result
