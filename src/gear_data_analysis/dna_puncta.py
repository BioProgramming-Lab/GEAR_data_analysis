"""Fig. 4c. Filament lengths grouped by the number of DNA puncta."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .skeleton_length_common import analyze_grouped_lengths_from_raw, write_csv_rows


GROUPS = (("0-c2", "0"), ("1-c2", "1"), ("more1-c2", "≥2"))


def _swarm(ax, values, center):
    """Pack points vertically in display coordinates, preserving measured lengths."""
    fig = ax.figure
    fig.canvas.draw()
    separation = 4.0 * fig.dpi / 72 * 1.06
    grid = np.linspace(0, 0.14, 181)[1:]
    grid[1::2] *= -1
    candidates = np.r_[0, np.column_stack((grid, -grid)).ravel()]
    placed = []
    offsets = np.zeros(len(values))
    for rank, i in enumerate(np.argsort(values, kind="stable")):
        trial = candidates * (-1 if rank % 2 else 1)
        positions = ax.transData.transform(
            np.column_stack((np.full(len(trial), values[i]), center + trial))
        )
        if placed:
            distances = np.linalg.norm(positions[:, None] - np.array(placed), axis=2).min(axis=1)
            fits = np.flatnonzero(distances >= separation)
            choice = fits[0] if len(fits) else distances.argmax()
        else:
            choice = 0
        placed.append(positions[choice])
        offsets[i] = trial[choice]
    return center + offsets - np.clip(offsets.mean(), -0.015, 0.015)


def plot_lengths(table, output):
    """Render the horizontal box and swarm displayed on revision 1, p. 36."""
    style = {"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
             "font.size": 7.5, "axes.labelsize": 8, "svg.fonttype": "none",
             "axes.spines.top": False, "axes.spines.right": False}
    with plt.rc_context(style):
        fig, ax = plt.subplots(figsize=(84 / 25.4, 52 / 25.4))
        fig.subplots_adjust(left=0.175, right=0.965, bottom=0.22, top=0.93)
        ax.set(xlim=(0, 10.9), ylim=(-0.55, 2.55), xlabel="Filament length (µm)",
               ylabel="Number of DNA puncta", xticks=np.arange(0, 11, 2))
        ax.set_yticks(range(len(GROUPS)), labels=[label for _, label in GROUPS])
        ax.spines["bottom"].set_bounds(0, 10)
        for pos, (folder, _) in enumerate(GROUPS):
            lengths = table.loc[table["group"] == folder, "longest_skeleton_length_um"].to_numpy()
            low, q1, median, q3, high = np.percentile(lengths, [0, 25, 50, 75, 100])
            ax.hlines(pos, low, high, color="#222222", lw=0.85, zorder=1)
            ax.vlines([low, high], pos - 0.14, pos + 0.14, color="#222222", lw=0.85)
            ax.add_patch(plt.Rectangle((q1, pos - 0.26), q3 - q1, 0.52,
                                       fc=("#a8a9ab", "#a8a9ab", "#bcbdbf")[pos],
                                       ec="#222222", lw=0.85, zorder=2))
            ax.vlines(median, pos - 0.26, pos + 0.26, color="#244a3b", lw=1.75, zorder=3)
            ax.scatter(lengths, _swarm(ax, lengths, pos), s=17, color="#222222",
                       edgecolor="white", linewidth=0.45, zorder=4)
            ax.text(10.75, pos, f"n = {len(lengths)}", ha="right", va="center", fontsize=6.8)
        ax.text(0.025, 0.98, f"n = {len(table)} GEARs", va="top", transform=ax.transAxes, fontsize=7)
        fig.savefig(output)
        plt.close(fig)


def run_fig4c(fig_dir: Path):
    fig_dir = Path(fig_dir)
    raw = fig_dir / "00_Fig4c_raw"
    calibration = json.loads((fig_dir / "calibration" / "Fig4c_pixel_size.json").read_text())
    rows, _ = analyze_grouped_lengths_from_raw(
        [raw / name for name, _ in GROUPS], raw, calibration=calibration,
    )
    output = fig_dir / "02_Fig4c_plot_output"
    write_csv_rows(rows, output / "Fig4c.csv")
    table = pd.DataFrame(rows)
    plot_lengths(table, output / "Fig4c.svg")
    return table
