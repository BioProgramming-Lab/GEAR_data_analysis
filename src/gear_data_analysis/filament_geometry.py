"""Geometry panels from the finalized manuscript and their available source data."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_edfig2c(figure_dir: Path) -> Path:
    """Draw the published STED histogram using the five labeled bin frequencies."""
    data = pd.read_csv(figure_dir / "00_EDFig2c_raw" / "EDFig2c_bin_counts.csv")
    left, right, counts = (data[key] for key in ("left_edge_nm", "right_edge_nm", "count"))
    if not (np.array_equal(left.iloc[1:], right.iloc[:-1]) and (right > left).all()
            and (counts >= 0).all() and (counts % 1 == 0).all() and counts.sum() == 30):
        raise ValueError("Expected contiguous EDFig2c histogram bins totaling 30 observations.")

    out = figure_dir / "02_EDFig2c_plot_output"
    out.mkdir(exist_ok=True)
    with plt.rc_context({"svg.fonttype": "none", "font.family": "sans-serif", "font.size": 8, "axes.linewidth": 0.7}):
        fig, ax = plt.subplots(figsize=(2.5, 2.1), layout="constrained")
        bars = ax.bar(left, counts, width=right-left, align="edge",
                      color="#ff8000", edgecolor="#a75f2c", linewidth=0.5)
        ax.bar_label(bars, padding=2, fontsize=7)
        ax.set(xlabel="Width (nm)", ylabel="Count", ylim=(0, 15), yticks=[0, 5, 10, 15],
               xticks=[*left, right.iloc[-1]])
        ax.set_title(f"Width distribution (STED, N={counts.sum()})", fontsize=8)
        ax.spines[["right", "top"]].set_visible(False)
        ax.tick_params(length=2, width=0.7)
        fig.savefig(out / "EDFig2c.svg")
        plt.close(fig)
    data.to_csv(out / "EDFig2c.csv", index=False)
    return out / "EDFig2c.svg"


def load_edfig3_measurements(figure_dir: Path) -> pd.DataFrame:
    """Read the positive source and include the negative source when available."""
    raw = figure_dir / "00_EDFig3_raw"
    positive = pd.read_csv(raw / "EDFig3_positive.csv")
    if (len(positive) != 202 or positive.duplicated(["image_id", "polygon_index"]).any()
            or not np.isfinite(positive["aspect_ratio"]).all()
            or not (positive[["aspect_ratio", "length_um", "fixed_width_um"]] > 0).all().all()
            or not np.allclose(positive["aspect_ratio"], positive["length_um"] / positive["fixed_width_um"])):
        raise ValueError("Expected 202 individually identified, calibrated positive-group ratios.")
    positive["group"] = "Positive"
    negative_file = raw / "EDFig3_negative.csv"
    if not negative_file.exists():
        return positive
    negative = pd.read_csv(negative_file)
    ratios = negative["aspect_ratio"]
    if len(negative) != 3451 or not np.isfinite(ratios).all() or not (ratios > 0).all():
        raise ValueError("Expected 3,451 finite positive aspect ratios in the negative group.")
    negative["group"] = "Negative"
    return pd.concat([negative, positive], ignore_index=True)


def plot_edfig3(figure_dir: Path, data: pd.DataFrame) -> Path:
    """Plot both source cohorts. The reference image is independent of this replot."""
    groups = ("Negative", "Positive")
    if set(data["group"]) != set(groups):
        raise ValueError("Both EDFig3 cohorts are required to regenerate the scatter plot.")
    out = figure_dir / "02_EDFig3_plot_output"
    out.mkdir(exist_ok=True)
    rng = np.random.default_rng(42)
    with plt.rc_context({"svg.fonttype": "none", "font.family": "sans-serif", "font.size": 8}):
        fig, ax = plt.subplots(figsize=(4.6, 3), layout="constrained")
        labels = []
        for x, (group, color) in enumerate(zip(groups, ("#178688", "#ed8437")), 1):
            values = data.loc[data["group"] == group, "aspect_ratio"]
            ax.scatter(x + rng.uniform(-0.19, 0.19, len(values)), values, s=2,
                       color=color, alpha=0.36 if group == "Negative" else 0.72, linewidths=0)
            ax.boxplot(values, positions=[x], widths=0.24, whis=1.5, showfliers=False,
                       boxprops={"color": color}, whiskerprops={"color": color},
                       capprops={"color": color}, medianprops={"color": "black"})
            labels.append(f"{group}\n(n = {len(values):,})")
        ax.axhline(5.7, color="0.3", dashes=(3, 2), linewidth=0.7)
        ax.text(1.02, 5.7, "Minimum for GEARs used\nwith unlabeled MreB: 5.7",
                transform=ax.get_yaxis_transform(), va="center", fontsize=7)
        ticks = [1, 2, 5, 10, 20, 50, 100]
        ax.set(yscale="log", ylabel="Aspect ratio (log scale)", xlabel="MreB-msfGFP signal")
        ax.set_yticks(ticks, labels=[str(t) for t in ticks])
        ax.set_xticks([1, 2], labels=labels)
        ax.spines[["top", "right"]].set_visible(False)
        fig.savefig(out / "EDFig3.svg")
        plt.close(fig)
    data.to_csv(out / "EDFig3.csv", index=False)
    return out / "EDFig3.svg"
