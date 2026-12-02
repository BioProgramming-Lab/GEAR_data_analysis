"""Peak integrated mCherry–MinC signal and period for Extended Data Fig. 7j."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats


def _peaks(frames: pd.DataFrame, calibration: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for recording, window in frames.groupby("oscillation", sort=False):
        window = window.sort_values("frame")
        cal = calibration.loc[recording]
        expected = np.arange(1, int(cal["analysis_frame_count"]) + 1)
        if not np.array_equal(window["frame"], expected):
            raise ValueError(f"{recording}: incomplete or duplicated frames in the intensity table")
        intensity = window["minc_total_laser_matched_counts_um2"]
        if not np.isfinite(intensity).all():
            raise ValueError(f"{recording}: missing or invalid integrated intensity")
        peak = window.loc[intensity.idxmax()]
        rows.append({
            "source_group": recording,
            "sample_id": cal["sample_id"],
            "laser_561_pct": peak["laser_561_pct"],
            "peak_frame": int(peak["frame"]),
            "peak_time_s": peak["time_s"],
            "peak_integrated_minc_counts_um2": peak["minc_total_laser_matched_counts_um2"],
            "oscillation_period_s": cal["oscillation_period_s"],
        })
    return pd.DataFrame(rows).sort_values("sample_id").reset_index(drop=True)


def _plot_panel(pk: pd.DataFrame, main: dict, path: Path) -> None:
    """Render the intensity–period relationship for Extended Data Fig. 7j."""
    x = pk.peak_integrated_minc_counts_um2.to_numpy()
    y = pk.oscillation_period_s.to_numpy()
    x_fit = np.linspace(x.min(), x.max(), 200)
    y_fit = main["intercept_s"] + main["slope_s_per_counts_um2"] * x_fit
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 11, "axes.linewidth": 1.5, "svg.fonttype": "none",
                         "pdf.fonttype": 42, "ps.fonttype": 42}):
        fig, ax = plt.subplots(figsize=(5.1000001, 4.5))
        ax.scatter(x, y, s=48, marker="o", color="black", edgecolor="black", linewidth=0.6, zorder=3)
        ax.plot(x_fit, y_fit, color="#555555", linestyle="--", linewidth=1.7, zorder=2)
        ax.text(0.05, 0.94, rf"$R^2$ = {main['r_squared']:.3f}", transform=ax.transAxes, ha="left", va="top", fontsize=11)
        ax.set_xlabel("Integrated MinC intensity (a.u.)", fontsize=13, fontweight="bold", labelpad=8)
        ax.set_ylabel("Oscillation period (s)", fontsize=13, fontweight="bold", labelpad=8)
        ax.set_xlim(0, 80)
        ax.set_ylim(0, 800)
        ax.set_xticks([0, 20, 40, 60, 80])
        ax.set_yticks([0, 200, 400, 600, 800])
        ax.tick_params(axis="both", direction="out", length=6, width=1.5, labelsize=11)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_linewidth(1.5)
        ax.spines["bottom"].set_linewidth(1.5)
        ax.grid(False)
        fig.subplots_adjust(left=0.22, bottom=0.18, right=0.97, top=0.96)
        fig.savefig(path, format="svg", facecolor="white")
        plt.close(fig)


def plot_intensity_period(source_dir: Path, calibration: pd.DataFrame, svg_path: Path):
    """Fit the oscillation period against the peak frame-integrated fluorescence."""
    frames = pd.read_csv(source_dir / "minc_kymograph_per_frame.csv")
    cal = calibration.reset_index().set_index("source_group")
    if set(cal.index) != set(frames.oscillation) or cal.index.has_duplicates:
        raise ValueError("Intensity records and CZI calibration must cover the same GEARs.")
    peaks = _peaks(frames, cal)
    fit = stats.linregress(peaks.peak_integrated_minc_counts_um2, peaks.oscillation_period_s)
    regression = {
        "model": "ordinary least-squares linear regression",
        "n": len(peaks),
        "slope_s_per_counts_um2": fit.slope,
        "intercept_s": fit.intercept,
        "pearson_r": fit.rvalue,
        "r_squared": fit.rvalue ** 2,
        "p_value_slope": fit.pvalue,
        "slope_standard_error": fit.stderr,
    }
    _plot_panel(peaks, regression, svg_path)
    return peaks, pd.DataFrame([regression])
