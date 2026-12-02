"""Measure the unbleached/bleached DivIVA-mCherry ratio in Supplementary Fig. 9b."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle
from PIL import Image
from scipy import ndimage


def _paired_masks(annotation):
    # The fifth export contains the acquisition box/number without a sample.
    outline = (
        (annotation[..., 0] > 8) & (annotation[..., 1] == 0) & (annotation[..., 2] == 0)
    )
    outline[:300] = outline[-400:] = False
    yy, xx = np.nonzero(outline)
    x0, x1, y0, y1 = xx.min(), xx.max(), yy.min(), yy.max()
    right = np.zeros(outline.shape, dtype=bool)
    right[y0 + 1 : y1, x0 + 1 : x1] = True
    right &= ~ndimage.binary_dilation(outline, iterations=1)
    y, x = np.nonzero(right)
    left = np.zeros_like(right)
    left[y, 2 * x0 - x] = True
    if (
        left.sum() != right.sum()
        or np.any(left & right)
        or np.any((left | right) & outline)
    ):
        raise ValueError("Invalid mirrored measurement masks.")
    return left, right


def render_diviva_half_frap(figure_dir):
    """Read the original RGB exports and use the fitted membrane ring for background selection."""
    figure_dir = Path(figure_dir)
    raw = figure_dir / "00_FigS9b_raw"
    output = figure_dir / "02_FigS9b_plot_output"
    output.mkdir(exist_ok=True)
    geometry = pd.read_csv(figure_dir / "calibration/ring_geometry.csv").set_index(
        "frame"
    )

    def load(frame):
        with Image.open(raw / f"DivIVA-half-FRAP-GUV-1_t{frame}c2.tif") as image:
            return np.asarray(image.convert("RGB"))

    left, right = _paired_masks(load(5))
    ys, xs = np.ogrid[: left.shape[0], : left.shape[1]]
    fig, axes = plt.subplots(1, 3, figsize=(7.5, 3.0))
    records = []
    for frame, ax in enumerate(axes, 1):
        rgb = load(frame)
        ring = geometry.loc[f"t{frame}"]
        if frame == 1:
            # The original white 20 µm bar at the bottom right of the full export.
            white = rgb[2900:, 2800:, :].min(axis=2) > 200
            bar_rows = np.flatnonzero(white.sum(axis=1) > 150)
            bar_columns = np.flatnonzero(
                white[bar_rows[0] : bar_rows[-1] + 1].all(axis=0)
            )
            um_per_px = 20 / (bar_columns[-1] - bar_columns[0] + 1)
        outside = (
            np.hypot(xs - ring.ring_centre_x_px, ys - ring.ring_centre_y_px)
            > ring.ring_radius_um / um_per_px + 60
        )
        record = dict(frame=frame, time_s=int(ring.time_s), pixel_size_um=um_per_px)
        for side, mask in [("unbleached", left), ("bleached", right)]:
            red = rgb[..., 0]
            signal = red[mask].mean()
            background = red[mask & outside].mean()
            record.update(
                {
                    f"{side}_raw_mean": signal,
                    f"{side}_background": background,
                    f"{side}_bgsub_mean": signal - background,
                    f"{side}_pixels": int(mask.sum()),
                }
            )
        ratio = record["unbleached_bgsub_mean"] / record["bleached_bgsub_mean"]
        record["unbleached_over_bleached"] = ratio
        records.append(record)
        # The source TIFF already contains the acquisition's ROI annotation.
        crop = rgb[1130:2110, 1130:2110]
        ax.imshow(crop, interpolation="nearest")
        y, x = np.where(right)
        ax.add_patch(
            Rectangle(
                (x.min() - 1130, y.min() - 1130),
                np.ptp(x),
                np.ptp(y),
                edgecolor="white",
                lw=0.8,
                ls="--",
                fill=False,
            )
        )

        ax.plot([810, 810 + 10 / um_per_px], [930, 930], color="white", lw=2)
        ax.text(810, 905, "10 µm", color="white", fontsize=8)
        ax.set(
            xticks=[],
            yticks=[],
            title=["Pre-bleach", "Post-bleach (57 s)", "Recovery (111 s)"][frame - 1],
            xlabel=f"{ratio:.2f}",
        )
    fig.text(0.5, 0.04, "Unbleached / bleached region intensity", ha="center")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(output / "FigS9b.svg", bbox_inches="tight", dpi=220)
    plt.close(fig)
    table = pd.DataFrame(records)
    table.to_csv(output / "FigS9b.csv", index=False)
    return table
