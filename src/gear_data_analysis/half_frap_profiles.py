"""Rebuild the three supplementary half-FRAP profiles from their TIFF or CZI recordings."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from scipy.interpolate import make_interp_spline

from . import czi_timelapse as czt
from . import half_frap_measure as hm

CHANNELS = {"c1": "mBaojin", "c2": "membrane"}
COLORS = {"Pre-bleach": "#8B1C0F", "Post-bleach": "#1D0CFD", "Post-recovery": "#378CA8"}
PX_PARAMS = (
    "segmentation_sigma_px",
    "path_step_px",
    "end_extension_px",
    "band_half_width_px",
    "band_step_px",
    "profile_step_px",
    "background_inner_px",
    "background_outer_px",
    "drift_search_px",
    "drift_step_px",
)


def export_source(rec, raw_dir, config):
    """RGB export recording: ROI from the red outline ZEN drew, pixel size and frame times from the config."""
    box_dir, nobox_dir = (
        raw_dir / config["raw_dir"] / rec["box_dir"],
        raw_dir / config["raw_dir"] / rec["nobox_dir"],
    )
    box_rgbs = [
        hm.read_rgb(hm.find_frame(box_dir, rec["box_dir"], 1, ch)) for ch in CHANNELS
    ]
    roi = hm.bleach_roi(box_rgbs)
    if roi["outline_fit_fraction_within_1p5px"] < 0.95:
        raise ValueError(f"{rec['id']}: red ROI outline is not a rectangle")
    # the ROI must be the same in the last frame (ZEN draws it on every frame)
    last = hm.bleach_roi(
        [
            hm.read_rgb(hm.find_frame(box_dir, rec["box_dir"], rec["n_frames"], ch))
            for ch in CHANNELS
        ]
    )
    a, b = roi["corners_xy"], last["corners_xy"]
    roi_shift = float(
        np.hypot(*(a[:, None, :] - b[None, :, :]).transpose(2, 0, 1)).min(axis=1).max()
    )
    if roi_shift > 1.0:
        raise ValueError(
            f"{rec['id']}: ROI differs between first and last frame by {roi_shift:.2f} px"
        )

    def load(t):
        return {
            ch: hm.read_signal(hm.find_frame(nobox_dir, rec["nobox_dir"], t, ch), ch)
            for ch in CHANNELS
        }

    return {
        "roi": roi,
        "load": load,
        "times": {
            int(frame): ms / 1000.0 for frame, ms in rec["timestamps_ms"].items()
        },
        "px_um": config["pixel_size_um"],
        "cfg": config,
    }


def rotation_check(load, roi_plus, roi_minus, cfg, min_px=20):
    """Which rotation sense of the ZEN box was bleached? Membrane post/pre on bright pre-bleach pixels.

    Bright pixels covered by both senses are bleached for sure, bright pixels outside both are not.
    When both exclusive areas hold >= min_px bright pixels, the +rotation sense passes if its own
    exclusive pixels lost more membrane signal than the -rotation exclusive pixels (the exclusive
    areas are thin slivers along the box edge, so the wrong sliver can be partly bleached by the
    bleach-beam spill and is only compared, not classified). When only one exclusive area is large
    enough, it is called "bleached-like" if its ratio is closer to the both-covered ratio than to the
    outside ratio, and must be bleached-like for +rotation and not for -rotation. Below min_px in both
    (rotation near 0, or no structure there) the sense is not tested.
    """
    pre, post = (
        ndi.gaussian_filter(load(t)["c2"][0], cfg["segmentation_sigma_px"])
        for t in (1, 2)
    )
    bright = pre > np.percentile(pre, 97)
    plus, minus = [], []
    for corners, store in ((roi_plus, plus), (roi_minus, minus)):
        mask = np.zeros(pre.shape, np.uint8)
        cv2.fillPoly(mask, [np.round(corners).astype(np.int32)], 1)
        store.append(mask.astype(bool))
    plus, minus = plus[0], minus[0]

    def ratio(selection):
        if not selection.any():
            return float("nan")
        return float(post[selection].sum() / pre[selection].sum())

    out = {
        "both_px": int((plus & minus & bright).sum()),
        "both_membrane_post_over_pre": ratio(plus & minus & bright),
        "outside_membrane_post_over_pre": ratio(~plus & ~minus & bright),
    }
    tested = {}
    for name, only in (
        ("plus_only", plus & ~minus & bright),
        ("minus_only", minus & ~plus & bright),
    ):
        out[f"{name}_px"], out[f"{name}_membrane_post_over_pre"] = (
            int(only.sum()),
            ratio(only),
        )
        if only.sum() >= min_px:
            tested[name] = out[f"{name}_membrane_post_over_pre"]
    if len(tested) == 2:
        out["test"] = "plus_only ratio < minus_only ratio"
        supported = tested["plus_only"] < tested["minus_only"]
    elif len(tested) == 1:
        name, r = next(iter(tested.items()))
        out["test"] = f"{name} classified against both-covered vs outside ratio"
        bleached_like = abs(r - out["both_membrane_post_over_pre"]) < abs(
            r - out["outside_membrane_post_over_pre"]
        )
        supported = bleached_like == (name == "plus_only")
    else:
        out["test"] = "not testable (exclusive areas too small)"
        supported = None
    out["plus_rotation_supported"] = supported
    out["contradicted"] = supported is False
    return out


def czi_source(rec, raw_dir, config):
    """Raw czi recording: ROI from the czi bleach region, pixel size and frame times from the czi itself."""
    path = raw_dir / rec["czi"]
    czi = czt.Czi(path)
    px, py = czi.pixel_size_um()
    if abs(px - py) > 1e-6 * px:
        raise ValueError(f"{rec['id']}: non-square pixels")
    if czi.n_timepoints != rec["n_frames"]:
        raise ValueError(
            f"{rec['id']}: {czi.n_timepoints} time points in the czi, {rec['n_frames']} in the config"
        )
    names = czi.channel_names()
    index = {ch: names.index(rec["czi_channels"][ch]) for ch in CHANNELS}
    cfg = dict(config)
    for k in PX_PARAMS:
        cfg[k] = config[k] * config["pixel_size_um"] / px
    h, w = czi.shape

    def load(t):
        return {
            ch: (czi.plane(index[ch], t - 1).astype(float), np.zeros((h, w), bool))
            for ch in CHANNELS
        }

    region = czi.bleach_rectangle()
    centre = (w / 2 + region["x_um"] / px, h / 2 + region["y_um"] / px)
    size = (region["width_um"] / px, region["height_um"] / px)
    # ZEN's rotation is applied as the OpenCV RotatedRect angle; the opposite sense is kept only for the check below.
    corners = cv2.boxPoints((centre, size, region["rotation_deg"]))
    check = rotation_check(
        load, corners, cv2.boxPoints((centre, size, -region["rotation_deg"])), cfg
    )
    if check["contradicted"]:
        raise ValueError(
            f"{rec['id']}: bleached pixels do not match the ZEN rotation sense: {check}"
        )
    roi = {
        "corners_xy": corners,
        "contour": corners.reshape(-1, 1, 2).astype(np.float32),
        "outline_px": 0,
        "outline_fit_fraction_within_1p5px": 1.0,
        "size_px": size,
        "angle_deg": region["rotation_deg"],
        "dropped_label_rc": None,
        "area_reduction_by_dropping_label": 0.0,
        "zen_region_um": region,
        "rotation_check": check,
    }
    stamps = czi.timestamps_s()[: czi.n_timepoints]
    return {
        "roi": roi,
        "load": load,
        "times": dict(enumerate(stamps - stamps[0], start=1)),
        "px_um": px,
        "cfg": cfg,
    }


def measure_recording(rec, raw_dir, config):
    src = (
        czi_source(rec, raw_dir, config)
        if "czi" in rec
        else export_source(rec, raw_dir, config)
    )
    roi, load, cfg, px = src["roi"], src["load"], src["cfg"], src["px_um"]
    first = load(1)
    mask, _ = hm.target_mask(*first["c1"], roi, cfg)
    path = hm.skeleton_path(mask, rec.get("endpoint_hints_rc"))
    line = hm.smooth_centreline(path, cfg)
    step = cfg["profile_step_px"]
    pts, s, normal = hm.resample(line, step)
    n_ext = int(round(cfg["end_extension_px"] / step))
    core = slice(n_ext, len(s) - n_ext)
    bg_lumen = hm.background(*first["c1"], pts, cfg)
    lumen = hm.band_profile(first["c1"][0], bg_lumen, pts, normal, cfg)
    i0, i1, _ = hm.filament_ends(lumen, cfg, core)
    pts, normal = pts[i0 : i1 + 1], normal[i0 : i1 + 1]

    inside = hm.inside_roi(roi, pts)
    half = len(inside) // 2
    # Orient all profiles with the bleached end on the right.
    if inside[:half].mean() > inside[half:].mean():
        pts, normal, inside = pts[::-1], -normal[::-1], inside[::-1]
    runs = np.flatnonzero(np.diff(np.r_[0, inside.astype(int), 0]))
    runs = runs.reshape(-1, 2)  # [start, stop) of each inside run
    b_start, b_stop = runs[-1]
    s = np.arange(len(pts)) * step * px
    geometry = {
        "length_um": float(s[-1]),
        "bleach_start_um": float(s[b_start]),
        "bleach_stop_um": float(s[b_stop - 1]),
        "tail_beyond_roi_um": float(s[-1] - s[b_stop - 1]),
        "inside_runs": int(len(runs)),
    }

    times = src["times"]
    scales = [
        np.percentile(hm.band_samples(first[ch][0], pts, normal, 1.0, 1.0), 95)
        for ch in CHANNELS
    ]
    frames = []
    selected_frames = {**config["frames"], **rec.get("frames", {})}
    for state in ("pre", "post", "recovery"):
        t = selected_frames[state]
        sig = first if t == 1 else load(t)
        shift, _ = hm.drift([sig[ch][0] for ch in CHANNELS], scales, pts, normal, cfg)
        shifted = pts + shift
        row = {
            "state": state,
            "t": t,
            "time_s": float(times[t]),
            "shift_r_px": float(shift[0]),
            "shift_c_px": float(shift[1]),
        }
        for ch in CHANNELS:
            row[f"{ch}_profile"] = hm.band_profile(
                sig[ch][0], 0.0, shifted, normal, cfg
            )
        frames.append(row)

    return {
        "frames": frames,
        "geometry": geometry,
        "s_um": s,
        "load": load,
        "roi": roi,
        "pts": pts,
        "px_um": px,
    }


def _plot_profile(table, bleach_start, bleach_stop, channel, svg):
    """Draw the three measured traces with the original plotting spline and axis steps."""
    end = np.ceil(bleach_stop) + 1
    with plt.rc_context(
        {"svg.fonttype": "none", "axes.spines.top": False, "axes.spines.right": False}
    ):
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.axvspan(bleach_start, end, color="#84888f", alpha=0.2, linewidth=0)
        signal_max, bleached_max = 0.0, 0.0
        for state, part in table.groupby("time_point", sort=False):
            x, y = part["length_um"], part["raw_intensity_au"]
            grid = np.linspace(x.min(), x.max(), max(300, 2 * len(x)))
            curve = make_interp_spline(x, y, k=3)(grid)
            signal_max = max(signal_max, curve.max())
            bleached_max = max(
                bleached_max, curve[grid >= max(0, bleach_start - 0.3)].max()
            )
            time = part["time_s"].iloc[0]
            label = state if state == "Pre-bleach" else f"{state} ({time:.2f} s)"
            ax.plot(grid, curve, color=COLORS[state], label=label, lw=2)
        target = max(signal_max * 1.08, bleached_max / 0.84)
        step = 100 if target <= 700 else (200 if target <= 1900 else 500)
        limit = np.ceil(target / step) * step
        ax.set(
            ylim=(0, limit),
            xlim=(-1, end),
            xticks=np.arange(0, end + 0.01, 5),
            yticks=np.arange(0, limit + 1, step),
            xlabel="Length (µm)",
            ylabel="Intensity (a.u.)",
        )
        ax.text(
            (bleach_start + end) / 2,
            limit * 0.98,
            "Bleached region",
            ha="center",
            va="top",
        )
        ax.set_title(channel, loc="left")
        ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1))
        fig.tight_layout()
        fig.savefig(svg, bbox_inches="tight")
        plt.close(fig)


def _plot_frames(measurement, svg):
    """Crop the same region at each time and overlay the acquisition's measured bleach box."""
    px = measurement["px_um"]
    xy = np.vstack([measurement["pts"][:, ::-1], measurement["roi"]["corners_xy"]])
    centre = (xy.max(axis=0) + xy.min(axis=0)) / 2
    half = (xy.max(axis=0) - xy.min(axis=0)).max() / 2 + 1.25 / px
    x0, y0 = np.maximum(0, np.floor(centre - half)).astype(int)
    x1, y1 = np.ceil(centre + half).astype(int)
    corners = measurement["roi"]["corners_xy"]
    outline = np.vstack([corners, corners[0]])
    fig, axes = plt.subplots(2, 3, figsize=(6.4, 4), constrained_layout=True)
    for row, (key, channel) in enumerate(CHANNELS.items()):
        images = [
            measurement["load"](frame["t"])[key][0][y0:y1, x0:x1]
            for frame in measurement["frames"]
        ]
        # Common display range across all three time points of each channel.
        high = max(
            float(np.percentile(np.concatenate([im.ravel() for im in images]), 99.8)),
            1.0,
        )
        for col, (ax, image, frame) in enumerate(
            zip(axes[row], images, measurement["frames"])
        ):
            plane = np.clip(image / high, 0, 1)
            zero = np.zeros_like(plane)
            rgb = np.dstack(
                [zero, plane, zero] if key == "c1" else [plane, zero, plane]
            )
            ax.imshow(rgb, interpolation="nearest")
            if col:
                ax.plot(
                    outline[:, 0] - x0,
                    outline[:, 1] - y0,
                    color="white",
                    linestyle="--",
                    lw=0.8,
                )
            ax.set(xlim=(-0.5, image.shape[1] - 0.5), ylim=(image.shape[0] - 0.5, -0.5))
            ax.set_axis_off()
            if row == 0:
                ax.set_title(
                    ["Pre-bleach", "Post-bleach", "Post-recovery"][col]
                    + (f" ({frame['time_s']:.2f} s)" if col else ""),
                    fontsize=9,
                )
            if col == 0:
                ax.text(
                    0.04,
                    0.95,
                    channel,
                    transform=ax.transAxes,
                    fontsize=8,
                    color="white",
                    va="top",
                )
                ax.plot([3, 3 + 2 / px], [image.shape[0] - 4] * 2, color="white", lw=2)
                ax.text(3, image.shape[0] - 7, "2 µm", color="white", fontsize=7)
    fig.savefig(svg, bbox_inches="tight", dpi=220)
    plt.close(fig)


def render_supplementary_profiles(figure_dir):
    """Measure the three independent filaments shown on the Supplementary Fig. 6 plate."""
    figure_dir = Path(figure_dir)
    raw_dir = figure_dir / "00_FigS6_raw"
    output = figure_dir / "02_FigS6_plot_output"
    output.mkdir(exist_ok=True)
    config = json.loads((figure_dir / "calibration/recordings.json").read_text())
    all_tables = []
    for rec in sorted(config["recordings"], key=lambda row: row["profile_panel"]):
        result = measure_recording(rec, raw_dir, config)
        start = result["geometry"]["bleach_start_um"]
        stop = result["geometry"]["bleach_stop_um"]
        grid = np.arange(0, stop + 1e-9, config["template_step_um"])
        panel = "FigS6" + rec["profile_panel"]
        for key, channel in CHANNELS.items():
            parts = []
            for frame in result["frames"]:
                state = config["frame_labels"][frame["state"]]
                parts.append(
                    pd.DataFrame(
                        {
                            "panel": panel,
                            "recording": rec["id"],
                            "channel": channel,
                            "time_point": state,
                            "frame": frame["t"],
                            "time_s": frame["time_s"],
                            "length_um": grid,
                            "raw_intensity_au": np.interp(
                                grid, result["s_um"], frame[f"{key}_profile"]
                            ),
                            "bleach_start_um": start,
                            "bleach_stop_um": stop,
                            "pixel_size_um": result["px_um"],
                        }
                    )
                )
            table = pd.concat(parts, ignore_index=True)
            _plot_profile(
                table, start, stop, channel, output / f"{panel}_{channel}.svg"
            )
            all_tables.append(table)
        _plot_frames(result, output / f"FigS6{rec['image_panel']}.svg")
    combined = pd.concat(all_tables, ignore_index=True)
    combined.to_csv(output / "FigS6.csv", index=False)
    return combined
