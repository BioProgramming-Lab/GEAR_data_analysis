"""Image sampling and centreline geometry for filament half-FRAP measurements.

Inputs are ZEN 8-bit RGB exports: c1 = purified mBaojin (green LUT, signal in G),
c2 = membrane (magenta LUT, signal in R = B). The "box" export carries the red
bleach ROI that ZEN drew; the matching "nobox" export is the same frame without it
and is the one measured. Burned-in timestamps and the scale bar are white
(R = G = B >= 250) in both exports and are masked out.

Every profile point is the background-subtracted intensity integrated across a
fixed-width band perpendicular to one smoothed centreline per recording, so all
time points of a recording are measured over the same width.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy import interpolate, ndimage as ndi
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from skimage import morphology


def find_frame(folder: Path, stem: str, t: int, channel: str) -> Path:
    name = f"{stem}_t{t:02d}{channel}.tif"
    hits = sorted(folder.rglob(name))
    if len(hits) != 1:
        raise FileNotFoundError(f"{folder}/{name}: {len(hits)} matches")
    return hits[0]


def read_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        if image.mode != "RGB" or getattr(image, "n_frames", 1) != 1:
            raise ValueError(f"Unexpected input format: {path}")
        return np.array(image).astype(int)


def read_signal(path: Path, channel: str) -> tuple[np.ndarray, np.ndarray]:
    """Display intensity of the channel's LUT component and the overlay mask.

    Overlay = pixels carrying the colour component the LUT never uses (R for the green
    c1 LUT, G for the magenta c2 LUT), i.e. the white text / scale bar and their
    anti-aliased edges, dilated by 1 px.
    """
    rgb = read_rgb(path)
    signal_idx, unused_idx = {"c1": (1, 0), "c2": (0, 1)}[channel]
    over = ndi.binary_dilation(rgb[..., unused_idx] > 2, iterations=1)
    if over.mean() > 0.10:
        raise ValueError(
            f"{channel} export does not match its LUT ({over.mean():.1%} overlay): {path}"
        )
    if channel == "c2" and np.abs(rgb[..., 0] - rgb[..., 2])[~over].max() > 2:
        raise ValueError(f"c2 export is not a magenta LUT: {path}")
    return rgb[..., signal_idx].astype(float), over


def red_pixels(box_rgb: np.ndarray) -> np.ndarray:
    return (box_rgb[..., 0] > 150) & (box_rgb[..., 1] < 100) & (box_rgb[..., 2] < 100)


def _rect(mask: np.ndarray):
    ys, xs = np.nonzero(mask)
    return cv2.minAreaRect(np.c_[xs, ys].astype(np.float32))


def bleach_roi(
    box_rgbs: list[np.ndarray], label_max_px: int = 25, label_min_gain: float = 0.05
) -> dict:
    """Rotated rectangle fitted to the red ZEN ROI outline.

    The outline is broken where it crosses the filament, so red pixels of both channel
    exports are pooled. ZEN also writes the ROI number ("1") in red next to the box: red
    pixels are grouped with 1-px tolerance, and of the small groups (<= label_max_px) the
    one whose removal shrinks the fitted rectangle most is dropped if that shrinks the
    area by more than label_min_gain.
    """
    red = np.logical_or.reduce([red_pixels(rgb) for rgb in box_rgbs])
    labels, n = ndi.label(
        ndi.binary_dilation(red, structure=np.ones((3, 3))), structure=np.ones((3, 3))
    )
    labels = labels * red
    if n == 0:
        raise ValueError("No red ROI found in the box export")
    sizes = ndi.sum(red, labels, range(1, n + 1))
    area_all = np.prod(_rect(red)[1])
    dropped, best_area = None, area_all
    for k in np.flatnonzero(sizes <= label_max_px) + 1:
        area = np.prod(_rect(red & (labels != k))[1])
        if area < best_area:
            dropped, best_area = int(k), area
    if dropped is not None and best_area > (1 - label_min_gain) * area_all:
        dropped = None
    outline = red if dropped is None else red & (labels != dropped)
    rect = _rect(outline)
    corners_xy = cv2.boxPoints(rect)
    contour = corners_xy.reshape(-1, 1, 2).astype(np.float32)
    ys, xs = np.nonzero(outline)
    dist = np.array(
        [
            abs(cv2.pointPolygonTest(contour, (float(x), float(y)), True))
            for x, y in zip(xs, ys)
        ]
    )
    label_rc = None
    if dropped is not None:
        label_rc = [float(v) for v in np.argwhere(labels == dropped).mean(axis=0)]
    return {
        "corners_xy": corners_xy,
        "contour": contour,
        "outline_px": int(outline.sum()),
        "outline_fit_fraction_within_1p5px": float(np.mean(dist <= 1.5)),
        "size_px": tuple(float(v) for v in rect[1]),
        "angle_deg": float(rect[2]),
        "dropped_label_rc": label_rc,
        "area_reduction_by_dropping_label": float(1 - best_area / area_all)
        if dropped is not None
        else 0.0,
    }


def inside_roi(roi: dict, rc: np.ndarray) -> np.ndarray:
    return np.array(
        [
            cv2.pointPolygonTest(roi["contour"], (float(c), float(r)), False) >= 0
            for r, c in rc
        ]
    )


def skeleton_graph(mask: np.ndarray):
    skel = morphology.skeletonize(mask)
    ys, xs = np.nonzero(skel)
    index = -np.ones(skel.shape, int)
    index[ys, xs] = np.arange(len(ys))
    rows, cols, weights = [], [], []
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        y2, x2 = ys + dy, xs + dx
        ok = (y2 >= 0) & (y2 < skel.shape[0]) & (x2 >= 0) & (x2 < skel.shape[1])
        ok[ok] &= skel[y2[ok], x2[ok]]
        rows += list(index[ys[ok], xs[ok]])
        cols += list(index[y2[ok], x2[ok]])
        weights += [np.hypot(dy, dx)] * int(ok.sum())
    graph = coo_matrix((weights, (rows, cols)), shape=(len(ys), len(ys))).tocsr()
    return graph + graph.T, np.c_[ys, xs]


def skeleton_path(mask: np.ndarray, endpoint_hints_rc=None) -> np.ndarray:
    """Longest geodesic skeleton path, or the path between the endpoints nearest two hints."""
    graph, coords = skeleton_graph(mask)
    if len(coords) < 2:
        raise ValueError("Skeleton is empty")
    degree = np.diff(graph.indptr)
    ends = np.nonzero(degree == 1)[0]
    if endpoint_hints_rc is not None:
        hints = np.asarray(endpoint_hints_rc, float)
        a, b = (int(ends[np.argmin(np.hypot(*(coords[ends] - h).T))]) for h in hints)
    else:
        _, component = connected_components(graph, directed=False)
        start = int(np.nonzero(component == np.bincount(component).argmax())[0][0])
        dist = dijkstra(graph, indices=start)
        a = int(np.nanargmax(np.where(np.isfinite(dist), dist, -1)))
        dist = dijkstra(graph, indices=a)
        b = int(np.nanargmax(np.where(np.isfinite(dist), dist, -1)))
    _, pred = dijkstra(graph, indices=a, return_predecessors=True)
    path = [b]
    while path[-1] != a:
        if pred[path[-1]] < 0:
            raise ValueError("Endpoint hints are not connected in the skeleton")
        path.append(pred[path[-1]])
    return coords[np.array(path)].astype(float)


def target_mask(
    signal: np.ndarray, over: np.ndarray, roi: dict, cfg: dict
) -> tuple[np.ndarray, dict]:
    """Connected object above median + k*MAD that overlaps the bleach ROI most."""
    smooth = ndi.gaussian_filter(
        np.where(over, np.median(signal), signal), cfg["segmentation_sigma_px"]
    )
    med = float(np.median(smooth))
    mad = float(1.4826 * np.median(np.abs(smooth - med)))
    threshold = med + cfg["segmentation_threshold_mad"] * mad
    labels, n = ndi.label(smooth > threshold)
    roi_mask = np.zeros(signal.shape, np.uint8)
    cv2.fillPoly(roi_mask, [np.round(roi["corners_xy"]).astype(np.int32)], 1)
    overlap = ndi.sum(roi_mask, labels, range(1, n + 1))
    if not len(overlap) or overlap.max() == 0:
        raise ValueError("No object overlaps the bleach ROI")
    mask = labels == (int(np.argmax(overlap)) + 1)
    return mask, {
        "threshold": threshold,
        "background_median": med,
        "background_mad": mad,
        "object_area_px": int(mask.sum()),
    }


def smooth_centreline(path_rc: np.ndarray, cfg: dict) -> np.ndarray:
    """Smoothing spline through the skeleton path, resampled at a fixed arc step and extended at both ends."""
    keep = np.r_[True, np.any(np.diff(path_rc, axis=0) != 0, axis=1)]
    path_rc = path_rc[keep]
    tck, _ = interpolate.splprep(path_rc.T, s=cfg["path_smoothing"] * len(path_rc), k=3)
    dense = np.array(interpolate.splev(np.linspace(0, 1, 20 * len(path_rc)), tck)).T
    arc = np.r_[0, np.cumsum(np.hypot(*np.diff(dense, axis=0).T))]
    step = cfg["path_step_px"]
    s = np.arange(0, arc[-1], step)
    line = np.c_[np.interp(s, arc, dense[:, 0]), np.interp(s, arc, dense[:, 1])]
    ext = cfg["end_extension_px"]
    k = max(2, int(round(3 / step)))
    t0 = line[0] - line[k]
    t1 = line[-1] - line[-1 - k]
    t0 /= np.linalg.norm(t0)
    t1 /= np.linalg.norm(t1)
    pre = line[0] + np.outer(np.arange(int(ext / step), 0, -1) * step, t0)
    post = line[-1] + np.outer(np.arange(1, int(ext / step) + 1) * step, t1)
    return np.vstack([pre, line, post])


def resample(
    line_rc: np.ndarray, step: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Points every `step` px of arc length, their arc positions and unit normals."""
    arc = np.r_[0, np.cumsum(np.hypot(*np.diff(line_rc, axis=0).T))]
    s = np.arange(0, arc[-1] + 1e-9, step)
    pts = np.c_[np.interp(s, arc, line_rc[:, 0]), np.interp(s, arc, line_rc[:, 1])]
    tangent = np.gradient(pts, axis=0)
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
    normal = np.c_[-tangent[:, 1], tangent[:, 0]]
    return pts, s, normal


def band_samples(
    signal: np.ndarray,
    pts: np.ndarray,
    normal: np.ndarray,
    half_width: float,
    step: float,
) -> np.ndarray:
    """Bilinear samples on perpendicular offsets v in [-half_width, half_width]; shape (n_points, n_offsets)."""
    v = np.arange(-half_width, half_width + 1e-9, step)
    r = pts[:, 0, None] + v[None, :] * normal[:, 0, None]
    c = pts[:, 1, None] + v[None, :] * normal[:, 1, None]
    return ndi.map_coordinates(signal, [r, c], order=1, mode="nearest")


def background(
    signal: np.ndarray, over: np.ndarray, line_rc: np.ndarray, cfg: dict
) -> float:
    """Median of pixels between background_inner_px and background_outer_px from the centreline."""
    canvas = np.ones(signal.shape, np.uint8)
    pts = np.round(line_rc[:, ::-1]).astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(canvas, [pts], False, 0, 1)
    dist = ndi.distance_transform_edt(canvas)
    ring = (
        (dist >= cfg["background_inner_px"])
        & (dist <= cfg["background_outer_px"])
        & ~over
    )
    return float(np.median(signal[ring]))


def band_profile(
    signal: np.ndarray, bg: float, pts: np.ndarray, normal: np.ndarray, cfg: dict
) -> np.ndarray:
    samples = band_samples(
        signal, pts, normal, cfg["band_half_width_px"], cfg["band_step_px"]
    )
    return (samples - bg).sum(axis=1) * cfg["band_step_px"]


def drift(
    signals: list[np.ndarray],
    scales: list[float],
    pts: np.ndarray,
    normal: np.ndarray,
    cfg: dict,
) -> tuple[np.ndarray, float]:
    """Rigid shift (row, col) that maximises the mean ridge intensity on the reference centreline."""
    grid = np.arange(
        -cfg["drift_search_px"], cfg["drift_search_px"] + 1e-9, cfg["drift_step_px"]
    )
    best, best_score = np.zeros(2), -np.inf
    for dr in grid:
        for dc in grid:
            shifted = pts + np.array([dr, dc])
            score = sum(
                band_samples(sig, shifted, normal, 1.0, 1.0).mean() / sc
                for sig, sc in zip(signals, scales)
            )
            if score > best_score:
                best, best_score = np.array([dr, dc]), score
    return best, float(best_score)


def filament_ends(
    lumen_profile: np.ndarray, cfg: dict, core: slice
) -> tuple[int, int, dict]:
    """Outermost points where the pre-bleach lumen (mBaojin) profile >= end_threshold_fraction x its skeleton-core median.

    The lumen marker defines the tips; membrane puncta sitting on a tip would otherwise
    extend it, and a dim stretch inside the filament must not cut it short.
    """
    rel = lumen_profile / np.median(lumen_profile[core])
    above = np.flatnonzero(rel >= cfg["end_threshold_fraction"])
    i0, i1 = int(above[0]), int(above[-1])
    return (
        i0,
        i1,
        {
            "start_at_extension_limit": i0 == 0,
            "end_at_extension_limit": i1 == len(rel) - 1,
            "min_lumen_rel_inside": float(rel[i0 : i1 + 1].min()),
        },
    )
