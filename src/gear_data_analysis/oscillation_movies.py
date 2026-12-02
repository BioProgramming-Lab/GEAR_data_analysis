"""Render Supplementary Movies 3–6 from the recordings in Extended Data Fig. 7a–d."""

import csv
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from matplotlib.font_manager import findfont
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as ndi

from .czi_timelapse import Czi


def _crop(red, green, pixel_size_um):
    smoothed = ndi.gaussian_filter(green.max(0), 2)
    labels, count = ndi.label(smoothed > 0.3 * smoothed.max())
    if count == 0:
        raise ValueError("No MreB signal for centering the movie.")
    largest = 1 + int(np.argmax(ndi.sum(labels > 0, labels, range(1, count + 1))))
    ys, xs = np.where(labels == largest)
    half = int(round(12.0 / pixel_size_um / 2))
    height, width = green.shape[1:]
    cy = int(np.clip((ys.min() + ys.max()) // 2, half, height - half))
    cx = int(np.clip((xs.min() + xs.max()) // 2, half, width - half))
    if not (ys.min() > cy - half and ys.max() < cy + half and xs.min() > cx - half and xs.max() < cx + half):
        raise ValueError("GEAR extends outside the fixed 12 µm crop.")
    region = (slice(None), slice(cy - half, cy + half), slice(cx - half, cx + half))
    return red[region], green[region]


def _render_movie(czi_dir, calibration, path):
    recording = Czi(czi_dir / calibration["czi_file"])
    n_frames = int(calibration["analysis_frame_count"])
    pixel_size = float(calibration["czi_pixel_size_um"])
    interval = float(calibration["czi_frame_interval_s"])
    red, green = _crop(
        np.stack([recording.plane(1, t) for t in range(n_frames)]).astype(np.float32),
        np.stack([recording.plane(2, t) for t in range(n_frames)]).astype(np.float32),
        pixel_size,
    )
    red_max, green_max = np.percentile(red, 99.9), np.percentile(green, 99.9)
    nominal_interval = 5 * round(interval / 5)
    fps = 5 if interval > 20 else 10
    size = 720
    bar_px = int(round(2.0 / pixel_size * size / red.shape[-1]))
    font_path = next(
        (str(p) for p in (Path("/System/Library/Fonts/Helvetica.ttc"), Path("/Library/Fonts/Arial.ttf")) if p.exists()),
        findfont("DejaVu Sans"),
    )
    font = ImageFont.truetype(font_path, 30)
    small = ImageFont.truetype(font_path, 26)
    with TemporaryDirectory(dir=path.parent) as work:
        target = Path(work) / path.name
        command = [
            "ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{size}x{size}", "-r", str(fps), "-i", "-", "-c:v", "libx264",
            "-pix_fmt", "yuv420p", "-crf", "16", "-movflags", "+faststart", str(target),
        ]
        with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
            for t in range(n_frames):
                rgb = np.stack([
                    np.clip(red[t] / red_max, 0, 1),
                    np.clip(green[t] / green_max, 0, 1),
                    np.zeros_like(red[t]),
                ], axis=-1)
                image = Image.fromarray((rgb * 255).astype(np.uint8)).resize((size, size), Image.Resampling.LANCZOS)
                draw = ImageDraw.Draw(image)
                draw.text((20, 14), f"{t * nominal_interval} sec", font=font, fill="white")
                draw.text((20, 54), f"frame {t + 1}/{n_frames}", font=small, fill=(190, 190, 190))
                x1, y1 = size - 24, size - 30
                draw.rectangle([x1 - bar_px, y1 - 6, x1, y1], fill="white")
                draw.text((x1 - bar_px // 2, y1 - 14), "2 µm", font=small, fill="white", anchor="ms")
                draw.text((size - 20, 14), "MinC", font=small, fill=(255, 90, 90), anchor="ra")
                draw.text((size - 20, 44), "MreB", font=small, fill=(90, 255, 90), anchor="ra")
                encoder.stdin.write(image.tobytes())
            encoder.stdin.close()
            if encoder.wait() != 0:
                raise subprocess.CalledProcessError(encoder.returncode, command)
        target.replace(path)


def render_oscillation_movies(figure_dir, output_dir=None):
    """Write the four fixed-range, 150× playback movies using the manuscript sample order."""
    figure_dir = Path(figure_dir)
    output_dir = Path(output_dir) if output_dir is not None else figure_dir / "movies"
    output_dir.mkdir(parents=True, exist_ok=True)
    with (figure_dir / "calibration" / "EDFig7_czi_calibration.csv").open() as handle:
        calibration = {r["sample_id"]: r for r in csv.DictReader(handle)}
    paths = []
    for number, (panel, sample) in enumerate(zip("abcd", (1, 2, 4, 6)), start=3):
        path = output_dir / f"SupplementaryMovie{number}_EDFig7{panel}.mp4"
        _render_movie(figure_dir / "00_EDFig7_raw" / "czi", calibration[f"sample_{sample:02d}"], path)
        paths.append(path)
    return paths
