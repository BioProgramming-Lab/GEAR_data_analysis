"""Count reviewed liposome annotations and draw Fig. 2f, Supplementary Figs. 2 and 3i."""

from pathlib import Path
from xml.etree import ElementTree

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image


DIAMETER_BINS = ("<15", "15–20", "20–25", "≥25")
HEATMAP_COLUMNS = ("All", *DIAMETER_BINS)
DNA = "quantification-DNA_dosage"
FICOLL = "ficoll_vs_protrusion"
OSM = "osmolarity"

# Acquisition folders record nominal offsets. The panel reports measured
# external osmolality (mOsm/kg H₂O).
OSMOLALITIES = {"-200osmo": 865, "-100osmo": 990, "+100osmo": 1236, "+200osmo": 1368}
SHARED_CONDITION = (f"{DNA}/5nM", f"{FICOLL}/10g_L")
# When reading the complete acquisition series, exclude the field acquired
# at 0.128 µm/pixel but annotated at approximately 0.25 µm/pixel.
EXCLUDED_FIELDS = {f"{OSM}/-100osmo/-100-2"}


def _read_condition(source_root, source_conditions):
    """Load the original pairings and apply the calibrated diameter to classified objects."""
    fields = []
    for source in source_conditions:
        annotation_files = sorted((source_root / "annotations" / source).glob("*.csv"))
        if not annotation_files:
            raise FileNotFoundError(f"Missing annotations for {source!r} under {source_root}")
        for csv_path in annotation_files:
            field = f"{source}/{csv_path.stem}"
            if field in EXCLUDED_FIELDS:
                continue
            image = source_root / "OriData/GUV_filament_quantification" / (field + ".TIF")
            with Image.open(image) as tif:
                metadata = ElementTree.fromstring(tif.tag_v2[270])
            pixels = metadata.find(".//{*}Pixels")
            if pixels is None or "PhysicalSizeX" not in pixels.attrib:
                raise ValueError(f"Missing OME pixel calibration in {image}")
            if pixels.get("PhysicalSizeXUnit", "µm") not in ("µm", "μm", "um"):
                raise ValueError(f"Unexpected OME calibration units in {image}")
            annotations = pd.read_csv(csv_path)
            classified = annotations.loc[annotations["class"].isin(("attached", "none"))].copy()
            diameters = 2 * classified["r_px"] * float(pixels.attrib["PhysicalSizeX"])
            classified["size_bin_um"] = pd.cut(
                diameters, [0, 15, 20, 25, np.inf], right=False, labels=DIAMETER_BINS
            )
            if classified["size_bin_um"].isna().any():
                raise ValueError(f"Invalid annotated diameter in {csv_path}")
            classified["field"] = field
            fields.append(classified[["class", "size_bin_um", "field"]])
    return pd.concat(fields, ignore_index=True)


def _count_rows(source_root, series, label, conditions, source_cache):
    if conditions not in source_cache:
        source_cache[conditions] = _read_condition(source_root, conditions)
    objects = source_cache[conditions]
    rows = []
    for size_bin in HEATMAP_COLUMNS:
        selected = objects if size_bin == "All" else objects[objects["size_bin_um"] == size_bin]
        n = len(selected)
        attached = int(selected["class"].eq("attached").sum())
        rows.append({
            "series": series,
            "condition": label,
            "size_bin_um": size_bin,
            "source_conditions": " + ".join(conditions),
            "n_fields": selected["field"].nunique(),
            "n_attached": attached,
            "n_none": n - attached,
            "n_classified": n,
            "pct_attached": 100 * attached / n if n else np.nan,
        })
    return rows


def figure_counts(figure_id, source_root):
    """Produce plotted counts from original field annotations; shared rows are counted once."""
    source_root = Path(source_root)
    conditions = []
    if figure_id == "FigS3i":
        conditions = [
            ("Osmolality", value, (f"{OSM}/{name}",)) for name, value in OSMOLALITIES.items()
        ]
    elif figure_id in ("Fig2f", "FigS2"):
        if figure_id == "FigS2":
            conditions.extend([
                ("DNA dosage", 1, (f"{DNA}/1nM",)),
                ("DNA dosage", 5, SHARED_CONDITION),
            ])
        conditions.extend([
            ("Crowding effect", 10, SHARED_CONDITION),
            ("Crowding effect", 30, (f"{FICOLL}/30g_L",)),
            ("Crowding effect", 60, (f"{FICOLL}/60g_L",)),
        ])
    else:
        raise ValueError(f"Unknown protrusion figure: {figure_id}")
    source_cache = {}
    rows = []
    for series, label, sources in conditions:
        rows.extend(_count_rows(source_root, series, label, sources, source_cache))
    counts = pd.DataFrame(rows)
    if figure_id == "Fig2f":
        fields = counts[counts["size_bin_um"] == "All"].set_index("condition")["n_fields"]
        counts = counts[counts["size_bin_um"] != "All"].copy()
        counts["n_fields_condition"] = counts["condition"].map(fields)
    return counts


def _draw_ficoll_bars(cells):
    fig, axes = plt.subplots(1, 3, figsize=(6.3, 4.05), sharey=True)
    for ax, (dose, group) in zip(axes, cells.groupby("condition", sort=False)):
        percentages = group.set_index("size_bin_um").loc[list(DIAMETER_BINS), "pct_attached"]
        x = range(len(DIAMETER_BINS))
        bar_style = dict(width=0.66, linewidth=0.65, edgecolor="black")
        ax.bar(x, percentages, color="#49c39a", label="Protrusion", **bar_style)
        ax.bar(x, 100 - percentages, bottom=percentages, color="#d9d9d9",
               label="No Protrusion", **bar_style)
        ax.set_title(f"{dose} g/L Ficoll 70", fontsize=10)
        ax.set_xticks(x, DIAMETER_BINS)
        ax.set_xlabel("Diameter (µm)")
        ax.tick_params(length=2.5)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylim(0, 100)
    axes[0].set_yticks([0, 25, 50, 75, 100])
    axes[0].set_ylabel("Vesicles (%)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False)
    fig.subplots_adjust(top=0.84, bottom=0.2, left=0.09, right=0.99, wspace=0.15)
    fig.text(0.54, 0.982, "Crowding agent concentration", ha="center", va="top", fontsize=10)
    axes[0].annotate("", xy=(0.93, 0.93), xytext=(0.15, 0.93),
                     xycoords=fig.transFigure, arrowprops={"arrowstyle": "->", "lw": 0.7})
    return fig


def _draw_heatmap(cells, figure_id):
    panels = list(cells.groupby("series", sort=False))
    row_counts = [group["condition"].nunique() for _, group in panels]
    paired = figure_id == "FigS2"
    fig = plt.figure(figsize=(6.5, 3.95 if paired else 2.9))
    grid = fig.add_gridspec(
        len(panels), 1, height_ratios=row_counts, hspace=0.8,
        left=0.16, right=0.77, bottom=0.15, top=0.90,
    )
    for index, (name, group) in enumerate(panels):
        ax = fig.add_subplot(grid[index])
        matrix_shape = (row_counts[index], len(HEATMAP_COLUMNS))
        values = group["pct_attached"].to_numpy().reshape(matrix_shape)
        counts = group["n_classified"].to_numpy().reshape(matrix_shape)
        mesh = ax.pcolormesh(values, cmap="YlGnBu", vmin=0, vmax=80, shading="flat")
        ax.invert_yaxis()
        ax.set_yticks(np.arange(matrix_shape[0]) + 0.5, labels=group["condition"].unique())
        ax.set_xticks(np.arange(matrix_shape[1]) + 0.5, labels=HEATMAP_COLUMNS)
        ax.set_title(name, loc="left")
        ax.set_ylabel({"Osmolality": "osmolality (mOsm/kg)", "DNA dosage": "mreB-msfGFP DNA (nM)",
                       "Crowding effect": "Ficoll (g/L)"}[name])
        if paired and index == len(panels) - 1:
            ax.set_xlabel("Diameter (µm)")
        ax.axvline(1, color="white", linewidth=2.5)
        ax.tick_params(length=0, pad=3)
        ax.spines[:].set_visible(False)
        for (i, j), pct in np.ndenumerate(values):
            color = "#888888" if counts[i, j] < 30 else ("white" if pct > 45 else "black")
            ax.text(j + 0.5, i + 0.5, f"{pct:.0f}%\n({counts[i, j]})",
                    ha="center", va="center", fontsize=8, linespacing=1, color=color)
    cax = fig.add_axes([0.81, 0.18, 0.02, 0.65])
    bar = fig.colorbar(mesh, cax=cax, ticks=np.arange(0, 81, 10))
    bar.solids.set_rasterized(False)
    bar.outline.set_visible(False)
    cax.set_title("liposomes with protrusions (%)", loc="left", fontsize=8, pad=9)
    return fig


def plot_protrusions(figure_id, repo_root):
    """Write the plotted values and editable SVG to the standardized panel directory."""
    repo_root = Path(repo_root)
    cells = figure_counts(figure_id, repo_root / "data/protrusions")
    out = repo_root / figure_id / f"02_{figure_id}_plot_output"
    out.mkdir(exist_ok=True, parents=True)
    with plt.rc_context({"font.family": "sans-serif", "font.size": 8,
                         "svg.fonttype": "none", "svg.hashsalt": figure_id}):
        fig = _draw_ficoll_bars(cells) if figure_id == "Fig2f" else _draw_heatmap(cells, figure_id)
        fig.savefig(out / f"{figure_id}.svg", bbox_inches="tight", metadata={"Date": None})
        plt.close(fig)
    cells.to_csv(out / f"{figure_id}.csv", index=False, float_format="%.10f")
    return out
