"""Static figures for CVTYP."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.core.cvtyp_contracts import CvtypEvaluationReport

FIGURE_FILES: tuple[str, ...] = ("cvtyp_split_accuracy.png", "cvtyp_nearest_neighbour.png", "cvtyp_area_class_mix.png")


def _finish(axis, title: str) -> None:
    """Shared styling."""
    axis.set_title(title, loc="left", fontweight="bold", color="#111827", fontsize=10)
    axis.grid(axis="y", color="#E2E8F0", linewidth=0.8)
    axis.set_axisbelow(True)
    axis.spines[["top", "right"]].set_visible(False)


def plot_split_accuracy(report: CvtypEvaluationReport, area_class: pd.DataFrame) -> plt.Figure:
    """LightGBM accuracy: random split, benchmark split, each area held out."""
    labels = [*report.split_df["split"], *[f"{a}\nheld out" for a in report.area_df["held_out_area"]]]
    values = [*report.split_df["accuracy_pct"], *report.area_df["accuracy_pct"]]
    colors = ["#94A3B8", "#64748B", *["#BE123C"] * len(report.area_df)]
    fig, axis = plt.subplots(figsize=(10, 4.4), facecolor="#F8FAFC")
    bars = axis.bar([label.replace(": ", ":\n") for label in labels], values, color=colors)
    axis.bar_label(bars, fmt="%.1f%%", fontsize=8)
    axis.set_ylabel("LightGBM accuracy (%)")
    axis.set_ylim(0, 100)
    axis.tick_params(axis="x", labelsize=8)
    _finish(axis, "88% when test cells sit next to training cells; 41 to 58% on a wilderness area never seen")
    return fig


def plot_nearest_neighbour(report: CvtypEvaluationReport, area_class: pd.DataFrame) -> plt.Figure:
    """1-NN accuracy: copying the most similar training cell."""
    table = report.neighbour_df
    fig, axis = plt.subplots(figsize=(9, 4.2), facecolor="#F8FAFC")
    colors = ["#0F766E" if s.startswith("Random") else "#BE123C" for s in table["split"]]
    bars = axis.bar(table["split"].str.replace(" held out", "\nheld out"), table["nearest_neighbour_accuracy_pct"], color=colors)
    axis.bar_label(bars, fmt="%.1f%%", fontsize=8)
    axis.set_ylabel("1-nearest-neighbour accuracy (%)")
    axis.set_ylim(0, 100)
    axis.tick_params(axis="x", labelsize=8)
    lightgbm = float(report.split_df["accuracy_pct"].iloc[0])
    nearest = float(table["nearest_neighbour_accuracy_pct"].iloc[0])
    _finish(axis, f"On a random split, copying the closest training cell scores {nearest:.1f}% (LightGBM: {lightgbm:.1f}%)")
    return fig


def plot_area_class_mix(report: CvtypEvaluationReport, area_class: pd.DataFrame) -> plt.Figure:
    """Share of each cover type in each area."""
    table = area_class.set_index("area")
    shares = table.div(table.sum(axis=1), axis=0) * 100
    palette = ["#1D4ED8", "#0F766E", "#D97706", "#BE123C", "#A855F7", "#64748B", "#111827"]
    fig, axis = plt.subplots(figsize=(9, 4.2), facecolor="#F8FAFC")
    left = pd.Series(0.0, index=shares.index)
    for column, color in zip(shares.columns, palette):
        axis.barh(shares.index, shares[column], left=left, color=color, label=column)
        left += shares[column]
    axis.set_xlabel("Share of the area's cells (%)")
    axis.legend(frameon=False, fontsize=7, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.18))
    axis.invert_yaxis()
    _finish(axis, "Each area has its own forest: Cottonwood/Willow grows only in Cache la Poudre")
    return fig


def render_cvtyp_figures(report: CvtypEvaluationReport, area_class: pd.DataFrame, images_dir: Path) -> list[Path]:
    """Write the three figures."""
    images_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, builder in zip(FIGURE_FILES, (plot_split_accuracy, plot_nearest_neighbour, plot_area_class_mix)):
        fig = builder(report, area_class)
        fig.tight_layout()
        fig.savefig(images_dir / name, dpi=200, facecolor=fig.get_facecolor())
        plt.close(fig)
        paths.append(images_dir / name)
    return paths
