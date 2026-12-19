"""Generate a compact convergence-diagnostics summary across models."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import publication_figure_common as figures
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch


def generate(data_root: Path, output: Path) -> list[figures.FigureRecord]:
    """Generate the ESS-threshold and R-hat summary plate."""
    models = list(figures.available_models(data_root))
    if not models:
        return []
    summaries = {
        model: figures.load_summary(data_root, model) for model in models
    }
    figure, axes = plt.subplots(1, 2, figsize=(11.8, 4.9), layout="constrained")
    y_positions = np.arange(len(models), dtype=float)
    bulk = [float(summaries[model]["min_bulk_ess"]) for model in models]
    tail = [float(summaries[model]["min_tail_ess"]) for model in models]
    max_rhat = [float(summaries[model]["max_rhat"]) for model in models]
    bar_height = 0.34
    axis_ess = axes[0]
    axis_ess.barh(
        y_positions + bar_height / 2,
        bulk,
        height=bar_height,
        color=figures.BLUE,
        edgecolor=figures.DARK_BLUE,
        linewidth=0.6,
        label="Minimum bulk ESS",
        zorder=3,
    )
    axis_ess.barh(
        y_positions - bar_height / 2,
        tail,
        height=bar_height,
        color=figures.LIGHT_BLUE,
        edgecolor=figures.DARK_BLUE,
        linewidth=0.6,
        hatch="///",
        label="Minimum tail ESS",
        zorder=3,
    )
    for y, value in zip(y_positions, bulk, strict=True):
        axis_ess.text(
            value + 40,
            y + bar_height / 2,
            f"{value:,.0f}",
            ha="left",
            va="center",
            fontsize=9.0,
            color="#334759",
        )
    for y, value in zip(y_positions, tail, strict=True):
        axis_ess.text(
            value + 40,
            y - bar_height / 2,
            f"{value:,.0f}",
            ha="left",
            va="center",
            fontsize=9.0,
            color="#334759",
        )
    axis_ess.axvline(
        figures.ESS_THRESHOLD_PRIMARY,
        color=figures.BLACK,
        linestyle="--",
        linewidth=1.1,
        zorder=4,
    )
    axis_ess.set_yticks(
        y_positions,
        [figures.MODEL_DISPLAY[model] for model in models],
    )
    axis_ess.set_ylim(-0.55, len(models) - 0.45)
    axis_ess.set_xlim(0, max(max(bulk), max(tail)) * 1.25)
    axis_ess.set_xlabel("Minimum effective sample size")
    axis_ess.legend(
        handles=[
            Patch(
                facecolor=figures.BLUE,
                edgecolor=figures.DARK_BLUE,
                label="Bulk ESS",
            ),
            Patch(
                facecolor=figures.LIGHT_BLUE,
                edgecolor=figures.DARK_BLUE,
                hatch="///",
                label="Tail ESS",
            ),
            Line2D(
                [],
                [],
                color=figures.BLACK,
                linestyle="--",
                linewidth=1.1,
                label="Threshold 1,000",
            ),
        ],
        frameon=False,
        loc="upper right",
        fontsize=9.3,
    )
    figures.polish(axis_ess, grid_axis="x")

    axis_rhat = axes[1]
    for index, model in enumerate(models):
        axis_rhat.hlines(
            y_positions[index],
            1.0,
            max_rhat[index],
            color=figures.MODEL_COLORS[model],
            linewidth=1.7,
            zorder=3,
        )
        axis_rhat.plot(
            max_rhat[index],
            y_positions[index],
            marker=figures.MODEL_MARKERS[model],
            markersize=7.5,
            markerfacecolor=figures.MODEL_COLORS[model],
            markeredgecolor=figures.WHITE,
            markeredgewidth=0.9,
            linestyle="none",
            zorder=4,
        )
        axis_rhat.text(
            max_rhat[index] + 0.00022,
            y_positions[index],
            f"{max_rhat[index]:.4f}",
            ha="left",
            va="center",
            fontsize=9.0,
            color="#334759",
        )
    axis_rhat.axvline(
        figures.RHAT_THRESHOLD,
        color=figures.BLACK,
        linestyle="--",
        linewidth=1.1,
        zorder=1,
    )
    axis_rhat.set_yticks(
        y_positions,
        [figures.MODEL_DISPLAY[model] for model in models],
    )
    axis_rhat.set_ylim(-0.55, len(models) - 0.45)
    axis_rhat.set_xlim(0.9998, figures.RHAT_THRESHOLD + 0.0015)
    axis_rhat.set_xlabel("Maximum rank-normalized R-hat")
    axis_rhat.text(
        figures.RHAT_THRESHOLD,
        len(models) - 0.42,
        " threshold 1.01",
        ha="left",
        va="center",
        fontsize=9.2,
        color="#43586C",
    )
    figures.polish(axis_rhat, grid_axis="x")
    figures.save_figure(
        figure,
        output,
        "diagnostics",
        "diagnostics_summary",
        panel_axes=axes,
        panel_labels=["A", "B"],
        panel_x=-0.11,
        panel_y=1.09,
    )
    return [
        figures.FigureRecord(
            "diagnostics_summary",
            "diagnostics",
            ";".join(
                str(figures.model_dir(data_root, model) / "summary.json")
                for model in models
            ),
            "redrawn_from_fresh_diagnostics",
            True,
        )
    ]


if __name__ == "__main__":
    figures.run_single_figure_cli(generate)
