"""Generate model-comparison RMSE trajectories across generations."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import publication_figure_common as figures
from matplotlib import pyplot as plt


def _period_rmse(data_root: Path, model: str) -> list[float]:
    path = figures.model_dir(data_root, model) / "pointwise_residuals.csv"
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    values = []
    for generation in range(1, 13):
        residual = np.array(
            [
                float(row["residual"])
                for row in rows
                if int(row["generation"]) == generation
            ],
            dtype=float,
        )
        values.append(float(np.sqrt(np.mean(residual**2))))
    return values


def generate(data_root: Path, output: Path) -> list[figures.FigureRecord]:
    """Generate the RMSE-by-generation plate."""
    models = list(figures.available_models(data_root))
    if not models:
        return []
    figure, axis = plt.subplots(figsize=(9.8, 5.1), layout="constrained")
    generations = np.arange(1, 13)
    for model in models:
        values = _period_rmse(data_root, model)
        axis.plot(
            generations,
            values,
            color=figures.MODEL_COLORS[model],
            linestyle=figures.MODEL_LINESTYLES[model],
            marker=figures.MODEL_MARKERS[model],
            markersize=5.2,
            linewidth=1.8,
            label=figures.MODEL_DISPLAY[model],
            zorder=3,
        )
    axis.set_xticks(generations)
    axis.set_xlim(0.7, 12.3)
    axis.set_ylim(bottom=0)
    axis.set_xlabel("Generation")
    axis.set_ylabel("RMSE (frequency units)")
    figures.polish(axis, grid_axis="both")
    figure.legend(
        handles=axis.get_lines(),
        loc="outside upper center",
        ncol=4,
        frameon=False,
        columnspacing=1.5,
        handlelength=2.3,
    )
    figures.save_figure(figure, output, "comparison", "RMSE_by_generation")
    return [
        figures.FigureRecord(
            "RMSE_by_generation",
            "comparison",
            ";".join(
                str(figures.model_dir(data_root, model) / "pointwise_residuals.csv")
                for model in models
            ),
            "redrawn_from_fresh_posterior_predictive",
            True,
        )
    ]


if __name__ == "__main__":
    figures.run_single_figure_cli(generate)
