"""Generate grouped predictive-error comparisons across models."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import publication_figure_common as figures
from matplotlib import pyplot as plt
from matplotlib.patches import Patch


def _load_residuals(data_root: Path, model: str) -> list[dict[str, str]]:
    path = figures.model_dir(data_root, model) / "pointwise_residuals.csv"
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def generate(data_root: Path, output: Path) -> list[figures.FigureRecord]:
    """Generate the RMSE/MAE comparison plate."""
    models = list(figures.available_models(data_root))
    if not models:
        return []
    metric_rows = {model: _load_residuals(data_root, model) for model in models}
    figure, axes = plt.subplots(1, 2, figsize=(10.8, 4.8), layout="constrained")
    positions = np.arange(len(models), dtype=float)
    width = 0.34
    max_value = 0.0
    for panel_index, (period, generations) in enumerate(
        (("G1-G12", range(1, 13)), ("G2-G12", range(2, 13)))
    ):
        axis = axes[panel_index]
        rmse_values = []
        mae_values = []
        for model in models:
            rows = metric_rows[model]
            residual = np.array(
                [
                    float(row["residual"])
                    for row in rows
                    if int(row["generation"]) in generations
                ],
                dtype=float,
            )
            rmse_values.append(float(np.sqrt(np.mean(residual**2))))
            mae_values.append(float(np.mean(np.abs(residual))))
        max_value = max(max_value, max(rmse_values), max(mae_values))
        bars_rmse = axis.bar(
            positions - width / 2,
            rmse_values,
            width,
            color=figures.BLUE,
            edgecolor=figures.DARK_BLUE,
            linewidth=0.6,
            label="RMSE",
            zorder=3,
        )
        bars_mae = axis.bar(
            positions + width / 2,
            mae_values,
            width,
            color=figures.LIGHT_BLUE,
            edgecolor=figures.DARK_BLUE,
            linewidth=0.7,
            hatch="///",
            label="MAE",
            zorder=3,
        )
        for bars in (bars_rmse, bars_mae):
            for bar in bars:
                height = float(bar.get_height())
                axis.text(
                    bar.get_x() + bar.get_width() / 2,
                    height,
                    f"{height:.3f}",
                    ha="center",
                    va="bottom",
                    fontsize=8.4,
                    color="#334759",
                )
        axis.set_xticks(
            positions,
            [figures.MODEL_DISPLAY[model] for model in models],
        )
        axis.set_title(period.replace("-", "\N{EN DASH}"))
        if panel_index == 0:
            axis.set_ylabel("Prediction error (frequency units)")
        figures.polish(axis, grid_axis="y")
    axes[0].set_ylim(0, max_value * 1.18)
    axes[1].set_ylim(0, max_value * 1.18)
    axes[0].legend(
        handles=[
            Patch(facecolor=figures.BLUE, edgecolor=figures.DARK_BLUE, label="RMSE"),
            Patch(
                facecolor=figures.LIGHT_BLUE,
                edgecolor=figures.DARK_BLUE,
                hatch="///",
                label="MAE",
            ),
        ],
        frameon=False,
        loc="upper right",
    )
    figures.save_figure(
        figure,
        output,
        "comparison",
        "prediction_error_comparison",
        panel_axes=axes,
        panel_labels=["A", "B"],
        panel_x=-0.11,
        panel_y=1.08,
    )
    return [
        figures.FigureRecord(
            "prediction_error_comparison",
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
