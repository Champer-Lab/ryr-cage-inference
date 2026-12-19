"""Generate the marginal-likelihood evidence comparison plate."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import publication_figure_common as figures
from matplotlib import pyplot as plt


def generate(data_root: Path, output: Path) -> list[figures.FigureRecord]:
    """Generate the evidence forest plot for all available models."""
    models = list(figures.available_models(data_root))
    if not models:
        return []
    evidence = {
        model: figures.load_evidence(data_root, model) for model in models
    }
    base_model = "Simple" if "Simple" in models else models[0]
    base_logz = float(evidence[base_model]["logZ"])
    probabilities = np.exp([evidence[m]["logZ"] - base_logz for m in models])
    probabilities /= probabilities.sum()
    figure, axis = plt.subplots(figsize=(8.8, 4.9), layout="constrained")
    y_positions = np.arange(len(models), dtype=float)
    max_right = 0.0
    for index, model in enumerate(models):
        logz = float(evidence[model]["logZ"])
        mcse = float(evidence[model]["mcse_max_fold"])
        x = logz - base_logz
        double_mcse = 2.0 * mcse
        max_right = max(max_right, x + double_mcse)
        axis.errorbar(
            x,
            y_positions[index],
            xerr=double_mcse,
            fmt=figures.MODEL_MARKERS[model],
            color=figures.MODEL_COLORS[model],
            ecolor=figures.MODEL_COLORS[model],
            elinewidth=1.5,
            capsize=3.5,
            capthick=1.2,
            markersize=8.0,
            markeredgecolor=figures.WHITE,
            markeredgewidth=1.0,
            zorder=4,
        )
        label = "reference" if model == base_model else f"{x:.2f}"
        axis.text(
            x + double_mcse + 0.55,
            y_positions[index],
            label,
            ha="left",
            va="center",
            fontsize=10,
            color=figures.BLACK,
        )
    axis.axvline(0, color=figures.BLACK, linestyle="--", linewidth=1.0, zorder=1)
    axis.set_yticks(
        y_positions,
        [
            f"{figures.MODEL_DISPLAY[model]}\n"
            f"P = {float(probabilities[index]) * 100:.1f}%"
            if float(probabilities[index]) >= 0.001
            else f"{figures.MODEL_DISPLAY[model]}\nP < 0.1%"
            for index, model in enumerate(models)
        ],
    )
    axis.set_ylim(-0.55, len(models) - 0.45)
    axis.set_xlim(-1.5, max_right + 4.7)
    axis.set_xlabel(
        f"log Bayes factor relative to {figures.MODEL_DISPLAY[base_model]}"
    )
    axis.text(
        0.99,
        0.02,
        "Horizontal bars: ±2 MCSE\nP: equal-prior posterior probabilities",
        transform=axis.transAxes,
        ha="right",
        va="bottom",
        fontsize=9.5,
        color="#5B6F83",
    )
    figures.polish(axis, grid_axis="x")
    figures.save_figure(figure, output, "comparison", "evidence_comparison")
    return [
        figures.FigureRecord(
            "evidence_comparison",
            "comparison",
            ";".join(
                str(figures.model_dir(data_root, model) / "evidence.json")
                for model in models
            ),
            "redrawn_from_fresh_evidence",
            True,
        )
    ]


if __name__ == "__main__":
    figures.run_single_figure_cli(generate)
