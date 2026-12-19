"""Generate publication posterior-correlation heatmaps for every model."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import publication_figure_common as figures
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap


def generate_model(
    data_root: Path, output: Path, model: str
) -> figures.FigureRecord:
    """Generate the correlation heatmap for one model."""
    summary = figures.load_summary(data_root, model)
    parameters, correlation = figures.load_correlation(data_root, model)
    labels = [figures.parameter_tick_label(name, summary) for name in parameters]
    cmap = LinearSegmentedColormap.from_list(
        "ryr_correlation",
        ["#1C5E99", "#70AED9", "#FFFFFF", "#F1B18A", "#B84B00"],
    )
    figure, axis = plt.subplots(figsize=(8.5, 7.6), layout="constrained")
    image = axis.imshow(
        correlation,
        vmin=-1,
        vmax=1,
        cmap=cmap,
        origin="upper",
        aspect="equal",
    )
    n = len(parameters)
    axis.set_xticks(range(n), labels, rotation=38, ha="right", rotation_mode="anchor")
    axis.set_yticks(range(n), labels)
    axis.tick_params(axis="both", length=0, pad=5)
    for spine in axis.spines.values():
        spine.set_visible(False)
    for i in range(n):
        for j in range(n):
            value = correlation[i, j]
            axis.text(
                j,
                i,
                f"{value:.2f}",
                ha="center",
                va="center",
                fontsize=9.0,
                color=figures.WHITE if abs(value) > 0.58 else figures.BLACK,
            )
    colorbar = figure.colorbar(image, ax=axis, shrink=0.82, pad=0.035, fraction=0.046)
    colorbar.set_label("Pearson correlation", labelpad=9)
    colorbar.ax.tick_params(labelsize=9.5, length=3)
    colorbar.outline.set_visible(False)
    figures.save_figure(figure, output, model, "correlation")
    return figures.FigureRecord(
        "correlation",
        model,
        str(figures.model_dir(data_root, model) / "correlation.json"),
        "redrawn_from_fresh_posterior",
        True,
    )


def generate(data_root: Path, output: Path) -> list[figures.FigureRecord]:
    """Generate correlation plates for all available models."""
    return [
        generate_model(data_root, output, model)
        for model in figures.available_models(data_root)
    ]


if __name__ == "__main__":
    figures.run_single_figure_cli(generate)
