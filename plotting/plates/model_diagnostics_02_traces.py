"""Generate publication trace plots for every model."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import publication_figure_common as figures
from matplotlib import pyplot as plt


def generate_model(
    data_root: Path, output: Path, model: str
) -> figures.FigureRecord:
    """Generate the trace plate for one model."""
    summary = figures.load_summary(data_root, model)
    values, burnin, _, _, _ = figures.load_posterior_chains(data_root, model)
    parameters = summary["parameters"]
    n_parameters = len(parameters)
    n_rows = (n_parameters + 1) // 2
    figure = plt.figure(
        figsize=(10.8, 2.25 * n_rows + 0.5),
        layout="constrained",
    )
    grid = figure.add_gridspec(n_rows, 2)
    used_axes = []
    for j, parameter in enumerate(parameters):
        row, col = divmod(j, 2)
        axis = figure.add_subplot(grid[row, col])
        used_axes.append(axis)
        for chain_index in range(values.shape[0]):
            chain = values[chain_index, :, j]
            step = max(1, len(chain) // 2500)
            x = burnin[chain_index] + np.arange(1, len(chain) + 1)
            axis.plot(
                x[::step],
                chain[::step],
                color=figures.CHAIN_COLORS[chain_index],
                linestyle=figures.CHAIN_LINESTYLES[chain_index],
                linewidth=0.62,
                alpha=0.72,
            )
        axis.set_title(
            figures.parameter_label(parameter["parameter"], summary),
            pad=6,
        )
        axis.set_ylabel("Parameter value" if col == 0 else "")
        if row == n_rows - 1:
            axis.set_xlabel("Saved iteration")
        figures.polish(axis, grid_axis="y")
    figure.legend(
        handles=figures.chain_legend_handles(),
        loc="outside lower center",
        ncol=3,
        frameon=False,
    )
    record = figures.save_figure(
        figure,
        output,
        model,
        "traces",
        panel_axes=used_axes,
        panel_labels=[chr(ord("A") + i) for i in range(len(used_axes))],
        panel_x=-0.13,
        panel_y=1.07,
    )
    return figures.FigureRecord(
        record.name,
        record.category,
        str(figures.model_dir(data_root, model) / "posterior_chains.npz"),
        "redrawn_from_fresh_posterior",
        True,
    )


def generate(data_root: Path, output: Path) -> list[figures.FigureRecord]:
    """Generate trace plates for all available models."""
    return [
        generate_model(data_root, output, model)
        for model in figures.available_models(data_root)
    ]


if __name__ == "__main__":
    figures.run_single_figure_cli(generate)
