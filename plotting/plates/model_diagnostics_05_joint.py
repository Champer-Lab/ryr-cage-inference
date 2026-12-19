"""Generate selected joint posterior density panels for every model."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import publication_figure_common as figures
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap


def _selected_pairs(model: str, index: dict[str, int]) -> list[tuple[int, int]]:
    pairs = [
        (
            index["RYR_I_per_copy_fitness"],
            index["parental_contribution_ratio_rho"],
        ),
        (
            index["gRNA_D_per_copy_fitness"],
            index["RYR_I_per_copy_fitness"],
        ),
    ]
    if "background_B_carrier_fitness" in index:
        pairs.append(
            (
                index["RYR_I_per_copy_fitness"],
                index["background_B_carrier_fitness"],
            )
        )
    if model == "G0-separate":
        pairs.append(
            (
                index["RYR_I_per_copy_fitness"],
                index["shared_all_cages_G0_gRNA_carrier_factor"],
            )
        )
    if model == "G0+Bdom":
        pairs.append(
            (
                index["shared_all_cages_G0_gRNA_carrier_factor"],
                index["background_B_carrier_fitness"],
            )
        )
    return pairs


def generate_model(
    data_root: Path, output: Path, model: str
) -> figures.FigureRecord:
    """Generate the selected joint-distribution plate for one model."""
    summary = figures.load_summary(data_root, model)
    values, _, _, parameters, _ = figures.load_posterior_chains(data_root, model)
    names = [str(item) for item in parameters]
    index = {name: i for i, name in enumerate(names)}
    flat = values.reshape(-1, values.shape[-1])
    pairs = _selected_pairs(model, index)
    cols = min(2, len(pairs))
    rows = (len(pairs) + cols - 1) // cols
    figure = plt.figure(
        figsize=(6.2 * cols, 4.6 * rows),
        layout="constrained",
    )
    grid = figure.add_gridspec(rows, cols)
    cmap = LinearSegmentedColormap.from_list(
        "ryr_hexbin",
        ["#FFFFFF", "#D9EBF8", "#8EC4E3", "#3C8AC3", "#174A7D"],
    )
    used_axes = []
    for panel_index, (i, j) in enumerate(pairs):
        row, col = divmod(panel_index, cols)
        axis = figure.add_subplot(grid[row, col])
        used_axes.append(axis)
        x = flat[:, i]
        y = flat[:, j]
        hexbin = axis.hexbin(
            x,
            y,
            gridsize=52,
            mincnt=1,
            bins="log",
            cmap=cmap,
            linewidths=0.0,
        )
        r = float(np.corrcoef(x, y)[0, 1])
        axis.text(
            0.035,
            0.955,
            f"r = {r:.2f}",
            transform=axis.transAxes,
            ha="left",
            va="top",
            fontsize=10,
            color=figures.BLACK,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.82, "pad": 2},
        )
        axis.set_xlabel(figures.parameter_label(names[i], summary))
        axis.set_ylabel(figures.parameter_label(names[j], summary))
        figures.polish(axis, grid_axis="both")
        colorbar = figure.colorbar(
            hexbin,
            ax=axis,
            fraction=0.05,
            pad=0.02,
            shrink=0.9,
        )
        colorbar.set_label("Draws per bin", labelpad=7, fontsize=10)
        colorbar.ax.tick_params(labelsize=8.5, length=2.5)
        colorbar.outline.set_visible(False)
    record = figures.save_figure(
        figure,
        output,
        model,
        "joint",
        panel_axes=used_axes,
        panel_labels=[chr(ord("A") + i) for i in range(len(used_axes))],
        panel_x=-0.19,
        panel_y=1.045,
    )
    return figures.FigureRecord(
        record.name,
        record.category,
        str(figures.model_dir(data_root, model) / "posterior_chains.npz"),
        "redrawn_from_fresh_posterior",
        True,
    )


def generate(data_root: Path, output: Path) -> list[figures.FigureRecord]:
    """Generate joint-posterior plates for all available models."""
    return [
        generate_model(data_root, output, model)
        for model in figures.available_models(data_root)
    ]


if __name__ == "__main__":
    figures.run_single_figure_cli(generate)
