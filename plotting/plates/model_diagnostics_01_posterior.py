"""Generate publication posterior marginal plots for every model."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import publication_figure_common as figures
from matplotlib import pyplot as plt


def generate_model(
    data_root: Path, output: Path, model: str
) -> figures.FigureRecord:
    """Generate the posterior-marginal plate for one model."""
    summary = figures.load_summary(data_root, model)
    values, _, _, _, _ = figures.load_posterior_chains(data_root, model)
    flat = values.reshape(-1, values.shape[-1])
    parameters = summary["parameters"]
    n_parameters = len(parameters)
    n_rows = (n_parameters + 1) // 2
    figure = plt.figure(
        figsize=(10.8, 2.35 * n_rows + 0.35),
        layout="constrained",
    )
    grid = figure.add_gridspec(n_rows, 2)
    used_axes = []
    for j, parameter in enumerate(parameters):
        row, col = divmod(j, 2)
        axis = figure.add_subplot(grid[row, col])
        used_axes.append(axis)
        draws = flat[:, j]
        axis.hist(
            draws,
            bins=55,
            density=True,
            color=figures.LIGHT_BLUE,
            edgecolor=figures.DARK_BLUE,
            linewidth=0.55,
        )
        axis.axvline(parameter["median"], color=figures.BLACK, linewidth=1.5, zorder=4)
        for quantile in (parameter["q025"], parameter["q975"]):
            axis.axvline(
                quantile,
                color=figures.DARK_BLUE,
                linestyle="--",
                linewidth=1.0,
                zorder=4,
            )
        label = figures.parameter_label(parameter["parameter"], summary)
        axis.set_title(label, pad=7)
        axis.text(
            0.97,
            0.95,
            f"{parameter['median']:.3f} [{parameter['q025']:.3f}, {parameter['q975']:.3f}]",
            transform=axis.transAxes,
            ha="right",
            va="top",
            fontsize=9.2,
            color="#334759",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.98, "pad": 1.8},
            zorder=6,
        )
        axis.set_ylabel("Posterior density" if col == 0 else "")
        if row == n_rows - 1:
            axis.set_xlabel("Parameter value")
        figures.polish(axis, grid_axis="y")
    record = figures.save_figure(
        figure,
        output,
        model,
        "posterior",
        panel_axes=used_axes,
        panel_labels=[chr(ord("A") + i) for i in range(len(used_axes))],
        panel_x=-0.13,
        panel_y=1.07,
    )
    return figures.FigureRecord(
        record.name,
        record.category,
        str(figures.model_dir(data_root, model) / "summary.json"),
        "redrawn_from_fresh_posterior",
        True,
    )


def generate(data_root: Path, output: Path) -> list[figures.FigureRecord]:
    """Generate posterior plates for all available models."""
    return [
        generate_model(data_root, output, model)
        for model in figures.available_models(data_root)
    ]


if __name__ == "__main__":
    figures.run_single_figure_cli(generate)
