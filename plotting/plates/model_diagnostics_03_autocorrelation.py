"""Generate publication autocorrelation diagnostics for every model."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import publication_figure_common as figures
from matplotlib import pyplot as plt


def _autocorrelation(x: np.ndarray, max_lag: int) -> np.ndarray:
    """Compute normalized sample autocorrelation by zero-padded FFT."""
    centered = x - x.mean()
    size = 1 << (2 * len(centered) - 1).bit_length()
    spectrum = np.fft.rfft(centered, n=size)
    ac = np.fft.irfft(spectrum * np.conjugate(spectrum))[: len(centered)]
    return ac[: max_lag + 1] / ac[0] if ac[0] > 0 else ac[: max_lag + 1]


def generate_model(
    data_root: Path, output: Path, model: str
) -> figures.FigureRecord:
    """Generate the autocorrelation plate for one model."""
    summary = figures.load_summary(data_root, model)
    values, _, _, _, _ = figures.load_posterior_chains(data_root, model)
    parameters = summary["parameters"]
    n_parameters = len(parameters)
    max_lag = 500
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
            ac = _autocorrelation(values[chain_index, :, j], max_lag)
            axis.plot(
                np.arange(len(ac)),
                ac,
                color=figures.CHAIN_COLORS[chain_index],
                linestyle=figures.CHAIN_LINESTYLES[chain_index],
                linewidth=1.0,
                alpha=0.9,
            )
        axis.axhline(0, color=figures.GREY, linewidth=0.8)
        axis.set_xlim(0, max_lag)
        axis.set_ylim(-0.12, 1.04)
        axis.set_title(
            figures.parameter_label(parameter["parameter"], summary),
            pad=6,
        )
        axis.set_ylabel("Autocorrelation" if col == 0 else "")
        if row == n_rows - 1:
            axis.set_xlabel("Lag (saved iterations)")
        figures.polish(axis, grid_axis="both")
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
        "acf",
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
    """Generate autocorrelation plates for all available models."""
    return [
        generate_model(data_root, output, model)
        for model in figures.available_models(data_root)
    ]


if __name__ == "__main__":
    figures.run_single_figure_cli(generate)
