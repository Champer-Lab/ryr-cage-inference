"""Generate a merged four-panel posterior-predictive trajectory plate per model.

This matches the merged Figure S3 / S8 layout used in the 2026-12-14
manuscript revision: Cas9 and gRNA carrier frequencies plus
RyR^I4755 and RyR^Resistance allele frequencies in a 2x2 panel, with all six
cages overlaid and one shared four-entry legend.
"""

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
    """Generate the merged predictive-trajectory plate for one model."""
    payload = figures.load_predictive(data_root, model)
    latent = np.asarray(payload["latent"])
    truth = np.asarray(payload["truth"])
    figure, axes = plt.subplots(
        2,
        2,
        figsize=(11.2, 7.6),
        layout="constrained",
        squeeze=False,
    )
    used_axes = []
    for j, (_, observable_label, y_label) in enumerate(figures.OBSERVABLES):
        row, col = divmod(j, 2)
        axis = axes[row, col]
        used_axes.append(axis)
        # Faint simulated trajectories: 20 draws per cage, all cages overlaid.
        for cage in range(6):
            drive = cage < 3
            simulated_color = figures.LIGHT_BLUE if drive else "#B7C0C9"
            simulated_style = "-" if drive else "--"
            for replicate in range(latent.shape[0]):
                axis.plot(
                    np.arange(13),
                    latent[replicate, cage, :, j],
                    color=simulated_color,
                    linestyle=simulated_style,
                    linewidth=0.58,
                    alpha=0.36,
                    zorder=1,
                )
        # Observed trajectories: solid blue for drive cages, dashed dark for controls.
        for cage in range(6):
            drive = cage < 3
            mask = np.isfinite(truth[cage, :, j])
            if not mask.any():
                continue
            axis.plot(
                np.arange(13)[mask],
                truth[cage, mask, j],
                color=figures.DARK_BLUE if drive else "#333333",
                linestyle="-" if drive else "--",
                linewidth=1.35,
                marker="o",
                markersize=3.0,
                markerfacecolor=figures.DARK_BLUE if drive else "#333333",
                markeredgewidth=0,
                zorder=3,
            )
        axis.set_title(observable_label, pad=6, fontsize=12.5)
        axis.set_xlabel("Generation")
        if col == 0:
            axis.set_ylabel(y_label)
        axis.set_xlim(-0.3, 12.3)
        axis.set_ylim(-0.02, 1.03)
        axis.set_xticks(range(0, 13, 2))
        figures.polish(axis, grid_axis="y")
    handles = [
        figures.Line2D(
            [],
            [],
            color=figures.DARK_BLUE,
            marker="o",
            markersize=5.0,
            linewidth=1.35,
            label="Drive observed",
        ),
        figures.Line2D(
            [],
            [],
            color=figures.LIGHT_BLUE,
            linewidth=1.35,
            label="Drive simulated",
        ),
        figures.Line2D(
            [],
            [],
            color="#333333",
            linestyle="--",
            marker="o",
            markersize=5.0,
            linewidth=1.35,
            label="Control observed",
        ),
        figures.Line2D(
            [],
            [],
            color="#B7C0C9",
            linestyle="--",
            linewidth=1.35,
            label="Control simulated",
        ),
    ]
    figure.legend(
        handles=handles,
        loc="outside lower center",
        ncol=4,
        frameon=False,
    )
    record = figures.save_figure(
        figure,
        output,
        model,
        "predictive_trajectories",
        panel_axes=used_axes,
        panel_labels=["A", "B", "C", "D"],
        panel_x=-0.12,
        panel_y=1.06,
    )
    return figures.FigureRecord(
        record.name,
        record.category,
        str(figures.model_dir(data_root, model) / "predictive.npz"),
        "redrawn_from_fresh_posterior_predictive",
        True,
    )


def generate(data_root: Path, output: Path) -> list[figures.FigureRecord]:
    """Generate one merged predictive-trajectory plate per available model."""
    return [
        generate_model(data_root, output, model)
        for model in figures.available_models(data_root)
    ]


if __name__ == "__main__":
    figures.run_single_figure_cli(generate)
