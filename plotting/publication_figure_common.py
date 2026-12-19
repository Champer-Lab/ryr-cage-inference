"""Shared plotting utilities for the independent publication-figure plates.

This module contains only shared style, persistence, data-loading and
statistical helpers. Figure-specific layout and annotations belong in the
corresponding ``plates/*.py`` script.
"""

from __future__ import annotations

import argparse
import json
import string
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_ROOT = REPO_ROOT / "figures"

MODEL_ORDER = ("Simple", "G0-separate", "Bdom", "G0+Bdom")
MODEL_DISPLAY = {
    "Simple": "Simple",
    "G0-separate": r"G$_0$-separate",
    "Bdom": "Bdom",
    "G0+Bdom": r"G$_0$+Bdom",
}

# Restrained, colour-blind-friendly palette shared across all plates.
BLUE = "#2878B5"
DARK_BLUE = "#1C5E99"
LIGHT_BLUE = "#A8CFE8"
ORANGE = "#D95F02"
DARK_ORANGE = "#9D4500"
LIGHT_ORANGE = "#F0C2A1"
GREEN = "#2A9D8F"
PURPLE = "#7A5195"
GREY = "#8C9599"
LIGHT_GREY = "#DCE3EA"
BLACK = "#222222"
WHITE = "#FFFFFF"

MODEL_COLORS = {
    "Simple": PURPLE,
    "G0-separate": BLUE,
    "Bdom": ORANGE,
    "G0+Bdom": GREEN,
}
MODEL_MARKERS = {
    "Simple": "o",
    "G0-separate": "s",
    "Bdom": "^",
    "G0+Bdom": "D",
}
MODEL_LINESTYLES: dict[str, Any] = {
    "Simple": ":",
    "G0-separate": "--",
    "Bdom": "-.",
    "G0+Bdom": "-",
}
CHAIN_COLORS = (BLUE, ORANGE, GREEN)
CHAIN_LINESTYLES: tuple[Any, ...] = ("-", "--", "-.")
OBSERVABLES = (
    ("Cas9", "Cas9", "Carrier frequency"),
    ("gRNA", "gRNA", "Carrier frequency"),
    ("RYR_I", r"RyR$^{I4755}$", "Allele frequency"),
    ("RYR_R", r"RyR$^{Resistance}$", "Allele frequency"),
)

PARAMETER_LABELS = {
    "Cas9_C_per_copy_fitness": r"Cas9 per-copy fitness ($f_C$)",
    "gRNA_D_per_copy_fitness": r"gRNA per-copy fitness ($f_D$)",
    "RYR_I_per_copy_fitness": r"RyR$^{I4755}$ per-copy fitness ($f_I$)",
    "parental_contribution_ratio_rho": r"Parental contribution ratio ($\rho$)",
    "embryo_gRNA_WT_to_R": r"gRNA embryo resistance ($e_D$)",
    "embryo_RYR_WT_to_R": r"RyR embryo resistance ($e_Y$)",
    "shared_all_cages_G0_gRNA_carrier_factor": r"G0 release fitness multiplier ($a$)",
    "background_B_carrier_fitness": r"Background B-carrier fitness ($b$)",
    "background_B_per_copy_fitness": r"Background B per-copy fitness",
    "background_Bb_fitness": r"Background Bb fitness",
    "RYR_WT_I_fitness": "RYR WT/I fitness",
    "RYR_I_I_fitness": "RYR I/I fitness",
}

PARAMETER_TICK_LABELS = {
    "Cas9_C_per_copy_fitness": "Cas9\n($f_C$)",
    "gRNA_D_per_copy_fitness": "gRNA\n($f_D$)",
    "RYR_I_per_copy_fitness": "RyR$^{I4755}$\n($f_I$)",
    "parental_contribution_ratio_rho": "Contribution\n($\\rho$)",
    "embryo_gRNA_WT_to_R": "gRNA ER\n($e_D$)",
    "embryo_RYR_WT_to_R": "RyR ER\n($e_Y$)",
    "shared_all_cages_G0_gRNA_carrier_factor": "G0 effect\n($a$)",
    "background_B_carrier_fitness": "B background\n($b$)",
    "background_B_per_copy_fitness": "B per-copy\nfitness",
    "background_Bb_fitness": "Bb\nfitness",
}

ESS_THRESHOLD_PRIMARY = 1000.0
RHAT_THRESHOLD = 1.01


@dataclass(frozen=True)
class FigureRecord:
    """Describe one generated publication figure."""

    name: str
    category: str
    source: str
    generation: str
    used_in_current_draft: bool = True


def default_data_root() -> Path:
    """Return the preferred frozen-data root for the figure catalogue."""
    fresh = REPO_ROOT / "fresh_derived"
    return fresh if fresh.is_dir() else REPO_ROOT / "derived"


def configure_style() -> None:
    """Configure publication typography, vector text and a restrained palette."""
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans"],
            "font.size": 12,
            "axes.titlesize": 13,
            "axes.labelsize": 12.5,
            "xtick.labelsize": 10.5,
            "ytick.labelsize": 10.5,
            "legend.fontsize": 10.5,
            "figure.titlesize": 16,
            "axes.unicode_minus": False,
            "pdf.use14corefonts": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.edgecolor": "#405568",
            "axes.linewidth": 0.9,
            "axes.labelcolor": BLACK,
            "text.color": BLACK,
            "xtick.color": "#334759",
            "ytick.color": "#334759",
            "savefig.facecolor": WHITE,
            "savefig.edgecolor": WHITE,
        }
    )


def polish(
    axis: Axes, *, grid_axis: Literal["both", "x", "y"] = "both"
) -> None:
    """Apply restrained, journal-style axis styling."""
    axis.grid(axis=grid_axis, alpha=0.22, linewidth=0.8, color="#B8C5D2")
    axis.set_axisbelow(True)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.tick_params(direction="out", length=3.5, width=0.8, pad=3)


def add_panel_labels(
    axes: Iterable[Axes],
    labels: Sequence[str] | None = None,
    *,
    x: float = -0.14,
    y: float = 1.07,
    fontsize: float = 13,
) -> None:
    """Add bold alphabetical labels to explicitly selected subplot axes."""
    panel_axes = list(axes)
    if labels is None:
        if len(panel_axes) > len(string.ascii_uppercase):
            raise ValueError("Panel labelling supports at most 26 subplots")
        labels = list(string.ascii_uppercase[: len(panel_axes)])
    else:
        labels = list(labels)
    if len(panel_axes) != len(labels):
        raise ValueError("Panel axes and labels must have the same length")
    for label, axis in zip(labels, panel_axes, strict=True):
        axis.text(
            x,
            y,
            label,
            transform=axis.transAxes,
            ha="left",
            va="bottom",
            fontsize=fontsize,
            fontweight="bold",
            clip_on=False,
            gid="panel-label",
        )


def save_figure(
    figure: Figure,
    output_root: Path,
    category: str,
    name: str,
    *,
    panel_axes: Iterable[Axes] | None = None,
    panel_labels: Sequence[str] | None = None,
    panel_x: float = -0.14,
    panel_y: float = 1.07,
) -> FigureRecord:
    """Save vector PDF and 300 dpi PNG and close the figure."""
    target = output_root / category
    target.mkdir(parents=True, exist_ok=True)
    if panel_axes is not None:
        add_panel_labels(
            panel_axes,
            panel_labels,
            x=panel_x,
            y=panel_y,
        )
    figure.savefig(target / f"{name}.pdf", bbox_inches="tight")
    figure.savefig(target / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(figure)
    return FigureRecord(name, category, "", "generated_from_frozen_derived_data")


def read_json(path: Path) -> dict[str, Any]:
    """Read a JSON object from disk."""
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: Any) -> None:
    """Write deterministic, strict JSON with a trailing newline."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def available_models(data_root: Path) -> tuple[str, ...]:
    """Return available model ids in canonical manuscript order."""
    manifest = data_root / "manifest.json"
    if manifest.is_file():
        payload = read_json(manifest)
        models = payload.get("models")
        if isinstance(models, list):
            return tuple(model for model in MODEL_ORDER if model in models)
    found = tuple(
        model
        for model in MODEL_ORDER
        if (data_root / model / "summary.json").is_file()
    )
    return found


def model_dir(data_root: Path, model: str) -> Path:
    """Return the per-model frozen-derived directory."""
    path = data_root / model
    if not path.is_dir():
        raise FileNotFoundError(f"Missing model data directory: {path}")
    return path


def load_summary(data_root: Path, model: str) -> dict[str, Any]:
    """Load one model's posterior summary."""
    return read_json(model_dir(data_root, model) / "summary.json")


def load_correlation(data_root: Path, model: str) -> tuple[list[str], np.ndarray]:
    """Load a model's posterior correlation matrix and parameter names."""
    payload = read_json(model_dir(data_root, model) / "correlation.json")
    return list(payload["parameters"]), np.asarray(payload["matrix"], dtype=float)


def load_evidence(data_root: Path, model: str) -> dict[str, Any]:
    """Load one model's marginal-likelihood record."""
    payload = read_json(model_dir(data_root, model) / "evidence.json")
    payload.setdefault(
        "numerical_checks_pass",
        bool(payload.get("numerical_checks_pass_primary", False)),
    )
    return payload


def load_posterior_chains(
    data_root: Path, model: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load physical posterior draws and chain timing metadata."""
    path = model_dir(data_root, model) / "posterior_chains.npz"
    with np.load(path, allow_pickle=False) as archive:
        return (
            np.asarray(archive["values"], dtype=float),
            np.asarray(archive["burnin"], dtype=int),
            np.asarray(archive["total_iterations"], dtype=int),
            np.asarray(archive["parameters"]),
            np.asarray(archive["step_seconds"], dtype=float),
        )


def load_predictive(data_root: Path, model: str) -> dict[str, np.ndarray]:
    """Load fixed-median predictive simulations and observed truth."""
    path = model_dir(data_root, model) / "predictive.npz"
    with np.load(path, allow_pickle=False) as archive:
        return {key: np.asarray(archive[key]) for key in archive.files}


def parameter_label(parameter: str, summary: dict[str, Any] | None = None) -> str:
    """Return a full English publication label for a model parameter."""
    if parameter in PARAMETER_LABELS:
        return PARAMETER_LABELS[parameter]
    if summary is not None:
        for row in summary.get("parameters", []):
            if row["parameter"] == parameter:
                return str(row["label"])
    return parameter


def parameter_tick_label(parameter: str, summary: dict[str, Any] | None = None) -> str:
    """Return a compact, wrapped label for matrix axes."""
    if parameter in PARAMETER_TICK_LABELS:
        return PARAMETER_TICK_LABELS[parameter]
    return parameter_label(parameter, summary)


def diagnostics_pass(summary: dict[str, Any]) -> bool:
    """Check the pre-specified new primary diagnostic thresholds."""
    parameters = summary.get("parameters", [])
    return bool(parameters) and all(
        row["rhat"] < RHAT_THRESHOLD
        and row["ess_bulk"] >= ESS_THRESHOLD_PRIMARY
        and row["ess_tail"] >= ESS_THRESHOLD_PRIMARY
        for row in parameters
    )


def model_legend_handles(
    models: Sequence[str],
    *,
    marker: bool = True,
    line: bool = False,
) -> list[Line2D]:
    """Build consistent legend handles for model colours and line styles."""
    handles = []
    for model in models:
        handles.append(
            Line2D(
                [],
                [],
                color=MODEL_COLORS[model],
                linestyle=MODEL_LINESTYLES[model] if line else "none",
                marker=MODEL_MARKERS[model] if marker else "none",
                markersize=6.5,
                linewidth=1.6,
                label=MODEL_DISPLAY[model],
            )
        )
    return handles


def chain_legend_handles() -> list[Line2D]:
    """Build chain legend handles matching trace and ACF plates."""
    return [
        Line2D(
            [],
            [],
            color=CHAIN_COLORS[index],
            linestyle=CHAIN_LINESTYLES[index],
            linewidth=1.4,
            label=f"Chain {index + 1}",
        )
        for index in range(3)
    ]


def apply_full_grid(axis: Axes) -> None:
    """Apply a quiet full grid for heatmaps and density panels."""
    axis.grid(True, alpha=0.16, linewidth=0.7, color="#FFFFFF")
    axis.set_axisbelow(True)


def run_single_figure_cli(
    generate: Callable[[Path, Path], Sequence[FigureRecord] | FigureRecord],
) -> None:
    """Run one plate script from the command line."""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data-root",
        type=Path,
        default=default_data_root(),
        help=(
            "Frozen-derived data root containing one directory per model "
            f"(default: {default_data_root()})"
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
        help=f"Figure output root (default: {DEFAULT_OUTPUT_ROOT})",
    )
    args = parser.parse_args()
    configure_style()
    data_root = args.data_root.resolve()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    generate(data_root, output)


__all__ = [
    "BLACK",
    "BLUE",
    "CHAIN_COLORS",
    "CHAIN_LINESTYLES",
    "DARK_BLUE",
    "DARK_ORANGE",
    "DEFAULT_OUTPUT_ROOT",
    "ESS_THRESHOLD_PRIMARY",
    "GREEN",
    "GREY",
    "LIGHT_BLUE",
    "LIGHT_GREY",
    "LIGHT_ORANGE",
    "MODEL_COLORS",
    "MODEL_DISPLAY",
    "MODEL_LINESTYLES",
    "MODEL_MARKERS",
    "MODEL_ORDER",
    "OBSERVABLES",
    "ORANGE",
    "PARAMETER_LABELS",
    "PARAMETER_TICK_LABELS",
    "PURPLE",
    "REPO_ROOT",
    "RHAT_THRESHOLD",
    "WHITE",
    "Axes",
    "FigureRecord",
    "Line2D",
    "Patch",
    "add_panel_labels",
    "apply_full_grid",
    "available_models",
    "chain_legend_handles",
    "configure_style",
    "default_data_root",
    "diagnostics_pass",
    "load_correlation",
    "load_evidence",
    "load_posterior_chains",
    "load_predictive",
    "load_summary",
    "model_dir",
    "model_legend_handles",
    "parameter_label",
    "parameter_tick_label",
    "plt",
    "polish",
    "read_json",
    "run_single_figure_cli",
    "save_figure",
    "write_json",
]
