"""Tests for the independent publication-figure catalogue."""

from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import plotting.generate_publication_figures as catalogue  # noqa: E402
import plotting.plates.model_diagnostics_01_posterior as posterior_plate  # noqa: E402
import plotting.publication_figure_common as common  # noqa: E402

HAN_PATTERN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
PARAMETERS = {
    "Simple": [
        "Cas9_C_per_copy_fitness",
        "gRNA_D_per_copy_fitness",
        "RYR_I_per_copy_fitness",
        "parental_contribution_ratio_rho",
        "embryo_gRNA_WT_to_R",
        "embryo_RYR_WT_to_R",
    ],
    "Bdom": [
        "Cas9_C_per_copy_fitness",
        "gRNA_D_per_copy_fitness",
        "RYR_I_per_copy_fitness",
        "parental_contribution_ratio_rho",
        "embryo_gRNA_WT_to_R",
        "embryo_RYR_WT_to_R",
        "background_B_carrier_fitness",
    ],
}


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _make_bundle(root: Path) -> None:
    rng = np.random.default_rng(7)
    models = list(PARAMETERS)
    _write_json(root / "manifest.json", {"models": models})
    for model in models:
        names = PARAMETERS[model]
        directory = root / model
        directory.mkdir(parents=True)
        dimension = len(names)
        draws = rng.normal(1.0, 0.05, size=(3, 60, dimension))
        for j, name in enumerate(names):
            if "rho" in name:
                draws[:, :, j] = rng.uniform(0.1, 0.3, size=(3, 60))
            elif "embryo" in name:
                draws[:, :, j] = rng.uniform(0.05, 0.95, size=(3, 60))
            elif "background" in name or "G0" in name:
                draws[:, :, j] = rng.uniform(2.0, 8.0, size=(3, 60))
        flat = draws.reshape(-1, dimension)
        summary_parameters = []
        for j, name in enumerate(names):
            quantiles = np.quantile(flat[:, j], [0.025, 0.5, 0.975])
            summary_parameters.append(
                {
                    "parameter": name,
                    "label": common.parameter_label(name),
                    "q025": float(quantiles[0]),
                    "median": float(quantiles[1]),
                    "q975": float(quantiles[2]),
                    "rhat": 1.001,
                    "ess_bulk": 1500.0,
                    "ess_tail": 1200.0,
                }
            )
        _write_json(
            directory / "summary.json",
            {
                "id": model,
                "name": model,
                "sample_count": 180,
                "parameters": summary_parameters,
                "diagnostics_passed": True,
                "max_rhat": 1.001,
                "min_bulk_ess": 1500.0,
                "min_tail_ess": 1200.0,
            },
        )
        _write_json(
            directory / "correlation.json",
            {"parameters": names, "matrix": np.eye(dimension).tolist()},
        )
        _write_json(
            directory / "evidence.json",
            {
                "model": model,
                "logZ": -10.0 if model == "Simple" else -9.0,
                "mcse_max_fold": 0.05,
                "numerical_checks_pass": True,
            },
        )
        np.savez_compressed(
            directory / "posterior_chains.npz",
            values=draws.astype(np.float32),
            burnin=np.array([100, 100, 100], dtype=np.int64),
            total_iterations=np.array([160, 160, 160], dtype=np.int64),
            parameters=np.array(names, dtype="U64"),
            step_seconds=np.array([1.0, 1.0, 1.0], dtype=float),
        )
        truth = rng.uniform(0.0, 1.0, size=(6, 13, 4))
        latent = rng.uniform(0.0, 1.0, size=(20, 6, 13, 4))
        np.savez_compressed(
            directory / "predictive.npz",
            latent=latent,
            observed=latent.copy(),
            truth=truth,
        )
        with (directory / "pointwise_residuals.csv").open(
            "w", encoding="utf-8", newline=""
        ) as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=[
                    "model",
                    "observable",
                    "group",
                    "cage",
                    "generation",
                    "observed",
                    "predicted",
                    "residual",
                ],
            )
            writer.writeheader()
            for generation in range(1, 13):
                residual = 0.05 * generation if model == "Simple" else 0.03 * generation
                writer.writerow(
                    {
                        "model": model,
                        "observable": "gRNA",
                        "group": "drive",
                        "cage": 1,
                        "generation": generation,
                        "observed": 0.5,
                        "predicted": 0.5 + residual,
                        "residual": residual,
                    }
                )


def test_figure_sources_contain_no_chinese_literals() -> None:
    """Visible figure labels are authored in English like the reference set."""
    source_root = ROOT / "plotting"
    files = sorted(source_root.rglob("*.py"))
    assert files
    for path in files:
        assert HAN_PATTERN.search(path.read_text(encoding="utf-8")) is None, path


def test_save_figure_writes_pdf_png_pair_and_closes_figure(tmp_path: Path) -> None:
    """The central saver emits vector PDF, 300 dpi PNG and releases the figure."""
    figure, axis = plt.subplots(figsize=(2.0, 1.5))
    axis.plot([0.0, 1.0], [1.0, 0.0])
    figure_number = figure.number
    record = common.save_figure(figure, tmp_path, "unit", "paired_output")
    assert record.name == "paired_output"
    for suffix in (".pdf", ".png"):
        path = tmp_path / "unit" / f"paired_output{suffix}"
        assert path.is_file() and path.stat().st_size > 0
    assert not plt.fignum_exists(figure_number)


def test_panel_labels_are_bold_alphabetical_and_skip_colorbars() -> None:
    """Explicitly selected axes receive bold alphabetical panel labels."""
    figure, axes = plt.subplots(1, 2, figsize=(4.0, 2.0))
    image = axes[1].imshow(np.arange(4).reshape(2, 2))
    colorbar = figure.colorbar(image, ax=axes[1])
    common.add_panel_labels(axes)
    labels = [
        text
        for axis in axes
        for text in axis.texts
        if text.get_gid() == "panel-label"
    ]
    assert [label.get_text() for label in labels] == ["A", "B"]
    assert all(label.get_fontweight() == "bold" for label in labels)
    assert not any(
        text.get_gid() == "panel-label" for text in colorbar.ax.texts
    )
    plt.close(figure)


def test_catalogue_generates_all_plates_from_minimal_bundle(
    tmp_path: Path,
) -> None:
    """All plates run from frozen-derived files without running inference."""
    data_root = tmp_path / "data"
    output = tmp_path / "figures"
    _make_bundle(data_root)
    common.configure_style()
    records = catalogue.generate_catalogue(data_root, output)
    assert len(records) == 16
    for record in records:
        for suffix in (".pdf", ".png"):
            path = output / record.category / f"{record.name}{suffix}"
            assert path.is_file() and path.stat().st_size > 0
    trajectory_records = [
        record for record in records if record.name == "predictive_trajectories"
    ]
    assert len(trajectory_records) == 2


def test_diagnostics_threshold_requires_both_ess_columns() -> None:
    """The figure summary uses the new ESS >= 1000 acceptance threshold."""
    summary = {
        "parameters": [
            {"rhat": 1.001, "ess_bulk": 1200.0, "ess_tail": 1100.0},
            {"rhat": 1.002, "ess_bulk": 1500.0, "ess_tail": 999.0},
        ]
    }
    assert not common.diagnostics_pass(summary)
    summary["parameters"][1]["ess_tail"] = 1000.0
    assert common.diagnostics_pass(summary)


@pytest.mark.parametrize(
    ("model", "expected_parameters"),
    [("Simple", 6), ("Bdom", 7)],
)
def test_posterior_plate_record_metadata(
    tmp_path: Path, model: str, expected_parameters: int
) -> None:
    """Single-model plate entry points return a source-bearing record."""
    data_root = tmp_path / "data"
    _make_bundle(data_root)
    common.configure_style()
    record = posterior_plate.generate_model(data_root, tmp_path / "out", model)
    assert record.category == model
    assert record.name == "posterior"
    assert record.source.endswith("summary.json")
    assert expected_parameters == len(PARAMETERS[model])
