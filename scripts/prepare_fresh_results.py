"""Freeze derived tables and predictions for the fresh four-model chains.

The plotting catalogue consumes only the compact files written by this
script, so figure rendering never reruns inference or particle filters for
posterior states. Fixed-median forward simulations are drawn once here with
the deterministic forecast seeds used by the analysis pipeline.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

SCRIPTS = Path(__file__).resolve().parent
ROOT = SCRIPTS.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(SCRIPTS))

from analyze_model import simulate_predictions  # noqa: E402

from ryr_cage.archive import LABELS, entry, sha, write_json  # noqa: E402
from ryr_cage.genetics.transmission import load_data, load_kernel  # noqa: E402
from ryr_cage.inference.bayes import diagnostics  # noqa: E402
from ryr_cage.inference.specs import MODELS  # noqa: E402

ORDER = ("Simple", "G0-separate", "Bdom", "G0+Bdom")
OBSERVABLE_LABELS = ["Cas9", "gRNA", "RYR_I", "RYR_R"]


def _qu(values: np.ndarray) -> list[float]:
    return np.quantile(values, [0.025, 0.5, 0.975]).tolist()


def _load_chains(
    chains_root: Path, model: str
) -> tuple[
    np.ndarray,
    list[dict[str, Any]],
    list[np.ndarray],
    list[np.ndarray],
    dict[str, Any],
]:
    spec = MODELS[model]
    folder = chains_root / model
    files = sorted(folder.glob("chain_*.npz"))
    if len(files) != 3:
        raise RuntimeError(f"{model}: expected 3 chain files in {folder}, found {len(files)}")
    zs: list[np.ndarray] = []
    step_seconds: list[np.ndarray] = []
    meta: list[dict[str, Any]] = []
    warmups: list[int] = []
    for index, path in enumerate(files):
        with np.load(path, allow_pickle=False) as saved:
            warmup = int(saved["warmup"])
            total_iterations = len(saved["z"])
            z = np.asarray(saved["z"][warmup:], dtype=float)
            accepted = np.asarray(saved["accepted"][warmup:], dtype=bool)
            steps = np.asarray(saved["step_seconds"], dtype=float)
            zeros = int(np.asarray(saved["zero_likelihood"]).sum())
        zs.append(z)
        step_seconds.append(steps)
        warmups.append(warmup)
        seed_text = path.stem.split("_seed_")[-1]
        meta.append(
            {
                "chain": index + 1,
                "iterations": total_iterations,
                "burnin": warmup,
                "retained": len(z),
                "acceptance": float(accepted.mean()),
                "mean_step_seconds": float(steps.mean()),
                "zero_likelihood": zeros,
                "seed": int(seed_text) if seed_text.isdigit() else seed_text,
                "file": path.name,
            }
        )
    common = min(len(z) for z in zs)
    zs = [z[:common] for z in zs]
    step_seconds = [steps[:common] for steps in step_seconds]
    for item in meta:
        item["retained_common"] = common
    z_stack = np.stack(zs)
    physical = spec.from_z(z_stack)
    assert physical.shape == (3, common, spec.dimension)
    assert np.isfinite(physical).all()
    assert len(set(warmups)) == 1
    settings_path = (
        ROOT / entry(model)["chain_dir"] / entry(model)["settings"][0]
    )
    settings = json.loads(settings_path.read_text())
    return physical, meta, step_seconds, zs, settings


def _prediction_tables(
    model: str,
    truth: np.ndarray,
    latent: np.ndarray,
    observed: np.ndarray,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    metrics: list[dict[str, Any]] = []
    pointwise: list[dict[str, Any]] = []
    for j, label in enumerate(OBSERVABLE_LABELS):
        for group, subset in [
            ("drive", slice(0, 3)),
            ("control", slice(3, 6)),
        ]:
            periods: dict[str, list[int]] = {
                "G1": [1],
                "G2-G4": list(range(2, 5)),
                "G5-G12": list(range(5, 13)),
                "G2-G12": list(range(2, 13)),
                "G1-G12": list(range(1, 13)),
            }
            periods.update({f"G{t}": [t] for t in range(1, 13)})
            for period, generations in periods.items():
                y = truth[subset][:, generations, j]
                mask = np.isfinite(y)
                values = observed[:, subset][:, :, generations, j][:, mask]
                y = y[mask]
                if not len(y) or (np.all(y == 0) and np.all(values == 0)):
                    continue
                error = np.mean(values, axis=0) - y
                metrics.append(
                    {
                        "model": model,
                        "observable": label,
                        "group": group,
                        "period": period,
                        "n": len(y),
                        "RMSE": float(np.sqrt(np.mean(error**2))),
                        "MAE": float(np.mean(np.abs(error))),
                        "bias": float(error.mean()),
                    }
                )
            for cage in range(*subset.indices(6)):
                for generation in range(1, 13):
                    if not np.isfinite(truth[cage, generation, j]):
                        continue
                    predicted = observed[:, cage, generation, j].mean()
                    if (
                        predicted == 0
                        and truth[cage, generation, j] == 0
                        and np.all(latent[:, cage, :, j] == 0)
                    ):
                        continue
                    pointwise.append(
                        {
                            "model": model,
                            "observable": label,
                            "group": group,
                            "cage": cage + 1,
                            "generation": generation,
                            "observed": float(truth[cage, generation, j]),
                            "predicted": float(predicted),
                            "residual": float(
                                predicted - truth[cage, generation, j]
                            ),
                        }
                    )
    return metrics, pointwise


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def prepare_model(
    model: str,
    chains_root: Path,
    evidence_root: Path,
    out_root: Path,
    simulations: int,
) -> dict[str, Any]:
    spec = MODELS[model]
    values, meta, step_seconds, _, settings = _load_chains(chains_root, model)
    out = out_root / model
    out.mkdir(parents=True, exist_ok=True)
    flat = values.reshape(-1, values.shape[-1])
    parameter_diagnostics = diagnostics(values)
    parameters: list[dict[str, Any]] = []
    for j, parameter in enumerate(spec.parameter_names):
        quantiles = np.quantile(flat[:, j], [0.025, 0.5, 0.975])
        parameters.append(
            {
                "parameter": parameter,
                "label": LABELS[parameter],
                "q025": float(quantiles[0]),
                "median": float(quantiles[1]),
                "q975": float(quantiles[2]),
                **parameter_diagnostics[j],
            }
        )
    passed = all(
        item["rhat"] < 1.01
        and item["ess_bulk"] >= 1000
        and item["ess_tail"] >= 1000
        for item in parameters
    )
    sensitivity: list[dict[str, Any]] = []
    for extra in [0, 2000, 5000]:
        if values.shape[1] - extra < 100:
            continue
        result = diagnostics(values[:, extra:])
        max_rhat = max(item["rhat"] for item in result)
        min_bulk = min(item["ess_bulk"] for item in result)
        min_tail = min(item["ess_tail"] for item in result)
        sensitivity.append(
            {
                "extra_discard": extra,
                "max_rhat": float(max_rhat),
                "min_bulk_ess": float(min_bulk),
                "min_tail_ess": float(min_tail),
                "passed": bool(
                    max_rhat < 1.01 and min_bulk >= 1000 and min_tail >= 1000
                ),
                "passed_400": bool(
                    max_rhat < 1.01 and min_bulk >= 400 and min_tail >= 400
                ),
                "passed_1000": bool(
                    max_rhat < 1.01 and min_bulk >= 1000 and min_tail >= 1000
                ),
                "parameters": result,
            }
        )
    index = {p: i for i, p in enumerate(spec.parameter_names)}
    theta = np.median(flat, axis=0)
    derived: dict[str, Any] = {
        "RYR_WT_WT": [1.0, 1.0, 1.0],
        "RYR_WT_R": [1.0, 1.0, 1.0],
        "RYR_R_R": [0.0, 0.0, 0.0],
    }
    if "RYR_I_per_copy_fitness" in index:
        f = flat[:, index["RYR_I_per_copy_fitness"]]
        derived.update(
            RYR_WT_I=_qu(f),
            RYR_I_I=_qu(f * f),
            RYR_I_R=_qu(f),
        )
    if "background_B_carrier_fitness" in index:
        b = flat[:, index["background_B_carrier_fitness"]]
        additional: dict[str, Any] = {
            "probability_b_gt_9": float(np.mean(b > 9)),
            "b_quantiles": _qu(b),
        }
        if model == "G0+Bdom":
            a = flat[:, index["shared_all_cages_G0_gRNA_carrier_factor"]]
            additional.update(
                a_b_correlation=float(np.corrcoef(a, b)[0, 1]),
                log_a_log_b_correlation=float(
                    np.corrcoef(np.log(a), np.log(b))[0, 1]
                ),
                ab_quantiles=_qu(a * b),
                probability_a_gt_1=float(np.mean(a > 1)),
            )
        write_json(out / "additional_summary.json", additional)
    summary = {
        "id": model,
        "name": model,
        "parameters": parameters,
        "priors": spec.prior_rows(),
        "diagnostics_passed": passed,
        "diagnostic_thresholds": {
            "rhat_max": 1.01,
            "ess_bulk_min": 1000,
            "ess_tail_min": 1000,
        },
        "chain_metadata": meta,
        "common_retained_per_chain": int(values.shape[1]),
        "sample_count": len(flat),
        "particles_per_panel": settings["particles_per_panel"],
        "guide_strength": settings["guide_strength"],
        "max_rhat": float(max(item["rhat"] for item in parameters)),
        "min_bulk_ess": float(min(item["ess_bulk"] for item in parameters)),
        "min_tail_ess": float(min(item["ess_tail"] for item in parameters)),
        "derived_genotype_fitness": derived,
        "median_theta": theta.tolist(),
        "burnin_sensitivity": sensitivity,
        "simulation_parameter_rule": (
            "componentwise marginal posterior median, fixed across all "
            f"{simulations} replicates"
        ),
        "predictive_simulations": simulations,
    }
    write_json(out / "summary.json", summary)
    correlation = np.corrcoef(flat, rowvar=False)
    write_json(
        out / "correlation.json",
        {"parameters": list(spec.parameter_names), "matrix": correlation.tolist()},
    )
    np.savez_compressed(
        out / "posterior_chains.npz",
        values=values.astype(np.float32),
        burnin=np.array([item["burnin"] for item in meta], dtype=np.int64),
        total_iterations=np.array(
            [item["iterations"] for item in meta], dtype=np.int64
        ),
        parameters=np.array(spec.parameter_names, dtype="U64"),
        step_seconds=np.array(
            [np.mean(item) for item in step_seconds], dtype=np.float64
        ),
        acceptance=np.array(
            [item["acceptance"] for item in meta], dtype=np.float64
        ),
    )
    evidence = json.loads(
        (evidence_root / f"{model}_evidence.json").read_text(encoding="utf-8")
    )
    evidence.setdefault(
        "numerical_checks_pass",
        bool(evidence.get("numerical_checks_pass_primary", False)),
    )
    evidence["figure_data_source"] = str(evidence_root / f"{model}_evidence.json")
    write_json(out / "evidence.json", evidence)

    row = entry(model)
    source = ROOT / row["model_dir"]
    kernel = load_kernel(source / "data" / "transition_kernel.npz")
    data = load_data(source / "data" / "observations.npz")
    ms, mt, _, ryr = data
    truth = np.full((6, 13, 4), np.nan)
    for cage in range(6):
        for generation in range(13):
            for observable, marker in [(0, 1), (1, 0)]:
                if mt[cage, generation, marker] > 0:
                    truth[cage, generation, observable] = (
                        ms[cage, generation, marker]
                        / mt[cage, generation, marker]
                    )
            if np.all(ryr[cage, generation] >= 0) and ryr[cage, generation].sum() > 0:
                truth[cage, generation, 2:] = (
                    ryr[cage, generation, 1:] / ryr[cage, generation].sum()
                )
    latent, observed, seeds = simulate_predictions(
        row, theta, kernel, data, replicates=simulations
    )
    truth[:, 0] = latent[0, :, 0, :4]
    latent = latent[:, :, :, :4]
    observed = observed[:, :, :, :4]
    assert len(latent) == simulations and np.all((latent >= 0) & (latent <= 1))
    np.savez_compressed(
        out / "predictive.npz",
        latent=latent,
        observed=observed,
        theta=theta,
        seeds=seeds,
        truth=truth,
        source_sha256=np.array(sha(source / "data" / "observations.npz")),
    )
    metrics, pointwise = _prediction_tables(model, truth, latent, observed)
    _write_csv(out / "prediction_errors.csv", metrics)
    _write_csv(out / "pointwise_residuals.csv", pointwise)
    print(
        f"{model}: retained {values.shape[1]}/chain, max R-hat {summary['max_rhat']:.4f}, "
        f"min bulk ESS {summary['min_bulk_ess']:.1f}, min tail ESS {summary['min_tail_ess']:.1f}",
        flush=True,
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--chains-root",
        type=Path,
        required=True,
        help="Directory containing <model>/chain_*.npz fresh chains",
    )
    parser.add_argument(
        "--evidence-root",
        type=Path,
        required=True,
        help="Directory containing <model>_evidence.json final evidence records",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Output root for frozen-derived figure inputs",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=ORDER,
        default=list(ORDER),
        help="Subset of models to prepare (default: all four)",
    )
    parser.add_argument(
        "--simulations",
        type=int,
        default=20,
        help="Number of fixed-median forward simulations to run and keep (default: 20)",
    )
    args = parser.parse_args()
    chains_root = args.chains_root.resolve()
    evidence_root = args.evidence_root.resolve()
    out_root = args.out.resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    summaries = [
        prepare_model(model, chains_root, evidence_root, out_root, args.simulations)
        for model in args.models
    ]
    write_json(
        out_root / "manifest.json",
        {
            "models": list(args.models),
            "chains_root": str(chains_root),
            "evidence_root": str(evidence_root),
            "diagnostic_thresholds": {
                "rhat_max": 1.01,
                "ess_bulk_min": 1000,
                "ess_tail_min": 1000,
            },
            "predictive_simulations": args.simulations,
            "models_summary": [
                {
                    "model": summary["id"],
                    "retained_per_chain": summary["common_retained_per_chain"],
                    "diagnostics_passed": summary["diagnostics_passed"],
                    "max_rhat": summary["max_rhat"],
                    "min_bulk_ess": summary["min_bulk_ess"],
                    "min_tail_ess": summary["min_tail_ess"],
                }
                for summary in summaries
            ],
        },
    )


if __name__ == "__main__":
    main()
