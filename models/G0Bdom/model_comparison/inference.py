"""Checkpointed PMMH inference for M2 plus two embryo resistance rates."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import time

import numpy as np
from numba import set_num_threads

from gene_drive_pf.model import load_data, load_kernel, transform_haplotypes
from .full_pf import (
    G0_CONTROL_RELEASE_GENOTYPE,
    G0_DRIVE_RELEASE_GENOTYPE,
    _fitness_main,
    _initial_main_state,
)
from .model_specs import MODELS, ORDER
from .parallel_pf import RNG_VERSION, panel_loglik
from .pmmh_core import Chain, atomic_json, atomic_npz, now


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
THREADS = 24
CPU_AFFINITY = tuple(range(24))
GUIDE_STRENGTH = 0.35
PILOT_ITERATIONS = 1600
PILOT_WARMUP = 800
FORMAL_ITERATIONS = 17000
FORMAL_WARMUP = 1000


def _source_paths():
    return (
        ROOT / "data/observations.npz",
        ROOT / "data/transition_kernel.npz",
        ROOT / "data/model_constants.json",
        ROOT / "gene_drive_pf/model.py",
        Path(__file__),
        Path(__file__).with_name("full_pf.py"),
        Path(__file__).with_name("parallel_pf.py"),
        Path(__file__).with_name("pmmh_core.py"),
        Path(__file__).with_name("model_specs.py"),
        Path(__file__).with_name("bayes_core.py"),
    )


def source_hashes():
    return {
        str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in _source_paths()
    }


def configure_threads(config):
    available = set(os.sched_getaffinity(0))
    requested = set(config["cpu_affinity"])
    if not requested.issubset(available):
        raise RuntimeError(
            f"Requested CPUs {sorted(requested)} are not available; available={sorted(available)}"
        )
    os.sched_setaffinity(0, requested)
    set_num_threads(config["threads"])


class Evaluator:
    def __init__(self, spec, config):
        self.spec = spec
        self.kernel_path = ROOT / "data/transition_kernel.npz"
        self.kernel = load_kernel(self.kernel_path)
        self.data = load_data(ROOT / "data/observations.npz")
        self.counts = config["particles_per_panel"]
        self.guide = config["guide_strength"]

    def __call__(self, z, seeds, indices, retained):
        values = retained.copy()
        theta = self.spec.from_z(z)
        transition_kernel = self.kernel
        for panel in indices:
            value = panel_loglik(
                theta,
                self.spec.model_code,
                transition_kernel,
                self.data,
                self.counts[panel],
                int(seeds[panel]),
                panel,
                self.guide,
            )
            if np.isnan(value) or value == np.inf:
                raise FloatingPointError("Invalid particle-filter likelihood")
            values[panel] = value
            if value == -np.inf:
                break
        return values


def validate():
    """Check the exact M2ER fitness structure, transforms and embryo endpoints."""
    spec = MODELS["M2ER"]
    kernel = load_kernel(ROOT / "data/transition_kernel.npz")
    features = kernel[1]
    active = kernel[2]
    assert bool(active[G0_DRIVE_RELEASE_GENOTYPE])
    assert not bool(active[G0_CONTROL_RELEASE_GENOTYPE])

    # Both embryo rates apply from G0->G1 onward, but only for active mothers.
    both_wt = np.flatnonzero(kernel[8].all(axis=1))
    assert len(both_wt) > 0
    counts = np.zeros(len(kernel[8]))
    counts[both_wt[0]] = 1.0
    unchanged = transform_haplotypes(counts, 0.0, 0.0, kernel[7], kernel[8])
    transformed = transform_haplotypes(counts, 1.0, 1.0, kernel[7], kernel[8])
    expected_target = kernel[7][both_wt[0], 3]
    np.testing.assert_allclose(unchanged[both_wt[0]], 1.0)
    np.testing.assert_allclose(transformed.sum(), 1.0)
    np.testing.assert_allclose(transformed[expected_target], 1.0)

    start = np.asarray(spec.start)
    np.testing.assert_allclose(spec.from_z(spec.to_z(start)), start)
    assert np.isfinite(spec.log_prior_z(spec.to_z(start)))

    # Every I copy has the same multiplicative coefficient, including WT/I,
    # I/I and I/R. R/R lethality remains in kernel[4], outside fitness_main.
    test = np.asarray([1.03, 0.97, 1.21, 0.27, 0.40, 0.30, 2.5])
    ordinary = _fitness_main(test, features, kernel[6], 0, 0, 2)
    for genotype in range(len(features)):
        expected = (
            test[0] ** features[genotype, 0]
            * test[1] ** features[genotype, 1]
            * test[2] ** features[genotype, 2]
        )
        np.testing.assert_allclose(ordinary[genotype], expected)

    # The shared G0 factor affects only the released genotype in G0->G1 and
    # disappears for G1->G2 and later transitions.
    neutral = test.copy(); neutral[6] = 1.0
    for panel in range(6):
        baseline = _fitness_main(neutral, features, kernel[6], 0, panel, 1)
        early = _fitness_main(test, features, kernel[6], 0, panel, 1)
        released = G0_DRIVE_RELEASE_GENOTYPE if panel < 3 else G0_CONTROL_RELEASE_GENOTYPE
        ratio = early / baseline
        np.testing.assert_allclose(ratio[released], test[6])
        np.testing.assert_allclose(np.delete(ratio, released), 1.0)
        np.testing.assert_array_equal(
            _fitness_main(test, features, kernel[6], 0, panel, 2),
            _fitness_main(neutral, features, kernel[6], 0, panel, 2),
        )

    available = set(os.sched_getaffinity(0))
    if not set(CPU_AFFINITY).issubset(available):
        raise RuntimeError("The requested 24-CPU affinity is unavailable")
    os.sched_setaffinity(0, CPU_AFFINITY)
    set_num_threads(THREADS)
    data = load_data(ROOT / "data/observations.npz")
    short = tuple(np.ascontiguousarray(item[:, :3]) for item in data)
    for panel in range(6):
        value = panel_loglik(
            test, 0, kernel, short, 256, 2026124500 + panel, panel, details=True
        )
        assert np.isfinite(value[0])
        assert np.all(np.isfinite(value[1]))

    result = {
        "completed": now(),
        "model": "M2ER",
        "fitness_structure": "one multiplicative RYR-I per-copy coefficient",
        "embryo_gRNA_WT_to_R_prior": "Uniform(0,1)",
        "embryo_RYR_WT_to_R_prior": "Uniform(0,1)",
        "G0_to_G1_uses_estimated_embryo_rates": True,
        "G0_factor_only_on_released_genotype": "passed",
        "double_WT_rate_zero_and_one_endpoints": "passed",
        "parameter_transform_roundtrip": "passed",
        "short_PF_all_panels_finite": "passed",
        "PF_threads": THREADS,
        "cpu_affinity": list(CPU_AFFINITY),
        "source_hashes": source_hashes(),
    }
    atomic_json(RESULTS / "validation.json", result)
    return result

def _base_config(spec):
    covariance = np.diag(np.asarray(spec.pilot_scale) ** 2)
    return {
        "model": spec.name,
        "description": spec.description,
        "stage": "pilot",
        "created": now(),
        "parameter_names": list(spec.parameter_names),
        "prior_lower": list(spec.lower),
        "prior_upper": list(spec.upper),
        "prior_types": list(spec.prior_types),
        "priors": spec.prior_rows(),
        "sampling_coordinates": "log for positive parameters; logit for embryo rates",
        "seed": spec.seed,
        "threads": THREADS,
        "cpu_affinity": list(CPU_AFFINITY),
        "particles_per_panel": list(spec.particle_counts),
        "guide_strength": GUIDE_STRENGTH,
        "rng_version": RNG_VERSION,
        "iterations": PILOT_ITERATIONS,
        "warmup": PILOT_WARMUP,
        "initial_z": spec.to_z(spec.start).tolist(),
        "proposal_mean": spec.to_z(spec.start).tolist(),
        "proposal_covariance": covariance.tolist(),
        "proposal": (
            "fixed mixture: 60% conditional coordinate Student-t7, "
            "20% independence Student-t7, 20% Gaussian random walk"
        ),
        "old_posterior_samples_used": False,
        "particle_noise_calibrated": False,
        "source_hashes": source_hashes(),
    }


def prepare():
    RESULTS.mkdir(parents=True, exist_ok=True)
    validation = validate()
    written = []
    for name in ORDER:
        folder = RESULTS / name
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / "pilot_settings.json"
        if path.exists():
            existing = json.loads(path.read_text())
            if existing["source_hashes"] != source_hashes():
                if (folder / "pilot_chain.npz").exists():
                    raise RuntimeError(f"{path} belongs to a different source revision")
                atomic_json(path, _base_config(MODELS[name]))
        else:
            atomic_json(path, _base_config(MODELS[name]))
        written.append(str(path.relative_to(ROOT)))
    manifest = {
        "prepared": now(),
        "models_in_complexity_order": list(ORDER),
        "formal_run_started": False,
        "validation": validation,
        "pilot_settings": written,
    }
    atomic_json(RESULTS / "prepared_manifest.json", manifest)
    return manifest


def noise_audit(spec, config, theta, repetitions, label):
    configure_threads(config)
    evaluator = Evaluator(spec, config)
    rows = []
    rng = np.random.default_rng(config["seed"] + 734 + sum(label.encode()))
    evaluator(spec.to_z(theta), np.arange(100, 106), range(6), np.zeros(6))
    for _ in range(repetitions):
        seeds = rng.integers(1, 2**63 - 1, size=6, dtype=np.int64)
        start = time.perf_counter()
        ll = evaluator(spec.to_z(theta), seeds, range(6), np.zeros(6))
        rows.append({"panel_loglik": ll.tolist(), "seconds": time.perf_counter() - start})
    values = np.asarray([row["panel_loglik"] for row in rows])
    valid = np.isfinite(values).all(axis=1)
    panel_variance = (
        values[valid].var(axis=0, ddof=1)
        if valid.sum() >= 2
        else np.full(6, np.inf)
    )
    result = {
        "point": np.asarray(theta).tolist(),
        "particles": config["particles_per_panel"],
        "repetitions": repetitions,
        "positive_repetitions": int(valid.sum()),
        "median_seconds": float(np.median([row["seconds"] for row in rows])),
        "panel_variances_conditional_positive": panel_variance.tolist(),
        "total_loglik_variance_conditional_positive": (
            float(values[valid].sum(axis=1).var(ddof=1)) if valid.sum() >= 2 else math.inf
        ),
        "records": rows,
    }
    atomic_json(RESULTS / spec.name / f"{label}.json", result)
    return result


def calibrate(spec, config, theta, repetitions, label):
    for attempt in range(5):
        audit = noise_audit(spec, config, theta, repetitions, f"{label}_{attempt}")
        if (
            audit["positive_repetitions"] == repetitions
            and audit["total_loglik_variance_conditional_positive"] <= 3.0
        ):
            config["particle_noise_calibrated"] = True
            config["noise_audit_file"] = f"{label}_{attempt}.json"
            return audit
        variance = np.asarray(audit["panel_variances_conditional_positive"])
        factors = np.maximum(1.0, np.nan_to_num(variance, nan=2.0, posinf=4.0) / 0.40)
        if audit["positive_repetitions"] < repetitions:
            factors = np.maximum(factors, 2.0)
        config["particles_per_panel"] = [
            int(32 * math.ceil(number * min(4.0, factor) / 32))
            for number, factor in zip(config["particles_per_panel"], factors)
        ]
    raise RuntimeError(f"Particle-filter noise calibration failed for {spec.name}")


def _load_or_calibrate_pilot(spec):
    folder = RESULTS / spec.name
    path = folder / "pilot_settings.json"
    config = json.loads(path.read_text())
    if config["source_hashes"] != source_hashes():
        raise RuntimeError("Source or data changed after preparation")
    if not config["particle_noise_calibrated"]:
        calibrate(spec, config, np.asarray(spec.start), 16, "initial_noise_audit")
        atomic_json(path, config)
    return config


def _freeze_formal(spec):
    folder = RESULTS / spec.name
    formal_path = folder / "settings.json"
    if formal_path.exists():
        return json.loads(formal_path.read_text())
    pilot = json.loads((folder / "pilot_settings.json").read_text())
    with np.load(folder / "pilot_chain.npz") as saved:
        if len(saved["z"]) != pilot["iterations"]:
            raise RuntimeError("Pilot chain is incomplete")
        retained = saved["z"][pilot["warmup"] :].copy()
        start = saved["z"][-1].copy()
    covariance = np.cov(retained, rowvar=False)
    floor = np.maximum(np.asarray(spec.pilot_scale) * 0.25, 0.015) ** 2
    covariance = (
        0.95 * covariance
        + 0.05 * np.diag(np.diag(covariance))
        + np.diag(floor)
    )
    config = dict(
        pilot,
        stage="formal",
        created=now(),
        seed=spec.seed + 10,
        iterations=FORMAL_ITERATIONS,
        warmup=FORMAL_WARMUP,
        initial_z=start.tolist(),
        proposal_mean=retained.mean(axis=0).tolist(),
        proposal_covariance=covariance.tolist(),
        pilot_draws_for_proposal_only=len(retained),
        particle_noise_calibrated=False,
        stop_rule="fixed 17000 iterations; convergence is assessed afterward",
    )
    calibrate(spec, config, spec.from_z(np.median(retained, axis=0)), 24, "formal_noise_audit")
    atomic_json(formal_path, config)
    return config


def _run_chain(spec, config, path):
    configure_threads(config)
    evaluator = Evaluator(spec, config)
    chain = Chain(
        np.asarray(config["proposal_mean"]),
        np.asarray(config["proposal_covariance"]),
        config["seed"],
        evaluator,
        spec.affected_panels,
        spec.log_prior_z,
    )
    total = config["iterations"]
    arrays = {
        "z": np.empty((total, spec.dimension)),
        "panels": np.empty((total, 6)),
        "pf_seeds": np.empty((total, 6), np.int64),
        "accepted": np.zeros(total, bool),
        "kind": np.zeros(total, np.int8),
        "pf_called": np.zeros(total, bool),
        "zero_likelihood": np.zeros(total, bool),
        "step_seconds": np.zeros(total),
    }
    fingerprint = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    completed = 0
    prior_seconds = 0.0
    if path.exists():
        with np.load(path) as saved:
            if str(saved["config_sha256"]) != fingerprint:
                raise RuntimeError("Checkpoint and configuration do not match")
            completed = len(saved["z"])
            prior_seconds = float(saved["seconds"])
            for key in arrays:
                arrays[key][:completed] = saved[key]
            chain.restore(
                saved["z"][-1],
                saved["panels"][-1],
                saved["pf_seeds"][-1],
                json.loads(str(saved["rng_state"])),
            )
    else:
        chain.initialize(np.asarray(config["initial_z"]))
    started = time.perf_counter()
    folder = path.parent

    def save(state, count):
        seconds = prior_seconds + time.perf_counter() - started
        atomic_npz(
            path,
            **{key: value[:count] for key, value in arrays.items()},
            rng_state=np.asarray(json.dumps(chain.rng.bit_generator.state)),
            warmup=np.asarray(config["warmup"]),
            seconds=np.asarray(seconds),
            config_sha256=np.asarray(fingerprint),
        )
        atomic_json(
            path.with_suffix(".status.json"),
            {
                "model": spec.name,
                "stage": config["stage"],
                "state": state,
                "updated": now(),
                "pid": os.getpid(),
                "iterations": count,
                "target_iterations": total,
                "retained": max(0, count - config["warmup"]),
                "seconds": seconds,
                "mean_step_seconds": float(arrays["step_seconds"][:count].mean()),
                "acceptance_last100": float(
                    arrays["accepted"][max(0, count - 100) : count].mean()
                ),
                "zero_likelihood_proposals": int(
                    arrays["zero_likelihood"][:count].sum()
                ),
                "threads": config["threads"],
                "cpu_affinity": sorted(os.sched_getaffinity(0)),
            },
        )

    count = completed
    for iteration in range(completed, total):
        if (folder / "PAUSE").exists():
            if count:
                save("paused", count)
            return False
        begin = time.perf_counter()
        kind, accepted, called, zero = chain.step()
        arrays["step_seconds"][iteration] = time.perf_counter() - begin
        arrays["z"][iteration] = chain.z
        arrays["panels"][iteration] = chain.panels
        arrays["pf_seeds"][iteration] = chain.seeds
        arrays["kind"][iteration] = kind
        arrays["accepted"][iteration] = accepted
        arrays["pf_called"][iteration] = called
        arrays["zero_likelihood"][iteration] = zero
        count = iteration + 1
        if count % 100 == 0:
            save("sampling", count)
            print(
                spec.name,
                config["stage"],
                count,
                "accept100",
                round(float(arrays["accepted"][count - 100 : count].mean()), 3),
                flush=True,
            )
    save("completed", count)
    return True


def run_model(name):
    spec = MODELS[name]
    folder = RESULTS / name
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "run.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        pilot = _load_or_calibrate_pilot(spec)
        if not _run_chain(spec, pilot, folder / "pilot_chain.npz"):
            return False
        formal = _freeze_formal(spec)
        if not _run_chain(spec, formal, folder / "chain_0.npz"):
            return False
        atomic_json(
            folder / "completion.json",
            {
                "completed": now(),
                "model": name,
                "iterations": formal["iterations"],
                "retained": formal["iterations"] - formal["warmup"],
            },
        )
        return True


def status():
    rows = []
    for name in ORDER:
        folder = RESULTS / name
        formal_status = folder / "chain_0.status.json"
        pilot_status = folder / "pilot_chain.status.json"
        path = formal_status if formal_status.exists() else pilot_status
        rows.append(json.loads(path.read_text()) if path.exists() else {"model": name, "state": "prepared"})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action", choices=("validate", "prepare", "run-model", "run-all", "status")
    )
    parser.add_argument("--model", choices=ORDER)
    arguments = parser.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    if arguments.action == "validate":
        print(json.dumps(validate(), indent=2, ensure_ascii=False))
    elif arguments.action == "prepare":
        print(json.dumps(prepare(), indent=2, ensure_ascii=False))
    elif arguments.action == "status":
        print(json.dumps(status(), indent=2, ensure_ascii=False))
    elif arguments.action == "run-model":
        if arguments.model is None:
            parser.error("--model is required for run-model")
        if not run_model(arguments.model):
            raise SystemExit(75)
    else:
        if not (RESULTS / "prepared_manifest.json").exists():
            prepare()
        for name in ORDER:
            if not run_model(name):
                raise SystemExit(75)


if __name__ == "__main__":
    main()
