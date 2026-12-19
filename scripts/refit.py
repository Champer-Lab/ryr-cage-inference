#!/usr/bin/env python3
"""Checkpointed fresh fixed-proposal PMMH chain on Linux.

Uses each model's archived priors, fixed proposal, particle counts, guide
strength, warm-up and fixed initial state, but starts a new RNG stream and
evaluates the current corrected observations and Kosambi-corrected kernel.
Burn-in may be overridden explicitly with ``--burnin`` without modifying the
archived settings.
Outputs always go to a caller-supplied fresh directory and never overwrite the
archived chains.  Re-running the same command resumes a checkpoint atomically.

The archived proposal mean/covariance, priors, particle counts, guide
strength and initial parameter vector remain fixed. Fresh RNG seeds, CPU
allocation, the iteration target and an optional burn-in override change
between production chains; hashes of all inputs are stored in the settings and
checkpoint.
"""
from __future__ import annotations

import os

# Avoid BLAS oversubscription beside Numba's explicit particle threads.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import hashlib
import json
import signal
import socket
import sys
import time
from datetime import datetime
from pathlib import Path
from types import FrameType
from typing import Any, cast

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ryr_cage import Evaluator  # noqa: E402
from ryr_cage.archive import load_chains  # noqa: E402
from ryr_cage.inference.pmmh import Chain  # noqa: E402
from ryr_cage.inference.specs import ORDER, ModelSpec  # noqa: E402
from ryr_cage.runtime import configure_threads, source_hashes  # noqa: E402
from ryr_cage.types import AnyArray, Config  # noqa: E402

KEYS = (
    "z",
    "panels",
    "pf_seeds",
    "accepted",
    "kind",
    "pf_called",
    "zero_likelihood",
    "step_seconds",
)


def now() -> str:
    """Return the current local timestamp in ISO-8601 format.

    Returns:
        Local timezone-aware ISO-8601 timestamp string.
    """
    return datetime.now().astimezone().isoformat(timespec="seconds")


def sha256(path: Path) -> str:
    """Return the SHA-256 hex digest of a file.

    Args:
        path: File to hash.

    Returns:
        Lowercase hexadecimal SHA-256 digest.
    """
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def parse_cpus(text: str) -> list[int]:
    """Parse a comma-separated list of logical CPU IDs and inclusive ranges.

    Args:
        text: CPU specification such as ``"0-14,44-58"``.

    Returns:
        Sorted list of unique nonnegative logical CPU identifiers.

    Raises:
        ValueError: If the list is empty, contains duplicates, has a reversed
            range, or includes a non-integer token.
    """
    result: list[int] = []
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            pieces = part.split("-", 1)
            lo, hi = int(pieces[0]), int(pieces[1])
            if hi < lo:
                raise ValueError(f"invalid CPU range: {part}")
            result.extend(range(lo, hi + 1))
        else:
            result.append(int(part))
    if not result or len(result) != len(set(result)):
        raise ValueError("CPU list must be nonempty and contain unique IDs")
    return sorted(result)


def _atomic_json(path: Path, value: dict[str, Any]) -> None:
    """Atomically write strict JSON to a destination path.

    Args:
        path: Destination path.
        value: JSON-serializable mapping.
    """
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )
    temp.replace(path)


def _validate_output_path(out: Path) -> None:
    """Allow a fresh external directory or the ignored in-repo runs/ area.

    Args:
        out: Resolved destination directory for a chain.

    Raises:
        ValueError: If the destination is the repository root or another
            tracked in-repository location.
    """
    out = out.resolve()
    if out == ROOT:
        raise ValueError("Output directory cannot be the repository root")
    try:
        rel = out.relative_to(ROOT)
    except ValueError:
        return
    if not rel.parts or rel.parts[0] != "runs":
        raise ValueError(
            "In-repository output must be under runs/; use an external production directory"
        )


def _build_config(
    model: str,
    chain_index: int,
    steps: int,
    threads: int,
    cpus: list[int],
    seed: int,
    burnin: int | None = None,
) -> tuple[dict[str, Any], ModelSpec, Config, str, str]:
    """Build an immutable fresh-run configuration from archived settings.

    Args:
        model: Model identifier.
        chain_index: Archived proposal/settings slot in ``range(3)``.
        steps: Total target iteration count including warm-up.
        threads: Requested Numba thread count.
        cpus: Explicit logical CPU list.
        seed: Fresh RNG seed for the new chain.
        burnin: Optional burn-in override; defaults to the archived warm-up.

    Returns:
        Tuple ``(registry_row, spec, config, archived_rel, archived_digest)``
        containing the registry entry, model specification, expanded fresh-run
        configuration, archived settings path, and archived settings SHA-256.
    """
    # Load the archived settings slot that supplies the fixed proposal and PF setup.
    registry_row, _source, spec, configs, _z, _ll, _meta = load_chains(model)
    # Locate and fingerprint the archived settings file for provenance.
    archived_rel = f"{registry_row['chain_dir']}/{registry_row['settings'][chain_index]}"
    archived_path = ROOT / archived_rel
    archived_digest = sha256(archived_path)
    # Copy archived settings and remember the seed they originally used.
    cfg = dict(configs[chain_index])
    archived_seed = int(cfg.get("seed", -1))
    # Remove fields describing the historical run's stopping/continuation
    # bookkeeping; retain the numerical prior, proposal and PF settings.
    for key in (
        "continuation",
        "kernel",
        "experiment_source_hashes",
        "stage",
        "created",
        "old_posterior_samples_used",
        "initialization",
        "chain_index",
    ):
        cfg.pop(key, None)
    if model == "G0-separate":
        # G0-separate uses the explicit mixture kernel name in its settings.
        cfg["kernel"] = "mixture"
    if burnin is not None:
        # Allow a documented production burn-in without editing archive files.
        if int(burnin) < 0:
            raise ValueError("burnin must be nonnegative")
        cfg["warmup"] = int(burnin)
    warmup_value = int(cfg["warmup"])
    retained = int(steps) - warmup_value
    # Overlay fresh-run controls and version fingerprints.
    cfg.update(
        model=model,
        model_code=spec.model_code,
        threads=int(threads),
        cpu_affinity=[int(cpu) for cpu in cpus],
        seed=int(seed),
        iterations=int(steps),
        max_steps=int(steps),
        warmup=warmup_value,
        source_hashes=source_hashes(model),
        stop_rule=(
            f"fixed target of {steps} iterations "
            f"({warmup_value} burn-in + {retained} retained); "
            f"fresh RNG seed {seed}"
        ),
        sampling_stage=(
            "fresh fixed-proposal PMMH on authoritative Amplicon Summary "
            "observations and Kosambi-corrected kernel"
        ),
        fresh_run=True,
        fresh_PF_initialization=True,
        corrected_observations=True,
        kosambi_correction=True,
        archived_seed=archived_seed,
        archived_settings_file=archived_rel,
        archived_settings_sha256=archived_digest,
        repository_manifest_sha256=sha256(ROOT / "MANIFEST.sha256"),
        initialization="archived fixed initial_z; fresh PF particles and fresh RNG seed",
    )
    return registry_row, spec, cfg, archived_rel, archived_digest


def _empty_array(key: str, dimension: int) -> AnyArray:
    """Create a correctly shaped empty history array for one checkpoint key.

    Args:
        key: History key from :data:`KEYS`.
        dimension: Parameter-vector dimension.

    Returns:
        Empty NumPy array with the canonical dtype and trailing shape.
    """
    # Parameter trajectories need shape (iterations, dimension).
    if key in ("z",):
        return np.zeros((0, dimension), dtype=np.float64)
    # Per-panel histories retain six observation panels in their second axis.
    if key in ("panels", "pf_seeds"):
        return np.zeros((0, 6), dtype=np.int64 if key == "pf_seeds" else np.float64)
    if key in ("accepted", "pf_called", "zero_likelihood"):
        return np.zeros(0, dtype=bool)
    if key == "kind":
        return np.zeros(0, dtype=np.int64)
    return np.zeros(0, dtype=np.float64)


def main() -> int:
    """Validate arguments, build configuration, and run or resume one chain.

    Returns:
        Process exit code zero on completion or clean interruption.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=ORDER)
    parser.add_argument("--chain", type=int, choices=range(3), default=0)
    parser.add_argument(
        "--steps", type=int, required=True, help="total target iterations including warm-up"
    )
    parser.add_argument(
        "--burnin",
        type=int,
        default=None,
        help="burn-in iterations to discard (default: archived warm-up)",
    )
    parser.add_argument("--threads", type=int, required=True)
    parser.add_argument(
        "--cpus", required=True, help="comma-separated logical CPUs, e.g. 0-14,44-58"
    )
    parser.add_argument("--seed", type=int, required=True, help="fresh RNG seed for this chain")
    parser.add_argument("--out", required=True)
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="validate configuration/proposal/CPU affinity without writing or sampling",
    )
    parser.add_argument("--save-every", type=int, default=100)
    parser.add_argument("--status-every", type=float, default=30.0)
    args = parser.parse_args()

    if args.steps <= 0 or args.threads <= 0 or args.save_every <= 0 or args.status_every <= 0:
        parser.error("steps, threads, save-every and status-every must be positive")
    if args.burnin is not None and args.burnin < 0:
        parser.error("burnin must be nonnegative")
    if args.seed < 0:
        parser.error("seed must be nonnegative")
    # Resolve Linux CPU-affinity call dynamically so non-Linux hosts fail cleanly.
    sched_getaffinity = getattr(os, "sched_getaffinity", None)
    if sched_getaffinity is None:
        raise RuntimeError("scripts/refit.py requires Linux CPU affinity support")
    try:
        cpus = parse_cpus(args.cpus)
    except ValueError as exc:
        parser.error(str(exc))
    if len(cpus) != args.threads:
        parser.error(f"--threads {args.threads} does not match {len(cpus)} requested CPUs")
    # Ensure every requested logical CPU is currently available to this process.
    available = sorted(sched_getaffinity(0))
    missing = sorted(set(cpus) - set(available))
    if missing:
        raise RuntimeError(f"requested CPUs unavailable: {missing}; available={available}")

    # Resolve and validate the output directory before doing any work.
    out = Path(args.out).resolve()
    _validate_output_path(out)
    _registry_row, spec, cfg, archived_rel, archived_digest = _build_config(
        args.model,
        args.chain,
        args.steps,
        args.threads,
        cpus,
        args.seed,
        args.burnin,
    )
    # Warm-up must leave at least one retained iteration.
    warmup = int(cfg["warmup"])
    if args.steps <= warmup:
        parser.error(f"--steps must exceed burn-in/warmup ({warmup})")
    if args.seed == int(cfg["archived_seed"]):
        parser.error("fresh run must not reuse the archived seed")

    import numba

    # Respect Numba's configured maximum worker count for this process.
    max_threads = int(cast(Any, numba.config).NUMBA_NUM_THREADS)
    if args.threads > max_threads:
        raise RuntimeError(
            f"--threads {args.threads} exceeds NUMBA_NUM_THREADS={max_threads}; "
            "launch with NUMBA_NUM_THREADS matching the allocation"
        )

    mean = np.asarray(cfg.get("proposal_mean", cfg.get("mean")), dtype=float)
    covariance = np.asarray(
        cfg.get("proposal_covariance", cfg.get("covariance")), dtype=float
    )
    initial_z = np.asarray(cfg["initial_z"], dtype=float)
    # Validate proposal and starting-point dimensions before constructing Chain.
    dimension = spec.dimension
    if mean.shape != (dimension,) or covariance.shape != (dimension, dimension):
        raise ValueError("archived proposal shape does not match model dimension")
    if initial_z.shape != (dimension,):
        raise ValueError("archived initial_z shape does not match model dimension")
    if not np.isfinite(initial_z).all() or not np.isfinite(spec.log_prior_z(initial_z)):
        raise ValueError("archived initial_z is outside the prior support")

    evaluator = Evaluator(spec, cfg)
    # Chain construction also validates the Cholesky factors of the proposal.
    chain: Chain = Chain(
        mean,
        covariance,
        int(cfg["seed"]),
        evaluator,
        spec.affected_panels,
        spec.log_prior_z,
    )

    if args.check_only:
        # Report construction checks without creating output files or running PF.
        summary: dict[str, Any] = dict(
            passed=True,
            scope=(
                "configuration, proposal, CPU affinity and evaluator construction "
                "only; no PF or sampling"
            ),
            model=args.model,
            chain=args.chain,
            seed=args.seed,
            steps=args.steps,
            warmup=warmup,
            burnin=warmup,
            retained=args.steps - warmup,
            threads=args.threads,
            cpus=cpus,
            numba_max_threads=max_threads,
            archived_settings=archived_rel,
            archived_settings_sha256=archived_digest,
            observation_sha256=sha256(ROOT / f"models/{args.model}/data/observations.npz"),
            kernel_sha256=sha256(ROOT / f"models/{args.model}/data/transition_kernel.npz"),
            points_evaluated=0,
        )
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0

    checkpoint = out / "chain.npz"
    settings_path = out / "settings.json"
    if out.exists() and any(out.iterdir()) and not checkpoint.exists():
        raise RuntimeError(f"Nonempty output directory without a checkpoint: {out}")
    out.mkdir(parents=True, exist_ok=True)

    if checkpoint.exists():
        # Resume requires identical settings JSON; any code/config drift aborts.
        if not settings_path.is_file():
            raise RuntimeError(f"Checkpoint exists without settings.json: {out}")
        existing_cfg = json.loads(settings_path.read_text())
        if existing_cfg != cfg:
            raise RuntimeError("Existing checkpoint settings differ from requested configuration")
        config_digest = sha256(settings_path)
    else:
        # Persist immutable settings on first run before allocating history.
        _atomic_json(settings_path, cfg)
        config_digest = sha256(settings_path)

    configure_threads(cfg)
    history: dict[str, list[Any]] = {key: [] for key in KEYS}
    previous_seconds = 0.0
    started = time.monotonic()
    if checkpoint.exists():
        # Validate and restore the complete extended PMMH state.
        with np.load(checkpoint, allow_pickle=False) as saved:
            if str(saved["config_sha256"]) != config_digest:
                raise RuntimeError("Checkpoint config digest mismatch")
            for key in KEYS:
                # Every history array must agree on number of iterations.
                values = saved[key]
                if key == "z" and values.shape != (len(values), dimension):
                    raise RuntimeError("Checkpoint z shape mismatch")
                if values.ndim == 0:
                    raise RuntimeError(
                        f"Checkpoint history array has unexpected scalar shape: {key}"
                    )
                history[key] = list(values)
            lengths = {len(history[key]) for key in KEYS}
            if len(lengths) != 1:
                raise RuntimeError("Checkpoint history lengths differ")
            n = len(history["z"])
            if n > args.steps:
                raise RuntimeError(f"Checkpoint has {n} iterations, exceeding target {args.steps}")
            if int(saved["warmup"]) != warmup:
                raise RuntimeError("Checkpoint warmup mismatch")
            if "fresh_run" in saved and not bool(saved["fresh_run"]):
                raise RuntimeError("Checkpoint is not marked as a fresh run")
            previous_seconds = float(saved["seconds"])
            if n:
                # Prefer explicit current-state fields; fall back to history tails.
                restore_z = (
                    saved["current_z"] if "current_z" in saved else saved["z"][-1]
                )
                restore_panels = (
                    saved["current_panels"] if "current_panels" in saved else saved["panels"][-1]
                )
                restore_seeds = (
                    saved["current_pf_seeds"]
                    if "current_pf_seeds" in saved
                    else saved["pf_seeds"][-1]
                )
            else:
                if not {"current_z", "current_panels", "current_pf_seeds"} <= set(saved.files):
                    raise RuntimeError("Initialized checkpoint lacks current chain state")
                restore_z = saved["current_z"]
                restore_panels = saved["current_panels"]
                restore_seeds = saved["current_pf_seeds"]
            chain.restore(
                restore_z,
                restore_panels,
                restore_seeds,
                json.loads(str(saved["rng_state"])),
            )
            resumed = True
    else:
        # Fresh initialization draws the initial panel seeds and likelihoods.
        chain.initialize(initial_z)
        resumed = False

    stop = False

    def stopping(_signum: int, _frame: FrameType | None) -> None:
        """Request a clean stop after the current iteration.

        Args:
            _signum: Received POSIX signal number.
            _frame: Current interpreter frame (unused).
        """
        nonlocal stop
        stop = True

    signal.signal(signal.SIGTERM, stopping)
    signal.signal(signal.SIGINT, stopping)

    def save(state: str, error: str | None = None) -> dict[str, Any]:
        """Atomically checkpoint chain arrays, RNG state and status metadata.

        Args:
            state: Lifecycle label such as ``"running"`` or ``"completed"``.
            error: Optional error string recorded when the loop fails.

        Returns:
            The status dictionary also written to ``status.json``.
        """
        # Cumulative wall time includes time accumulated before an interrupted resume.
        n = len(history["z"])
        seconds = previous_seconds + (time.monotonic() - started)
        # Materialize history arrays; empty histories get canonical shapes.
        arrays: dict[str, AnyArray] = {}
        for key in KEYS:
            if history[key]:
                arrays[key] = np.asarray(history[key])
            else:
                arrays[key] = _empty_array(key, dimension)
        # Write checkpoint to a temporary file then atomically replace chain.npz.
        temp = out / "chain.tmp"
        with temp.open("wb") as handle:
            np.savez_compressed(
                handle,
                **arrays,
                warmup=np.array(warmup),
                rng_state=np.array(json.dumps(chain.rng.bit_generator.state)),
                seconds=np.array(seconds),
                config_sha256=np.array(config_digest),
                fresh_run=np.array(True),
                current_z=chain.z.copy(),
                current_panels=chain.panels.copy(),
                current_pf_seeds=chain.seeds.copy(),
            )
        temp.replace(checkpoint)
        # Compute recent throughput and acceptance for monitoring.
        steps_arr = history["step_seconds"]
        post = history["accepted"][warmup:] if n > warmup else []
        status: dict[str, Any] = dict(
            model=args.model,
            chain=args.chain,
            state=state,
            host=socket.gethostname(),
            pid=os.getpid(),
            updated=now(),
            iterations=n,
            target=args.steps,
            remaining=max(0, args.steps - n),
            warmup=warmup,
            retained=max(0, n - warmup),
            seconds=seconds,
            mean_step_seconds=float(sum(steps_arr) / len(steps_arr)) if steps_arr else None,
            recent_step_seconds=(
                float(np.mean(steps_arr[-min(100, len(steps_arr)):])) if steps_arr else None
            ),
            acceptance=float(np.mean(history["accepted"])) if n else None,
            acceptance_post_warmup=float(np.mean(post)) if post else None,
            threads=args.threads,
            cpu_affinity=cpus,
            seed=args.seed,
            out=str(out),
            archived_settings=archived_rel,
            archived_settings_sha256=archived_digest,
            config_sha256=config_digest,
            resumed=resumed,
        )
        if error:
            status["error"] = error
        _atomic_json(out / "status.json", status)
        print(json.dumps(status, ensure_ascii=False), flush=True)
        return status

    save("initialized" if not resumed else "running")
    if len(history["z"]) >= args.steps:
        stop = False
    last_save = time.monotonic()
    try:
        # Iterate until the fixed target or a graceful signal stop.
        while len(history["z"]) < args.steps and not stop:
            # Measure one full PMMH proposal/evaluation/acceptance step.
            tick = time.monotonic()
            kind, accepted, called, zero = chain.step()
            # Append the complete extended state and per-step diagnostics.
            history["z"].append(chain.z.copy())
            history["panels"].append(chain.panels.copy())
            history["pf_seeds"].append(chain.seeds.copy())
            history["accepted"].append(bool(accepted))
            history["kind"].append(int(kind))
            history["pf_called"].append(bool(called))
            history["zero_likelihood"].append(bool(zero))
            history["step_seconds"].append(float(time.monotonic() - tick))
            # Save periodically by iteration count or elapsed wall time.
            n = len(history["z"])
            if n % args.save_every == 0 or time.monotonic() - last_save >= args.status_every:
                save("running")
                last_save = time.monotonic()
    except Exception as exc:
        # Record failure without discarding the last valid checkpoint.
        save("failed", error=repr(exc))
        raise
    completed = len(history["z"]) >= args.steps
    final_state = "completed" if completed else "interrupted"
    status = save(final_state)
    if completed:
        # Write completion metadata once with final metrics and source fingerprints.
        _atomic_json(
            out / "completion.json",
            dict(
                model=args.model,
                chain=args.chain,
                state="completed",
                steps=len(history["z"]),
                target=args.steps,
                warmup=warmup,
                seed=args.seed,
                threads=args.threads,
                cpu_affinity=cpus,
                seconds=status["seconds"],
                mean_step_seconds=status["mean_step_seconds"],
                acceptance=status["acceptance"],
                acceptance_post_warmup=status["acceptance_post_warmup"],
                archived_settings=archived_rel,
                archived_settings_sha256=archived_digest,
                config_sha256=config_digest,
                source_hashes=cfg["source_hashes"],
                finished=now(),
                note=(
                    "Fresh fixed-proposal PMMH run on authoritative Amplicon Summary "
                    "observations with the Kosambi-corrected kernel; archived chains "
                    "and evidence were not overwritten or reused."
                ),
            ),
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
