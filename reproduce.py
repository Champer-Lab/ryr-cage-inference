#!/usr/bin/env python3
"""Stages of the four-model cage analysis.

The pipeline reads the archived observation arrays, posterior chains and
auxiliary draws at the paths recorded in ``model_registry.json``. Their layout
is documented in ``docs/inputs.md``. Each stage is delegated to a thin script
under ``scripts/`` with child numerical libraries pinned to safe thread counts.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent

MODES: dict[str, str] = {
    "saved": (
        "posterior summaries, diagnostics, tables, figures and workbook from "
        "the archived chains"
    ),
    "assemble": "only the table, figure and report assembly step",
    "predictions": (
        "draw new forward simulations with new seeds, then rebuild figures"
    ),
    "evidence": "recompute marginal likelihoods from the archived chains",
    "validate": (
        "recompute one saved particle-filter state from its recorded "
        "parameters and seeds"
    ),
}


def frozen_entries() -> list[dict[str, Any]]:
    """Return registry entries whose status is ``frozen``.

    Returns:
        List of frozen model registry dictionaries in registry order.
    """
    return [
        row
        for row in json.loads((ROOT / "model_registry.json").read_text())
        if row["status"] == "frozen"
    ]


def expected_inputs(entries: list[dict[str, Any]]) -> list[Path]:
    """List observation and archived-chain paths required by registry entries.

    Args:
        entries: Registry dictionaries to inspect.

    Returns:
        List of absolute input paths for observations and three chains per
        model.
    """
    paths = []
    for row in entries:
        # Corrected observation arrays are required for every selected model.
        paths.append(ROOT / row["model_dir"] / "data" / "observations.npz")
        folder = ROOT / row["chain_dir"]
        # All three archived chain checkpoints must be present.
        paths.extend(folder / f"chain_{i}.npz" for i in range(3))
    return paths


def report_missing(paths: list[Path]) -> None:
    """Print a concise missing-input diagnostic to standard error.

    Args:
        paths: Missing input paths, relative to :data:`ROOT` when possible.
    """
    print(
        "Cannot run: this repository ships the code but not the analysis inputs.",
        file=sys.stderr,
    )
    for path in paths[:6]:
        print(f"  missing {path.relative_to(ROOT)}", file=sys.stderr)
    if len(paths) > 6:
        print(f"  ... and {len(paths) - 6} more", file=sys.stderr)
    print(
        "\nSee docs/inputs.md for the expected files and their array layout.",
        file=sys.stderr,
    )


def main() -> int:
    """Parse command-line options and run the requested analysis stage.

    Returns:
        Process exit code: zero on success, three when expected inputs are
        missing, or argparse's error status for invalid model identifiers.
    """
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="modes:\n"
        + "\n".join(f"  {key:<12} {value}" for key, value in MODES.items()),
    )
    parser.add_argument(
        "--mode",
        choices=list(MODES),
        default="saved",
        help="stage to run (default: saved)",
    )
    parser.add_argument("--models", nargs="+", help="subset of the four frozen model ids")
    parser.add_argument(
        "--update-original-workbook",
        action="store_true",
        help="also write into the workbook named by validation/workbook_input.json",
    )
    args = parser.parse_args()

    # Resolve frozen registry entries and validate requested model subset.
    entries = frozen_entries()
    available = [row["id"] for row in entries]
    if args.models:
        unknown = [model for model in args.models if model not in available]
        if unknown:
            parser.error(
                "unknown model id(s): "
                + ", ".join(unknown)
                + "; available: "
                + ", ".join(available)
            )
    selected = [
        row for row in entries if not args.models or row["id"] in args.models
    ]

    # Fail early with a compact list of any missing archive inputs.
    missing = [path for path in expected_inputs(selected) if not path.is_file()]
    if missing:
        report_missing(missing)
        return 3

    # Keep child numerical libraries single-threaded; these stages do not run
    # long particle filters except for the explicit validate stage.
    # Force reproducible single-threaded BLAS/OMP/Numba settings in child stages.
    env = dict(
        os.environ,
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        NUMBA_NUM_THREADS="1",
        MPLBACKEND="Agg",
    )
    env.setdefault(
        "MPLCONFIGDIR",
        str(Path(os.environ.get("TMPDIR", "/tmp")) / "matplotlib-cache"),
    )

    def run(script: str, *extra: str) -> None:
        """Run one sibling analysis script with the configured environment.

        Args:
            script: Script filename under ``scripts/``.
            *extra: Additional command-line arguments passed unchanged.

        Raises:
            subprocess.CalledProcessError: If the child exits unsuccessfully.
        """
        subprocess.run(
            [sys.executable, str(ROOT / "scripts" / script), *extra],
            cwd=ROOT,
            env=env,
            check=True,
        )

    for row in selected:
        model = row["id"]
        # Analyze saved chains and optionally draw predictive simulations.
        if args.mode in ["saved", "predictions"]:
            run(
                "analyze_model.py",
                "--model",
                model,
                *(
                    ["--force-simulations"]
                    if args.mode == "predictions"
                    else []
                ),
            )
        # Recompute evidence only from archived cached support draws.
        if args.mode in ["saved", "evidence"]:
            run("evidence_cached.py", "--model", model)
        # Validate one saved particle-filter state with exact seeds.
        if args.mode == "validate":
            run("validate_checkpoint.py", "--model", model)
    # Assemble common tables, figures and workbook after model-level stages.
    if args.mode in ["saved", "predictions", "evidence", "assemble"]:
        run(
            "assemble.py",
            *(
                ["--update-original-workbook"]
                if args.update_original_workbook
                else []
            ),
        )
    print("Completed", args.mode, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
