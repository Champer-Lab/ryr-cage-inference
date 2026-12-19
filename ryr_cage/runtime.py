"""Process-level numerical runtime helpers.

The production runner binds each chain to an explicit set of logical CPUs.
Keeping that setup here makes CPU affinity and Numba thread configuration
consistent between validation and long-running inference scripts.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

from numba import set_num_threads

from .paths import ROOT
from .types import Config


def configure_threads(config: Config) -> None:
    """Bind this process to its configured CPUs and Numba thread count.

    Args:
        config: Chain configuration containing ``cpu_affinity`` (logical CPU
            identifiers) and ``threads`` (requested Numba worker count).

    Raises:
        RuntimeError: If any requested logical CPU is unavailable.
    """
    sched_getaffinity = getattr(os, "sched_getaffinity", None)
    sched_setaffinity = getattr(os, "sched_setaffinity", None)
    if sched_getaffinity is None or sched_setaffinity is None:
        raise RuntimeError("Linux CPU affinity support is required")
    available: set[int] = set(sched_getaffinity(0))
    requested: set[int] = set(config["cpu_affinity"])
    if not requested.issubset(available):
        raise RuntimeError(
            f"Requested CPUs {sorted(requested)} are not available; available={sorted(available)}"
        )
    sched_setaffinity(0, requested)
    set_num_threads(int(config["threads"]))


def source_hashes(model: str | None = None) -> dict[str, str]:
    """Fingerprint canonical code and, optionally, one model's data directory.

    Args:
        model: Optional model identifier such as ``"Bdom"``. When supplied,
            all files in ``models/<model>/data`` are included in the digest.

    Returns:
        Mapping from repository-relative POSIX path to SHA-256 hex digest.
    """
    package = Path(__file__).resolve().parent
    paths = [path for path in package.rglob("*.py") if "__pycache__" not in path.parts]
    if model is not None:
        paths += [path for path in (ROOT / "models" / model / "data").glob("*") if path.is_file()]
    return {
        path.relative_to(ROOT).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(paths)
    }
