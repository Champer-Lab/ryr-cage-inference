"""Read-only access to the archived observation data, settings and chains.

The functions in this module intentionally target the frozen legacy archive
described by ``model_registry.json``. Fresh production chains live outside the
archive and must not be loaded through these fixed paths.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from .inference.specs import MODELS, ModelSpec
from .paths import ROOT
from .types import Config, FloatArray


def registry() -> list[dict[str, Any]]:
    """Return the parsed model registry.

    Returns:
        A list of registry dictionaries in canonical model order.
    """
    return json.loads((ROOT / "model_registry.json").read_text())


def entry(key: str) -> dict[str, Any]:
    """Return the registry row for one model.

    Args:
        key: Model identifier such as ``"Simple"`` or ``"G0+Bdom"``.

    Returns:
        The matching registry dictionary.

    Raises:
        StopIteration: If the registry has no entry for ``key``.
    """
    return next(row for row in registry() if row["id"] == key)


def sha(path: str | Path) -> str:
    """Return the SHA-256 digest of a file.

    Args:
        path: Path to the file whose bytes should be hashed.

    Returns:
        Lowercase hexadecimal SHA-256 digest.
    """
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path: str | Path, value: Any) -> None:
    """Write JSON with deterministic formatting and NumPy-aware conversion.

    Non-finite floating-point values are serialized as ``null`` so the output
    remains strict JSON.

    Args:
        path: Destination path. Parent directories are created as needed.
        value: JSON-compatible object, possibly containing NumPy scalars or
            arrays.
    """

    def clean(item: Any) -> Any:
        """Recursively convert NumPy values to strict JSON-compatible values.

        Args:
            item: Object to convert.

        Returns:
            Converted object with non-finite floats replaced by ``None``.
        """
        if isinstance(item, dict):
            return {key: clean(nested) for key, nested in item.items()}
        if isinstance(item, (list, tuple)):
            return [clean(nested) for nested in item]
        if isinstance(item, (float, np.floating)):
            return float(item) if np.isfinite(item) else None
        if isinstance(item, np.integer):
            return int(item)
        if isinstance(item, np.ndarray):
            return clean(item.tolist())
        return item

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(clean(value), ensure_ascii=False, indent=2) + "\n")


def load_chains(
    key: str, verify: bool = True
) -> tuple[
    dict[str, Any],
    Path,
    ModelSpec,
    list[Config],
    FloatArray,
    FloatArray,
    list[dict[str, Any]],
]:
    """Load the common retained portion of the three archived chains.

    Args:
        key: Model identifier in ``MODELS``.
        verify: If True, verify each chain file against its registered SHA-256
            and verify the stored settings digest when present.

    Returns:
        A tuple ``(row, source, spec, cfgs, z, ll, meta)`` containing the
        registry entry, model directory, model specification, three settings
        dictionaries, three chains trimmed to their common post-warm-up
        length, their summed panel log likelihoods, and per-chain metadata.

    Raises:
        KeyError: If ``key`` is not a supported model identifier.
        AssertionError: If archive integrity or chain consistency checks fail.
    """
    if key not in MODELS:
        raise KeyError(key)
    # Resolve registry paths, the package specification and chain folder.
    row = entry(key)
    source = ROOT / row["model_dir"]
    spec = MODELS[key]
    folder = ROOT / row["chain_dir"]
    # Collect per-chain arrays, likelihoods, metadata and settings.
    zs: list[FloatArray] = []
    lls: list[FloatArray] = []
    meta: list[dict[str, Any]] = []
    cfgs: list[Config] = []
    # Load and validate each of the three archived chains.
    for index in range(3):
        # Locate the chain NPZ and its matching settings JSON.
        path = folder / f"chain_{index}.npz"
        config_path = folder / row["settings"][index]
        config = json.loads(config_path.read_text())
        cfgs.append(config)
        # Verify registered chain bytes before reading any arrays.
        if verify:
            assert sha(path) == row["chains"][index]["sha256"], path
        with np.load(path) as saved:
            # Discard warm-up rows and keep physical parameter draws.
            warmup = int(saved["warmup"])
            zs.append(saved["z"][warmup:].copy())
            lls.append(saved["panels"][warmup:].sum(axis=1))
            # Verify that the stored digest matches the accompanying settings.
            if "config_sha256" in saved and verify:
                stored = str(saved["config_sha256"])
                # Historical runners used either literal file bytes or sorted JSON.
                assert stored in [
                    sha(config_path),
                    hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest(),
                ], (key, "settings digest")
            meta.append(
                dict(
                    chain=index + 1,
                    iterations=len(saved["z"]),
                    burnin=warmup,
                    retained=len(zs[-1]),
                    acceptance=float(saved["accepted"][warmup:].mean()),
                    mean_step_seconds=float(saved["step_seconds"].mean())
                    if "step_seconds" in saved
                    else None,
                )
            )
    # All downstream diagnostics use the common retained prefix across chains.
    count = min(map(len, zs))
    z = np.array([chain[:count] for chain in zs], dtype=float)
    ll = np.array([chain[:count] for chain in lls], dtype=float)
    # Guard against non-finite saved likelihoods and mismatched settings.
    assert np.isfinite(ll).all()
    assert all(c["particles_per_panel"] == cfgs[0]["particles_per_panel"] for c in cfgs)
    assert cfgs[0]["priors"] == spec.prior_rows()
    return row, source, spec, cfgs, z, ll, meta


LABELS: dict[str, str] = {
    "Cas9_C_per_copy_fitness": "Cas9 per-copy fitness",
    "gRNA_D_per_copy_fitness": "gRNA per-copy fitness",
    "RYR_I_per_copy_fitness": "RYR-I per-copy fitness",
    "RYR_WT_I_fitness": "RYR WT/I fitness",
    "RYR_I_I_fitness": "RYR I/I fitness",
    "parental_contribution_ratio_rho": "Parental contribution ratio",
    "embryo_gRNA_WT_to_R": "gRNA embryo resistance",
    "embryo_RYR_WT_to_R": "RYR embryo resistance",
    "shared_all_cages_G0_gRNA_carrier_factor": "G0 release fitness multiplier",
    "background_B_per_copy_fitness": "Background B per-copy fitness",
    "background_Bb_fitness": "Background Bb fitness",
    "background_B_carrier_fitness": "Background B-carrier fitness",
}
