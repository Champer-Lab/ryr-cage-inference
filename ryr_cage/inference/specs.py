"""The four inferential models: prior transforms and parameter definitions.

All models share the first six parameters. They differ only by model code and
the optional G0 or unlinked-background fitness terms. Each ``ModelSpec`` also
stores the prior support and coordinate transforms used by PMMH.

Log-uniform parameters are sampled as ``log(x)``; Uniform(0,1) parameters are
sampled as ``logit(p)``. The transformed prior density includes the Jacobian
of these coordinate transforms so PMMH targets the intended physical prior.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import numpy.typing as npt

from ..types import FloatArray

LOG = "bounded_log_uniform"
UNIT = "uniform_0_1"


def _expit(value: npt.ArrayLike) -> FloatArray:
    """Apply the numerically stable logistic transform.

    Args:
        value: Scalar or NumPy array of log-odds values.

    Returns:
        Array with the same shape containing probabilities in ``(0, 1)``.
    """
    # Convert input to a float array while preserving its shape.
    value = np.asarray(value, dtype=float)
    result = np.empty_like(value)
    # Use the positive/negative branch of the logistic function separately
    # to avoid overflow in exp for large log-odds values.
    positive = value >= 0
    result[positive] = 1.0 / (1.0 + np.exp(-value[positive]))
    exponential = np.exp(value[~positive])
    result[~positive] = exponential / (1.0 + exponential)
    return result


def _logit(value: npt.ArrayLike) -> FloatArray:
    """Transform probabilities to log-odds without changing array shape.

    Args:
        value: Scalar or NumPy array of probabilities strictly inside (0, 1).

    Returns:
        Array with the same shape containing ``log(p) - log1p(-p)``.
    """
    # Convert input to a float array and evaluate log-odds stably.
    value = np.asarray(value, dtype=float)
    return np.log(value) - np.log1p(-value)


@dataclass(frozen=True)
class ModelSpec:
    """Immutable specification of one inferential model.

    Attributes:
        name: Short model identifier used in files and registry entries.
        description: Human-readable description of the fitness structure.
        parameter_names: Physical-scale parameter names in canonical order.
        prior_types: Prior family for each parameter (``LOG`` or ``UNIT``).
        lower: Lower prior support bound for each physical parameter.
        upper: Upper prior support bound for each physical parameter.
        start: Default physical starting values used for prior diagnostics.
        pilot_scale: Pilot-proposal scale for each parameter.
        particle_counts: Student-t particle counts per observation panel.
        seed: Default model-level seed used to generate pilot streams.
        model_code: Integer code consumed by the particle-filter kernels.
    """

    name: str
    description: str
    parameter_names: tuple[str, ...]
    prior_types: tuple[str, ...]
    lower: tuple[float, ...]
    upper: tuple[float, ...]
    start: tuple[float, ...]
    pilot_scale: tuple[float, ...]
    particle_counts: tuple[int, ...]
    seed: int
    model_code: int = 0

    @property
    def dimension(self) -> int:
        """Return the number of sampled parameters.

        Returns:
            Integer length of ``parameter_names``.
        """
        return len(self.parameter_names)

    def to_z(self, physical: npt.ArrayLike) -> FloatArray:
        """Map physical parameters to unconstrained sampling coordinates.

        Log-uniform parameters are sampled as ``log(x)`` and Uniform(0,1)
        parameters as ``logit(x)``.

        Args:
            physical: Array whose final axis indexes model parameters.

        Returns:
            Transformed array with the same shape.

        Raises:
            ValueError: If the final axis has the wrong size or a Uniform(0,1)
                parameter lies outside the open unit interval.
        """
        # Convert to float and verify the final axis length matches the model.
        physical = np.asarray(physical, dtype=float)
        if physical.shape[-1] != self.dimension:
            raise ValueError(f"{self.name} expects {self.dimension} parameters")
        # Allocate transformed coordinates with the same shape as input.
        result = np.empty_like(physical)
        # Apply each parameter's coordinate transform according to prior type.
        for index, kind in enumerate(self.prior_types):
            if kind == LOG:
                # Log-uniform parameters use the log coordinate.
                result[..., index] = np.log(physical[..., index])
            else:
                # Unit-interval rates must be strictly inside (0, 1).
                value = physical[..., index]
                if np.any((value <= 0.0) | (value >= 1.0)):
                    raise ValueError("Uniform-rate values must be strictly inside (0,1)")
                # Map physical probability to unconstrained logit coordinate.
                result[..., index] = _logit(value)
        return result

    def from_z(self, z: npt.ArrayLike) -> FloatArray:
        """Map unconstrained coordinates back to physical parameters.

        Args:
            z: Array whose final axis indexes unconstrained coordinates.

        Returns:
            Physical-scale array with the same shape.

        Raises:
            ValueError: If the final axis has the wrong size.
        """
        # Convert to float and validate the sampled dimension.
        z = np.asarray(z, dtype=float)
        if z.shape[-1] != self.dimension:
            raise ValueError(f"{self.name} expects {self.dimension} coordinates")
        # Invert the log/logit transforms parameter by parameter.
        result = np.empty_like(z)
        for index, kind in enumerate(self.prior_types):
            # exp maps log coordinates to positive physical parameters;
            # expit maps logits back to probabilities in (0, 1).
            result[..., index] = np.exp(z[..., index]) if kind == LOG else _expit(z[..., index])
        return result

    def log_prior_z(self, z: npt.ArrayLike) -> float:
        """Evaluate the normalized prior density in transformed coordinates.

        The Jacobian of the log/logit coordinate transforms is included.

        Args:
            z: One-dimensional unconstrained parameter vector.

        Returns:
            Log density, or ``-inf`` when ``z`` has the wrong shape, contains a
            non-finite value, or lies outside the transformed prior support.
        """
        # This method evaluates a single vector, so require exact one-D shape.
        z = np.asarray(z, dtype=float)
        if z.shape != (self.dimension,) or not np.isfinite(z).all():
            return -np.inf
        # Accumulate log prior density in transformed coordinates.
        total = 0.0
        for index, kind in enumerate(self.prior_types):
            if kind == LOG:
                # Log-uniform bounds become log(lower) and log(upper).
                low = math.log(self.lower[index])
                high = math.log(self.upper[index])
                if z[index] < low or z[index] > high:
                    return -np.inf
                # Jacobian-adjusted normalized density is 1 / (high - low).
                total -= math.log(high - low)
            else:
                # Uniform(0,1) in physical p and z=logit(p): Jacobian p(1-p).
                # log(expit(z) * (1 - expit(z))) = -softplus(-z) - softplus(z).
                total += -np.logaddexp(0.0, -z[index]) - np.logaddexp(0.0, z[index])
        return float(total)

    def affected_panels(self, index: int) -> tuple[int, ...]:
        """Return observation panels whose likelihood may change after a step.

        Cas9 and embryo conversion only affect the three Cas9-positive cages,
        so coordinate updates of those parameters can reuse the other panels.

        Args:
            index: Zero-based parameter coordinate index.

        Returns:
            Tuple of affected observation-panel indices.
        """
        # Cas9 and embryo conversion only operate in the three Cas9-positive cages.
        # Coordinates 0, 4 and 5 are Cas9 fitness and two embryo rates.
        if index in (0, 4, 5):
            return (0, 1, 2)
        # All other fitness/background parameters can affect every cage.
        return tuple(range(6))

    def prior_rows(self) -> list[dict[str, Any]]:
        """Return serializable prior descriptions in parameter order.

        Returns:
            List of dictionaries with parameter name, distribution label, and
            lower/upper support bounds.
        """
        # Pair each parameter with its prior family and support bounds.
        return [
            {
                "parameter": name,
                "distribution": (
                    f"log-uniform({low}, {high})" if kind == LOG else "Uniform(0, 1)"
                ),
                "lower": low,
                "upper": high,
            }
            for name, kind, low, high in zip(
                self.parameter_names, self.prior_types, self.lower, self.upper, strict=False
            )
        ]


# Base G0-separate model definition shared by Simple and extended models.
G0_SEPARATE: ModelSpec = ModelSpec(
    name="G0-separate",
    description=(
        "G0-separate fitness structure with one multiplicative RYR-I per-copy fitness, "
        "plus estimated gRNA and RYR embryo WT-to-R resistance probabilities."
    ),
    parameter_names=(
        "Cas9_C_per_copy_fitness",
        "gRNA_D_per_copy_fitness",
        "RYR_I_per_copy_fitness",
        "parental_contribution_ratio_rho",
        "embryo_gRNA_WT_to_R",
        "embryo_RYR_WT_to_R",
        "shared_all_cages_G0_gRNA_carrier_factor",
    ),
    prior_types=(LOG, LOG, LOG, LOG, UNIT, UNIT, LOG),
    lower=(0.25, 0.25, 0.25, 0.01, 0.0, 0.0, 0.25),
    upper=(4.0, 4.0, 4.0, 5.0, 1.0, 1.0, 40.0),
    start=(1.0, 1.0, 1.25, 0.25, 0.35, 0.35, 3.0),
    pilot_scale=(0.07, 0.06, 0.10, 0.28, 0.55, 0.55, 0.40),
    particle_counts=(512, 8192, 4096, 128, 1024, 512),
    seed=2026124501,
)


# Simple drops the shared G0 gRNA-carrier multiplier (last parameter).
SIMPLE: ModelSpec = replace(
    G0_SEPARATE,
    name="Simple",
    description="Simple model plus two embryo resistance rates; no G0 effect",
    **{
        key: getattr(G0_SEPARATE, key)[:6]
        for key in ("parameter_names", "prior_types", "lower", "upper", "start", "pilot_scale")
    },
)

# Bdom adds an unlinked dominant background carrier fitness parameter.
BDOM: ModelSpec = replace(
    SIMPLE,
    name="Bdom",
    model_code=3,
    description="Unlinked background: bb=1, Bb=BB=s; all generations included",
    parameter_names=(*SIMPLE.parameter_names, "background_B_carrier_fitness"),
    prior_types=(*SIMPLE.prior_types, LOG),
    lower=(*SIMPLE.lower, 0.25),
    upper=(*SIMPLE.upper, 10.0),
    start=(1.0, 1.0, 1.05, 0.32, 0.36, 0.30, 4.5),
    pilot_scale=(*SIMPLE.pilot_scale, 0.4),
)

# G0+Bdom adds both dominant background fitness and the transient G0 multiplier.
G0_BDOM: ModelSpec = replace(
    SIMPLE,
    name="G0+Bdom",
    model_code=4,
    description="Bdom plus shared nonheritable G0 multiplier; all generations included",
    parameter_names=(
        *SIMPLE.parameter_names,
        "background_B_carrier_fitness",
        "shared_all_cages_G0_gRNA_carrier_factor",
    ),
    prior_types=(*SIMPLE.prior_types, LOG, LOG),
    lower=(*SIMPLE.lower, 0.25, 0.25),
    upper=(*SIMPLE.upper, 10.0, 40.0),
    start=(1.0, 1.0, 1.05, 0.32, 0.36, 0.30, 2.2, 2.2),
    pilot_scale=(*SIMPLE.pilot_scale, 0.4, 0.5),
)

# Registry lookup and canonical display/order tuple for the four models.
MODELS: dict[str, ModelSpec] = {
    "Simple": SIMPLE,
    "G0-separate": G0_SEPARATE,
    "Bdom": BDOM,
    "G0+Bdom": G0_BDOM,
}
ORDER: tuple[str, ...] = ("Simple", "G0-separate", "Bdom", "G0+Bdom")
