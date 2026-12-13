"""M2 with two estimated embryo WT-to-R resistance probabilities."""
from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np


LOG = "bounded_log_uniform"
UNIT = "uniform_0_1"


def _expit(value):
    value = np.asarray(value, dtype=float)
    result = np.empty_like(value)
    positive = value >= 0
    result[positive] = 1.0 / (1.0 + np.exp(-value[positive]))
    exponential = np.exp(value[~positive])
    result[~positive] = exponential / (1.0 + exponential)
    return result


def _logit(value):
    value = np.asarray(value, dtype=float)
    return np.log(value) - np.log1p(-value)


@dataclass(frozen=True)
class ModelSpec:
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
    def dimension(self):
        return len(self.parameter_names)

    def to_z(self, physical):
        physical = np.asarray(physical, dtype=float)
        if physical.shape[-1] != self.dimension:
            raise ValueError(f"{self.name} expects {self.dimension} parameters")
        result = np.empty_like(physical)
        for index, kind in enumerate(self.prior_types):
            if kind == LOG:
                result[..., index] = np.log(physical[..., index])
            else:
                value = physical[..., index]
                if np.any((value <= 0.0) | (value >= 1.0)):
                    raise ValueError("Uniform-rate values must be strictly inside (0,1)")
                result[..., index] = _logit(value)
        return result

    def from_z(self, z):
        z = np.asarray(z, dtype=float)
        if z.shape[-1] != self.dimension:
            raise ValueError(f"{self.name} expects {self.dimension} coordinates")
        result = np.empty_like(z)
        for index, kind in enumerate(self.prior_types):
            result[..., index] = np.exp(z[..., index]) if kind == LOG else _expit(z[..., index])
        return result

    def log_prior_z(self, z):
        """Normalized prior density after log/logit coordinate transforms."""
        z = np.asarray(z, dtype=float)
        if z.shape != (self.dimension,) or not np.isfinite(z).all():
            return -np.inf
        total = 0.0
        for index, kind in enumerate(self.prior_types):
            if kind == LOG:
                low = math.log(self.lower[index])
                high = math.log(self.upper[index])
                if z[index] < low or z[index] > high:
                    return -np.inf
                total -= math.log(high - low)
            else:
                # Uniform(0,1) in physical p and z=logit(p): Jacobian p(1-p).
                total += -np.logaddexp(0.0, -z[index]) - np.logaddexp(0.0, z[index])
        return float(total)

    def affected_panels(self, index):
        # Cas9 and embryo conversion only operate in the three Cas9-positive cages.
        if index in (0, 4, 5):
            return (0, 1, 2)
        return tuple(range(6))

    def prior_rows(self):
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
                self.parameter_names, self.prior_types, self.lower, self.upper
            )
        ]


M2ER = ModelSpec(
    name="M2ER",
    description=(
        "M2 fitness structure with one multiplicative RYR-I per-copy fitness, "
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


MODELS = {"M2ER": M2ER}
ORDER = ("M2ER",)
