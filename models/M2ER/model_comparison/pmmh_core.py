"""Generic pseudo-marginal Metropolis--Hastings transition for M4 and M5."""
from __future__ import annotations

from datetime import datetime
import json
import math
from pathlib import Path

import numpy as np

from .bayes_core import student_draw, student_logpdf

ROOT = Path(__file__).resolve().parents[1]


def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _finite_json(value):
    if isinstance(value, dict):
        return {key: _finite_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_finite_json(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def atomic_json(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(
        json.dumps(_finite_json(value), indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )
    temp.replace(path)


def atomic_npz(path, **values):
    path = Path(path)
    temp = path.with_suffix(".tmp")
    with temp.open("wb") as stream:
        np.savez_compressed(stream, **values)
    temp.replace(path)


class Chain:
    """One fixed-kernel block PMMH chain in unconstrained coordinates."""

    def __init__(self, mean, covariance, seed, evaluator, affected, log_prior):
        self.mean = np.asarray(mean)
        self.covariance = np.asarray(covariance)
        self.log_prior = log_prior
        self.rng = np.random.default_rng(seed)
        self.evaluator = evaluator
        self.affected = affected
        self.ind_chol = np.linalg.cholesky(covariance * 1.5)
        self.rw_chol = np.linalg.cholesky(covariance)
        self.precision = np.linalg.inv(covariance * 1.5)
        self.rw_scale = 2.38 / math.sqrt(len(mean))

    def initialize(self, z):
        self.z = np.asarray(z).copy()
        self.lp = self.log_prior(self.z)
        if not np.isfinite(self.lp):
            raise ValueError("Initial point is outside the prior support")
        for _ in range(100):
            self.seeds = self.rng.integers(1, 2**63 - 1, size=6, dtype=np.int64)
            self.panels = self.evaluator(self.z, self.seeds, range(6), np.zeros(6))
            if np.isfinite(self.panels).all():
                return
        raise RuntimeError("Could not initialize a positive particle-filter estimate")

    def restore(self, z, panels, seeds, rng_state):
        self.z = z.copy()
        self.panels = panels.copy()
        self.seeds = seeds.copy()
        self.lp = self.log_prior(self.z)
        self.rng.bit_generator.state = rng_state

    def step(self):
        choice = self.rng.random()
        indices = list(range(6))
        if choice < 0.60:
            coordinate = int(self.rng.integers(len(self.z)))
            kind = coordinate + 2
            center = self.z[coordinate] - (
                self.precision[coordinate] @ (self.z - self.mean)
            ) / self.precision[coordinate, coordinate]
            scale = np.array([[math.sqrt(1.0 / self.precision[coordinate, coordinate])]])
            proposed = self.z.copy()
            proposed[coordinate] = student_draw(
                self.rng, np.array([center]), scale
            )[0]
            correction = student_logpdf(
                self.z[coordinate : coordinate + 1], np.array([center]), scale
            ) - student_logpdf(
                proposed[coordinate : coordinate + 1], np.array([center]), scale
            )
            indices = list(self.affected(coordinate))
        elif choice < 0.80:
            kind = 1
            proposed = student_draw(self.rng, self.mean, self.ind_chol)
            correction = student_logpdf(
                self.z, self.mean, self.ind_chol
            ) - student_logpdf(proposed, self.mean, self.ind_chol)
        else:
            kind = 0
            proposed = self.z + self.rw_scale * (
                self.rw_chol @ self.rng.normal(size=len(self.z))
            )
            correction = 0.0

        proposed_lp = self.log_prior(proposed)
        accepted = called = zero = False
        if np.isfinite(proposed_lp):
            seeds = self.seeds.copy()
            seeds[indices] = self.rng.integers(
                1, 2**63 - 1, size=len(indices), dtype=np.int64
            )
            panels = self.evaluator(proposed, seeds, indices, self.panels)
            called = True
            if np.isnan(panels).any() or np.isposinf(panels).any():
                raise FloatingPointError("Invalid particle-filter estimate")
            zero = bool(np.isneginf(panels).any())
            log_alpha = (
                panels.sum() - self.panels.sum() + proposed_lp - self.lp + correction
            )
            accepted = bool(np.log(self.rng.random()) < min(0.0, log_alpha))
            if accepted:
                self.z = proposed
                self.lp = proposed_lp
                self.panels = panels
                self.seeds = seeds
        return kind, accepted, called, zero
