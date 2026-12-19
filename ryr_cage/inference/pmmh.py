"""Fixed-proposal pseudo-marginal Metropolis--Hastings transition.

The proposal is a fixed mixture of conditional coordinate Student-t (60%), a
global Student-t independence proposal (20%) and a Gaussian random-walk
proposal (20%). Only panels whose likelihood can change are re-evaluated; all
other panels reuse their saved particle-filter likelihood estimates.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Iterable
from typing import Any

import numpy as np
import numpy.typing as npt

from ..types import FloatArray, Int64Array
from .bayes import student_draw, student_logpdf

EvaluatorCallable = Callable[
    [FloatArray, Int64Array, Iterable[int], FloatArray], FloatArray
]
AffectedPanels = Callable[[int], tuple[int, ...]]
LogPrior = Callable[[FloatArray], float]


class Chain:
    """One fixed-kernel block PMMH chain in unconstrained coordinates.

    Attributes:
        mean: Fixed Student-t independence proposal mean.
        covariance: Fixed proposal covariance used to derive conditional and
            random-walk components.
        log_prior: Callable evaluating the transformed prior log density.
        rng: NumPy random generator owning the chain's random stream.
        evaluator: Callable returning updated panel log likelihoods.
        affected: Callable mapping parameter index to affected panels.
        ind_chol: Cholesky factor of ``1.5 * covariance`` for independence
            proposals.
        rw_chol: Cholesky factor of ``covariance`` for random-walk proposals.
        precision: Inverse of ``1.5 * covariance`` used for conditional
            proposals.
        rw_scale: Scaling constant for the Gaussian random-walk component.
    """

    mean: FloatArray
    covariance: FloatArray
    log_prior: LogPrior
    rng: np.random.Generator
    evaluator: EvaluatorCallable
    affected: AffectedPanels
    ind_chol: FloatArray
    rw_chol: FloatArray
    precision: FloatArray
    rw_scale: float
    z: FloatArray
    lp: float
    seeds: Int64Array
    panels: FloatArray

    def __init__(
        self,
        mean: npt.ArrayLike,
        covariance: npt.ArrayLike,
        seed: int,
        evaluator: EvaluatorCallable,
        affected: AffectedPanels,
        log_prior: LogPrior,
    ) -> None:
        """Initialize the fixed proposal and RNG for one chain.

        Args:
            mean: Independence-proposal mean vector.
            covariance: Proposal covariance matrix.
            seed: Nonnegative seed passed to ``numpy.random.default_rng``.
            evaluator: Particle-filter likelihood callable.
            affected: Callable returning affected panels for a coordinate.
            log_prior: Callable returning transformed prior log density.
        """
        # Store the fixed independence-proposal location and covariance.
        self.mean = np.asarray(mean, dtype=float)
        self.covariance = np.asarray(covariance, dtype=float)
        # Store callbacks and initialize the deterministic random stream.
        self.log_prior = log_prior
        self.rng = np.random.default_rng(seed)
        self.evaluator = evaluator
        self.affected = affected
        # Precompute Cholesky factors and precision for all proposal components.
        self.ind_chol = np.linalg.cholesky(self.covariance * 1.5)
        self.rw_chol = np.linalg.cholesky(self.covariance)
        self.precision = np.linalg.inv(self.covariance * 1.5)
        # Robbins-Monro-style scaling for the joint Gaussian random walk.
        self.rw_scale = 2.38 / math.sqrt(len(self.mean))

    def initialize(self, z: npt.ArrayLike) -> None:
        """Initialize chain state at a fixed parameter vector.

        New particle-filter seeds are drawn from the chain RNG until all six
        panels return finite log-likelihood estimates.

        Args:
            z: Initial unconstrained parameter vector.

        Raises:
            ValueError: If the initial point lies outside the prior support.
            RuntimeError: If no positive finite particle-filter estimate is
                obtained after 100 seed draws.
        """
        # Copy the fixed starting point and evaluate its transformed prior.
        self.z = np.asarray(z, dtype=float).copy()
        self.lp = self.log_prior(self.z)
        if not np.isfinite(self.lp):
            raise ValueError("Initial point is outside the prior support")
        # Draw fresh PF seeds until all six panel estimates are finite.
        for _ in range(100):
            # New length-six seed vector is part of the extended PMMH state.
            self.seeds = self.rng.integers(1, 2**63 - 1, size=6, dtype=np.int64)
            # Evaluate all six panels from the initial parameter vector.
            self.panels = self.evaluator(
                self.z, self.seeds, range(6), np.zeros(6)
            )
            # Accept the first finite all-panel initialization.
            if np.isfinite(self.panels).all():
                return
        raise RuntimeError("Could not initialize a positive particle-filter estimate")

    def restore(
        self,
        z: FloatArray,
        panels: FloatArray,
        seeds: Int64Array,
        rng_state: dict[str, Any],
    ) -> None:
        """Restore an exact checkpointed chain state.

        Args:
            z: Last accepted unconstrained parameter vector.
            panels: Last accepted panel log likelihoods.
            seeds: Last accepted panel particle-filter seeds.
            rng_state: JSON-decoded NumPy bit-generator state dictionary.
        """
        # Restore the accepted extended state and prior log density.
        self.z = z.copy()
        self.panels = panels.copy()
        self.seeds = seeds.copy()
        self.lp = self.log_prior(self.z)
        # Restore the exact PCG64 bit-generator state for deterministic resume.
        self.rng.bit_generator.state = rng_state

    def step(self) -> tuple[int, bool, bool, bool]:
        """Perform one PMMH proposal, likelihood update, and accept/reject step.

        The proposal mixture is fixed: 60% conditional coordinate Student-t,
        20% independent Student-t, and 20% Gaussian joint random walk. Only
        panels affected by a conditional coordinate update are re-evaluated.

        Returns:
            Tuple ``(kind, accepted, called, zero)`` where ``kind`` identifies
            the proposal component, ``accepted`` reports whether the proposal
            was accepted, ``called`` reports whether the particle filter ran,
            and ``zero`` reports whether any recomputed panel returned
            negative infinity.

        Raises:
            FloatingPointError: If a recomputed panel returns NaN or positive
                infinity.
        """
        # Select the proposal component with fixed mixture probabilities.
        choice = self.rng.random()
        # Default to re-evaluating all panels unless a coordinate move narrows it.
        indices = list(range(6))
        if choice < 0.60:
            # Conditional coordinate Student-t proposal centered at the mean
            # of the fixed Gaussian proposal given all other coordinates.
            # Pick one coordinate uniformly and encode it as kind >= 2.
            coordinate = int(self.rng.integers(len(self.z)))
            kind = coordinate + 2
            # Conditional Gaussian center given current values of other coordinates.
            center = self.z[coordinate] - (
                self.precision[coordinate] @ (self.z - self.mean)
            ) / self.precision[coordinate, coordinate]
            # Conditional scale is the inverse precision diagonal square root.
            scale = np.array(
                [[math.sqrt(1.0 / self.precision[coordinate, coordinate])]]
            )
            # Replace only the chosen coordinate with a Student-t draw.
            proposed = self.z.copy()
            proposed[coordinate] = student_draw(
                self.rng, np.array([center]), scale
            )[0]
            # Asymmetric Student-t correction is log q(z|z') - log q(z'|z).
            correction = student_logpdf(
                self.z[coordinate : coordinate + 1], np.array([center]), scale
            ) - student_logpdf(
                proposed[coordinate : coordinate + 1], np.array([center]), scale
            )
            # Recompute only panels influenced by this coordinate.
            indices = list(self.affected(coordinate))
        elif choice < 0.80:
            # Independent global Student-t proposal from the fixed location.
            kind = 1
            proposed = student_draw(self.rng, self.mean, self.ind_chol)
            # Account for the asymmetric Student-t proposal density ratio.
            correction = student_logpdf(
                self.z, self.mean, self.ind_chol
            ) - student_logpdf(proposed, self.mean, self.ind_chol)
        else:
            # Symmetric Gaussian random-walk proposal has zero correction.
            kind = 0
            proposed = self.z + self.rw_scale * (
                self.rw_chol @ self.rng.normal(size=len(self.z))
            )
            correction = 0.0

        # Evaluate transformed prior at the proposed parameter vector.
        proposed_lp = self.log_prior(proposed)
        # Track whether the step was accepted, called the PF, or hit zero mass.
        accepted = called = zero = False
        # Skip likelihood evaluation if the proposal lies outside prior support.
        if np.isfinite(proposed_lp):
            # Copy the seed state and refresh seeds only for affected panels.
            seeds = self.seeds.copy()
            # Refresh only panels whose likelihood may change for this move.
            seeds[indices] = self.rng.integers(
                1, 2**63 - 1, size=len(indices), dtype=np.int64
            )
            # Reuse cached likelihoods for all unaffected panels.
            panels = self.evaluator(proposed, seeds, indices, self.panels)
            called = True
            # Invalid PF output is a hard error rather than a silent rejection.
            if np.isnan(panels).any() or np.isposinf(panels).any():
                raise FloatingPointError("Invalid particle-filter estimate")
            # Record whether any updated panel has zero likelihood.
            zero = bool(np.isneginf(panels).any())
            # Pseudo-marginal MH log acceptance ratio with proposal correction.
            log_alpha = (
                panels.sum()
                - self.panels.sum()
                + proposed_lp
                - self.lp
                + correction
            )
            # Accept with probability min(1, exp(log_alpha)).
            accepted = bool(np.log(self.rng.random()) < min(0.0, log_alpha))
            if accepted:
                # Persist the jointly accepted parameter, likelihood and seed state.
                self.z = proposed
                self.lp = proposed_lp
                self.panels = panels
                self.seeds = seeds
        return kind, accepted, called, zero
