"""Unified particle-filter likelihood evaluator for all four models.

The evaluator routes main three-locus models to ``parallel_pf`` and background
models to ``background_parallel`` while exposing one identical call contract
for PMMH and validation scripts.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any

import numpy as np

from ..genetics.transmission import load_data, load_kernel
from ..paths import DATA_ROOT
from ..types import Config, FloatArray, Int64Array, Kernel, ObservationData
from .background_parallel import panel_loglik as background_panel_loglik
from .parallel_pf import panel_loglik as main_panel_loglik
from .specs import ModelSpec


class Evaluator:
    """Evaluate selected cage-panel log likelihoods at transformed parameters.

    The evaluator owns one model specification, its committed transition
    kernel and observation arrays, and the configured particle counts and
    observation-guidance strength.

    Attributes:
        spec: Model specification defining parameter transforms and priors.
        kernel: Tuple loaded from the model's ``transition_kernel.npz``.
        data: Tuple loaded from the model's corrected ``observations.npz``.
        counts: Particle counts per observation panel.
        guide: Observation-guidance strength for the particle-filter proposal.
    """

    spec: ModelSpec
    kernel: Kernel
    data: ObservationData
    counts: list[int]
    guide: float
    _background: bool
    _panel_loglik: Callable[..., Any]

    def __init__(self, spec: ModelSpec, config: Config) -> None:
        """Initialize the evaluator for one model and configuration.

        Args:
            spec: Model specification from :mod:`ryr_cage.inference.specs`.
            config: Settings mapping containing ``particles_per_panel`` and
                ``guide_strength``.
        """
        # Resolve the model's committed data directory and load immutable arrays.
        self.spec = spec
        data_dir = DATA_ROOT / spec.name / "data"
        self.kernel = load_kernel(data_dir / "transition_kernel.npz")
        self.data = load_data(data_dir / "observations.npz")
        # Per-panel particle budgets and guidance strength come from settings.
        self.counts = config["particles_per_panel"]
        self.guide = config["guide_strength"]
        # Model codes 3 and 4 include the unlinked background locus.
        self._background = spec.model_code in (3, 4)
        self._panel_loglik = (
            background_panel_loglik if self._background else main_panel_loglik
        )

    def __call__(
        self,
        z: FloatArray,
        seeds: Int64Array,
        indices: Iterable[int],
        retained: FloatArray,
    ) -> FloatArray:
        """Evaluate requested cage-panel likelihoods and keep cached panels.

        Args:
            z: One-dimensional unconstrained parameter vector.
            seeds: Length-six array of particle-filter seeds, one per cage.
            indices: Iterable of panel indices to recompute.
            retained: Current length-six array of panel log likelihoods. The
                function copies this array before replacing requested panels.

        Returns:
            Length-six panel log-likelihood array.

        Raises:
            FloatingPointError: If a particle-filter estimate is NaN or
                positive infinity.
        """
        # Copy cached panel estimates so unaffected panels remain untouched.
        values = retained.copy()
        # Convert unconstrained coordinates to physical parameters.
        theta: FloatArray = self.spec.from_z(z)
        if self.spec.name == "Simple":
            # The shared main filter carries seven physical values. Simple fixes
            # the non-heritable G0 multiplier at exactly one.
            theta = np.r_[theta, 1.0]
        # Recompute only panels whose likelihood was invalidated by the move.
        for panel in indices:
            # Pass the panel-specific particle count and deterministic PF seed.
            value = self._panel_loglik(
                theta,
                self.spec.model_code,
                self.kernel,
                self.data,
                self.counts[panel],
                int(seeds[panel]),
                panel,
                self.guide,
            )
            # Treat NaN/positive infinity as numeric failures, not rejections.
            if np.isnan(value) or value == np.inf:
                raise FloatingPointError("Invalid particle-filter likelihood")
            # Store the new estimate for this panel.
            values[panel] = value
            # A zero-likelihood panel stops further work for this candidate.
            if value == -np.inf:
                break
        return values
