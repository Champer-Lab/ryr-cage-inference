"""Particle-parallel execution of the three-locus particle filter.

Only execution and random-stream allocation change relative to the serial
reference. Biological propagation, importance corrections, observation
probabilities and resampling are reused. Streams belong to fixed blocks of
particles, never to worker/thread IDs. No fastmath or parallel
floating-point reductions are used.

Each generation gives every particle block its own legacy Numba RNG seed plus
one dedicated seed for systematic resampling. This makes parallel and serial
evaluations bitwise-comparable for the same root seed.
"""
from __future__ import annotations

import math
from typing import Any, Literal, overload

import numpy as np
from numba import njit, prange

from ..genetics.transmission import NEG_INF, systematic_indices
from ..types import AnyArray, FloatArray, Kernel
from .full_pf import _fitness_main, _initial_main_state, _propagate_main

BLOCK_SIZE = 32


def stream_seeds(
    seed: int, generations: int, particles: int
) -> AnyArray:
    """Allocate disjoint logical streams for generations, blocks and resampling.

    Numba's legacy RNG accepts uint32 seeds. ``SeedSequence`` mixes the root
    entropy; independence is statistical rather than a claim of mathematically
    independent finite streams.

    Args:
        seed: Root seed for the particle-filter invocation.
        generations: Number of observation transitions.
        particles: Number of particles in each generation.

    Returns:
        Array of uint32 seeds with shape
        ``(generations, blocks + 1)``, where the final column owns the
        systematic-resampling stream.
    """
    # Number of fixed-size particle blocks, rounding partial blocks up.
    blocks = (particles + BLOCK_SIZE - 1) // BLOCK_SIZE
    # SeedSequence expands one root seed into independent uint32 sub-streams.
    return np.random.SeedSequence(int(seed)).generate_state(
        # One seed per generation/block pair plus one resampling seed.
        generations * (blocks + 1), dtype=np.uint32
    ).reshape(generations, blocks + 1)


@njit(cache=True, parallel=True, nogil=True)
def propagate_parallel(
    state: AnyArray,
    theta: FloatArray,
    fitness: FloatArray,
    model_code: int,
    panel: int,
    generation: int,
    population_size: int,
    marker_success: AnyArray,
    marker_total: AnyArray,
    observed_ryr: AnyArray,
    kernel: Kernel,
    log_factorial: FloatArray,
    guide: float,
    seeds: AnyArray,
) -> tuple[AnyArray, FloatArray]:
    """Propagate all particles in parallel over fixed particle blocks.

    Each ``prange`` iteration owns one block and seeds Numba's thread-local
    RNG with that block's preallocated stream seed. Particle indices, not
    worker identifiers, determine every random draw.

    Args:
        state: Array of parent particle states with shape
            ``(particles, 2, genotypes)``.
        theta: Physical parameter vector.
        fitness: Precomputed generation-specific genotype fitness array.
        model_code: Integer model code.
        panel: Cage/panel index.
        generation: Target generation index.
        population_size: Observed adult cohort size.
        marker_success: Observed marker-positive counts for this row.
        marker_total: Marker-scored totals for this row.
        observed_ryr: Observed RYR allele counts for this row.
        kernel: Precomputed transition kernel tuple.
        log_factorial: Precomputed log-factorial lookup table.
        guide: Observation-guidance strength.
        seeds: Block/generation seed matrix from :func:`stream_seeds`.

    Returns:
        Tuple ``(proposed_states, log_weights)``.
    """
    # Allocate output arrays with the same shape as the parent state.
    proposed = np.empty_like(state)
    logweight = np.empty(len(state))
    # Compute how many fixed-size particle blocks are needed.
    blocks = (len(state) + BLOCK_SIZE - 1) // BLOCK_SIZE
    # Sizes and marker parameters are constant across all blocks in this call.
    n_genotypes = len(kernel[5])
    n_haplotypes = kernel[0].shape[2]
    d_success = marker_success[0]
    d_total = marker_total[0]
    c_success = marker_success[1]
    missing_d = population_size - d_total
    if missing_d < 0:
        missing_d = 0
    max_intersections = min(c_success, d_success + missing_d)
    if max_intersections < 0:
        max_intersections = 0
    capacity = (missing_d + 1) * (max_intersections + 1)
    # Process blocks independently; each block uses a deterministic seed.
    for block in prange(blocks):
        # Allocate block-local scratch buffers once for all particles in block.
        female_inactive = np.empty(n_haplotypes, dtype=np.float64)
        female_active = np.empty(n_haplotypes, dtype=np.float64)
        male = np.empty(n_haplotypes, dtype=np.float64)
        marker_log_weights = np.empty(capacity, dtype=np.float64)
        marker_d_values = np.empty(capacity, dtype=np.int32)
        marker_k_values = np.empty(capacity, dtype=np.int32)
        marker_result = np.empty(n_genotypes, dtype=np.int32)
        marker_probabilities = np.empty(n_genotypes, dtype=np.float64)
        marker_category_probability = np.empty(4, dtype=np.float64)
        marker_sampled_counts = np.empty(n_genotypes, dtype=np.int32)
        guided_target = np.empty(n_genotypes, dtype=np.float64)
        guided_proposal = np.empty(n_genotypes, dtype=np.float64)
        guided_selected = np.empty(n_genotypes, dtype=np.int32)
        guided_sampled = np.empty(n_haplotypes, dtype=np.int32)
        # Seed the current worker thread from the block's fixed stream.
        np.random.seed(seeds[block])
        # Clamp the final block to the actual particle count.
        for particle in range(
            block * BLOCK_SIZE, min((block + 1) * BLOCK_SIZE, len(state))
        ):
            # Propagate one particle and store its new state and log weight.
            proposed[particle], logweight[particle] = _propagate_main(
                state[particle],
                theta,
                fitness,
                model_code,
                panel,
                generation,
                population_size,
                marker_success,
                marker_total,
                observed_ryr,
                kernel,
                log_factorial,
                guide,
                female_inactive,
                female_active,
                male,
                marker_log_weights,
                marker_d_values,
                marker_k_values,
                marker_result,
                marker_probabilities,
                marker_category_probability,
                marker_sampled_counts,
                guided_target,
                guided_proposal,
                guided_selected,
                guided_sampled,
            )
    return proposed, logweight


# A genuinely sequential reference using the exact same logical RNG streams.
# ``prange`` becomes an ordinary range under this compilation, which also
# allows race detection by comparing against the parallel implementation.
_propagate_py = getattr(propagate_parallel, "py_func", None)
if _propagate_py is None:
    raise RuntimeError("Numba dispatcher does not expose py_func")
propagate_serial: Any = njit(cache=True, nogil=True)(_propagate_py)


@njit(cache=True, nogil=True)
def _panel(
    theta: FloatArray,
    model_code: int,
    kernel: Kernel,
    data: tuple[AnyArray, AnyArray, AnyArray, AnyArray],
    particles: int,
    seeds: AnyArray,
    panel: int,
    guide: float,
    parallel: bool,
) -> tuple[float, FloatArray, FloatArray, AnyArray]:
    """Run one complete generation loop for a single observation panel.

    Args:
        theta: Physical parameter vector.
        model_code: Integer model code.
        kernel: Precomputed transition kernel tuple.
        data: Observation arrays tuple.
        particles: Number of particles.
        seeds: Precomputed stream-seed matrix.
        panel: Cage/panel index.
        guide: Observation-guidance strength.
        parallel: If True, use the parallel `prange` propagation kernel.

    Returns:
        Tuple ``(log_likelihood, increments, ess, final_state)``.
    """
    # Unpack observation arrays and precompute log factorials for this cohort.
    marker_success, marker_total, cohort_size, observed_ryr = data
    log_factorial = np.zeros(int(2 * cohort_size.max() + 10) + 1)
    for value in range(2, len(log_factorial)):
        # Recurrence log(n!) = log((n-1)!) + log(n).
        log_factorial[value] = log_factorial[value - 1] + math.log(value)
    # Initialize all particles at the deterministic G0 founder state.
    initial = _initial_main_state(panel, len(kernel[1]))
    state = np.empty((particles, 2, len(kernel[1])), dtype=np.int32)
    for particle in range(particles):
        state[particle] = initial
    # Allocate per-generation log likelihood increments and ESS diagnostics.
    increments = np.full(cohort_size.shape[1] - 1, -np.inf)
    ess = np.zeros(len(increments))
    # Advance the particle population through generations G1 to G12.
    for generation in range(1, cohort_size.shape[1]):
        # Fitness depends only on theta/panel/generation, not on the particle.
        fitness = _fitness_main(
            theta, kernel[1], kernel[6], model_code, panel, generation
        )
        # Select the already-computed stream seeds for this generation.
        if parallel:
            # Parallel propagation over fixed blocks.
            proposed, logweight = propagate_parallel(
                state,
                theta,
                fitness,
                model_code,
                panel,
                generation,
                cohort_size[panel, generation],
                marker_success[panel, generation],
                marker_total[panel, generation],
                observed_ryr[panel, generation],
                kernel,
                log_factorial,
                guide,
                seeds[generation - 1],
            )
        else:
            # Serial reference with exactly the same logical streams.
            proposed, logweight = propagate_serial(
                state,
                theta,
                fitness,
                model_code,
                panel,
                generation,
                cohort_size[panel, generation],
                marker_success[panel, generation],
                marker_total[panel, generation],
                observed_ryr[panel, generation],
                kernel,
                log_factorial,
                guide,
                seeds[generation - 1],
            )
        # Shift log weights by their maximum for stable exponentiation.
        peak = logweight.max()
        # All particles absorbed means zero marginal likelihood.
        if peak < NEG_INF / 2:
            return -np.inf, increments, ess, state
        # Convert stabilized log weights to linear importance weights.
        scaled = np.exp(logweight - peak)
        total = scaled.sum()
        # Incremental log evidence is peak + log(average scaled weight).
        increments[generation - 1] = peak + math.log(total / particles)
        # Normalize weights and record effective sample size.
        weights = scaled / total
        ess[generation - 1] = 1.0 / (weights * weights).sum()
        # Explicit seeding avoids dependence on the main thread's last block.
        np.random.seed(seeds[generation - 1, -1])
        # Systematic resampling creates equal-weight offspring particles.
        state = proposed[systematic_indices(weights)].copy()
    # Sum generation log-evidence increments and return diagnostic arrays.
    return increments.sum(), increments, ess, state


@overload
def panel_loglik(
    theta: FloatArray,
    model_code: int,
    kernel: Kernel,
    data: tuple[AnyArray, AnyArray, AnyArray, AnyArray],
    particles: int,
    seed: int,
    panel: int,
    guide: float = 0.35,
    *,
    parallel: bool = True,
    details: Literal[False] = False,
) -> float: ...


@overload
def panel_loglik(
    theta: FloatArray,
    model_code: int,
    kernel: Kernel,
    data: tuple[AnyArray, AnyArray, AnyArray, AnyArray],
    particles: int,
    seed: int,
    panel: int,
    guide: float = 0.35,
    *,
    parallel: bool = True,
    details: Literal[True],
) -> tuple[float, FloatArray, FloatArray, AnyArray]: ...


def panel_loglik(
    theta: FloatArray,
    model_code: int,
    kernel: Kernel,
    data: tuple[AnyArray, AnyArray, AnyArray, AnyArray],
    particles: int,
    seed: int,
    panel: int,
    guide: float = 0.35,
    *,
    parallel: bool = True,
    details: bool = False,
) -> float | tuple[float, FloatArray, FloatArray, AnyArray]:
    """Estimate one panel's marginal log likelihood.

    Delegates to the compiled :func:`_panel` kernel after deriving the
    generation/block RNG streams. With ``details=False`` the scalar log
    likelihood is returned; with ``details=True`` the full diagnostic tuple
    is returned.

    Args:
        theta: Physical parameter vector.
        model_code: Integer model code.
        kernel: Precomputed transition kernel tuple.
        data: Observation arrays tuple.
        particles: Number of particles.
        seed: Root particle-filter seed.
        panel: Cage/panel index.
        guide: Observation-guidance strength.
        parallel: If True, use the parallel propagation kernel.
        details: If True, also return per-generation increments, ESS and final
            state.

    Returns:
        Scalar log likelihood by default, or the full tuple from :func:`_panel`
        when ``details`` is True.

    Raises:
        ValueError: If ``particles`` is not positive.
    """
    if particles < 1:
        raise ValueError("particles must be positive")
    # Allocate independent streams for all generations, blocks and resampling.
    seeds = stream_seeds(seed, data[2].shape[1] - 1, particles)
    # Run the compiled filter and return either scalar or detailed results.
    result = _panel(
        theta, model_code, kernel, data, particles, seeds, panel, guide, parallel
    )
    return result if details else float(result[0])
