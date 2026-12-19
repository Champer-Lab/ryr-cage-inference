"""Particle-parallel execution of the four-locus background particle filter.

Only execution and random-stream allocation change relative to the serial
reference. Biological propagation, importance corrections, observation
probabilities and resampling are reused. Streams belong to fixed blocks of
particles, never to worker/thread IDs. No fastmath or parallel
floating-point reductions are used.

The parallel kernel preserves the three-locus RNG stream layout while
propagating the independently segregating background locus in the same pass.
"""
from __future__ import annotations

import math
from typing import Any, Literal, overload

import numpy as np
from numba import njit, prange

from ..genetics.transmission import NEG_INF, systematic_indices
from ..types import AnyArray, FloatArray, Int32Array, Kernel
from .background_pf import (
    _fitness_joint,
    _initial_joint_state,
    _joint_annotations,
    _joint_fusion_targets,
    _main_genotype_lookup,
    _propagate_joint,
)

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
    # Round up so a partial final block still receives its own seed.
    blocks = (particles + BLOCK_SIZE - 1) // BLOCK_SIZE
    # Expand the root seed into independent uint32 streams for all blocks.
    return np.random.SeedSequence(int(seed)).generate_state(
        # One stream per block per generation plus one resampling stream.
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
    joint_marker: AnyArray,
    joint_ryr: AnyArray,
    fusion_targets: Int32Array,
    log_factorial: FloatArray,
    guide: float,
    seeds: AnyArray,
) -> tuple[AnyArray, FloatArray]:
    """Propagate all background particles over fixed particle blocks.

    Block ownership is fixed by particle index. Each block reseeds Numba's
    RNG from the supplied stream seed so thread scheduling cannot change the
    numerical result.

    Args:
        state: Parent particle states with shape
            ``(particles, 2, joint_genotypes)``.
        theta: Physical parameter vector.
        fitness: Precomputed generation-specific joint genotype fitness array.
        model_code: Integer background model code.
        panel: Cage/panel index.
        generation: Target generation index.
        population_size: Observed adult cohort size.
        marker_success: Observed marker-positive counts for this row.
        marker_total: Marker-scored totals for this row.
        observed_ryr: Observed RYR allele counts for this row.
        kernel: Precomputed transition kernel tuple.
        joint_marker: Four-category marker class for joint genotypes.
        joint_ryr: RYR allele count matrix for joint genotypes.
        fusion_targets: One-hot zygote-fusion target table.
        log_factorial: Precomputed log-factorial lookup table.
        guide: Observation-guidance strength.
        seeds: Block/generation seed matrix from :func:`stream_seeds`.

    Returns:
        Tuple ``(proposed_states, log_weights)``.
    """
    # Allocate the next-generation particle states and log weights.
    proposed = np.empty_like(state)
    logweight = np.empty(len(state))
    # Number of fixed-size particle blocks to schedule.
    blocks = (len(state) + BLOCK_SIZE - 1) // BLOCK_SIZE
    # Scratch sizes and marker parameters are constant across all blocks.
    n_genotypes = len(joint_marker)
    n_haplotypes = kernel[0].shape[2] * 2
    n_main_haplotypes = kernel[0].shape[2]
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
    # Process every block independently in parallel.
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
        guided_sampled = np.empty(n_main_haplotypes, dtype=np.int32)
        # Deterministic per-block RNG stream.
        np.random.seed(seeds[block])
        # Clamp the last block at the actual particle count.
        for particle in range(
            block * BLOCK_SIZE, min((block + 1) * BLOCK_SIZE, len(state))
        ):
            # Propagate the combined main/background genotype of one particle.
            proposed[particle], logweight[particle] = _propagate_joint(
                state[particle],
                theta,
                fitness,
                model_code,
                generation,
                population_size,
                marker_success,
                marker_total,
                observed_ryr,
                kernel,
                joint_marker,
                joint_ryr,
                fusion_targets,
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
    """Run one complete generation loop for a background observation panel.

    Args:
        theta: Physical parameter vector.
        model_code: Integer background model code.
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
    # Unpack observations and build the precomputed factorial table.
    marker_success, marker_total, cohort_size, observed_ryr = data
    log_factorial = np.zeros(int(2 * cohort_size.max() + 10) + 1)
    for value in range(2, len(log_factorial)):
        # Cumulative sum of log integers gives log factorials.
        log_factorial[value] = log_factorial[value - 1] + math.log(value)
    # Expand main-locus annotations to all joint genotypes once per panel.
    _, joint_marker, joint_ryr = _joint_annotations(
        kernel[1], kernel[5], kernel[6]
    )
    # Build the ordered main-locus haplotype-pair genotype lookup.
    main_lookup = _main_genotype_lookup(kernel[3], kernel[0].shape[2])
    # Precompute the one-hot zygote-fusion targets including lethality.
    fusion_targets = _joint_fusion_targets(main_lookup, kernel[4])
    # Initialize all particles at the same deterministic G0 joint state.
    initial = _initial_joint_state(panel, len(kernel[1]), model_code)
    state = np.empty((particles, 2, len(kernel[1]) * 3), dtype=np.int32)
    for particle in range(particles):
        state[particle] = initial
    # Allocate log-likelihood increments and per-generation ESS storage.
    increments = np.full(cohort_size.shape[1] - 1, -np.inf)
    ess = np.zeros(len(increments))
    # Advance all particles generation by generation.
    for generation in range(1, cohort_size.shape[1]):
        # Fitness depends only on theta/mode/generation, not on the particle.
        fitness = _fitness_joint(theta, kernel[1], model_code, generation)
        # Choose serial or parallel propagation over the same logical streams.
        if parallel:
            # Parallel block propagation with deterministic block seeds.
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
                joint_marker,
                joint_ryr,
                fusion_targets,
                log_factorial,
                guide,
                seeds[generation - 1],
            )
        else:
            # Serial reference implementation for race and RNG equivalence checks.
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
                joint_marker,
                joint_ryr,
                fusion_targets,
                log_factorial,
                guide,
                seeds[generation - 1],
            )
        # Stabilize weights by subtracting the maximum log weight.
        peak = logweight.max()
        # All particles having zero weight means zero panel likelihood.
        if peak < NEG_INF / 2:
            return -np.inf, increments, ess, state
        # Exponentiate stabilized log weights.
        scaled = np.exp(logweight - peak)
        total = scaled.sum()
        # Record log(mean stabilized weight) plus the shift.
        increments[generation - 1] = peak + math.log(total / particles)
        # Normalize weights and compute ESS before resampling.
        weights = scaled / total
        ess[generation - 1] = 1.0 / (weights * weights).sum()
        # Explicit seeding avoids dependence on the main thread's last block.
        np.random.seed(seeds[generation - 1, -1])
        # Resample particles systematically and detach from the proposed view.
        state = proposed[systematic_indices(weights)].copy()
    # Sum generation increments to obtain the panel marginal log likelihood.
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
    """Estimate one panel's background marginal log likelihood.

    Constructs the block/generation seed matrix from one root seed and
    delegates to the compiled joint-locus kernel.

    Args:
        theta: Physical parameter vector.
        model_code: Integer background model code.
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
    # Derive independent seeds for every generation, block and resampling step.
    seeds = stream_seeds(seed, data[2].shape[1] - 1, particles)
    # Run the compiled joint-locus kernel.
    result = _panel(
        theta, model_code, kernel, data, particles, seeds, panel, guide, parallel
    )
    return result if details else float(result[0])
