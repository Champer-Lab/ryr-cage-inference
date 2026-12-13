"""Particle-parallel execution of the four-locus background particle filter.

Only execution and random-stream allocation change. Biological propagation,
importance corrections, observation probabilities and resampling are reused.
Streams belong to fixed blocks of particles, never to worker/thread IDs.
No fastmath or parallel floating-point reductions are used.
"""
from __future__ import annotations

import math
import numpy as np
from numba import njit, prange

from gene_drive_pf.model import NEG_INF, systematic_indices
from background_pf import (_initial_joint_state, _propagate_joint, _joint_annotations, _main_genotype_lookup)

BLOCK_SIZE = 32
RNG_VERSION = "seedsequence-block32-v1"


def stream_seeds(seed, generations, particles):
    """Disjoint logical streams for each generation/block and resampling.

Numba's legacy RNG accepts uint32 seeds. SeedSequence mixes the root entropy;
as with other pseudorandom implementations, independence is statistical, not a
claim of mathematically independent finite deterministic streams.
"""
    blocks = (particles + BLOCK_SIZE - 1) // BLOCK_SIZE
    return np.random.SeedSequence(int(seed)).generate_state(
        generations * (blocks + 1), dtype=np.uint32
    ).reshape(generations, blocks + 1)


@njit(cache=True, parallel=True, nogil=True)
def propagate_parallel(state, theta, model_code, panel, generation,
                       population_size, marker_success, marker_total,
                       observed_ryr, kernel, joint_marker, joint_ryr, main_lookup, log_factorial, guide, seeds):
    proposed = np.empty_like(state)
    logweight = np.empty(len(state))
    blocks = (len(state) + BLOCK_SIZE - 1) // BLOCK_SIZE
    for block in prange(blocks):
        np.random.seed(seeds[block])
        for particle in range(block * BLOCK_SIZE,
                              min((block + 1) * BLOCK_SIZE, len(state))):
            proposed[particle], logweight[particle] = _propagate_joint(
                state[particle], theta, model_code, generation,
                population_size, marker_success, marker_total, observed_ryr,
                kernel, joint_marker, joint_ryr, main_lookup, log_factorial, guide,
            )
    return proposed, logweight


# A genuinely sequential reference with exactly the same logical RNG streams.
# prange is an ordinary range when parallel=False; this also detects races.
propagate_serial = njit(cache=True, nogil=True)(propagate_parallel.py_func)


@njit(cache=True, nogil=True)
def _panel(theta, model_code, kernel, data, particles, seeds, panel, guide,
           parallel):
    marker_success, marker_total, cohort_size, observed_ryr = data
    log_factorial = np.zeros(int(2 * cohort_size.max() + 10) + 1)
    for value in range(2, len(log_factorial)):
        log_factorial[value] = log_factorial[value - 1] + math.log(value)
    _, joint_marker, joint_ryr = _joint_annotations(kernel[1], kernel[5], kernel[6])
    main_lookup = _main_genotype_lookup(kernel[3], kernel[0].shape[2])
    initial = _initial_joint_state(panel, len(kernel[1]), model_code)
    state = np.empty((particles, 2, len(kernel[1]) * 3), dtype=np.int32)
    for particle in range(particles):
        state[particle] = initial
    increments = np.full(cohort_size.shape[1] - 1, -np.inf)
    ess = np.zeros(len(increments))
    for generation in range(1, cohort_size.shape[1]):
        args = (state, theta, model_code, panel, generation,
                cohort_size[panel, generation], marker_success[panel, generation],
                marker_total[panel, generation], observed_ryr[panel, generation],
                kernel, joint_marker, joint_ryr, main_lookup, log_factorial, guide, seeds[generation - 1])
        if parallel:
            proposed, logweight = propagate_parallel(*args)
        else:
            proposed, logweight = propagate_serial(*args)
        peak = logweight.max()
        if peak < NEG_INF / 2:
            return -np.inf, increments, ess, state
        scaled = np.exp(logweight - peak)
        total = scaled.sum()
        increments[generation - 1] = peak + math.log(total / particles)
        weights = scaled / total
        ess[generation - 1] = 1.0 / (weights * weights).sum()
        # Explicit seeding avoids dependence on the main thread's last block.
        np.random.seed(seeds[generation - 1, -1])
        state = proposed[systematic_indices(weights)].copy()
    return increments.sum(), increments, ess, state


def panel_loglik(theta, model_code, kernel, data, particles, seed, panel,
                 guide=0.35, *, parallel=True, details=False):
    if particles < 1:
        raise ValueError("particles must be positive")
    seeds = stream_seeds(seed, data[2].shape[1] - 1, particles)
    result = _panel(theta, model_code, kernel, data, particles, seeds,
                    panel, guide, parallel)
    return result if details else float(result[0])
