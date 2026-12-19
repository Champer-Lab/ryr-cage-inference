"""Regression checks for optimized marker sampling and particle propagation."""
from __future__ import annotations

import numpy as np
from numba import njit

from ryr_cage.archive import ROOT
from ryr_cage.genetics.transmission import (
    NEG_INF,
    _marker_conditioned_sample_core,
    load_data,
    load_kernel,
    marker_conditioned_sample,
)
from ryr_cage.inference.background_parallel import panel_loglik as background_loglik
from ryr_cage.inference.parallel_pf import panel_loglik as main_loglik
from ryr_cage.inference.specs import MODELS


@njit
def _call_wrapper(
    probability, population, ds, dt, cs, ct, categories, log_factorial, seed
):
    """Call the allocating marker wrapper from a seeded Numba RNG stream.

    Args:
        probability: Genotype probability vector.
        population: Adult cohort size.
        ds: Observed gRNA-positive count.
        dt: Scored gRNA total.
        cs: Observed Cas9-positive count.
        ct: Scored Cas9 total.
        categories: Four-category marker class per genotype.
        log_factorial: Precomputed log-factorial table.
        seed: Legacy Numba RNG seed.

    Returns:
        Tuple ``(counts, log_normalizer)`` from :func:`marker_conditioned_sample`.
    """
    np.random.seed(seed)
    return marker_conditioned_sample(
        probability, population, ds, dt, cs, ct, categories, log_factorial
    )


@njit
def _call_core(
    probability,
    population,
    ds,
    dt,
    cs,
    ct,
    categories,
    log_factorial,
    log_weights,
    d_values,
    k_values,
    result,
    probabilities,
    category_probability,
    sampled_counts,
    seed,
):
    """Call the scratch-buffer marker core from a seeded Numba RNG stream.

    Args:
        probability: Genotype probability vector.
        population: Adult cohort size.
        ds: Observed gRNA-positive count.
        dt: Scored gRNA total.
        cs: Observed Cas9-positive count.
        ct: Scored Cas9 total.
        categories: Four-category marker class per genotype.
        log_factorial: Precomputed log-factorial table.
        log_weights: Reusable marker log-weight buffer.
        d_values: Reusable true-D count buffer.
        k_values: Reusable intersection count buffer.
        result: Reusable pooled-count output buffer.
        probabilities: Reusable category probability buffer.
        category_probability: Reusable four-category mass buffer.
        sampled_counts: Reusable temporary multinomial count buffer.
        seed: Legacy Numba RNG seed.

    Returns:
        Tuple ``(counts, log_normalizer)`` from the scratch-buffer core.
    """
    np.random.seed(seed)
    return _marker_conditioned_sample_core(
        probability,
        population,
        ds,
        dt,
        cs,
        ct,
        categories,
        log_factorial,
        log_weights,
        d_values,
        k_values,
        result,
        probabilities,
        category_probability,
        sampled_counts,
    )


def _log_factorials(max_count: int):
    """Build a log-factorial lookup table through ``max_count``."""
    table = np.zeros(max_count + 1, dtype=np.float64)
    for value in range(2, len(table)):
        table[value] = table[value - 1] + np.log(value)
    return table


def test_marker_core_reuses_scratch_without_changing_rng_or_weights():
    """Reusable marker buffers match a fresh wrapper call bit-for-bit."""
    rng = np.random.default_rng(20261214)
    n_genotypes = 12
    probability = rng.dirichlet(np.ones(n_genotypes))
    categories = (np.arange(n_genotypes, dtype=np.int32) % 4).astype(np.int32)
    log_factorial = _log_factorials(300)
    cases = [
        (100, 40, 100, 30, 100),
        (100, 40, 97, 30, 100),
        (100, 12, 94, 47, 100),
    ]
    for population, ds, dt, cs, ct in cases:
        missing = max(0, population - dt)
        max_intersections = max(0, min(cs, ds + missing))
        capacity = (missing + 1) * (max_intersections + 1)
        log_weights = np.empty(capacity, dtype=np.float64)
        d_values = np.empty(capacity, dtype=np.int32)
        k_values = np.empty(capacity, dtype=np.int32)
        result = np.empty(n_genotypes, dtype=np.int32)
        probabilities = np.empty(n_genotypes, dtype=np.float64)
        category_probability = np.empty(4, dtype=np.float64)
        sampled_counts = np.empty(n_genotypes, dtype=np.int32)
        expected = _call_wrapper(
            probability,
            population,
            ds,
            dt,
            cs,
            ct,
            categories,
            log_factorial,
            731,
        )
        for _ in range(2):
            actual = _call_core(
                probability,
                population,
                ds,
                dt,
                cs,
                ct,
                categories,
                log_factorial,
                log_weights,
                d_values,
                k_values,
                result,
                probabilities,
                category_probability,
                sampled_counts,
                731,
            )
            assert actual[1] == expected[1]
            assert np.array_equal(actual[0], expected[0])
            assert int(result.sum()) == population


def test_marker_invalid_inputs_return_zero_counts_and_zero_log_likelihood():
    """Invalid cohort or missing-score denominators fail without sampling."""
    probability = np.full(4, 0.25, dtype=np.float64)
    categories = np.arange(4, dtype=np.int32)
    log_factorial = _log_factorials(20)
    invalid_args = [
        (10, 4, 10, 3, 9),
        (10, 4, 11, 3, 10),
    ]
    for population, ds, dt, cs, ct in invalid_args:
        counts, log_normalizer = marker_conditioned_sample(
            probability,
            population,
            ds,
            dt,
            cs,
            ct,
            categories,
            log_factorial,
        )
        assert np.array_equal(counts, np.zeros(4, dtype=np.int32))
        assert log_normalizer == NEG_INF


def test_parallel_and_serial_panel_likelihoods_match_with_scratch_reuse():
    """Block-local scratch buffers preserve serial/parallel equivalence."""
    main_theta = np.r_[np.asarray(MODELS["Simple"].start), 1.0]
    main_data = load_data(ROOT / "models/Simple/data/observations.npz")
    main_kernel = load_kernel(ROOT / "models/Simple/data/transition_kernel.npz")
    main_parallel = main_loglik(
        main_theta,
        MODELS["Simple"].model_code,
        main_kernel,
        main_data,
        32,
        123,
        0,
        0.35,
        parallel=True,
    )
    main_serial = main_loglik(
        main_theta,
        MODELS["Simple"].model_code,
        main_kernel,
        main_data,
        32,
        123,
        0,
        0.35,
        parallel=False,
    )
    assert main_parallel == main_serial

    background_theta = np.asarray(MODELS["Bdom"].start)
    background_data = load_data(ROOT / "models/Bdom/data/observations.npz")
    background_kernel = load_kernel(ROOT / "models/Bdom/data/transition_kernel.npz")
    background_parallel = background_loglik(
        background_theta,
        MODELS["Bdom"].model_code,
        background_kernel,
        background_data,
        16,
        123,
        0,
        0.35,
        parallel=True,
    )
    background_serial = background_loglik(
        background_theta,
        MODELS["Bdom"].model_code,
        background_kernel,
        background_data,
        16,
        123,
        0,
        0.35,
        parallel=False,
    )
    assert background_parallel == background_serial
