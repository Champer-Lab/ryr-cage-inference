"""Full G0-to-G12 particle filter for M2 plus embryo resistance rates.

Both models use the same 72 generation-level observation blocks.  Effective
parental contributions are ``rho * current sex-specific adult count`` and are
sampled with replacement.  Observation-guided parent sampling is an importance
proposal with an exact target/proposal correction.
"""
from __future__ import annotations

import math

import numpy as np
from numba import njit

from gene_drive_pf.model import (
    NEG_INF,
    draw_multinomial,
    marker_conditioned_sample,
    offspring_probability,
    random_round,
    ryr_log_likelihood,
    split_sexes,
    systematic_indices,
)


G0_WILD_GENOTYPE = 0
G0_DRIVE_RELEASE_GENOTYPE = 16
G0_CONTROL_RELEASE_GENOTYPE = 7


@njit(cache=True)
def _logit(value):
    value = min(0.99, max(0.01, value))
    return math.log(value) - math.log1p(-value)


@njit(cache=True)
def _fitness_main(theta, features, ryr_counts, model_code, panel, generation):
    result = np.empty(len(features))
    for genotype in range(len(features)):
        value = (
            theta[0] ** features[genotype, 0]
            * theta[1] ** features[genotype, 1]
            * theta[2] ** features[genotype, 2]
        )
        if generation == 1:
            if panel < 3 and genotype == G0_DRIVE_RELEASE_GENOTYPE:
                value *= theta[6]
            elif panel >= 3 and genotype == G0_CONTROL_RELEASE_GENOTYPE:
                value *= theta[6]
        result[genotype] = value
    return result


@njit(cache=True)
def _guide_lambdas_main(
    state, sex, fitness, features, ryr_counts, marker_success, marker_total,
    observed_ryr, strength,
):
    total = 0.0
    c = 0.0
    d = 0.0
    i = 0.0
    for genotype in range(len(features)):
        value = state[sex, genotype] * fitness[genotype]
        total += value
        if features[genotype, 0] > 0:
            c += value
        if features[genotype, 1] > 0:
            d += value
        i += value * features[genotype, 2] / 2.0
    if total <= 0.0:
        return 0.0, 0.0, 0.0
    pc = c / total
    pd = d / total
    pi = i / total
    target_d = marker_success[0] / max(1, marker_total[0])
    target_c = marker_success[1] / max(1, marker_total[1])
    lc = strength * (_logit(target_c) - _logit(pc))
    ld = strength * (_logit(target_d) - _logit(pd))
    li = 0.0
    if observed_ryr[0] >= 0 and observed_ryr.sum() > 0:
        target_i = observed_ryr[1] / observed_ryr.sum()
        li = strength * (_logit(target_i) - _logit(pi))
    return (
        min(1.5, max(-1.5, lc)),
        min(1.5, max(-1.5, ld)),
        min(1.5, max(-1.5, li)),
    )


@njit(cache=True)
def _guided_main_gametes(
    state, sex, draws, fitness, features, gametes, active,
    marker_success, marker_total, observed_ryr, ryr_counts, guide_strength,
    female_inactive, female_active, male,
):
    lc, ld, li = _guide_lambdas_main(
        state, sex, fitness, features, ryr_counts, marker_success, marker_total,
        observed_ryr, guide_strength,
    )
    target = np.zeros(len(features))
    proposal = np.zeros(len(features))
    target_total = 0.0
    proposal_total = 0.0
    for genotype in range(len(features)):
        value = state[sex, genotype] * fitness[genotype]
        target[genotype] = value
        target_total += value
        if value > 0.0:
            score = (
                lc * (1.0 if features[genotype, 0] > 0 else 0.0)
                + ld * (1.0 if features[genotype, 1] > 0 else 0.0)
                + li * features[genotype, 2] / 2.0
            )
            proposal[genotype] = value * math.exp(score)
            proposal_total += proposal[genotype]
    if target_total <= 0.0 or proposal_total <= 0.0:
        return False, NEG_INF
    target /= target_total
    proposal /= proposal_total
    selected = draw_multinomial(draws, proposal)
    correction = 0.0
    for genotype in range(len(features)):
        count = selected[genotype]
        if count <= 0:
            continue
        correction += count * (
            math.log(target[genotype]) - math.log(proposal[genotype])
        )
        sampled = draw_multinomial(count, gametes[sex, genotype])
        if sex == 0:
            if active[genotype]:
                female_active += sampled
            else:
                female_inactive += sampled
        else:
            male += sampled
    return True, correction


@njit(cache=True)
def _initial_main_state(panel, genotypes):
    state = np.zeros((2, genotypes), dtype=np.int32)
    released = G0_DRIVE_RELEASE_GENOTYPE if panel < 3 else G0_CONTROL_RELEASE_GENOTYPE
    for sex in range(2):
        state[sex, G0_WILD_GENOTYPE] = 45
        state[sex, released] = 15
    return state


@njit(cache=True)
def _propagate_main(
    state, theta, model_code, panel, generation, population_size,
    marker_success, marker_total, observed_ryr, kernel, log_factorial,
    guide_strength,
):
    (
        gametes, features, active, pairs, viable, marker_category,
        ryr_counts, embryo_targets, wt_flags, initial,
    ) = kernel
    fitness = _fitness_main(theta, features, ryr_counts, model_code, panel, generation)
    female_inactive = np.zeros(gametes.shape[2])
    female_active = np.zeros(gametes.shape[2])
    male = np.zeros(gametes.shape[2])
    correction = 0.0
    for sex in range(2):
        current = state[sex].sum()
        if current <= 0:
            return np.zeros_like(state), NEG_INF
        draws = random_round(theta[3] * current)
        ok, value = _guided_main_gametes(
            state, sex, draws, fitness, features, gametes, active,
            marker_success, marker_total, observed_ryr, ryr_counts,
            guide_strength, female_inactive, female_active, male,
        )
        if not ok:
            return np.zeros_like(state), NEG_INF
        correction += value
    embryo_g = theta[4]
    embryo_y = theta[5]
    probability = offspring_probability(
        female_inactive, female_active, male, embryo_g, embryo_y,
        embryo_targets, wt_flags, pairs, viable,
    )
    pooled, marker_value = marker_conditioned_sample(
        probability, population_size,
        marker_success[0], marker_total[0],
        marker_success[1], marker_total[1],
        marker_category, log_factorial,
    )
    if marker_value < NEG_INF / 2:
        return np.zeros_like(state), NEG_INF
    proposed = split_sexes(pooled)
    value = correction + marker_value + ryr_log_likelihood(
        proposed, observed_ryr, ryr_counts, log_factorial
    )
    return proposed, value


@njit(cache=True, nogil=True)
def panel_loglik_main(
    theta, model_code, kernel, data, particles, seed, panel,
    guide_strength=0.40,
):
    marker_success, marker_total, cohort_size, observed_ryr = data
    features = kernel[1]
    max_factorial = int(2 * cohort_size.max() + 10)
    log_factorial = np.zeros(max_factorial + 1)
    for value in range(2, max_factorial + 1):
        log_factorial[value] = log_factorial[value - 1] + math.log(value)
    np.random.seed(seed)
    state = np.empty((particles, 2, len(features)), dtype=np.int32)
    initial = _initial_main_state(panel, len(features))
    for particle in range(particles):
        state[particle] = initial
    loglik = 0.0
    for generation in range(1, cohort_size.shape[1]):
        proposed = np.zeros_like(state)
        logweight = np.full(particles, NEG_INF)
        for particle in range(particles):
            proposed[particle], logweight[particle] = _propagate_main(
                state[particle], theta, model_code, panel, generation,
                cohort_size[panel, generation], marker_success[panel, generation],
                marker_total[panel, generation], observed_ryr[panel, generation],
                kernel, log_factorial, guide_strength,
            )
        peak = logweight.max()
        if peak < NEG_INF / 2:
            return NEG_INF
        scaled = np.exp(logweight - peak)
        total = scaled.sum()
        loglik += peak + math.log(total / particles)
        state = proposed[systematic_indices(scaled / total)].copy()
    return loglik
