"""Biological transition and observation primitives.

The state is an integer array with shape ``(sex, diploid_genotype)``.  The
transition first samples effective parental contributions with replacement,
then samples gametes, applies germline/embryo conversion and RYR-R/R lethality,
and finally creates the observed number of offspring.  Fluorescence is used in
an exact conditional proposal; RYR sequencing remains in the particle weight.

This module contains no parameter inference.  Keeping the biological process
separate makes it possible to see which randomness belongs to the model and
which randomness is only a Monte Carlo proposal.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from numba import njit


NEG_INF = -1.0e300
def load_kernel(path: Path):
    saved = np.load(path)
    names = (
        "gametes",
        "features",
        "active",
        "pairs",
        "viable",
        "marker_category",
        "ryr_counts",
        "embryo_targets",
        "wt_flags",
        "initial",
    )
    return tuple(np.ascontiguousarray(saved[name]) for name in names)


def load_data(path: Path):
    saved = np.load(path)
    names = ("marker_success", "marker_total", "cohort_size", "ryr_counts")
    return tuple(np.ascontiguousarray(saved[name]) for name in names)


def load_initializer(path: Path):
    saved = np.load(path)
    return np.ascontiguousarray(saved["states"])


@njit(cache=True)
def logaddexp_pair(a, b):
    if a < b:
        a, b = b, a
    if b < NEG_INF / 2:
        return a
    return a + math.log1p(math.exp(b - a))


@njit(cache=True)
def log_comb(n, k, log_factorial):
    if k < 0 or k > n:
        return NEG_INF
    return log_factorial[n] - log_factorial[k] - log_factorial[n - k]


@njit(cache=True)
def random_round(value):
    lower = int(math.floor(value))
    if np.random.random() < value - lower:
        lower += 1
    return max(1, lower)


@njit(cache=True)
def draw_multinomial(draws, probabilities):
    """Numerically stable multinomial draw with a fast large-count path."""
    result = np.zeros(len(probabilities), dtype=np.int32)
    total = 0.0
    for index in range(len(probabilities)):
        total += max(0.0, probabilities[index])
    if total <= 0.0 or draws <= 0:
        return result

    # Sequential binomials avoid one categorical draw per contribution when
    # the with-replacement draw ratio is large.  Explicit clipping also avoids
    # the rounding failure seen in Numba's multinomial implementation.
    if draws >= 64:
        remaining_draws = draws
        remaining_probability = total
        last_positive = -1
        for index in range(len(probabilities)):
            if probabilities[index] > 0.0:
                last_positive = index
        for index in range(len(probabilities)):
            value = max(0.0, probabilities[index])
            if value <= 0.0 or remaining_draws <= 0:
                continue
            if index == last_positive or remaining_probability <= value:
                sampled = remaining_draws
            else:
                conditional = value / remaining_probability
                conditional = min(1.0, max(0.0, conditional))
                sampled = np.random.binomial(remaining_draws, conditional)
            result[index] = sampled
            remaining_draws -= sampled
            remaining_probability = max(0.0, remaining_probability - value)
        if remaining_draws > 0 and last_positive >= 0:
            result[last_positive] += remaining_draws
        return result

    cumulative = np.empty(len(probabilities), dtype=np.float64)
    total = 0.0
    for index in range(len(probabilities)):
        total += max(0.0, probabilities[index])
        cumulative[index] = total
    if total <= 0.0:
        return result
    cumulative /= total
    cumulative[-1] = 1.0
    for _ in range(draws):
        value = np.random.random()
        lower = 0
        upper = len(cumulative) - 1
        while lower < upper:
            middle = (lower + upper) // 2
            if value <= cumulative[middle]:
                upper = middle
            else:
                lower = middle + 1
        result[lower] += 1
    return result


@njit(cache=True)
def sample_contribution_gametes(
    state_by_sex,
    sex,
    draw_count,
    fitness,
    gametes,
    active,
    female_inactive,
    female_active,
    male,
):
    n_genotypes = state_by_sex.shape[1]
    probabilities = np.zeros(n_genotypes, dtype=np.float64)
    total = 0.0
    for genotype in range(n_genotypes):
        value = state_by_sex[sex, genotype] * fitness[genotype]
        probabilities[genotype] = value
        total += value
    if total <= 0.0:
        return False
    probabilities /= total
    selected = draw_multinomial(draw_count, probabilities)
    for genotype in range(n_genotypes):
        count = selected[genotype]
        if count == 0:
            continue
        sampled = draw_multinomial(count, gametes[sex, genotype])
        if sex == 0:
            if active[genotype]:
                female_active += sampled
            else:
                female_inactive += sampled
        else:
            male += sampled
    return True


@njit(cache=True)
def add_selected_genotype_gametes(
    sex,
    genotype,
    count,
    gametes,
    active,
    female_inactive,
    female_active,
    male,
):
    """Generate gametes for an already selected set of parental contributions."""
    if count <= 0:
        return
    sampled = draw_multinomial(count, gametes[sex, genotype])
    if sex == 0:
        if active[genotype]:
            female_active += sampled
        else:
            female_inactive += sampled
    else:
        male += sampled


@njit(cache=True)
def transform_haplotypes(counts, embryo_grna, embryo_ryr, targets, wt_flags):
    result = np.zeros(len(counts), dtype=np.float64)
    for haplotype in range(len(counts)):
        if counts[haplotype] == 0.0:
            continue
        pg = embryo_grna if wt_flags[haplotype, 0] else 0.0
        py = embryo_ryr if wt_flags[haplotype, 1] else 0.0
        probabilities = (
            (1.0 - pg) * (1.0 - py),
            (1.0 - pg) * py,
            pg * (1.0 - py),
            pg * py,
        )
        for outcome in range(4):
            result[targets[haplotype, outcome]] += counts[haplotype] * probabilities[outcome]
    return result


@njit(cache=True)
def offspring_probability(
    female_inactive,
    female_active,
    male,
    embryo_grna,
    embryo_ryr,
    targets,
    wt_flags,
    pairs,
    viable,
):
    female_total = female_inactive.sum() + female_active.sum()
    male_total = male.sum()
    probability = np.zeros(len(pairs), dtype=np.float64)
    if female_total <= 0.0 or male_total <= 0.0:
        return probability

    inactive = female_inactive / female_total
    active_transformed = transform_haplotypes(
        female_active / female_total, embryo_grna, embryo_ryr, targets, wt_flags
    )
    paternal = male / male_total
    paternal_transformed = transform_haplotypes(
        paternal, embryo_grna, embryo_ryr, targets, wt_flags
    )
    for genotype in range(len(pairs)):
        maternal = pairs[genotype, 0]
        paternal_haplotype = pairs[genotype, 1]
        value = (
            inactive[maternal] * paternal[paternal_haplotype]
            + active_transformed[maternal] * paternal_transformed[paternal_haplotype]
        )
        if maternal != paternal_haplotype:
            value += (
                inactive[paternal_haplotype] * paternal[maternal]
                + active_transformed[paternal_haplotype] * paternal_transformed[maternal]
            )
        probability[genotype] = value * viable[genotype]
    total = probability.sum()
    if total > 0.0:
        probability /= total
    return probability


@njit(cache=True)
def ryr_guided_probability(probability, observed, ryr_genotype_counts, strength):
    """Exponentially tilt offspring genotypes toward the RYR observation.

    This is only an importance proposal.  `propagate_one_generation` applies the exact
    likelihood-ratio correction, so changing `strength` does not change the
    fitted biological or observation model.
    """
    if strength <= 0.0 or observed[0] < 0:
        return probability.copy()
    observed_total = observed.sum()
    target0 = 2.0 * observed[0] / observed_total
    target1 = 2.0 * observed[1] / observed_total
    lam0 = 0.0
    lam1 = 0.0
    # Solve the two-parameter exponential-family moment equations.  R is the
    # reference allele, leaving WT and I as the two nonredundant statistics.
    for _ in range(20):
        peak = -1.0e300
        for genotype in range(len(probability)):
            if probability[genotype] > 0.0:
                value = (
                    math.log(probability[genotype])
                    + lam0 * ryr_genotype_counts[genotype, 0]
                    + lam1 * ryr_genotype_counts[genotype, 1]
                )
                if value > peak:
                    peak = value
        total = 0.0
        mean0 = 0.0
        mean1 = 0.0
        second00 = 0.0
        second01 = 0.0
        second11 = 0.0
        for genotype in range(len(probability)):
            if probability[genotype] <= 0.0:
                continue
            x0 = ryr_genotype_counts[genotype, 0]
            x1 = ryr_genotype_counts[genotype, 1]
            weight = math.exp(
                math.log(probability[genotype])
                + lam0 * x0 + lam1 * x1 - peak
            )
            total += weight
            mean0 += weight * x0
            mean1 += weight * x1
            second00 += weight * x0 * x0
            second01 += weight * x0 * x1
            second11 += weight * x1 * x1
        if total <= 0.0:
            return probability.copy()
        mean0 /= total
        mean1 /= total
        covariance00 = second00 / total - mean0 * mean0 + 1e-6
        covariance01 = second01 / total - mean0 * mean1
        covariance11 = second11 / total - mean1 * mean1 + 1e-6
        error0 = target0 - mean0
        error1 = target1 - mean1
        if abs(error0) + abs(error1) < 1e-7:
            break
        determinant = covariance00 * covariance11 - covariance01 * covariance01
        if determinant <= 1e-10:
            break
        step0 = (covariance11 * error0 - covariance01 * error1) / determinant
        step1 = (-covariance01 * error0 + covariance00 * error1) / determinant
        # Damping and clipping prevent a noisy observation outside the
        # currently reachable support from producing a degenerate proposal.
        scale = max(1.0, abs(step0) / 2.0, abs(step1) / 2.0)
        lam0 = min(8.0, max(-8.0, lam0 + step0 / scale))
        lam1 = min(8.0, max(-8.0, lam1 + step1 / scale))

    lam0 *= strength
    lam1 *= strength
    result = np.zeros(len(probability), dtype=np.float64)
    peak = -1.0e300
    for genotype in range(len(probability)):
        if probability[genotype] > 0.0:
            value = (
                math.log(probability[genotype])
                + lam0 * ryr_genotype_counts[genotype, 0]
                + lam1 * ryr_genotype_counts[genotype, 1]
            )
            if value > peak:
                peak = value
    total = 0.0
    for genotype in range(len(probability)):
        if probability[genotype] > 0.0:
            result[genotype] = math.exp(
                math.log(probability[genotype])
                + lam0 * ryr_genotype_counts[genotype, 0]
                + lam1 * ryr_genotype_counts[genotype, 1] - peak
            )
            total += result[genotype]
    if total > 0.0:
        result /= total
    return result


@njit(cache=True)
def marker_conditioned_sample(
    genotype_probability,
    population_size,
    d_success,
    d_total,
    c_success,
    c_total,
    marker_category,
    log_factorial,
):
    """Return an exact-marker-conditioned pooled genotype count and log normalizer.

    Both markers refer to the same cohort.  Cas9 is fully scored.  The two
    exceptional rows have only a few missing D calls, which are integrated out.
    """
    if c_total != population_size:
        return np.zeros(len(genotype_probability), dtype=np.int32), NEG_INF
    missing_d = population_size - d_total
    if missing_d < 0:
        return np.zeros(len(genotype_probability), dtype=np.int32), NEG_INF

    category_probability = np.zeros(4, dtype=np.float64)
    for genotype in range(len(genotype_probability)):
        category_probability[marker_category[genotype]] += genotype_probability[genotype]

    capacity = (missing_d + 1) * (population_size + 1)
    log_weights = np.full(capacity, NEG_INF, dtype=np.float64)
    d_values = np.zeros(capacity, dtype=np.int32)
    k_values = np.zeros(capacity, dtype=np.int32)
    used = 0
    peak = NEG_INF
    for d_count in range(d_success, d_success + missing_d + 1):
        observation_log_probability = 0.0
        if missing_d > 0:
            observation_log_probability = (
                log_comb(d_count, d_success, log_factorial)
                + log_comb(population_size - d_count, d_total - d_success, log_factorial)
                - log_comb(population_size, d_total, log_factorial)
            )
        lower = max(0, d_count + c_success - population_size)
        upper = min(d_count, c_success)
        for intersection in range(lower, upper + 1):
            category_counts = np.empty(4, dtype=np.int32)
            category_counts[0] = population_size - d_count - c_success + intersection
            category_counts[1] = c_success - intersection
            category_counts[2] = d_count - intersection
            category_counts[3] = intersection
            log_probability = log_factorial[population_size] + observation_log_probability
            valid = True
            for category in range(4):
                count = category_counts[category]
                log_probability -= log_factorial[count]
                if count > 0:
                    if category_probability[category] <= 0.0:
                        valid = False
                        break
                    log_probability += count * math.log(category_probability[category])
            if valid:
                log_weights[used] = log_probability
                d_values[used] = d_count
                k_values[used] = intersection
                if log_probability > peak:
                    peak = log_probability
                used += 1
    if used == 0 or peak < NEG_INF / 2:
        return np.zeros(len(genotype_probability), dtype=np.int32), NEG_INF

    total_scaled = 0.0
    for index in range(used):
        total_scaled += math.exp(log_weights[index] - peak)
    log_normalizer = peak + math.log(total_scaled)
    target = np.random.random() * total_scaled
    cumulative = 0.0
    selected_index = used - 1
    for index in range(used):
        cumulative += math.exp(log_weights[index] - peak)
        if target <= cumulative:
            selected_index = index
            break

    d_count = d_values[selected_index]
    intersection = k_values[selected_index]
    category_counts = np.empty(4, dtype=np.int32)
    category_counts[0] = population_size - d_count - c_success + intersection
    category_counts[1] = c_success - intersection
    category_counts[2] = d_count - intersection
    category_counts[3] = intersection
    result = np.zeros(len(genotype_probability), dtype=np.int32)
    for category in range(4):
        count = category_counts[category]
        if count == 0:
            continue
        probabilities = np.zeros(len(genotype_probability), dtype=np.float64)
        if category_probability[category] <= 0.0:
            return result, NEG_INF
        for genotype in range(len(genotype_probability)):
            if marker_category[genotype] == category:
                probabilities[genotype] = (
                    genotype_probability[genotype] / category_probability[category]
                )
        result += draw_multinomial(count, probabilities)
    return result, log_normalizer


@njit(cache=True)
def split_sexes(pooled_counts):
    result = np.zeros((2, len(pooled_counts)), dtype=np.int32)
    for genotype in range(len(pooled_counts)):
        female = np.random.binomial(pooled_counts[genotype], 0.5)
        result[0, genotype] = female
        result[1, genotype] = pooled_counts[genotype] - female
    return result


@njit(cache=True)
def ryr_log_likelihood(state, observed, ryr_genotype_counts, log_factorial):
    if observed[0] < 0:
        return 0.0
    population = np.zeros(3, dtype=np.int32)
    for sex in range(2):
        for genotype in range(state.shape[1]):
            count = state[sex, genotype]
            if count:
                for allele in range(3):
                    population[allele] += count * ryr_genotype_counts[genotype, allele]
    sample_total = observed.sum()
    population_total = population.sum()
    value = -log_comb(population_total, sample_total, log_factorial)
    for allele in range(3):
        if observed[allele] > population[allele]:
            return NEG_INF
        value += log_comb(population[allele], observed[allele], log_factorial)
    return value


@njit(cache=True)
def systematic_indices(normalized_weights):
    n = len(normalized_weights)
    result = np.empty(n, dtype=np.int64)
    cumulative = np.cumsum(normalized_weights)
    cumulative[-1] = 1.0
    offset = np.random.random() / n
    index = 0
    for draw in range(n):
        point = offset + draw / n
        while point > cumulative[index]:
            index += 1
        result[draw] = index
    return result
