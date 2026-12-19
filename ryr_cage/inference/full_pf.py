"""Full G0-to-G12 particle filter for the three-locus models.

The main three-locus models use the same 72 generation-level observation
blocks. Effective parental contributions are ``rho * current sex-specific
adult count`` and are sampled with replacement. Observation-guided parent
sampling is an importance proposal with an exact target/proposal correction.

Each particle stores a full ``(sex, genotype)`` state. Fluorescence is
integrated exactly while sampling offspring, whereas RYR sequencing remains a
hypergeometric likelihood factor on the proposed adult population.
"""
from __future__ import annotations

import math

import numpy as np
from numba import njit

from ..genetics.transmission import (
    NEG_INF,
    _draw_multinomial_core,
    _marker_conditioned_sample_core,
    offspring_probability,
    random_round,
    ryr_log_likelihood,
    split_sexes,
)
from ..types import AnyArray, FloatArray, Int32Array, Kernel

# Canonical diploid genotypes of the wild-type and released founder classes.
G0_WILD_GENOTYPE = 0
G0_DRIVE_RELEASE_GENOTYPE = 16
G0_CONTROL_RELEASE_GENOTYPE = 7


@njit(cache=True)
def _logit(value: float) -> float:
    """Compute a clipped logit safe for particle-filter guidance.

    Args:
        value: Probability-like scalar.

    Returns:
        Log-odds after clipping ``value`` to ``[0.01, 0.99]``.
    """
    # Clip probabilities away from zero and one before taking log-odds.
    value = min(0.99, max(0.01, value))
    # Compute log(p / (1 - p)) with log1p for stability near p = 1.
    return math.log(value) - math.log1p(-value)


@njit(cache=True)
def _fitness_main(
    theta: FloatArray,
    features: AnyArray,
    ryr_counts: AnyArray,
    model_code: int,
    panel: int,
    generation: int,
) -> FloatArray:
    """Compute diploid fitness multipliers for the main three-locus locus.

    Fitness is multiplicative per Cas9, gRNA and RYR-I copy. The G0 release
    multiplier applies only at generation 1 to the released founder genotype
    in the corresponding drive or control panel.

    Args:
        theta: Physical parameter vector.
        features: Genotype copy counts for Cas9, gRNA and RYR-I.
        ryr_counts: RYR allele counts per diploid genotype.
        model_code: Integer model code.
        panel: Cage/panel index.
        generation: Generation index (1-based observation row).

    Returns:
        Fitness multiplier array with one entry per diploid genotype.
    """
    # Allocate one multiplier per diploid genotype.
    result = np.empty(len(features))
    # Evaluate each genotype's multiplicative fitness.
    for genotype in range(len(features)):
        # Per-copy effects are raised to the genotype's allele copy counts.
        value = (
            theta[0] ** features[genotype, 0]
            * theta[1] ** features[genotype, 1]
            * theta[2] ** features[genotype, 2]
        )
        # Apply the nonheritable G0 release multiplier at the release transition.
        if generation == 1 and (
            (panel < 3 and genotype == G0_DRIVE_RELEASE_GENOTYPE)
            or (panel >= 3 and genotype == G0_CONTROL_RELEASE_GENOTYPE)
        ):
            # G0 gRNA-carrier fitness is shared across all six cages.
            value *= theta[6]
        # Store the diploid genotype fitness.
        result[genotype] = value
    return result


@njit(cache=True)
def _guided_main_gametes(
    state: AnyArray,
    sex: int,
    draws: int,
    fitness: FloatArray,
    features: AnyArray,
    gametes: AnyArray,
    active: AnyArray,
    marker_success: AnyArray,
    marker_total: AnyArray,
    observed_ryr: AnyArray,
    ryr_counts: AnyArray,
    guide_strength: float,
    female_inactive: FloatArray,
    female_active: FloatArray,
    male: FloatArray,
    target: FloatArray,
    proposal: FloatArray,
    selected: Int32Array,
    sampled: Int32Array,
) -> tuple[bool, float]:
    """Sample main-locus gametes from an observation-guided proposal.

    Parental genotype contributions are drawn from an exponential tilt of the
    true fitness-weighted distribution. Each selected parent then contributes
    gametes from the precomputed sex/genotype gamete table, and the exact
    log target-to-proposal ratio is returned as the importance correction.

    Args:
        state: Current diploid state array.
        sex: Sex index being sampled.
        draws: Number of effective parental contributions.
        fitness: Genotype fitness multipliers.
        features: Genotype feature matrix.
        gametes: Precomputed gamete table.
        active: Active-germline-cut genotype mask.
        marker_success: Observed marker-positive counts.
        marker_total: Marker-scored totals.
        observed_ryr: Observed RYR allele counts.
        ryr_counts: RYR allele count matrix.
        guide_strength: Guidance strength exponent.
        female_inactive: Accumulator for inactive female gametes.
        female_active: Accumulator for active female gametes.
        male: Accumulator for male gametes.
        target: Reusable target-weight buffer.
        proposal: Reusable tilted-proposal buffer.
        selected: Reusable selected-genotype count buffer.
        sampled: Reusable gamete count buffer.

    Returns:
        Tuple ``(ok, correction)`` with importance log correction.
    """
    # Build target weights and observed-feature moments in one genotype pass.
    # The target and proposal buffers are filled completely below.
    total = 0.0
    c = 0.0
    d = 0.0
    i = 0.0
    for genotype in range(len(features)):
        # Target mass before normalization is abundance times fitness.
        value = state[sex, genotype] * fitness[genotype]
        target[genotype] = value
        total += value
        # Cas9-positive carrier mass.
        if features[genotype, 0] > 0:
            c += value
        # gRNA-positive carrier mass.
        if features[genotype, 1] > 0:
            d += value
        # RYR-I allele-copy mass, two copies per diploid adult.
        i += value * features[genotype, 2] / 2.0
    # No weighted parent gives no usable guidance direction.
    if total <= 0.0:
        return False, NEG_INF
    # Convert weighted masses to current carrier/allele probabilities.
    pc = c / total
    pd = d / total
    pi = i / total
    # Target marker probabilities from observed success/total ratios.
    target_d = marker_success[0] / max(1, marker_total[0])
    target_c = marker_success[1] / max(1, marker_total[1])
    # Log-odds differences drive the gRNA and Cas9 tilt coefficients.
    lc = guide_strength * (_logit(target_c) - _logit(pc))
    ld = guide_strength * (_logit(target_d) - _logit(pd))
    # RYR tilt stays zero for unsequenced generations.
    li = 0.0
    if observed_ryr[0] >= 0 and observed_ryr.sum() > 0:
        # Target RYR-I allele frequency from observed sequenced counts.
        target_i = observed_ryr[1] / observed_ryr.sum()
        # Damp the RYR log-odds discrepancy by the guidance strength.
        li = guide_strength * (_logit(target_i) - _logit(pi))
    # Clip each coefficient to the safe proposal range [-1.5, 1.5].
    lc = min(1.5, max(-1.5, lc))
    ld = min(1.5, max(-1.5, ld))
    li = min(1.5, max(-1.5, li))
    # Tilt the stored target weights into proposal weights in one second pass.
    proposal_total = 0.0
    for genotype in range(len(features)):
        value = target[genotype]
        if value > 0.0:
            # Tilt score combines carrier indicators and per-copy RYR-I dosage.
            score = (
                lc * (1.0 if features[genotype, 0] > 0 else 0.0)
                + ld * (1.0 if features[genotype, 1] > 0 else 0.0)
                + li * features[genotype, 2] / 2.0
            )
            # Proposal mass is target mass multiplied by exp(score).
            proposal[genotype] = value * math.exp(score)
            proposal_total += proposal[genotype]
        else:
            # Clear any stale value from a previous particle using this buffer.
            proposal[genotype] = 0.0
    # Both distributions must have positive mass for sampling.
    if total <= 0.0 or proposal_total <= 0.0:
        return False, NEG_INF
    # Normalize both genotype-selection distributions.
    target /= total
    proposal /= proposal_total
    # Draw parental contributions from the importance proposal.
    _draw_multinomial_core(draws, proposal, selected)
    # Accumulate importance weights and sample gametes from selected parents.
    correction = 0.0
    for genotype in range(len(features)):
        count = selected[genotype]
        if count <= 0:
            continue
        # Exact importance log correction for this genotype's selected count.
        correction += count * (
            math.log(target[genotype]) - math.log(proposal[genotype])
        )
        # Sample gametes for all selected parents of this genotype.
        _draw_multinomial_core(count, gametes[sex, genotype], sampled)
        # Route gametes into the female active/inactive or male pools.
        if sex == 0:
            if active[genotype]:
                female_active += sampled
            else:
                female_inactive += sampled
        else:
            male += sampled
    return True, correction


@njit(cache=True)
def _initial_main_state(panel: int, genotypes: int) -> Int32Array:
    """Return the deterministic G0 diploid count state for one panel.

    Both sexes start with 45 wild-type individuals and 15 released founder
    individuals. Drive cages use the Cas9/gRNA drive genotype; control cages
    use the corresponding control release genotype.

    Args:
        panel: Cage/panel index; panels below three are drive cages.
        genotypes: Number of main-locus diploid genotypes.

    Returns:
        Integer state array with shape ``(2, genotypes)``.
    """
    # Allocate a two-sex state vector for the main locus.
    state = np.zeros((2, genotypes), dtype=np.int32)
    # Select the released founder class according to cage type.
    released = G0_DRIVE_RELEASE_GENOTYPE if panel < 3 else G0_CONTROL_RELEASE_GENOTYPE
    # Initialize identical founder counts in females and males.
    for sex in range(2):
        # 45 wild-type founders per sex.
        state[sex, G0_WILD_GENOTYPE] = 45
        # 15 released founders per sex.
        state[sex, released] = 15
    return state


@njit(cache=True)
def _propagate_main(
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
    guide_strength: float,
    female_inactive: FloatArray,
    female_active: FloatArray,
    male: FloatArray,
    marker_log_weights: FloatArray,
    marker_d_values: Int32Array,
    marker_k_values: Int32Array,
    marker_result: Int32Array,
    marker_probabilities: FloatArray,
    marker_category_probability: FloatArray,
    marker_sampled_counts: Int32Array,
    guided_target: FloatArray,
    guided_proposal: FloatArray,
    guided_selected: Int32Array,
    guided_sampled: Int32Array,
) -> tuple[AnyArray, float]:
    """Propagate one particle through one generation of the main filter.

    The function draws guided parental gametes, combines them into an
    offspring genotype distribution, samples the observed adult cohort via
    exact marker conditioning, and returns the log-weight increment equal to
    the importance correction plus fluorescence and sequencing likelihoods.

    Args:
        state: Parent particle state with shape ``(2, genotypes)``.
        theta: Physical parameter vector.
        fitness: Precomputed generation-specific genotype fitness array.
        model_code: Integer model code.
        panel: Cage/panel index.
        generation: Target generation index.
        population_size: Observed adult cohort size at this generation.
        marker_success: Observed marker-positive counts for this panel/row.
        marker_total: Marker-scored totals for this panel/row.
        observed_ryr: Observed RYR allele counts for this panel/row.
        kernel: Precomputed transition kernel tuple.
        log_factorial: Precomputed log-factorial lookup table.
        guide_strength: Observation-guidance strength.
        female_inactive: Reusable female-inactive gamete accumulator.
        female_active: Reusable female-active gamete accumulator.
        male: Reusable male gamete accumulator.
        marker_log_weights: Reusable marker log-weight buffer.
        marker_d_values: Reusable marker true-D count buffer.
        marker_k_values: Reusable marker intersection buffer.
        marker_result: Reusable marker genotype count output buffer.
        marker_probabilities: Reusable within-category probability buffer.
        marker_category_probability: Reusable four-category mass buffer.
        marker_sampled_counts: Reusable temporary marker sample buffer.
        guided_target: Reusable target-weight buffer for gamete guidance.
        guided_proposal: Reusable proposal-weight buffer for gamete guidance.
        guided_selected: Reusable selected-genotype count buffer.
        guided_sampled: Reusable sampled-gamete count buffer.

    Returns:
        Tuple ``(proposed_state, incremental_log_weight)``.
    """
    # Unpack the transition kernel into named arrays for readability.
    (
        gametes, features, active, pairs, viable, marker_category,
        ryr_counts, embryo_targets, wt_flags, _initial,
    ) = kernel
    # Reset reusable gamete pools for this particle.
    for index in range(len(female_inactive)):
        female_inactive[index] = 0.0
        female_active[index] = 0.0
        male[index] = 0.0
    # Accumulate log target-to-proposal corrections across both sexes.
    correction = 0.0
    # Sample female (0) and male (1) parental contributions.
    for sex in range(2):
        # Current adult count of this sex in the parent particle.
        current = state[sex].sum()
        # Extinction of either sex absorbs the particle with zero likelihood.
        if current <= 0:
            return np.zeros_like(state), NEG_INF
        # Effective number of parental draws is rho times current abundance.
        draws = random_round(theta[3] * current)
        # Sample guided gametes and accumulate the importance correction.
        ok, value = _guided_main_gametes(
            state, sex, draws, fitness, features, gametes, active,
            marker_success, marker_total, observed_ryr, ryr_counts,
            guide_strength, female_inactive, female_active, male,
            guided_target, guided_proposal, guided_selected, guided_sampled,
        )
        # Failed proposal sampling means zero likelihood for this particle.
        if not ok:
            return np.zeros_like(state), NEG_INF
        # Add this sex's importance correction to the particle log weight.
        correction += value
    # Extract embryo resistance probabilities from the physical parameter vector.
    embryo_g = theta[4]
    embryo_y = theta[5]
    # Combine parental gametes into normalized viable offspring probabilities.
    probability = offspring_probability(
        female_inactive, female_active, male, embryo_g, embryo_y,
        embryo_targets, wt_flags, pairs, viable,
    )
    # Sample marker-conditioned pooled offspring and its fluorescence likelihood.
    pooled, marker_value = _marker_conditioned_sample_core(
        probability, population_size,
        marker_success[0], marker_total[0],
        marker_success[1], marker_total[1],
        marker_category, log_factorial,
        marker_log_weights, marker_d_values, marker_k_values,
        marker_result, marker_probabilities, marker_category_probability,
        marker_sampled_counts,
    )
    # Marker likelihood zero means no particle survives this observation row.
    if marker_value < NEG_INF / 2:
        return np.zeros_like(state), NEG_INF
    # Split the pooled offspring into females and males.
    proposed = split_sexes(pooled)
    # Total increment combines importance correction, fluorescence and RYR.
    value = correction + marker_value + ryr_log_likelihood(
        proposed, observed_ryr, ryr_counts, log_factorial
    )
    return proposed, value
