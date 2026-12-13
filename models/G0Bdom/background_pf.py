"""Unlinked Mendelian background extension of the frozen M1ER model.

Joint index = 3 * main genotype + number of B copies. Gamete index =
2 * main haplotype + B indicator. No background phasing is needed because
this hypothetical locus independently segregates from every observed locus.
The original early background code supplied the joint-state operations;
founder assignments and embryo parameterization are corrected here.
"""
import math
import numpy as np
from numba import njit
from gene_drive_pf.model import (NEG_INF,draw_multinomial,random_round,
 marker_conditioned_sample,split_sexes,ryr_log_likelihood)
from model_comparison.full_pf import (G0_WILD_GENOTYPE,G0_DRIVE_RELEASE_GENOTYPE,
 G0_CONTROL_RELEASE_GENOTYPE,_logit)

@njit(cache=True)
def _main_genotype_lookup(pairs, haplotypes):
    lookup = np.zeros((haplotypes, haplotypes), dtype=np.int64)
    for genotype in range(len(pairs)):
        first = pairs[genotype, 0]
        second = pairs[genotype, 1]
        lookup[first, second] = genotype
        lookup[second, first] = genotype
    return lookup


@njit(cache=True)
def _joint_annotations(features, marker_category, ryr_counts):
    joint_genotypes = len(features) * 3
    joint_features = np.empty((joint_genotypes, 3), dtype=np.int8)
    joint_marker = np.empty(joint_genotypes, dtype=np.int8)
    joint_ryr = np.empty((joint_genotypes, 3), dtype=np.int8)
    for main_genotype in range(len(features)):
        for background_genotype in range(3):
            joint = 3 * main_genotype + background_genotype
            joint_features[joint] = features[main_genotype]
            joint_marker[joint] = marker_category[main_genotype]
            joint_ryr[joint] = ryr_counts[main_genotype]
    return joint_features, joint_marker, joint_ryr


@njit(cache=True)
def _fitness_joint(theta, features, background_mode, generation=2):
    result = np.empty(len(features) * 3)
    for main_genotype in range(len(features)):
        main_value = (
            theta[0] ** features[main_genotype, 0]
            * theta[1] ** features[main_genotype, 1]
            * theta[2] ** features[main_genotype, 2]
        )
        for background_genotype in range(3):
            value = main_value
            if background_mode == 1:
                value *= theta[6] ** background_genotype
            elif background_mode == 2 and background_genotype == 1:
                value *= theta[6]
            elif background_mode >= 3 and background_genotype > 0:
                value *= theta[6]
            # At G0, gRNA carriers are precisely the released founder class.
            # The multiplier is not transmitted to descendants.
            if background_mode == 4 and generation == 1 and features[main_genotype, 1] > 0:
                value *= theta[7]
            result[3 * main_genotype + background_genotype] = value
    return result


@njit(cache=True)
def _guide_lambdas_joint(
    state, sex, fitness, features, marker_success, marker_total,
    observed_ryr, strength,
):
    total = 0.0
    c = 0.0
    d = 0.0
    i = 0.0
    for joint_genotype in range(state.shape[1]):
        main_genotype = joint_genotype // 3
        value = state[sex, joint_genotype] * fitness[joint_genotype]
        total += value
        if features[main_genotype, 0] > 0:
            c += value
        if features[main_genotype, 1] > 0:
            d += value
        i += value * features[main_genotype, 2] / 2.0
    if total <= 0.0:
        return 0.0, 0.0, 0.0
    target_d = marker_success[0] / max(1, marker_total[0])
    target_c = marker_success[1] / max(1, marker_total[1])
    lc = strength * (_logit(target_c) - _logit(c / total))
    ld = strength * (_logit(target_d) - _logit(d / total))
    li = 0.0
    if observed_ryr[0] >= 0 and observed_ryr.sum() > 0:
        target_i = observed_ryr[1] / observed_ryr.sum()
        li = strength * (_logit(target_i) - _logit(i / total))
    return (
        min(1.5, max(-1.5, lc)),
        min(1.5, max(-1.5, ld)),
        min(1.5, max(-1.5, li)),
    )


@njit(cache=True)
def _add_joint_gametes(
    sex, main_genotype, background_genotype, count, gametes,
    main_active, female_inactive, female_active, male,
):
    if count <= 0:
        return
    sampled_main = draw_multinomial(count, gametes[sex, main_genotype])
    target = male
    if sex == 0:
        if main_active[main_genotype]:
            target = female_active
        else:
            target = female_inactive
    for haplotype in range(sampled_main.shape[0]):
        haplotype_count = sampled_main[haplotype]
        if haplotype_count <= 0:
            continue
        if background_genotype == 0:
            target[2 * haplotype] += haplotype_count
        elif background_genotype == 2:
            target[2 * haplotype + 1] += haplotype_count
        else:
            b_count = np.random.binomial(haplotype_count, 0.5)
            target[2 * haplotype] += haplotype_count - b_count
            target[2 * haplotype + 1] += b_count


@njit(cache=True)
def _guided_joint_gametes(
    state, sex, draws, fitness, features, gametes, active,
    marker_success, marker_total, observed_ryr, guide_strength,
    female_inactive, female_active, male,
):
    lc, ld, li = _guide_lambdas_joint(
        state, sex, fitness, features, marker_success, marker_total,
        observed_ryr, guide_strength,
    )
    joint_genotypes = state.shape[1]
    target = np.zeros(joint_genotypes)
    proposal = np.zeros(joint_genotypes)
    target_total = 0.0
    proposal_total = 0.0
    for joint_genotype in range(joint_genotypes):
        main_genotype = joint_genotype // 3
        value = state[sex, joint_genotype] * fitness[joint_genotype]
        target[joint_genotype] = value
        target_total += value
        if value > 0.0:
            score = (
                lc * (1.0 if features[main_genotype, 0] > 0 else 0.0)
                + ld * (1.0 if features[main_genotype, 1] > 0 else 0.0)
                + li * features[main_genotype, 2] / 2.0
            )
            proposal[joint_genotype] = value * math.exp(score)
            proposal_total += proposal[joint_genotype]
    if target_total <= 0.0 or proposal_total <= 0.0:
        return False, NEG_INF
    target /= target_total
    proposal /= proposal_total
    selected = draw_multinomial(draws, proposal)
    correction = 0.0
    for joint_genotype in range(joint_genotypes):
        count = selected[joint_genotype]
        if count <= 0:
            continue
        correction += count * (
            math.log(target[joint_genotype]) - math.log(proposal[joint_genotype])
        )
        _add_joint_gametes(
            sex, joint_genotype // 3, joint_genotype % 3, count, gametes,
            active, female_inactive, female_active, male,
        )
    return True, correction


@njit(cache=True)
def _transform_joint_haplotypes(counts, embryo_grna, embryo_ryr, targets, wt_flags):
    result = np.zeros(len(counts))
    for joint_haplotype in range(len(counts)):
        count = counts[joint_haplotype]
        if count == 0.0:
            continue
        main_haplotype = joint_haplotype // 2
        background_allele = joint_haplotype % 2
        pg = embryo_grna if wt_flags[main_haplotype, 0] else 0.0
        py = embryo_ryr if wt_flags[main_haplotype, 1] else 0.0
        probabilities = (
            (1.0 - pg) * (1.0 - py),
            (1.0 - pg) * py,
            pg * (1.0 - py),
            pg * py,
        )
        for outcome in range(4):
            transformed = targets[main_haplotype, outcome]
            result[2 * transformed + background_allele] += count * probabilities[outcome]
    return result


@njit(cache=True)
def _joint_offspring_probability(
    female_inactive, female_active, male, embryo_grna, embryo_ryr,
    targets, wt_flags, main_lookup, viable,
):
    probability = np.zeros(len(viable) * 3)
    female_total = female_inactive.sum() + female_active.sum()
    male_total = male.sum()
    if female_total <= 0.0 or male_total <= 0.0:
        return probability
    inactive = female_inactive / female_total
    active_transformed = _transform_joint_haplotypes(
        female_active / female_total, embryo_grna, embryo_ryr, targets, wt_flags
    )
    paternal = male / male_total
    paternal_transformed = _transform_joint_haplotypes(
        paternal, embryo_grna, embryo_ryr, targets, wt_flags
    )
    for maternal_joint in range(len(inactive)):
        maternal_main = maternal_joint // 2
        maternal_background = maternal_joint % 2
        for paternal_joint in range(len(paternal)):
            paternal_main = paternal_joint // 2
            paternal_background = paternal_joint % 2
            main_genotype = main_lookup[maternal_main, paternal_main]
            if viable[main_genotype] == 0:
                continue
            background_genotype = maternal_background + paternal_background
            value = (
                inactive[maternal_joint] * paternal[paternal_joint]
                + active_transformed[maternal_joint]
                * paternal_transformed[paternal_joint]
            )
            probability[3 * main_genotype + background_genotype] += value
    total = probability.sum()
    if total > 0.0:
        probability /= total
    return probability


@njit(cache=True)
def _initial_joint_state(panel, main_genotypes, background_mode):
    """Both drive and control founders are F1 B/b; reference flies are b/b."""
    state = np.zeros((2, main_genotypes * 3), dtype=np.int32)
    released = G0_DRIVE_RELEASE_GENOTYPE if panel < 3 else G0_CONTROL_RELEASE_GENOTYPE
    for sex in range(2):
        state[sex, 3 * G0_WILD_GENOTYPE] = 45
        state[sex, 3 * released + 1] = 15
    return state


@njit(cache=True)
def _propagate_joint(
    state, theta, background_mode, generation, population_size,
    marker_success, marker_total, observed_ryr, kernel, joint_marker,
    joint_ryr, main_lookup, log_factorial, guide_strength,
):
    (
        gametes, features, active, pairs, viable, marker_category,
        ryr_counts, embryo_targets, wt_flags, initial,
    ) = kernel
    fitness = _fitness_joint(theta, features, background_mode, generation)
    joint_haplotypes = gametes.shape[2] * 2
    female_inactive = np.zeros(joint_haplotypes)
    female_active = np.zeros(joint_haplotypes)
    male = np.zeros(joint_haplotypes)
    correction = 0.0
    for sex in range(2):
        current = state[sex].sum()
        if current <= 0:
            return np.zeros_like(state), NEG_INF
        draws = random_round(theta[3] * current)
        ok, value = _guided_joint_gametes(
            state, sex, draws, fitness, features, gametes, active,
            marker_success, marker_total, observed_ryr, guide_strength,
            female_inactive, female_active, male,
        )
        if not ok:
            return np.zeros_like(state), NEG_INF
        correction += value
    embryo_g = theta[4]
    embryo_y = theta[5]
    probability = _joint_offspring_probability(
        female_inactive, female_active, male, embryo_g, embryo_y,
        embryo_targets, wt_flags, main_lookup, viable,
    )
    pooled, marker_value = marker_conditioned_sample(
        probability, population_size,
        marker_success[0], marker_total[0],
        marker_success[1], marker_total[1],
        joint_marker, log_factorial,
    )
    if marker_value < NEG_INF / 2:
        return np.zeros_like(state), NEG_INF
    proposed = split_sexes(pooled)
    value = correction + marker_value + ryr_log_likelihood(
        proposed, observed_ryr, joint_ryr, log_factorial
    )
    return proposed, value


