"""Unlinked Mendelian background extension of the three-locus models.

Joint index = ``3 * main genotype + number of B copies``. Gamete index =
``2 * main haplotype + B indicator``. No background phasing is needed because
this hypothetical locus independently segregates from every observed locus.
The original early background code supplied the joint-state operations;
founder assignments and embryo parameterization are corrected here.

The background locus is dominant in the production models: ``bb = 1`` and
``Bb = BB = theta[6]``. Released founders are heterozygous ``Bb`` while
wild-type reference founders are ``bb``. The G0+Bdom variant additionally
multiplies released G0 gRNA carriers by ``theta[7]``.
"""
from __future__ import annotations

import math

import numpy as np
from numba import njit

from ..genetics.transmission import (
    NEG_INF,
    _draw_multinomial_core,
    _marker_conditioned_sample_core,
    random_round,
    ryr_log_likelihood,
    split_sexes,
)
from ..types import AnyArray, FloatArray, Int32Array, Int64Array, Kernel
from .full_pf import (
    G0_CONTROL_RELEASE_GENOTYPE,
    G0_DRIVE_RELEASE_GENOTYPE,
    G0_WILD_GENOTYPE,
    _logit,
)


@njit(cache=True)
def _main_genotype_lookup(pairs: AnyArray, haplotypes: int) -> Int64Array:
    """Build a symmetric lookup from unordered haplotype pairs to genotypes.

    Args:
        pairs: Array of haplotype-index pairs, one per diploid genotype.
        haplotypes: Number of distinct haplotypes.

    Returns:
        Integer matrix of shape ``(haplotypes, haplotypes)`` containing the
        diploid genotype index for every ordered haplotype pair.
    """
    # Allocate an ordered-pair lookup initialized to the first genotype.
    lookup = np.zeros((haplotypes, haplotypes), dtype=np.int64)
    # Fill both orientations for every unordered parental genotype.
    for genotype in range(len(pairs)):
        # Read the two haplotype indices that define this diploid genotype.
        first = pairs[genotype, 0]
        second = pairs[genotype, 1]
        # Store both ordered orientations so lookup ignores parent-of-origin.
        lookup[first, second] = genotype
        lookup[second, first] = genotype
    return lookup


@njit(cache=True)
def _joint_annotations(
    features: AnyArray, marker_category: AnyArray, ryr_counts: AnyArray
) -> tuple[AnyArray, AnyArray, AnyArray]:
    """Expand main-locus annotations over the three background genotypes.

    Args:
        features: Main-locus genotype feature matrix.
        marker_category: Main-locus fluorescence category per genotype.
        ryr_counts: Main-locus RYR allele counts per genotype.

    Returns:
        Tuple ``(joint_features, joint_marker, joint_ryr)`` expanded to all
        ``3 * main_genotypes`` joint genotype indices.
    """
    # Total joint genotypes combine each main genotype with bb, Bb or BB.
    joint_genotypes = len(features) * 3
    # Allocate expanded feature, marker and RYR annotation arrays.
    joint_features = np.empty((joint_genotypes, 3), dtype=np.int8)
    joint_marker = np.empty(joint_genotypes, dtype=np.int8)
    joint_ryr = np.empty((joint_genotypes, 3), dtype=np.int8)
    # Repeat each main-locus annotation over its three background classes.
    for main_genotype in range(len(features)):
        # Background copy number is encoded as the joint index modulo three.
        for background_genotype in range(3):
            # Canonical joint index is 3 * main genotype + B copies.
            joint = 3 * main_genotype + background_genotype
            # Main-locus features and RYR copies ignore the background state.
            joint_features[joint] = features[main_genotype]
            joint_marker[joint] = marker_category[main_genotype]
            joint_ryr[joint] = ryr_counts[main_genotype]
    return joint_features, joint_marker, joint_ryr


@njit(cache=True)
def _fitness_joint(
    theta: FloatArray,
    features: AnyArray,
    background_mode: int,
    generation: int = 2,
) -> FloatArray:
    """Compute joint main-locus and background fitness multipliers.

    Background modes encode the historical model variants: mode 1 uses
    per-copy background fitness, mode 2 applies a heterozygote term, and modes
    3 and 4 apply a dominant carrier fitness. Mode 4 additionally multiplies
    released G0 gRNA carriers by ``theta[7]``.

    Args:
        theta: Physical parameter vector.
        features: Main-locus genotype feature matrix.
        background_mode: Integer background model code.
        generation: Current generation index (1 means G0-to-G1 founders).

    Returns:
        Fitness multiplier for every joint genotype in canonical index order.
    """
    # Output multiplier for every joint genotype.
    result = np.empty(len(features) * 3)
    # Combine main-locus and background fitness multiplicatively.
    for main_genotype in range(len(features)):
        # Multiplicative fitness of Cas9, gRNA and RYR-I copies.
        main_value = (
            theta[0] ** features[main_genotype, 0]
            * theta[1] ** features[main_genotype, 1]
            * theta[2] ** features[main_genotype, 2]
        )
        # Apply the background allele effect for each copy count (0, 1, 2).
        for background_genotype in range(3):
            value = main_value
            # Mode 1: multiplicative per-copy background fitness.
            if background_mode == 1:
                value *= theta[6] ** background_genotype
            # Modes 2 and 3+: heterozygote or dominant carrier fitness.
            elif (
                background_mode == 2 and background_genotype == 1
            ) or (background_mode >= 3 and background_genotype > 0):
                value *= theta[6]
            # At G0, gRNA carriers are precisely the released founder class.
            # The multiplier is not transmitted to descendants.
            if (
                background_mode == 4
                and generation == 1
                and features[main_genotype, 1] > 0
            ):
                # Apply the transient shared G0 gRNA-carrier multiplier.
                value *= theta[7]
            # Store fitness under the canonical joint genotype index.
            result[3 * main_genotype + background_genotype] = value
    return result


@njit(cache=True)
def _add_joint_gametes(
    sex: int,
    main_genotype: int,
    background_genotype: int,
    count: int,
    gametes: AnyArray,
    main_active: AnyArray,
    female_inactive: FloatArray,
    female_active: FloatArray,
    male: FloatArray,
    sampled: Int32Array,
) -> None:
    """Draw main gametes and append independently segregating B alleles.

    Args:
        sex: Parent sex index.
        main_genotype: Main-locus diploid genotype index.
        background_genotype: Background copy count (0, 1 or 2).
        count: Number of selected parental contributions.
        gametes: Main-locus gamete probability table.
        main_active: Main-locus active-cut genotype mask.
        female_inactive: Female accumulator for inactive main genotypes.
        female_active: Female accumulator for active main genotypes.
        male: Male gamete accumulator.
        sampled: Reusable main-gamete count buffer.
    """
    # Nothing to add when no parent of this genotype was selected.
    if count <= 0:
        return
    # Draw main-locus gametes for all selected parents of this joint genotype.
    _draw_multinomial_core(count, gametes[sex, main_genotype], sampled)
    # Select the output gamete pool by sex and main-locus activity.
    target = male
    if sex == 0:
        # Route active female genotypes to the HDR-transformed pool.
        target = female_active if main_active[main_genotype] else female_inactive
    # Attach an independently segregating B allele to each main gamete.
    for haplotype in range(sampled.shape[0]):
        # Read the count for this main-locus haplotype.
        haplotype_count = sampled[haplotype]
        if haplotype_count <= 0:
            continue
        # Add the independently transmitted B-locus allele to each gamete.
        if background_genotype == 0:
            # bb parents transmit only the no-B gamete (even joint index).
            target[2 * haplotype] += haplotype_count
        elif background_genotype == 2:
            # BB parents transmit only the B-carrying gamete (odd joint index).
            target[2 * haplotype + 1] += haplotype_count
        else:
            # Bb parents transmit B with probability 1/2 to each gamete.
            b_count = np.random.binomial(haplotype_count, 0.5)
            # Add non-B copies to the even slot and B copies to the odd slot.
            target[2 * haplotype] += haplotype_count - b_count
            target[2 * haplotype + 1] += b_count


@njit(cache=True)
def _guided_joint_gametes(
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
    guide_strength: float,
    female_inactive: FloatArray,
    female_active: FloatArray,
    male: FloatArray,
    target: FloatArray,
    proposal: FloatArray,
    selected: Int32Array,
    sampled: Int32Array,
) -> tuple[bool, float]:
    """Sample joint-locus gametes from an observation-guided proposal.

    Args:
        state: Current joint state array.
        sex: Sex index being sampled.
        draws: Number of effective parental contributions.
        fitness: Joint genotype fitness multipliers.
        features: Main-locus feature matrix.
        gametes: Main-locus gamete probability table.
        active: Main-locus active-cut genotype mask.
        marker_success: Observed marker-positive counts.
        marker_total: Marker-scored totals.
        observed_ryr: Observed RYR allele counts.
        guide_strength: Observation-guidance strength.
        female_inactive: Female gamete accumulator for inactive genotypes.
        female_active: Female gamete accumulator for active genotypes.
        male: Male gamete accumulator.
        target: Reusable target-weight buffer.
        proposal: Reusable tilted-proposal buffer.
        selected: Reusable selected-joint-genotype count buffer.
        sampled: Reusable main-gamete count buffer.

    Returns:
        Tuple ``(ok, correction)`` with the importance log correction.
    """
    # Number of joint diploid genotypes and target/proposal mass vectors.
    joint_genotypes = state.shape[1]
    # Target and proposal buffers are fully overwritten during the two passes.
    total = 0.0
    c = 0.0
    d = 0.0
    i = 0.0
    # Build target weights and observed-feature moments in one pass.
    for joint_genotype in range(joint_genotypes):
        # Main-locus class is encoded by integer division by three.
        main_genotype = joint_genotype // 3
        # Target mass is abundance times joint fitness.
        value = state[sex, joint_genotype] * fitness[joint_genotype]
        target[joint_genotype] = value
        total += value
        # Cas9-positive carrier mass depends only on the main locus.
        if features[main_genotype, 0] > 0:
            c += value
        # gRNA-positive carrier mass depends only on the main locus.
        if features[main_genotype, 1] > 0:
            d += value
        # RYR-I allele-copy mass, two copies per diploid adult.
        i += value * features[main_genotype, 2] / 2.0
    # No weighted parent yields no tilt direction.
    if total <= 0.0:
        return False, NEG_INF
    # Observed target carrier probabilities from success/total ratios.
    target_d = marker_success[0] / max(1, marker_total[0])
    target_c = marker_success[1] / max(1, marker_total[1])
    # Damped log-odds discrepancies drive Cas9 and gRNA tilt strengths.
    lc = guide_strength * (_logit(target_c) - _logit(c / total))
    ld = guide_strength * (_logit(target_d) - _logit(d / total))
    # Leave RYR tilt inactive when the generation was not sequenced.
    li = 0.0
    if observed_ryr[0] >= 0 and observed_ryr.sum() > 0:
        # Target RYR-I frequency from observed allele counts.
        target_i = observed_ryr[1] / observed_ryr.sum()
        # Damped log-odds discrepancy for the RYR-I allele frequency.
        li = guide_strength * (_logit(target_i) - _logit(i / total))
    # Clip tilt coefficients to a numerically safe range.
    lc = min(1.5, max(-1.5, lc))
    ld = min(1.5, max(-1.5, ld))
    li = min(1.5, max(-1.5, li))
    # Tilt the stored target weights into proposal weights in a second pass.
    proposal_total = 0.0
    for joint_genotype in range(joint_genotypes):
        # Main-locus class is encoded by integer division by three.
        main_genotype = joint_genotype // 3
        # Read the target weight stored during the moment pass.
        value = target[joint_genotype]
        if value > 0.0:
            # Exponential-family score for fluorescence and RYR features.
            score = (
                lc * (1.0 if features[main_genotype, 0] > 0 else 0.0)
                + ld * (1.0 if features[main_genotype, 1] > 0 else 0.0)
                + li * features[main_genotype, 2] / 2.0
            )
            # Tilt the target mass by exp(score).
            proposal[joint_genotype] = value * math.exp(score)
            proposal_total += proposal[joint_genotype]
        else:
            # Clear any stale value from a previous particle using this buffer.
            proposal[joint_genotype] = 0.0
    # Both distributions must carry positive mass.
    if total <= 0.0 or proposal_total <= 0.0:
        return False, NEG_INF
    # Normalize target and proposal before computing importance ratios.
    target /= total
    proposal /= proposal_total
    # Sample selected parental contribution counts from the proposal.
    _draw_multinomial_core(draws, proposal, selected)
    # Accumulate exact target/proposal log correction and generate gametes.
    correction = 0.0
    for joint_genotype in range(joint_genotypes):
        count = selected[joint_genotype]
        if count <= 0:
            continue
        # Exact importance correction for this genotype's selected count.
        correction += count * (
            math.log(target[joint_genotype])
            - math.log(proposal[joint_genotype])
        )
        # Add main gametes and independent B-locus alleles to the gamete pools.
        _add_joint_gametes(
            sex,
            joint_genotype // 3,
            joint_genotype % 3,
            count,
            gametes,
            active,
            female_inactive,
            female_active,
            male,
            sampled,
        )
    return True, correction


@njit(cache=True)
def _transform_joint_haplotypes(
    counts: FloatArray,
    embryo_grna: float,
    embryo_ryr: float,
    targets: AnyArray,
    wt_flags: AnyArray,
) -> FloatArray:
    """Apply embryo conversion to joint haplotypes while preserving B labels.

    Args:
        counts: Joint haplotype count vector.
        embryo_grna: Embryo gRNA conversion probability.
        embryo_ryr: Embryo RYR conversion probability.
        targets: Main-locus embryo conversion target lookup.
        wt_flags: Wild-type masks for the main-locus haplotypes.

    Returns:
        Transformed joint haplotype count vector.
    """
    # Initialize the converted joint-haplotype accumulator.
    result = np.zeros(len(counts))
    # Transform each joint haplotype independently.
    for joint_haplotype in range(len(counts)):
        # Absent haplotypes contribute no mass.
        count = counts[joint_haplotype]
        if count == 0.0:
            continue
        # Split the joint index into main haplotype and B allele indicator.
        main_haplotype = joint_haplotype // 2
        background_allele = joint_haplotype % 2
        # Conversion probabilities are zero unless the main allele is WT.
        pg = embryo_grna if wt_flags[main_haplotype, 0] else 0.0
        py = embryo_ryr if wt_flags[main_haplotype, 1] else 0.0
        # Independent embryo conversion produces four joint outcomes.
        probabilities = (
            (1.0 - pg) * (1.0 - py),
            (1.0 - pg) * py,
            pg * (1.0 - py),
            pg * py,
        )
        # Preserve the B-locus allele while redirecting the main haplotype.
        for outcome in range(4):
            transformed = targets[main_haplotype, outcome]
            result[2 * transformed + background_allele] += (
                count * probabilities[outcome]
            )
    return result


@njit(cache=True)
def _joint_fusion_targets(main_lookup: AnyArray, viable: AnyArray) -> Int32Array:
    """Map each ordered pair of joint gametes to one offspring slot or -1.

    This is the compact one-hot fusion table for the unlinked background
    locus. It is built once per panel instead of recomputing genotype indices
    and viability for every particle.

    Args:
        main_lookup: Main-locus ordered haplotype-pair to genotype lookup.
        viable: Viability mask for main-locus genotypes.

    Returns:
        Flat integer target array of length ``haplotypes ** 2`` with ``-1``
        marking lethal combinations.
    """
    # Count main and joint haplotypes; the background adds a factor of two.
    main_haplotypes = main_lookup.shape[0]
    haplotypes = 2 * main_haplotypes
    # Initialize every ordered zygote pair as lethal (-1).
    targets = np.full(haplotypes * haplotypes, -1, dtype=np.int32)
    # Fill each ordered maternal/paternal gamete pair.
    for maternal in range(haplotypes):
        for paternal in range(haplotypes):
            # Ignore B labels to recover the main-locus diploid genotype.
            main_genotype = main_lookup[maternal // 2, paternal // 2]
            # Viable pairs map to main genotype times three plus B copy count.
            if viable[main_genotype] != 0:
                targets[maternal * haplotypes + paternal] = (
                    3 * main_genotype + maternal % 2 + paternal % 2
                )
    return targets


@njit(cache=True)
def _joint_offspring_probability(
    female_inactive: FloatArray,
    female_active: FloatArray,
    male: FloatArray,
    embryo_grna: float,
    embryo_ryr: float,
    targets: AnyArray,
    wt_flags: AnyArray,
    fusion_targets: Int32Array,
    viable: AnyArray,
) -> FloatArray:
    """Compute the normalized joint-locus offspring genotype distribution.

    Args:
        female_inactive: Female joint gamete counts from inactive mothers.
        female_active: Female joint gamete counts from active mothers.
        male: Male joint gamete counts.
        embryo_grna: Embryo gRNA conversion probability.
        embryo_ryr: Embryo RYR conversion probability.
        targets: Main-locus embryo conversion target lookup.
        wt_flags: Wild-type masks for the main-locus haplotypes.
        fusion_targets: One-hot joint zygote-fusion target table.
        viable: Main-locus viability mask.

    Returns:
        Probability vector over all joint genotypes, summing to one when
        viable offspring exist.
    """
    # Output has three background classes per main-locus genotype.
    probability = np.zeros(len(viable) * 3)
    # Total female and male gamete masses decide whether mating is possible.
    female_total = female_inactive.sum() + female_active.sum()
    male_total = male.sum()
    if female_total <= 0.0 or male_total <= 0.0:
        return probability
    # Inactive-mother gametes bypass embryo conversion.
    inactive = female_inactive / female_total
    # Normalize active-mother gametes and apply embryo conversion.
    active_transformed = _transform_joint_haplotypes(
        female_active / female_total,
        embryo_grna,
        embryo_ryr,
        targets,
        wt_flags,
    )
    # Normalize paternal gametes and apply the same embryo conversion.
    paternal = male / male_total
    paternal_transformed = _transform_joint_haplotypes(
        paternal, embryo_grna, embryo_ryr, targets, wt_flags
    )
    # Sweep over all ordered maternal/paternal joint-haplotype pairs.
    haplotypes = len(inactive)
    for maternal in range(haplotypes):
        # Cache maternal weights and starting row of the fusion table.
        inactive_mother = inactive[maternal]
        active_mother = active_transformed[maternal]
        row = maternal * haplotypes
        for paternal_allele in range(haplotypes):
            # Look up the one-hot target index or -1 for lethal pairs.
            offspring = fusion_targets[row + paternal_allele]
            if offspring < 0:
                continue
            # Sum inactive-mother and embryo-edited-mother contributions.
            probability[offspring] += (
                inactive_mother * paternal[paternal_allele]
                + active_mother * paternal_transformed[paternal_allele]
            )
    # Normalize over viable joint genotypes.
    total = probability.sum()
    if total > 0.0:
        probability /= total
    return probability


@njit(cache=True)
def _initial_joint_state(
    panel: int, main_genotypes: int, background_mode: int
) -> Int32Array:
    """Return the deterministic G0 joint genotype count state for one panel.

    Both drive and control founders are F1 B/b; reference flies are b/b.
    Each released founder therefore has one background B copy, encoded as
    background class 1 in the joint genotype index.

    Args:
        panel: Cage/panel index; panels below three are drive cages.
        main_genotypes: Number of main-locus diploid genotypes.
        background_mode: Integer background model code.

    Returns:
        Integer joint state array with shape ``(2, main_genotypes * 3)``.
    """
    # Allocate a two-sex state vector over all joint genotypes.
    state = np.zeros((2, main_genotypes * 3), dtype=np.int32)
    # Choose the released main-locus founder class by cage type.
    released = (
        G0_DRIVE_RELEASE_GENOTYPE if panel < 3 else G0_CONTROL_RELEASE_GENOTYPE
    )
    # Both sexes share the same deterministic founder composition.
    for sex in range(2):
        # 45 wild-type founders are background bb (copy count zero).
        state[sex, 3 * G0_WILD_GENOTYPE] = 45
        # 15 released founders are background Bb (copy count one).
        state[sex, 3 * released + 1] = 15
    return state


@njit(cache=True)
def _propagate_joint(
    state: AnyArray,
    theta: FloatArray,
    fitness: FloatArray,
    background_mode: int,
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
    """Propagate one particle through one generation of the background filter.

    The joint kernel couples the main-locus gamete table with independent
    segregation of the unlinked background allele. The returned log weight
    contains the proposal correction, exact fluorescence likelihood and
    hypergeometric RYR sequencing likelihood.

    Args:
        state: Parent joint particle state.
        theta: Physical parameter vector.
        fitness: Precomputed generation-specific joint genotype fitness array.
        background_mode: Integer background model code.
        generation: Target generation index.
        population_size: Observed adult cohort size.
        marker_success: Observed marker-positive counts for this panel/row.
        marker_total: Marker-scored totals for this panel/row.
        observed_ryr: Observed RYR allele counts for this panel/row.
        kernel: Precomputed transition kernel tuple.
        joint_marker: Four-category fluorescence class per joint genotype.
        joint_ryr: RYR allele counts per joint genotype.
        fusion_targets: One-hot zygote-fusion target table.
        log_factorial: Precomputed log-factorial lookup table.
        guide_strength: Observation-guidance strength.
        female_inactive: Reusable female-inactive joint gamete accumulator.
        female_active: Reusable female-active joint gamete accumulator.
        male: Reusable male joint gamete accumulator.
        marker_log_weights: Reusable marker log-weight buffer.
        marker_d_values: Reusable marker true-D count buffer.
        marker_k_values: Reusable marker intersection buffer.
        marker_result: Reusable marker genotype count output buffer.
        marker_probabilities: Reusable within-category probability buffer.
        marker_category_probability: Reusable four-category mass buffer.
        marker_sampled_counts: Reusable temporary marker sample buffer.
        guided_target: Reusable target-weight buffer for gamete guidance.
        guided_proposal: Reusable proposal-weight buffer for gamete guidance.
        guided_selected: Reusable selected-joint-genotype count buffer.
        guided_sampled: Reusable main-gamete count buffer.

    Returns:
        Tuple ``(proposed_state, incremental_log_weight)``.
    """
    # Unpack kernel arrays; some main-locus tables are only used by forecast code.
    (
        gametes,
        features,
        active,
        _pairs,
        viable,
        _marker_category,
        _ryr_counts,
        embryo_targets,
        wt_flags,
        _initial,
    ) = kernel
    # Joint gamete table doubles the main haplotype count with B/no-B copies.
    joint_haplotypes = gametes.shape[2] * 2
    # Reset reusable gamete pools for this particle.
    for index in range(joint_haplotypes):
        female_inactive[index] = 0.0
        female_active[index] = 0.0
        male[index] = 0.0
    # Accumulate importance log corrections over both sexes.
    correction = 0.0
    # Sample female and male parental contributions.
    for sex in range(2):
        # Adult count of this sex in the parent particle.
        current = state[sex].sum()
        # Extinction of either sex absorbs the particle.
        if current <= 0:
            return np.zeros_like(state), NEG_INF
        # Number of effective parental draws equals rho times adult count.
        draws = random_round(theta[3] * current)
        # Sample guided joint gametes and accumulate importance correction.
        ok, value = _guided_joint_gametes(
            state,
            sex,
            draws,
            fitness,
            features,
            gametes,
            active,
            marker_success,
            marker_total,
            observed_ryr,
            guide_strength,
            female_inactive,
            female_active,
            male,
            guided_target,
            guided_proposal,
            guided_selected,
            guided_sampled,
        )
        # Proposal failure gives zero likelihood for this particle.
        if not ok:
            return np.zeros_like(state), NEG_INF
        # Add this sex's importance correction to the total.
        correction += value
    # Extract embryo resistance probabilities.
    embryo_g = theta[4]
    embryo_y = theta[5]
    # Combine joint gametes into normalized viable offspring probabilities.
    probability = _joint_offspring_probability(
        female_inactive,
        female_active,
        male,
        embryo_g,
        embryo_y,
        embryo_targets,
        wt_flags,
        fusion_targets,
        viable,
    )
    # Sample marker-conditioned pooled offspring and fluorescence likelihood.
    pooled, marker_value = _marker_conditioned_sample_core(
        probability,
        population_size,
        marker_success[0],
        marker_total[0],
        marker_success[1],
        marker_total[1],
        joint_marker,
        log_factorial,
        marker_log_weights,
        marker_d_values,
        marker_k_values,
        marker_result,
        marker_probabilities,
        marker_category_probability,
        marker_sampled_counts,
    )
    # Zero fluorescence likelihood absorbs the particle.
    if marker_value < NEG_INF / 2:
        return np.zeros_like(state), NEG_INF
    # Split pooled joint offspring into females and males.
    proposed = split_sexes(pooled)
    # Total increment is proposal correction plus fluorescence and RYR terms.
    value = correction + marker_value + ryr_log_likelihood(
        proposed, observed_ryr, joint_ryr, log_factorial
    )
    return proposed, value
