"""Biological transition and observation primitives.

The state is an integer array with shape ``(sex, diploid_genotype)``. The
transition first samples effective parental contributions with replacement,
then samples gametes, applies germline/embryo conversion and RYR-R/R lethality,
and finally creates the observed number of offspring. Fluorescence is used in
an exact conditional proposal; RYR sequencing remains in the particle weight.

This module contains no parameter inference. Keeping the biological process
separate makes it possible to see which randomness belongs to the model and
which randomness is only a Monte Carlo proposal. All helpers are compiled with
Numba and intentionally use ``NEG_INF`` as a finite sentinel instead of IEEE
negative infinity so that log-weight algebra stays branch-predictable.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from numba import njit

from ..types import AnyArray, BoolArray, FloatArray, Int32Array, Int64Array, Kernel, ObservationData

# A finite sentinel below any realistic log density, used inside compiled code.
NEG_INF = -1.0e300


def load_kernel(path: Path) -> Kernel:
    """Load the arrays of a precomputed transition kernel.

    Args:
        path: Path to ``transition_kernel.npz``.

    Returns:
        Tuple containing gametes, features, active, pairs, viable,
        marker_category, ryr_counts, embryo_targets, wt_flags, and initial in
        the canonical kernel order.
    """
    # Load once; every member is copied into a contiguous array for Numba.
    saved = np.load(path)
    # Keep this order fixed because kernels unpack the tuple positionally.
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
    # Contiguous arrays avoid runtime copies during repeated particle updates.
    return tuple(np.ascontiguousarray(saved[name]) for name in names)


def load_data(path: Path) -> ObservationData:
    """Load observation arrays in canonical order.

    Args:
        path: Path to ``observations.npz``.

    Returns:
        Tuple ``(marker_success, marker_total, cohort_size, ryr_counts)``.
    """
    # Keep observation arrays in the fixed order consumed by the PF kernels.
    saved = np.load(path)
    # Materialize each array contiguously for compiled code.
    return (
        np.ascontiguousarray(saved["marker_success"]),
        np.ascontiguousarray(saved["marker_total"]),
        np.ascontiguousarray(saved["cohort_size"]),
        np.ascontiguousarray(saved["ryr_counts"]),
    )


@njit(cache=True)
def log_comb(n: int, k: int, log_factorial: FloatArray) -> float:
    """Return the logarithm of a binomial coefficient.

    Args:
        n: Total number of items.
        k: Number of selected items.
        log_factorial: Precomputed array of log factorials.

    Returns:
        ``log C(n, k)`` or ``NEG_INF`` when ``k`` is outside ``[0, n]``.
    """
    # An out-of-range binomial coefficient contributes zero probability mass.
    if k < 0 or k > n:
        return NEG_INF
    # Use precomputed log factorials to avoid overflow in large cohorts.
    return log_factorial[n] - log_factorial[k] - log_factorial[n - k]


@njit(cache=True)
def random_round(value: float) -> int:
    """Stochastically round a nonnegative value to an integer.

    Args:
        value: Expected count.

    Returns:
        Floor or ceiling of ``value`` rounded probabilistically, with a
        minimum of one.
    """
    # Extract the integer floor and the fractional remainder.
    lower = math.floor(value)
    # Round up with probability equal to the fractional remainder.
    if np.random.random() < value - lower:
        lower += 1
    # Effective parental draws always include at least one contribution.
    return max(1, lower)


@njit(cache=True)
def _draw_multinomial_core(
    draws: int, probabilities: FloatArray, result: Int32Array
) -> None:
    """Draw multinomial counts into a caller-provided reusable buffer.

    Args:
        draws: Number of categorical draws.
        probabilities: Nonnegative category weights; need not be normalized.
        result: Output buffer with length ``len(probabilities)``. It is cleared
            before sampling.
    """
    # Clear the integer count accumulator before any early return.
    for index in range(len(result)):
        result[index] = 0
    # Recompute the total mass and clip negative numerical noise to zero.
    total = 0.0
    for index in range(len(probabilities)):
        total += max(0.0, probabilities[index])
    # Zero draw count or zero total mass has an all-zero outcome.
    if total <= 0.0 or draws <= 0:
        return

    # Sequential binomials avoid one categorical draw per contribution when
    # the with-replacement draw ratio is large. Explicit clipping also avoids
    # the rounding failure seen in Numba's multinomial implementation.
    if draws >= 64:
        # Track unallocated draws and still-available probability mass.
        remaining_draws = draws
        remaining_probability = total
        # Locate the last positive category for deterministic remainder disposal.
        last_positive = -1
        for index in range(len(probabilities)):
            if probabilities[index] > 0.0:
                last_positive = index
        # Draw each category conditionally as a binomial count.
        for index in range(len(probabilities)):
            # Clamp small negative values and skip empty categories.
            value = max(0.0, probabilities[index])
            if value <= 0.0 or remaining_draws <= 0:
                continue
            # The final category absorbs all remaining draws to preserve the sum.
            if index == last_positive or remaining_probability <= value:
                sampled = remaining_draws
            else:
                # Conditional Bernoulli probability among remaining categories.
                conditional = value / remaining_probability
                # Protect binomial from tiny out-of-range roundoff.
                conditional = min(1.0, max(0.0, conditional))
                # Allocate this category's count in one binomial draw.
                sampled = np.random.binomial(remaining_draws, conditional)
            # Record the count and remove it from the remaining budget.
            result[index] = sampled
            remaining_draws -= sampled
            remaining_probability = max(0.0, remaining_probability - value)
        # Any rounding residue is assigned to the last positive category.
        if remaining_draws > 0 and last_positive >= 0:
            result[last_positive] += remaining_draws
        return

    # For small counts, inverse-CDF sampling is cheaper and avoids extra
    # binomial calls in the per-particle inner loop.
    # Build the cumulative distribution after clipping negative values.
    cumulative = np.empty(len(probabilities), dtype=np.float64)
    total = 0.0
    for index in range(len(probabilities)):
        total += max(0.0, probabilities[index])
        cumulative[index] = total
    # Degenerate distributions have no categorical mass to sample.
    if total <= 0.0:
        return
    # Normalize the CDF and force its right endpoint to one.
    cumulative /= total
    cumulative[-1] = 1.0
    # Draw one uniform variate and invert the CDF for each contribution.
    for _ in range(draws):
        value = np.random.random()
        # Binary search for the first CDF entry at least as large as the draw.
        lower = 0
        upper = len(cumulative) - 1
        while lower < upper:
            middle = (lower + upper) // 2
            if value <= cumulative[middle]:
                upper = middle
            else:
                lower = middle + 1
        # Increment the selected genotype category.
        result[lower] += 1


@njit(cache=True)
def draw_multinomial(draws: int, probabilities: FloatArray) -> Int32Array:
    """Draw a multinomial count vector with a fast large-count path.

    Args:
        draws: Number of categorical draws.
        probabilities: Nonnegative category weights; need not be normalized.

    Returns:
        Integer count vector with the same length as ``probabilities``.
    """
    # Allocate an output vector and delegate to the reusable-buffer core.
    result = np.empty(len(probabilities), dtype=np.int32)
    _draw_multinomial_core(draws, probabilities, result)
    return result


@njit(cache=True)
def sample_contribution_gametes(
    state_by_sex: AnyArray,
    sex: int,
    draw_count: int,
    fitness: FloatArray,
    gametes: AnyArray,
    active: BoolArray,
    female_inactive: FloatArray,
    female_active: FloatArray,
    male: FloatArray,
) -> bool:
    """Sample parental contributions and accumulate their gametes.

    Args:
        state_by_sex: Current state array with shape ``(sex, genotype)``.
        sex: Sex index to sample (0 female, 1 male).
        draw_count: Number of effective parental contributions to draw.
        fitness: Fitness multiplier for each genotype.
        gametes: Precomputed sex/genotype gamete probability table.
        active: Boolean mask of genotypes capable of a germline cut.
        female_inactive: Female gamete vector receiving inactive genotypes.
        female_active: Female gamete vector receiving active genotypes.
        male: Male gamete vector.

    Returns:
        ``True`` if at least one weighted parent is available, else ``False``.
    """
    # Number of diploid genotypes represented in the state vector.
    n_genotypes = state_by_sex.shape[1]
    # Build the fitness-weighted parental selection distribution.
    probabilities = np.zeros(n_genotypes, dtype=np.float64)
    total = 0.0
    for genotype in range(n_genotypes):
        # Expected contribution of this genotype is abundance times fitness.
        value = state_by_sex[sex, genotype] * fitness[genotype]
        probabilities[genotype] = value
        total += value
    # No weighted parent of this sex means the particle is absorbed.
    if total <= 0.0:
        return False
    # Normalize parental selection probabilities.
    probabilities /= total
    # Sample how many effective contributions come from each genotype.
    selected = draw_multinomial(draw_count, probabilities)
    # Convert selected parent counts into gamete counts.
    for genotype in range(n_genotypes):
        count = selected[genotype]
        if count == 0:
            continue
        # Sample each selected parent's gamete row independently.
        sampled = draw_multinomial(count, gametes[sex, genotype])
        # Route gametes into the maternal proposal state or male pool.
        if sex == 0:
            # Active mothers are transformed later by female HDR rules.
            if active[genotype]:
                female_active += sampled
            # Inactive mothers pass gametes through unchanged.
            else:
                female_inactive += sampled
        else:
            # Male gametes do not undergo germline recombination or HDR here.
            male += sampled
    return True


@njit(cache=True)
def transform_haplotypes(
    counts: FloatArray,
    embryo_grna: float,
    embryo_ryr: float,
    targets: AnyArray,
    wt_flags: AnyArray,
) -> FloatArray:
    """Apply independent embryo gRNA and RYR conversion to haplotype counts.

    Args:
        counts: Haplotype count vector.
        embryo_grna: Probability of converting wild-type gRNA to resistance.
        embryo_ryr: Probability of converting wild-type RYR to resistance.
        targets: Target haplotype index for each source/outcome combination.
        wt_flags: Two-column mask indicating wild-type gRNA and RYR status.

    Returns:
        Transformed haplotype count vector.
    """
    # Initialize the converted haplotype accumulator.
    result = np.zeros(len(counts), dtype=np.float64)
    # Transform each source haplotype independently.
    for haplotype in range(len(counts)):
        # Skip absent haplotypes to avoid zero-weight work.
        if counts[haplotype] == 0.0:
            continue
        # Conversion rates apply only to wild-type alleles at each locus.
        pg = embryo_grna if wt_flags[haplotype, 0] else 0.0
        py = embryo_ryr if wt_flags[haplotype, 1] else 0.0
        # Independent Bernoulli conversion gives four joint outcomes.
        probabilities = (
            # Neither locus converts.
            (1.0 - pg) * (1.0 - py),
            # RYR converts while gRNA remains unchanged.
            (1.0 - pg) * py,
            # gRNA converts while RYR remains unchanged.
            pg * (1.0 - py),
            # Both loci convert.
            pg * py,
        )
        # Route each converted count to its target haplotype.
        for outcome in range(4):
            # Add the source count multiplied by the outcome probability.
            result[targets[haplotype, outcome]] += (
                counts[haplotype] * probabilities[outcome]
            )
    return result


@njit(cache=True)
def offspring_probability(
    female_inactive: FloatArray,
    female_active: FloatArray,
    male: FloatArray,
    embryo_grna: float,
    embryo_ryr: float,
    targets: AnyArray,
    wt_flags: AnyArray,
    pairs: AnyArray,
    viable: AnyArray,
) -> FloatArray:
    """Compute the normalized diploid offspring genotype distribution.

    Female gametes from cut-active and cut-inactive mothers are kept separate
    until embryo editing is applied. Paternal gametes are also transformed,
    then both ordered haplotype pairings contribute to each unordered diploid
    genotype before viability filtering and normalization.

    Args:
        female_inactive: Female gamete counts from inactive mothers.
        female_active: Female gamete counts from cut-active mothers.
        male: Male gamete counts.
        embryo_grna: Embryo gRNA conversion probability.
        embryo_ryr: Embryo RYR conversion probability.
        targets: Embryo conversion target lookup.
        wt_flags: Wild-type masks for embryo conversion.
        pairs: Unordered haplotype pair defining each diploid genotype.
        viable: Viability mask for each diploid genotype.

    Returns:
        Vector of genotype probabilities summing to one, or all zeros when no
        reproductive parents exist.
    """
    # Total maternal and paternal gamete masses determine whether mating is possible.
    female_total = female_inactive.sum() + female_active.sum()
    male_total = male.sum()
    # Preallocate the output over all unordered diploid genotype pairs.
    probability = np.zeros(len(pairs), dtype=np.float64)
    # Missing either sex makes every offspring genotype impossible.
    if female_total <= 0.0 or male_total <= 0.0:
        return probability

    # Normalize inactive female gametes; they bypass embryo editing.
    inactive = female_inactive / female_total
    # Normalize active female gametes and apply gRNA/RYR embryo conversion.
    active_transformed = transform_haplotypes(
        female_active / female_total, embryo_grna, embryo_ryr, targets, wt_flags
    )
    # Normalize paternal gametes before embryo conversion.
    paternal = male / male_total
    # Apply the same embryo-editing process to paternal haplotypes.
    paternal_transformed = transform_haplotypes(
        paternal, embryo_grna, embryo_ryr, targets, wt_flags
    )
    # Combine gamete distributions for each possible diploid genotype.
    for genotype in range(len(pairs)):
        # Retrieve the two haplotypes defining this unordered genotype row.
        maternal = pairs[genotype, 0]
        paternal_haplotype = pairs[genotype, 1]
        # Sum inactive-mother and embryo-edited-mother contributions.
        value = (
            inactive[maternal] * paternal[paternal_haplotype]
            + active_transformed[maternal]
            * paternal_transformed[paternal_haplotype]
        )
        # Heterozygotes also receive the reciprocal maternal/paternal ordering.
        if maternal != paternal_haplotype:
            # Include the reciprocal heterozygote ordering exactly once.
            value += (
                inactive[paternal_haplotype] * paternal[maternal]
                + active_transformed[paternal_haplotype]
                * paternal_transformed[maternal]
            )
        # Apply genotype viability (RYR-R/R lethality is encoded here).
        probability[genotype] = value * viable[genotype]
    # Normalize over viable offspring genotypes.
    total = probability.sum()
    if total > 0.0:
        probability /= total
    return probability


@njit(cache=True)
def _marker_conditioned_sample_core(
    genotype_probability: FloatArray,
    population_size: int,
    d_success: int,
    d_total: int,
    c_success: int,
    c_total: int,
    marker_category: AnyArray,
    log_factorial: FloatArray,
    log_weights: FloatArray,
    d_values: Int32Array,
    k_values: Int32Array,
    result: Int32Array,
    probabilities: FloatArray,
    category_probability: FloatArray,
    sampled_counts: Int32Array,
) -> tuple[Int32Array, float]:
    """Exact marker conditional sampler using caller-provided scratch buffers.

    Both markers refer to the same cohort. Cas9 is fully scored. The two
    exceptional rows have only a few missing D calls, which are integrated out.
    All temporary buffers are supplied by the caller so the particle filter can
    reuse them across particles within a worker block.

    Args:
        genotype_probability: Pooled genotype probability vector.
        population_size: Total scored adults in the cohort.
        d_success: Observed gRNA-positive count.
        d_total: Number of individuals scored for gRNA.
        c_success: Observed Cas9-positive count.
        c_total: Number of individuals scored for Cas9.
        marker_category: Four-category fluorescence class per genotype.
        log_factorial: Precomputed array of log factorials.
        log_weights: Reusable buffer for latent-cell log weights.
        d_values: Reusable buffer for latent true D-positive counts.
        k_values: Reusable buffer for C/D intersection counts.
        result: Reusable output buffer for pooled genotype counts.
        probabilities: Reusable within-category probability buffer.
        category_probability: Reusable four-element category mass buffer.
        sampled_counts: Reusable temporary multinomial count buffer.

    Returns:
        Tuple ``(counts, log_normalizer)`` where ``counts`` is a pooled
        genotype count vector and ``log_normalizer`` is the exact marker
        likelihood. Returns zero counts and ``NEG_INF`` when markers are
        incompatible with the population size or genotype model.
    """
    # Clear the caller-provided result buffer before any early return.
    for genotype in range(len(genotype_probability)):
        result[genotype] = 0
    # Reset the four fluorescence category masses in the scratch buffer.
    for category in range(4):
        category_probability[category] = 0.0
    # Cas9 must be scored for every individual in the cohort.
    if c_total != population_size:
        return result, NEG_INF
    # Number of adults with a missing gRNA score.
    missing_d = population_size - d_total
    # A negative missing count means the gRNA denominator is inconsistent.
    if missing_d < 0:
        return result, NEG_INF

    # Aggregate genotype probabilities into the four fluorescence categories.
    for genotype in range(len(genotype_probability)):
        # Accumulate each genotype into its marker category.
        category_probability[marker_category[genotype]] += genotype_probability[
            genotype
        ]

    # Enumerate the possible true D-positive totals and their overlap with Cas9.
    # Track how many valid (d_count, intersection) table entries were filled.
    used = 0
    # Running maximum for later log-sum-exp stabilization.
    peak = NEG_INF
    # The true D-positive count ranges from observed successes to successes
    # plus all missing D calls.
    for d_count in range(d_success, d_success + missing_d + 1):
        # Log hypergeometric probability of the observed partial D score.
        observation_log_probability = 0.0
        if missing_d > 0:
            # Hypergeometric probability of the partially missing gRNA score.
            observation_log_probability = (
                # Choose observed D-positive individuals from the true D group.
                log_comb(d_count, d_success, log_factorial)
                # Choose observed D-negative individuals from the true D-negative group.
                + log_comb(
                    population_size - d_count,
                    d_total - d_success,
                    log_factorial,
                )
                # Normalize by all ways to choose the scored D subsample.
                - log_comb(population_size, d_total, log_factorial)
            )
        # Intersection bounds keep every fluorescence category nonnegative.
        lower = max(0, d_count + c_success - population_size)
        upper = min(d_count, c_success)
        # Enumerate the number of adults positive for both C and D.
        for intersection in range(lower, upper + 1):
            # Compute the four category sizes as scalars to avoid allocation.
            # Category 0: negative for both fluorescence markers.
            count0 = population_size - d_count - c_success + intersection
            # Category 1: Cas9-positive but gRNA-negative.
            count1 = c_success - intersection
            # Category 2: gRNA-positive but Cas9-negative.
            count2 = d_count - intersection
            # Category 3: positive for both markers.
            count3 = intersection
            # Multinomial log likelihood starts with the total count term.
            log_probability = (
                log_factorial[population_size] + observation_log_probability
            )
            # Invalidate the term if any occupied category has zero probability.
            valid = True
            # Add the multinomial likelihood for each fluorescence category.
            for category in range(4):
                # Select the scalar category count without allocating an array.
                count = (
                    count0
                    if category == 0
                    else (
                        count1
                        if category == 1
                        else (count2 if category == 2 else count3)
                    )
                )
                # Divide by the category factorial to complete the multinomial.
                log_probability -= log_factorial[count]
                if count > 0:
                    if category_probability[category] <= 0.0:
                        valid = False
                        break
                    # Add count * log(category probability).
                    log_probability += count * math.log(
                        category_probability[category]
                    )
            # Store valid latent-table entries for posterior sampling.
            if valid:
                # Record the log weight and latent counts for this table cell.
                log_weights[used] = log_probability
                d_values[used] = d_count
                k_values[used] = intersection
                # Maintain the maximum log weight for numerical stability.
                if log_probability > peak:
                    peak = log_probability
                # Advance the compact table index.
                used += 1
    # If no latent table is compatible, the marker likelihood is zero.
    if used == 0 or peak < NEG_INF / 2:
        return result, NEG_INF

    # Compute the stable log-sum-exp normalizer over all valid table cells.
    total_scaled = 0.0
    for index in range(used):
        # Shift each log weight by the running maximum before exponentiation.
        total_scaled += math.exp(log_weights[index] - peak)
    # Log normalizer is the exact marker likelihood for this particle.
    log_normalizer = peak + math.log(total_scaled)
    # Sample a latent (d_count, intersection) cell proportionally to its weight.
    target = np.random.random() * total_scaled
    cumulative = 0.0
    # Default to the final cell if floating-point roundoff misses earlier cells.
    selected_index = used - 1
    for index in range(used):
        # Accumulate normalized weights in the same scaled units as target.
        cumulative += math.exp(log_weights[index] - peak)
        if target <= cumulative:
            selected_index = index
            break

    # Recover the selected latent totals and category counts as scalars.
    d_count = d_values[selected_index]
    intersection = k_values[selected_index]
    # Reconstruct the four fluorescence category sizes for the chosen cell.
    count0 = population_size - d_count - c_success + intersection
    count1 = c_success - intersection
    count2 = d_count - intersection
    count3 = intersection
    # Conditionally sample genotype counts within each fluorescence category.
    for category in range(4):
        # Select this category's count as a scalar.
        count = (
            count0
            if category == 0
            else (
                count1
                if category == 1
                else (count2 if category == 2 else count3)
            )
        )
        if count == 0:
            continue
        if category_probability[category] <= 0.0:
            return result, NEG_INF
        # Rewrite the reusable buffer in place: zero non-members, normalize members.
        for genotype in range(len(genotype_probability)):
            if marker_category[genotype] == category:
                probabilities[genotype] = (
                    genotype_probability[genotype]
                    / category_probability[category]
                )
            else:
                probabilities[genotype] = 0.0
        # Sample the category's genotype composition and add it to the cohort.
        _draw_multinomial_core(count, probabilities, sampled_counts)
        result += sampled_counts
    return result, log_normalizer


@njit(cache=True)
def marker_conditioned_sample(
    genotype_probability: FloatArray,
    population_size: int,
    d_success: int,
    d_total: int,
    c_success: int,
    c_total: int,
    marker_category: AnyArray,
    log_factorial: FloatArray,
) -> tuple[Int32Array, float]:
    """Return an exact-marker-conditioned pooled genotype count and log normalizer.

    The returned counts are sampled from the exact conditional distribution of
    pooled genotype counts given the fluorescence observations. Missing gRNA
    scores are integrated out by enumerating latent total gRNA-positive counts.

    Args:
        genotype_probability: Pooled genotype probability vector.
        population_size: Total scored adults in the cohort.
        d_success: Observed gRNA-positive count.
        d_total: Number of individuals scored for gRNA.
        c_success: Observed Cas9-positive count.
        c_total: Number of individuals scored for Cas9.
        marker_category: Four-category fluorescence class per genotype.
        log_factorial: Precomputed array of log factorials.

    Returns:
        Tuple ``(counts, log_normalizer)`` where ``counts`` is a pooled
        genotype count vector and ``log_normalizer`` is the exact marker
        likelihood. Returns zero counts and ``NEG_INF`` when markers are
        incompatible with the population size or genotype model.
    """
    # Bound the compact latent table by the largest possible intersection count.
    missing_d = population_size - d_total
    if missing_d < 0:
        missing_d = 0
    max_intersections = min(c_success, d_success + missing_d)
    if max_intersections < 0:
        max_intersections = 0
    capacity = (missing_d + 1) * (max_intersections + 1)
    # Allocate scratch buffers; the core initializes every entry before use.
    log_weights = np.empty(capacity, dtype=np.float64)
    d_values = np.empty(capacity, dtype=np.int32)
    k_values = np.empty(capacity, dtype=np.int32)
    result = np.empty(len(genotype_probability), dtype=np.int32)
    probabilities = np.empty(len(genotype_probability), dtype=np.float64)
    category_probability = np.empty(4, dtype=np.float64)
    sampled_counts = np.empty(len(genotype_probability), dtype=np.int32)
    return _marker_conditioned_sample_core(
        genotype_probability,
        population_size,
        d_success,
        d_total,
        c_success,
        c_total,
        marker_category,
        log_factorial,
        log_weights,
        d_values,
        k_values,
        result,
        probabilities,
        category_probability,
        sampled_counts,
    )


@njit(cache=True)
def split_sexes(pooled_counts: AnyArray) -> Int32Array:
    """Split pooled genotype counts into female and male offspring.

    Args:
        pooled_counts: Pooled diploid genotype count vector.

    Returns:
        Array with shape ``(2, genotypes)``.
    """
    # Two sex rows, one column per diploid genotype.
    result = np.zeros((2, len(pooled_counts)), dtype=np.int32)
    # Split each genotype by independent fair-coin sex assignment.
    for genotype in range(len(pooled_counts)):
        # Draw the number of females as Binomial(n, 0.5).
        female = np.random.binomial(pooled_counts[genotype], 0.5)
        # Store females and assign the remaining count to males.
        result[0, genotype] = female
        result[1, genotype] = pooled_counts[genotype] - female
    return result


@njit(cache=True)
def ryr_log_likelihood(
    state: AnyArray,
    observed: AnyArray,
    ryr_genotype_counts: AnyArray,
    log_factorial: FloatArray,
) -> float:
    """Compute the hypergeometric RYR sequencing log likelihood.

    The likelihood is multivariate hypergeometric: sequenced allele counts
    are drawn without replacement from the RYR allele copies carried by the
    proposed adult population. An unsequenced generation contributes zero
    log likelihood because sequencing is not conditioned on for that row.

    Args:
        state: Diploid state array with shape ``(sex, genotype)``.
        observed: Observed RYR allele counts ``[WT, I, R]``; negative marks an
            unsequenced generation.
        ryr_genotype_counts: RYR allele copy matrix per diploid genotype.
        log_factorial: Precomputed array of log factorials.

    Returns:
        Log likelihood of the observed allele sample, or ``NEG_INF`` if an
        observed allele count exceeds the population copy count.
    """
    # Negative observed count is the sentinel for an unsequenced generation.
    if observed[0] < 0:
        return 0.0
    # Accumulate the population's allele-copy counts across both sexes.
    population = np.zeros(3, dtype=np.int32)
    for sex in range(2):
        for genotype in range(state.shape[1]):
            # Read the number of adults of this sex/genotype class.
            count = state[sex, genotype]
            if count:
                # Add copies contributed by these adults for WT, I and R alleles.
                for allele in range(3):
                    population[allele] += (
                        count * ryr_genotype_counts[genotype, allele]
                    )
    # Total sampled copies and total available copies define the sampling frame.
    sample_total = observed.sum()
    population_total = population.sum()
    # Multivariate hypergeometric denominator: all ways to draw sample_total copies.
    value = -log_comb(population_total, sample_total, log_factorial)
    # Numerator: ways to draw each observed allele count from its population count.
    for allele in range(3):
        # Observing more copies than exist has zero probability.
        if observed[allele] > population[allele]:
            return NEG_INF
        # Add log C(population_count, observed_count) for this allele.
        value += log_comb(population[allele], observed[allele], log_factorial)
    return value


@njit(cache=True)
def systematic_indices(normalized_weights: FloatArray) -> Int64Array:
    """Draw systematic-resampling indices from normalized weights.

    Args:
        normalized_weights: Nonnegative weight vector summing to one.

    Returns:
        Integer index array with the same length as the weights.
    """
    # Number of particles and allocated ancestor-index output.
    n = len(normalized_weights)
    result = np.empty(n, dtype=np.int64)
    # Cumulative weights define the resampling intervals.
    cumulative = np.cumsum(normalized_weights)
    # Force the final endpoint to one to absorb floating-point roundoff.
    cumulative[-1] = 1.0
    # One uniform offset is shared by all equally spaced systematic points.
    offset = np.random.random() / n
    # Cursor walks monotonically through the cumulative distribution.
    index = 0
    # Draw n equally spaced quantile points around the shared offset.
    for draw in range(n):
        # Position of this systematic quantile in [0, 1).
        point = offset + draw / n
        # Advance until the cumulative weight covers the point.
        while point > cumulative[index]:
            index += 1
        # Record the selected ancestor index.
        result[draw] = index
    return result
