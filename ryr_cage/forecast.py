"""Unconditional cage replicates, including the unchanged observation process.

This module runs forward simulations without conditioning on observed data.
Each replicate starts from the deterministic G0 founder state, applies the
same fitness/germline/embryo rules as the particle filter, and then draws
fluorescence and sequencing observations from the same observation process.
"""
from __future__ import annotations

import numpy as np
from numba import njit

from .genetics.transmission import (
    draw_multinomial,
    random_round,
    split_sexes,
)
from .inference.background_pf import (
    _fitness_joint,
    _guided_joint_gametes,
    _initial_joint_state,
    _joint_fusion_targets,
    _joint_offspring_probability,
    _main_genotype_lookup,
)
from .types import AnyArray, FloatArray, Kernel, ObservationData


@njit(cache=True)
def record(
    state: AnyArray,
    features: AnyArray,
    ryr_counts: AnyArray,
    nd: int,
    ny: int,
) -> tuple[FloatArray, FloatArray]:
    """Convert one adult state into latent and noisy observable frequencies.

    Args:
        state: Joint genotype counts with shape ``(sex, joint_genotype)``.
        features: Main-locus feature matrix.
        ryr_counts: Main-locus RYR allele counts per genotype.
        nd: Number of adults scored for gRNA, or ``-1`` when unscored.
        ny: Number of sequenced RYR allele copies, or zero when unsequenced.

    Returns:
        Tuple ``(latent, observed)`` of seven-element frequency vectors:
        Cas9 carrier, gRNA carrier, RYR-I, RYR-R, B allele, Bb carrier and
        RYR-I-carrier summaries.
    """
    # Collapse sexes into a single joint-genotype count vector.
    pooled = state.sum(axis=0)
    # Total adults normalize every latent frequency.
    total = pooled.sum()
    # Accumulate the seven latent summaries before normalization.
    v = np.zeros(7)
    # Map each joint index back to its main-locus genotype and B-copy count.
    for j in range(len(pooled)):
        # Joint index layout is 3 * main genotype + B copy number.
        genotype = j // 3
        # Adult count for this joint genotype.
        count = pooled[j]
        # Cas9-positive carrier indicator.
        v[0] += count * (features[genotype, 0] > 0)
        # gRNA-positive carrier indicator.
        v[1] += count * (features[genotype, 1] > 0)
        # RYR-I allele frequency, two copies per diploid adult.
        v[2] += count * ryr_counts[genotype, 1] / 2
        # RYR-R allele frequency, two copies per diploid adult.
        v[3] += count * ryr_counts[genotype, 2] / 2
        # Background B allele frequency, one copy per B-carrying chromosome.
        v[4] += count * (j % 3) / 2
        # Heterozygous Bb carrier indicator (exactly one B copy).
        v[5] += count * (j % 3 == 1)
        # RYR-I carrier indicator (at least one I allele).
        v[6] += count * (ryr_counts[genotype, 1] > 0)
    # Convert accumulated counts to frequencies.
    latent = v / total
    # Start observation noise from the noiseless latent frequencies.
    observed = latent.copy()
    # Fluorescence C is the full parent cohort; missing D values are a
    # without-replacement subset of this same cohort.
    if nd >= 0 and nd < total:
        # Hypergeometric subsampling of the gRNA carrier count.
        observed[1] = (
            np.random.hypergeometric(int(v[1]), int(total - v[1]), nd) / nd
            if nd > 0
            else np.nan
        )
    if ny > 0:
        # Convert latent allele frequencies to diploid allele copy counts.
        nWT = round(2 * total - 2 * v[2] - 2 * v[3])
        nI = round(2 * v[2])
        nR = round(2 * v[3])
        # Draw the WT count from the sequenced allele-copy sample.
        yWT = np.random.hypergeometric(nWT, nI + nR, ny)
        # Remaining sequenced copies are split between I and R.
        remaining = ny - yWT
        # Draw I copies from the remaining non-WT copies.
        yI = (
            np.random.hypergeometric(nI, nR, remaining) if remaining > 0 else 0
        )
        # Store observed RYR-I and RYR-R frequencies.
        observed[2] = yI / ny
        observed[3] = (remaining - yI) / ny
    else:
        # Unsequenced generations carry NaN for RYR observations.
        observed[2] = np.nan
        observed[3] = np.nan
    return latent, observed


@njit(cache=True)
def simulate(
    theta: FloatArray,
    mode: int,
    k: Kernel,
    data: ObservationData,
    seed: int,
) -> tuple[FloatArray, FloatArray]:
    """Simulate one complete six-cage trajectory with observation noise.

    Args:
        theta: Physical parameter vector.
        mode: Integer background model code.
        k: Precomputed transition kernel tuple.
        data: Observation arrays tuple.
        seed: Root random seed for the replicate.

    Returns:
        Tuple ``(latent, observed)`` arrays with shape
        ``(6, generations, 7)``.
    """
    # Seed legacy NumPy RNG used inside compiled simulation.
    np.random.seed(seed)
    # Unpack observations and cohort sizes; marker counts supply sampling ns.
    _ms, mt, cohort, ryr = data
    # Number of simulated generations (G0 through G12).
    T = cohort.shape[1]
    # Latent and noisy-observation arrays have matching shapes.
    latent = np.full((6, T, 7), np.nan)
    obs = latent.copy()
    # Precompute lookup and fusion tables once for all generations/cages.
    lookup = _main_genotype_lookup(k[3], k[0].shape[2])
    fusion = _joint_fusion_targets(lookup, k[4])
    # Reuse gamete-proposal scratch buffers across all cages and generations.
    joint_genotypes = len(k[1]) * 3
    guided_target = np.zeros(joint_genotypes)
    guided_proposal = np.zeros(joint_genotypes)
    guided_selected = np.zeros(joint_genotypes, dtype=np.int32)
    guided_sampled = np.zeros(k[0].shape[2], dtype=np.int32)
    # Simulate each of the six cages independently.
    for p in range(6):
        # Initialize the G0 founder state for drive or control cage.
        state = _initial_joint_state(p, len(k[1]), mode)
        # Record noisy and latent G0 frequencies from founder state.
        latent[p, 0], obs[p, 0] = record(
            state, k[1], k[6], int(mt[p, 0, 0]), int(ryr[p, 0].sum())
        )
        # Advance through generations G1 to G12.
        for t in range(1, T):
            # Compute generation-specific genotype fitness multipliers.
            fit = _fitness_joint(theta, k[1], mode, t)
            # Allocate gamete accumulators for inactive/active females and males.
            f = np.zeros(k[0].shape[2] * 2)
            fa = f.copy()
            m = f.copy()
            # Track whether either sex has reproductive adults.
            valid = True
            # Sample gametes from both sexes.
            for sex in range(2):
                # No adults of this sex ends this trajectory.
                if state[sex].sum() <= 0:
                    valid = False
                    break
                # Use zero guidance for unconditional forward simulation.
                ok, _ = _guided_joint_gametes(
                    state,
                    sex,
                    # Expected effective parental contribution count.
                    random_round(theta[3] * state[sex].sum()),
                    fit,
                    k[1],
                    k[0],
                    k[2],
                    # Dummy observation arrays force unguided gamete sampling.
                    np.zeros(2, dtype=np.int64),
                    np.ones(2, dtype=np.int64),
                    np.full(3, -1, dtype=np.int64),
                    0.0,
                    f,
                    fa,
                    m,
                    guided_target,
                    guided_proposal,
                    guided_selected,
                    guided_sampled,
                )
                # Failed gamete sampling means extinction for this trajectory.
                if not ok:
                    valid = False
                    break
            # Stop trajectory when a sex is absent or gamete sampling failed.
            if not valid:
                break
            # Combine parental gametes and apply embryo conversion/viability.
            prob = _joint_offspring_probability(
                f,
                fa,
                m,
                theta[4],
                theta[5],
                k[7],
                k[8],
                fusion,
                k[4],
            )
            # No viable offspring terminates the trajectory.
            if prob.sum() <= 0:
                break
            # Draw adult offspring at the observed cohort size and split sexes.
            state = split_sexes(draw_multinomial(cohort[p, t], prob))
            # Record noisy and latent observations for this generation.
            latent[p, t], obs[p, t] = record(
                state,
                k[1],
                k[6],
                int(mt[p, t, 0]),
                int(ryr[p, t].sum()),
            )
    return latent, obs
