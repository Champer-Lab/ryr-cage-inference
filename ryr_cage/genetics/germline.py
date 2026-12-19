"""Gamete transmission under sex-specific recombination and HDR rules.

The gamete table is reconstructed from the biological rules rather than from
the archived numerical table. This makes the Kosambi female map-distance
conversion and the measured HDR parameters explicit and testable.

For a female parent, the gRNA-RYR recombination probability is the Kosambi
transform of ``d = 0.44`` Morgans: ``r_f = 0.5 * tanh(2 * d)``. Male
recombination is zero. Cas9 is unlinked and segregates independently of the
gRNA-RYR segment. Germline HDR modifies a wild-type gamete only when the
parent carries both Cas9 and gRNA in trans.
"""
from __future__ import annotations

import math
from collections.abc import Iterable, Sequence

import numpy as np

from ..types import AnyArray, FloatArray

# Fixed HDR rates measured from the experimental cross.
GRNA_HDR_FEMALE: float = 0.6304909560723515
GRNA_HDR_MALE: float = 0.42705971277399857
RYR_HDR_MEASURED_FEMALE: float = 0.8372093023255814

# The gRNA-RYR female linkage map distance is 0.44 Morgans; male recombination
# is zero. The Kosambi mapping function converts map distance to r_f below.
MALE_RECOMBINATION: float = 0.0
FEMALE_MAP_DISTANCE_MORGANS: float = 0.44


def kosambi_recombination_probability(map_distance_morgans: float) -> float:
    """Return recombination fraction r from Kosambi map distance d in Morgans.

    The Kosambi mapping function is ``d = log((1 + 2r)/(1 - 2r)) / 4``;
    equivalently ``r = tanh(2d) / 2``.

    Args:
        map_distance_morgans: Nonnegative finite map distance in Morgans.

    Returns:
        Recombination probability in ``[0, 0.5)``.

    Raises:
        ValueError: If ``map_distance_morgans`` is negative or non-finite.
    """
    # Convert to a plain float first so NumPy scalar types behave uniformly.
    distance = float(map_distance_morgans)
    # Map distance cannot be negative and must be finite for tanh to be valid.
    if not math.isfinite(distance) or distance < 0.0:
        raise ValueError("Kosambi map distance must be finite and nonnegative")
    # Apply r = 0.5 * tanh(2d), the inverse of d = 0.25 * log((1+2r)/(1-2r)).
    return 0.5 * math.tanh(2.0 * distance)


FEMALE_RECOMBINATION: float = kosambi_recombination_probability(
    FEMALE_MAP_DISTANCE_MORGANS
)


def build_gametes(
    haplotype_keys: Iterable[Sequence[str]] | AnyArray,
    pairs: Sequence[Sequence[int]] | AnyArray,
    sex: int,
    ryr_hdr: float,
) -> FloatArray:
    """Enumerate gamete probabilities using the documented biological rules.

    The calculation starts with independent Cas9 segregation and the four
    parental/recombinant gRNA-RYR branches. It then applies germline HDR to
    each branch conditioned on the parent's Cas9/gRNA configuration.

    Args:
        haplotype_keys: Sequence of ``(Cas9, gRNA, RYR)`` haplotype tuples.
        pairs: Array of parental haplotype-index pairs, one per diploid
            genotype.
        sex: ``0`` for female and ``1`` for male.
        ryr_hdr: RYR HDR conversion probability conditional on an active cut
            and a wild-type recipient haplotype.

    Returns:
        Contiguous array of shape ``(genotypes, haplotypes)`` whose rows sum
        to one.

    Raises:
        AssertionError: If a constructed gamete row does not sum to one within
            numerical tolerance.
    """
    # Normalize haplotype labels to hashable tuples for the reverse lookup.
    keys = [tuple(value) for value in haplotype_keys]
    # Map each (Cas9, gRNA, RYR) label tuple to its row in the gamete table.
    lookup = {key: index for index, key in enumerate(keys)}
    # Allocate one probability row per diploid parental genotype.
    output = np.zeros((len(pairs), len(keys)), dtype=float)
    # Select the sex-specific recombination fraction.
    recombination = FEMALE_RECOMBINATION if sex == 0 else MALE_RECOMBINATION
    # Select the sex-specific gRNA HDR efficiency conditional on a cut.
    grna_hdr = GRNA_HDR_FEMALE if sex == 0 else GRNA_HDR_MALE

    # Enumerate every diploid parental genotype in kernel order.
    for genotype, (left_index, right_index) in enumerate(pairs):
        # Resolve the two parental haplotypes by their lookup indices.
        left = keys[left_index]
        right = keys[right_index]
        # Cas9 is not linked to the gRNA-RYR segment, so each parental allele
        # contributes with probability one half.
        cas9 = {}
        # Add both Cas9 alleles with their independent 1/2 transmission weight.
        for allele in (left[0], right[0]):
            # Sum weights if both homologues carry the same Cas9 allele.
            cas9[allele] = cas9.get(allele, 0.0) + 0.5
        # Accumulate gRNA-RYR combinations before applying germline HDR.
        linked = {}
        # Parental and recombinant gRNA-RYR combinations after meiosis.
        branches = (
            # Nonrecombinant left gRNA and left RYR haplotype.
            ((left[1], left[2]), (1.0 - recombination) / 2.0),
            # Nonrecombinant right gRNA and right RYR haplotype.
            ((right[1], right[2]), (1.0 - recombination) / 2.0),
            # Recombinant left gRNA with right RYR segment.
            ((left[1], right[2]), recombination / 2.0),
            # Recombinant right gRNA with left RYR segment.
            ((right[1], left[2]), recombination / 2.0),
        )
        # Merge branches that produce the same gRNA-RYR allele pair.
        for key, probability in branches:
            # Sum probabilities from identical or homozygous branch outcomes.
            linked[key] = linked.get(key, 0.0) + probability

        # A functional germline cut requires Cas9 in trans with gRNA.
        active = "C" in (left[0], right[0]) and "D" in (left[1], right[1])
        # RYR-I conversion requires an I allele at the RYR locus in the parent.
        has_i_template = "I" in (left[2], right[2])
        # Combine each Cas9 outcome with each linked gRNA-RYR outcome.
        for c_allele, c_probability in cas9.items():
            # Enumerate the gRNA-RYR branch result and its probability.
            for (g_allele, y_allele), linked_probability in linked.items():
                # Germline HDR converts wild-type alleles only when both Cas9
                # and gRNA are present in the parent.
                # Default gRNA outcome is unchanged with probability one.
                g_outcomes = {g_allele: 1.0}
                # Default RYR outcome is unchanged with probability one.
                y_outcomes = {y_allele: 1.0}
                # Convert a wild-type gRNA allele to D or resistant G_R.
                if active and g_allele == "G_WT":
                    # Split the branch by the measured gRNA HDR probability.
                    g_outcomes = {"D": grna_hdr, "G_R": 1.0 - grna_hdr}
                # Convert wild-type RYR to I only when an I template exists.
                if active and y_allele == "Y_WT":
                    # Use the supplied RYR HDR rate or force R when no I exists.
                    y_outcomes = (
                        {"I": ryr_hdr, "Y_R": 1.0 - ryr_hdr}
                        if has_i_template
                        else {"Y_R": 1.0}
                    )
                # Cross the two independent germline conversion outcomes.
                for g_result, g_probability in g_outcomes.items():
                    # Cross gRNA outcomes with each RYR outcome.
                    for y_result, y_probability in y_outcomes.items():
                        # Find the target haplotype row in the kernel table.
                        haplotype = lookup[(c_allele, g_result, y_result)]
                        # Multiply independent transmission and HDR probabilities.
                        output[genotype, haplotype] += (
                            c_probability
                            * linked_probability
                            * g_probability
                            * y_probability
                        )
    # Verify that every parental genotype produces a normalized gamete row.
    np.testing.assert_allclose(output.sum(axis=1), 1.0, atol=1e-14)
    # Return contiguous memory because Numba kernels consume this array directly.
    return np.ascontiguousarray(output)
