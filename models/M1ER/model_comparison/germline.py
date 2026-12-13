"""Reconstruct the gamete kernel when male RYR HDR is an inferred parameter."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import numpy as np


GRNA_HDR_FEMALE = 0.6304909560723515
GRNA_HDR_MALE = 0.42705971277399857
RYR_HDR_MEASURED_FEMALE = 0.8372093023255814
FEMALE_RECOMBINATION = 0.44


def build_gametes(haplotype_keys, pairs, sex, ryr_hdr):
    """Enumerate gamete probabilities using the documented biological rules."""
    keys = [tuple(value) for value in haplotype_keys]
    lookup = {key: index for index, key in enumerate(keys)}
    output = np.zeros((len(pairs), len(keys)), dtype=float)
    recombination = FEMALE_RECOMBINATION if sex == 0 else 0.0
    grna_hdr = GRNA_HDR_FEMALE if sex == 0 else GRNA_HDR_MALE

    for genotype, (left_index, right_index) in enumerate(pairs):
        left = keys[left_index]
        right = keys[right_index]
        cas9 = {}
        for allele in (left[0], right[0]):
            cas9[allele] = cas9.get(allele, 0.0) + 0.5
        linked = {}
        branches = (
            ((left[1], left[2]), (1.0 - recombination) / 2.0),
            ((right[1], right[2]), (1.0 - recombination) / 2.0),
            ((left[1], right[2]), recombination / 2.0),
            ((right[1], left[2]), recombination / 2.0),
        )
        for key, probability in branches:
            linked[key] = linked.get(key, 0.0) + probability

        active = "C" in (left[0], right[0]) and "D" in (left[1], right[1])
        has_i_template = "I" in (left[2], right[2])
        for c_allele, c_probability in cas9.items():
            for (g_allele, y_allele), linked_probability in linked.items():
                g_outcomes = {g_allele: 1.0}
                y_outcomes = {y_allele: 1.0}
                if active and g_allele == "G_WT":
                    g_outcomes = {"D": grna_hdr, "G_R": 1.0 - grna_hdr}
                if active and y_allele == "Y_WT":
                    y_outcomes = (
                        {"I": ryr_hdr, "Y_R": 1.0 - ryr_hdr}
                        if has_i_template
                        else {"Y_R": 1.0}
                    )
                for g_result, g_probability in g_outcomes.items():
                    for y_result, y_probability in y_outcomes.items():
                        haplotype = lookup[(c_allele, g_result, y_result)]
                        output[genotype, haplotype] += (
                            c_probability
                            * linked_probability
                            * g_probability
                            * y_probability
                        )
    np.testing.assert_allclose(output.sum(axis=1), 1.0, atol=1e-14)
    return np.ascontiguousarray(output)


@lru_cache(maxsize=None)
def male_ryr_hdr_endpoints(kernel_path):
    kernel_path = Path(kernel_path)
    with np.load(kernel_path) as saved:
        keys = saved["haplotype_keys"]
        pairs = saved["pairs"]
        original = saved["gametes"]
    endpoint_zero = build_gametes(keys, pairs, 1, 0.0)
    endpoint_one = build_gametes(keys, pairs, 1, 1.0)
    reconstructed = (
        (1.0 - RYR_HDR_MEASURED_FEMALE) * endpoint_zero
        + RYR_HDR_MEASURED_FEMALE * endpoint_one
    )
    np.testing.assert_allclose(reconstructed, original[1], atol=1e-14, rtol=0.0)
    return endpoint_zero, endpoint_one


def kernel_with_male_ryr_hdr(kernel, rate, endpoints):
    if not 0.0 <= rate <= 1.0:
        raise ValueError("male RYR HDR must lie in [0,1]")
    gametes = kernel[0].copy()
    gametes[1] = (1.0 - rate) * endpoints[0] + rate * endpoints[1]
    return (np.ascontiguousarray(gametes),) + tuple(kernel[1:])
