"""Kosambi-corrected female recombination in the gamete kernel."""
import math

import numpy as np

from ryr_cage.archive import ROOT
from ryr_cage.genetics import germline


def test_female_recombination_probability_uses_kosambi_map_distance() -> None:
    """Female recombination is the Kosambi transform of 0.44 Morgans."""
    map_distance_morgans = 0.44
    expected = 0.5 * math.tanh(2.0 * map_distance_morgans)
    assert map_distance_morgans == germline.FEMALE_MAP_DISTANCE_MORGANS
    assert expected == germline.FEMALE_RECOMBINATION
    # Keep the transform check exact, but allow one ULP between libm builds.
    reference = 0.3532096601986176
    assert abs(germline.FEMALE_RECOMBINATION - reference) <= math.ulp(reference)
    assert germline.MALE_RECOMBINATION == 0.0


def test_archived_gamete_rows_match_kosambi_germline_rules() -> None:
    """Committed gamete rows match reconstruction from the germline rules."""
    kernel_path = ROOT / "models/Simple/data/transition_kernel.npz"
    with np.load(kernel_path) as saved:
        keys = saved["haplotype_keys"]
        pairs = saved["pairs"]
        expected = saved["gametes"].copy()
        actual = np.array(
            [
                germline.build_gametes(keys, pairs, sex, germline.RYR_HDR_MEASURED_FEMALE)
                for sex in (0, 1)
            ]
        )
    np.testing.assert_allclose(actual, expected, rtol=0.0, atol=1e-14)
    np.testing.assert_allclose(actual.sum(axis=2), 1.0, rtol=0.0, atol=1e-14)
