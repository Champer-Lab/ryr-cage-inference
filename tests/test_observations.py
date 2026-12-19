"""Corrected sequencing observations and their provenance."""
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import correct_observations_from_summary as correction  # noqa: E402

MODELS = ("Simple", "G0-separate", "Bdom", "G0+Bdom")
CSV_CAGES = ("drive_1", "drive_2", "drive_3", "control_1", "control_2", "control_3")
SEQUENCED = (1, 3, 5, 7, 9, 12)


def test_largest_remainder_rounding_matches_the_authoritative_control_1_g9() -> None:
    """Largest-remainder rounding reproduces the corrected CK-1 G9 counts."""
    freqs = np.array([0.413078794870969, 0.586921205129031, 0.0])
    assert correction.largest_remainder_counts(freqs).tolist() == [41, 59, 0]


def test_largest_remainder_tie_break_is_deterministic() -> None:
    """Equal fractional remainders are resolved by allele index order."""
    freqs = np.array([1 / 3, 1 / 3, 1 / 3])
    assert correction.largest_remainder_counts(freqs).tolist() == [34, 33, 33]


def test_invalid_allele_frequencies_are_rejected() -> None:
    """Non-normalized or negative allele frequencies raise ValueError."""
    with pytest.raises(ValueError):
        correction.largest_remainder_counts(np.array([0.5, 0.5, 0.1]))
    with pytest.raises(ValueError):
        correction.largest_remainder_counts(np.array([0.5, 0.6, -0.1]))


def test_four_models_share_one_corrected_observation_input() -> None:
    """All four models use byte-identical corrected observations and CSV rows."""
    npz_paths = [ROOT / "models" / model / "data/observations.npz" for model in MODELS]
    csv_paths = [ROOT / "models" / model / "data/observations.csv" for model in MODELS]
    assert len({path.read_bytes() for path in npz_paths}) == 1
    assert len({path.read_bytes() for path in csv_paths}) == 1

    with np.load(npz_paths[0], allow_pickle=False) as saved:
        assert saved.files == ["marker_success", "marker_total", "cohort_size", "ryr_counts"]
        marker_success = saved["marker_success"].copy()
        marker_total = saved["marker_total"].copy()
        cohort_size = saved["cohort_size"].copy()
        ryr = saved["ryr_counts"].copy()

    assert marker_success.shape == marker_total.shape == (6, 13, 2)
    assert cohort_size.shape == (6, 13)
    assert ryr.shape == (6, 13, 3)
    assert ryr.dtype == np.int32
    assert ryr[3, 9].tolist() == [41, 59, 0]

    sequenced = np.zeros(13, dtype=bool)
    sequenced[list(SEQUENCED)] = True
    assert (ryr[:, ~sequenced] == -1).all()
    assert (ryr[:, sequenced] >= 0).all()
    assert (ryr[:, sequenced].sum(axis=-1) == 100).all()

    with csv_paths[0].open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 6 * 13
    assert [row["cage"] for row in rows[::13]] == list(CSV_CAGES)
    for row in rows:
        cage = CSV_CAGES.index(row["cage"])
        generation = int(row["generation"])
        assert [int(row[key]) for key in ("RYR_WT", "RYR_I", "RYR_R")] == ryr[
            cage, generation
        ].tolist()
    target = next(
        row for row in rows if row["cage"] == "control_1" and row["generation"] == "9"
    )
    assert [int(target[key]) for key in ("RYR_WT", "RYR_I", "RYR_R")] == [41, 59, 0]


def test_observation_provenance_records_the_single_count_correction() -> None:
    """The saved audit report records the authoritative single-row correction."""
    provenance = json.loads((ROOT / "models/observations_provenance.json").read_text())
    assert provenance["authoritative_workbook"] == "Amplicon_Sequencing_Source_Data.xlsm"
    assert (
        provenance["authoritative_sha256"]
        == "12436258edd9822068215e34ba39bbc6109572a7fece8fb233662bb00dac3bff"
    )
    assert provenance["applied"] is True
    assert provenance["sheet"] == "Summary"
    assert len(provenance["frequencies"]) == 36
    expected_change = {
        "cage": "CK-1",
        "csv_cage": "control_1",
        "generation": 9,
        "old": [43, 57, 0],
        "new": [41, 59, 0],
    }
    for report in provenance["model_reports"]:
        assert report["model"] in MODELS
        assert report["changes"] == [expected_change]
        folder = ROOT / "models" / report["model"] / "data"
        assert hashlib.sha256((folder / "observations.npz").read_bytes()).hexdigest() == report[
            "new_npz_sha256"
        ]
        assert hashlib.sha256((folder / "observations.csv").read_bytes()).hexdigest() == report[
            "new_csv_sha256"
        ]

    row = next(
        item
        for item in provenance["frequencies"]
        if item["cage"] == "CK-1" and item["generation"] == 9
    )
    assert row["counts"] == [41, 59, 0]
    assert correction.largest_remainder_counts(
        np.array([row["frequencies"][key] for key in ("M4755", "I4755", "NHEJ")])
    ).tolist() == [41, 59, 0]


def test_all_models_retain_the_kosambi_corrected_kernel_and_constants() -> None:
    """All four models retain identical Kosambi-corrected kernels/constants."""
    kernels = [
        ROOT / "models" / model / "data/transition_kernel.npz" for model in MODELS
    ]
    constants_paths = [
        ROOT / "models" / model / "data/model_constants.json" for model in MODELS
    ]
    assert len({path.read_bytes() for path in kernels}) == 1
    assert len({path.read_bytes() for path in constants_paths}) == 1
    assert hashlib.sha256(kernels[0].read_bytes()).hexdigest() == (
        "fba44aa88c7a711d10f9492e5902d27833c369dfb36be0890929050ed7290073"
    )
    constants = json.loads(constants_paths[0].read_text())
    assert constants["female_map_distance_gRNA_RYR_morgans"] == 0.44
    assert constants["female_recombination_gRNA_RYR"] == 0.3532096601986176
    assert constants["male_recombination_gRNA_RYR"] == 0.0
