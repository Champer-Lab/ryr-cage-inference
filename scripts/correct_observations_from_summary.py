#!/usr/bin/env python3
"""Rebuild sequenced RYR counts from the authoritative Amplicon Summary sheet.

The legacy observation arrays used Supplementary Table 5.  The authoritative
workbook's ``Summary`` sheet contains the amplicon frequencies for all six
cages and six sequenced generations.  This script converts each 3-allele
frequency vector to integer counts out of 100 by largest-remainder rounding,
then updates only ``ryr_counts`` in ``observations.npz`` and the three RYR
count columns in ``observations.csv``.  Every other array and CSV column is
preserved verbatim.

Run without ``--apply`` for a read-only audit report.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
from openpyxl import load_workbook

ROOT = Path(__file__).resolve().parents[1]
MODELS = ("Simple", "G0-separate", "Bdom", "G0+Bdom")
GENERATIONS = (1, 3, 5, 7, 9, 12)
# Observation-array order used throughout the repository.
CAGES = ("GD-1", "GD-2", "GD-3", "CK-1", "CK-2", "CK-3")
CSV_CAGES = ("drive_1", "drive_2", "drive_3", "control_1", "control_2", "control_3")
ALLELES = ("M4755", "I4755", "NHEJ")
COUNT_COLUMNS = ("RYR_WT", "RYR_I", "RYR_R")


def sha256(path: Path) -> str:
    """Return the SHA-256 hex digest of a file.

    Args:
        path: File to hash.

    Returns:
        Lowercase hexadecimal SHA-256 digest.
    """
    return hashlib.sha256(path.read_bytes()).hexdigest()


def largest_remainder_counts(
    freqs: npt.ArrayLike, total: int = 100
) -> npt.NDArray[np.int64]:
    """Normalize allele frequencies and apportion ``total`` integer counts.

    Args:
        freqs: Three nonnegative finite allele frequencies summing to one.
        total: Total integer counts to apportion.

    Returns:
        Integer count vector of length three summing to ``total``. Ties in
        the fractional remainder are resolved by the original allele index.

    Raises:
        ValueError: If the frequencies have the wrong shape, contain
            non-finite or negative values, or do not sum to one.
    """
    # Convert the three frequencies to a float array and validate their support.
    values = np.asarray(freqs, dtype=np.float64)
    if values.shape != (3,) or not np.isfinite(values).all() or (values < 0).any():
        raise ValueError(f"invalid allele frequencies: {values!r}")
    # Normalize by the observed sum and reject materially unnormalized vectors.
    if abs(float(values.sum()) - 1.0) > 1e-9:
        raise ValueError(f"allele frequencies do not sum to 1: {values!r}")
    # Scale to the target count total before taking floors.
    scaled = total * values / values.sum()
    counts = np.floor(scaled).astype(np.int64)
    # Determine how many seats remain after floor apportionment.
    remaining = total - int(counts.sum())
    # Rank fractional remainders descending, breaking ties by allele order.
    order = sorted(range(len(values)), key=lambda i: (-(scaled[i] - counts[i]), i))
    # Give one additional count to each selected largest remainder.
    for i in order[:remaining]:
        counts[i] += 1
    # The apportionment invariant must always sum to the requested total.
    assert int(counts.sum()) == total
    return counts


def read_summary(
    path: Path,
) -> tuple[npt.NDArray[np.int32], list[dict[str, Any]]]:
    """Read and validate the 36 three-allele rows from the Summary sheet.

    Args:
        path: Authoritative ``Amplicon_Sequencing_Source_Data.xlsm`` workbook.

    Returns:
        Tuple ``(ryr, frequencies)`` containing the ``(6, 13, 3)`` integer
        RYR count array and a list of 36 frequency/count audit records.

    Raises:
        ValueError: If the sheet is missing or its headings or generations
            do not match the expected layout.
    """
    # Open read-only with cached formula values substituted by the workbook.
    wb = load_workbook(path, read_only=True, data_only=True)
    try:
        # Require the sheet and exact allele/cage headings before parsing cells.
        if "Summary" not in wb.sheetnames:
            raise ValueError("workbook has no Summary sheet")
        ws = wb["Summary"]
        if [ws.cell(1, c).value for c in (2, 8, 14)] != list(ALLELES):
            raise ValueError("unexpected Summary allele headings")
        if [ws.cell(2, c).value for c in range(2, 8)] != [
            "CK-1",
            "CK-2",
            "CK-3",
            "GD-1",
            "GD-2",
            "GD-3",
        ]:
            raise ValueError("unexpected Summary cage headings")
        # Index generation rows by their column-A labels ("G1", "G3", ...).
        rows = {ws.cell(r, 1).value: r for r in range(1, ws.max_row + 1)}
        # Unsequenced generations remain -1 in the observation array.
        ryr = np.full((6, 13, 3), -1, dtype=np.int32)
        frequencies = []
        # Summary columns are ordered CK-1..3 then GD-1..3, while the model
        # array order is drive_1..3 then control_1..3.
        summary_order = ["CK-1", "CK-2", "CK-3", "GD-1", "GD-2", "GD-3"]
        # Convert each sequenced generation row into model-order counts.
        for generation in GENERATIONS:
            # Locate this sequenced generation row.
            key = f"G{generation}"
            if key not in rows:
                raise ValueError(f"missing {key} row in Summary sheet")
            row = rows[key]
            # Convert each cage's three Summary frequencies into integer counts.
            for cage_index, cage in enumerate(CAGES):
                # Convert the row label to the corresponding summary column.
                column = 2 + summary_order.index(cage)
                # Read the three allele frequency cells for this cage.
                values = np.array(
                    [
                        ws.cell(row, column + 6 * allele_index).value
                        for allele_index in range(3)
                    ],
                    dtype=np.float64,
                )
                # Apply the deterministic largest-remainder rule to this row.
                ryr[cage_index, generation] = largest_remainder_counts(values)
                # Record both source frequencies and resulting counts for audit.
                frequencies.append(
                    dict(
                        generation=generation,
                        cage=cage,
                        frequencies=dict(zip(ALLELES, values.tolist(), strict=False)),
                        counts=ryr[cage_index, generation].tolist(),
                    )
                )
    finally:
        wb.close()
    return ryr, frequencies


def _read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    """Read an observations CSV and validate its cage-block ordering.

    Args:
        path: Observations CSV path.

    Returns:
        Tuple ``(fields, rows)`` containing CSV column names and row mappings.

    Raises:
        ValueError: If the header is missing or cages are not in canonical
            order.
    """
    # Read the CSV into flat string-valued dictionaries.
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"missing CSV header in {path}")
        fields = list(reader.fieldnames)
        rows = list(reader)
    # Every cage contributes exactly 13 generation rows in fixed order.
    if [row["cage"] for row in rows[::13]] != list(CSV_CAGES):
        raise ValueError(f"unexpected cage ordering in {path}")
    return fields, rows


def validate_csv_text(
    fields: list[str],
    rows: list[dict[str, str]],
    ryr: npt.NDArray[np.int32],
) -> None:
    """Check that every CSV row agrees with the corrected RYR array.

    Args:
        fields: CSV column names (validated for interface compatibility).
        rows: CSV row dictionaries.
        ryr: Expected ``(6, 13, 3)`` integer RYR count array.

    Raises:
        ValueError: If the row count differs from 78 or any RYR row disagrees
            with ``ryr``.
    """
    # Six cages times thirteen generations is the exact expected row count.
    if len(rows) != 78:
        raise ValueError(f"expected 78 observation rows, found {len(rows)}")
    # Verify every row's three RYR count columns against the NumPy array.
    for row in rows:
        cage = CSV_CAGES.index(row["cage"])
        generation = int(row["generation"])
        expected = ryr[cage, generation].tolist()
        actual = [int(row[key]) for key in COUNT_COLUMNS]
        if actual != expected:
            raise ValueError(
                f"CSV/NPZ mismatch for {row['cage']} G{generation}: {actual} != {expected}"
            )


def updated_csv_text(
    fields: list[str],
    rows: list[dict[str, str]],
    ryr: npt.NDArray[np.int32],
) -> str:
    """Return existing CSV text with only the three RYR columns updated.

    Args:
        fields: CSV column names in original order.
        rows: CSV row dictionaries to update in memory.
        ryr: Corrected ``(6, 13, 3)`` integer RYR count array.

    Returns:
        Re-serialized CSV text using CRLF line endings while preserving all
        other columns and values.
    """
    # Update only the three RYR count fields in each existing row dictionary.
    for row in rows:
        cage = CSV_CAGES.index(row["cage"])
        generation = int(row["generation"])
        values = ryr[cage, generation]
        row["RYR_WT"], row["RYR_I"], row["RYR_R"] = map(str, values.tolist())
    # Validate before serializing to avoid writing inconsistent tables.
    validate_csv_text(fields, rows, ryr)
    # Preserve original CRLF line endings and column order exactly.
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=fields, lineterminator="\r\n")
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue()


def main() -> None:
    """Audit or apply the authoritative Summary sequencing-count correction.

    Without ``--apply`` the function performs a read-only consistency report.
    With ``--apply`` it atomically updates all four model observation files
    only after every validation passes.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--summary",
        type=Path,
        required=True,
        help="authoritative Amplicon_Sequencing_Source_Data.xlsm",
    )
    parser.add_argument(
        "--apply", action="store_true", help="write the corrected files (default: report only)"
    )
    parser.add_argument("--report", type=Path, help="optional path for the JSON audit report")
    args = parser.parse_args()

    # Parse and validate all 36 authoritative frequency rows before editing.
    ryr, frequencies = read_summary(args.summary)

    # Build correction plans for every model and validate cross-model agreement.
    plans: list[
        tuple[
            Path,
            Path,
            list[str],
            list[dict[str, str]],
            dict[str, npt.NDArray[Any]],
            dict[str, npt.NDArray[Any]],
            str,
        ]
    ] = []
    reports: list[dict[str, Any]] = []
    for model in MODELS:
        # Resolve paired NPZ/CSV inputs in the model's data directory.
        folder = ROOT / "models" / model / "data"
        npz_path = folder / "observations.npz"
        csv_path = folder / "observations.csv"
        # Copy all existing arrays to preserve every non-RYR value and dtype.
        with np.load(npz_path, allow_pickle=False) as saved:
            arrays = {name: saved[name].copy() for name in saved.files}
        if "ryr_counts" not in arrays or arrays["ryr_counts"].shape != (6, 13, 3):
            raise ValueError(f"unexpected ryr_counts shape in {npz_path}")
        old = arrays["ryr_counts"]
        # Record every cage/generation whose integer counts change.
        changes = []
        for cage in range(6):
            for generation in GENERATIONS:
                before = old[cage, generation].tolist()
                after = ryr[cage, generation].tolist()
                if before != after:
                    # Include both source naming and repository CSV cage names.
                    changes.append(
                        dict(
                            cage=CAGES[cage],
                            csv_cage=CSV_CAGES[cage],
                            generation=generation,
                            old=before,
                            new=after,
                        )
                    )
        fields, csv_rows = _read_csv(csv_path)
        expected_csv = updated_csv_text(fields, csv_rows, ryr)
        # Preserve original arrays separately to prove only ryr_counts changes.
        original_arrays: dict[str, npt.NDArray[Any]] = dict(arrays)
        corrected_arrays = dict(arrays)
        # Replace only ryr_counts while retaining its original integer dtype.
        corrected_arrays["ryr_counts"] = ryr.astype(old.dtype)
        reports.append(
            dict(
                model=model,
                old_npz_sha256=sha256(npz_path),
                old_csv_sha256=sha256(csv_path),
                changes=changes,
            )
        )
        plans.append(
            (
                npz_path,
                csv_path,
                fields,
                csv_rows,
                original_arrays,
                corrected_arrays,
                expected_csv,
            )
        )

    if len({json.dumps(r["changes"], sort_keys=True) for r in reports}) != 1:
        raise AssertionError("unexpected inconsistency between model input files")

    # Snapshot the old files before changing anything, then write all four
    # models only after every input has passed validation.
    staged: list[tuple[Path, Path, Path, Path]] = []
    try:
        # Write every candidate first to temporary sibling files.
        for index, (
            npz_path,
            csv_path,
            _fields,
            _rows,
            original_arrays,
            arrays,
            csv_text,
        ) in enumerate(plans):
            npz_tmp = npz_path.with_suffix(".npz.tmp")
            csv_tmp = csv_path.with_suffix(".csv.tmp")
            # Serialize NPZ arrays and CSV text into staging files.
            with npz_tmp.open("wb") as handle:
                np.savez_compressed(handle, **arrays)
            csv_tmp.write_bytes(csv_text.encode("utf-8"))
            # Re-open staged NPZ to verify array order, shape and equality.
            with np.load(npz_tmp, allow_pickle=False) as check:
                if list(check.files) != list(arrays):
                    raise AssertionError(f"NPZ array order changed for {npz_path}")
                for name in check.files:
                    expected = ryr if name == "ryr_counts" else arrays[name]
                    if not np.array_equal(check[name], expected):
                        raise AssertionError(f"NPZ verification failed for {npz_path}:{name}")
                if not np.array_equal(check["ryr_counts"], ryr.astype(check["ryr_counts"].dtype)):
                    raise AssertionError(f"corrected ryr_counts missing in {npz_path}")
            # Keep the pair of temporary paths for atomic replacement.
            staged.append((npz_path, npz_tmp, csv_path, csv_tmp))
            # Record new hashes for the audit report.
            reports[index]["new_npz_sha256"] = sha256(npz_tmp)
            reports[index]["new_csv_sha256"] = sha256(csv_tmp)
            # Confirm only ryr_counts changed relative to the original file.
            if list(original_arrays) != list(arrays):
                raise AssertionError(f"array layout changed in {npz_path}")
            for name in original_arrays:
                if name != "ryr_counts" and not np.array_equal(
                    original_arrays[name], arrays[name]
                ):
                    raise AssertionError(f"unexpected change outside ryr_counts: {name}")
        # All four models must share byte-identical corrected NPZ/CSV inputs.
        if len({report["new_npz_sha256"] for report in reports}) != 1:
            raise AssertionError("corrected NPZ files differ between models")
        if len({report["new_csv_sha256"] for report in reports}) != 1:
            raise AssertionError("corrected CSV files differ between models")
        if args.apply:
            # Commit staged files only in apply mode.
            for _npz_path, npz_tmp, _csv_path, csv_tmp in staged:
                npz_tmp.replace(_npz_path)
                csv_tmp.replace(_csv_path)
    finally:
        # Remove any staging files left behind by validation failures.
        for _npz_path, npz_tmp, _csv_path, csv_tmp in staged:
            npz_tmp.unlink(missing_ok=True)
            csv_tmp.unlink(missing_ok=True)

    # Verify the canonical files after writing.
    for index, (
        npz_path,
        csv_path,
        _fields,
        _rows,
        _original_arrays,
        corrected_arrays,
        _csv_text,
    ) in enumerate(plans):
        if args.apply:
            # Confirm committed arrays and CSV text match the intended result.
            with np.load(npz_path, allow_pickle=False) as check:
                for name in check.files:
                    expected = ryr if name == "ryr_counts" else corrected_arrays[name]
                    if not np.array_equal(check[name], expected):
                        raise AssertionError(f"post-write verification failed: {npz_path}:{name}")
            fields, rows = _read_csv(csv_path)
            validate_csv_text(fields, rows, ryr)
        else:
            # Dry-run mode must leave canonical files byte-for-byte unchanged.
            if sha256(npz_path) != reports[index]["old_npz_sha256"]:
                raise AssertionError(f"dry run modified {npz_path}")
            if sha256(csv_path) != reports[index]["old_csv_sha256"]:
                raise AssertionError(f"dry run modified {csv_path}")

    # Assemble the deterministic JSON audit record.
    result = dict(
        authoritative_workbook=args.summary.name,
        authoritative_sha256=sha256(args.summary),
        applied=args.apply,
        sheet="Summary",
        rounding="largest remainder after normalization to 100",
        model_reports=reports,
        frequencies=frequencies,
    )
    if args.report:
        # Optionally persist the full report, including all 36 frequencies.
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
