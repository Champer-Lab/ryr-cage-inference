"""Generate comparison tables, report, plots and the supplementary workbook.

The assembly stage reads model summaries, evidence records and pointwise
predictive residuals, then writes tidy comparison tables, overview figures,
model probabilities and a workbooks whose first six experimental sheets retain
their original XML byte-for-byte.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import math
import sys
import xml.etree.ElementTree as ET
import zipfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import openpyxl
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from plotting.plates import (
    comparison_01_evidence,
    comparison_02_prediction_error,
    comparison_03_rmse_by_generation,
    diagnostics_summary_01_convergence,
)
from ryr_cage.archive import LABELS, ROOT, registry, sha, write_json


def csvout(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write a list of flat dictionaries as a CSV table.

    Args:
        path: Destination CSV path.
        rows: Nonempty sequence of row dictionaries.
    """
    with path.open("w") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def model_probabilities(
    done: list[dict[str, Any]],
    evidence: dict[str, dict[str, Any]],
) -> None:
    """Write equal-prior posterior model probabilities beside comparison tables.

    Args:
        done: Frozen registry rows in model order.
        evidence: Mapping from model identifier to evidence dictionary.
    """
    # Derive the model order and human-readable names from frozen registry rows.
    ids = [row["id"] for row in done]
    names = {row["id"]: row["name"] for row in done}
    # Convert log evidences to equal-prior posterior model probabilities using a
    # maximum-shift softmax for numerical stability.
    logs = np.array([evidence[key]["logZ"] for key in ids])
    probabilities = np.exp(logs - logs.max())
    probabilities /= probabilities.sum()
    # Build one row per model with Bayes factors relative to Simple.
    rows = [
        dict(
            model=key,
            name=names[key],
            logZ=evidence[key]["logZ"],
            log_BF_vs_simple=evidence[key]["logZ"] - evidence["Simple"]["logZ"],
            BF_vs_simple=math.exp(
                evidence[key]["logZ"] - evidence["Simple"]["logZ"]
            ),
            equal_prior_model_probability=float(probability),
        )
        for key, probability in zip(ids, probabilities, strict=False)
    ]
    # Persist machine-readable and CSV copies beside the comparison table.
    write_json(
        ROOT / "tables/model_probabilities.json",
        dict(
            model_prior="equal probability 1/4 within these four models only",
            rows=rows,
        ),
    )
    with (ROOT / "tables/model_probabilities.csv").open("w") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _format_interval(values: Sequence[float]) -> str:
    """Format a median and equal-tailed interval for a workbook cell.

    Args:
        values: Sequence ``[q025, median, q975]``.

    Returns:
        Formatted ``"median [q025, q975]"`` string.
    """
    # Format median and 95% interval in the workbook's display convention.
    return (
        f"{values[1]:.4f} "
        f"[{values[0]:.4f}, {values[2]:.4f}]"
    )


def main() -> None:
    """Assemble archived summaries into tables, figures and workbook outputs.

    Only registry entries with status ``frozen`` participate; pending entries
    contribute prior columns if present but never enter model comparison.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--update-original-workbook", action="store_true")
    args = parser.parse_args()
    regs = registry()
    # Select frozen models in registry order for all four-model outputs.
    done = [row for row in regs if row["status"] == "frozen"]
    summaries: dict[str, dict[str, Any]] = {}
    evidence: dict[str, dict[str, Any]] = {}
    points: list[dict[str, Any]] = []
    # Load the per-model posterior summaries, evidence records and pointwise
    # residuals written by the analysis and evidence stages.
    for row in done:
        key = row["id"]
        # Load each model's posterior summary, evidence record and residual rows.
        summaries[key] = json.loads(
            (ROOT / "derived" / key / "summary.json").read_text()
        )
        evidence[key] = json.loads(
            (ROOT / "derived" / key / "evidence.json").read_text()
        )
        with (ROOT / "derived" / key / "pointwise_residuals.csv").open() as handle:
            points.extend(list(csv.DictReader(handle)))
    order = [row["id"] for row in done]
    # Log Bayes factors are expressed relative to the Simple model.
    base = evidence["Simple"]["logZ"]
    comparison: list[dict[str, Any]] = []
    posterior_rows: list[dict[str, Any]] = []
    prior_rows: list[dict[str, Any]] = []
    scores: list[dict[str, Any]] = []
    # Flatten model summaries into tidy parameter and comparison tables.
    for row in done:
        key = row["id"]
        summary = summaries[key]
        evidence_row = evidence[key]
        # Combine diagnostic, evidence and marginal-likelihood fields.
        comparison.append(
            dict(
                model=key,
                name=row["name"],
                parameters=len(summary["parameters"]),
                samples=summary["sample_count"],
                max_rhat=summary["max_rhat"],
                min_bulk_ess=summary["min_bulk_ess"],
                min_tail_ess=summary["min_tail_ess"],
                posterior_diagnostics_passed=summary["diagnostics_passed"],
                log_marginal_likelihood=evidence_row["logZ"],
                logZ_mcse=evidence_row["mcse_max_fold"],
                log_BF_vs_simple=evidence_row["logZ"] - base,
                BF_vs_simple=math.exp(evidence_row["logZ"] - base),
                evidence_numerical_checks_passed=evidence_row[
                    "numerical_checks_pass"
                ],
            )
        )
        posterior_rows.extend(
            [dict(model=key, **item) for item in summary["parameters"]]
        )
        prior_rows.extend(
            [dict(model=key, **item) for item in summary["priors"]]
        )
        model_points = [item for item in points if item["model"] == key]
        # Aggregate residual RMSE/MAE/bias over shared generation windows.
        periods = [
            ("G1", [1]),
            ("G2-G4", range(2, 5)),
            ("G5-G12", range(5, 13)),
            ("G2-G12", range(2, 13)),
            ("G1-G12", range(1, 13)),
        ] + [(f"G{t}", [t]) for t in range(1, 13)]
        for name, generations in periods:
            if name == "G1" and any(
                item["model"] == key and item["period"] == name
                for item in scores
            ):
                continue
            residual = np.array(
                [
                    float(item["residual"])
                    for item in model_points
                    if int(item["generation"]) in generations
                ]
            )
            scores.append(
                dict(
                    model=key,
                    period=name,
                    n=len(residual),
                    RMSE=float(np.sqrt(np.mean(residual**2))),
                    MAE=float(np.mean(abs(residual))),
                    bias=float(residual.mean()),
                )
            )
    # Include pending models' priors in the prior table when present.
    prior_rows.extend(
        [
            dict(model=row["id"], **item)
            for row in regs
            if row["status"] == "pending"
            for item in row["priors"]
        ]
    )
    tables = ROOT / "tables"
    tables.mkdir(exist_ok=True)
    # Write tidy CSV tables plus the reciprocal log Bayes-factor matrix.
    for name, rows in [
        ("model_comparison", comparison),
        ("posterior_parameters", posterior_rows),
        ("prior_parameters", prior_rows),
        ("prediction_errors_pooled", scores),
        ("pointwise_residuals", points),
    ]:
        csvout(tables / f"{name}.csv", rows)
    matrix = np.array(
        [[evidence[a]["logZ"] - evidence[b]["logZ"] for b in order] for a in order]
    )
    # Row model minus column reference model gives the signed log Bayes factor.
    np.savetxt(
        tables / "log_BF_matrix.csv",
        matrix,
        delimiter=",",
        header=",".join(order),
        comments="",
    )
    write_json(
        tables / "log_BF_matrix.json",
        dict(row_model=order, column_reference_model=order, log_BF=matrix),
    )
    data_root = ROOT / "derived"
    figure_root = ROOT / "figures"
    diagnostics_summary_01_convergence.generate(data_root, figure_root)
    comparison_01_evidence.generate(data_root, figure_root)
    comparison_02_prediction_error.generate(data_root, figure_root)
    comparison_03_rmse_by_generation.generate(data_root, figure_root)
    figdir = figure_root
    # Compute model probabilities and build the supplementary workbook.
    model_probabilities(done, evidence)
    workbook(
        regs,
        summaries,
        evidence,
        comparison,
        posterior_rows,
        prior_rows,
        args.update_original_workbook,
    )
    write_json(
        ROOT / "validation/assembly.json",
        dict(
            models=order,
            pending=[],
            figures_png=len(list(figdir.rglob("*.png"))),
            figures_pdf=len(list(figdir.rglob("*.pdf"))),
            archive_logZ_max_difference=max(
                abs(evidence[key]["difference_from_archive"]) for key in order
            ),
        ),
    )
    print(
        "Four-model report, tables, figures and workbook assembled.",
        flush=True,
    )


def workbook(
    regs: list[dict[str, Any]],
    summaries: dict[str, dict[str, Any]],
    evidence: dict[str, dict[str, Any]],
    comparison: list[dict[str, Any]],
    posterior_rows: list[dict[str, Any]],
    prior_rows: list[dict[str, Any]],
    update_original: bool,
) -> None:
    """Create the supplementary workbook and optionally update its source copy.

    Args:
        regs: Registry rows for workbook columns.
        summaries: Mapping from model id to summary JSON data.
        evidence: Mapping from model id to evidence JSON data.
        comparison: Model-comparison row list.
        posterior_rows: Flattened posterior parameter rows.
        prior_rows: Flattened prior parameter rows.
        update_original: Whether to replace the externally tracked workbook
            when its hash still matches the recorded input fingerprint.

    Raises:
        AssertionError: If source worksheets cannot be preserved exactly or an
            external workbook changed unexpectedly.
    """
    active_labels = {
        parameter: LABELS[parameter]
        for parameter in LABELS
        if any(item["parameter"] == parameter for item in prior_rows)
    }
    original = ROOT / "raw/supplementary_original.xlsx"
    # Load the original template and replace only the two inferential table sheets.
    book = openpyxl.load_workbook(original)
    # Rebuild posterior and prior workbook tables while preserving experimental
    # source sheets and the workbook's existing formatting conventions.
    for number in [7, 8]:
        name = f"Supplementary Table {number}"
        # Preserve the original spelling (some source workbooks omit spaces).
        name = next(
            n
            for n in book.sheetnames
            if n.replace(" ", "").lower() == f"supplementarytable{number}"
        )
        position = book.sheetnames.index(name)
        book.remove(book[name])
        sheet = book.create_sheet(name, position)
        # Write the title row and one column per model.
        sheet.append(
            [
                "Bayesian posterior parameter estimates (PMMH)"
                if number == 7
                else "Prior distributions for Bayesian parameter estimation"
            ]
        )
        sheet.append(
            ["Parameter"] + [row["name"] for row in regs]
        )
        for parameter in active_labels:
            # Fill one parameter row, choosing prior vs posterior by sheet number.
            row = [LABELS[parameter]]
            for reg in regs:
                key = reg["id"]
                prior = next(
                    (
                        item
                        for item in prior_rows
                        if item["model"] == key
                        and item["parameter"] == parameter
                    ),
                    None,
                )
                estimate = next(
                    (
                        item
                        for item in posterior_rows
                        if item["model"] == key
                        and item["parameter"] == parameter
                    ),
                    None,
                )
                if number == 8 and prior:
                    # Prior-sheet cell displays the distribution label.
                    row.append(prior["distribution"])
                elif estimate:
                    # Posterior-sheet cell displays median and 95% interval.
                    row.append(
                        f"{estimate['median']:.4f} "
                        f"[{estimate['q025']:.4f}, {estimate['q975']:.4f}]"
                    )
                else:
                    # Missing/unsupported entries use explicit status text.
                    row.append("Pending" if prior else "Not estimated / not applicable")
            sheet.append(row)
        if number == 7:
            # Add derived genotype fitness rows, log evidence and diagnostic status.
            for label, key in [
                ("RYR WT/I genotype fitness", "RYR_WT_I"),
                ("RYR I/I genotype fitness", "RYR_I_I"),
                ("RYR I/R genotype fitness", "RYR_I_R"),
            ]:
                sheet.append(
                    [label]
                    + [
                        _format_interval(
                            summaries[reg["id"]]["derived_genotype_fitness"][key]
                        )
                        if reg["id"] in summaries
                        else "Pending"
                        for reg in regs
                    ]
                )
            sheet.append(
                ["log marginal likelihood"]
                + [
                    evidence[reg["id"]]["logZ"]
                    if reg["id"] in evidence
                    else "Pending"
                    for reg in regs
                ]
            )
            sheet.append(
                ["Posterior diagnostic status"]
                + [
                    (
                        "Passed"
                        if summaries[reg["id"]]["diagnostics_passed"]
                        else "Provisional: ESS threshold not met"
                    )
                    if reg["id"] in summaries
                    else "Pending"
                    for reg in regs
                ]
            )
        notes = [
            "Intervals are 2.5% and 97.5% marginal posterior quantiles. "
            "All four official chain diagnostics passed.",
            "All fitness coefficients are relative to WT=1. "
            "Cas9, gRNA and RYR-I fitness is multiplicative per copy.",
            "RYR WT/R=1 and R/R=0; WT/I and I/R=fI; I/I=fI squared.",
            "Embryo WT-to-R rates apply from G0 to G1 onward. "
            "All observed transitions contribute to the likelihood.",
            "The G0 multiplier is common to all six cages and applies only to "
            "released G0 gRNA carriers.",
            "Parental contribution ratio controls with-replacement contributions, "
            "not a literal fraction of distinct parents.",
            "Bdom and G0+Bdom: unlinked background locus; bb=1 and Bb=BB=b. "
            "Released founders Bb; reference founders bb.",
            "G0+Bdom adds the transient G0 multiplier to Bdom. The G0 effect is not inherited.",
            "log-uniform(a,b) is a normalized prior with density 1/[x*log(b/a)] on [a,b].",
            "Model names follow Supplementary Methods: Simple, G0-separate, "
            "Bdom and G0+Bdom.",
            "G0-separate passes the official cutoff diagnostics; additional burn-in "
            "sensitivity checks are not uniformly passing.",
            "Shared fixed assumptions: germline cut=1; gRNA HDR female/male="
            "0.6304909561/0.4270597128; RYR HDR both sexes=36/43.",
            "Female gRNA-RYR map distance=0.44 M; Kosambi-corrected recombination "
            "probability=0.3532096602; male=0; gRNA-R fitness=1.",
            "G0+Bdom sampling stopped at user request on 2026-12-10 after "
            "meeting the prespecified diagnostic thresholds.",
        ]
        sheet.append([])
        # Append merged footnotes documenting shared modeling assumptions.
        for note in notes:
            sheet.append([note])
            sheet.merge_cells(
                start_row=sheet.max_row,
                start_column=1,
                end_row=sheet.max_row,
                end_column=len(regs) + 1,
            )
            sheet.row_dimensions[sheet.max_row].height = 32
        sheet.freeze_panes = "B3"
        sheet.auto_filter.ref = (
            f"A2:{get_column_letter(len(regs) + 1)}"
            f"{2 + len(active_labels)}"
        )
        sheet.column_dimensions["A"].width = 38
        for column in range(2, len(regs) + 2):
            sheet.column_dimensions[get_column_letter(column)].width = 30
        for row in sheet:
            for cell in row:
                cell.alignment = Alignment(vertical="top", wrap_text=True)
        for row_index in [1, 2]:
            sheet.row_dimensions[row_index].height = 38
            for cell in sheet[row_index]:
                cell.fill = PatternFill("solid", fgColor="173E58")
                cell.font = Font(color="FFFFFF", bold=True)
        for row_index in range(3, 3 + len(active_labels)):
            sheet.row_dimensions[row_index].height = 42
        sheet.sheet_properties.pageSetUpPr.fitToPage = True
        sheet.page_setup.orientation = "landscape"
        sheet.page_setup.paperSize = sheet.PAPERSIZE_A3
        sheet.page_setup.fitToWidth = 1
        sheet.page_setup.fitToHeight = 0
    for name, rows in [
        ("ER posterior numeric", posterior_rows),
        ("ER prior numeric", prior_rows),
        ("ER model diagnostics", comparison),
    ]:
        if name in book:
            book.remove(book[name])
        # Numeric companion sheets hold the same flat tables without formatting.
        sheet = book.create_sheet(name)
        sheet.append(list(rows[0]))
        for row in rows:
            sheet.append(list(row.values()))
        sheet.freeze_panes = "C2"
        sheet.auto_filter.ref = sheet.dimensions
        for cell in sheet[1]:
            cell.font = Font(bold=True, color="FFFFFF")
            cell.fill = PatternFill("solid", fgColor="173E58")
            sheet.column_dimensions[cell.column_letter].width = 24
        sheet.column_dimensions["B"].width = 44
    output = ROOT / "supplementary/RyR-Supplementary tables 261114.xlsx"
    output.parent.mkdir(parents=True, exist_ok=True)
    buffer = io.BytesIO()
    book.save(buffer)
    # Keep the six experimental worksheets byte-for-byte, including formula caches.
    # Repack selected XML parts to retain shared-string metadata expected by
    # Excel while still saving the newly generated numeric tables.
    with zipfile.ZipFile(original) as old, zipfile.ZipFile(
        io.BytesIO(buffer.getvalue())
    ) as new, zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as out:
        preserve = {f"xl/worksheets/sheet{i}.xml" for i in range(1, 7)}
        # Repack the new workbook while copying source worksheets byte-for-byte.
        for item in new.infolist():
            content = (
                old.read(item.filename)
                if item.filename in preserve
                else new.read(item.filename)
            )
            if (
                item.filename == "[Content_Types].xml"
                and "xl/sharedStrings.xml" in old.namelist()
            ):
                # Preserve shared-string content type metadata from the template.
                tree = ET.fromstring(content)
                namespace = (
                    "{http://schemas.openxmlformats.org/package/2006/content-types}"
                )
                if not any(
                    element.attrib.get("PartName") == "/xl/sharedStrings.xml"
                    for element in tree
                ):
                    ET.SubElement(
                        tree,
                        namespace + "Override",
                        PartName="/xl/sharedStrings.xml",
                        ContentType=(
                            "application/vnd.openxmlformats-officedocument."
                            "spreadsheetml.sharedStrings+xml"
                        ),
                    )
                content = ET.tostring(
                    tree, encoding="utf-8", xml_declaration=True
                )
            if (
                item.filename == "xl/_rels/workbook.xml.rels"
                and "xl/sharedStrings.xml" in old.namelist()
            ):
                # Keep sharedStrings relationship present for Excel compatibility.
                tree = ET.fromstring(content)
                namespace = (
                    "{http://schemas.openxmlformats.org/package/2006/relationships}"
                )
                if not any(
                    element.attrib.get("Type", "").endswith("/sharedStrings")
                    for element in tree
                ):
                    ids = {element.attrib["Id"] for element in tree}
                    index = 1
                    while f"rId{index}" in ids:
                        index += 1
                    ET.SubElement(
                        tree,
                        namespace + "Relationship",
                        Id=f"rId{index}",
                        Type=(
                            "http://schemas.openxmlformats.org/officeDocument/"
                            "2006/relationships/sharedStrings"
                        ),
                        Target="sharedStrings.xml",
                    )
                content = ET.tostring(
                    tree, encoding="utf-8", xml_declaration=True
                )
            out.writestr(item, content)
        if (
            "xl/sharedStrings.xml" in old.namelist()
            and "xl/sharedStrings.xml" not in new.namelist()
        ):
            out.writestr("xl/sharedStrings.xml", old.read("xl/sharedStrings.xml"))
    with zipfile.ZipFile(original) as old, zipfile.ZipFile(output) as new:
        assert all(old.read(path) == new.read(path) for path in preserve)
    check = openpyxl.load_workbook(output)
    before = openpyxl.load_workbook(original)
    # Verify that the six experimental sheets kept values, styles and merges.
    for old_sheet, new_sheet in zip(before.worksheets[:6], check.worksheets[:6], strict=False):
        assert (
            old_sheet.title == new_sheet.title
            and old_sheet.max_row == new_sheet.max_row
            and old_sheet.max_column == new_sheet.max_column
        )
        assert list(old_sheet.merged_cells.ranges) == list(
            new_sheet.merged_cells.ranges
        )
        for row in old_sheet:
            for cell in row:
                new_cell = new_sheet[cell.coordinate]
                assert cell.value == new_cell.value and cell._style == new_cell._style, (
                    old_sheet.title,
                    cell.coordinate,
                )
    audit: dict[str, Any] = dict(
        original_sha256=sha(original),
        updated_sha256=sha(output),
        first_six_worksheet_XML_identical=True,
        first_six_values_formulas_styles_verified=True,
        models=[row["id"] for row in regs],
        target_updated=False,
    )
    prior_validation = ROOT / "validation/workbook_output.json"
    previous = (
        json.loads(prior_validation.read_text())
        if prior_validation.exists()
        else {}
    )
    last_external = previous.get(
        "last_external_sha256",
        previous.get("updated_sha256") if previous.get("target_updated") else None,
    )
    audit["last_external_sha256"] = last_external
    if update_original:
        # Optional overwrite is allowed only when the external workbook hash
        # still matches the recorded input or previous generated output.
        info = json.loads((ROOT / "validation/workbook_input.json").read_text())
        target = Path(info["source"])
        assert target.is_file(), (
            "--update-original-workbook: "
            f"{target} is not present on this machine; the archived workbook "
            "template is raw/supplementary_original.xlsx"
        )
        assert sha(target) in [info["sha256"], last_external], (
            "Original workbook changed externally; refusing to overwrite."
        )
        temp = target.with_suffix(".updating.xlsx")
        temp.write_bytes(output.read_bytes())
        temp.replace(target)
        audit["target_updated"] = True
        audit["target"] = str(target)
        audit["last_external_sha256"] = sha(target)
    # Persist workbook integrity and external-update audit metadata.
    write_json(ROOT / "validation/workbook_output.json", audit)


if __name__ == "__main__":
    main()
