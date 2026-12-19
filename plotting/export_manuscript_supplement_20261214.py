"""Export the six 2026-12-14 supplementary figures from the merged catalogue.

The 2026-12-14 manuscript revision merged the old Figure S3-S14 into six
figures: one merged trajectory plate each for Simple (S3) and Bdom (S8), and
one posterior figure for each of the four models (S4-S7). Figure S1 and S2 are
experimental assay figures and are not produced by this catalogue.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

SCRIPT_ROOT = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_ROOT.parent
sys.path.insert(0, str(SCRIPT_ROOT))

import publication_figure_common as figures  # noqa: E402

MAPPING = {
    "Fig. S3": "Simple/predictive_trajectories",
    "Fig. S4": "Simple/posterior",
    "Fig. S5": "G0-separate/posterior",
    "Fig. S6": "Bdom/posterior",
    "Fig. S7": "G0+Bdom/posterior",
    "Fig. S8": "Bdom/predictive_trajectories",
}


def export(figures_root: Path, output_root: Path) -> list[Path]:
    """Copy the six manuscript supplementary figures as PDF and PNG."""
    output_root.mkdir(parents=True, exist_ok=True)
    exported: list[Path] = []
    lines = [
        "# 2026-12-14 supplementary figure export",
        "",
        "Generated from the fresh-chain publication catalogue; source files:",
        "",
    ]
    for label, relative in MAPPING.items():
        lines.append(f"- **{label}** ← `figures/{relative}.pdf`")
        for suffix in (".pdf", ".png"):
            source = figures_root / f"{relative}{suffix}"
            if not source.is_file():
                raise FileNotFoundError(f"Missing generated figure: {source}")
            target = output_root / f"{label}{suffix}"
            shutil.copy2(source, target)
            exported.append(target)
    lines.extend(
        [
            "",
            "Figure S1 and Figure S2 are experimental assay figures from the "
            "manuscript and are intentionally not re-exported here.",
            "",
        ]
    )
    (output_root / "README.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )
    return exported


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--figures-root",
        type=Path,
        default=figures.DEFAULT_OUTPUT_ROOT,
        help="Root containing the generated publication figure categories",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT / "figures" / "supplementary_20261214",
        help="Directory for the renamed supplementary exports",
    )
    args = parser.parse_args()
    exported = export(args.figures_root.resolve(), args.out.resolve())
    print(
        f"Exported {len(exported)} files (S3-S8 PDF and PNG) to "
        f"{args.out.resolve()}"
    )


if __name__ == "__main__":
    main()
