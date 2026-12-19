"""Generate every publication plate through its independent script."""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

SCRIPT_ROOT = Path(__file__).resolve().parent
PLATE_ROOT = SCRIPT_ROOT / "plates"
sys.path.insert(0, str(PLATE_ROOT))
sys.path.insert(0, str(SCRIPT_ROOT))
sys.path.insert(0, str(SCRIPT_ROOT.parent))

import publication_figure_common as figures  # noqa: E402

PLATE_MODULES = tuple(
    path.stem
    for path in sorted(PLATE_ROOT.glob("*.py"))
    if not path.name.startswith("_")
)


def generate_catalogue(
    data_root: Path,
    output: Path,
) -> list[figures.FigureRecord]:
    """Generate all plates by invoking each independent script."""
    records: list[figures.FigureRecord] = []
    for module_name in PLATE_MODULES:
        module = importlib.import_module(module_name)
        result: Any = module.generate(data_root, output)
        if isinstance(result, figures.FigureRecord):
            records.append(result)
        else:
            records.extend(result)
    return records


def main() -> None:
    """Generate the complete figure catalogue and source manifest."""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data-root",
        type=Path,
        default=figures.default_data_root(),
        help=(
            "Frozen-derived data root containing one directory per model "
            f"(default: {figures.default_data_root()})"
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=figures.DEFAULT_OUTPUT_ROOT,
        help=f"Figure output root (default: {figures.DEFAULT_OUTPUT_ROOT})",
    )
    args = parser.parse_args()
    data_root = args.data_root.resolve()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    figures.configure_style()
    records = generate_catalogue(data_root, output)
    manifest = {
        "data_root": str(data_root),
        "figure_count": len(records),
        "language": "en",
        "diagnostic_thresholds": {
            "rhat_max": figures.RHAT_THRESHOLD,
            "ess_min": figures.ESS_THRESHOLD_PRIMARY,
        },
        "records": [asdict(record) for record in records],
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"Generated {len(records)} publication figures in {output}")


if __name__ == "__main__":
    main()
