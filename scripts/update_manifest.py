"""Regenerate or verify MANIFEST.sha256 over the distributable tree.

The manifest is the integrity anchor of the release: every tracked file is
hashed, and ``--check`` fails if a file is missing, extra or modified.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKIP_DIRS: set[str] = {
    ".git",
    "__pycache__",
    ".venv",
    "venv",
    "runs",
    ".pytest_cache",
    ".ruff_cache",
    ".mypy_cache",
    ".ipynb_checkpoints",
    "build",
    "dist",
    "figures",
    "fresh_derived",
    "tables",
    "supplementary",
    "validation",
}
SKIP_SUFFIX: set[str] = {".pyc", ".pyo", ".tmp", ".lock", ".log", ".swp"}
SKIP_NAMES: set[str] = {"MANIFEST.sha256", ".DS_Store", "REPORT.md"}
GENERATED_DERIVED: set[str] = {"predictive.npz"}


def included(path: Path) -> bool:
    """Return whether a path participates in the distributable manifest.

    Args:
        path: Candidate file path anywhere below :data:`ROOT`.

    Returns:
        True when the file is a regular includable file under the ignore
        rules, otherwise False.
    """
    # Exclude VCS, caches, generated outputs and transient non-release files.
    rel = path.relative_to(ROOT)
    if any(part in SKIP_DIRS for part in rel.parts):
        return False
    if path.name in SKIP_NAMES or path.suffix in SKIP_SUFFIX:
        return False
    # Only predictive caches are tracked under derived/; summaries are generated.
    if "derived" in rel.parts and path.name not in GENERATED_DERIVED:
        return False
    return path.is_file()


def digest(path: Path) -> str:
    """Return the SHA-256 digest of a file's raw bytes.

    Args:
        path: File path to hash.

    Returns:
        Lowercase hexadecimal digest.
    """
    return hashlib.sha256(path.read_bytes()).hexdigest()


def current() -> dict[str, str]:
    """Hash every currently included file in the repository.

    Returns:
        Dictionary mapping repository-relative POSIX paths to SHA-256 digests.
    """
    # Hash each file's raw bytes once to avoid reading files repeatedly.
    return {
        path.relative_to(ROOT).as_posix(): digest(path)
        for path in sorted(ROOT.rglob("*"))
        if included(path)
    }


def read_manifest() -> dict[str, str]:
    """Read the existing manifest if present.

    Returns:
        Dictionary mapping listed paths to their stored SHA-256 digests.
    """
    # Parse the two-space manifest format written by this script.
    path = ROOT / "MANIFEST.sha256"
    if not path.exists():
        return {}
    listed: dict[str, str] = {}
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        value, name = line.split("  ", 1)
        listed[name] = value
    return listed


def main() -> int:
    """Write or verify the repository manifest.

    Returns:
        Zero when the requested operation succeeds, one when verification
        finds missing, unlisted, or modified files.
    """
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--write", action="store_true", help="rewrite MANIFEST.sha256"
    )
    group.add_argument(
        "--check", action="store_true", help="verify the manifest (default)"
    )
    args = parser.parse_args()

    # Snapshot every included file's current digest.
    files = current()
    if args.write:
        text = "".join(
            f"{value}  {name}\n" for name, value in sorted(files.items())
        )
        (ROOT / "MANIFEST.sha256").write_text(text)
        print(f"wrote {len(files)} entries to MANIFEST.sha256")
        return 0

    # Compare entries in both directions to detect missing and extra files.
    listed = read_manifest()
    missing = sorted(set(listed) - set(files))
    extra = sorted(set(files) - set(listed))
    changed = sorted(
        name for name in set(listed) & set(files) if listed[name] != files[name]
    )
    for label, names in [
        ("missing", missing),
        ("not listed", extra),
        ("modified", changed),
    ]:
        for name in names:
            print(f"{label}: {name}")
    if missing or extra or changed:
        print(
            f"FAILED: {len(missing)} missing, {len(extra)} unlisted, "
            f"{len(changed)} modified"
        )
        return 1
    print(f"OK: {len(files)} files match MANIFEST.sha256")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
