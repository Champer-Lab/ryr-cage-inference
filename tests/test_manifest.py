"""Integrity checks for the committed MANIFEST.sha256 inventory."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

import update_manifest as manifest  # noqa: E402


@pytest.fixture(scope='module')
def tree() -> tuple[dict[str, str], dict[str, str]]:
    """Return current file hashes and the committed manifest mapping."""
    return manifest.current(), manifest.read_manifest()


def test_manifest_covers_every_file(
    tree: tuple[dict[str, str], dict[str, str]],
) -> None:
    """Manifest entries and distributable files match one-to-one."""
    actual, listed = tree
    missing = sorted(set(listed) - set(actual))
    unlisted = sorted(set(actual) - set(listed))
    assert not missing, f'listed but absent: {missing[:5]}'
    assert not unlisted, f'present but unlisted: {unlisted[:5]}'


def test_manifest_hashes_match(
    tree: tuple[dict[str, str], dict[str, str]],
) -> None:
    """Every listed file still matches its recorded SHA-256 digest."""
    actual, listed = tree
    changed = sorted(name for name in listed if actual.get(name) != listed[name])
    assert not changed, f'modified since release: {changed[:5]}'


def test_manifest_is_sorted(
    tree: tuple[dict[str, str], dict[str, str]],
) -> None:
    """Manifest entries are sorted and use 64-character SHA-256 values."""
    _, listed = tree
    assert list(listed) == sorted(listed)
    assert all(len(value) == 64 for value in listed.values())
