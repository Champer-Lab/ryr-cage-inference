import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

import update_manifest as manifest  # noqa: E402


@pytest.fixture(scope='module')
def tree():
    return manifest.current(), manifest.read_manifest()


def test_manifest_covers_every_file(tree):
    actual, listed = tree
    missing = sorted(set(listed) - set(actual))
    unlisted = sorted(set(actual) - set(listed))
    assert not missing, f'listed but absent: {missing[:5]}'
    assert not unlisted, f'present but unlisted: {unlisted[:5]}'


def test_manifest_hashes_match(tree):
    actual, listed = tree
    changed = sorted(name for name in listed if actual.get(name) != listed[name])
    assert not changed, f'modified since release: {changed[:5]}'


def test_manifest_is_sorted(tree):
    _, listed = tree
    assert list(listed) == sorted(listed)
    assert all(len(value) == 64 for value in listed.values())
