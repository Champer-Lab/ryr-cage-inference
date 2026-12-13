"""Regenerate or verify MANIFEST.sha256 over the distributable tree.

The manifest is the integrity anchor of the release: every tracked file is
hashed, and ``--check`` fails if a file is missing, extra or modified.
"""
from pathlib import Path
import argparse, hashlib

ROOT = Path(__file__).resolve().parents[1]
SKIP_DIRS = {'.git', '__pycache__', '.venv', 'venv', 'runs', '.pytest_cache',
             '.mypy_cache', '.ipynb_checkpoints', 'build', 'dist',
             'figures', 'tables', 'supplementary', 'validation'}
SKIP_SUFFIX = {'.pyc', '.pyo', '.tmp', '.lock', '.log', '.swp'}
SKIP_NAMES = {'MANIFEST.sha256', '.DS_Store', 'REPORT.md'}
GENERATED_DERIVED = {'predictive.npz'}


def included(path):
    rel = path.relative_to(ROOT)
    if any(part in SKIP_DIRS for part in rel.parts):
        return False
    if path.name in SKIP_NAMES or path.suffix in SKIP_SUFFIX:
        return False
    if 'derived' in rel.parts and path.name not in GENERATED_DERIVED:
        return False
    return path.is_file()


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def current():
    return {p.relative_to(ROOT).as_posix(): digest(p)
            for p in sorted(ROOT.rglob('*')) if included(p)}


def read_manifest():
    path = ROOT / 'MANIFEST.sha256'
    if not path.exists():
        return {}
    listed = {}
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        value, name = line.split('  ', 1)
        listed[name] = value
    return listed


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    group = ap.add_mutually_exclusive_group()
    group.add_argument('--write', action='store_true', help='rewrite MANIFEST.sha256')
    group.add_argument('--check', action='store_true', help='verify the manifest (default)')
    args = ap.parse_args()

    files = current()
    if args.write:
        text = ''.join(f'{value}  {name}\n' for name, value in sorted(files.items()))
        (ROOT / 'MANIFEST.sha256').write_text(text)
        print(f'wrote {len(files)} entries to MANIFEST.sha256')
        return 0

    listed = read_manifest()
    missing = sorted(set(listed) - set(files))
    extra = sorted(set(files) - set(listed))
    changed = sorted(name for name in set(listed) & set(files) if listed[name] != files[name])
    for label, names in [('missing', missing), ('not listed', extra), ('modified', changed)]:
        for name in names:
            print(f'{label}: {name}')
    if missing or extra or changed:
        print(f'FAILED: {len(missing)} missing, {len(extra)} unlisted, {len(changed)} modified')
        return 1
    print(f'OK: {len(files)} files match MANIFEST.sha256')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
