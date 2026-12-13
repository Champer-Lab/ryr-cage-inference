import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _run(*args):
    return subprocess.run([sys.executable, 'reproduce.py', *args],
                          cwd=ROOT, capture_output=True, text=True, timeout=120)


def test_help_lists_every_mode():
    result = _run('--help')
    assert result.returncode == 0
    for mode in ('saved', 'assemble', 'predictions', 'evidence', 'validate'):
        assert mode in result.stdout


def test_unknown_model_is_rejected_before_any_work():
    result = _run('--mode', 'assemble', '--models', 'NOT_A_MODEL')
    assert result.returncode == 2
    assert 'unknown model id' in result.stderr

