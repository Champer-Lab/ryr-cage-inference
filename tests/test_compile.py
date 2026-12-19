"""Source compilation and package-layout invariants."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKIP_DIRS = {'.git', '.venv', 'venv', 'runs', '__pycache__', '.pytest_cache'}


def _modules() -> list[Path]:
    """Return all Python source files outside ignored directories."""
    return [path for path in sorted(ROOT.rglob('*.py'))
            if not any(part in SKIP_DIRS for part in path.relative_to(ROOT).parts)]


def test_every_module_compiles() -> None:
    """Every repository Python module parses and compiles."""
    modules = _modules()
    assert len(modules) > 20
    for path in modules:
        compile(path.read_text(), str(path), 'exec')


def test_model_tree_is_complete() -> None:
    """Canonical package modules exist and legacy per-model code is gone."""
    package = ROOT / 'ryr_cage'
    for name in ('genetics/transmission.py', 'genetics/germline.py',
                 'inference/specs.py', 'inference/evaluator.py',
                 'inference/full_pf.py', 'inference/parallel_pf.py',
                 'inference/background_pf.py', 'inference/background_parallel.py',
                 'inference/bayes.py', 'inference/pmmh.py', 'runtime.py'):
        assert (package / name).is_file(), f'missing package module {name}'
    for model in ('Simple', 'G0-separate', 'Bdom', 'G0+Bdom'):
        base = ROOT / 'models' / model
        assert not list(base.rglob('*.py')), f'{model}: legacy model code still present'


def test_inputs_are_present() -> None:
    """Each model has committed observation, constant and kernel inputs."""
    for model in ('Simple', 'G0-separate', 'Bdom', 'G0+Bdom'):
        base = ROOT / 'models' / model
        for name in ('data/observations.npz', 'data/model_constants.json',
                     'data/transition_kernel.npz'):
            assert (base / name).is_file(), f'{model}: missing {name}'
    assert (ROOT / 'evidence').is_dir()
