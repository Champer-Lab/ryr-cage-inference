from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKIP_DIRS = {'.git', '.venv', 'venv', 'runs', '__pycache__', '.pytest_cache'}


def _modules():
    return [path for path in sorted(ROOT.rglob('*.py'))
            if not any(part in SKIP_DIRS for part in path.relative_to(ROOT).parts)]


def test_every_module_compiles():
    modules = _modules()
    assert len(modules) > 50
    for path in modules:
        compile(path.read_text(), str(path), 'exec')


def test_model_tree_is_complete():
    for model in ('M1ER', 'M2ER', 'Bdom', 'G0Bdom'):
        base = ROOT / 'models' / model
        for name in ('model_comparison/bayes_core.py', 'model_comparison/pmmh_core.py',
                     'model_comparison/parallel_pf.py', 'model_comparison/full_pf.py',
                     'model_comparison/model_specs.py', 'gene_drive_pf/model.py'):
            assert (base / name).is_file(), f'{model}: missing {name}'
    for model in ('Bdom', 'G0Bdom'):
        assert (ROOT / 'models' / model / 'background_pf.py').is_file()


def test_inputs_are_present():
    for model in ('M1ER', 'M2ER', 'Bdom', 'G0Bdom'):
        base = ROOT / 'models' / model
        for name in ('data/observations.npz', 'data/model_constants.json',
                     'data/transition_kernel.npz'):
            assert (base / name).is_file(), f'{model}: missing {name}'
    assert (ROOT / 'evidence').is_dir()
