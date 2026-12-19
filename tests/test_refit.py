"""Configuration and CLI contract for the fresh production-chain runner."""
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import refit  # noqa: E402


def test_cpu_list_parser_accepts_ranges_and_singletons() -> None:
    """CPU parser accepts inclusive ranges/singletons and rejects bad lists."""
    assert refit.parse_cpus("0-2,44,46-47") == [0, 1, 2, 44, 46, 47]
    with pytest.raises(ValueError):
        refit.parse_cpus("0,0")
    with pytest.raises(ValueError):
        refit.parse_cpus("")
    with pytest.raises(ValueError):
        refit.parse_cpus("5-3")
    with pytest.raises(ValueError):
        refit.parse_cpus("0,abc")


def test_refit_help_advertises_resumable_fresh_run_controls() -> None:
    """Help output documents fresh seed, CPU, output and check controls."""
    result = subprocess.run(
        [sys.executable, "scripts/refit.py", "--help"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0
    for flag in (
        "--model",
        "--chain",
        "--steps",
        "--burnin",
        "--threads",
        "--cpus",
        "--seed",
        "--out",
        "--check-only",
    ):
        assert flag in result.stdout


def test_build_config_records_archived_seed_and_overrides_with_fresh_seed() -> None:
    """Built configuration records archived provenance and fresh overrides."""
    _row, _spec, cfg, archived_rel, archived_sha = refit._build_config(
        "Simple", 0, 3000, 1, [0], 20261215001
    )
    assert cfg["model"] == "Simple"
    assert cfg["model_code"] == 0
    assert cfg["seed"] == 20261215001
    assert cfg["archived_seed"] == 2026120670
    assert cfg["iterations"] == cfg["max_steps"] == 3000
    assert cfg["archived_settings_file"] == archived_rel
    assert cfg["archived_settings_sha256"] == archived_sha
    assert cfg["corrected_observations"] is True
    assert cfg["kosambi_correction"] is True
    assert cfg["fresh_run"] is True
    assert len(cfg["source_hashes"]) > 0


def test_build_config_allows_explicit_burnin_override() -> None:
    """Production run can set burn-in without modifying archived settings."""
    _row, _spec, cfg, _rel, _sha = refit._build_config(
        "G0-separate",
        0,
        32000,
        1,
        [0],
        20261214004,
        burnin=2000,
    )
    assert cfg["warmup"] == 2000
    assert cfg["iterations"] == cfg["max_steps"] == 32000
    assert "2000 burn-in + 30000 retained" in cfg["stop_rule"]

    _row, _spec, cfg, _rel, _sha = refit._build_config(
        "G0+Bdom",
        0,
        64000,
        1,
        [0],
        20261214010,
        burnin=4000,
    )
    assert cfg["warmup"] == 4000
    assert cfg["iterations"] == cfg["max_steps"] == 64000
    assert "4000 burn-in + 60000 retained" in cfg["stop_rule"]

    with pytest.raises(ValueError):
        refit._build_config(
            "Simple",
            0,
            32000,
            1,
            [0],
            20261214001,
            burnin=-1,
        )
