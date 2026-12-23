"""Unit tests for the time-mix backend selection (``src/sp_config.py``).

These are deliberately free of torch/CUDA so they run everywhere; ``have_fla``
is injected instead of importing the real package, except for the explicit
``RWKV_FLA_PATH`` subprocess test which uses tiny fake packages.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from src import sp_config

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def _clear_fla_path(monkeypatch) -> None:
    monkeypatch.delenv("RWKV_FLA_PATH", raising=False)


def test_sequence_parallel_defaults_to_fla(monkeypatch) -> None:
    monkeypatch.delenv("RWKV_SP_MODE", raising=False)
    assert sp_config.resolve_time_mix(8, have_fla=True)[0] == "fla-sp"


def test_data_parallel_defaults_to_fla(monkeypatch) -> None:
    monkeypatch.delenv("RWKV_TMIX", raising=False)
    assert sp_config.resolve_time_mix(1, have_fla=True)[0] == "fla-dp"


def test_explicit_opt_outs(monkeypatch) -> None:
    monkeypatch.setenv("RWKV_SP_MODE", "ulysses")
    assert sp_config.resolve_time_mix(4, have_fla=True)[0] == "ulysses"
    monkeypatch.setenv("RWKV_TMIX", "stock")
    assert sp_config.resolve_time_mix(1, have_fla=True)[0] == "stock"


def test_missing_fla_falls_back(monkeypatch) -> None:
    monkeypatch.delenv("RWKV_SP_MODE", raising=False)
    monkeypatch.delenv("RWKV_TMIX", raising=False)
    path, reason = sp_config.resolve_time_mix(8, have_fla=False)
    assert path == "ulysses"
    assert "not importable" in reason
    path, reason = sp_config.resolve_time_mix(1, have_fla=False)
    assert path == "stock"
    assert "not importable" in reason


def test_parameters_override_environment(monkeypatch) -> None:
    monkeypatch.setenv("RWKV_SP_MODE", "ulysses")
    assert sp_config.resolve_time_mix(8, sp_mode="fla", have_fla=True)[0] == "fla-sp"
    monkeypatch.setenv("RWKV_TMIX", "stock")
    assert sp_config.resolve_time_mix(1, tmix="fla", have_fla=True)[0] == "fla-dp"


def test_unknown_values_are_rejected(monkeypatch) -> None:
    monkeypatch.setenv("RWKV_SP_MODE", "fla-typo")
    with pytest.raises(ValueError, match="unknown RWKV_SP_MODE"):
        sp_config.resolve_time_mix(2, have_fla=True)
    monkeypatch.setenv("RWKV_TMIX", "ulysses")
    with pytest.raises(ValueError, match="unknown RWKV_TMIX"):
        sp_config.resolve_time_mix(1, have_fla=True)


def test_fla_path_override_is_applied_before_probe(tmp_path: Path) -> None:
    fake = tmp_path / "override"
    ops = fake / "fla" / "ops"
    (ops / "rwkv7").mkdir(parents=True)
    (ops / "cp").mkdir()
    (fake / "fla" / "__init__.py").write_text("__version__ = 'fake'\n")
    (ops / "__init__.py").write_text("")
    (ops / "rwkv7" / "__init__.py").write_text("")
    (ops / "cp" / "__init__.py").write_text("")

    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env.pop("RWKV_SP_MODE", None)
    env.pop("RWKV_TMIX", None)
    env["RWKV_FLA_PATH"] = str(fake)
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "from src import sp_config; "
                "path, _ = sp_config.resolve_time_mix(2); "
                "import fla; "
                "print(path); print(fla.__file__)"
            ),
        ],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr[-2000:]
    lines = result.stdout.strip().splitlines()
    assert lines[0] == "fla-sp"
    assert Path(lines[1]).resolve() == (fake / "fla" / "__init__.py").resolve()


def test_invalid_fla_path_fails_before_fallback(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("RWKV_FLA_PATH", str(tmp_path / "missing"))
    with pytest.raises(ValueError, match="must point to a directory containing fla/__init__.py"):
        sp_config.resolve_time_mix(2, have_fla=True)
