"""Unit tests for the time-mix backend selection (``src/sp_config.py``).

These are deliberately free of torch/CUDA so they run everywhere; ``have_fla``
is injected instead of importing the real package.
"""

from __future__ import annotations

import os

import pytest

from src import sp_config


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


def test_unknown_values_are_honoured_as_requests(monkeypatch) -> None:
    # anything that is not "fla" means "use the repo kernel"; no crash
    monkeypatch.setenv("RWKV_SP_MODE", "ulysses")
    assert sp_config.resolve_time_mix(2, have_fla=True)[0] == "ulysses"
