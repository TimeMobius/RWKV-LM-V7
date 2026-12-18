"""Which time-mix backend to use (pure logic, unit-testable).

The time mixer (RWKV-7's WKV recurrence) can be computed by two interchangeable
kernels:

* ``stock``   - this repo's per-token CUDA kernel, always available;
* ``fla``     - ``fla.ops.rwkv7.chunk_rwkv7`` (chunked, tensor cores), optionally
  with FLA's context parallelism for sequence-parallel runs.

Defaults are FLA (faster for long contexts), with an automatic fallback to the
stock kernel when FLA's CP kernels are not importable, so a machine without the
right ``fla`` version still trains.
"""

from __future__ import annotations

import importlib
import os

DEFAULT_SP_MODE = "fla"
DEFAULT_TMIX = "fla"

PATHS = ("fla-sp", "ulysses", "fla-dp", "stock")


def fla_available() -> bool:
    """True when the installed ``fla`` has the chunked rwkv7 op and CP support."""

    try:
        importlib.import_module("fla.ops.rwkv7")
        importlib.import_module("fla.ops.cp")
        return True
    except Exception:
        return False


def resolve_time_mix(sp_world: int, sp_mode: str | None = None, tmix: str | None = None,
                     have_fla: bool | None = None) -> tuple[str, str]:
    """Return ``(path, reason)`` for the requested configuration.

    ``path`` is one of ``fla-sp`` (sequence parallel with FLA's context parallel),
    ``ulysses`` (sequence parallel with this repo's kernel), ``fla-dp`` (plain
    data parallel with FLA's kernel) or ``stock`` (plain data parallel with this
    repo's kernel).
    """

    sp_world = int(sp_world or 1)
    if sp_mode is None:
        sp_mode = os.environ.get("RWKV_SP_MODE", DEFAULT_SP_MODE)
    if tmix is None:
        tmix = os.environ.get("RWKV_TMIX", DEFAULT_TMIX)
    sp_mode = (sp_mode or DEFAULT_SP_MODE).strip().lower()
    tmix = (tmix or DEFAULT_TMIX).strip().lower()
    if have_fla is None:
        have_fla = fla_available()

    if sp_world > 1:
        if sp_mode == "fla":
            if have_fla:
                return "fla-sp", "FLA chunked kernel + context parallel"
            return "ulysses", "fla.ops.cp is not importable; falling back to the repo kernel"
        return "ulysses", f"RWKV_SP_MODE={sp_mode}"

    if tmix == "fla":
        if have_fla:
            return "fla-dp", "FLA chunked kernel"
        return "stock", "fla is not importable; falling back to the repo kernel"
    return "stock", f"RWKV_TMIX={tmix}"
