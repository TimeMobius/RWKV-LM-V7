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
import sys

DEFAULT_SP_MODE = "fla"
DEFAULT_TMIX = "fla"

PATHS = ("fla-sp", "ulysses", "fla-dp", "stock")
VALID_SP_MODES = ("fla", "ulysses")
VALID_TMIX = ("fla", "stock")


def _is_within(path: str, root: str) -> bool:
    try:
        return os.path.commonpath((path, root)) == root
    except ValueError:
        return False


def configure_fla_path() -> str | None:
    """Apply ``RWKV_FLA_PATH`` before any FLA module is imported.

    Returns the normalized override directory, or ``None`` when unset. An
    explicitly requested override must exist and contain ``fla/__init__.py``;
    silently ignoring a typo would make the backend choice depend on whichever
    FLA happens to be installed. Switching to a different checkout after FLA
    has already been imported is rejected because ``sys.modules`` cannot be
    swapped safely at that point.
    """

    raw = os.environ.get("RWKV_FLA_PATH", "")
    if not raw:
        return None
    path = os.path.abspath(os.path.expanduser(raw))
    package_init = os.path.join(path, "fla", "__init__.py")
    if not os.path.isfile(package_init):
        raise ValueError(
            f"RWKV_FLA_PATH={raw!r} must point to a directory containing fla/__init__.py"
        )
    loaded = sys.modules.get("fla")
    loaded_file = getattr(loaded, "__file__", None) if loaded is not None else None
    if loaded_file and not _is_within(os.path.abspath(loaded_file), path):
        raise RuntimeError(
            "RWKV_FLA_PATH was configured after FLA had already been imported from "
            f"{loaded_file!r}; configure it before the first FLA import"
        )
    while path in sys.path:
        sys.path.remove(path)
    sys.path.insert(0, path)
    return path


def fla_available() -> bool:
    """True when the installed ``fla`` has the chunked rwkv7 op and CP support."""

    configure_fla_path()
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
    configure_fla_path()
    if have_fla is None:
        have_fla = fla_available()

    if sp_world > 1:
        if sp_mode == "fla":
            if have_fla:
                return "fla-sp", "FLA chunked kernel + context parallel"
            return "ulysses", "fla.ops.cp is not importable; falling back to the repo kernel"
        if sp_mode == "ulysses":
            return "ulysses", "RWKV_SP_MODE=ulysses"
        raise ValueError(
            f"unknown RWKV_SP_MODE={sp_mode!r} (expected one of {VALID_SP_MODES})"
        )

    if tmix == "fla":
        if have_fla:
            return "fla-dp", "FLA chunked kernel"
        return "stock", "fla is not importable; falling back to the repo kernel"
    if tmix == "stock":
        return "stock", "RWKV_TMIX=stock"
    raise ValueError(f"unknown RWKV_TMIX={tmix!r} (expected one of {VALID_TMIX})")


def fla_runtime_info() -> str:
    """Describe the FLA modules that were actually imported (for logs)."""

    configure_fla_path()
    import fla
    import fla.ops.cp as fla_cp
    import fla.ops.rwkv7 as fla_rwkv7

    return (
        f"fla {getattr(fla, '__version__', 'unknown')} @ {getattr(fla, '__file__', '?')}; "
        f"cp @ {getattr(fla_cp, '__file__', '?')}; "
        f"rwkv7 @ {getattr(fla_rwkv7, '__file__', '?')}"
    )
