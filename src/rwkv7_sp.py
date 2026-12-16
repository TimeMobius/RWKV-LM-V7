"""Sequence-parallel wrapper around the RWKV-7 WKV kernel.

The stock training kernel (``cuda/rwkv7_clampw_v3_for_h100.cu``) walks the whole
sequence with the recurrent state living in registers.  ``cuda/rwkv7_clampw_v3_sp_for_h100.cu``
is the same kernel plus two handoff tensors, so a sequence can be cut into
contiguous chunks that are processed one after another (by the same rank or by
different ranks):

    y_c, state_out_c = wkv(x_c, state_in_c)
    state_in_{c+1} = state_out_c

Because the recurrence is exactly reproduced from the incoming state, the
concatenation of the chunk outputs equals the full-sequence output bit for bit.

The state is tiny: ``(B, H, N, N)`` fp32 => ``B * 64 * 64 * 64 * 4`` bytes
(1 MiB per sample), so the handoff is essentially free.
"""

from __future__ import annotations

import os

import torch
from torch.utils.cpp_extension import load

HEAD_SIZE = int(os.environ.get("RWKV_HEAD_SIZE", "64"))
CHUNK_LEN = 16

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

_FLAGS = [
    "-res-usage",
    f"-D_N_={HEAD_SIZE}",
    f"-D_CHUNK_LEN_={CHUNK_LEN}",
    "--use_fast_math",
    "-O3",
    "-Xptxas -O3",
    "--extra-device-vectorization",
]

_OP = None


def _op():
    global _OP
    if _OP is None:
        register_sequence_parallel_op()
        _OP = torch.ops.rwkv7_clampw_v3_sp
    return _OP


def register_sequence_parallel_op(cuda_flags=None):
    """Build/load the sequence-parallel kernel (idempotent)."""

    cwd = os.getcwd()
    os.chdir(_REPO_ROOT)
    try:
        load(
            name="rwkv7_clampw_v3_sp",
            sources=["cuda/rwkv7_clampw_v3_sp_for_h100.cu", "cuda/rwkv7_clampw_v3_sp.cpp"],
            is_python_module=False,
            with_cuda=True,
            verbose=True,
            extra_cuda_cflags=list(cuda_flags or _FLAGS),
        )
    finally:
        os.chdir(cwd)


class _SequenceParallelWkv(torch.autograd.Function):
    @staticmethod
    def forward(ctx, r, w, k, v, a, b, state_in):
        B, T, H, N = r.shape
        if T % CHUNK_LEN != 0:
            raise ValueError(f"T must be a multiple of {CHUNK_LEN}, got {T}")
        op = _op()
        y = torch.empty_like(v)
        s = torch.empty(B, H, T // CHUNK_LEN, N, N, dtype=torch.float32, device=w.device)
        sa = torch.empty(B, T, H, N, dtype=torch.float32, device=w.device)
        state_out = torch.empty(B, H, N, N, dtype=torch.float32, device=w.device)
        op.forward(r, w, k, v, a, b, state_in.contiguous(), y, s, sa, state_out)
        ctx.save_for_backward(r, w, k, v, a, b, s, sa)
        ctx.has_state_grad = state_in.requires_grad
        return y, state_out

    @staticmethod
    def backward(ctx, dy, dstate_out):
        r, w, k, v, a, b, s, sa = ctx.saved_tensors
        op = _op()
        dy = dy.contiguous()
        if dstate_out is None:
            dstate_out = torch.zeros(r.shape[0], r.shape[2], r.shape[3], dtype=torch.float32, device=r.device)
        else:
            dstate_out = dstate_out.contiguous()
        dr, dw, dk, dv, da, db = [torch.empty_like(x) for x in (r, w, k, v, a, b)]
        dstate_in = torch.empty_like(dstate_out)
        op.backward(r, w, k, v, a, b, dy, s, sa, dstate_out, dr, dw, dk, dv, da, db, dstate_in)
        if not ctx.has_state_grad:
            dstate_in = None
        return dr, dw, dk, dv, da, db, dstate_in


def wkv7_sp(r, w, k, v, a, b, state_in):
    """One sequence chunk.

    Args:
        r/w/k/v/a/b: ``(B, T, H*N)`` bf16 (as produced by the model).
        state_in: ``(B, H, N, N)`` fp32 incoming recurrent state.

    Returns:
        (y, state_out) with ``y`` shaped ``(B, T, H*N)``.
    """

    B, T, HN = r.shape
    H = HN // HEAD_SIZE
    N = HEAD_SIZE
    shape = (B, T, H, N)
    y, state_out = _SequenceParallelWkv.apply(
        r.view(shape).contiguous(),
        w.view(shape).contiguous(),
        k.view(shape).contiguous(),
        v.view(shape).contiguous(),
        a.view(shape).contiguous(),
        b.view(shape).contiguous(),
        state_in,
    )
    return y.view(B, T, HN), state_out


def zeros_state(batch, n_head, device, dtype=torch.float32):
    return torch.zeros(batch, n_head, HEAD_SIZE, HEAD_SIZE, device=device, dtype=dtype)


def split_ranges(total_tokens, parts):
    """Contiguous, CHUNK_LEN-aligned token ranges covering ``total_tokens``."""

    if total_tokens % (parts * CHUNK_LEN) != 0:
        raise ValueError(
            f"total_tokens={total_tokens} must be divisible by parts*{CHUNK_LEN}={parts * CHUNK_LEN}"
        )
    step = total_tokens // parts
    return [(i * step, (i + 1) * step) for i in range(parts)]


# ---------------------------------------------------------------------------
# Distributed helpers (sequence parallelism across ranks)
# ---------------------------------------------------------------------------


def exchange_state(state, src, dst):
    """Point-to-point handoff of a recurrent state tensor."""

    if src == dst:
        return state
    import torch.distributed as dist

    if dist.get_rank() == src:
        dist.send(state, dst=dst)
        return state
    out = torch.empty_like(state)
    dist.recv(out, src=src)
    return out


def exchange_state_grad(dstate, src, dst):
    """Backward handoff: gradient of the state flows from ``src`` to ``dst``."""

    if src == dst:
        return dstate
    import torch.distributed as dist

    if dist.get_rank() == dst:
        out = torch.empty_like(dstate)
        dist.recv(out, src=src)
        return out
    dist.send(dstate, dst=dst)
    return dstate
