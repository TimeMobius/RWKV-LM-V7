"""Sequence parallelism for RWKV-7 via FLA's chunked kernel + context parallel (CP).

This is an alternative to the Ulysses path in :mod:`src.sp_ulysses`.

* The recurrence itself is computed by `fla.ops.rwkv7.chunk_rwkv7`, whose chunked
  formulation uses tensor cores (measured ~1.6x faster than the per-token CUDA
  kernel in this repo at T=32768, H=64) and can run parallel over chunks.
* With ``cp_context`` FLA splits the *sequence* across ranks and synchronises the
  cross-rank recurrent states itself (measured 3.4x on 4 ranks at T=131072), so
  unlike the Ulysses head split every rank keeps all heads and only owns
  ``T / cp_world`` tokens.

Numeric mapping to this repo's ``RWKV7_CLAMPW_CUDA`` (validated to ~1 bf16 ULP):

    repo: RWKV7_CLAMPW_CUDA(r, w_raw, k_mod, v, -kk, kk * a)
    fla : chunk_rwkv7(r, k_mod, v, a=-kk, b=kk * a, w=W_SCALE * sigmoid(w_raw))

Note the repo kernel takes the *raw* w logits (it applies the soft clamp itself),
while FLA wants the log decay.

Numerics: on real-weight layer inputs the non-CP kernel was measured against an
fp32 naive reference (forward 2-4e-3, gradients within 0.07%) and matched the
repo kernel to the same order. The checked-in kernel-gradient tests cover the
tune modes, but do not cover CP on full-length production inputs. The
*model-level* gradient norm
can still differ by a fraction of a percent to ~2x for some sequences: that is
amplification through 61 ill-conditioned delta-rule layers (the recurrence state
reaches O(1e2)); this is consistent with the observations, but has not been
proven as the sole cause.  A run must not be switched between kernels mid-way.
The default SP path is FLA (`RWKV_SP_MODE=fla`); set `RWKV_SP_MODE=ulysses`
explicitly when exact stock-kernel reproducibility matters.

The training env now ships a recent ``fla`` (0.6.1, installed from
https://github.com/fla-org/flash-linear-attention with the ``fla.models`` import
made optional so it works with the pinned transformers 4.x).  Set
``RWKV_FLA_PATH`` only if you want to point at a different checkout.
"""

from __future__ import annotations

import os

import torch

from .sp_ulysses import _shifted_mix6, boundary_prev

W_SCALE = -0.6065306597  # -exp(-0.5), same constant as the CUDA kernel

_CP_CONTEXT_CACHE: dict = {}


def _ensure_fla_importable() -> None:
    """Apply the optional ``RWKV_FLA_PATH`` override before importing FLA."""

    from .sp_config import configure_fla_path

    configure_fla_path()


# The gate here is the *log* decay: log_w = W_SCALE * sigmoid(w_raw), so it always
# lies in (W_SCALE, 0) = (-0.6065, 0). This satisfies the tensor-core gate
# range, but does not guarantee numerical stability of that implementation on
# long repeated sequences. Keep this assertion in sync with the constant above.
GATE_LOWER_BOUND = -0.61
assert W_SCALE > GATE_LOWER_BOUND


def fla_tune_kwargs() -> dict:
    """Extra `chunk_rwkv7` kwargs selected by ``RWKV_FLA_TUNE``.

    ``safe``   - (default) FLA M=16 tensor-core gate scheme (safe_gate=True),
                 with FP32 triangular inversion installed by get_chunk_rwkv7.
                 FLA's original FP16 inversion destabilizes repeated-token
                 state propagation even with finite inputs.
    ``default`` - FLA's standard gate computation and triangular inversion.
    ``safe64`` - tensor-core gates with FP32 inversion, plus a requested
                 64-token chunk with the bound that licenses it.
                 FLA falls back to chunk_size=16 on Triton < 3.4.
    """

    tune = os.environ.get("RWKV_FLA_TUNE", "safe").strip().lower()
    if tune == "safe":
        return {"safe_gate": True}
    if tune == "safe64":
        return {"safe_gate": True, "chunk_size": 64, "lower_bound": GATE_LOWER_BOUND}
    if tune not in ("", "default"):
        raise ValueError(f"unknown RWKV_FLA_TUNE={tune!r} (expected 'safe' (default), 'safe64', '' or 'default')")
    return {}


def get_chunk_rwkv7():
    import importlib

    _ensure_fla_importable()
    mod = importlib.import_module("fla.ops.rwkv7")
    wy = importlib.import_module("fla.ops.generalized_delta_rule.dplr.wy_fast_fwd")
    if hasattr(wy, "prepare_wy_repr_fwd_kernel_safe"):
        # FLA 0.6.1's safe-gate inverse uses FP16 matrix powers with severe
        # cancellation on negative triangular matrices. Its FP32 row-wise
        # inverse supports the same launch arguments and BT=16/32/64. Reuse
        # that kernel for forward and backward recomputation while preserving
        # the tensor-core gate kernels. This alias only affects this process.
        wy.prepare_wy_repr_fwd_kernel_safe = wy.prepare_wy_repr_fwd_kernel_chunk32
    return mod.chunk_rwkv7


def build_cp_context(total_tokens: int, group, device) -> object:
    """One CP context per (total length, group); FLA only needs the boundaries."""

    key = (int(total_tokens), id(group), str(torch.device(device)))
    if key not in _CP_CONTEXT_CACHE:
        _ensure_fla_importable()
        from fla.ops.cp import build_cp_context as _build

        cu = torch.tensor([0, int(total_tokens)], dtype=torch.long, device=device)
        _CP_CONTEXT_CACHE[key] = _build(cu, group=group)
    return _CP_CONTEXT_CACHE[key]


def tmix_forward_fla(att, x, v_first, prev, cp_ctx, valid_mask=None):
    """RWKV time mixer for this rank's token chunk, using FLA (+CP)."""

    B, Tl, C = x.shape
    H, N = att.n_head, att.head_size
    if Tl % 64 != 0:
        raise ValueError(f"local token count {Tl} must be a multiple of 64 for the FLA chunk kernel")

    from .model import (
        tmix_a_gate_bf16,
        tmix_kk_pre_bf16_v5,
        tmix_lnx_rkvres_xg_bf16_v1,
        tmix_vres_gate_bf16_v1,
    )

    xr, xw, xk, xv, xa, xg = _shifted_mix6(att, x, prev)
    r = att.receptance(xr)
    w_raw = att.w0 + torch.tanh(xw @ att.w1) @ att.w2
    k = att.key(xk)
    v = att.value(xv)
    if att.layer_id == 0:
        v_first_out = v
    else:
        v12 = (xv @ att.v1) @ att.v2
        v = tmix_vres_gate_bf16_v1(v, v_first, att.v0, v12)
        v_first_out = v_first

    a = tmix_a_gate_bf16(att.a0, (xa @ att.a1) @ att.a2)
    g = torch.sigmoid(xg @ att.g1) @ att.g2
    k, neg_kk, kka = tmix_kk_pre_bf16_v5(k, att.k_k.view(-1), a, att.k_a.view(-1))

    log_w = (W_SCALE * torch.sigmoid(w_raw)).to(r.dtype)
    if valid_mask is not None:
        # Packed SFT documents may end with long pad-token tails. FLA's
        # chunked recurrence can produce NaNs for an all-padding CP shard even
        # when every projected input is finite. Padding positions have no loss
        # and occur only at the sequence tail, so make their recurrence inputs
        # neutral while keeping real-token state propagation unchanged.
        valid = valid_mask.unsqueeze(-1)
        r = torch.where(valid, r, torch.zeros_like(r))
        k = torch.where(valid, k, torch.zeros_like(k))
        v = torch.where(valid, v, torch.zeros_like(v))
        neg_kk = torch.where(valid, neg_kk, torch.zeros_like(neg_kk))
        kka = torch.where(valid, kka, torch.zeros_like(kka))
        log_w = torch.where(valid, log_w, torch.zeros_like(log_w))
    shape = (B, Tl, H, N)
    out, _ = get_chunk_rwkv7()(
        r.view(shape),
        k=k.view(shape),
        v=v.view(shape),
        a=neg_kk.view(shape),
        b=kka.view(shape),
        w=log_w.view(shape),
        cp_context=cp_ctx,
        output_final_state=False,
        **fla_tune_kwargs(),
    )
    mixed = out.reshape(B, Tl, C)

    mixed = tmix_lnx_rkvres_xg_bf16_v1(
        mixed, r, k, v, att.r_k, att.ln_x.weight, att.ln_x.bias, g
    )
    return att.output(mixed), v_first_out


def block_forward_fla(block, x, v_first, rank, world, base, total_tokens, cp_ctx, valid_mask=None):
    from .fp8 import apply_cmix

    if block.layer_id == 0:
        x = block.ln0(x)

    ln1x = block.ln1(x)
    prev_att = boundary_prev(ln1x[:, -1:, :], rank, world, base).to(ln1x.dtype)
    x_attn, v_first = tmix_forward_fla(block.att, ln1x, v_first, prev_att, cp_ctx, valid_mask)
    x = x + x_attn

    ln2x = block.ln2(x)
    prev_ffn = boundary_prev(ln2x[:, -1:, :], rank, world, base).to(ln2x.dtype)
    x_wide = torch.cat((prev_ffn, ln2x), dim=1)
    ffn_out = apply_cmix(block.ffn, x_wide)
    x = x + ffn_out[:, 1:]
    return x, v_first


def features_forward_fla(model, idx, rank, world, group, base=0, use_grad_cp=True):
    """Model body for one token chunk with FLA chunked + CP time mixing."""

    args = model.args
    if world > 1 and idx.shape[0] != 1:
        raise ValueError(
            "FLA context parallelism requires micro_bsz=1 "
            f"(idx.shape[0]={idx.shape[0]}); use micro_bsz=1 for SP+FLA"
        )
    x = model.emb(idx)
    pad_token_id = int(getattr(args, "sft_pad_token_id", 248044))
    valid_mask = idx != pad_token_id if getattr(args, "data_type", "") == "sft_binidx" else None
    v_first = torch.empty_like(x)
    total_tokens = idx.shape[1] * world
    cp_ctx = build_cp_context(total_tokens, group, x.device) if world > 1 else None

    for block in model.blocks:
        if use_grad_cp and args.grad_cp == 1 and model.training:
            from torch.utils.checkpoint import checkpoint as _ckpt

            def _run(xx, _block=block, _v_first=v_first):
                return block_forward_fla(
                    _block, xx, _v_first, rank, world, base, total_tokens, cp_ctx, valid_mask
                )

            x, v_first = _ckpt(_run, x, use_reentrant=False)
        else:
            x, v_first = block_forward_fla(
                block, x, v_first, rank, world, base, total_tokens, cp_ctx, valid_mask
            )

    return model.ln_out(x)


def install(model) -> None:
    """Bind the FLA/CP forward on the model (requires RWKV_JIT_ON=0 and fla)."""

    from .sp_ulysses import resolve_sp_context

    def _forward_features(idx):
        rank, world, group, base = resolve_sp_context()
        return features_forward_fla(model, idx, rank, world, group, base, use_grad_cp=True)

    model._forward_features = _forward_features
