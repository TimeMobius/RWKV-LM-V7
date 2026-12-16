"""Sequence-parallel forward paths for the RWKV-7 model.

The stock ``src/model.py`` walks the *whole* sequence inside every block: the
WKV recurrence keeps its state in registers and the two mix kernels do the
1-token time shift with zero padding at t=0.  To split a sequence across ranks
we need

* a WKV kernel that can be handed a recurrent state and returns the outgoing
  one  ->  ``cuda/rwkv7_clampw_v3_sp_*`` (see ``src/rwkv7_sp.py``),
* the one-token context at a chunk boundary for the time shift: the first token
  of a chunk needs ``x[t-1]`` from the *previous* rank.  Instead of changing the
  mix kernels we prepend that token, run the stock kernel on ``T+1`` tokens and
  drop the first output; autograd then also gives us the gradient that has to
  be handed back to the previous rank.

Nothing here touches the production code path: ``install(model)`` rebinds these
plain-Python methods on an existing model instance, so it must be used with
``RWKV_JIT_ON=0``.
"""

from __future__ import annotations

import types

import torch

from . import rwkv7_sp

# Reuse the exact kernels the stock forward uses.
from .model import (  # noqa: E402
    RWKV7_CLAMPW_CUDA,
    _CmixLayerV2Fn,
    tmix_a_gate_bf16,
    tmix_kk_pre_bf16_v5,
    tmix_lnx_rkvres_xg_bf16_v1,
    tmix_mix6_bf16_v5,
    tmix_vres_gate_bf16_v1,
)


def _prepend(x: torch.Tensor, prev: torch.Tensor | None) -> torch.Tensor:
    if prev is None:
        return x
    if prev.ndim == 2:
        prev = prev.unsqueeze(1)
    return torch.cat((prev, x), dim=1)


def tmix_forward(self, x, v_first, state_in=None, prev=None):
    """``RWKV_Tmix_x070.forward`` with sequence-parallel state/context."""

    B, T, C = x.size()
    H = self.n_head
    shifted = prev is not None
    x_wide = _prepend(x, prev)

    xr, xw, xk, xv, xa, xg = tmix_mix6_bf16_v5(
        x_wide,
        self.x_r.view(-1),
        self.x_w.view(-1),
        self.x_k.view(-1),
        self.x_v.view(-1),
        self.x_a.view(-1),
        self.x_g.view(-1),
    )
    if shifted:
        xr, xw, xk, xv, xa, xg = (t[:, 1:] for t in (xr, xw, xk, xv, xa, xg))

    r = self.receptance(xr)
    w = self.w0 + torch.tanh(xw @ self.w1) @ self.w2
    k = self.key(xk)
    v = self.value(xv)
    if self.layer_id == 0:
        v_first_out = v
    else:
        v12 = (xv @ self.v1) @ self.v2
        v = tmix_vres_gate_bf16_v1(v, v_first, self.v0, v12)
        v_first_out = v_first

    a = tmix_a_gate_bf16(self.a0, (xa @ self.a1) @ self.a2)
    g = torch.sigmoid(xg @ self.g1) @ self.g2
    k, neg_kk, kka = tmix_kk_pre_bf16_v5(
        k,
        self.k_k.view(-1),
        a,
        self.k_a.view(-1),
    )

    if state_in is None:
        mixed = RWKV7_CLAMPW_CUDA(r, w, k, v, neg_kk, kka)
        state_out = None
    else:
        mixed, state_out = rwkv7_sp.wkv7_sp(r, w, k, v, neg_kk, kka, state_in)

    mixed = tmix_lnx_rkvres_xg_bf16_v1(
        mixed,
        r,
        k,
        v,
        self.r_k,
        self.ln_x.weight,
        self.ln_x.bias,
        g,
    )
    return self.output(mixed), v_first_out, state_out


def cmix_forward(self, x, prev=None):
    """``RWKV_CMix_x070.forward`` with sequence-parallel context."""

    if prev is None:
        return _CmixLayerV2Fn.apply(x, self.x_k.view(-1), self.key.weight, self.value.weight)
    x_wide = _prepend(x, prev)
    out = _CmixLayerV2Fn.apply(x_wide, self.x_k.view(-1), self.key.weight, self.value.weight)
    return out[:, 1:]


def block_forward(self, x, v_first, state_in=None, prev_att=None, prev_ffn=None):
    """One block, returning the boundary activations the next rank needs."""

    if self.layer_id == 0:
        x = self.ln0(x)

    ln1x = self.ln1(x)
    # ``ln1x`` last token is exactly the context the next chunk needs for its
    # time shift (the mix kernels operate on ln1(x)).
    att_boundary = ln1x[:, -1:, :]

    x_attn, v_first, state_out = tmix_forward(self.att, ln1x, v_first, state_in, prev_att)
    x = x + x_attn

    ln2x = self.ln2(x)
    ffn_boundary = ln2x[:, -1:, :]
    x = x + cmix_forward(self.ffn, ln2x, prev_ffn)
    return x, v_first, state_out, att_boundary, ffn_boundary


def features_forward(model, idx, states_in=None, prevs_att=None, prevs_ffn=None, use_grad_cp=True):
    """``RWKV._forward_features`` for a sequence chunk.

    ``states_in``/``prevs_*`` are per-layer tensors handed over by the previous
    chunk (``None`` for the first chunk of the sequence).  Returns the hidden
    states plus the payload the next chunk needs.
    """

    args = model.args
    x = model.emb(idx)
    v_first = torch.empty_like(x)

    n_layer = len(model.blocks)
    states_out = []
    att_boundary = []
    ffn_boundary = []

    for i, block in enumerate(model.blocks):
        state_in = None if states_in is None else states_in[i]
        prev_att = None if prevs_att is None else prevs_att[i]
        prev_ffn = None if prevs_ffn is None else prevs_ffn[i]

        if use_grad_cp and args.grad_cp == 1 and model.training:
            from torch.utils.checkpoint import checkpoint as _ckpt

            # ``v_first`` is shared by every block, so it is captured instead of
            # passed as a checkpoint input: that keeps one copy of it alive
            # instead of one per layer (half of the checkpointed activation
            # memory at long context).
            def _run(xx, s_in, p_att, p_ffn, _block=block, _v_first=v_first):
                return _block(xx, _v_first, s_in, p_att, p_ffn)

            x, v_first, state_out, att_b, ffn_b = _ckpt(
                _run, x, state_in, prev_att, prev_ffn, use_reentrant=False
            )
        else:
            x, v_first, state_out, att_b, ffn_b = block(x, v_first, state_in, prev_att, prev_ffn)

        states_out.append(state_out)
        att_boundary.append(att_b)
        ffn_boundary.append(ffn_b)

    x = model.ln_out(x)
    return x, states_out, att_boundary, ffn_boundary


def install(model) -> None:
    """Bind the sequence-parallel methods onto an instantiated model."""

    for block in model.blocks:
        block.forward = types.MethodType(block_forward, block)


def n_layer(model) -> int:
    return len(model.blocks)


def state_shape(args, batch: int):
    n_head = args.dim_att // args.head_size
    return (batch, n_head, args.head_size, args.head_size)
