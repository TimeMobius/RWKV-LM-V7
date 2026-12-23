"""Ulysses-style sequence parallelism for RWKV-7.

Unlike the *chain* variant in ``src/rwkv7_sp.py`` (where rank r must wait for
rank r-1 to finish the whole chunk), this keeps every rank in the same phase at
every layer, which is what makes it compatible with DeepSpeed ZeRO-3's
collectives (all-gather in forward, reduce-scatter in backward).

How it maps to RWKV
-------------------
A transformer's attention is independent per head, so Ulysses does

    [T/SP tokens, all heads]  --all-to-all-->  [T tokens, H/SP heads]

RWKV's time mix is *also* independent per head: the recurrence only couples a
head with itself over time.  So the very same exchange works here:

1. each rank keeps ``T/SP`` tokens and computes the per-token projections
   ``r, w, k, v, neg_kk, kka, g`` for all heads,
2. one fused all-to-all turns that into the full sequence with ``C/SP`` channels
   (= ``H/SP`` heads),
3. the stock WKV kernel runs the recurrence for those heads over the full
   sequence (it is already grid-parallel over heads), followed by the fused
   ``ln_x + rkvres + gate`` kernel (group norm is per head, so it slices cleanly),
4. a second all-to-all turns the output back into ``[T/SP tokens, all heads]``
   for the output projection and the rest of the block.

Only the 1-token time-shift context at chunk borders still has to travel between
neighbours, and that is a tiny ring exchange per layer.
"""

from __future__ import annotations

import torch
import torch.distributed as dist


# ---------------------------------------------------------------------------
# sequence <-> head redistribution
# ---------------------------------------------------------------------------


def _all_to_all(send: torch.Tensor, world: int, group) -> torch.Tensor:
    """``all_to_all_single`` with dim 0 indexing the destination/source rank."""

    recv = torch.empty_like(send)
    dist.all_to_all_single(recv, send, group=group)
    return recv


def _seq_to_heads_send(t: torch.Tensor, world: int) -> torch.Tensor:
    """(B, T/SP, C) -> (SP, B, T/SP, C/SP), chunk r addressed to rank r."""

    B, Tl, C = t.shape
    c = C // world
    return t.reshape(B, Tl, world, c).permute(2, 0, 1, 3).contiguous()


def _seq_to_heads_recv(recv: torch.Tensor, batch: int) -> torch.Tensor:
    """(SP, B, T/SP, C/SP) from all ranks -> (B, T, C/SP)."""

    world, B, Tl, c = recv.shape
    return recv.permute(1, 0, 2, 3).reshape(B, Tl * world, c)


def _heads_to_seq_send(t: torch.Tensor, world: int) -> torch.Tensor:
    """(B, T, C/SP) -> (SP, B, T/SP, C/SP), sequence block s addressed to rank s."""

    B, T, c = t.shape
    Tl = T // world
    return t.reshape(B, world, Tl, c).permute(1, 0, 2, 3).contiguous()


def _heads_to_seq_recv(recv: torch.Tensor) -> torch.Tensor:
    """(SP, B, T/SP, C/SP) from all ranks -> (B, T/SP, C)."""

    world, B, Tl, c = recv.shape
    return recv.permute(1, 2, 0, 3).reshape(B, Tl, c * world)


def _seq_to_heads(t: torch.Tensor, world: int, group) -> torch.Tensor:
    """(B, T/SP, C) -> (B, T, C/SP): full sequence, this rank's channel slice."""

    send = _seq_to_heads_send(t, world)
    return _seq_to_heads_recv(_all_to_all(send, world, group), t.shape[0])


def _heads_to_seq(t: torch.Tensor, world: int, group) -> torch.Tensor:
    """(B, T, C/SP) -> (B, T/SP, C): back to tokens with all channels."""

    send = _heads_to_seq_send(t, world)
    return _heads_to_seq_recv(_all_to_all(send, world, group))


class _SeqToHeads(torch.autograd.Function):
    """Differentiable [T/SP, C] -> [T, C/SP] redistribution."""

    @staticmethod
    def forward(ctx, t, world, group):
        ctx.world, ctx.group = world, group
        return _seq_to_heads(t, world, group)

    @staticmethod
    def backward(ctx, grad):
        return _heads_to_seq(grad, ctx.world, ctx.group), None, None


class _HeadsToSeq(torch.autograd.Function):
    """Differentiable [T, C/SP] -> [T/SP, C] redistribution."""

    @staticmethod
    def forward(ctx, t, world, group):
        ctx.world, ctx.group = world, group
        return _heads_to_seq(t, world, group)

    @staticmethod
    def backward(ctx, grad):
        return _seq_to_heads(grad, ctx.world, ctx.group), None, None


def seq_to_heads(t, world, group):
    return _SeqToHeads.apply(t, world, group)


def heads_to_seq(t, world, group):
    return _HeadsToSeq.apply(t, world, group)


class _RingBoundary(torch.autograd.Function):
    """Hand the last token of a chunk to the next rank (and its gradient back)."""

    @staticmethod
    def forward(ctx, last_token, rank, world, base):
        ctx.rank, ctx.world, ctx.base = rank, world, base
        if world == 1:
            return torch.zeros_like(last_token)
        send_req = None
        if rank < world - 1:
            send_req = dist.isend(last_token.contiguous(), dst=base + rank + 1)
        if rank > 0:
            prev = torch.empty_like(last_token)
            dist.irecv(prev, src=base + rank - 1).wait()
        else:
            prev = torch.zeros_like(last_token)
        if send_req is not None:
            send_req.wait()
        return prev

    @staticmethod
    def backward(ctx, grad_prev):
        rank, world, base = ctx.rank, ctx.world, ctx.base
        if world == 1:
            return grad_prev, None, None, None
        send_req = None
        if rank > 0:
            send_req = dist.isend(grad_prev.contiguous(), dst=base + rank - 1)
        if rank < world - 1:
            out = torch.empty_like(grad_prev)
            dist.irecv(out, src=base + rank + 1).wait()
        else:
            out = torch.zeros_like(grad_prev)
        if send_req is not None:
            send_req.wait()
        return out, None, None, None


def boundary_prev(last_token: torch.Tensor, rank: int, world: int, base: int) -> torch.Tensor:
    return _RingBoundary.apply(last_token, rank, world, base)


# ---------------------------------------------------------------------------
# block / model forward
# ---------------------------------------------------------------------------


def _shifted_mix6(att, x, prev):
    """Run the stock 6-way mix kernel, using ``prev`` as x[t-1] for t=0."""

    # Import lazily so the pure layout helpers can be tested/imported on a CPU.
    from .model import tmix_mix6_bf16_v5

    x_wide = x if prev is None else torch.cat((prev, x), dim=1)
    outs = tmix_mix6_bf16_v5(
        x_wide,
        att.x_r.view(-1),
        att.x_w.view(-1),
        att.x_k.view(-1),
        att.x_v.view(-1),
        att.x_a.view(-1),
        att.x_g.view(-1),
    )
    if prev is None:
        return outs
    return tuple(o[:, 1:] for o in outs)


def tmix_forward_ulysses(att, x, v_first, rank, world, group, base):
    """Sequence-parallel (Ulysses) RWKV time mixer for a token chunk."""

    B, Tl, C = x.shape
    H = att.n_head
    N = att.head_size
    if H % world != 0:
        import math

        suggestion = math.gcd(H, world)
        raise ValueError(
            f"n_head={H} must be divisible by sp_size={world}; "
            f"nearest valid sp_size for this world size is {suggestion} "
            f"(world={world} would then run as sp={suggestion} x dp={world // suggestion})"
        )

    from .model import (
        RWKV7_CLAMPW_CUDA,
        tmix_a_gate_bf16,
        tmix_kk_pre_bf16_v5,
        tmix_lnx_rkvres_xg_bf16_v1,
        tmix_vres_gate_bf16_v1,
    )

    # 1-token context for the time shift, from the previous chunk.  The last
    # token keeps its autograd link so the gradient can travel back to the
    # neighbouring rank's activation.
    prev = boundary_prev(x[:, -1:, :], rank, world, base).to(x.dtype)

    xr, xw, xk, xv, xa, xg = _shifted_mix6(att, x, prev)

    r = att.receptance(xr)
    w = att.w0 + torch.tanh(xw @ att.w1) @ att.w2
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

    # redistribute so this rank owns the full sequence for its head slice
    r_ = seq_to_heads(r, world, group)
    w_ = seq_to_heads(w, world, group)
    k_ = seq_to_heads(k, world, group)
    v_ = seq_to_heads(v, world, group)
    neg_kk_ = seq_to_heads(neg_kk, world, group)
    kka_ = seq_to_heads(kka, world, group)
    g_ = seq_to_heads(g, world, group)
    c = C // world

    mixed = RWKV7_CLAMPW_CUDA(r_, w_, k_, v_, neg_kk_, kka_)

    h0 = rank * (H // world)
    mixed = tmix_lnx_rkvres_xg_bf16_v1(
        mixed,
        r_,
        k_,
        v_,
        att.r_k[h0 : h0 + H // world],
        att.ln_x.weight[rank * c : (rank + 1) * c],
        att.ln_x.bias[rank * c : (rank + 1) * c],
        g_,
    )

    out = att.output(heads_to_seq(mixed, world, group))
    return out, v_first_out


def cmix_forward_ulysses(ffn, x, prev):
    """Channel mixer stays token-parallel; only the time shift crosses ranks."""

    from .fp8 import apply_cmix

    if prev is None:
        return apply_cmix(ffn, x)
    x_wide = torch.cat((prev, x), dim=1)
    out = apply_cmix(ffn, x_wide)
    return out[:, 1:]


def block_forward_ulysses(block, x, v_first, rank, world, group, base):
    if block.layer_id == 0:
        x = block.ln0(x)

    ln1x = block.ln1(x)
    x_attn, v_first = tmix_forward_ulysses(block.att, ln1x, v_first, rank, world, group, base)
    x = x + x_attn

    ln2x = block.ln2(x)
    prev_ffn = boundary_prev(ln2x[:, -1:, :], rank, world, base).to(ln2x.dtype)
    x = x + cmix_forward_ulysses(block.ffn, ln2x, prev_ffn)
    return x, v_first


def features_forward_ulysses(model, idx, rank, world, group, base=0, use_grad_cp=True):
    """Model body for a token chunk, with Ulysses redistribution inside each block."""

    args = model.args
    x = model.emb(idx)
    v_first = torch.empty_like(x)

    for block in model.blocks:
        if use_grad_cp and args.grad_cp == 1 and model.training:
            from torch.utils.checkpoint import checkpoint as _ckpt

            def _run(xx, _block=block, _v_first=v_first):
                return block_forward_ulysses(_block, xx, _v_first, rank, world, group, base)

            x, v_first = _ckpt(_run, x, use_reentrant=False)
        else:
            x, v_first = block_forward_ulysses(block, x, v_first, rank, world, group, base)

    return model.ln_out(x)


_GROUP_CACHE: dict = {}


def _groups_for(world: int, sp_world: int):
    """Process groups of ``sp_world`` consecutive ranks (created lazily).

    Every rank must call ``new_group`` for every group in the same order, so
    this is done for all groups on all ranks.
    """

    key = (world, sp_world)
    if key not in _GROUP_CACHE:
        _GROUP_CACHE[key] = [
            dist.new_group(list(range(i * sp_world, (i + 1) * sp_world)))
            for i in range(world // sp_world)
        ]
    return _GROUP_CACHE[key]


def validate_grid(world: int, sp_world: int, dp_size: int = 0) -> tuple[int, int]:
    """Return ``(sp_world, dp_world)`` or raise with an actionable message."""

    if sp_world < 1:
        raise ValueError(f"sp_size must be >= 1, got {sp_world}")
    if world % sp_world != 0:
        raise ValueError(
            f"sp_size={sp_world} must divide world_size={world} "
            f"(world_size = sp_size * dp_size; e.g. 8 GPUs -> 1x8, 2x4, 4x2, 8x1)"
        )
    dp_world = world // sp_world
    if dp_size and dp_size != dp_world:
        raise ValueError(
            f"sp_size*dp_size ({sp_world}*{dp_size}) does not match world_size={world}"
        )
    return sp_world, dp_world


def resolve_sp_context():
    """(rank inside the SP group, SP size, SP process group, group base rank)."""

    import os

    sp_world = int(os.environ.get("RWKV_SP_SIZE", "1") or 1)
    if sp_world <= 1 or not dist.is_available() or not dist.is_initialized():
        return 0, 1, None, 0
    world = dist.get_world_size()
    rank = dist.get_rank()
    validate_grid(world, sp_world, int(os.environ.get("RWKV_DP_SIZE", "0") or 0))
    if sp_world >= world:
        return rank, world, dist.group.WORLD, 0
    base = (rank // sp_world) * sp_world
    group = _groups_for(world, sp_world)[rank // sp_world]
    return rank - base, sp_world, group, base


def install(model) -> None:
    """Route ``model._forward_features`` through the Ulysses chunked forward.

    Rank/world are resolved at call time, so this can be installed before
    Lightning/DeepSpeed have initialised the process group.
    """

    import os

    def _forward_features(idx):
        rank, world, group, base = resolve_sp_context()
        return features_forward_ulysses(model, idx, rank, world, group, base, use_grad_cp=True)

    model._forward_features = _forward_features
