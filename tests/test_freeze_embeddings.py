"""Tests for freezing the input embedding and/or output lm_head."""

from __future__ import annotations

import copy
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

CUDA_REQUIRED = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def _import_rwkv_helpers():
    import os

    os.environ.setdefault("RWKV_HEAD_SIZE", "64")
    os.environ.setdefault("RWKV_JIT_ON", "0")
    os.environ.setdefault("RWKV_MY_TESTING", "x070")
    os.environ.setdefault("RWKV_KERNEL", "@rwkv3")
    os.environ.setdefault("RWKV_HEAD_L2WRAP_CE_CHUNK", "0")
    os.environ.setdefault("RWKV_SFT_MASKED_FUSED_CE_CHUNK", "0")
    os.environ.setdefault("RWKV_FLOAT_MODE", "bf16")
    from src.model import build_optimizer_param_groups, freeze_model_embedding_and_head, RWKV

    return RWKV, freeze_model_embedding_and_head, build_optimizer_param_groups


def test_freeze_flags_exclude_exact_parameters_from_optimizer_groups():
    from src.freeze import build_optimizer_param_groups as build_groups
    from src.freeze import freeze_model_embedding_and_head as freeze
    toy = nn.Module()
    toy.emb = nn.Embedding(16, 8)
    toy.head = nn.Linear(8, 16, bias=False)
    toy.other = nn.Linear(8, 8, bias=False)
    args = SimpleNamespace(weight_decay=0.1)

    assert freeze(toy, emb=True, head=False) == ["emb.weight"]
    assert not toy.emb.weight.requires_grad
    assert toy.head.weight.requires_grad and toy.other.weight.requires_grad
    groups, _, _, _ = build_groups(toy, args)
    group_ids = {id(p) for group in groups for p in group["params"]}
    assert id(toy.emb.weight) not in group_ids
    assert id(toy.head.weight) in group_ids and id(toy.other.weight) in group_ids

    assert freeze(toy, emb=False, head=True) == ["head.weight"]
    groups, _, _, _ = build_groups(toy, args)
    group_ids = {id(p) for group in groups for p in group["params"]}
    assert id(toy.head.weight) not in group_ids
    assert id(toy.other.weight) in group_ids


@CUDA_REQUIRED
def test_freeze_embeddings_preserves_forward_loss_and_other_gradients():
    RWKV, freeze, _ = _import_rwkv_helpers()
    args = SimpleNamespace(
        n_layer=2, n_embd=256, dim_att=256, dim_ffn=1024, head_size=64,
        vocab_size=128, d_decay_lora=32, d_aaa_lora=32, d_mv_lora=16,
        d_gate_lora=64, my_testing="x070", grad_cp=0, ctx_len=64,
        fp8=False, fp8_scope="ffn", fp8_backward=1, weight_decay=0.1,
    )
    torch.manual_seed(7)
    base = RWKV(args).to(device="cuda", dtype=torch.bfloat16).train()
    frozen = copy.deepcopy(base)
    assert freeze(frozen, emb=True, head=True) == ["emb.weight", "head.weight"]
    assert not frozen.emb.weight.requires_grad and not frozen.head.weight.requires_grad
    assert all(p.requires_grad for n, p in frozen.named_parameters()
               if n not in ("emb.weight", "head.weight"))

    ids = torch.randint(0, args.vocab_size, (1, args.ctx_len), device="cuda", dtype=torch.long)
    base_logits = base(ids)
    frozen_logits = frozen(ids)
    torch.testing.assert_close(frozen_logits, base_logits, atol=0.0, rtol=0.0)
    base_loss = base_logits.float().square().mean()
    frozen_loss = frozen_logits.float().square().mean()
    torch.testing.assert_close(frozen_loss, base_loss, atol=0.0, rtol=0.0)
    base_loss.backward()
    frozen_loss.backward()

    base_named = dict(base.named_parameters())
    compared = 0
    for name, parameter in frozen.named_parameters():
        if name in ("emb.weight", "head.weight"):
            assert parameter.grad is None
        elif base_named[name].grad is None:
            # Some randomly initialized, zero-value RWKV projections are unused
            # by this one-layer path; both variants must agree they have no grad.
            assert parameter.grad is None, name
        else:
            assert parameter.grad is not None, name
            torch.testing.assert_close(parameter.grad, base_named[name].grad, atol=0.0, rtol=0.0)
            compared += 1
    assert compared > 0

    emb_before = frozen.emb.weight.detach().clone()
    head_before = frozen.head.weight.detach().clone()
    optimizer = torch.optim.SGD([p for p in frozen.parameters() if p.requires_grad], lr=0.01)
    optimizer.step()
    assert torch.equal(frozen.emb.weight, emb_before)
    assert torch.equal(frozen.head.weight, head_before)
    assert any(not torch.equal(p, base_named[n]) for n, p in frozen.named_parameters()
               if p.requires_grad and p.dtype.is_floating_point)
