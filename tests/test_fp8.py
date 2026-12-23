"""CPU fallback and GPU accuracy checks for the native PyTorch FP8 linear path."""

from __future__ import annotations

import copy
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.fp8 import FP8Linear, configure_fp8, fp8_linear_supported


def _metrics(actual, expected):
    a = actual.detach().float()
    b = expected.detach().float()
    return {
        "rel_l2": (a - b).norm().item() / max(b.norm().item(), 1e-30),
        "cosine": F.cosine_similarity(a.flatten(), b.flatten(), dim=0).item(),
    }


def test_fp8_linear_falls_back_to_bf16_on_cpu():
    torch.manual_seed(0)
    x_ref = torch.randn(4, 7, 32, dtype=torch.bfloat16, requires_grad=True)
    x_fp8 = x_ref.detach().clone().requires_grad_(True)
    ref = nn.Linear(32, 48, bias=True).to(torch.bfloat16)
    fp8 = FP8Linear(32, 48, bias=True).to(torch.bfloat16)
    fp8.load_state_dict(ref.state_dict())
    assert not fp8_linear_supported(x_fp8, fp8.weight)
    y_ref = ref(x_ref)
    y_fp8 = fp8(x_fp8)
    assert y_fp8.shape == y_ref.shape == (4, 7, 48)
    assert torch.equal(y_fp8, y_ref)
    y_ref.float().square().mean().backward()
    y_fp8.float().square().mean().backward()
    assert torch.equal(fp8.weight.grad, ref.weight.grad)
    assert torch.equal(fp8.bias.grad, ref.bias.grad)
    assert torch.equal(x_fp8.grad, x_ref.grad)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_fp8_linear_accuracy_gradients_and_shapes():
    from src.fp8 import _FP8LinearFunction

    torch.manual_seed(0)
    dev = torch.device("cuda", torch.cuda.current_device())
    M, K, N = 256, 512, 1024
    x = (torch.randn(M, K, device=dev, dtype=torch.bfloat16) * 0.1).requires_grad_(True)
    dy = torch.randn(M, N, device=dev, dtype=torch.bfloat16) * 0.1
    ref = nn.Linear(K, N, bias=True, device=dev, dtype=torch.bfloat16)
    nn.init.normal_(ref.weight, 0, 0.02)
    nn.init.normal_(ref.bias, 0, 0.02)
    y_ref = ref(x)
    grads_ref = torch.autograd.grad(y_ref, (x, ref.weight, ref.bias), dy, retain_graph=True)

    configure_fp8(backward=True)
    fp8 = FP8Linear(K, N, bias=True).to(device=dev, dtype=torch.bfloat16)
    fp8.load_state_dict(ref.state_dict())
    assert fp8_linear_supported(x, fp8.weight)
    x2 = x.detach().clone().requires_grad_(True)
    y_fp8 = fp8(x2)
    grads_fp8 = torch.autograd.grad(y_fp8, (x2, fp8.weight, fp8.bias), dy)
    assert y_fp8.dtype == torch.bfloat16 and y_fp8.shape == y_ref.shape
    out_m = _metrics(y_fp8, y_ref)
    assert out_m["rel_l2"] < 0.08, out_m
    assert out_m["cosine"] > 0.995, out_m
    for name, a, b in zip(("grad_x", "grad_w", "grad_b"), grads_fp8, grads_ref):
        m = _metrics(a, b)
        assert m["rel_l2"] < 0.10, (name, m)
        assert m["cosine"] > 0.995, (name, m)
    # A 3D input keeps its leading dimensions.
    x3 = x.detach().reshape(8, 32, K)
    assert fp8(x3).shape == (8, 32, N)
    # Restore the default global for any later module construction.
    configure_fp8(backward=True)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_fp8_linear_handles_non_multiple_of_16_rows():
    torch.manual_seed(11)
    dev = torch.device("cuda", torch.cuda.current_device())
    M, K, N = 17, 64, 128
    ref = nn.Linear(K, N, bias=False, device=dev, dtype=torch.bfloat16)
    nn.init.normal_(ref.weight, 0, 0.02)
    configure_fp8(backward=True)
    fp8 = FP8Linear(K, N, bias=False).to(device=dev, dtype=torch.bfloat16)
    fp8.load_state_dict(ref.state_dict())
    x_ref = (torch.randn(M, K, device=dev, dtype=torch.bfloat16) * 0.1).requires_grad_(True)
    x_fp8 = x_ref.detach().clone().requires_grad_(True)
    dy = torch.randn(M, N, device=dev, dtype=torch.bfloat16) * 0.1
    y_ref = ref(x_ref)
    y_fp8 = fp8(x_fp8)
    assert y_fp8.shape == (M, N)
    assert _metrics(y_fp8, y_ref)["rel_l2"] < 0.08
    g_ref = torch.autograd.grad(y_ref, (x_ref, ref.weight), dy)
    g_fp8 = torch.autograd.grad(y_fp8, (x_fp8, fp8.weight), dy)
    for a, b in zip(g_fp8, g_ref):
        assert a.shape == b.shape
        assert _metrics(a, b)["rel_l2"] < 0.10


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_fp8_cmix_and_scope_selection():
    import src.model as model_mod

    dev = torch.device("cuda", torch.cuda.current_device())
    configure_fp8(backward=True)
    args = SimpleNamespace(n_embd=256, n_layer=2, fp8=False, fp8_scope="ffn", fp8_backward=1)
    bf = model_mod.RWKV_CMix_x070(args, 1).to(dev).bfloat16()
    with torch.no_grad():
        bf.value.weight.normal_(0, 0.02)
    fp8_args = copy.deepcopy(args)
    fp8_args.fp8 = True
    fp8 = model_mod.RWKV_CMix_x070(fp8_args, 1).to(dev).bfloat16()
    fp8.load_state_dict(bf.state_dict())
    assert isinstance(fp8.key, FP8Linear) and isinstance(fp8.value, FP8Linear)
    assert isinstance(bf.key, nn.Linear) and not isinstance(bf.key, FP8Linear)

    x = (torch.randn(2, 64, 256, device=dev, dtype=torch.bfloat16) * 0.1).requires_grad_(True)
    dy = torch.randn(2, 64, 256, device=dev, dtype=torch.bfloat16) * 0.1
    y_bf = bf(x)
    g_bf = torch.autograd.grad(y_bf, (x, bf.key.weight, bf.value.weight), dy, retain_graph=True)
    x2 = x.detach().clone().requires_grad_(True)
    y_fp8 = fp8(x2)
    g_fp8 = torch.autograd.grad(y_fp8, (x2, fp8.key.weight, fp8.value.weight), dy)
    out_m = _metrics(y_fp8, y_bf)
    assert out_m["rel_l2"] < 0.12 and out_m["cosine"] > 0.99, out_m
    for name, a, b in zip(("grad_x", "grad_key", "grad_value"), g_fp8, g_bf):
        m = _metrics(a, b)
        assert m["rel_l2"] < 0.12 and m["cosine"] > 0.99, (name, m)

    # ffn-scope leaves the time-mix dense linears in bf16; all-scope converts them.
    tmix_args = SimpleNamespace(
        n_embd=256, n_layer=2, head_size=64, dim_att=256, my_testing="x070",
        fp8=True, fp8_scope="ffn", d_decay_lora=32, d_aaa_lora=32, d_mv_lora=32, d_gate_lora=32,
    )
    tmix_ffn = model_mod.RWKV_Tmix_x070(tmix_args, 1)
    assert not isinstance(tmix_ffn.receptance, FP8Linear)
    tmix_args.fp8_scope = "all"
    tmix_all = model_mod.RWKV_Tmix_x070(tmix_args, 1)
    assert isinstance(tmix_all.receptance, FP8Linear)
    assert isinstance(tmix_all.output, FP8Linear)
