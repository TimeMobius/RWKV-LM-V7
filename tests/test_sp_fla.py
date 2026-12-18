"""Regression tests for the FLA chunked + context-parallel SP path (``src/sp_fla.py``).

The FLA path must stay numerically equivalent to the repo's own CUDA kernel
(within bf16 rounding) and to a single-process run.  If ``fla`` (>= the version
with ``fla.ops.cp``) is not installed these tests skip instead of failing.
"""

from __future__ import annotations

import importlib.util
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
import torch

os.environ.setdefault("RWKV_HEAD_SIZE", "64")
os.environ.setdefault("RWKV_JIT_ON", "0")
os.environ.setdefault("RWKV_MY_TESTING", "x070")
os.environ.setdefault("RWKV_KERNEL", "@rwkv3")
os.environ.setdefault("RWKV_HEAD_L2WRAP_CE_CHUNK", "0")
os.environ.setdefault("RWKV_SFT_MASKED_FUSED_CE_CHUNK", "0")
os.environ.setdefault("TORCH_EXTENSIONS_DIR", str(Path(__file__).resolve().parents[1] / ".torch_extensions"))

ROOT = Path(__file__).resolve().parents[1]

_HAS_FLA_CP = (
    importlib.util.find_spec("fla") is not None
    and importlib.util.find_spec("fla.ops.cp") is not None
)


def _require_fla_cp():
    if not _HAS_FLA_CP:
        pytest.skip("fla with fla.ops.cp is not installed")


def test_w_scale_matches_cuda_kernel() -> None:
    """The decay constant is duplicated in the CUDA kernel and in sp_fla."""

    from src import sp_fla

    source = (ROOT / "cuda" / "rwkv7_clampw_v3_for_h100.cu").read_text()
    match = re.search(r"W_SCALE\s*=\s*(-?[0-9]+\.[0-9]+)f", source)
    assert match, "could not find W_SCALE in the CUDA kernel"
    assert float(match.group(1)) == pytest.approx(sp_fla.W_SCALE, rel=0, abs=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_fla_matches_stock_kernel_tiny() -> None:
    """Same recurrence, two implementations: they must agree to ~1 bf16 ULP."""

    _require_fla_cp()
    from src.model import RWKV7_CLAMPW_CUDA
    from fla.ops.rwkv7 import chunk_rwkv7

    torch.cuda.set_device(torch.cuda.current_device())
    dev = torch.device("cuda", torch.cuda.current_device())
    H, K, T, k_k, k_a = 1, 64, 64, 0.7, 1.02
    g = torch.Generator(device="cpu").manual_seed(3)

    def rnd(scale=1.0):
        return (torch.randn(1, T, K, generator=g) * scale).to(torch.bfloat16)

    r, kraw, v = rnd(1.0), rnd(0.5), rnd(0.5)
    a_sig = (torch.rand(1, T, K, generator=g) * 0.5).to(torch.bfloat16)
    w_raw = (torch.randn(1, T, K, generator=g) * 0.5).to(torch.bfloat16)
    kk = torch.nn.functional.normalize(kraw.view(1, T, H, K) * k_k, dim=-1, p=2.0)
    k_mod = kraw.view(1, T, H, K) * (1 + (a_sig.view(1, T, H, K) - 1) * k_a)

    # the repo kernel takes the *raw* w logits and applies the soft clamp itself
    y_stock = RWKV7_CLAMPW_CUDA(
        r.to(dev), w_raw.to(dev), k_mod.view(1, T, K).to(dev), v.to(dev),
        -kk.view(1, T, K).to(dev), (kk * a_sig.view(1, T, H, K)).view(1, T, K).to(dev),
    ).float()

    from src.sp_fla import W_SCALE

    log_w = W_SCALE * torch.sigmoid(w_raw.view(1, T, H, K))
    out, _ = chunk_rwkv7(
        r=r.view(1, T, H, K).to(dev),
        k=k_mod.to(dev),
        v=v.view(1, T, H, K).to(dev),
        a=-kk.to(dev),
        b=(kk * a_sig.view(1, T, H, K)).to(dev),
        w=log_w.to(dev),
        output_final_state=False,
    )
    y_fla = out.reshape(1, T, K).float()

    rel = (y_stock - y_fla).abs().max().item() / y_stock.abs().max().item()
    # 1 bf16 ULP is 2**-8 = 3.9e-3; allow a couple of them
    assert rel < 1e-2, rel


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_fla_kernel_gradients_match() -> None:
    """The *backward* of the FLA kernel must match the stock kernel.

    The forward-only check above (and the tiny model) can pass while the
    time-mix backward is broken, so gradients through r/k/v/a/b are compared
    directly.
    """

    _require_fla_cp()
    from src.model import RWKV7_CLAMPW_CUDA
    from fla.ops.rwkv7 import chunk_rwkv7
    from src.sp_fla import W_SCALE

    dev = torch.device("cuda", torch.cuda.current_device())
    torch.cuda.set_device(dev)
    T, H, K = 1024, 2, 64
    C = H * K
    gen = torch.Generator(device="cpu").manual_seed(0)

    base = {
        "r": (torch.randn(1, T, C, generator=gen)).to(torch.bfloat16).to(dev),
        "k": (torch.randn(1, T, C, generator=gen) * 0.5).to(torch.bfloat16).to(dev),
        "v": (torch.randn(1, T, C, generator=gen) * 0.5).to(torch.bfloat16).to(dev),
        "a": (torch.rand(1, T, C, generator=gen) * 0.5).to(torch.bfloat16).to(dev),
        "w": (torch.randn(1, T, C, generator=gen) * 0.5).to(torch.bfloat16).to(dev),
    }
    dy = torch.randn(1, T, C, generator=gen).to(torch.bfloat16).to(dev)

    def grads(use_fla):
        ins = {k: t.detach().clone().requires_grad_(True) for k, t in base.items()}
        kk = torch.nn.functional.normalize(ins["k"].view(1, T, H, K) * 0.7, dim=-1, p=2.0)
        k_mod = ins["k"].view(1, T, H, K) * (1 + (ins["a"].view(1, T, H, K) - 1) * 1.02)
        if use_fla:
            out, _ = chunk_rwkv7(
                r=ins["r"].view(1, T, H, K), k=k_mod, v=ins["v"].view(1, T, H, K),
                a=-kk, b=kk * ins["a"].view(1, T, H, K),
                w=W_SCALE * torch.sigmoid(ins["w"].view(1, T, H, K)),
                output_final_state=False,
            )
            y = out.reshape(1, T, C)
        else:
            y = RWKV7_CLAMPW_CUDA(
                ins["r"], ins["w"], k_mod.view(1, T, C), ins["v"],
                -kk.view(1, T, C), (kk * ins["a"].view(1, T, H, K)).view(1, T, C),
            )
        (y.float() * dy.float()).sum().backward()
        return {k: t.grad.float().norm().item() for k, t in ins.items()}

    stock, fla = grads(False), grads(True)
    for name in base:
        assert fla[name] == pytest.approx(stock[name], rel=1e-3), (name, stock[name], fla[name])


def _run(cmd, env_extra=None):
    env = os.environ.copy()
    if env_extra:
        env.update(env_extra)
    return subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, env=env)


def _loss_of(stdout: str) -> float:
    match = re.search(r"loss_norm=([-0-9.]+)", stdout)
    assert match, stdout[-2000:]
    return float(match.group(1))


@pytest.mark.skipif(
    os.environ.get("RWKV_RUN_SP_FLA_SMOKE") != "1",
    reason="set RWKV_RUN_SP_FLA_SMOKE=1 to run the 2-GPU FLA sequence-parallel smoke test",
)
def test_fla_path_matches_reference_smoke() -> None:
    """Tiny model: the FLA+CP path must reproduce the single-process loss."""

    _require_fla_cp()
    data = Path("/mnt/data/Datasets/sweep/ctx32768/SFT_sweep")
    if not data.with_suffix(".bin").exists():
        pytest.skip(f"missing SFT binidx fixture at {data}")

    common = [
        "--data-file", str(data), "--doc", "5", "--token-offset", "28500",
        "--ctx-len", "1024", "--steps", "1", "--no-step",
        "--n-layer", "2", "--n-embd", "256", "--dim-ffn", "1024",
        "--d-decay-lora", "32", "--d-aaa-lora", "32", "--d-mv-lora", "32", "--d-gate-lora", "32",
        "--grad-cp", "1",
    ]
    reference = _run([sys.executable, "scripts/sp_train.py", "--sp", "1", *common])
    assert reference.returncode == 0, reference.stderr[-4000:]
    ref_loss = _loss_of(reference.stdout)

    parallel = _run([
        sys.executable, "-m", "torch.distributed.run", "--standalone",
        "--nproc_per_node", "2", "--master_port", "29602",
        "scripts/sp_train.py", "--sp", "2", "--sp-mode", "fla", *common,
    ])
    assert parallel.returncode == 0, parallel.stderr[-4000:]
    sp_loss = _loss_of(parallel.stdout)

    assert sp_loss == pytest.approx(ref_loss, rel=1e-3), (ref_loss, sp_loss)
