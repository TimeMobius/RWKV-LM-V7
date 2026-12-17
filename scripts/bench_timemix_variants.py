#!/usr/bin/env python
"""Benchmark / validate the RWKV-7 time-mix kernel variants.

Compares the repo's per-token CUDA kernel against FLA's chunked kernel with the
three tuning modes of ``RWKV_FLA_TUNE`` (default / safe / safe64): wall time for
forward+backward, and how far each variant drifts from the repo kernel.

    CUDA_VISIBLE_DEVICES=0 python scripts/bench_timemix_variants.py
    CUDA_VISIBLE_DEVICES=0 python scripts/bench_timemix_variants.py --tokens 32768 --heads 64

Everything runs on a single GPU with preallocated inputs, so it is cheap enough
to leave running on a shared machine.
"""

from __future__ import annotations

import argparse
import os
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

os.environ.setdefault("RWKV_HEAD_SIZE", "64")
os.environ.setdefault("RWKV_JIT_ON", "0")
os.environ.setdefault("RWKV_MY_TESTING", "x070")
os.environ.setdefault("RWKV_KERNEL", "@rwkv3")
os.environ.setdefault("RWKV_HEAD_L2WRAP_CE_CHUNK", "0")
os.environ.setdefault("RWKV_SFT_MASKED_FUSED_CE_CHUNK", "0")
os.environ.setdefault("TORCH_EXTENSIONS_DIR", os.path.join(REPO, ".torch_extensions"))

import torch  # noqa: E402

from src.model import RWKV7_CLAMPW_CUDA  # noqa: E402
from src import sp_fla  # noqa: E402

W_SCALE = sp_fla.W_SCALE
HEAD = 64


def make_inputs(tokens: int, heads: int, device):
    C = heads * HEAD
    g = torch.Generator(device="cpu").manual_seed(0)

    def rnd(scale=1.0):
        return (torch.randn(1, tokens, C, generator=g) * scale).to(torch.bfloat16).to(device)

    r = rnd(1.0)
    w_raw = (torch.randn(1, tokens, C, generator=g) * 0.5).to(torch.bfloat16).to(device)
    k = rnd(0.5)
    v = rnd(0.5)
    a = (torch.rand(1, tokens, C, generator=g) * 0.5).to(torch.bfloat16).to(device)
    return r, w_raw, k, v, a


def prepared(r, w_raw, k, v, a, heads: int, k_k=0.7, k_a=1.02):
    """The two shared intermediates the model computes before the recurrence."""

    tokens, C = r.shape[1], r.shape[2]
    kk = torch.nn.functional.normalize(k.view(1, tokens, heads, HEAD) * k_k, dim=-1, p=2.0)
    k_mod = k.view(1, tokens, heads, HEAD) * (1 + (a.view(1, tokens, heads, HEAD) - 1) * k_a)
    return kk, k_mod


def stock(r, w_raw, kk, k_mod, v, a):
    y = RWKV7_CLAMPW_CUDA(r, w_raw, k_mod.reshape(1, -1, k_mod.shape[-1] * k_mod.shape[-2]),
                          v, -kk.reshape(1, kk.shape[1], -1), (kk * a.view_as(kk)).reshape(1, kk.shape[1], -1))
    return y


def fla(r, w_raw, kk, k_mod, v, a, heads: int, tune: str):
    os.environ["RWKV_FLA_TUNE"] = tune
    chunk_rwkv7 = sp_fla.get_chunk_rwkv7()
    tokens = r.shape[1]
    log_w = W_SCALE * torch.sigmoid(w_raw.view(1, tokens, heads, HEAD))
    out, _ = chunk_rwkv7(
        r=r.view(1, tokens, heads, HEAD),
        k=k_mod,
        v=v.view(1, tokens, heads, HEAD),
        a=-kk,
        b=kk * a.view(1, tokens, heads, HEAD),
        w=log_w,
        output_final_state=False,
        **sp_fla.fla_tune_kwargs(),
    )
    return out.reshape(1, tokens, heads * HEAD)


def timed(fn, warm=2, iters=3):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    start = time.time()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.time() - start) / iters


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokens", type=int, default=32768)
    parser.add_argument("--heads", type=int, nargs="+", default=[64])
    parser.add_argument("--iters", type=int, default=3)
    args = parser.parse_args()

    device = torch.device("cuda", torch.cuda.current_device())
    torch.cuda.set_device(device)

    for heads in args.heads:
        r, w_raw, k, v, a = make_inputs(args.tokens, heads, device)
        kk, k_mod = prepared(r, w_raw, k, v, a, heads)

        def run_stock():
            ins = [x.detach().requires_grad_(True) for x in (r, w_raw, v, a)]
            kk_ = kk.detach()
            k_mod_ = k_mod.detach()
            y = stock(ins[0], ins[1], kk_, k_mod_, ins[2], ins[3])
            y.backward(torch.ones_like(y))

        ref = None
        base_ms = timed(run_stock, iters=args.iters)
        with torch.no_grad():
            ref = stock(r, w_raw, kk, k_mod, v, a).float()
        print(f"\nT={args.tokens} H={heads}: stock_cuda {base_ms*1000:7.1f} ms   (reference)")
        for tune in ("default", "safe", "safe64"):
            def run_fla(tune=tune):
                ins = [x.detach().requires_grad_(True) for x in (r, w_raw, v, a)]
                y = fla(ins[0], ins[1], kk.detach(), k_mod.detach(), ins[2], ins[3], heads, tune)
                y.backward(torch.ones_like(y))

            ms = timed(run_fla, iters=args.iters)
            with torch.no_grad():
                got = fla(r, w_raw, kk, k_mod, v, a, heads, tune).float()
            rel = (got - ref).abs().max().item() / ref.abs().max().item()
            print(f"  fla/{tune:8s} {ms*1000:7.1f} ms  speedup={base_ms/ms:4.2f}x  max_rel_diff={rel:.2e}")


if __name__ == "__main__":
    main()
