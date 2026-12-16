#!/usr/bin/env python
"""Numerical check for the sequence-parallel WKV kernel.

Two modes:

1. default (single process): compare the stock kernel on the full sequence
   against the sequence-parallel kernel run over 2 and 4 contiguous chunks with
   an explicit state handoff.  Outputs *and* all gradients must match.

2. ``--dist``: two ranks split one sequence in half, exchange the recurrent
   state (forward) and its gradient (backward) over the wire, and rank 0
   compares the assembled result against the single-process reference.

    torchrun --standalone --nproc_per_node 2 scripts/sp_check_wkv.py --dist
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import torch
import torch.distributed as dist
from torch.utils.cpp_extension import load

os.environ.setdefault("RWKV_HEAD_SIZE", "64")
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("TORCH_EXTENSIONS_DIR", os.path.join(REPO, ".torch_extensions"))

from src import rwkv7_sp  # noqa: E402

HEAD_SIZE = 64
CHUNK_LEN = 16
FLAGS = [
    "-res-usage",
    f"-D_N_={HEAD_SIZE}",
    f"-D_CHUNK_LEN_={CHUNK_LEN}",
    "--use_fast_math",
    "-O3",
    "-Xptxas -O3",
    "--extra-device-vectorization",
]

_REF_OP = None


def ref_op():
    """Load the stock (no residual-state) kernel for reference."""

    global _REF_OP
    if _REF_OP is None:
        cwd = os.getcwd()
        os.chdir(REPO)
        try:
            load(
                name="rwkv7_clampw_v3",
                sources=["cuda/rwkv7_clampw_v3_for_h100.cu", "cuda/rwkv7_clampw_v3.cpp"],
                is_python_module=False,
                with_cuda=True,
                verbose=True,
                extra_cuda_cflags=FLAGS,
            )
        finally:
            os.chdir(cwd)
        _REF_OP = torch.ops.rwkv7_clampw_v3
    return _REF_OP


def _as_5d(tensors):
    out = []
    for x in tensors:
        B, T, HN = x.shape
        out.append(x.view(B, T, HN // HEAD_SIZE, HEAD_SIZE).contiguous())
    return out


def ref_forward(r, w, k, v, a, b):
    B, T, HN = r.shape
    H, N = HN // HEAD_SIZE, HEAD_SIZE
    r5, w5, k5, v5, a5, b5 = _as_5d((r, w, k, v, a, b))
    y = torch.empty_like(v5)
    s = torch.empty(B, H, T // CHUNK_LEN, N, N, dtype=torch.float32, device=w.device)
    sa = torch.empty(B, T, H, N, dtype=torch.float32, device=w.device)
    ref_op().forward(r5, w5, k5, v5, a5, b5, y, s, sa)
    return y.view(B, T, HN), (r5, w5, k5, v5, a5, b5, s, sa)


def ref_backward(ctx, dy):
    r5, w5, k5, v5, a5, b5, s, sa = ctx
    B, T, H, N = r5.shape
    dy5 = dy.view(B, T, H, N).contiguous()
    grads = [torch.empty_like(x) for x in (r5, w5, k5, v5, a5, b5)]
    ref_op().backward(r5, w5, k5, v5, a5, b5, dy5, s, sa, *grads)
    return [g.view(B, T, H * N) for g in grads]


def make_inputs(batch, tokens, n_head, device, seed=0):
    """Random but *stable* inputs: the delta-rule recurrence blows up with N(0,1)
    k/v/b, so keep the in-context-learning-rate style scales small (as in a real
    checkpoint after initialization)."""

    g = torch.Generator(device="cpu").manual_seed(seed)
    C = n_head * HEAD_SIZE

    def rnd(scale):
        return (torch.randn(batch, tokens, C, generator=g) * scale).to(torch.bfloat16).to(device)

    r = rnd(1.0)
    w = torch.zeros(batch, tokens, C, dtype=torch.bfloat16, device=device)  # logits -> decay ~0.74
    k = rnd(0.1)
    v = rnd(0.1)
    b = rnd(0.1)
    a = (torch.rand(batch, tokens, C, generator=g) * 0.5).to(torch.bfloat16).to(device)
    return [x.requires_grad_(True) for x in (r, w, k, v, a, b)]


def rel(x, y):
    denom = y.abs().max().clamp_min(1e-12)
    return float((x - y).abs().max() / denom)


def single_process_check(batch=1, tokens=256, n_head=8, parts_list=(2, 4)):
    device = torch.device("cuda", 0)
    inputs = make_inputs(batch, tokens, n_head, device)
    dy = torch.randn(batch, tokens, n_head * HEAD_SIZE, generator=torch.Generator().manual_seed(7))
    dy = dy.to(torch.bfloat16).to(device)

    ref = [x.detach().clone().requires_grad_(True) for x in inputs]
    y_ref, ctx = ref_forward(*ref)
    grads_ref = ref_backward(ctx, dy.detach())
    print(f"[fp] reference: y={tuple(y_ref.shape)} max|y|={float(y_ref.abs().max()):.3e}")
    if not torch.isfinite(y_ref).all():
        print("[fp] reference output is not finite -- test inputs are unstable")
        return False

    ok = True
    for parts in parts_list:
        sp_in = [x.detach().clone().requires_grad_(True) for x in inputs]
        state = rwkv7_sp.zeros_state(batch, n_head, device)
        pieces = []
        for start, end in rwkv7_sp.split_ranges(tokens, parts):
            y_part, state = rwkv7_sp.wkv7_sp(*[x[:, start:end] for x in sp_in], state)
            pieces.append(y_part)
        y_sp = torch.cat(pieces, dim=1)
        (y_sp * dy).sum().backward()

        y_err = rel(y_sp.detach(), y_ref.detach())
        grad_errs = [rel(x.grad, gr) for x, gr in zip(sp_in, grads_ref)]
        good = y_err < 1e-3 and max(grad_errs) < 2e-2
        ok = ok and good
        errs = " ".join(f"d{n}={e:.2e}" for n, e in zip("rwkvab", grad_errs))
        print(f"[fp] parts={parts}  y={y_err:.2e}  {errs}  -> {'OK' if good else 'MISMATCH'}")
    return ok


def distributed_check(batch=1, tokens=256, n_head=8):
    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    assert world == 2, "distributed check expects exactly 2 ranks"
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)

    inputs = make_inputs(batch, tokens, n_head, device)
    dy = torch.randn(batch, tokens, n_head * HEAD_SIZE, generator=torch.Generator().manual_seed(7))
    dy = dy.to(torch.bfloat16).to(device)

    y_ref, grads_ref = None, None
    if rank == 0:
        ref = [x.detach().clone().requires_grad_(True) for x in inputs]
        y_ref, ctx = ref_forward(*ref)
        grads_ref = ref_backward(ctx, dy.detach())

    sp_in = [x.detach().clone().requires_grad_(True) for x in inputs]
    start, end = rwkv7_sp.split_ranges(tokens, world)[rank]

    state = rwkv7_sp.zeros_state(batch, n_head, device)
    if rank > 0:
        state = torch.empty_like(state)
        dist.recv(state, src=rank - 1)
        state.requires_grad_(True)

    y_part, state_out = rwkv7_sp.wkv7_sp(*[x[:, start:end] for x in sp_in], state)
    if rank < world - 1:
        dist.send(state_out.detach().contiguous(), dst=rank + 1)

    # backward: the state gradient flows from the following rank back to us
    dstate_in = None
    if rank < world - 1:
        dstate_in = torch.empty(batch, n_head, HEAD_SIZE, HEAD_SIZE, dtype=torch.float32, device=device)
        dist.recv(dstate_in, src=rank + 1)

    if rank < world - 1:
        torch.autograd.backward([y_part, state_out], [dy[:, start:end], dstate_in])
    else:
        torch.autograd.backward([y_part], [dy[:, start:end]])

    if rank > 0:
        dist.send(state.grad.contiguous(), dst=rank - 1)

    for t in sp_in:
        if t.grad is None:
            t.grad = torch.zeros_like(t)
    gathered = [torch.zeros_like(sp_in[0]) for _ in range(world)]

    ok = True
    y_parts = [torch.zeros(batch, end - start, n_head * HEAD_SIZE, dtype=torch.bfloat16, device=device) for _ in range(world)]
    dist.all_gather(y_parts, y_part.detach())
    total_grads = []
    for idx in range(len(sp_in)):
        dist.all_gather(gathered, sp_in[idx].grad)
        total = gathered[0].clone()
        for g in gathered[1:]:
            total = total + g
        total_grads.append(total)

    if rank == 0:
        y_full = torch.cat([p.detach() for p in y_parts], dim=1)
        y_err = rel(y_full, y_ref.detach())
        grad_errs = [rel(total_grads[i], grads_ref[i]) for i in range(len(sp_in))]
        errs = " ".join(f"d{n}={e:.2e}" for n, e in zip("rwkvab", grad_errs))
        good = y_err < 1e-3 and max(grad_errs) < 2e-2
        ok = good
        print(f"[dist] y={y_err:.2e}  {errs}  -> {'OK' if good else 'MISMATCH'}")

    dist.barrier()
    dist.destroy_process_group()
    return ok


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dist", action="store_true")
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--tokens", type=int, default=256)
    parser.add_argument("--heads", type=int, default=8)
    args = parser.parse_args()

    if args.dist:
        ok = distributed_check(args.batch, args.tokens, args.heads)
    else:
        ok = single_process_check(args.batch, args.tokens, args.heads)
    if not args.dist or not dist.is_initialized():
        print("RESULT:", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
