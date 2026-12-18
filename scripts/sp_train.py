#!/usr/bin/env python
"""End-to-end sequence-parallel SFT training for RWKV-7 (research entry point).

The sequence is cut into ``sp_world`` contiguous chunks; rank ``r`` owns chunk
``r``.  A chunk needs three things from the previous chunk, all of which are
exchanged explicitly:

* the per-layer WKV recurrent state  (``cuda/rwkv7_clampw_v3_sp_*``),
* the one-token time-shift context for the time mixer (``ln1(x)``),
* the one-token time-shift context for the channel mixer (``ln2(x)``).

The forward is therefore a chain (rank 0 -> rank N-1) and the backward runs in
reverse (rank N-1 -> rank 0).  Gradients that have to cross a chunk boundary are
injected into the receiving rank's loss as a linear term
``<packed_output, incoming_grad>``, so a single ``loss.backward()`` per rank is
still enough.

Two modes:

    # sequence-parallel, 2 ranks
    torchrun --nproc_per_node 2 scripts/sp_train.py --sp 2 --ctx-len 32768 ...

    # single-process reference (same document, whole sequence)
    python scripts/sp_train.py --sp 1 --ctx-len 32768 ...

The two must produce the same loss (and, in fp32, the same gradients).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from types import SimpleNamespace

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

os.environ.setdefault("RWKV_HEAD_SIZE", "64")
os.environ.setdefault("RWKV_MY_TESTING", "x070")
os.environ.setdefault("RWKV_KERNEL", "@rwkv3")
os.environ.setdefault("RWKV_JIT_ON", "0")
os.environ.setdefault("RWKV_HEAD_L2WRAP_CE_CHUNK", "0")
os.environ.setdefault("TORCH_EXTENSIONS_DIR", os.path.join(REPO, ".torch_extensions"))
# optional: point at a different flash-linear-attention checkout
_fla_path = os.environ.get("RWKV_FLA_PATH", "")
if _fla_path and os.path.isdir(_fla_path):
    sys.path.insert(0, _fla_path)

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402

from src.binidx import MMapIndexedDataset  # noqa: E402

HEAD_SIZE = 64


def build_args(ns: argparse.Namespace) -> SimpleNamespace:
    dim_att = ns.dim_att or ns.n_embd
    dim_ffn = ns.dim_ffn or int((ns.n_embd * 3.5) // 32 * 32)
    return SimpleNamespace(
        n_layer=ns.n_layer,
        n_embd=ns.n_embd,
        dim_att=dim_att,
        dim_ffn=dim_ffn,
        vocab_size=ns.vocab_size,
        head_size=HEAD_SIZE,
        d_decay_lora=ns.d_decay_lora,
        d_aaa_lora=ns.d_aaa_lora,
        d_mv_lora=ns.d_mv_lora,
        d_gate_lora=ns.d_gate_lora,
        grad_cp=ns.grad_cp,
        weight_decay=0.0,
        lr_init=ns.lr,
        betas=(0.9, 0.99),
        adam_eps=1e-18,
        my_testing="x070",
        ctx_len=ns.ctx_len,
        micro_bsz=1,
    )


def build_model(args: SimpleNamespace, checkpoint: str, device: torch.device, seed: int):
    from src.model import RWKV

    torch.manual_seed(seed)
    np.random.seed(seed)
    model = RWKV(args)
    if checkpoint:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
        state = {k.removeprefix("_forward_module."): v for k, v in state.items()}
        missing, unexpected = model.load_state_dict(state, strict=False)
        if missing:
            print(f"[sp] WARNING missing keys: {len(missing)} e.g. {missing[:3]}", flush=True)
        if unexpected:
            print(f"[sp] WARNING unexpected keys: {len(unexpected)} e.g. {unexpected[:3]}", flush=True)
    model = model.to(dtype=torch.bfloat16)
    model = model.to(device)
    return model


def load_doc(prefix: str, doc_index: int, ctx_len: int, pad_id: int = 65532, token_offset: int = 0):
    data = MMapIndexedDataset(prefix)
    mask_data = MMapIndexedDataset(prefix + ".mask")
    tokens = data[int(doc_index)].astype(np.int64)
    mask = mask_data[int(doc_index)].astype(np.int64)
    if token_offset:
        tokens = tokens[token_offset:]
        mask = mask[token_offset:]
    req = ctx_len + 1
    if len(tokens) > req:
        # test harness: take a contiguous prefix instead of failing
        tokens = tokens[:req]
        mask = mask[:req]
    if len(tokens) < req:
        pad = req - len(tokens)
        tokens = np.concatenate([tokens, np.full(pad, pad_id, dtype=np.int64)])
        mask = np.concatenate([mask, np.zeros(pad, dtype=np.int64)])
    return tokens, mask


# ---------------------------------------------------------------------------
# payload packing (one flat buffer per group keeps the exchange to 3 messages)
# ---------------------------------------------------------------------------


def pack(tensors):
    return torch.cat([t.reshape(-1) for t in tensors]).contiguous()


def unpack(buffer, n_layer, shape):
    per = int(np.prod(shape))
    return [buffer[i * per : (i + 1) * per].view(shape) for i in range(n_layer)]


def send_group(tensors, dst):
    dist.send(pack(tensors), dst=dst)


def recv_group(n_layer, shape, dtype, device, src, requires_grad=False):
    n = int(np.prod(shape)) * n_layer
    buf = torch.empty(n, dtype=dtype, device=device)
    dist.recv(buf, src=src)
    if requires_grad:
        buf.requires_grad_(True)
    return unpack(buf, n_layer, shape), buf


# ---------------------------------------------------------------------------
# training step
# ---------------------------------------------------------------------------


class OffloadAdam:
    """fp32 master weights + Adam states on the CPU (DeepSpeedCPUAdam)."""

    def __init__(self, params, lr, betas, eps, weight_decay=0.0):
        from deepspeed.ops.adam import DeepSpeedCPUAdam

        self.gpu_params = [p for p in params if p.requires_grad]
        self.cpu_params = [p.detach().float().cpu().requires_grad_(True) for p in self.gpu_params]
        self.opt = DeepSpeedCPUAdam(
            [{"params": self.cpu_params, "weight_decay": weight_decay}],
            lr=lr,
            betas=betas,
            eps=eps,
            bias_correction=True,
            adamw_mode=weight_decay > 0,
        )

    def zero_grad(self):
        for p in self.gpu_params:
            p.grad = None

    def step(self):
        for cpu_p, gpu_p in zip(self.cpu_params, self.gpu_params):
            if gpu_p.grad is None:
                cpu_p.grad = torch.zeros_like(cpu_p)
            else:
                cpu_p.grad = gpu_p.grad.detach().float().cpu()
        self.opt.step()
        for cpu_p, gpu_p in zip(self.cpu_params, self.gpu_params):
            gpu_p.data.copy_(cpu_p.data.to(dtype=gpu_p.dtype))
            cpu_p.grad = None


def grad_norm(params):
    total = torch.zeros((), dtype=torch.float64, device="cuda")
    for p in params:
        if p.grad is not None:
            total += p.grad.detach().float().pow(2).sum(dtype=torch.float64)
    return float(total.sqrt().item())


def run(args):
    sp_world = args.sp
    dist_world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    if dist_world != sp_world:
        raise SystemExit(f"WORLD_SIZE={dist_world} must equal --sp={sp_world}")
    if sp_world > 1:
        dist.init_process_group("nccl")
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)

    model_args = build_args(args)
    model = build_model(model_args, args.load_model, device, args.seed)
    model.train()


    from src import sp_model
    from src.model import head_masked_cross_entropy_cuda

    sp_model.install(model)

    n_layer = len(model.blocks)
    n_head = model_args.dim_att // HEAD_SIZE
    state_shape = (1, n_head, HEAD_SIZE, HEAD_SIZE)
    boundary_shape = (1, 1, model_args.n_embd)

    params = list(model.parameters())
    optim = None
    if not args.no_step:
        optim = OffloadAdam(params, args.lr, (0.9, 0.99), 1e-18)

    tokens, loss_mask = load_doc(args.data_file, args.doc, args.ctx_len, token_offset=args.token_offset)
    chunk = args.ctx_len // sp_world
    start, end = rank * chunk, (rank + 1) * chunk

    x = torch.tensor(tokens[start:end], dtype=torch.long, device=device).unsqueeze(0)
    y = torch.tensor(tokens[start + 1 : end + 1], dtype=torch.long, device=device).unsqueeze(0)
    m = torch.tensor(loss_mask[start + 1 : end + 1], dtype=torch.float32, device=device).unsqueeze(0)

    log = []
    for step in range(args.steps):
        t0 = time.time()
        local_count = m.detach().sum()
        global_count = local_count.clone()
        token_scale = None  # filled in after the forward chain (see below)

        if sp_world == 1:
            # ---- single-process reference ----------------------------------
            if args.tmix == "fla":
                from src import sp_fla

                hidden = sp_fla.features_forward_fla(
                    model, x, 0, 1, None, use_grad_cp=args.grad_cp
                )
            else:
                hidden, _, _, _ = sp_model.features_forward(
                    model, x, None, None, None, use_grad_cp=args.grad_cp
                )
            loss_norm = head_masked_cross_entropy_cuda(hidden, model.head.weight, y, m, args.fused_ce_chunk)
            loss = loss_norm
            loss.backward()
            out_state_buf = out_att_buf = out_ffn_buf = None
        elif args.sp_mode in ("ulysses", "fla"):
            # ---- every rank works on its own tokens at every layer ---------
            dist.all_reduce(global_count, op=dist.ReduceOp.SUM)
            token_scale = local_count / global_count.clamp_min(1.0)

            if args.sp_mode == "fla":
                from src import sp_fla

                hidden = sp_fla.features_forward_fla(
                    model, x, rank, sp_world, dist.group.WORLD, use_grad_cp=args.grad_cp
                )
            else:
                from src import sp_ulysses

                hidden = sp_ulysses.features_forward_ulysses(
                    model, x, rank, sp_world, dist.group.WORLD, use_grad_cp=args.grad_cp
                )
            if float(local_count) > 0:
                loss_norm = head_masked_cross_entropy_cuda(hidden, model.head.weight, y, m, args.fused_ce_chunk)
                loss = loss_norm * token_scale
            else:
                loss = hidden.float().sum() * 0.0
            loss.backward()
            out_state_buf = out_att_buf = out_ffn_buf = None
        else:
            # ---- forward chain ---------------------------------------------
            if rank == 0:
                # the first chunk starts from a zero recurrent state and a
                # zero time-shift context (the SP kernel must still run so the
                # outgoing state exists for the next chunk)
                states_in = [
                    torch.zeros(state_shape, dtype=torch.float32, device=device) for _ in range(n_layer)
                ]
                prevs_att = [
                    torch.zeros(boundary_shape, dtype=torch.bfloat16, device=device) for _ in range(n_layer)
                ]
                prevs_ffn = [
                    torch.zeros(boundary_shape, dtype=torch.bfloat16, device=device) for _ in range(n_layer)
                ]
                in_state_buf = in_att_buf = in_ffn_buf = None
            else:
                states_in, in_state_buf = recv_group(n_layer, state_shape, torch.float32, device, rank - 1, True)
                prevs_att, in_att_buf = recv_group(n_layer, boundary_shape, torch.bfloat16, device, rank - 1, True)
                prevs_ffn, in_ffn_buf = recv_group(n_layer, boundary_shape, torch.bfloat16, device, rank - 1, True)

            hidden, states_out, att_b, ffn_b = sp_model.features_forward(
                model, x, states_in, prevs_att, prevs_ffn, use_grad_cp=args.grad_cp
            )

            out_state_buf = out_att_buf = out_ffn_buf = None
            if rank < sp_world - 1:
                out_state_buf = pack(states_out)
                out_att_buf = pack(att_b)
                out_ffn_buf = pack(ffn_b)
                dist.send(out_state_buf.detach(), dst=rank + 1)
                dist.send(out_att_buf.detach(), dst=rank + 1)
                dist.send(out_ffn_buf.detach(), dst=rank + 1)

            # ---- loss ------------------------------------------------------
            # The token-count reduction is a collective, so it must happen only
            # after this rank has handed its payload to the next rank.
            dist.all_reduce(global_count, op=dist.ReduceOp.SUM)
            token_scale = local_count / global_count.clamp_min(1.0)
            if float(local_count) > 0:
                loss_norm = head_masked_cross_entropy_cuda(hidden, model.head.weight, y, m, args.fused_ce_chunk)
                loss = loss_norm * token_scale
            else:
                # this chunk carries no supervised token (prompt-only); keep the
                # graph alive so the boundary gradient still reaches it
                loss = hidden.float().sum() * 0.0

            # ---- backward --------------------------------------------------
            if rank == sp_world - 1:
                loss.backward()
            else:
                g_state = torch.empty_like(out_state_buf)
                g_att = torch.empty_like(out_att_buf)
                g_ffn = torch.empty_like(out_ffn_buf)
                dist.recv(g_state, src=rank + 1)
                dist.recv(g_att, src=rank + 1)
                dist.recv(g_ffn, src=rank + 1)
                extra = (
                    (out_state_buf * g_state).sum()
                    + (out_att_buf.float() * g_att.float()).sum()
                    + (out_ffn_buf.float() * g_ffn.float()).sum()
                )
                (loss + extra).backward()

            if rank > 0:
                dist.send(in_state_buf.grad.contiguous(), dst=rank - 1)
                dist.send(in_att_buf.grad.contiguous(), dst=rank - 1)
                dist.send(in_ffn_buf.grad.contiguous(), dst=rank - 1)


        # ---- gradient reduction (all SP modes) ---------------------------
        # Every rank must enter the same number of collectives: chunks that
        # carry no supervised token have no gradient for e.g. the head.
        if sp_world > 1:
            for p in params:
                if p.grad is None:
                    p.grad = torch.zeros_like(p)
                dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)

        gn = grad_norm(params)
        if optim is not None:
            optim.step()
            optim.zero_grad()

        peak = torch.cuda.max_memory_allocated() / 1e9
        loss_value = float(loss.detach())
        if sp_world > 1:
            loss_t = loss.detach().clone()
            dist.all_reduce(loss_t, op=dist.ReduceOp.SUM)
            loss_value = float(loss_t)
        if rank == 0:
            print(
                f"[sp] step {step} loss_norm={loss_value:.6f} grad_norm={gn:.6f} "
                f"time={time.time() - t0:.1f}s tokens={int(local_count.item())} peak_gpu={peak:.1f}GB",
                flush=True,
            )
            log.append({"step": step, "loss": loss_value, "grad_norm": gn, "peak_gpu_gb": peak})

        if sp_world > 1:
            dist.barrier()

    if rank == 0:
        if args.save_model:
            torch.save({k: v for k, v in model.state_dict().items()}, args.save_model)
            print(f"[sp] saved model to {args.save_model}", flush=True)
        print("[sp] DONE " + json.dumps(log), flush=True)
    if sp_world > 1:
        dist.destroy_process_group()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sp", type=int, default=1, help="sequence-parallel ranks (== world size)")
    p.add_argument("--tmix", choices=["stock", "fla"], default="stock",
                   help="time-mix kernel for the single-process path")
    p.add_argument("--sp-mode", choices=["chain", "ulysses", "fla"], default="chain",
                   help="chain = sequential chunk handoff (state passing); ulysses = parallel head-split")
    p.add_argument("--data-file", required=True, help="binidx prefix (expects .bin/.idx/.mask.*)")
    p.add_argument("--doc", type=int, default=0)
    p.add_argument("--token-offset", type=int, default=0)
    p.add_argument("--ctx-len", type=int, default=32768)
    p.add_argument("--steps", type=int, default=1)
    p.add_argument("--load-model", default="")
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--lr", type=float, default=0.0)
    p.add_argument("--no-step", action="store_true", help="backward only (no optimizer)")
    p.add_argument("--save-model", default="", help="write the final bf16 state dict (rank 0)")
    p.add_argument("--grad-cp", type=int, default=1)
    p.add_argument("--fused-ce-chunk", type=int, default=4096)
    p.add_argument("--n-layer", type=int, default=61)
    p.add_argument("--n-embd", type=int, default=4096)
    p.add_argument("--dim-att", type=int, default=0)
    p.add_argument("--dim-ffn", type=int, default=0)
    p.add_argument("--vocab-size", type=int, default=65536)
    p.add_argument("--d-decay-lora", type=int, default=192)
    p.add_argument("--d-aaa-lora", type=int, default=192)
    p.add_argument("--d-mv-lora", type=int, default=128)
    p.add_argument("--d-gate-lora", type=int, default=384)
    args = p.parse_args()

    os.environ["RWKV_SFT_MASKED_FUSED_CE_CHUNK"] = str(args.fused_ce_chunk)
    run(args)


if __name__ == "__main__":
    main()
