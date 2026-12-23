"""Gloo worker used by ``tests/test_sp_comm.py``.

Checks the Ulysses autograd exchange and the one-token shift boundary across
real process groups, including two SP subgroups whose base rank is non-zero.
Run with ``torchrun --nproc_per_node 4 tests/sp_comm_worker.py``.
"""

import os

import torch
import torch.distributed as dist


WORLD = int(os.environ["WORLD_SIZE"])
RANK = int(os.environ["RANK"])


def arange_like(shape, start=0.0):
    n = int(torch.tensor(shape).prod().item())
    return torch.arange(n, dtype=torch.float32).reshape(shape) + start


def main():
    dist.init_process_group("gloo")
    try:
        from src.sp_ulysses import boundary_prev, heads_to_seq, resolve_sp_context, seq_to_heads

        # 1) boundary_prev with a single SP=4 group at base=0.
        sp = 4
        local = arange_like((4,), 10.0 * RANK + 1).requires_grad_()
        prev = boundary_prev(local, RANK, sp, 0)
        expected_prev = torch.zeros(4) if RANK == 0 else arange_like((4,), 10.0 * (RANK - 1) + 1)
        assert torch.equal(prev, expected_prev), (RANK, prev, expected_prev)
        (prev * float(100 + RANK)).sum().backward()
        expected_grad = torch.zeros(4) if RANK == sp - 1 else torch.full((4,), 100.0 + RANK + 1)
        assert torch.equal(local.grad, expected_grad), ("boundary-grad", RANK, local.grad, expected_grad)
        if RANK == 0:
            print("PASS boundary_prev forward/backward SP=4 base=0", flush=True)

        # 2) boundary_prev with two SP=2 subgroups: ranks (0,1) and (2,3).
        sp2 = 2
        base = (RANK // sp2) * sp2
        in_group = RANK - base
        x = torch.full((3,), float(RANK + 1), requires_grad=True)
        p = boundary_prev(x, in_group, sp2, base)
        exp = torch.zeros(3) if in_group == 0 else torch.full((3,), float(base + in_group))
        assert torch.equal(p, exp), ("subgroup-fwd", RANK, p, exp)
        (p * float(10 + RANK)).sum().backward()
        exp_grad = torch.zeros(3) if in_group == sp2 - 1 else torch.full((3,), float(10 + RANK + 1))
        assert torch.equal(x.grad, exp_grad), ("subgroup-bwd", RANK, x.grad, exp_grad)
        if RANK == 0:
            print("PASS boundary_prev subgroup base=0/2 forward/backward", flush=True)

        # 3) Differentiable all-to-all with B=2 and DP=2 x SP=2.
        os.environ["RWKV_SP_SIZE"] = "2"
        os.environ["RWKV_DP_SIZE"] = "2"
        # The DP env var has no effect on the mapping check; base is derived
        # from the global rank and must match the subgroup constructed above.
        r, s, group, b = resolve_sp_context()
        assert (s, b, r) == (2, base, in_group), (r, s, b, base, in_group)

        B, Tl, C = 2, 3, 8
        T = Tl * s
        full = arange_like((B, T, C), start=1000.0 * (b + 1))
        inp = full[:, r * Tl : (r + 1) * Tl, :].clone().requires_grad_()
        h = seq_to_heads(inp, s, group)
        c = C // s
        expected_h = full[:, :, r * c : (r + 1) * c]
        assert torch.equal(h, expected_h), ("seq2heads", RANK)

        # Backward of seq_to_heads with a rank-specific output cotangent.
        w0 = torch.arange(1, h.numel() + 1, dtype=torch.float32).reshape(h.shape)
        (h * (w0 + 17.0 * RANK)).sum().backward()
        expected_grad = torch.cat(
            [w0[:, r * Tl : (r + 1) * Tl, :] + 17.0 * (b + j) for j in range(s)], dim=2
        )
        assert torch.allclose(inp.grad, expected_grad), ("seq2heads-grad", RANK)

        # Round trip and its backward must be the identity.
        inp2 = full[:, r * Tl : (r + 1) * Tl, :].clone().requires_grad_()
        roundtrip = heads_to_seq(seq_to_heads(inp2, s, group), s, group)
        assert torch.equal(roundtrip, inp2), ("roundtrip", RANK)
        gout = torch.arange(roundtrip.numel(), dtype=torch.float32).reshape(roundtrip.shape) + 5.0 * RANK
        roundtrip.backward(gout)
        assert torch.equal(inp2.grad, gout), ("roundtrip-grad", RANK)

        # Independent HeadsToSeq forward/backward direction.
        inp3 = full[:, r * Tl : (r + 1) * Tl, :].clone().requires_grad_()
        h0 = seq_to_heads(inp3.detach().contiguous(), s, group).requires_grad_()
        back = heads_to_seq(h0, s, group)
        assert torch.equal(back, inp3.detach()), ("heads2seq", RANK)
        w0out = torch.arange(back.numel(), dtype=torch.float32).reshape(back.shape)
        back.backward(w0out + 3.0 * RANK)
        exp_hgrad = torch.cat(
            [(w0out + 3.0 * (b + j))[:, :, r * c : (r + 1) * c] for j in range(s)], dim=1
        )
        assert torch.equal(h0.grad, exp_hgrad), ("heads2seq-grad", RANK)

        dist.barrier()
        if RANK == 0:
            print("PASS _SeqToHeads/_HeadsToSeq forward/backward, B=2, SP=2 subgroups base=0/2", flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
