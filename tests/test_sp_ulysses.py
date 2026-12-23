"""Regression tests for Ulysses-style sequence parallelism (``src/sp_ulysses.py``).

The layout maths is checked without any distributed setup by simulating
``all_to_all_single`` in pure PyTorch; the end-to-end equivalence against a
single-process reference is a CUDA smoke test gated by an environment variable
(the same pattern as ``tests/test_sft_cuda_smoke.py``).
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
import torch

# ``src.model`` needs these before it is imported (the kernels are JIT loaded).
os.environ.setdefault("RWKV_HEAD_SIZE", "64")
os.environ.setdefault("RWKV_JIT_ON", "0")
os.environ.setdefault("RWKV_MY_TESTING", "x070")
os.environ.setdefault("RWKV_KERNEL", "@rwkv3")
os.environ.setdefault("RWKV_HEAD_L2WRAP_CE_CHUNK", "0")
os.environ.setdefault("RWKV_SFT_MASKED_FUSED_CE_CHUNK", "0")
os.environ.setdefault("TORCH_EXTENSIONS_DIR", str(Path(__file__).resolve().parents[1] / ".torch_extensions"))

from src import sp_ulysses  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def _simulate_all_to_all(send_list):
    """Pure-torch ``all_to_all_single``: ``recv[r][src] == send[src][r]``."""

    world = len(send_list)
    return [torch.stack([send_list[src][r] for src in range(world)]) for r in range(world)]


@pytest.mark.parametrize("world", [2, 4])
def test_seq_to_heads_layout(world: int) -> None:
    torch.manual_seed(0)
    batch, tokens_local, channels = 2, 8, 4 * world
    chunks = [torch.randn(batch, tokens_local, channels) for _ in range(world)]

    sends = [sp_ulysses._seq_to_heads_send(chunk, world) for chunk in chunks]
    assert sends[0].shape == (world, batch, tokens_local, channels // world)

    recvs = _simulate_all_to_all(sends)
    c = channels // world
    for rank in range(world):
        got = sp_ulysses._seq_to_heads_recv(recvs[rank], batch)
        expected = torch.cat([chunks[src][:, :, rank * c : (rank + 1) * c] for src in range(world)], dim=1)
        assert got.shape == (batch, tokens_local * world, c)
        assert torch.equal(got, expected)


@pytest.mark.parametrize("world", [2, 4])
def test_heads_to_seq_layout(world: int) -> None:
    torch.manual_seed(1)
    batch, tokens, c = 2, 16, 3
    head_slices = [torch.randn(batch, tokens, c) for _ in range(world)]

    sends = [sp_ulysses._heads_to_seq_send(slice_, world) for slice_ in head_slices]
    assert sends[0].shape == (world, batch, tokens // world, c)

    recvs = _simulate_all_to_all(sends)
    per_rank_tokens = tokens // world
    for rank in range(world):
        got = sp_ulysses._heads_to_seq_recv(recvs[rank])
        expected = torch.cat(
            [head_slices[src][:, rank * per_rank_tokens : (rank + 1) * per_rank_tokens, :] for src in range(world)],
            dim=2,
        )
        assert got.shape == (batch, per_rank_tokens, c * world)
        assert torch.equal(got, expected)


@pytest.mark.parametrize("world", [2, 4])
def test_roundtrip_returns_original_chunks(world: int) -> None:
    torch.manual_seed(2)
    batch, tokens_local, channels = 1, 6, 8 * world
    chunks = [torch.randn(batch, tokens_local, channels) for _ in range(world)]

    sends = [sp_ulysses._seq_to_heads_send(chunk, world) for chunk in chunks]
    heads = [sp_ulysses._seq_to_heads_recv(recv, batch) for recv in _simulate_all_to_all(sends)]

    sends2 = [sp_ulysses._heads_to_seq_send(head, world) for head in heads]
    back = [sp_ulysses._heads_to_seq_recv(recv) for recv in _simulate_all_to_all(sends2)]

    for rank in range(world):
        assert torch.equal(back[rank], chunks[rank])


def test_tmix_rejects_heads_not_divisible_by_sp_before_model_import() -> None:
    from types import SimpleNamespace

    att = SimpleNamespace(n_head=4, head_size=64)
    x = torch.empty((1, 8, 256))
    with pytest.raises(ValueError, match="n_head=4 must be divisible by sp_size=3"):
        sp_ulysses.tmix_forward_ulysses(att, x, torch.empty_like(x), 0, 3, None, 0)


def test_validate_grid_accepts_any_factorisation() -> None:
    # 8 GPUs: every sp x dp split of the world is a legal grid
    assert sp_ulysses.validate_grid(8, 1) == (1, 8)
    assert sp_ulysses.validate_grid(8, 2) == (2, 4)
    assert sp_ulysses.validate_grid(8, 4) == (4, 2)
    assert sp_ulysses.validate_grid(8, 8) == (8, 1)
    # 16 GPUs, 6 GPUs, prime world sizes
    assert sp_ulysses.validate_grid(16, 4) == (4, 4)
    assert sp_ulysses.validate_grid(6, 3) == (3, 2)
    assert sp_ulysses.validate_grid(7, 7) == (7, 1)


def test_validate_grid_rejects_bad_split() -> None:
    with pytest.raises(ValueError, match="must divide world_size"):
        sp_ulysses.validate_grid(8, 3)
    with pytest.raises(ValueError, match="does not match world_size"):
        sp_ulysses.validate_grid(8, 4, 3)
    with pytest.raises(ValueError, match="must be >= 1"):
        sp_ulysses.validate_grid(8, 0)


def _run(cmd, env_extra=None):
    env = os.environ.copy()
    if env_extra:
        env.update(env_extra)
    return subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, env=env)


def _loss_of(stdout: str) -> float:
    match = re.search(r"loss_norm=([0-9.]+)", stdout)
    assert match, stdout[-2000:]
    return float(match.group(1))


@pytest.mark.skipif(
    os.environ.get("RWKV_RUN_SP_ULYSSES_SMOKE") != "1",
    reason="set RWKV_RUN_SP_ULYSSES_SMOKE=1 to run the 2-GPU sequence-parallel smoke test",
)
def test_ulysses_matches_single_process_smoke(tmp_path) -> None:
    """A tiny 2-layer model must give the exact same loss with and without SP."""

    data = Path("/mnt/data/Datasets/sweep/ctx32768/SFT_sweep")
    if not data.with_suffix(".bin").exists():
        pytest.skip(f"missing SFT binidx fixture at {data}")

    common = [
        "--data-file", str(data),
        "--doc", "5",
        "--token-offset", "28500",
        "--ctx-len", "1024",
        "--steps", "1",
        "--no-step",
        "--n-layer", "2",
        "--n-embd", "256",
        "--dim-ffn", "1024",
        "--d-decay-lora", "32",
        "--d-aaa-lora", "32",
        "--d-mv-lora", "32",
        "--d-gate-lora", "32",
        "--grad-cp", "1",
    ]

    reference = _run([sys.executable, "scripts/sp_train.py", "--sp", "1", *common])
    assert reference.returncode == 0, reference.stderr[-4000:]
    ref_loss = _loss_of(reference.stdout)

    parallel = _run(
        [
            sys.executable, "-m", "torch.distributed.run", "--standalone",
            "--nproc_per_node", "2", "--master_port", "29601",
            "scripts/sp_train.py", "--sp", "2", "--sp-mode", "ulysses", *common,
        ]
    )
    assert parallel.returncode == 0, parallel.stderr[-4000:]
    sp_loss = _loss_of(parallel.stdout)

    assert sp_loss == pytest.approx(ref_loss, rel=1e-6), (ref_loss, sp_loss)
