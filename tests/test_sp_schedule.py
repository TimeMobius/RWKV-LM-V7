"""Pure-Python checks for SFT batch/epoch accounting under sequence parallelism."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

import train


def _sft_args(*, world: int, sp: int, micro: int, accumulation: int, epoch_steps: int):
    return SimpleNamespace(
        data_type="sft_binidx",
        data_file="unused",
        real_bsz=world * micro,
        micro_bsz=micro,
        sp_size=sp,
        accumulate_grad_batches=accumulation,
        epoch_steps=epoch_steps,
        epoch_count=3,
        sft_eval_tail_ratio=0.0,
        sft_eval_tail_docs=0,
        sft_eval_include_in_train=0,
        sft_one_pass=0,
        sft_one_pass_documents=0,
        sft_eval_tail_documents=0,
    )


@pytest.mark.parametrize(
    ("world", "sp", "micro", "accumulation", "epoch_steps"),
    [
        (8, 1, 1, 1, 100),
        (8, 2, 1, 1, 100),
        (8, 4, 2, 3, 17),
        (8, 8, 1, 2, 100),
        (16, 4, 2, 2, 23),
    ],
)
def test_sft_schedule_counts_independent_documents(
    world: int, sp: int, micro: int, accumulation: int, epoch_steps: int
) -> None:
    args = _sft_args(
        world=world,
        sp=sp,
        micro=micro,
        accumulation=accumulation,
        epoch_steps=epoch_steps,
    )
    train.configure_batch_sizes(args)
    train.configure_samples_per_epoch(args)

    independent_micro = (world // sp) * micro
    assert args.effective_bsz == independent_micro * accumulation
    assert args.samples_per_epoch == epoch_steps * independent_micro * accumulation


def test_non_sft_schedule_is_unchanged() -> None:
    args = SimpleNamespace(
        data_type="binidx",
        real_bsz=8,
        micro_bsz=1,
        sp_size=4,
        accumulate_grad_batches=2,
        epoch_steps=100,
    )
    train.configure_batch_sizes(args)
    train.configure_samples_per_epoch(args)
    assert args.effective_bsz == 8
    assert args.samples_per_epoch == 800


def test_sft_one_pass_covers_all_documents_under_sp(monkeypatch) -> None:
    monkeypatch.setattr(train, "count_binidx_documents", lambda _prefix: 80)
    args = _sft_args(world=8, sp=4, micro=1, accumulation=2, epoch_steps=1)
    args.sft_one_pass = 1

    train.configure_batch_sizes(args)
    train.configure_sft_one_pass(args)
    train.configure_samples_per_epoch(args)

    assert args.effective_bsz == 4  # DP=2 x micro=1 x accumulation=2
    assert args.epoch_steps == 20
    assert args.epoch_count == 1
    assert args.epoch_steps * args.effective_bsz == 80
    assert args.samples_per_epoch == 80


def test_sft_schedule_rejects_sp_not_dividing_world() -> None:
    args = _sft_args(world=6, sp=4, micro=2, accumulation=1, epoch_steps=10)
    with pytest.raises(ValueError, match="must divide world_size=6"):
        train.configure_batch_sizes(args)
