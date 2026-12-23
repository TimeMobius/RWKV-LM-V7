"""Tests for the 28B Qwen4-RWKV distill profile and its SFT data path."""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from src.distill_model import (
    DEFAULT_DISTILL_MODEL_DIR,
    apply_distill_profile,
    load_distill_config,
    materialize_meta_model,
    prepare_distill_state_dict,
    resolve_distill_model_dir,
)
from src.sft_binidx import MMapIndexedDataset, build_binidx_dataset

MODEL_DIR = Path(
    os.environ.get("RWKV_TEST_DISTILL_MODEL_DIR") or DEFAULT_DISTILL_MODEL_DIR
)
requires_model = pytest.mark.skipif(
    not (MODEL_DIR / "rwkv_config.json").is_file(),
    reason=f"28B distill model directory is unavailable: {MODEL_DIR}",
)


def _write_fake_model(tmp_path: Path, **overrides) -> Path:
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    config = {
        "model_family": "rwkv7",
        "checkpoint_format": "rwkv-lm-state-dict",
        "weights_file": "rwkv_state_dict.pth",
        "num_layers": 88,
        "hidden_size": 5120,
        "num_attention_heads": 80,
        "head_size": 64,
        "ffn_hidden_size": 17408,
        "D_AAA_LORA": 192,
        "D_DECAY_LORA": 192,
        "D_GATE_LORA": 352,
        "D_MV_LORA": 128,
        "vocab_size": 248320,
        "training_sequence_length": 4096,
        "eos_token_id": 248046,
        "pad_token_id": 248044,
    }
    config.update(overrides)
    (model_dir / "rwkv_config.json").write_text(json.dumps(config))
    (model_dir / "rwkv_state_dict.pth").write_bytes(b"placeholder")
    return model_dir


def test_data_cli_distill_switch_uses_configured_default(monkeypatch):
    from data.make_sft_binidx import build_arg_parser

    monkeypatch.delenv("RWKV_DISTILL_MODEL_DIR", raising=False)
    args = build_arg_parser().parse_args(["sample.jsonl", "--distill"])
    assert args.distill == DEFAULT_DISTILL_MODEL_DIR
    assert args.ctx_len is None


def test_apply_distill_profile_sets_28b_architecture_from_config(tmp_path):
    model_dir = _write_fake_model(tmp_path)
    args = SimpleNamespace(
        distill=str(model_dir), n_layer=6, n_embd=512, dim_att=0, dim_ffn=0,
        head_size=64, vocab_size=0, d_decay_lora=0, d_aaa_lora=0,
        d_mv_lora=0, d_gate_lora=0, ctx_len=None, sft_pad_token_id=None,
        load_model="",
    )
    config = apply_distill_profile(args)
    assert config["num_layers"] == 88
    assert (args.n_layer, args.n_embd, args.dim_att, args.dim_ffn) == (88, 5120, 5120, 17408)
    assert args.cmix_hidden_size == 17408
    assert (args.head_size, args.vocab_size) == (64, 248320)
    assert (args.d_decay_lora, args.d_aaa_lora, args.d_mv_lora, args.d_gate_lora) == (192, 192, 128, 352)
    assert args.ctx_len == 4096
    assert args.sft_pad_token_id == 248044
    assert args.load_model == str(model_dir / "rwkv_state_dict.pth")
    assert args.distill_model_dir == str(model_dir.resolve())


def test_apply_distill_profile_respects_explicit_ctx_pad_and_checkpoint(tmp_path):
    model_dir = _write_fake_model(tmp_path)
    args = SimpleNamespace(
        distill=str(model_dir), n_layer=0, n_embd=0, dim_att=0, dim_ffn=0,
        head_size=64, vocab_size=0, d_decay_lora=0, d_aaa_lora=0,
        d_mv_lora=0, d_gate_lora=0, ctx_len=2048, sft_pad_token_id=7,
        load_model="/some/resume.pth",
    )
    apply_distill_profile(args)
    assert args.ctx_len == 2048
    assert args.sft_pad_token_id == 7
    assert args.load_model == "/some/resume.pth"


def test_distill_config_rejects_mismatched_head_product(tmp_path):
    model_dir = _write_fake_model(tmp_path, num_attention_heads=79)
    with pytest.raises(ValueError, match="must equal hidden_size"):
        load_distill_config(model_dir)
    assert resolve_distill_model_dir(None) is None
    with pytest.raises(FileNotFoundError, match="does not exist"):
        resolve_distill_model_dir(str(tmp_path / "missing"))


def test_missing_layer0_value_residual_slots_use_mv_shapes():
    config = {"hidden_size": 8, "D_MV_LORA": 3}
    state = {
        f"blocks.0.att.a{i}": torch.ones(1, 1, 8, dtype=torch.bfloat16) for i in range(3)
    }
    state["blocks.1.att.v0"] = torch.tensor([9.0])
    prepare_distill_state_dict(state, config)
    assert state["blocks.0.att.v0"].shape == (1, 1, 8)
    assert state["blocks.0.att.v1"].shape == (8, 3)
    assert state["blocks.0.att.v2"].shape == (3, 8)
    assert not state["blocks.0.att.v1"].any() and not state["blocks.0.att.v2"].any()
    assert state["blocks.1.att.v0"].item() == 9.0


def test_materialize_meta_model_allocates_cpu_bf16():
    import torch.nn as nn

    with torch.device("meta"):
        model = nn.Sequential(nn.Linear(4, 8), nn.LayerNorm(8))
    assert all(parameter.is_meta for parameter in model.parameters())
    materialize_meta_model(model, device="cpu", dtype=torch.bfloat16)
    assert all(not parameter.is_meta for parameter in model.parameters())
    assert all(parameter.dtype == torch.bfloat16 for parameter in model.parameters())
    assert all(not buffer.is_meta for buffer in model.buffers())
    x = torch.randn(2, 4, dtype=torch.bfloat16)
    assert model(x).shape == (2, 8)


@requires_model
def test_qwen4_tokenizer_metadata_and_chat_mask():
    from src.qwen4_sft import encode_qwen4_record, load_qwen4_sft_tokenizer

    tokenizer = load_qwen4_sft_tokenizer(str(MODEL_DIR))
    assert tokenizer.vocab_size == 248320
    assert tokenizer.eos_token_id == 248046
    assert tokenizer.pad_token_id == 248044
    assert tokenizer.encode("<|endoftext|>") == [248044]

    record = {
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "你好"},
            {"role": "assistant", "reasoning_content": "思考", "content": "回答"},
        ]
    }
    encoded = encode_qwen4_record(record, tokenizer)
    rendered = tokenizer.apply_chat_template(record["messages"], tokenize=False)
    assert encoded.input_ids == tokenizer.encode(rendered)
    assert len(encoded.input_ids) == len(encoded.loss_mask)
    assert any(token > 65535 for token in encoded.input_ids)
    assert any(token == 248046 for token in encoded.input_ids)

    # Header and system/user are context; the assistant body (think text,
    # closing </think>, answer, final <|im_end|>) is supervised.
    start = encoded.input_ids.index(248068)  # <think>
    end = max(i for i, token in enumerate(encoded.input_ids) if token == 248046)
    assert all(mask == 0 for mask in encoded.loss_mask[:start])
    assert all(mask == 1 for mask in encoded.loss_mask[start:end + 1])
    assert encoded.loss_mask[-1] == 0  # trailing newline after <|im_end|>


@requires_model
def test_qwen4_inline_think_matches_explicit_reasoning_content():
    from src.qwen4_sft import encode_qwen4_record, load_qwen4_sft_tokenizer

    tokenizer = load_qwen4_sft_tokenizer(str(MODEL_DIR))
    inline = {
        "messages": [
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": "<think>abc</think>answer"},
        ]
    }
    explicit = {
        "messages": [
            {"role": "user", "content": "q"},
            {"role": "assistant", "reasoning_content": "abc", "content": "answer"},
        ]
    }
    a = encode_qwen4_record(inline, tokenizer)
    b = encode_qwen4_record(explicit, tokenizer)
    assert a == b
    with pytest.raises(ValueError, match="Conflicting"):
        encode_qwen4_record(
            {"messages": [
                {"role": "user", "content": "q"},
                {"role": "assistant", "reasoning_content": "other", "content": "<think>abc</think>answer"},
            ]},
            tokenizer,
        )


@requires_model
def test_qwen4_multiturn_and_tool_mask():
    from src.qwen4_sft import encode_qwen4_record, load_qwen4_sft_tokenizer

    tokenizer = load_qwen4_sft_tokenizer(str(MODEL_DIR))
    record = {
        "messages": [
            {"role": "user", "content": "第一问"},
            {"role": "assistant", "content": "第一答"},
            {"role": "user", "content": "第二问"},
            {
                "role": "assistant",
                "tool_calls": [{"id": "call_1", "type": "function", "function": {
                    "name": "lookup", "arguments": '{"x": 1}'}}],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "结果"},
            {"role": "assistant", "content": "最终答案"},
        ]
    }
    encoded = encode_qwen4_record(record, tokenizer)
    normalized = copy.deepcopy(record)
    normalized["messages"][3]["tool_calls"][0]["function"]["arguments"] = {"x": 1}
    rendered = tokenizer.apply_chat_template(normalized["messages"], tokenize=False)
    assert encoded.input_ids == tokenizer.encode(rendered)
    assert sum(encoded.loss_mask) > 0
    # The two non-final assistant replies also have supervised tokens; the
    # first user prompt is context.
    rendered_prefix = rendered.split("<|im_start|>assistant\n", 1)[0]
    prefix_len = len(tokenizer.encode(rendered_prefix))
    assert all(mask == 0 for mask in encoded.loss_mask[:prefix_len])


@requires_model
def test_qwen4_text_only_rows_are_supervised_and_expanded_losslessly():
    from src.qwen4_sft import encode_qwen4_record, expand_qwen4_text_sources, load_qwen4_sft_tokenizer
    from src.sft_binidx import JsonlSourceLine

    tokenizer = load_qwen4_sft_tokenizer(str(MODEL_DIR))
    encoded = encode_qwen4_record({"text": "你好，世界"}, tokenizer)
    assert encoded.input_ids == tokenizer.encode("你好，世界")
    assert encoded.loss_mask == [1] * len(encoded.input_ids)
    with pytest.raises(ValueError, match="Ambiguous"):
        encode_qwen4_record({"messages": [{"role": "user", "content": "x"}], "text": "x"}, tokenizer)

    long_text = "你好世界。" * 30
    source = JsonlSourceLine(
        text=json.dumps({"text": long_text}, ensure_ascii=False),
        source_path="synthetic.jsonl", line_number=1,
    )
    chunks = expand_qwen4_text_sources([source], tokenizer, max_tokens=8)
    assert len(chunks) > 1
    texts = []
    for chunk in chunks:
        payload = json.loads(chunk.text)
        texts.append(payload["_qwen4_text"])
        ids = tokenizer.encode(payload["_qwen4_text"])
        assert 1 <= len(ids) <= 8
        encoded_chunk = encode_qwen4_record(payload, tokenizer)
        assert encoded_chunk.loss_mask == [1] * len(ids)
    assert "".join(texts) == long_text


@requires_model
def test_qwen4_binidx_dataset_uses_int32_tokens_and_mask(tmp_path, monkeypatch):
    from src.qwen4_sft import encode_qwen4_record, load_qwen4_sft_tokenizer

    tokenizer = load_qwen4_sft_tokenizer(str(MODEL_DIR))
    records = [
        {"messages": [{"role": "user", "content": "你好"}, {"role": "assistant", "content": "你好"}]},
        {"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "reasoning_content": "r", "content": "a"}]},
        {"text": "这是一段预训练回放文本。"},
    ]
    source = tmp_path / "sft.jsonl"
    source.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8")
    monkeypatch.setenv("RWKV_SFT_DISTILL_MODEL_DIR", str(MODEL_DIR))
    prefix = str(tmp_path / "out")
    stats = build_binidx_dataset(
        [str(source)],
        output_prefix=prefix,
        vocab_path=str(MODEL_DIR / "tokenizer.json"),
        template_path=str(MODEL_DIR / "chat_template.jinja"),
        n_epoch=1,
        seed=1,
        pad_length=96,
        num_workers=1,
        shuffle=False,
    )
    assert stats["documents"] == 3
    tokens = MMapIndexedDataset(prefix)
    masks = MMapIndexedDataset(prefix + ".mask")
    assert np.dtype(tokens._index.dtype) == np.int32
    assert len(tokens) == 3 and len(masks) == 3
    for i, record in enumerate(records):
        encoded = encode_qwen4_record(record, tokenizer)
        ids = np.asarray(tokens[i])
        mask = np.asarray(masks[i])
        assert ids.dtype == np.int32
        assert ids[:len(encoded.input_ids)].tolist() == encoded.input_ids
        assert mask[:len(encoded.loss_mask)].tolist() == encoded.loss_mask
        assert np.all(ids[len(encoded.input_ids):] == 248044)
        assert np.all(mask[len(encoded.loss_mask):] == 0)
        assert int(mask.sum()) == int(sum(encoded.loss_mask))
    assert any(int(np.asarray(tokens[i]).max()) > 65535 for i in range(len(tokens)))
