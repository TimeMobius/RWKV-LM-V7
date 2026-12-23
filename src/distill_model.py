"""Profile selection and checkpoint essentials for the exported 28B Qwen4-RWKV SFT model.

The exported directory contains a native ``rwkv_state_dict.pth`` (the same
naming/layout as :class:`src.model.RWKV`) and ``rwkv_config.json``.  The
existing 13B SFT model remains the default; ``--distill`` opts into this profile.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

DEFAULT_DISTILL_MODEL_DIR = (
    "/hikscale/models/XiaoKe/28b-distill-ctx4096-qwen4-2026-12-06-pth/sft/iter_0212500"
)

_REQUIRED_CONFIG_KEYS = (
    "model_family",
    "checkpoint_format",
    "num_layers",
    "hidden_size",
    "num_attention_heads",
    "head_size",
    "ffn_hidden_size",
    "D_AAA_LORA",
    "D_DECAY_LORA",
    "D_GATE_LORA",
    "D_MV_LORA",
    "vocab_size",
    "training_sequence_length",
)


def resolve_distill_model_dir(value: str | os.PathLike | None = None) -> Path | None:
    """Resolve an explicit model directory or the environment default.

    ``None``/empty means the legacy 13B profile.  A path to ``rwkv_config.json``
    or to the weights file is accepted as a convenience.
    """

    raw = value if value else os.environ.get("RWKV_DISTILL_MODEL_DIR", "")
    if not raw:
        return None
    path = Path(str(raw)).expanduser().resolve()
    if path.is_file():
        if path.name == "rwkv_config.json":
            path = path.parent
        elif path.name in ("rwkv_state_dict.pth", "config.json"):
            path = path.parent
        else:
            raise ValueError(
                f"distill model path must be a directory, rwkv_config.json, or rwkv_state_dict.pth, got {path}"
            )
    if not path.is_dir():
        raise FileNotFoundError(f"distill model directory does not exist: {path}")
    if not (path / "rwkv_config.json").is_file():
        raise FileNotFoundError(f"missing rwkv_config.json in distill model directory: {path}")
    return path


def load_distill_config(model_dir: str | os.PathLike) -> dict:
    """Load and validate the exported RWKV/Qwen4 configuration."""

    path = Path(model_dir).expanduser().resolve()
    if path.is_file():
        path = path.parent
    config_path = path / "rwkv_config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"missing rwkv_config.json: {config_path}")
    with config_path.open("r", encoding="utf-8") as f:
        config = json.load(f)
    if not isinstance(config, dict):
        raise ValueError(f"rwkv_config.json must contain an object: {config_path}")
    missing = [key for key in _REQUIRED_CONFIG_KEYS if key not in config]
    if missing:
        raise ValueError(f"rwkv_config.json is missing keys {missing}: {config_path}")
    if config["model_family"] != "rwkv7":
        raise ValueError(f"unsupported model_family={config['model_family']!r}; expected 'rwkv7'")
    if config["checkpoint_format"] != "rwkv-lm-state-dict":
        raise ValueError(
            f"unsupported checkpoint_format={config['checkpoint_format']!r}; "
            "expected 'rwkv-lm-state-dict'"
        )
    integer_keys = (
        "num_layers", "hidden_size", "num_attention_heads", "head_size",
        "ffn_hidden_size", "D_AAA_LORA", "D_DECAY_LORA", "D_GATE_LORA",
        "D_MV_LORA", "vocab_size", "training_sequence_length",
    )
    for key in integer_keys:
        value = config[key]
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"rwkv_config.json field {key} must be a positive integer, got {value!r}")
    if config["num_attention_heads"] * config["head_size"] != config["hidden_size"]:
        raise ValueError(
            "num_attention_heads * head_size must equal hidden_size "
            f"({config['num_attention_heads']} * {config['head_size']} != {config['hidden_size']})"
        )
    weights_name = config.get("weights_file", "rwkv_state_dict.pth")
    weights_path = path / weights_name
    if not weights_path.is_file():
        raise FileNotFoundError(f"missing RWKV weights file: {weights_path}")
    return config


def apply_distill_profile(args, model_dir=None) -> dict | None:
    """Apply the exported 28B profile to train.py arguments in-place.

    Architecture/vocabulary values always come from ``rwkv_config.json``: a
    different shape cannot load the exported state dict.  The context length
    and pad token are taken from the config only when the caller left the CLI
    defaults unset; explicit user flags still win.
    """

    path = resolve_distill_model_dir(model_dir if model_dir is not None else getattr(args, "distill", None))
    if path is None:
        return None
    config = load_distill_config(path)
    args.distill = str(path)
    args.distill_model_dir = str(path)
    args.distill_config = config
    args.n_layer = int(config["num_layers"])
    args.n_embd = int(config["hidden_size"])
    args.dim_att = int(config["num_attention_heads"] * config["head_size"])
    args.dim_ffn = int(config["ffn_hidden_size"])
    args.cmix_hidden_size = int(config["ffn_hidden_size"])
    args.head_size = int(config["head_size"])
    args.vocab_size = int(config["vocab_size"])
    args.d_decay_lora = int(config["D_DECAY_LORA"])
    args.d_aaa_lora = int(config["D_AAA_LORA"])
    args.d_mv_lora = int(config["D_MV_LORA"])
    args.d_gate_lora = int(config["D_GATE_LORA"])
    if getattr(args, "ctx_len", None) is None:
        args.ctx_len = int(config["training_sequence_length"])
    if getattr(args, "sft_pad_token_id", None) is None:
        args.sft_pad_token_id = int(config.get("pad_token_id", 248044))
    args.eos_token_id = int(config.get("eos_token_id", 248046))
    if not getattr(args, "load_model", ""):
        args.load_model = str(path / config.get("weights_file", "rwkv_state_dict.pth"))
    if int(getattr(args, "sft_masked_fused_ce_chunk", 0) or 0) > 0:
        raise ValueError(
            "sft_masked_fused_ce_chunk uses head_l2wrap_ce_v4, which only supports "
            "vocab=65536; the distill profile has vocab=%d. Use "
            "--sft_masked_fused_ce_chunk 0 (full-logits masked CE)." % int(config["vocab_size"])
        )
    return config


def prepare_distill_state_dict(state_dict: dict, config: dict | None = None) -> dict:
    """Fill the unused layer-0 value-residual slots for strict loading.

    The exported state dict omits ``blocks.0.att.v{0,1,2}`` because layer 0
    never applies the value residual.  The 12B/``src.model.py`` module still
    registers those Parameters, so strict loading needs zero placeholders with
    the model's real shapes (MV rank is 128 for the 28B export, different from
    the A-gate rank).  Layer 0's forward never reads them.
    """

    missing = [f"blocks.0.att.v{i}" for i in ("0", "1", "2") if f"blocks.0.att.v{i}" not in state_dict]
    if not missing:
        return state_dict
    if config is not None and "D_MV_LORA" in config and "hidden_size" in config:
        c = int(config["hidden_size"])
        rank = int(config["D_MV_LORA"])
        v1_shape, v2_shape, v0_shape = (c, rank), (rank, c), (1, 1, c)
    elif "blocks.1.att.v1" in state_dict and "blocks.1.att.v2" in state_dict:
        v1_shape = tuple(state_dict["blocks.1.att.v1"].shape)
        v2_shape = tuple(state_dict["blocks.1.att.v2"].shape)
        v0_shape = tuple(state_dict["blocks.0.att.a0"].shape)
    else:
        # Best effort for tiny synthetic state dicts without a second layer.
        v1_shape = tuple(state_dict["blocks.0.att.a1"].shape)
        v2_shape = tuple(state_dict["blocks.0.att.a2"].shape)
        v0_shape = tuple(state_dict["blocks.0.att.a0"].shape)
    ref = state_dict["blocks.0.att.a0"]
    for name, shape in (("v0", v0_shape), ("v1", v1_shape), ("v2", v2_shape)):
        key = f"blocks.0.att.{name}"
        if key not in state_dict:
            import torch

            state_dict[key] = torch.zeros(shape, dtype=ref.dtype, device=ref.device)
    return state_dict

def materialize_meta_model(module, *, device="cpu", dtype=None):
    """Allocate real parameters/buffers for a meta-constructed model.

    This avoids instantiating a 28B fp32 CPU copy on every rank (about 112 GB
    per rank) before DeepSpeed ZeRO-3 shards/offloads it.  The 28B checkpoint
    is bf16, so parameters are materialized directly as bf16.
    """

    import torch
    from torch import nn

    if dtype is None:
        dtype = torch.bfloat16
    device = torch.device(device)

    def visit(child):
        for name, parameter in list(child._parameters.items()):
            if parameter is not None and parameter.is_meta:
                child._parameters[name] = nn.Parameter(
                    torch.empty(parameter.shape, device=device, dtype=dtype),
                    requires_grad=parameter.requires_grad,
                )
        for name, buffer in list(child._buffers.items()):
            if buffer is not None and buffer.is_meta:
                buffer_dtype = dtype if buffer.is_floating_point() else buffer.dtype
                child._buffers[name] = torch.empty(
                    buffer.shape, device=device, dtype=buffer_dtype
                )
        for grandchild in child.children():
            visit(grandchild)

    visit(module)
    return module
