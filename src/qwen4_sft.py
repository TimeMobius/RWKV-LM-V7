"""Qwen4 Fast tokenizer and chat-mask support for the exported 28B SFT profile.

The 13B path uses the repo's byte-level vocab ``TRIE_TOKENIZER`` and a custom
chat renderer.  The exported 28B model was trained with Qwen4's Fast tokenizer
and Jinja chat template.  This module adapts both without changing the default
13B behavior.

Supervision follows the original Megatron data path: every assistant turn body
(the text after the ``assistant\\n`` header, including think tags and the final
``<|im_end|>``) is trainable; system/user/tool text and all turn headers are
context.  Inline ``<think>...</think>`` content is split into
``reasoning_content`` so the Qwen4 template renders one think block.
"""

from __future__ import annotations

import copy
import json
import re
from pathlib import Path

_IM_START = "<|im_start|>"
_IM_END = "<|im_end|>"
# Qwen4 renders tool results as their own role (older Qwen3 templates folded
# them into user turns); include tool in the structural turn count.
_TURN = re.compile(
    r"<\|im_start\|>(system|user|assistant|tool)\n(.*?)<\|im_end\|>", re.DOTALL
)
_INLINE_THINK = re.compile(r"\s*<think>(.*?)</think>\s*(.*)", re.DOTALL)
_SUPPORTED_ROLES = {"system", "developer", "user", "assistant", "tool"}


class Qwen4SFTTokenizer:
    """Small tokenizer facade consumed by ``src.sft_binidx`` workers."""

    is_qwen4_sft = True

    def __init__(self, tokenizer, model_dir):
        self.tokenizer = tokenizer
        self.model_dir = str(model_dir)
        self.name_or_path = self.model_dir
        self.vocab_size = len(tokenizer)
        self.eos_token_id = tokenizer.eos_token_id
        self.pad_token_id = tokenizer.pad_token_id
        self.bos_token_id = tokenizer.bos_token_id

    def __len__(self):
        return len(self.tokenizer)

    def encode(self, text: str, *args, **kwargs):
        result = self.tokenizer(
            text, add_special_tokens=False, verbose=False
        )
        return [int(token_id) for token_id in result.input_ids]

    def decode(self, token_ids, skip_special_tokens: bool = False):
        return self.tokenizer.decode(token_ids, skip_special_tokens=skip_special_tokens)

    def encode_with_char_spans(self, text: str):
        encoded = self.tokenizer(
            text,
            add_special_tokens=False,
            return_offsets_mapping=True,
            verbose=False,
        )
        spans = [(int(start), int(end)) for start, end in encoded.offset_mapping]
        return [int(token_id) for token_id in encoded.input_ids], spans

    def apply_chat_template(
        self, messages, *, tools=None, add_generation_prompt=False, tokenize=False, **kwargs
    ):
        return self.tokenizer.apply_chat_template(
            messages,
            tools=tools,
            tokenize=tokenize,
            add_generation_prompt=add_generation_prompt,
            **kwargs,
        )


def load_qwen4_sft_tokenizer(model_dir: str) -> Qwen4SFTTokenizer:
    """Load the exported Qwen4 Fast tokenizer and its template from disk."""

    import os
    from pathlib import Path as _Path

    # The preprocessing pool tokenizes text-only rows before forking workers.
    # Avoid the tokenizers Rust thread pool (and its fork-after-parallelism
    # warning/deadlock risk) in that path.
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    from transformers import AutoTokenizer

    directory = _Path(model_dir).expanduser().resolve()
    tokenizer = AutoTokenizer.from_pretrained(
        str(directory), use_fast=True, local_files_only=True
    )
    if not getattr(tokenizer, "is_fast", False):
        raise ValueError(f"the distill SFT path requires a Fast tokenizer: {directory}")
    template_path = directory / "chat_template.jinja"
    if not template_path.is_file():
        raise FileNotFoundError(f"missing Qwen4 chat template: {template_path}")
    template_text = template_path.read_text(encoding="utf-8")
    tokenizer.chat_template = template_text
    return Qwen4SFTTokenizer(tokenizer, directory)


def _normalize_qwen_messages(record: dict) -> tuple[list[dict], list | None]:
    from .sft_binidx import normalize_tool_calls, trim_trailing_tool_messages

    if not isinstance(record, dict):
        raise ValueError("SFT record must be a JSON object")
    messages = record.get("messages")
    tools = record.get("tools")
    if not isinstance(messages, list) or not messages:
        raise ValueError("SFT record must contain a non-empty messages list")
    if tools is not None and not isinstance(tools, list):
        raise ValueError("SFT record tools must be a list or null")
    serialized = json.dumps([messages, tools], ensure_ascii=False)
    if _IM_START in serialized or _IM_END in serialized:
        raise ValueError("Chat data contains reserved Qwen turn delimiters")

    normalized = []
    for original in messages:
        if not isinstance(original, dict):
            raise ValueError("Each chat message must be an object")
        message = copy.deepcopy(original)
        role = message.get("role")
        if role not in _SUPPORTED_ROLES:
            raise ValueError(f"Unsupported chat role: {role!r}")
        content = message.get("content")
        if isinstance(content, str) and role == "assistant":
            inline = _INLINE_THINK.fullmatch(content)
            if inline:
                reasoning, answer = inline.groups()
                supplied = message.get("reasoning_content")
                if supplied is None:
                    supplied = message.get("reasoning")
                if supplied is not None and (
                    not isinstance(supplied, str) or supplied.strip() != reasoning.strip()
                ):
                    raise ValueError("Conflicting inline and structured assistant reasoning")
                message["reasoning_content"] = reasoning
                message["content"] = answer
        elif content is not None and not isinstance(content, (str, list)):
            raise ValueError("Qwen4 SFT supports only text message content")
        if role == "assistant":
            if "reasoning_content" not in message and isinstance(message.get("reasoning"), str):
                message["reasoning_content"] = message["reasoning"]
            if message.get("tool_calls"):
                message["tool_calls"] = normalize_tool_calls(message["tool_calls"])
        normalized.append(message)

    messages = trim_trailing_tool_messages(normalized)
    if not messages or messages[-1].get("role") != "assistant":
        raise ValueError(
            "SFT record must end with an assistant message after trimming trailing tool messages"
        )
    return messages, tools


def encode_qwen4_record(record: dict, tokenizer: Qwen4SFTTokenizer):
    """Render a chat record with Qwen4 and produce token IDs plus a loss mask."""

    from .sft_binidx import EncodedDocument

    if isinstance(record, dict) and "messages" in record and "text" in record:
        raise ValueError("Ambiguous chat and replay fields: record has both messages and text")
    if isinstance(record, dict) and "messages" not in record:
        plain = record.get("_qwen4_text", record.get("text"))
        if isinstance(plain, str):
            # Text-only replay rows (148,968 rows in the full 28B SFT set) are
            # ordinary next-token training; every real token is supervised.
            input_ids = tokenizer.encode(plain)
            return EncodedDocument(input_ids=input_ids, loss_mask=[1] * len(input_ids))
        raise ValueError("SFT record must contain a non-empty messages list or a text string")

    messages, tools = _normalize_qwen_messages(record)
    rendered = tokenizer.apply_chat_template(
        messages, tools=tools, add_generation_prompt=False
    )
    turns = list(_TURN.finditer(rendered))
    assistant_spans = [
        (match.start(2), match.end()) for match in turns if match.group(1) == "assistant"
    ]
    expected_assistants = sum(message.get("role") == "assistant" for message in messages)
    if (
        not assistant_spans
        or rendered.count(_IM_START) != len(turns)
        or rendered.count(_IM_END) != len(turns)
        or len(assistant_spans) != expected_assistants
    ):
        raise ValueError("Could not align assistant turns in the Qwen4 chat template")

    input_ids, offsets = tokenizer.encode_with_char_spans(rendered)
    loss_mask = []
    span_index = 0
    for start, end in offsets:
        while span_index < len(assistant_spans) and start >= assistant_spans[span_index][1]:
            span_index += 1
        loss_mask.append(
            int(
                end > start
                and span_index < len(assistant_spans)
                and end > assistant_spans[span_index][0]
                and start < assistant_spans[span_index][1]
            )
        )
    if not any(loss_mask[1:]):
        raise ValueError("No supervised assistant next-token labels")
    # The Qwen4 rendered document already ends with <|im_end|> + newline.  Do
    # not append the legacy RWKV <|endoftext|> token a second time.
    return EncodedDocument(input_ids=input_ids, loss_mask=loss_mask)

def expand_qwen4_text_sources(sources, tokenizer, max_tokens: int):
    """Expand text-only JSONL rows into <=max_tokens chunks before chat workers.

    Chat rows are returned untouched.  Text-only rows in the 28B SFT mixture
    are replay rows; original Megatron split them into token-scale windows and
    supervised all real tokens.  Splitting here preserves every character while
    keeping the existing one-document-per-source worker contract.
    """

    from .sft_binidx import JsonlSourceLine

    if max_tokens <= 0:
        raise ValueError("max_tokens must be positive")
    expanded = []
    for source in sources:
        try:
            record = json.loads(source.text)
        except (json.JSONDecodeError, TypeError):
            expanded.append(source)
            continue
        if isinstance(record, dict) and "messages" not in record and isinstance(record.get("text"), str):
            text = record["text"]
            start = 0
            total = len(text)
            while start < total:
                if len(tokenizer.encode(text[start:])) <= max_tokens:
                    end = total
                else:
                    lo, hi = start + 1, total
                    while lo < hi:
                        mid = (lo + hi + 1) // 2
                        if len(tokenizer.encode(text[start:mid])) <= max_tokens:
                            lo = mid
                        else:
                            hi = mid - 1
                    end = lo
                    if end <= start:
                        raise ValueError("A single character exceeds the Qwen4 token window")
                chunk = text[start:end]
                payload = json.dumps({"_qwen4_text": chunk}, ensure_ascii=False)
                expanded.append(JsonlSourceLine(text=payload, source_path=source.source_path, line_number=source.line_number))
                start = end
                if end == total:
                    break
        else:
            expanded.append(source)
    return expanded
