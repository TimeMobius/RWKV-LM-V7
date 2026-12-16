import io
import copy
import json
import random
import warnings
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import src.sft_binidx as sft_binidx
from data.make_sft_binidx import ErrorLog, ProgressBar, build_arg_parser, main as make_sft_binidx_main
from data.tokenizer.rwkv_tokenizer import TRIE, TRIE_TOKENIZER, parse_vocab_line
from src.binidx import MMapIndexedDataset
from src.sft_binidx import (
    ASSISTANT_PREFIX,
    EOD_TOKEN,
    EncodedDocument,
    IM_START_TOKEN,
    JsonlSourceLine,
    NO_THINKING_PREFIX,
    Segment,
    _assistant_has_existing_think,
    _build_jinja_env,
    _char_mask_from_span,
    _compute_trainable_span,
    _encode_separator,
    _loss_mask_from_char_mask,
    _messages_before_last_assistant,
    _messages_with_normalized_final_assistant,
    _prepare_render_inputs,
    _render_prefix_and_full,
    _tokenize_with_char_spans,
    build_binidx_dataset,
    collect_filtered_documents,
    build_documents_from_sources,
    build_document_from_record,
    build_system_text,
    build_template_segments,
    compile_chat_template,
    data_file_path,
    default_output_prefix,
    eod_token_id,
    encode_segments,
    index_file_path,
    last_assistant_content_index,
    last_assistant_message,
    load_chat_template,
    load_jsonl_sources,
    load_non_empty_lines,
    load_non_empty_source_lines,
    mask_file_path,
    mask_prefix_path,
    normalize_input_paths,
    normalize_tool_calls,
    normalize_record,
    pack_encoded_documents,
    pack_encoded_documents_best_fit_decreasing,
    pad_encoded_documents,
    parse_tool_arguments,
    render_chat_template,
    render_tool_calls,
    render_tool_response,
    render_tool_schema,
    shuffled_epoch_lines,
    shuffled_epoch_sources,
    split_system_and_conversation,
    trim_trailing_tool_messages,
    visible_text,
    write_documents,
)


VOCAB_PATH = ROOT / "rwkv_vocab_v20260603.txt"
TEMPLATE_PATH = ROOT / "data" / "SFT" / "sample" / "chat_template.jinja"
GATEWAY_COMPAT_TEMPLATE_PATH = (
    ROOT / "data" / "SFT" / "sample" / "chat_template_gateway_compat.jinja"
)
TOOLS_JSONL = ROOT / "data" / "SFT" / "tools.jsonl"
MY_SAMPLE_PATH = ROOT / "data" / "SFT" / "sample" / "my_sample.jsonl"
MY_SAMPLE_OUTPUT = ROOT / "data" / "SFT" / "sample" / "my_sample_outs.txt"
THINK_SAMPLE_PATH = ROOT / "data" / "SFT" / "sample" / "think.jsonl"
THINK_SAMPLE_OUTPUT = ROOT / "data" / "SFT" / "sample" / "think_out.txt"
FINAL_PATTERN_PATH = ROOT / "data" / "SFT" / "sample" / "final_pattern.txt"
OLD_VOCAB_PATH = ROOT / "data" / "tokenizer" / "rwkv_vocab_v20230424.txt"


def read_text_auto(path: Path) -> str:
    raw = path.read_bytes()
    if raw.startswith(b"\xff\xfe") or raw.startswith(b"\xfe\xff"):
        text = raw.decode("utf-16")
    else:
        text = raw.decode("utf-8")
    return text.replace("\r\n", "\n")


def final_pattern_chunks() -> tuple[str, str, int]:
    text = read_text_auto(FINAL_PATTERN_PATH)
    pad_marker = EOD_TOKEN
    pad_count = 0
    while text.endswith(pad_marker):
        pad_count += 1
        text = text[: -len(pad_marker)]

    boundary = EOD_TOKEN + "\n"
    first, second = text.split(boundary, 1)
    return first + EOD_TOKEN, second, pad_count


def final_pattern_records() -> tuple[dict, dict]:
    no_think_record = json.loads(MY_SAMPLE_PATH.read_text(encoding="utf-8").splitlines()[0])
    think_source = json.loads(THINK_SAMPLE_PATH.read_text(encoding="utf-8").splitlines()[0])
    think_record = copy.deepcopy(no_think_record)
    think_record["messages"][-1]["content"] = think_source["messages"][-1]["content"]
    return think_record, no_think_record


@pytest.fixture(scope="module")
def tokenizer():
    return TRIE_TOKENIZER(str(VOCAB_PATH), strict_length=True)


@pytest.fixture(scope="module")
def chat_template():
    return load_chat_template(str(TEMPLATE_PATH))


@pytest.fixture(scope="module")
def my_sample_record():
    return json.loads(MY_SAMPLE_PATH.read_text(encoding="utf-8").splitlines()[0])


@pytest.fixture(scope="module")
def think_sample_record():
    return json.loads(THINK_SAMPLE_PATH.read_text(encoding="utf-8").splitlines()[0])


def masked_text(tokenizer: TRIE_TOKENIZER, encoded: EncodedDocument) -> str:
    kept = [token_id for token_id, mask in zip(encoded.input_ids, encoded.loss_mask) if mask == 1]
    return tokenizer.decode(kept)


def test_parse_vocab_line_accepts_new_vocab_spacing_mismatches():
    idx, token_bytes, declared_length = parse_vocab_line("19231 '￼' 3")
    assert idx == 19231
    assert token_bytes == "￼".encode("utf-8")
    assert declared_length == 3


def test_parse_vocab_line_strict_length_raises():
    with pytest.raises(ValueError, match="Token length mismatch"):
        parse_vocab_line("1 'a' 2", strict_length=True)


def test_parse_vocab_line_rejects_non_byte_tokens():
    with pytest.raises(TypeError, match="Unsupported token value type"):
        parse_vocab_line("7 123 3")


def test_new_vocab_loads_special_tokens_without_len_warnings():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        loaded = TRIE_TOKENIZER(str(VOCAB_PATH), strict_length=True)
    assert loaded.token2idx[b"<|im_start|>"] == 65530
    assert loaded.token2idx[b"<|im_end|>"] == 65531
    assert loaded.token2idx[b"<|endoftext|>"] == 65532
    assert not [
        warning for warning in caught if "declared byte lengths" in str(warning.message)
    ]


def test_new_vocab_matches_old_vocab_for_fixed_special_tokens():
    target_ids = [19231, 19232, 23247, 43902, 58648, 64156, 64749]
    new_tokenizer = TRIE_TOKENIZER(str(VOCAB_PATH), strict_length=True)
    old_tokenizer = TRIE_TOKENIZER(str(OLD_VOCAB_PATH), strict_length=True)
    for token_id in target_ids:
        assert new_tokenizer.idx2token[token_id] == old_tokenizer.idx2token[token_id]


def test_tokenizer_encode_decode_and_print_tokens(tokenizer: TRIE_TOKENIZER):
    tokens = tokenizer.encode("Assistant")
    assert tokenizer.decode(tokens) == "Assistant"

    stdout = io.StringIO()
    with redirect_stdout(stdout):
        tokenizer.printTokens(tokens[:2])
    assert stdout.getvalue().strip()


def test_tokenizer_special_first_isolates_registered_markers(tokenizer: TRIE_TOKENIZER):
    expected_special_ids = {
        "<|im_start|>": 65530,
        "<|im_end|>": 65531,
        "<|endoftext|>": 65532,
        "<think>": 65533,
        "<tool_call>": 65534,
    }
    legacy_tokenizer = TRIE_TOKENIZER(
        str(VOCAB_PATH),
        strict_length=True,
        special_first=False,
    )

    for prefix, marker, expected_id in (
        (" ", "<think>", 65533),
        (".", "<|im_end|>", 65531),
        (">", "<tool_call>", 65534),
    ):
        text = prefix + marker
        token_ids, byte_spans = tokenizer.encodeBytesWithSpans(text.encode("utf-8"))

        assert token_ids[-1] == expected_id
        assert token_ids.count(expected_id) == 1
        assert byte_spans[-1] == (len(prefix.encode("utf-8")), len(text.encode("utf-8")))
        assert legacy_tokenizer.encode(text) != token_ids

    all_markers = "".join(expected_special_ids)
    assert tokenizer.encode(all_markers) == list(expected_special_ids.values())
    assert b"</think>" not in tokenizer.special_token2idx
    assert b"</tool_call>" not in tokenizer.special_token2idx
    assert tokenizer.decode(tokenizer.encode("</think></tool_call>")) == "</think></tool_call>"
    assert max(tokenizer.encode("Assistant: <think>\n")) < 65536


def test_trie_repr_and_default_value_storage():
    trie = TRIE()
    leaf = trie.add(b"ab")
    assert b"ab" in leaf.values
    trie_repr = repr(leaf)
    assert "<TRIE" in trie_repr
    assert "97" in trie_repr
    assert "98" in trie_repr


def test_tokenizer_handles_invalid_utf8_decode_and_print(tmp_path):
    vocab_path = tmp_path / "invalid_vocab.txt"
    vocab_path.write_text("0 b'\\xff' 1\n1 'a' 1\n", encoding="utf-8")
    tokenizer = TRIE_TOKENIZER(str(vocab_path), strict_length=True)

    assert tokenizer.decode([0]) == "\ufffd"

    stdout = io.StringIO()
    with redirect_stdout(stdout):
        tokenizer.printTokens([0, 1])
    printed = stdout.getvalue()
    assert "0" in printed
    assert "1" in printed


def test_visible_text_supports_string_list_dict_and_none():
    assert visible_text("abc") == "abc"
    assert visible_text(["a", {"type": "text", "text": "b"}, {"text": "c"}, 1, None]) == "abc1"
    assert visible_text(None) == ""
    assert visible_text({"x": 1}) == "{'x': 1}"


def test_build_system_text_uses_message_date_location_and_defaults():
    assert build_system_text(None) == "You are a helpful assistant. Your name is xiaoke and is built by CETC."

    built = build_system_text(
        {
            "content": "系统提示",
            "current_date": "2026-06-03",
            "current_location": "Shanghai, China",
        }
    )
    assert built == "系统提示\nCurrent date: 2026-06-03\nCurrent location: Shanghai, China"

    overridden = build_system_text(
        {"content": "系统提示", "current_date": "old", "current_location": "old"},
        current_date="2026-06-04",
        current_location="Beijing, China",
    )
    assert overridden == "系统提示\nCurrent date: 2026-06-04\nCurrent location: Beijing, China"


def test_parse_tool_arguments_supports_json_xml_empty_and_passthrough():
    assert parse_tool_arguments('{"city":"Shanghai"}') == {"city": "Shanghai"}
    raw = '<parameter name="city">Shanghai</parameter>'
    assert parse_tool_arguments(raw) == raw
    assert parse_tool_arguments("not-json") == "not-json"
    assert parse_tool_arguments("   ") == {}
    source = {"city": "Shanghai"}
    assert parse_tool_arguments(source) is source
    assert parse_tool_arguments(None) == {}


def test_normalize_tool_calls_accepts_empty_input():
    assert normalize_tool_calls(None) is None
    assert normalize_tool_calls([]) == []


def test_normalize_record_converts_json_tool_call_arguments():
    record = {
        "messages": [
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"function": {"name": "demo", "arguments": '{"city":"上海"}'}}],
            }
        ]
    }
    normalized = normalize_record(record)
    assert normalized["messages"][0]["tool_calls"][0]["function"]["arguments"] == {"city": "上海"}
    assert record["messages"][0]["tool_calls"][0]["function"]["arguments"] == '{"city":"上海"}'


def test_normalize_record_maps_gateway_reasoning_only_when_enabled():
    record = {
        "messages": [
            {"role": "assistant", "reasoning": "先推理", "content": "回答"},
            {
                "role": "assistant",
                "reasoning": "备用思考",
                "reasoning_content": "接口思考",
                "content": "回答",
            },
        ]
    }

    legacy = normalize_record(record)
    assert legacy["messages"] == record["messages"]

    compatible = normalize_record(record, include_gateway_reasoning=True)
    assert compatible["messages"][0]["reasoning_content"] == "先推理"
    assert compatible["messages"][1]["reasoning_content"] == "备用思考"
    assert "reasoning_content" not in record["messages"][0]


def test_render_tool_schema_and_calls_match_expected_xml_shape():
    tools = [
        {
            "function": {
                "name": "get_weather",
                "description": "desc",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
            }
        }
    ]
    schema = render_tool_schema(tools)
    assert schema.startswith("<tools>\n<tool>{")
    assert '"name": "get_weather"' in schema
    assert schema.endswith("</tools>")

    tool_calls = [
        {
            "function": {
                "name": "get_weather",
                "arguments": '{"city":"上海","date":"2026-06-03","unit":"celsius"}',
            }
        },
        {
            "function": {
                "name": "raw_xml_tool",
                "arguments": '<parameter name="city">上海</parameter>',
            }
        },
    ]
    rendered = render_tool_calls(tool_calls)
    assert rendered.startswith("<tool_call>\n<invoke name=\"get_weather\">")
    assert "<parameter name=\"city\">上海</parameter>" in rendered
    assert "<invoke name=\"raw_xml_tool\"><parameter name=\"city\">上海</parameter></invoke>" in rendered
    assert rendered.endswith("</tool_call>")


def test_render_tool_response_supports_string_list_and_plain_values():
    single = render_tool_response({"name": "demo", "content": "ok"})
    assert single == '<response name="demo">ok</response>'

    multi = render_tool_response(
        {
            "name": "demo",
            "content": [
                {"type": "text", "text": "alpha"},
                {"output": "beta"},
                {"x": 1},
                3,
            ],
        }
    )
    assert '<response name="demo">alpha\n</response>' in multi
    assert '<response name="demo">beta\n</response>' in multi
    assert '<response name="demo">{"x":1}\n</response>' in multi
    assert '<response name="demo">3\n</response>' in multi


def test_split_system_and_conversation_and_last_assistant_index():
    system, rest = split_system_and_conversation(
        [
            {"role": "system", "content": "s"},
            {"role": "user", "content": "u"},
            {"role": "assistant", "content": "a"},
        ]
    )
    assert system == {"role": "system", "content": "s"}
    assert rest == [
        {"role": "user", "content": "u"},
        {"role": "assistant", "content": "a"},
    ]
    assert last_assistant_content_index(rest) == 1
    assert last_assistant_content_index([{"role": "user", "content": "u"}]) is None
    assert last_assistant_message(rest) == {"role": "assistant", "content": "a"}


def test_helper_functions_for_think_detection_and_message_slicing():
    messages = [
        {"role": "user", "content": "u1"},
        {"role": "assistant", "content": "a1"},
        {"role": "user", "content": "u2"},
        {"role": "assistant", "content": "final"},
    ]
    assert _assistant_has_existing_think("<think>\nfoo\n</think>\nbar") is True
    assert _assistant_has_existing_think("only </think>") is True
    assert _assistant_has_existing_think("plain") is False
    assert _messages_before_last_assistant(messages) == messages[:-1]
    no_assistant = [{"role": "user", "content": "u"}]
    assert _messages_before_last_assistant(no_assistant) == no_assistant
    assert _messages_with_normalized_final_assistant(no_assistant) == no_assistant
    assert last_assistant_message(no_assistant) is None

    normalized = _messages_with_normalized_final_assistant(messages)
    assert normalized[-1]["content"] == NO_THINKING_PREFIX + "final"

    reasoning_message = {
        "role": "assistant",
        "reasoning": "reasoning field",
        "content": "final answer",
    }
    legacy_reasoning = _messages_with_normalized_final_assistant([reasoning_message])
    assert legacy_reasoning[0]["content"] == NO_THINKING_PREFIX + "final answer"
    compat_reasoning = _messages_with_normalized_final_assistant(
        [reasoning_message], include_external_reasoning=True
    )
    assert compat_reasoning[0] == reasoning_message

    keep_existing = _messages_with_normalized_final_assistant(
        [{"role": "assistant", "content": "<think>\nfoo\n</think>\nbar"}]
    )
    assert keep_existing[0]["content"] == "<think>\nfoo\n</think>\nbar"


def test_prepare_render_inputs_injects_system_message_when_overrides_provided():
    messages, tools = _prepare_render_inputs(
        {"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]},
        current_date="2026-06-03",
        current_location="Shanghai, China",
    )
    assert tools is None
    assert messages[0]["role"] == "system"
    assert messages[0]["current_date"] == "2026-06-03"
    assert messages[0]["current_location"] == "Shanghai, China"


def test_prepare_render_inputs_overrides_existing_system_message():
    messages, _ = _prepare_render_inputs(
        {
            "messages": [
                {"role": "system", "content": "base"},
                {"role": "assistant", "content": "a"},
            ]
        },
        current_date="2026-06-04",
    )
    assert messages[0]["role"] == "system"
    assert messages[0]["content"] == "base"
    assert messages[0]["current_date"] == "2026-06-04"


def test_build_template_segments_keeps_legacy_segment_shape_for_unit_checks():
    segments = build_template_segments(
        [
            {"role": "user", "content": "u"},
            {"role": "assistant", "content": "a1"},
            {"role": "assistant", "content": "a2"},
        ]
    )
    assert [segment.text for segment in segments if segment.trainable] == ["a2", "<|im_end|>"]

    tool_segments = build_template_segments(
        [
            {"role": "user", "content": "u"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"function": {"name": "demo", "arguments": {"city": "上海"}}}],
            },
        ]
    )
    assert [segment.text for segment in tool_segments if segment.trainable] == [
        "\n",
        "<tool_call>\n<invoke name=\"demo\"><parameter name=\"city\">上海</parameter></invoke>\n</tool_call>",
        "<|im_end|>",
    ]


def test_build_template_segments_covers_tools_dates_and_tool_result_branch():
    segments = build_template_segments(
        [
            {"role": "system", "content": "base"},
            {"role": "user", "content": "u"},
            {"role": "tool", "name": "demo", "content": "result"},
            {"role": "assistant", "content": "a\n"},
            {
                "role": "assistant",
                "content": "calls\n",
                "tool_calls": [{"function": {"name": "demo", "arguments": {"x": 1}}}],
            },
        ],
        tools=[
            {"function": {"name": "demo", "parameters": {"type": "object"}}},
            {"type": "web_search", "external_web_access": True},
        ],
        current_date="2026-06-04",
        current_location="Beijing, China",
    )
    rendered = "".join(segment.text for segment in segments)
    assert "Current date: 2026-06-04" in rendered
    assert "Current location: Beijing, China" in rendered
    assert "<tools>" in rendered
    assert '"type": "web_search"' in rendered
    assert '"external_web_access": true' in rendered
    assert "<response name=\"demo\">" in rendered
    assert "calls\n<tool_call>" in rendered


def test_build_template_segments_supports_generation_prompt_and_errors():
    segments = build_template_segments(
        [{"role": "user", "content": "q"}],
        add_generation_prompt=True,
        enable_thinking=False,
        no_add_thinking=False,
    )
    assert "".join(segment.text for segment in segments).endswith(
        f"{IM_START_TOKEN}Assistant: {NO_THINKING_PREFIX}"
    )

    segments_no_think = build_template_segments(
        [{"role": "user", "content": "q"}],
        add_generation_prompt=True,
        no_add_thinking=True,
    )
    assert "".join(segment.text for segment in segments_no_think).endswith(f"{IM_START_TOKEN}Assistant: ")

    segments_open_think = build_template_segments(
        [{"role": "user", "content": "q"}],
        add_generation_prompt=True,
        enable_thinking=True,
    )
    assert "".join(segment.text for segment in segments_open_think).endswith(f"{IM_START_TOKEN}Assistant: <think>\n")

    with pytest.raises(ValueError, match="Unsupported role"):
        build_template_segments([{"role": "developer", "content": "x"}])


def test_render_chat_template_matches_my_sample_golden(chat_template, my_sample_record):
    rendered = render_chat_template(
        chat_template,
        normalize_record(my_sample_record)["messages"],
        tools=my_sample_record["tools"],
        no_add_thinking=False,
    )
    assert rendered == read_text_auto(MY_SAMPLE_OUTPUT)


def test_render_chat_template_matches_think_golden(chat_template, think_sample_record):
    rendered = render_chat_template(
        chat_template,
        normalize_record(think_sample_record)["messages"],
        tools=think_sample_record.get("tools"),
        no_add_thinking=True,
    )
    assert rendered == read_text_auto(THINK_SAMPLE_OUTPUT)


def test_render_chat_template_supports_generation_prompt_variants(chat_template):
    rendered_with_added_think = render_chat_template(
        chat_template,
        [{"role": "user", "content": "q"}],
        add_generation_prompt=True,
        enable_thinking=False,
        no_add_thinking=False,
    )
    assert rendered_with_added_think.endswith(f"{IM_START_TOKEN}Assistant: {NO_THINKING_PREFIX}")

    rendered_without_added_think = render_chat_template(
        chat_template,
        [{"role": "user", "content": "q"}],
        add_generation_prompt=True,
        enable_thinking=False,
        no_add_thinking=True,
    )
    assert rendered_without_added_think.endswith(f"{IM_START_TOKEN}Assistant: ")

    rendered_with_open_think = render_chat_template(
        chat_template,
        [{"role": "user", "content": "q"}],
        add_generation_prompt=True,
        enable_thinking=True,
    )
    assert rendered_with_open_think.endswith(f"{IM_START_TOKEN}Assistant: <think>\n")


def test_render_prefix_and_full_no_think_sample(chat_template, my_sample_record):
    prefix_text, full_text = _render_prefix_and_full(my_sample_record, template=chat_template)
    _, expected_no_think_text, _ = final_pattern_chunks()
    assert prefix_text.endswith(f"{IM_START_TOKEN}Assistant: {NO_THINKING_PREFIX}")
    assert full_text == expected_no_think_text.removesuffix(EOD_TOKEN)
    assert full_text.startswith(prefix_text)


def test_render_prefix_and_full_existing_think_sample(chat_template, think_sample_record):
    prefix_text, full_text = _render_prefix_and_full(think_sample_record, template=chat_template)
    assert prefix_text.endswith(f"{IM_START_TOKEN}Assistant: ")
    assert full_text == read_text_auto(THINK_SAMPLE_OUTPUT)
    assert full_text.startswith(prefix_text)


def test_render_prefix_and_full_supports_reasoning_field():
    record = {
        "messages": [
            {"role": "user", "content": "q"},
            {
                "role": "assistant",
                "reasoning": "先检查报错日志。",
                "content": "问题出在配置文件。",
            },
        ]
    }
    reasoning_template = load_chat_template(str(GATEWAY_COMPAT_TEMPLATE_PATH))
    prefix_text, full_text = _render_prefix_and_full(record, template=reasoning_template)

    assert prefix_text.endswith(f"{IM_START_TOKEN}Assistant: ")
    assert "<think>\n先检查报错日志。\n</think>\n\n问题出在配置文件。" in full_text
    assert full_text.startswith(prefix_text)


def test_gateway_template_prefers_reasoning_and_keeps_tool_call_after_thinking(tokenizer):
    record = {
        "messages": [
            {"role": "user", "content": "run this"},
            {
                "role": "assistant",
                "reasoning": "preferred reasoning",
                "reasoning_content": "fallback reasoning",
                "content": None,
                "tool_calls": [
                    {"function": {"name": "run", "arguments": {"cmd": "check"}}}
                ],
            },
        ]
    }
    gateway_template = load_chat_template(str(GATEWAY_COMPAT_TEMPLATE_PATH))
    prefix_text, full_text = _render_prefix_and_full(record, template=gateway_template)

    assert "preferred reasoning" in full_text
    assert "fallback reasoning" not in full_text
    assert full_text.index("</think>") < full_text.index("<tool_call>")
    assert "</think>\n\nNone" not in full_text
    assert full_text.startswith(prefix_text)

    document = build_document_from_record(record, tokenizer=tokenizer, template=gateway_template)
    target = masked_text(tokenizer, document)
    assert "preferred reasoning" in target
    assert "fallback reasoning" not in target
    assert "None" not in target


def test_legacy_template_does_not_enable_gateway_reasoning_compatibility():
    record = {
        "messages": [
            {"role": "user", "content": "q"},
            {
                "role": "assistant",
                "reasoning": "legacy should not render this field",
                "content": "answer",
            },
        ]
    }
    legacy_template = load_chat_template(str(TEMPLATE_PATH))
    prefix_text, full_text = _render_prefix_and_full(record, template=legacy_template)

    assert prefix_text.endswith(f"{IM_START_TOKEN}Assistant: {NO_THINKING_PREFIX}")
    assert "legacy should not render this field" not in full_text
    assert full_text.startswith(prefix_text)


def test_render_prefix_and_full_preserves_intermediate_system_message():
    record = {
        "messages": [
            {"role": "user", "content": "q1"},
            {"role": "assistant", "content": "a1"},
            {"role": "system", "content": "中途追加的系统指令"},
            {"role": "user", "content": "q2"},
            {"role": "system", "content": "第二条中途系统指令"},
            {"role": "assistant", "content": "a2"},
        ]
    }
    reasoning_template = load_chat_template(str(GATEWAY_COMPAT_TEMPLATE_PATH))
    prefix_text, full_text = _render_prefix_and_full(record, template=reasoning_template)

    system_block = f"{IM_START_TOKEN}System: 中途追加的系统指令<|im_end|>\n"
    second_system_block = f"{IM_START_TOKEN}System: 第二条中途系统指令<|im_end|>\n"
    assert system_block in full_text
    assert second_system_block in full_text
    assert full_text.index("中途追加的系统指令") < full_text.index("q2")
    assert full_text.index("q2") < full_text.index("第二条中途系统指令")
    assert full_text.count(system_block) == 1
    assert full_text.startswith(prefix_text)


def test_render_prefix_and_full_handles_malformed_closing_think(chat_template):
    record = {
        "messages": [
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": "</think>\n答案"},
        ]
    }
    prefix_text, full_text = _render_prefix_and_full(record, template=chat_template)
    assert prefix_text.endswith(f"{IM_START_TOKEN}Assistant: ")
    assert f"{NO_THINKING_PREFIX}答案<|im_end|>\n" in full_text


def test_compute_trainable_span_and_char_mask(chat_template, my_sample_record):
    prefix_text, full_text = _render_prefix_and_full(my_sample_record, template=chat_template)
    start, end = _compute_trainable_span(full_text, prefix_text)
    assert start == len(prefix_text)
    assert end == len(full_text)
    empty_think_start = start - len(NO_THINKING_PREFIX)
    assert full_text[empty_think_start:start] == NO_THINKING_PREFIX

    char_mask = _char_mask_from_span(full_text, start, end)
    assert sum(char_mask[empty_think_start:start]) == 0
    assert sum(char_mask[:start]) == 0
    assert all(char_mask[pos] == 1 for pos in range(start, end))


def test_compute_trainable_span_rejects_non_matching_prefix():
    with pytest.raises(ValueError, match="rendered prefix"):
        _compute_trainable_span("full", "prefix")


def test_render_prefix_and_full_requires_assistant(chat_template):
    with pytest.raises(ValueError, match="assistant message"):
        _render_prefix_and_full({"messages": [{"role": "user", "content": "q"}]}, template=chat_template)


@pytest.mark.parametrize("content", ["回答", "<think>思考</think>回答", "</think>回答"])
@pytest.mark.parametrize("trailing_tool", [False, True])
def test_render_rejects_user_after_final_assistant(chat_template, content, trailing_tool):
    messages = [
        {"role": "user", "content": "问题"},
        {"role": "assistant", "content": content},
        {"role": "user", "content": "后续问题"},
    ]
    if trailing_tool:
        messages.append({"role": "tool", "content": "工具结果"})
    with pytest.raises(ValueError, match="must end with an assistant message"):
        _render_prefix_and_full({"messages": messages}, template=chat_template)


@pytest.mark.parametrize("num_workers", [1, 2])
def test_source_build_skips_user_after_assistant_and_keeps_valid_record(tokenizer, chat_template, num_workers):
    bad_record = {"messages": [
        {"role": "assistant", "content": "<think>思考</think>回答"},
        {"role": "user", "content": "后续问题"},
    ]}
    good_record = {"messages": [{"role": "assistant", "content": "有效回答"}]}
    sources = [
        JsonlSourceLine(json.dumps(record, ensure_ascii=False), "test.jsonl", line)
        for line, record in enumerate([bad_record, good_record], start=1)
    ]
    events = []
    documents = list(build_documents_from_sources(
        sources,
        tokenizer=tokenizer,
        template=chat_template,
        vocab_path=str(VOCAB_PATH),
        template_path=str(TEMPLATE_PATH),
        num_workers=num_workers,
        error_callback=events.append,
    ))
    assert len(documents) == 1
    assert "有效回答" in masked_text(tokenizer, documents[0])
    assert len(events) == 1
    assert events[0]["skipped"] is True
    assert events[0]["line_number"] == 1
    assert "must end with an assistant message" in events[0]["error_message"]


def test_eod_token_id_requires_single_token():
    class FakeTokenizer:
        def encode(self, text):
            return [1, 2]

    with pytest.raises(ValueError, match="exactly one token"):
        eod_token_id(FakeTokenizer())


def test_tokenize_with_char_spans_and_mask_projection(tokenizer: TRIE_TOKENIZER):
    text = "甲乙<|im_end|>"
    char_mask = [0, 1] + [1] * (len(text) - 2)
    token_ids, char_spans = _tokenize_with_char_spans(tokenizer, text)
    projected = _loss_mask_from_char_mask(char_mask, char_spans)

    assert tokenizer.decode(token_ids) == text
    assert len(token_ids) == len(char_spans) == len(projected)
    assert sum(projected) >= 1


def test_tokenize_with_char_spans_preserves_special_first_boundaries(tokenizer: TRIE_TOKENIZER):
    text = "Assistant: <think>\nanswer.<|im_end|>\n><tool_call>"
    token_ids, char_spans = _tokenize_with_char_spans(tokenizer, text)

    expected = {
        "<think>": 65533,
        "<|im_end|>": 65531,
        "<tool_call>": 65534,
    }
    for marker, token_id in expected.items():
        marker_start = text.index(marker)
        marker_end = marker_start + len(marker)
        token_index = token_ids.index(token_id)

        assert token_ids.count(token_id) == 1
        assert char_spans[token_index] == (marker_start, marker_end)


def test_tokenize_with_char_spans_masks_all_byte_tokens_for_split_utf8_char(tokenizer: TRIE_TOKENIZER):
    text = "A⋃_{i=1} B"
    trainable_char = text.index("⋃")
    char_mask = [1 if index == trainable_char else 0 for index, _ in enumerate(text)]

    token_ids, char_spans = _tokenize_with_char_spans(tokenizer, text)
    projected = _loss_mask_from_char_mask(char_mask, char_spans)
    split_char_token_indexes = [
        index
        for index, span in enumerate(char_spans)
        if span[0] <= trainable_char < span[1]
    ]

    assert tokenizer.decode(token_ids) == text
    assert len(split_char_token_indexes) > 1
    assert all(projected[index] == 1 for index in split_char_token_indexes)
    assert projected[split_char_token_indexes[0] - 1] == 0
    assert projected[split_char_token_indexes[-1] + 1] == 0


def test_encode_segments_appends_eod_and_can_skip_it(tokenizer: TRIE_TOKENIZER):
    encoded = encode_segments(tokenizer, [Segment("abc", True), Segment("def", False)])
    assert tokenizer.decode(encoded.input_ids[:-1]) == "abcdef"
    assert encoded.loss_mask[-1] == 0

    encoded_with_trainable_eod = encode_segments(tokenizer, [Segment("abc", True)], eod_trainable=True)
    assert tokenizer.decode(encoded_with_trainable_eod.input_ids) == "abc<|endoftext|>"
    assert encoded_with_trainable_eod.loss_mask[-1] == 1

    no_eod = encode_segments(tokenizer, [Segment("abc", True)], append_eod=False)
    assert tokenizer.decode(no_eod.input_ids) == "abc"
    assert no_eod.loss_mask == [1] * len(no_eod.input_ids)


def test_eod_token_id_returns_single_endoftext_token(tokenizer: TRIE_TOKENIZER):
    assert eod_token_id(tokenizer) == tokenizer.token2idx[b"<|endoftext|>"]


def test_encode_separator_produces_masked_newline(tokenizer: TRIE_TOKENIZER):
    separator = _encode_separator(tokenizer)
    assert tokenizer.decode(separator.input_ids) == "\n"
    assert separator.loss_mask == [0] * len(separator.input_ids)


def test_build_document_from_record_writes_atomic_special_token_ids(
    tokenizer: TRIE_TOKENIZER,
    chat_template,
):
    record = {
        "messages": [
            {"role": "user", "content": "请调用工具。"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"function": {"name": "demo", "arguments": {}}}],
            },
        ]
    }

    encoded = build_document_from_record(record, tokenizer=tokenizer, template=chat_template)
    decoded = tokenizer.decode(encoded.input_ids)

    assert "<think>" in decoded
    assert "<tool_call>" in decoded
    assert 65533 in encoded.input_ids
    assert 65534 in encoded.input_ids
    assert 65531 in encoded.input_ids
    assert 65532 == encoded.input_ids[-1]


def test_build_document_from_record_trains_only_final_assistant_with_added_think(
    tokenizer: TRIE_TOKENIZER,
    chat_template,
    my_sample_record: dict,
):
    encoded = build_document_from_record(my_sample_record, tokenizer=tokenizer, template=chat_template)
    full_text = tokenizer.decode(encoded.input_ids[:-1])
    trainable_text = masked_text(tokenizer, encoded)
    _, expected_no_think_text, _ = final_pattern_chunks()

    assert full_text == expected_no_think_text.removesuffix(EOD_TOKEN)
    assert trainable_text.lstrip(" ") == (
        "上海今天多云，约 28°C，湿度 72%，东南风 3 级；空气质量为优，AQI 45。整体适合晚上跑步，建议避开闷热时段，控制强度并注意补水。"
        + "<|im_end|>\n<|endoftext|>"
    )
    assert NO_THINKING_PREFIX in full_text
    assert NO_THINKING_PREFIX not in trainable_text
    assert ASSISTANT_PREFIX not in trainable_text
    assert "<tool_call>" not in trainable_text
    assert encoded.loss_mask[-1] == 1


def test_build_document_from_record_trains_existing_think_sample(
    tokenizer: TRIE_TOKENIZER,
    chat_template,
    think_sample_record: dict,
):
    encoded = build_document_from_record(think_sample_record, tokenizer=tokenizer, template=chat_template)
    full_text = tokenizer.decode(encoded.input_ids[:-1])
    trainable_text = masked_text(tokenizer, encoded)

    assert full_text == read_text_auto(THINK_SAMPLE_OUTPUT)
    assert trainable_text.lstrip(" ") == "<think>\n刚才的结果是 180。\n180 / 4 = 45。\n</think>\n\n结果是 45。<|im_end|>\n<|endoftext|>"
    assert ASSISTANT_PREFIX not in trainable_text


def test_build_document_from_record_handles_malformed_closing_think_only(
    tokenizer: TRIE_TOKENIZER,
    chat_template,
):
    record = {
        "messages": [
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": "</think>\n答案"},
        ]
    }
    encoded = build_document_from_record(record, tokenizer=tokenizer, template=chat_template)
    assert masked_text(tokenizer, encoded).lstrip(" ") == f"{NO_THINKING_PREFIX}答案<|im_end|>\n<|endoftext|>"


def test_build_document_from_record_trains_final_tool_calls_when_content_empty(
    tokenizer: TRIE_TOKENIZER,
    chat_template,
):
    record = {
        "messages": [
            {"role": "user", "content": "查天气"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "function": {
                            "name": "get_weather",
                            "arguments": {"city": "上海"},
                        }
                    }
                ],
            },
        ]
    }
    encoded = build_document_from_record(record, tokenizer=tokenizer, template=chat_template)
    trainable_text = masked_text(tokenizer, encoded)
    assert trainable_text.lstrip(" ") == (
        "\n\n\n<tool_call>\n"
        + "<invoke name=\"get_weather\">\n"
        + "<parameter name=\"city\">上海</parameter>\n"
        + "</invoke>\n"
        + "</tool_call><|im_end|>\n<|endoftext|>"
    )
    assert NO_THINKING_PREFIX not in trainable_text


def test_build_document_from_record_trims_trailing_tool_results(
    tokenizer: TRIE_TOKENIZER,
    chat_template,
):
    record = {
        "messages": [
            {"role": "user", "content": "查天气"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "function": {
                            "name": "get_weather",
                            "arguments": {"city": "上海"},
                        }
                    }
                ],
            },
            {"role": "tool", "name": "get_weather", "content": "上海晴天"},
        ]
    }
    encoded = build_document_from_record(record, tokenizer=tokenizer, template=chat_template)
    full_text = tokenizer.decode(encoded.input_ids)
    trainable_text = masked_text(tokenizer, encoded)

    assert "<tool_call>" in trainable_text
    assert "<parameter name=\"city\">上海</parameter>" in trainable_text
    assert "上海晴天" not in full_text
    assert "上海晴天" not in trainable_text


def test_trim_trailing_tool_messages_keeps_middle_tool_context():
    messages = [
        {"role": "user", "content": "q1"},
        {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "demo", "arguments": {}}}]},
        {"role": "tool", "name": "demo", "content": "tool result"},
        {"role": "assistant", "content": "final"},
        {"role": "tool", "name": "demo2", "content": "trailing"},
        {"role": "tool", "name": "demo3", "content": "trailing2"},
    ]

    trimmed = trim_trailing_tool_messages(messages)

    assert [message["role"] for message in trimmed] == ["user", "assistant", "tool", "assistant"]
    assert trimmed[2]["content"] == "tool result"
    assert messages[-1]["content"] == "trailing2"


def test_build_documents_from_sources_logs_trailing_tool_trim_info(
    tokenizer: TRIE_TOKENIZER,
    chat_template,
):
    record = {
        "messages": [
            {"role": "user", "content": "查天气"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"function": {"name": "get_weather", "arguments": {"city": "上海"}}}],
            },
            {"role": "tool", "name": "get_weather", "content": "上海晴天"},
            {"role": "tool", "name": "get_air_quality", "content": "空气优"},
        ]
    }
    source = JsonlSourceLine(
        text=json.dumps(record, ensure_ascii=False),
        source_path="tools.jsonl",
        line_number=9,
    )
    events = []

    documents = list(
        build_documents_from_sources(
            [source],
            tokenizer=tokenizer,
            template=chat_template,
            error_callback=events.append,
        )
    )

    full_text = tokenizer.decode(documents[0].input_ids)
    trainable_text = masked_text(tokenizer, documents[0])
    assert "上海晴天" not in full_text
    assert "空气优" not in full_text
    assert "<tool_call>" in trainable_text
    assert events == [
        {
            "event_type": "info",
            "stage": "render-tokenize",
            "label": "trim_trailing_tool_messages",
            "message": "Trimmed trailing tool messages before SFT rendering.",
            "source_path": "tools.jsonl",
            "line_number": 9,
            "trimmed_trailing_tools": 2,
            "record_summary": events[0]["record_summary"],
        }
    ]
    assert events[0]["record_summary"]["roles"] == ["user", "assistant", "tool", "tool"]


def test_build_document_from_record_uses_override_date_and_location(
    tokenizer: TRIE_TOKENIZER,
    chat_template,
):
    record = {
        "messages": [
            {"role": "assistant", "content": "答案"},
        ]
    }
    encoded = build_document_from_record(
        record,
        tokenizer=tokenizer,
        template=chat_template,
        current_date="2026-06-04",
        current_location="Beijing, China",
    )
    decoded = tokenizer.decode(encoded.input_ids[:-1])
    assert "Current date: 2026-06-04" in decoded
    assert "Current location: Beijing, China" in decoded


def test_pack_encoded_documents_pads_with_masked_eod_and_separator(tokenizer: TRIE_TOKENIZER):
    eod_id = eod_token_id(tokenizer)
    separator = _encode_separator(tokenizer)
    packed = list(
        pack_encoded_documents(
            [
                EncodedDocument(input_ids=[10, eod_id], loss_mask=[1, 1]),
                EncodedDocument(input_ids=[11, eod_id], loss_mask=[1, 1]),
            ],
            pack_length=6,
            pad_token_id=eod_id,
            separator=separator,
        )
    )
    assert len(packed) == 1
    assert tokenizer.decode(packed[0].input_ids) == f"\n".join(
        [tokenizer.decode([10, eod_id]), tokenizer.decode([11, eod_id])]
    ) + EOD_TOKEN
    assert packed[0].loss_mask[-1] == 0
    assert 0 in packed[0].loss_mask


def test_pack_encoded_documents_keeps_samples_atomic_and_validates_lengths(tokenizer: TRIE_TOKENIZER):
    eod_id = eod_token_id(tokenizer)
    packed = list(
        pack_encoded_documents(
            [
                EncodedDocument(input_ids=[1, 2, 3, eod_id], loss_mask=[1, 1, 1, 1]),
                EncodedDocument(input_ids=[4, 5, eod_id], loss_mask=[1, 1, 1]),
            ],
            pack_length=6,
            pad_token_id=eod_id,
            separator=EncodedDocument(input_ids=[99], loss_mask=[0]),
        )
    )
    assert [doc.input_ids for doc in packed] == [
        [1, 2, 3, eod_id, eod_id, eod_id],
        [4, 5, eod_id, eod_id, eod_id, eod_id],
    ]
    assert [doc.loss_mask for doc in packed] == [[1, 1, 1, 1, 0, 0], [1, 1, 1, 0, 0, 0]]

    exact_after_flush = list(
        pack_encoded_documents(
            [
                EncodedDocument(input_ids=[1, eod_id], loss_mask=[1, 1]),
                EncodedDocument(input_ids=[2, 3, 4, eod_id], loss_mask=[1, 1, 1, 1]),
            ],
            pack_length=4,
            pad_token_id=eod_id,
            separator=EncodedDocument(input_ids=[99], loss_mask=[0]),
        )
    )
    assert [doc.input_ids for doc in exact_after_flush] == [
        [1, eod_id, eod_id, eod_id],
        [2, 3, 4, eod_id],
    ]

    with pytest.raises(ValueError, match="positive integer"):
        list(pack_encoded_documents([], pack_length=0, pad_token_id=eod_id))

    with pytest.raises(ValueError, match="identical lengths"):
        list(
            pack_encoded_documents(
                [EncodedDocument(input_ids=[1, 2], loss_mask=[1])],
                pack_length=2,
                pad_token_id=eod_id,
            )
        )

    with pytest.raises(ValueError, match="exceeds pack_length"):
        list(
            pack_encoded_documents(
                [EncodedDocument(input_ids=[1, 2, 3], loss_mask=[1, 1, 1])],
                pack_length=2,
                pad_token_id=eod_id,
            )
        )


def test_pack_encoded_documents_best_fit_decreasing_reduces_padding_without_splitting(tokenizer: TRIE_TOKENIZER):
    eod_id = eod_token_id(tokenizer)
    separator = EncodedDocument(input_ids=[99], loss_mask=[0])
    documents = [
        EncodedDocument(input_ids=[1, 2, 3, 4, eod_id], loss_mask=[1, 1, 1, 1, 1]),
        EncodedDocument(input_ids=[5, 6, 7, 8, eod_id], loss_mask=[1, 1, 1, 1, 1]),
        EncodedDocument(input_ids=[10, 11, eod_id], loss_mask=[1, 1, 1]),
        EncodedDocument(input_ids=[12, 13, eod_id], loss_mask=[1, 1, 1]),
    ]

    ordered = list(
        pack_encoded_documents(
            documents,
            pack_length=10,
            pad_token_id=eod_id,
            separator=separator,
        )
    )
    optimized = list(
        pack_encoded_documents_best_fit_decreasing(
            documents,
            pack_length=10,
            pad_token_id=eod_id,
            separator=separator,
        )
    )

    assert len(ordered) == 3
    assert len(optimized) == 2
    optimized_text = [doc.input_ids for doc in optimized]
    assert optimized_text == [
        [1, 2, 3, 4, eod_id, 99, 10, 11, eod_id, eod_id],
        [5, 6, 7, 8, eod_id, 99, 12, 13, eod_id, eod_id],
    ]
    assert [doc.loss_mask for doc in optimized] == [
        [1, 1, 1, 1, 1, 0, 1, 1, 1, 0],
        [1, 1, 1, 1, 1, 0, 1, 1, 1, 0],
    ]


def test_build_binidx_dataset_best_fit_decreasing_packs_each_jsonl_shard_then_merges_output(
    tmp_path,
    monkeypatch,
):
    class FakeTokenizer:
        def encode(self, text):
            if text == EOD_TOKEN:
                return [0]
            if text == "\n":
                return [99]
            raise AssertionError(f"unexpected encode call: {text!r}")

    fake_documents = {
        "large-a": EncodedDocument(input_ids=[1] * 5, loss_mask=[1] * 5),
        "large-b": EncodedDocument(input_ids=[2] * 5, loss_mask=[1] * 5),
        "small-a": EncodedDocument(input_ids=[3] * 3, loss_mask=[1] * 3),
        "small-b": EncodedDocument(input_ids=[4] * 3, loss_mask=[1] * 3),
        "too-long": EncodedDocument(input_ids=[5] * 10, loss_mask=[1] * 10),
    }

    def fake_build_documents_from_sources(sources, **_kwargs):
        for source in sources:
            yield fake_documents[source.text]

    monkeypatch.setattr(sft_binidx, "TRIE_TOKENIZER", lambda *_args, **_kwargs: FakeTokenizer())
    monkeypatch.setattr(sft_binidx, "load_chat_template", lambda _path: object())
    monkeypatch.setattr(sft_binidx, "build_documents_from_sources", fake_build_documents_from_sources)

    first_path = tmp_path / "first.jsonl"
    second_path = tmp_path / "second.jsonl"
    first_path.write_text("large-a\nlarge-b\n", encoding="utf-8")
    second_path.write_text("small-a\nsmall-b\ntoo-long\n", encoding="utf-8")
    fake_vocab_path = tmp_path / "fake-vocab.txt"
    fake_template_path = tmp_path / "fake-template.jinja"
    fake_vocab_path.write_text("fake vocab\n", encoding="utf-8")
    fake_template_path.write_text("fake template\n", encoding="utf-8")
    output_prefix = str(tmp_path / "merged")

    stats = build_binidx_dataset(
        [str(first_path), str(second_path)],
        output_prefix=output_prefix,
        vocab_path=str(fake_vocab_path),
        template_path=str(fake_template_path),
        n_epoch=1,
        seed=123,
        pack_length=9,
        shuffle=False,
        pack_strategy="best-fit-decreasing",
    )

    token_ds = MMapIndexedDataset(output_prefix)
    mask_ds = MMapIndexedDataset(output_prefix + ".mask")
    token_documents = [token_ds[index].astype(int).tolist() for index in range(len(token_ds))]
    mask_documents = [mask_ds[index].astype(int).tolist() for index in range(len(mask_ds))]

    assert stats["source_files"] == 2
    assert stats["source_lines"] == 5
    assert stats["source_documents"] == 5
    assert stats["filtered_documents"] == 1
    assert stats["documents"] == 3
    assert stats["pack_strategy"] == "best-fit-decreasing"
    assert sorted(path.name for path in tmp_path.glob("merged*")) == [
        "merged.bin",
        "merged.idx",
        "merged.mask.bin",
        "merged.mask.idx",
    ]
    assert token_documents == [
        [1, 1, 1, 1, 1, 0, 0, 0, 0],
        [2, 2, 2, 2, 2, 0, 0, 0, 0],
        [3, 3, 3, 99, 4, 4, 4, 0, 0],
    ]
    assert mask_documents == [
        [1, 1, 1, 1, 1, 0, 0, 0, 0],
        [1, 1, 1, 1, 1, 0, 0, 0, 0],
        [1, 1, 1, 0, 1, 1, 1, 0, 0],
    ]


def test_build_binidx_dataset_best_fit_decreasing_can_group_jsonl_shards(
    tmp_path,
    monkeypatch,
):
    class FakeTokenizer:
        def encode(self, text):
            if text == EOD_TOKEN:
                return [0]
            if text == "\n":
                return [99]
            raise AssertionError(f"unexpected encode call: {text!r}")

    fake_documents = {
        "large-a": EncodedDocument(input_ids=[1] * 5, loss_mask=[1] * 5),
        "large-b": EncodedDocument(input_ids=[2] * 5, loss_mask=[1] * 5),
        "small-a": EncodedDocument(input_ids=[3] * 3, loss_mask=[1] * 3),
        "small-b": EncodedDocument(input_ids=[4] * 3, loss_mask=[1] * 3),
    }

    def fake_build_documents_from_sources(sources, **_kwargs):
        for source in sources:
            yield fake_documents[source.text]

    monkeypatch.setattr(sft_binidx, "TRIE_TOKENIZER", lambda *_args, **_kwargs: FakeTokenizer())
    monkeypatch.setattr(sft_binidx, "load_chat_template", lambda _path: object())
    monkeypatch.setattr(sft_binidx, "build_documents_from_sources", fake_build_documents_from_sources)

    first_path = tmp_path / "first.jsonl"
    second_path = tmp_path / "second.jsonl"
    first_path.write_text("large-a\nlarge-b\n", encoding="utf-8")
    second_path.write_text("small-a\nsmall-b\n", encoding="utf-8")
    fake_vocab_path = tmp_path / "fake-vocab.txt"
    fake_template_path = tmp_path / "fake-template.jinja"
    fake_vocab_path.write_text("fake vocab\n", encoding="utf-8")
    fake_template_path.write_text("fake template\n", encoding="utf-8")
    output_prefix = str(tmp_path / "grouped")

    stats = build_binidx_dataset(
        [str(first_path), str(second_path)],
        output_prefix=output_prefix,
        vocab_path=str(fake_vocab_path),
        template_path=str(fake_template_path),
        n_epoch=1,
        seed=123,
        pack_length=9,
        shuffle=False,
        pack_strategy="best-fit-decreasing",
        pack_shard_group_size=2,
        num_workers=2,
    )

    token_ds = MMapIndexedDataset(output_prefix)
    mask_ds = MMapIndexedDataset(output_prefix + ".mask")
    token_documents = [token_ds[index].astype(int).tolist() for index in range(len(token_ds))]
    mask_documents = [mask_ds[index].astype(int).tolist() for index in range(len(mask_ds))]

    assert stats["source_files"] == 2
    assert stats["source_lines"] == 4
    assert stats["source_documents"] == 4
    assert stats["filtered_documents"] == 0
    assert stats["documents"] == 2
    assert stats["pack_strategy"] == "best-fit-decreasing"
    assert stats["pack_shard_group_size"] == 2
    assert token_documents == [
        [1, 1, 1, 1, 1, 99, 3, 3, 3],
        [2, 2, 2, 2, 2, 99, 4, 4, 4],
    ]
    assert mask_documents == [
        [1, 1, 1, 1, 1, 0, 1, 1, 1],
        [1, 1, 1, 1, 1, 0, 1, 1, 1],
    ]


def test_build_binidx_dataset_best_fit_cache_reuses_completed_groups(tmp_path, monkeypatch):
    class FakeTokenizer:
        def encode(self, text):
            if text == EOD_TOKEN:
                return [0]
            if text == "\n":
                return [99]
            raise AssertionError(f"unexpected encode call: {text!r}")

    fake_documents = {
        "large-a": EncodedDocument(input_ids=[1] * 5, loss_mask=[1] * 5),
        "small-a": EncodedDocument(input_ids=[2] * 3, loss_mask=[1] * 3),
    }

    def fake_build_documents_from_sources(sources, **_kwargs):
        for source in sources:
            yield fake_documents[source.text]

    monkeypatch.setattr(sft_binidx, "TRIE_TOKENIZER", lambda *_args, **_kwargs: FakeTokenizer())
    monkeypatch.setattr(sft_binidx, "load_chat_template", lambda _path: object())
    monkeypatch.setattr(sft_binidx, "build_documents_from_sources", fake_build_documents_from_sources)

    input_path = tmp_path / "first.jsonl"
    input_path.write_text("large-a\nsmall-a\n", encoding="utf-8")
    fake_vocab_path = tmp_path / "fake-vocab.txt"
    fake_template_path = tmp_path / "fake-template.jinja"
    fake_vocab_path.write_text("fake vocab\n", encoding="utf-8")
    fake_template_path.write_text("fake template\n", encoding="utf-8")
    cache_dir = tmp_path / "cache"
    first_prefix = str(tmp_path / "first_out")

    first_stats = build_binidx_dataset(
        [str(input_path)],
        output_prefix=first_prefix,
        vocab_path=str(fake_vocab_path),
        template_path=str(fake_template_path),
        n_epoch=1,
        seed=123,
        pack_length=9,
        shuffle=False,
        pack_strategy="best-fit-decreasing",
        pack_cache_dir=str(cache_dir),
    )

    cache_files = sorted(path.name for path in cache_dir.iterdir())
    assert any(name.endswith(".meta.json") for name in cache_files)

    def fail_build_documents_from_sources(_sources, **_kwargs):
        raise AssertionError("cached group should skip render/tokenize")

    monkeypatch.setattr(sft_binidx, "build_documents_from_sources", fail_build_documents_from_sources)
    cached_prefix = str(tmp_path / "cached_out")
    cached_stats = build_binidx_dataset(
        [str(input_path)],
        output_prefix=cached_prefix,
        vocab_path=str(fake_vocab_path),
        template_path=str(fake_template_path),
        n_epoch=1,
        seed=123,
        pack_length=9,
        shuffle=False,
        pack_strategy="best-fit-decreasing",
        pack_cache_dir=str(cache_dir),
    )

    assert cached_stats["source_lines"] == first_stats["source_lines"] == 2
    assert cached_stats["source_documents"] == first_stats["source_documents"] == 2
    assert cached_stats["filtered_documents"] == first_stats["filtered_documents"] == 0
    assert Path(data_file_path(cached_prefix)).read_bytes() == Path(data_file_path(first_prefix)).read_bytes()
    assert Path(mask_file_path(cached_prefix)).read_bytes() == Path(mask_file_path(first_prefix)).read_bytes()


def test_best_fit_cache_handles_empty_groups_on_build_and_reuse(tmp_path, monkeypatch):
    malformed = tmp_path / "bad.jsonl"
    malformed.write_text("{bad json\n", encoding="utf-8")
    long_sample = tmp_path / "long.jsonl"
    record = {
        "messages": [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Answer " * 400},
        ],
    }
    long_sample.write_text(json.dumps(record) + "\n", encoding="utf-8")
    options = dict(
        vocab_path=str(VOCAB_PATH),
        template_path=str(TEMPLATE_PATH),
        n_epoch=1,
        seed=0,
        pack_length=256,
        pack_strategy="best-fit-decreasing",
        pack_shard_group_size=1,
        shuffle=False,
    )
    inputs = [str(malformed), str(long_sample), str(THINK_SAMPLE_PATH)]
    plain = str(tmp_path / "plain")
    first = str(tmp_path / "first")
    reused = str(tmp_path / "reused")
    cache_dir = str(tmp_path / "cache")
    plain_stats = build_binidx_dataset(inputs, output_prefix=plain, **options)
    first_stats = build_binidx_dataset(inputs, output_prefix=first, pack_cache_dir=cache_dir, **options)

    def fail_build(*args, **kwargs):
        pytest.fail("All groups, including empty groups, should have a usable cache entry.")

    monkeypatch.setattr(sft_binidx, "build_documents_from_sources", fail_build)
    reused_stats = build_binidx_dataset(inputs, output_prefix=reused, pack_cache_dir=cache_dir, **options)

    for key in ("documents", "tokens", "trainable_tokens", "source_lines", "source_documents"):
        assert first_stats[key] == reused_stats[key] == plain_stats[key]
    for stats in (plain_stats, first_stats, reused_stats):
        assert stats["documents"] == stats["skipped_documents"] == stats["filtered_documents"] == 1
    for suffix in (".bin", ".idx", ".mask.bin", ".mask.idx"):
        assert Path(first + suffix).read_bytes() == Path(reused + suffix).read_bytes() == Path(plain + suffix).read_bytes()


def test_collect_filtered_documents_drops_too_long_samples_after_tokenization():
    documents = [
        EncodedDocument(input_ids=[1, 2], loss_mask=[1, 1]),
        EncodedDocument(input_ids=[3, 4, 5], loss_mask=[1, 1, 1]),
    ]
    kept, filtered = collect_filtered_documents(documents, max_length=2)

    assert [doc.input_ids for doc in kept] == [[1, 2]]
    assert filtered == 1


def test_pad_encoded_documents_pads_each_document_and_validates_lengths(tokenizer: TRIE_TOKENIZER):
    eod_id = eod_token_id(tokenizer)
    padded = list(
        pad_encoded_documents(
            [EncodedDocument(input_ids=[1, 2], loss_mask=[0, 1])],
            pad_length=4,
            pad_token_id=eod_id,
        )
    )
    assert padded[0].input_ids == [1, 2, eod_id, eod_id]
    assert padded[0].loss_mask == [0, 1, 0, 0]

    with pytest.raises(ValueError, match="positive integer"):
        list(pad_encoded_documents([], pad_length=0, pad_token_id=eod_id))

    assert (
        list(
            pad_encoded_documents(
                [EncodedDocument(input_ids=[1, 2, 3], loss_mask=[1, 1, 1])],
                pad_length=2,
                pad_token_id=eod_id,
            )
        )
        == []
    )

    with pytest.raises(ValueError, match="identical lengths"):
        list(
            pad_encoded_documents(
                [EncodedDocument(input_ids=[1, 2], loss_mask=[1])],
                pad_length=2,
                pad_token_id=eod_id,
            )
        )


def test_load_helpers_and_shuffle(tmp_path):
    template_path = tmp_path / "template.jinja"
    template_path.write_text("hello", encoding="utf-8")
    template = load_chat_template(str(template_path))
    assert hasattr(template, "render")

    input_path = tmp_path / "sample.jsonl"
    input_path.write_text("\n".join(["a", "", "b"]) + "\n", encoding="utf-8")
    assert load_non_empty_lines(str(input_path)) == ["a", "b"]

    shuffled = shuffled_epoch_lines(["a", "b"], 2, random.Random(0))
    assert sorted(shuffled) == ["a", "a", "b", "b"]
    not_shuffled = shuffled_epoch_lines(["a", "b"], 2, random.Random(0), shuffle=False)
    assert not_shuffled == ["a", "b", "a", "b"]


def test_load_jsonl_sources_supports_utf8_chinese_bom_and_parallel_reads(tmp_path):
    first_path = tmp_path / "first.jsonl"
    second_path = tmp_path / "second.jsonl"
    first_path.write_text(
        "\ufeff"
        + json.dumps({"messages": [{"role": "assistant", "content": "中文答案一"}]}, ensure_ascii=False)
        + "\n\n",
        encoding="utf-8",
    )
    second_path.write_text(
        json.dumps({"messages": [{"role": "assistant", "content": "中文答案二"}]}, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    sources = load_jsonl_sources([str(first_path), str(second_path)], num_workers=2)

    assert [source.line_number for source in sources] == [1, 1]
    assert [json.loads(source.text)["messages"][0]["content"] for source in sources] == [
        "中文答案一",
        "中文答案二",
    ]
    assert normalize_input_paths(str(first_path)) == [str(first_path)]
    assert normalize_input_paths([first_path, second_path]) == [str(first_path), str(second_path)]
    with pytest.raises(ValueError, match="At least one"):
        normalize_input_paths([])


def test_normalize_input_paths_expands_jsonl_directory_recursively_sorted(tmp_path):
    input_dir = tmp_path / "inputs"
    input_dir.mkdir()
    (input_dir / "b.jsonl").write_text('{"messages":[]}\n', encoding="utf-8")
    (input_dir / "a.jsonl").write_text('{"messages":[]}\n', encoding="utf-8")
    (input_dir / "notes.txt").write_text("skip me\n", encoding="utf-8")
    nested = input_dir / "nested"
    nested.mkdir()
    (nested / "c.jsonl").write_text('{"messages":[]}\n', encoding="utf-8")
    (nested / "d.JSONL").write_text('{"messages":[]}\n', encoding="utf-8")

    assert normalize_input_paths(str(input_dir)) == [
        str(input_dir / "a.jsonl"),
        str(input_dir / "b.jsonl"),
        str(nested / "c.jsonl"),
        str(nested / "d.JSONL"),
    ]

    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    with pytest.raises(ValueError, match=r"No \.jsonl files"):
        normalize_input_paths(str(empty_dir))


def test_shuffled_epoch_sources_keeps_source_metadata():
    sources = [
        JsonlSourceLine(text="a", source_path="a.jsonl", line_number=1),
        JsonlSourceLine(text="b", source_path="b.jsonl", line_number=2),
    ]
    shuffled = shuffled_epoch_sources(sources, 2, random.Random(0))
    assert sorted((source.source_path, source.line_number) for source in shuffled) == [
        ("a.jsonl", 1),
        ("a.jsonl", 1),
        ("b.jsonl", 2),
        ("b.jsonl", 2),
    ]
    not_shuffled = shuffled_epoch_sources(sources, 2, random.Random(0), shuffle=False)
    assert [(source.source_path, source.line_number) for source in not_shuffled] == [
        ("a.jsonl", 1),
        ("b.jsonl", 2),
        ("a.jsonl", 1),
        ("b.jsonl", 2),
    ]


def test_compile_chat_template_and_env():
    env = _build_jinja_env()
    assert "tojson" in env.filters
    template = compile_chat_template("{{ value | tojson(ensure_ascii=False) }}")
    assert template.render(value={"x": "好"}) == '{"x": "好"}'


def test_path_helpers_and_default_output_prefix(tmp_path):
    prefix = str(tmp_path / "demo")
    assert index_file_path(prefix).endswith(".idx")
    assert data_file_path(prefix).endswith(".bin")
    assert mask_prefix_path(prefix).endswith(".mask")
    assert mask_file_path(prefix).endswith(".mask.bin")
    assert default_output_prefix(str(tmp_path / "file.jsonl")) == str((tmp_path / "file").resolve())
    assert default_output_prefix([str(tmp_path / "file.jsonl")]) == str((tmp_path / "file").resolve())
    input_dir = tmp_path / "input_dir"
    input_dir.mkdir()
    assert default_output_prefix(str(input_dir)) == str(input_dir.resolve())
    with pytest.raises(ValueError, match="out-prefix"):
        default_output_prefix([str(tmp_path / "a.jsonl"), str(tmp_path / "b.jsonl")])


def test_write_documents_writes_token_and_mask_sidecar(tmp_path):
    output_prefix = str(tmp_path / "packed")
    stats = write_documents(
        output_prefix,
        [EncodedDocument(input_ids=[1, 2, 3], loss_mask=[0, 1, 0])],
        token_dtype=np.uint16,
        mask_dtype=np.uint8,
    )

    token_ds = MMapIndexedDataset(output_prefix)
    mask_ds = MMapIndexedDataset(output_prefix + ".mask")
    assert token_ds[0].astype(int).tolist() == [1, 2, 3]
    assert mask_ds[0].astype(int).tolist() == [0, 1, 0]
    assert stats["documents"] == 1
    assert stats["tokens"] == 3
    assert stats["trainable_tokens"] == 1
    assert stats["mask_path"].endswith(".mask.bin")


def test_write_documents_rejects_mask_length_mismatch(tmp_path):
    with pytest.raises(ValueError, match="identical lengths"):
        write_documents(
            str(tmp_path / "bad"),
            [EncodedDocument(input_ids=[1, 2], loss_mask=[1])],
        )


def test_build_binidx_dataset_writes_token_and_mask_sidecar_for_my_sample(tmp_path):
    input_path = tmp_path / "sample.jsonl"
    input_path.write_text(MY_SAMPLE_PATH.read_text(encoding="utf-8"), encoding="utf-8")
    output_prefix = str(tmp_path / "packed")

    stats = build_binidx_dataset(
        str(input_path),
        output_prefix=output_prefix,
        vocab_path=str(VOCAB_PATH),
        template_path=str(TEMPLATE_PATH),
        n_epoch=1,
        seed=7,
    )

    token_ds = MMapIndexedDataset(output_prefix)
    mask_ds = MMapIndexedDataset(output_prefix + ".mask")
    tokens = token_ds[0].astype(int).tolist()
    mask = mask_ds[0].astype(int).tolist()

    assert stats["documents"] == 1
    assert stats["source_documents"] == 1
    assert stats["source_lines"] == 1
    assert stats["epochs"] == 1
    assert stats["pack_length"] is None
    assert len(tokens) == len(mask)
    assert sum(mask) > 0
    _, expected_no_think_text, _ = final_pattern_chunks()
    tokenizer_obj = TRIE_TOKENIZER(str(VOCAB_PATH), strict_length=True)
    assert tokenizer_decode(tokenizer_obj, tokens) == expected_no_think_text + EOD_TOKEN
    assert tokens[-1] == 65532
    assert mask[-1] == 1


def tokenizer_decode(tokenizer: TRIE_TOKENIZER, token_ids: list[int]) -> str:
    return tokenizer.decode(token_ids)


def test_build_binidx_dataset_matches_final_pattern_when_packed(tmp_path):
    think_record, no_think_record = final_pattern_records()
    input_path = tmp_path / "packed.jsonl"
    input_path.write_text(
        "\n".join(
            [
                json.dumps(think_record, ensure_ascii=False),
                json.dumps(no_think_record, ensure_ascii=False),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    output_prefix = str(tmp_path / "packed_fixed")
    tokenizer_obj = TRIE_TOKENIZER(str(VOCAB_PATH), strict_length=True)
    expected_text = read_text_auto(FINAL_PATTERN_PATH)
    pack_length = len(tokenizer_obj.encode(expected_text))

    stats = build_binidx_dataset(
        str(input_path),
        output_prefix=output_prefix,
        vocab_path=str(VOCAB_PATH),
        template_path=str(TEMPLATE_PATH),
        n_epoch=1,
        seed=7,
        pack_length=pack_length,
    )

    token_ds = MMapIndexedDataset(output_prefix)
    mask_ds = MMapIndexedDataset(output_prefix + ".mask")
    tokens = token_ds[0].astype(int).tolist()
    mask = mask_ds[0].astype(int).tolist()
    decoded = tokenizer_obj.decode(tokens)

    assert stats["documents"] == 1
    assert stats["source_documents"] == 2
    assert stats["pack_length"] == pack_length
    assert decoded == expected_text
    assert len(tokens) == len(mask) == pack_length

    expected_first_text, _, _ = final_pattern_chunks()
    separator_ids = tokenizer_obj.encode("\n")
    separator_start = len(tokenizer_obj.encode(expected_first_text))
    assert tokens[separator_start:separator_start + len(separator_ids)] == separator_ids
    assert mask[separator_start:separator_start + len(separator_ids)] == [0] * len(separator_ids)


def test_build_binidx_dataset_padding_keeps_tail_eod_mask_zero(tmp_path):
    tokenizer_obj = TRIE_TOKENIZER(str(VOCAB_PATH), strict_length=True)
    input_path = tmp_path / "single.jsonl"
    input_path.write_text(THINK_SAMPLE_PATH.read_text(encoding="utf-8"), encoding="utf-8")
    output_prefix = str(tmp_path / "single_out")
    document = build_document_from_record(
        json.loads(THINK_SAMPLE_PATH.read_text(encoding="utf-8").splitlines()[0]),
        tokenizer=tokenizer_obj,
        template=load_chat_template(str(TEMPLATE_PATH)),
    )
    pack_length = len(document.input_ids) + 3

    build_binidx_dataset(
        str(input_path),
        output_prefix=output_prefix,
        vocab_path=str(VOCAB_PATH),
        template_path=str(TEMPLATE_PATH),
        n_epoch=1,
        seed=7,
        pack_length=pack_length,
    )
    mask_ds = MMapIndexedDataset(output_prefix + ".mask")
    mask = mask_ds[0].astype(int).tolist()
    assert mask[-3:] == [0, 0, 0]


def test_build_binidx_dataset_filters_too_long_samples_before_packing(tmp_path):
    tokenizer_obj = TRIE_TOKENIZER(str(VOCAB_PATH), strict_length=True)
    template = load_chat_template(str(TEMPLATE_PATH))
    keep_record = {"messages": [{"role": "assistant", "content": "short keep"}]}
    drop_record = {"messages": [{"role": "assistant", "content": "long drop " * 200}]}
    keep_len = len(build_document_from_record(keep_record, tokenizer=tokenizer_obj, template=template).input_ids)
    drop_len = len(build_document_from_record(drop_record, tokenizer=tokenizer_obj, template=template).input_ids)
    assert drop_len > keep_len

    input_path = tmp_path / "filter_pack.jsonl"
    input_path.write_text(
        "\n".join(json.dumps(record, ensure_ascii=False) for record in [keep_record, drop_record]) + "\n",
        encoding="utf-8",
    )
    output_prefix = str(tmp_path / "filter_pack")

    stats = build_binidx_dataset(
        str(input_path),
        output_prefix=output_prefix,
        vocab_path=str(VOCAB_PATH),
        template_path=str(TEMPLATE_PATH),
        n_epoch=1,
        seed=123,
        pack_length=keep_len + 4,
        shuffle=False,
    )

    token_ds = MMapIndexedDataset(output_prefix)
    decoded = tokenizer_obj.decode(token_ds[0].astype(int).tolist())
    assert stats["source_documents"] == 2
    assert stats["filtered_documents"] == 1
    assert stats["documents"] == 1
    assert stats["pack_strategy"] == "ordered"
    assert "short keep" in decoded
    assert "long drop" not in decoded


def test_build_binidx_dataset_shuffles_epochs_deterministically(tmp_path):
    input_path = tmp_path / "sample.jsonl"
    records = [
        {"messages": [{"role": "assistant", "content": "a"}]},
        {"messages": [{"role": "assistant", "content": "b"}]},
    ]
    input_path.write_text(
        "\n".join(json.dumps(record, ensure_ascii=False) for record in records) + "\n",
        encoding="utf-8",
    )
    prefix_one = str(tmp_path / "one")
    prefix_two = str(tmp_path / "two")

    build_binidx_dataset(
        str(input_path),
        output_prefix=prefix_one,
        vocab_path=str(VOCAB_PATH),
        template_path=str(TEMPLATE_PATH),
        n_epoch=3,
        seed=11,
    )
    build_binidx_dataset(
        str(input_path),
        output_prefix=prefix_two,
        vocab_path=str(VOCAB_PATH),
        template_path=str(TEMPLATE_PATH),
        n_epoch=3,
        seed=11,
    )

    assert Path(data_file_path(prefix_one)).read_bytes() == Path(data_file_path(prefix_two)).read_bytes()
    assert Path(mask_file_path(prefix_one)).read_bytes() == Path(mask_file_path(prefix_two)).read_bytes()


def test_build_binidx_dataset_accepts_multiple_utf8_jsonl_files_with_workers(tmp_path):
    first_path = tmp_path / "first.jsonl"
    second_path = tmp_path / "second.jsonl"
    first_record = {"messages": [{"role": "assistant", "content": "中文答案一"}]}
    second_record = {"messages": [{"role": "assistant", "content": "中文答案二"}]}
    first_path.write_text(json.dumps(first_record, ensure_ascii=False) + "\n", encoding="utf-8")
    second_path.write_text(json.dumps(second_record, ensure_ascii=False) + "\n", encoding="utf-8")
    serial_prefix = str(tmp_path / "serial")
    parallel_prefix = str(tmp_path / "parallel")

    serial_stats = build_binidx_dataset(
        [str(first_path), str(second_path)],
        output_prefix=serial_prefix,
        vocab_path=str(VOCAB_PATH),
        template_path=str(TEMPLATE_PATH),
        n_epoch=2,
        seed=123,
        num_workers=1,
    )
    parallel_stats = build_binidx_dataset(
        [str(first_path), str(second_path)],
        output_prefix=parallel_prefix,
        vocab_path=str(VOCAB_PATH),
        template_path=str(TEMPLATE_PATH),
        n_epoch=2,
        seed=123,
        num_workers=2,
    )

    assert serial_stats["source_files"] == parallel_stats["source_files"] == 2
    assert serial_stats["source_lines"] == parallel_stats["source_lines"] == 2
    assert serial_stats["source_documents"] == parallel_stats["source_documents"] == 4
    assert parallel_stats["num_workers"] == 2
    assert Path(data_file_path(serial_prefix)).read_bytes() == Path(data_file_path(parallel_prefix)).read_bytes()
    assert Path(mask_file_path(serial_prefix)).read_bytes() == Path(mask_file_path(parallel_prefix)).read_bytes()

    tokenizer_obj = TRIE_TOKENIZER(str(VOCAB_PATH), strict_length=True)
    token_ds = MMapIndexedDataset(parallel_prefix)
    mask_ds = MMapIndexedDataset(parallel_prefix + ".mask")
    decoded_documents = [tokenizer_obj.decode(token_ds[index].astype(int).tolist()) for index in range(len(token_ds))]
    trainable_documents = [
        tokenizer_obj.decode(
            [
                token_id
                for token_id, keep in zip(
                    token_ds[index].astype(int).tolist(),
                    mask_ds[index].astype(int).tolist(),
                )
                if keep == 1
            ]
        )
        for index in range(len(token_ds))
    ]
    assert any("中文答案一" in text for text in decoded_documents)
    assert any("中文答案二" in text for text in decoded_documents)
    assert any("中文答案一" in text for text in trainable_documents)
    assert any("中文答案二" in text for text in trainable_documents)


def test_build_binidx_dataset_accepts_input_directory_and_custom_output_prefix(tmp_path):
    input_dir = tmp_path / "jsonl_parts"
    input_dir.mkdir()
    first_path = input_dir / "001.jsonl"
    second_path = input_dir / "002.jsonl"
    first_path.write_text(
        json.dumps({"messages": [{"role": "assistant", "content": "folder-answer-one"}]}, ensure_ascii=False)
        + "\n",
        encoding="utf-8",
    )
    second_path.write_text(
        json.dumps({"messages": [{"role": "assistant", "content": "folder-answer-two"}]}, ensure_ascii=False)
        + "\n",
        encoding="utf-8",
    )
    (input_dir / "README.txt").write_text("ignored\n", encoding="utf-8")
    output_prefix = str(tmp_path / "custom_sft_name")

    stats = build_binidx_dataset(
        str(input_dir),
        output_prefix=output_prefix,
        vocab_path=str(VOCAB_PATH),
        template_path=str(TEMPLATE_PATH),
        n_epoch=1,
        seed=123,
        num_workers=1,
        shuffle=False,
    )

    tokenizer_obj = TRIE_TOKENIZER(str(VOCAB_PATH), strict_length=True)
    token_ds = MMapIndexedDataset(output_prefix)
    decoded_documents = [tokenizer_obj.decode(token_ds[index].astype(int).tolist()) for index in range(len(token_ds))]
    assert stats["output_prefix"] == output_prefix
    assert stats["source_files"] == 2
    assert stats["source_lines"] == 2
    assert (tmp_path / "custom_sft_name.bin").exists()
    assert (tmp_path / "custom_sft_name.idx").exists()
    assert (tmp_path / "custom_sft_name.mask.bin").exists()
    assert (tmp_path / "custom_sft_name.mask.idx").exists()
    assert ["folder-answer-one" in text for text in decoded_documents] == [True, False]
    assert ["folder-answer-two" in text for text in decoded_documents] == [False, True]


def test_build_binidx_dataset_can_pad_each_unpacked_document(tmp_path):
    tokenizer_obj = TRIE_TOKENIZER(str(VOCAB_PATH), strict_length=True)
    records = [
        {"messages": [{"role": "assistant", "content": "pad-answer-one"}]},
        {"messages": [{"role": "assistant", "content": "pad-answer-two"}]},
    ]
    input_path = tmp_path / "pad.jsonl"
    input_path.write_text(
        "\n".join(json.dumps(record, ensure_ascii=False) for record in records) + "\n",
        encoding="utf-8",
    )
    template = load_chat_template(str(TEMPLATE_PATH))
    max_document_length = max(
        len(build_document_from_record(record, tokenizer=tokenizer_obj, template=template).input_ids)
        for record in records
    )
    pad_length = max_document_length + 5
    output_prefix = str(tmp_path / "padded")

    stats = build_binidx_dataset(
        str(input_path),
        output_prefix=output_prefix,
        vocab_path=str(VOCAB_PATH),
        template_path=str(TEMPLATE_PATH),
        n_epoch=1,
        seed=123,
        pad_length=pad_length,
        shuffle=False,
    )

    token_ds = MMapIndexedDataset(output_prefix)
    mask_ds = MMapIndexedDataset(output_prefix + ".mask")
    assert stats["documents"] == 2
    assert stats["pack_length"] is None
    assert stats["pad_length"] == pad_length
    assert [len(token_ds[index]) for index in range(len(token_ds))] == [pad_length, pad_length]
    assert [mask_ds[index].astype(int).tolist()[-5:] for index in range(len(mask_ds))] == [
        [0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0],
    ]


def test_build_binidx_dataset_filters_too_long_samples_before_padding(tmp_path):
    tokenizer_obj = TRIE_TOKENIZER(str(VOCAB_PATH), strict_length=True)
    template = load_chat_template(str(TEMPLATE_PATH))
    keep_record = {"messages": [{"role": "assistant", "content": "pad keep"}]}
    drop_record = {"messages": [{"role": "assistant", "content": "pad drop " * 200}]}
    keep_len = len(build_document_from_record(keep_record, tokenizer=tokenizer_obj, template=template).input_ids)

    input_path = tmp_path / "filter_pad.jsonl"
    input_path.write_text(
        "\n".join(json.dumps(record, ensure_ascii=False) for record in [keep_record, drop_record]) + "\n",
        encoding="utf-8",
    )
    output_prefix = str(tmp_path / "filter_pad")

    stats = build_binidx_dataset(
        str(input_path),
        output_prefix=output_prefix,
        vocab_path=str(VOCAB_PATH),
        template_path=str(TEMPLATE_PATH),
        n_epoch=1,
        seed=123,
        pad_length=keep_len + 3,
        shuffle=False,
    )

    token_ds = MMapIndexedDataset(output_prefix)
    decoded = tokenizer_obj.decode(token_ds[0].astype(int).tolist())
    assert stats["source_documents"] == 2
    assert stats["filtered_documents"] == 1
    assert stats["documents"] == 1
    assert "pad keep" in decoded
    assert "pad drop" not in decoded


def test_build_binidx_dataset_can_disable_shuffle_for_ordered_epochs(tmp_path):
    first_path = tmp_path / "first.jsonl"
    second_path = tmp_path / "second.jsonl"
    first_path.write_text(
        json.dumps({"messages": [{"role": "assistant", "content": "first-answer"}]}, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    second_path.write_text(
        json.dumps({"messages": [{"role": "assistant", "content": "second-answer"}]}, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    output_prefix = str(tmp_path / "ordered")

    stats = build_binidx_dataset(
        [str(first_path), str(second_path)],
        output_prefix=output_prefix,
        vocab_path=str(VOCAB_PATH),
        template_path=str(TEMPLATE_PATH),
        n_epoch=2,
        seed=999,
        num_workers=2,
        shuffle=False,
    )

    tokenizer_obj = TRIE_TOKENIZER(str(VOCAB_PATH), strict_length=True)
    token_ds = MMapIndexedDataset(output_prefix)
    decoded_documents = [tokenizer_obj.decode(token_ds[index].astype(int).tolist()) for index in range(len(token_ds))]
    assert stats["shuffle"] is False
    assert ["first-answer" in text for text in decoded_documents] == [True, False, True, False]
    assert ["second-answer" in text for text in decoded_documents] == [False, True, False, True]


def test_build_documents_from_sources_skips_json_errors(tokenizer: TRIE_TOKENIZER, chat_template):
    sources = [JsonlSourceLine(text="{bad json", source_path="bad.jsonl", line_number=3)]
    events = []
    documents = list(
        build_documents_from_sources(
            sources,
            vocab_path=str(VOCAB_PATH),
            template_path=str(TEMPLATE_PATH),
            num_workers=2,
            worker_chunksize=1,
            error_callback=events.append,
        )
    )

    assert documents == []
    assert len(events) == 1
    assert events[0]["skipped"] is True
    assert events[0]["source_path"] == "bad.jsonl"
    assert events[0]["line_number"] == 3
    assert events[0]["error_type"] == "JSONDecodeError"


@pytest.mark.parametrize("reasoning_key", ["reasoning", "reasoning_content"])
def test_build_documents_from_sources_skips_reasoning_only_final_assistant(
    tokenizer: TRIE_TOKENIZER,
    chat_template,
    reasoning_key: str,
):
    record = {
        "messages": [
            {"role": "user", "content": "q"},
            {"role": "assistant", reasoning_key: "只包含思考", "content": None},
        ]
    }
    source = JsonlSourceLine(
        text=json.dumps(record, ensure_ascii=False),
        source_path="reasoning_only.jsonl",
        line_number=12,
    )
    events = []
    documents = list(
        build_documents_from_sources(
            [source],
            tokenizer=tokenizer,
            template=chat_template,
            error_callback=events.append,
        )
    )

    assert documents == []
    assert len(events) == 1
    assert events[0]["skipped"] is True
    assert events[0]["skip_reason"] == "empty_final_assistant_without_tool_calls"
    assert events[0]["source_path"] == "reasoning_only.jsonl"


@pytest.mark.parametrize("content", [None, "", " \n "])
def test_build_documents_from_sources_skips_empty_final_assistant_without_reasoning_or_tool_calls(
    tokenizer: TRIE_TOKENIZER,
    chat_template,
    content,
):
    source = JsonlSourceLine(
        text=json.dumps({"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": content}]}),
        source_path="empty_final.jsonl",
        line_number=20,
    )
    events = []
    documents = list(
        build_documents_from_sources(
            [source],
            tokenizer=tokenizer,
            template=chat_template,
            error_callback=events.append,
        )
    )

    assert documents == []
    assert len(events) == 1
    assert events[0]["skipped"] is True
    assert events[0]["skip_reason"] == "empty_final_assistant_without_tool_calls"


@pytest.mark.parametrize(
    "content",
    [
        '{"risk":"low","decision":"allow"}',
        '{\n  "risk": "medium",\n  "decision": "deny",\n  "reason": "requires approval"\n}',
        '{"Risk":"high","Decision":"deny"}',
    ],
)
def test_build_documents_from_sources_skips_risk_decision_json_answers(
    tokenizer: TRIE_TOKENIZER,
    chat_template,
    content: str,
):
    source = JsonlSourceLine(
        text=json.dumps({"messages": [{"role": "user", "content": "review this action"}, {"role": "assistant", "content": content}]}),
        source_path="risk_decision.jsonl",
        line_number=21,
    )
    events = []
    documents = list(
        build_documents_from_sources(
            [source],
            tokenizer=tokenizer,
            template=chat_template,
            error_callback=events.append,
        )
    )

    assert documents == []
    assert len(events) == 1
    assert events[0]["skipped"] is True
    assert events[0]["skip_reason"] == "risk_decision_json_answer"


def test_build_documents_from_sources_keeps_json_without_risk_and_decision_pair(
    tokenizer: TRIE_TOKENIZER,
    chat_template,
):
    source = JsonlSourceLine(
        text=json.dumps({"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": '{"answer":"ok"}'}]}),
        source_path="ordinary_json.jsonl",
        line_number=22,
    )
    events = []
    documents = list(
        build_documents_from_sources(
            [source],
            tokenizer=tokenizer,
            template=chat_template,
            error_callback=events.append,
        )
    )

    assert len(documents) == 1
    assert events == []


def test_build_documents_from_sources_keeps_reasoning_with_tool_call(
    tokenizer: TRIE_TOKENIZER,
    chat_template,
):
    record = {
        "messages": [
            {"role": "user", "content": "q"},
            {
                "role": "assistant",
                "reasoning": "准备调用工具",
                "content": None,
                "tool_calls": [{"function": {"name": "demo", "arguments": {}}}],
            },
        ]
    }
    source = JsonlSourceLine(
        text=json.dumps(record, ensure_ascii=False),
        source_path="reasoning_tool_call.jsonl",
        line_number=13,
    )
    events = []
    documents = list(
        build_documents_from_sources(
            [source],
            tokenizer=tokenizer,
            template=chat_template,
            error_callback=events.append,
        )
    )

    assert len(documents) == 1
    assert events == []


def test_build_documents_from_sources_logs_full_record_on_render_errors(
    tokenizer: TRIE_TOKENIZER,
    chat_template,
):
    record = {
        "messages": [
            {"role": "user", "content": "q"},
            {"role": "assistant", "reasoning_content": "先想一想", "content": "答案"},
        ]
    }
    source = JsonlSourceLine(
        text=json.dumps(record, ensure_ascii=False),
        source_path="reasoning.jsonl",
        line_number=7,
    )
    events = []

    documents = list(
        build_documents_from_sources(
            [source],
            tokenizer=tokenizer,
            template=chat_template,
            error_callback=events.append,
        )
    )

    assert documents == []
    assert len(events) == 1
    event = events[0]
    assert event["skipped"] is True
    assert event["source_path"] == "reasoning.jsonl"
    assert event["line_number"] == 7
    assert event["error_type"] == "ValueError"
    assert event["record"] == record
    assert json.loads(event["source_text"]) == record
    assert event["record_summary"]["roles"] == ["user", "assistant"]
    assert event["record_summary"]["messages"][-1]["has_reasoning_content"] is True


def test_build_documents_from_sources_skips_bad_records_and_preserves_good_encoding(
    tokenizer: TRIE_TOKENIZER,
    chat_template,
):
    bad_record = {
        "messages": [
            {"role": "user", "content": "调用工具"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "call_bad", "type": "function", "function": {"name": None, "arguments": "{}"}}
                ],
            },
        ]
    }
    good_record = {"messages": [{"role": "assistant", "content": "正常答案"}]}
    sources = [
        JsonlSourceLine(json.dumps(bad_record, ensure_ascii=False), "bad.jsonl", 1),
        JsonlSourceLine(json.dumps(good_record, ensure_ascii=False), "good.jsonl", 2),
    ]
    events = []

    skipped_documents = list(
        build_documents_from_sources(
            sources,
            tokenizer=tokenizer,
            template=chat_template,
            error_callback=events.append,
        )
    )
    expected = build_document_from_record(good_record, tokenizer=tokenizer, template=chat_template)

    assert len(skipped_documents) == 1
    assert skipped_documents[0] == expected
    assert tokenizer.decode(skipped_documents[0].input_ids) == tokenizer.decode(expected.input_ids)
    assert len(events) == 1
    assert events[0]["skipped"] is True
    assert events[0]["source_path"] == "bad.jsonl"
    assert events[0]["line_number"] == 1
    assert events[0]["error_type"] == "TypeError"


def test_build_documents_from_sources_skips_bad_records_in_parallel_and_continues():
    bad_record = {
        "messages": [
            {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": None, "arguments": {}}}]}
        ]
    }
    good_record = {"messages": [{"role": "assistant", "content": "并行后仍然保留"}]}
    sources = [
        JsonlSourceLine(json.dumps(good_record, ensure_ascii=False), "good-before.jsonl", 1),
        JsonlSourceLine(json.dumps(bad_record, ensure_ascii=False), "bad.jsonl", 2),
        JsonlSourceLine(json.dumps(good_record, ensure_ascii=False), "good-after.jsonl", 3),
    ]
    events = []

    documents = list(
        build_documents_from_sources(
            sources,
            vocab_path=str(VOCAB_PATH),
            template_path=str(TEMPLATE_PATH),
            num_workers=2,
            worker_chunksize=1,
            error_callback=events.append,
        )
    )

    assert len(documents) == 2
    assert all("并行后仍然保留" in TRIE_TOKENIZER(str(VOCAB_PATH), strict_length=True).decode(doc.input_ids) for doc in documents)
    assert len(events) == 1
    assert events[0]["skipped"] is True
    assert events[0]["source_path"] == "bad.jsonl"
    assert events[0]["line_number"] == 2


def test_build_documents_from_sources_skips_unexpected_per_record_errors(
    tokenizer: TRIE_TOKENIZER,
    chat_template,
    monkeypatch,
):
    original = sft_binidx._build_document_from_source_line

    def fail_one(source, **kwargs):
        if source.text == "unexpected":
            raise RuntimeError("synthetic per-record failure")
        return original(source, **kwargs)

    monkeypatch.setattr(sft_binidx, "_build_document_from_source_line", fail_one)
    sources = [
        JsonlSourceLine("unexpected", "unexpected.jsonl", 8),
        JsonlSourceLine(json.dumps({"messages": [{"role": "assistant", "content": "ok"}]}), "ok.jsonl", 9),
    ]
    events = []

    documents = list(
        build_documents_from_sources(
            sources,
            tokenizer=tokenizer,
            template=chat_template,
            error_callback=events.append,
        )
    )

    assert len(documents) == 1
    assert events[0]["skipped"] is True
    assert events[0]["error_type"] == "RuntimeError"
    assert events[0]["source_path"] == "unexpected.jsonl"


def test_build_binidx_dataset_skips_errors_logs_and_counts_dropped_records(tmp_path):
    bad_record = {
        "messages": [
            {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": None, "arguments": {}}}]}
        ]
    }
    good_record = {"messages": [{"role": "assistant", "content": "保留的样本"}]}
    input_path = tmp_path / "mixed.jsonl"
    input_path.write_text(
        "\n".join(json.dumps(record, ensure_ascii=False) for record in [bad_record, good_record, good_record]) + "\n",
        encoding="utf-8",
    )
    output_prefix = str(tmp_path / "mixed_out")
    events = []

    stats = build_binidx_dataset(
        str(input_path),
        output_prefix=output_prefix,
        vocab_path=str(VOCAB_PATH),
        template_path=str(TEMPLATE_PATH),
        n_epoch=1,
        seed=1234,
        pack_length=64,
        shuffle=False,
        pack_strategy="best-fit-decreasing",
        error_callback=events.append,
    )

    assert stats["source_documents"] == 3
    assert stats["skipped_documents"] == 1
    assert len(events) == 1
    assert events[0]["skipped"] is True
    token_ds = MMapIndexedDataset(output_prefix)
    tokenizer = TRIE_TOKENIZER(str(VOCAB_PATH), strict_length=True)
    decoded = [tokenizer.decode(token_ds[index].astype(int).tolist()) for index in range(len(token_ds))]
    assert len(decoded) == 2
    assert all("保留的样本" in text for text in decoded)


def test_build_documents_from_sources_logs_worker_errors_with_exact_source():
    bad_record = {
        "messages": [
            {"role": "user", "content": "q"},
            {"role": "assistant", "reasoning_content": "并发 worker 里的错误", "content": "答案"},
        ]
    }
    sources = [
        JsonlSourceLine(
            text=json.dumps({"messages": [{"role": "assistant", "content": "ok"}]}, ensure_ascii=False),
            source_path="ok.jsonl",
            line_number=1,
        ),
        JsonlSourceLine(
            text=json.dumps(bad_record, ensure_ascii=False),
            source_path="bad_worker.jsonl",
            line_number=42,
        ),
    ]
    events = []

    documents = list(
        build_documents_from_sources(
            sources,
            vocab_path=str(VOCAB_PATH),
            template_path=str(TEMPLATE_PATH),
            num_workers=2,
            worker_chunksize=1,
            error_callback=events.append,
        )
    )

    assert len(documents) == 1
    assert len(events) == 1
    assert events[0]["skipped"] is True
    assert events[0]["source_path"] == "bad_worker.jsonl"
    assert events[0]["line_number"] == 42
    assert events[0]["record"] == bad_record


def test_error_log_and_error_summary_helpers_cover_edge_cases(tmp_path):
    with ErrorLog(None) as disabled_log:
        disabled_log({"ignored": True})

    log_path = tmp_path / "nested" / "errors.jsonl"
    with ErrorLog(str(log_path)) as error_log:
        error_log({"b": "中文", "a": 1})
    assert json.loads(log_path.read_text(encoding="utf-8")) == {"a": 1, "b": "中文"}

    messages: list[object] = ["non-dict-message"]
    messages.extend({"role": "user", "content": f"q-{index}"} for index in range(10))
    messages.extend({"role": "assistant", "content": "x" * 300} for _ in range(9))
    messages.append(
        {
            "role": "tool",
            "name": "calc",
            "content": "tool-output",
            "reasoning_content": "r" * 300,
            "tool_calls": [{"function": {"name": "noop", "arguments": {}}}],
        }
    )
    summary = sft_binidx._summarize_record_for_error({"messages": messages, "tools": [{}]})
    assert summary["message_count"] == len(messages)
    assert summary["roles"][0] == "str"
    assert summary["tools_count"] == 1
    assert any(message["role"] == "<omitted>" for message in summary["messages"])
    assert summary["messages"][0]["content_preview"] == "non-dict-message"
    assert summary["messages"][-1]["name"] == "calc"
    assert summary["messages"][-1]["reasoning_content_preview"].endswith("...<truncated>")

    source = JsonlSourceLine(text="{bad json", source_path="broken.jsonl", line_number=5)
    parse_event = sft_binidx._source_error_event(source, json.JSONDecodeError("bad", "{", 0))
    assert parse_event["raw_line_preview"] == "{bad json"
    assert parse_event["source_text"] == "{bad json"

    generic_events = []
    sft_binidx._emit_exception_error(generic_events.append, RuntimeError("boom"), source=source)
    assert generic_events[0]["error_type"] == "RuntimeError"
    assert generic_events[0]["source_path"] == "broken.jsonl"

    sft_binidx._emit_exception_error(None, RuntimeError("ignored"), source=source)


def test_build_binidx_dataset_rejects_invalid_worker_count(tmp_path):
    input_path = tmp_path / "sample.jsonl"
    input_path.write_text(
        json.dumps({"messages": [{"role": "assistant", "content": "a"}]}, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="num_workers"):
        build_binidx_dataset(
            str(input_path),
            output_prefix=str(tmp_path / "out"),
            vocab_path=str(VOCAB_PATH),
            template_path=str(TEMPLATE_PATH),
            n_epoch=1,
            seed=1,
            num_workers=0,
        )


def test_build_binidx_dataset_rejects_pack_and_pad_together(tmp_path):
    input_path = tmp_path / "sample.jsonl"
    input_path.write_text(
        json.dumps({"messages": [{"role": "assistant", "content": "a"}]}, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="mutually exclusive"):
        build_binidx_dataset(
            str(input_path),
            output_prefix=str(tmp_path / "out"),
            vocab_path=str(VOCAB_PATH),
            template_path=str(TEMPLATE_PATH),
            n_epoch=1,
            seed=1,
            pack_length=128,
            pad_length=128,
        )


def test_cli_main_builds_dataset_and_accepts_flags(tmp_path):
    input_path = tmp_path / "cli.jsonl"
    input_path.write_text(THINK_SAMPLE_PATH.read_text(encoding="utf-8"), encoding="utf-8")
    output_prefix = tmp_path / "cli_out"

    stdout = io.StringIO()
    with redirect_stdout(stdout):
        make_sft_binidx_main(
            [
                str(input_path),
                "--out-prefix",
                str(output_prefix),
                "--vocab",
                str(VOCAB_PATH),
                "--chat-template",
                str(TEMPLATE_PATH),
                "--current-date",
                "2026-06-03",
                "--current-location",
                "Shanghai, China",
                "--ctx-len",
                "127",
                "--pack",
                "--no-shuffle",
                "--no-progress",
                "--add-generation-prompt",
                "--enable-thinking",
            ]
        )

    output = stdout.getvalue()
    assert "Built SFT binidx dataset" in output
    assert (tmp_path / "cli_out.bin").exists()
    assert (tmp_path / "cli_out.idx").exists()
    assert Path(mask_file_path(str(output_prefix))).exists()
    assert (tmp_path / "cli_out.mask.idx").exists()


def test_cli_default_template_preserves_mid_system_and_trains_reasoning(tmp_path):
    record = {
        "messages": [
            {"role": "system", "content": "initial system"},
            {"role": "user", "content": "first question"},
            {"role": "assistant", "content": "first answer"},
            {"role": "system", "content": "mid-conversation system"},
            {"role": "user", "content": "second question"},
            {
                "role": "assistant",
                "reasoning": "reasoning should be trained",
                "content": "final answer",
            },
        ]
    }
    input_path = tmp_path / "gateway_compat.jsonl"
    input_path.write_text(json.dumps(record, ensure_ascii=False) + "\n", encoding="utf-8")
    output_prefix = tmp_path / "gateway_compat_out"

    make_sft_binidx_main(
        [
            str(input_path),
            "--out-prefix",
            str(output_prefix),
            "--vocab",
            str(VOCAB_PATH),
            "--pack-length",
            "512",
            "--no-shuffle",
            "--no-progress",
        ]
    )

    tokenizer = TRIE_TOKENIZER(str(VOCAB_PATH), strict_length=True)
    token_dataset = MMapIndexedDataset(str(output_prefix))
    mask_dataset = MMapIndexedDataset(mask_prefix_path(str(output_prefix)))
    token_ids = token_dataset[0].astype(int).tolist()
    loss_mask = mask_dataset[0].astype(int).tolist()
    rendered = tokenizer.decode(token_ids)
    trained = tokenizer.decode(
        [token_id for token_id, mask in zip(token_ids, loss_mask) if mask]
    )

    assert rendered.index("mid-conversation system") < rendered.index("second question")
    assert "<think>\nreasoning should be trained\n</think>\n\nfinal answer" in rendered
    assert "reasoning should be trained" in trained
    assert "final answer" in trained


def test_cli_main_accepts_legacy_explicit_pack_length(tmp_path):
    input_path = tmp_path / "cli_legacy.jsonl"
    input_path.write_text(THINK_SAMPLE_PATH.read_text(encoding="utf-8"), encoding="utf-8")
    output_prefix = tmp_path / "cli_legacy_out"

    stdout = io.StringIO()
    with redirect_stdout(stdout):
        make_sft_binidx_main(
            [
                str(input_path),
                "--out-prefix",
                str(output_prefix),
                "--vocab",
                str(VOCAB_PATH),
                "--chat-template",
                str(TEMPLATE_PATH),
                "--pack-length",
                "128",
                "--no-shuffle",
                "--no-progress",
                "--add-generation-prompt",
                "--enable-thinking",
            ]
        )

    output = stdout.getvalue()
    assert "Built SFT binidx dataset" in output
    assert (tmp_path / "cli_legacy_out.bin").exists()
    assert (tmp_path / "cli_legacy_out.idx").exists()
    assert Path(mask_file_path(str(output_prefix))).exists()
    assert (tmp_path / "cli_legacy_out.mask.idx").exists()


def test_cli_main_progress_bar_writes_single_stderr_line(tmp_path):
    input_path = tmp_path / "cli_progress.jsonl"
    sample_line = THINK_SAMPLE_PATH.read_text(encoding="utf-8").splitlines()[0]
    input_path.write_text(
        sample_line + "\n" + sample_line + "\n",
        encoding="utf-8",
    )
    output_prefix = tmp_path / "cli_progress_out"

    stdout = io.StringIO()
    stderr = io.StringIO()
    with redirect_stdout(stdout), redirect_stderr(stderr):
        make_sft_binidx_main(
            [
                str(input_path),
                "--out-prefix",
                str(output_prefix),
                "--vocab",
                str(VOCAB_PATH),
                "--chat-template",
                str(TEMPLATE_PATH),
                "--pack-length",
                "128",
                "--no-shuffle",
                "--progress-interval",
                "0",
            ]
        )

    progress_output = stderr.getvalue()
    assert "### SFT progress" in progress_output
    assert "2/2" in progress_output
    assert "left=0" in progress_output
    assert "speed=" in progress_output
    assert "file=" in progress_output
    assert input_path.name in progress_output
    assert ":2" in progress_output
    assert "Built SFT binidx dataset" in stdout.getvalue()


def test_cli_main_can_disable_progress_bar(tmp_path):
    input_path = tmp_path / "cli_no_progress.jsonl"
    input_path.write_text(THINK_SAMPLE_PATH.read_text(encoding="utf-8"), encoding="utf-8")
    output_prefix = tmp_path / "cli_no_progress_out"

    stdout = io.StringIO()
    stderr = io.StringIO()
    with redirect_stdout(stdout), redirect_stderr(stderr):
        make_sft_binidx_main(
            [
                str(input_path),
                "--out-prefix",
                str(output_prefix),
                "--vocab",
                str(VOCAB_PATH),
                "--chat-template",
                str(TEMPLATE_PATH),
                "--pack-length",
                "128",
                "--no-progress",
            ]
        )

    assert "Built SFT binidx dataset" in stdout.getvalue()
    assert stderr.getvalue() == ""


def test_cli_main_writes_error_log_with_full_record(tmp_path):
    record = {
        "messages": [
            {"role": "user", "content": "q"},
            {"role": "assistant", "reasoning_content": "CLI 错误日志", "content": "答案"},
        ]
    }
    input_path = tmp_path / "cli_error_log.jsonl"
    input_path.write_text(json.dumps(record, ensure_ascii=False) + "\n", encoding="utf-8")
    output_prefix = tmp_path / "cli_error_log_out"
    error_log = tmp_path / "errors.jsonl"

    make_sft_binidx_main(
        [
            str(input_path),
            "--out-prefix",
            str(output_prefix),
            "--vocab",
            str(VOCAB_PATH),
            "--chat-template",
            str(TEMPLATE_PATH),
            "--pack-length",
            "128",
            "--no-progress",
            "--error-log",
            str(error_log),
        ]
    )

    events = [json.loads(line) for line in error_log.read_text(encoding="utf-8").splitlines()]
    assert len(events) == 1
    assert events[0]["skipped"] is True
    assert events[0]["source_path"] == str(input_path)
    assert events[0]["line_number"] == 1
    assert events[0]["record"] == record
    assert events[0]["record_summary"]["messages"][-1]["reasoning_content_preview"] == "CLI 错误日志"


def test_progress_bar_formats_unknown_total_group_and_shortened_paths():
    stream = io.StringIO()
    progress = ProgressBar(interval=0, stream=stream)

    progress(
        {
            "done": 3,
            "source_path": "a" * 120 + ".jsonl",
            "line_number": 9,
            "group_index": 2,
            "group_count": 5,
        }
    )
    progress.finish()
    progress.finish()

    output = stream.getvalue()
    assert "### SFT progress" in output
    assert "3 left=0" in output
    assert "group=2/5" in output
    assert "file=..." in output
    assert output.endswith("\n")
    assert output.count("\n") == 1


def test_progress_bar_can_skip_throttled_updates_and_disabled_output():
    stream = io.StringIO()
    progress = ProgressBar(interval=999, stream=stream)
    progress({"done": 1, "total": 3, "source_path": "short.jsonl", "line_number": 1})
    first_output = stream.getvalue()
    progress({"done": 2, "total": 3, "source_path": "short.jsonl", "line_number": 2})
    assert stream.getvalue() == first_output
    progress({"done": 3, "total": 3, "source_path": "short.jsonl", "line_number": 3})
    assert "3/3" in stream.getvalue()

    disabled_stream = io.StringIO()
    disabled = ProgressBar(enabled=False, stream=disabled_stream)
    disabled({"done": 1, "total": 1, "source_path": "short.jsonl"})
    disabled.finish()
    assert disabled_stream.getvalue() == ""


def test_arg_parser_defaults_and_overrides():
    parser = build_arg_parser()
    args = parser.parse_args(["sample.jsonl"])
    assert args.input_jsonl == ["sample.jsonl"]
    assert args.vocab == "rwkv_vocab_v20260603.txt"
    assert args.chat_template == "data/SFT/sample/chat_template_gateway_compat.jinja"
    assert args.n_epoch == 1
    assert args.seed == 1234
    assert args.num_workers == 1
    assert args.worker_chunksize == 64
    assert args.shuffle is True
    assert args.ctx_len is None
    assert args.pack is False
    assert args.pad is False
    assert args.pack_length is None
    assert args.pack_cache_dir is None
    assert args.pad_length is None
    assert args.progress is True
    assert args.progress_interval == 0.2
    assert args.error_log is None

    overridden = parser.parse_args(
        [
            "sample.jsonl",
            "sample2.jsonl",
            "--output-prefix",
            "out",
            "--current-date",
            "2026-06-03",
            "--current-location",
            "Shanghai",
            "--ctx-len",
            "127",
            "--pack",
            "--pack-strategy",
            "best-fit-decreasing",
            "--pack-shard-group-size",
            "4",
            "--pack-cache-dir",
            "cache",
            "--pack-length",
            "64",
            "--add-generation-prompt",
            "--enable-thinking",
            "--n-epoch",
            "2",
            "--seed",
            "9",
            "--num-workers",
            "3",
            "--worker-chunksize",
            "7",
            "--no-shuffle",
            "--no-progress",
            "--progress-interval",
            "1.5",
            "--error-log",
            "errors.jsonl",
        ]
    )
    assert overridden.input_jsonl == ["sample.jsonl", "sample2.jsonl"]
    assert overridden.out_prefix == "out"
    assert overridden.current_date == "2026-06-03"
    assert overridden.current_location == "Shanghai"
    assert overridden.ctx_len == 127
    assert overridden.pack is True
    assert overridden.pad is False
    assert overridden.pack_strategy == "best-fit-decreasing"
    assert overridden.pack_shard_group_size == 4
    assert overridden.pack_cache_dir == "cache"
    assert overridden.pack_length == 64
    assert overridden.pad_length is None
    assert overridden.add_generation_prompt is True
    assert overridden.enable_thinking is True
    assert overridden.n_epoch == 2
    assert overridden.seed == 9
    assert overridden.num_workers == 3
    assert overridden.worker_chunksize == 7
    assert overridden.shuffle is False
    assert overridden.progress is False
    assert overridden.progress_interval == 1.5
    assert overridden.error_log == "errors.jsonl"

    legacy_template = parser.parse_args(
        ["sample.jsonl", "--chat-template", "data/SFT/sample/chat_template.jinja"]
    )
    assert legacy_template.chat_template == "data/SFT/sample/chat_template.jinja"


def test_cli_main_rejects_ambiguous_pack_and_pad_flags(tmp_path):
    input_path = tmp_path / "cli_error.jsonl"
    input_path.write_text(THINK_SAMPLE_PATH.read_text(encoding="utf-8"), encoding="utf-8")

    with pytest.raises(SystemExit):
        make_sft_binidx_main([str(input_path), "--pack", "--pad", "--ctx-len", "16"])
    with pytest.raises(SystemExit):
        make_sft_binidx_main([str(input_path), "--pack"])
    with pytest.raises(SystemExit):
        make_sft_binidx_main([str(input_path), "--pack", "--ctx-len", "16", "--pad-length", "17"])


def test_cli_main_rejects_invalid_progress_and_length_flags(tmp_path):
    input_path = tmp_path / "cli_error_more.jsonl"
    input_path.write_text(THINK_SAMPLE_PATH.read_text(encoding="utf-8"), encoding="utf-8")

    invalid_argvs = [
        [str(input_path), "--pack-length", "128", "--pad-length", "128"],
        [str(input_path), "--pack", "--ctx-len", "16", "--pack-length", "17"],
        [str(input_path), "--pad", "--ctx-len", "16", "--pad-length", "17"],
        [str(input_path), "--ctx-len", "0"],
        [str(input_path), "--pack-shard-group-size", "0"],
        [str(input_path), "--pack-length", "0"],
        [str(input_path), "--pad-length", "0"],
        [str(input_path), "--progress-interval", "-1"],
        [str(input_path), "--worker-chunksize", "0"],
        [str(input_path), "--pack-cache-dir", "cache"],
        [str(input_path), "--pack", "--ctx-len", "16", "--pack-strategy", "ordered", "--pack-cache-dir", "cache", "--no-shuffle"],
        [str(input_path), "--pack", "--ctx-len", "16", "--pack-strategy", "best-fit-decreasing", "--pack-cache-dir", "cache"],
    ]
    for argv in invalid_argvs:
        with pytest.raises(SystemExit):
            make_sft_binidx_main(argv)


def test_tools_jsonl_smoke_still_only_trains_last_assistant_if_available(
    tokenizer: TRIE_TOKENIZER,
    chat_template,
):
    first_line = TOOLS_JSONL.read_text(encoding="utf-8").splitlines()[0]
    record = json.loads(first_line)
    encoded = build_document_from_record(record, tokenizer=tokenizer, template=chat_template)
    trainable_text = masked_text(tokenizer, encoded)

    last_assistant = next(
        visible_text(message["content"])
        for message in reversed(record["messages"])
        if message["role"] == "assistant"
    )
    assert trainable_text.endswith("<|im_end|>\n<|endoftext|>")
    if last_assistant.strip():
        assert last_assistant.strip() in trainable_text
    else:
        assert "<tool_call>" in trainable_text
