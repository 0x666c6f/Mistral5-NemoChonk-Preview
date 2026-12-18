# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the opt-in `VLLM_PARSER_DROP_INFO_CACHE` drop-info memoization."""

from concurrent.futures import ThreadPoolExecutor

import pytest

import vllm.parser.engine.streaming_parser_engine as spe
from tests.parser.engine.conftest import make_mock_tokenizer
from tests.parser.engine.test_engine import _hermes_config
from vllm.parser.engine.streaming_parser_engine import StreamingParserEngine

_VOCAB = {"<tool_call>": 200, "</tool_call>": 201, "<bos>": 204, "<eos>": 205}

_DELTAS_A = [
    ("hello<bos>", [72, 204]),
    ("world<tool_call>", [73, 200]),
    ('{"name": "f"}', [74]),
    ("</tool_call><eos>", [201, 205]),
]
_DELTAS_B = [
    ("<bos>plain", [204, 75]),
    (" text<eos>", [76, 205]),
]


@pytest.fixture
def build_calls(monkeypatch):
    calls = []
    build = spe._build_drop_info

    def counting_build(config, tokenizer):
        calls.append((config, tokenizer))
        return build(config, tokenizer)

    monkeypatch.setattr(spe, "_build_drop_info", counting_build)
    monkeypatch.setattr(spe, "_DROP_INFO_CACHE", {})
    return calls


def _run(engine: StreamingParserEngine, deltas) -> list:
    events = []
    for text, ids in deltas:
        events.extend(engine.feed(text, ids))
    return events + engine.finish()


@pytest.mark.parametrize("enabled, expected_calls", [("1", 1), ("0", 2)])
def test_build_drop_info_call_count(monkeypatch, build_calls, enabled, expected_calls):
    monkeypatch.setenv("VLLM_PARSER_DROP_INFO_CACHE", enabled)
    config, tokenizer = _hermes_config(), make_mock_tokenizer(_VOCAB)
    StreamingParserEngine(config, tokenizer)
    StreamingParserEngine(config, tokenizer)
    assert len(build_calls) == expected_calls


def test_events_identical_with_and_without_cache(monkeypatch, build_calls):
    config, tokenizer = _hermes_config(), make_mock_tokenizer(_VOCAB)
    results = {}
    for enabled in ("0", "1", "1"):
        monkeypatch.setenv("VLLM_PARSER_DROP_INFO_CACHE", enabled)
        engine = StreamingParserEngine(config, tokenizer)
        results.setdefault(enabled, []).append(_run(engine, _DELTAS_A))
    uncached = results["0"][0]
    assert results["1"] == [uncached, uncached]
    text = "".join(e.value for e in uncached if e.value)
    assert "<bos>" not in text and "<eos>" not in text


def test_engines_sharing_cache_do_not_interfere(monkeypatch, build_calls):
    monkeypatch.setenv("VLLM_PARSER_DROP_INFO_CACHE", "0")
    config, tokenizer = _hermes_config(), make_mock_tokenizer(_VOCAB)
    expected_a = _run(StreamingParserEngine(config, tokenizer), _DELTAS_A)
    expected_b = _run(StreamingParserEngine(config, tokenizer), _DELTAS_B)

    monkeypatch.setenv("VLLM_PARSER_DROP_INFO_CACHE", "1")
    build_calls.clear()
    with ThreadPoolExecutor(8) as pool:
        engines = list(
            pool.map(lambda _: StreamingParserEngine(config, tokenizer), range(8))
        )
    assert len(build_calls) == 1
    a, b = engines[0], engines[1]
    assert a._resolved_token_ids is not b._resolved_token_ids

    # Interleave feeds so any shared mutable state would leak between engines.
    events_a, events_b = [], []
    for i in range(max(len(_DELTAS_A), len(_DELTAS_B))):
        if i < len(_DELTAS_A):
            events_a.extend(a.feed(*_DELTAS_A[i]))
        if i < len(_DELTAS_B):
            events_b.extend(b.feed(*_DELTAS_B[i]))
    assert events_a + a.finish() == expected_a
    assert events_b + b.finish() == expected_b


def test_cache_is_bounded_and_keyed_by_tokenizer(monkeypatch, build_calls):
    monkeypatch.setenv("VLLM_PARSER_DROP_INFO_CACHE", "1")
    monkeypatch.setattr(spe, "_DROP_INFO_CACHE_SIZE", 2)
    config = _hermes_config()
    for _ in range(3):
        StreamingParserEngine(config, make_mock_tokenizer(_VOCAB))
    assert len(build_calls) == 3
    assert len(spe._DROP_INFO_CACHE) == 2
