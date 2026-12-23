# Copyright 2026 The Kubernetes Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Unit tests for scenario.load in the BR0.2 partial (#799, row 2)."""

from importlib.metadata import PackageNotFoundError
from typing import Dict, List, Optional, Set
from unittest.mock import Mock, patch

import pytest

from inference_perf.apis import InferenceInfo, RequestLifecycleMetric
from inference_perf.client.server_metrics import PerfRuntimeParameters
from inference_perf.client.server_metrics.base import StageRuntimeInfo, StageStatus
from inference_perf.config import Config, SyntheticAgenticConfig
from inference_perf.config.reportgen.config import ReportConfig
from inference_perf.datagen.synthetic_agentic.synthetic_agentic_datagen import build_graph_for_session
from inference_perf.datagen.synthetic_agentic.synthetic_themes import GENERIC_THEME
from inference_perf.payloads import RequestMetrics, Text
from inference_perf.reportgen import ReportGenerator
from inference_perf.reportgen.br.v0_2 import build_partial_report
from inference_perf.reportgen.br.v0_2.scenario import _expression_length
from inference_perf.reportgen.br.v0_2.schema import BenchmarkReportV021
from inference_perf.utils.custom_tokenizer import CustomTokenizer

_RANDOM = {
    "type": "random",
    "input_distribution": {"mean": 512, "std_dev": 64, "min": 128, "max": 1024, "total_count": 100},
    "output_distribution": {"type": "fixed", "mean": 256, "total_count": 100},
}
_SERVER = {"base_url": "http://localhost:8000"}


# One successful request of stage `stage_id` that sent `input_tokens` prompt tokens.
def _request(input_tokens: int, stage_id: int = 1) -> RequestLifecycleMetric:
    return RequestLifecycleMetric(
        stage_id=stage_id,
        scheduled_time=1.0,
        start_time=1.0,
        end_time=2.0,
        request_data="{}",
        response_data="ok",
        info=InferenceInfo(request_metrics=RequestMetrics(text=Text(input_tokens=input_tokens))),
        error=None,
    )


# Stage `stage_id` at `rate` requests per second, with a concurrency level of 8.
def _stage(stage_id: int = 1, rate: float = 4.0) -> StageRuntimeInfo:
    return StageRuntimeInfo(
        stage_id=stage_id, rate=rate, start_time=0.0, end_time=10.0, status=StageStatus.COMPLETED, concurrency_level=8
    )


# The stage 1 partial for `config` after two requests of 100 and 300 input tokens, with
# inference-perf's installed version read as 9.9.9. Fails unless the partial is a valid BR0.2.
def _partial(
    config: Dict[str, object],
    requests: Optional[List[RequestLifecycleMetric]] = None,
    stage_info: Optional[StageRuntimeInfo] = None,
) -> Dict[str, object]:
    with patch("inference_perf.reportgen.br.v0_2.scenario.version", return_value="9.9.9"):
        partial: Dict[str, object] = build_partial_report(
            [_request(100), _request(300)] if requests is None else requests,
            None,
            run_uid="uid",
            config=Config.model_validate(config),
            stage_info=stage_info or _stage(),
        )
    BenchmarkReportV021.model_validate(partial)
    return partial


# scenario.load.standardized of the stage 1 partial for `config`, as in _partial.
def _standardized(config: Dict[str, object], stage_info: Optional[StageRuntimeInfo] = None) -> Dict[str, object]:
    scenario = _partial(config, stage_info=stage_info)["scenario"]
    assert isinstance(scenario, dict)
    standardized: Dict[str, object] = scenario["load"]["standardized"]
    return standardized


# Random data with a normal input and a fixed output length at 4 requests/s: the block names
# the tool, the stage and the rate, and maps the lengths to gaussian and fixed.
def test_a_constant_stage_describes_its_configured_load() -> None:
    assert _standardized({"data": _RANDOM, "server": _SERVER, "load": {"type": "constant"}}) == {
        "tool": "inference-perf",
        "tool_version": "9.9.9",
        "parallelism": 1,
        "source": "random",
        "stage": 1,
        "input_seq_len": {"distribution": "gaussian", "value": 512.0, "std_dev": 64.0, "min": 128, "max": 1024},
        "output_seq_len": {"distribution": "fixed", "value": 256},
        "rate_qps": 4.0,
    }


# Synthetic input lengths: uniform 100..300 reports its midpoint 200 (the mean is unused), fixed
# 64.9 reports the 64 tokens it sends, and lognormal reports mean, min and max as "other".
@pytest.mark.parametrize(
    ("distribution", "expected"),
    [
        ({"type": "uniform", "min": 100, "max": 300}, {"distribution": "uniform", "value": 200.0, "min": 100, "max": 300}),
        ({"type": "fixed", "mean": 64.9}, {"distribution": "fixed", "value": 64}),
        (
            {"type": "lognormal", "mean": 300, "std_dev": 50, "min": 50, "max": 900},
            {"distribution": "other", "value": 300.0, "min": 50, "max": 900},
        ),
    ],
)
def test_configured_lengths_map_onto_the_schema_distributions(distribution: Dict[str, object], expected: object) -> None:
    standardized = _standardized({"data": {"type": "synthetic", "input_distribution": distribution}})

    assert standardized["input_seq_len"] == expected


# The same stage under each other load type: poisson reports its rate, concurrent its
# concurrency of 8, and neither the trace load types nor batch report a request rate or concurrency.
@pytest.mark.parametrize(
    ("load_type", "expected"),
    [
        ("poisson", {"rate_qps": 4.0}),
        ("concurrent", {"concurrency": 8}),
        ("trace_replay", {}),
        ("trace_session_replay", {}),
        ("batch", {}),
    ],
)
def test_the_rate_or_concurrency_follows_the_load_type(load_type: str, expected: Dict[str, object]) -> None:
    standardized = _standardized({"data": {"type": "mock"}, "load": {"type": load_type}})

    assert {key: value for key, value in standardized.items() if key in ("rate_qps", "concurrency")} == expected


# A constant or poisson stage at rate 0: the schema needs a positive rate, so the block has no rate_qps and keeps
# the rest of the load, rather than failing the report.
@pytest.mark.parametrize("load_type", ["constant", "poisson"])
def test_a_zero_rate_stage_reports_no_rate(load_type: str) -> None:
    standardized = _standardized({"data": _RANDOM, "load": {"type": load_type}}, stage_info=_stage(rate=0.0))

    assert "rate_qps" not in standardized
    assert standardized["input_seq_len"] == {
        "distribution": "gaussian",
        "value": 512.0,
        "std_dev": 64.0,
        "min": 128,
        "max": 1024,
    }


# Synthetic data draws one length per input. An embeddings batch of 4, a rerank query with its 10 documents, or a
# generative scoring query with even 1 item sends several draws per request, so the input is the mean of the 100 and 300 tokens sent. A batch of 1 keeps the
# configured fixed 64.
@pytest.mark.parametrize(
    ("api", "expected"),
    [
        ({"type": "embeddings", "embeddings": {"batch_size": 4}}, {"distribution": "other", "value": 200.0}),
        ({"type": "rerank"}, {"distribution": "other", "value": 200.0}),
        ({"type": "embeddings", "embeddings": {"batch_size": 1}}, {"distribution": "fixed", "value": 64}),
        (
            {"type": "vllm_generative_scoring", "vllm_generative_scoring": {"label_token_ids": [1], "item_count": 1}},
            {"distribution": "other", "value": 200.0},
        ),
    ],
    ids=["embeddings batch of 4", "rerank", "embeddings batch of 1", "generative scoring query and 1 item"],
)
def test_a_request_of_several_inputs_reports_the_sent_input_length(api: Dict[str, object], expected: object) -> None:
    data = {"type": "synthetic", "input_distribution": {"type": "fixed", "mean": 64}}

    assert _standardized({"data": data, "api": api})["input_seq_len"] == expected


# Token ids drawn from the vocabulary are "random", text from a dataset or corpus is
# "sampled", and the fixed mock prompts are "unknown".
@pytest.mark.parametrize(
    ("data_type", "source"),
    [("shared_prefix", "random"), ("shareGPT", "sampled"), ("synthetic", "sampled"), ("mock", "unknown")],
)
def test_the_source_follows_the_data_type(data_type: str, source: str) -> None:
    assert _standardized({"data": {"type": data_type}})["source"] == source


# Random data replaying a trace: an AzurePublicDataset trace gives lengths only, so the prompts are vocabulary draws,
# while a Mooncake trace's prompts are built from corpus text.
@pytest.mark.parametrize(("trace_format", "source"), [("AzurePublicDataset", "random"), ("Mooncake", "sampled")])
def test_random_data_with_a_mooncake_trace_is_sampled(trace_format: str, source: str) -> None:
    data = {"type": "random", "trace": {"file": "trace.jsonl", "format": trace_format}}

    assert _standardized({"data": data})["source"] == source


# ShareGPT, and random data replaying a trace, configure no input length: the block reports
# the mean of the 100 and 300 tokens sent, as "other", and no output length.
@pytest.mark.parametrize("data", [{"type": "shareGPT"}, {**_RANDOM, "trace": {"file": "trace.csv"}}])
def test_a_data_type_without_configured_lengths_reports_the_sent_mean(data: Dict[str, object]) -> None:
    standardized = _standardized({"data": data, "server": _SERVER})

    assert standardized["input_seq_len"] == {"distribution": "other", "value": 200.0}
    assert "output_seq_len" not in standardized


# A configured output length is left out when the server may stop at EOS (ignore_eos false), when the run has no
# server to ask, when the server is Ollama, which has no such option, and for the API types whose requests do not
# send ignore_eos or generate no tokens.
@pytest.mark.parametrize(
    "overrides",
    [
        {"server": {**_SERVER, "ignore_eos": False}},
        {},
        {"server": {**_SERVER, "type": "ollama"}},
        *(
            {"server": _SERVER, "api": {"type": api}}
            for api in ("anthropic_messages", "ollama_generate", "ollama_chat", "embeddings", "rerank")
        ),
    ],
    ids=[
        "ignore_eos off",
        "no server",
        "ollama server",
        "anthropic_messages",
        "ollama_generate",
        "ollama_chat",
        "embeddings",
        "rerank",
    ],
)
def test_an_output_length_is_left_out_unless_it_is_enforced(overrides: Dict[str, object]) -> None:
    standardized = _standardized({"data": _RANDOM, **overrides})

    assert "output_seq_len" not in standardized
    assert "input_seq_len" in standardized


# Chat, Responses and the native /generate routes of SGLang and vLLM send ignore_eos as completion does: the fixed
# 256-token output is reported.
@pytest.mark.parametrize("api", ["chat", "responses", "sglang_generate", "vllm_generate"])
def test_an_output_length_is_reported_for_each_api_that_sends_ignore_eos(api: str) -> None:
    standardized = _standardized({"data": _RANDOM, "server": _SERVER, "api": {"type": api}})

    assert standardized["output_seq_len"] == {"distribution": "fixed", "value": 256}


# Random data with both lengths written as one expression string. "256" is a fixed 256. A sum
# of a constant and a Poisson draw reports its exact mean 256 and its proven lower bound 128,
# as "other". Max(floor(Normal(128, 16)), 1) has no derivable mean: the input falls back to the
# mean of the 100 and 300 tokens sent, and no output length is reported. 100 - Binomial(99, 0.5)
# reports its mean 50.5 with both proven bounds, 1 and 100.
@pytest.mark.parametrize(
    ("expression", "expected_input", "expected_output"),
    [
        ("256", {"distribution": "fixed", "value": 256}, {"distribution": "fixed", "value": 256}),
        (
            "128 + 2*Poisson(64)",
            {"distribution": "other", "value": 256.0, "min": 128},
            {"distribution": "other", "value": 256.0, "min": 128},
        ),
        ("Max(floor(Normal(128, 16)), 1)", {"distribution": "other", "value": 200.0}, None),
        (
            "100 - Binomial(99, 0.5)",
            {"distribution": "other", "value": 50.5, "min": 1, "max": 100},
            {"distribution": "other", "value": 50.5, "min": 1, "max": 100},
        ),
    ],
)
def test_expression_lengths_report_their_mean_or_fall_back(
    expression: str, expected_input: object, expected_output: object
) -> None:
    data = {"type": "random", "input_distribution": expression, "output_distribution": expression}

    standardized = _standardized({"data": data, "server": _SERVER})

    assert standardized["input_seq_len"] == expected_input
    assert standardized.get("output_seq_len") == expected_output


# Pareto(1, 1) has an infinite mean, which no schema value can hold, so it gives no length. A data length must be a
# whole number, so no config can carry this expression: the helper is called directly.
def test_an_expression_with_an_infinite_mean_gives_no_length() -> None:
    assert _expression_length("Pareto(1, 1)") is None


# A system prompt that is always empty, as a uniform from 0 to 0 or as Binomial(0, 0.5): the schema's max must be at
# least 1, so the prefix length is 0 with min 0 and no max.
@pytest.mark.parametrize(
    ("system_prompt_len", "expected"),
    [
        ({"type": "uniform", "min": 0, "max": 0}, {"distribution": "uniform", "value": 0.0, "min": 0}),
        ("Binomial(0, 0.5)", {"distribution": "other", "value": 0.0, "min": 0}),
    ],
    ids=["uniform 0..0", "Binomial(0, 0.5)"],
)
def test_an_always_empty_prefix_has_no_max(system_prompt_len: object, expected: object) -> None:
    shared_prefix = {"num_groups": 4, "num_prompts_per_group": 3, "system_prompt_len": system_prompt_len}

    standardized = _standardized({"data": {"type": "shared_prefix", "shared_prefix": shared_prefix}})

    assert standardized["prefix"] == {"prefix_len": expected, "num_groups": 4, "num_users_per_group": 3, "num_prefixes": 1}


# shared_prefix whose system prompt length is Max(floor(Normal(100, 10)), 0), with no derivable
# mean: the schema cannot describe a prefix without its length, so the prefix block is left out
# and the rest of the load stays.
def test_shared_prefix_without_a_derivable_prefix_length_reports_no_prefix() -> None:
    standardized = _standardized(
        {
            "data": {
                "type": "shared_prefix",
                "shared_prefix": {
                    "num_groups": 4,
                    "num_prompts_per_group": 3,
                    "system_prompt_len": "Max(floor(Normal(100, 10)), 0)",
                },
            }
        }
    )

    assert "prefix" not in standardized
    assert standardized["source"] == "random"


# shared_prefix with 4 groups of 3 prompts behind a 100-token system prompt: one fixed
# 100-token prefix per group, and no multi_turn block while multi-turn chat is off.
def test_shared_prefix_reports_its_prefix() -> None:
    standardized = _standardized(
        {
            "data": {
                "type": "shared_prefix",
                "shared_prefix": {"num_groups": 4, "num_prompts_per_group": 3, "system_prompt_len": 100},
            }
        }
    )

    assert standardized["prefix"] == {
        "prefix_len": {"distribution": "fixed", "value": 100},
        "num_groups": 4,
        "num_users_per_group": 3,
        "num_prefixes": 1,
    }
    assert "multi_turn" not in standardized


# Output lengths: a shared_prefix output_len distribution, a plain output_len of 40, a plain
# output_len replaced by a legacy uniform 10..50 output_distribution, and conversation_replay's
# output_tokens_per_turn.
@pytest.mark.parametrize(
    ("data", "expected"),
    [
        (
            {"type": "shared_prefix", "shared_prefix": {"output_len": {"mean": 30, "std_dev": 5, "min": 10, "max": 50}}},
            {"distribution": "gaussian", "value": 30.0, "std_dev": 5.0, "min": 10, "max": 50},
        ),
        ({"type": "shared_prefix", "shared_prefix": {"output_len": 40}}, {"distribution": "fixed", "value": 40}),
        (
            {
                "type": "shared_prefix",
                "shared_prefix": {"output_len": 40, "output_distribution": {"type": "uniform", "min": 10, "max": 50}},
            },
            {"distribution": "uniform", "value": 30.0, "min": 10, "max": 50},
        ),
        (
            {"type": "conversation_replay", "conversation_replay": {"output_tokens_per_turn": {"type": "fixed", "mean": 128}}},
            {"distribution": "fixed", "value": 128},
        ),
    ],
)
def test_the_output_length_comes_from_the_data_config(data: Dict[str, object], expected: object) -> None:
    load = {"type": "concurrent"} if data["type"] == "conversation_replay" else {"type": "constant"}

    assert _standardized({"data": data, "server": _SERVER, "load": load})["output_seq_len"] == expected


# Multi-turn chat over groups of 3 prompts reports no max_turns: every prompt is its own session,
# whose turns follow the stage's request count. conversation_replay takes max_turns from
# turns_per_conversation (uniform 2..6), and reports none when that is unset.
@pytest.mark.parametrize(
    ("data", "expected"),
    [
        (
            {"type": "shared_prefix", "shared_prefix": {"num_prompts_per_group": 3, "enable_multi_turn_chat": True}},
            {"enabled": True},
        ),
        (
            {
                "type": "conversation_replay",
                "conversation_replay": {"turns_per_conversation": {"type": "uniform", "min": 2, "max": 6}},
            },
            {"enabled": True, "max_turns": {"distribution": "uniform", "value": 4.0, "min": 2, "max": 6}},
        ),
        ({"type": "conversation_replay", "conversation_replay": {}}, {"enabled": True}),
    ],
)
def test_multi_turn_follows_the_conversation_config(data: Dict[str, object], expected: object) -> None:
    standardized = _standardized({"data": data, "load": {"type": "concurrent"}})

    assert standardized["multi_turn"] == expected


# A synthetic_agentic data block with 200 input and 60 output tokens per turn, plus `fields`.
def _agentic(**fields: object) -> Dict[str, object]:
    lengths = {
        "input_tokens_per_turn": {"type": "fixed", "mean": 200},
        "output_tokens_per_turn": {"type": "fixed", "mean": 60},
    }
    return {"type": "synthetic_agentic", "synthetic_agentic": {"num_sessions": 5, **lengths, **fields}}


_NO_TOOLS = {"tool_catalog_size_per_agent": {"type": "fixed", "mean": 0}}
_TWO_TURNS = {"turns_per_session": {"type": "fixed", "mean": 2}}
_SESSIONS = {"type": "trace_session_replay"}


# max_turns counts requests per session. A turn of synthetic_agentic is one request without tools, else its tool loop
# plus the answer: 2 turns give 2 requests, 6 with the default loop of 2 and 4 with a loop of 1, and uniform 2..4 turns
# give uniform 6..12. No max_turns when sub-agents can spawn, when the loop depth or an empty catalog is a matter of the
# draw, or when 2 turns of 40 requests do not fit the default budget of 64. A session of one request is not multi-turn.
@pytest.mark.parametrize(
    ("fields", "expected"),
    [
        ({**_TWO_TURNS, **_NO_TOOLS}, {"enabled": True, "max_turns": {"distribution": "fixed", "value": 2}}),
        (_TWO_TURNS, {"enabled": True, "max_turns": {"distribution": "fixed", "value": 6}}),
        (
            {**_TWO_TURNS, "tool_loop_depth": {"type": "fixed", "mean": 1}},
            {"enabled": True, "max_turns": {"distribution": "fixed", "value": 4}},
        ),
        (
            {"turns_per_session": {"type": "uniform", "min": 2, "max": 4}},
            {"enabled": True, "max_turns": {"distribution": "uniform", "value": 9.0, "min": 6, "max": 12}},
        ),
        ({**_TWO_TURNS, "fanout_probability": 0.5}, {"enabled": True}),
        ({**_TWO_TURNS, "tool_loop_depth": {"type": "uniform", "min": 0, "max": 3}}, {"enabled": True}),
        ({**_TWO_TURNS, "tool_catalog_size_per_agent": {"type": "uniform", "min": 0, "max": 4}}, {"enabled": True}),
        ({**_TWO_TURNS, "tool_loop_depth": {"type": "fixed", "mean": 39}}, {"enabled": True}),
        (_NO_TOOLS, None),
    ],
)
def test_synthetic_agentic_counts_the_requests_of_a_session(fields: Dict[str, object], expected: object) -> None:
    standardized = _standardized({"data": _agentic(**fields), "api": {"type": "chat"}, "load": _SESSIONS})

    assert standardized.get("multi_turn") == expected
    # the 200 tokens per turn are the new user message only, so the input is the mean the stage sent
    assert standardized["input_seq_len"] == {"distribution": "other", "value": 200.0}


# max_turns against the sessions the generator builds, with a tool loop of 2. Each of 8 sessions of 3 turns emits
# exactly the 9 requests reported, and sessions of uniform 1..3 turns emit a multiple of 3 within the reported 3..9.
@pytest.mark.parametrize(
    ("turns", "expected", "possible"),
    [
        ({"type": "fixed", "mean": 3}, {"distribution": "fixed", "value": 9}, {9}),
        ({"type": "uniform", "min": 1, "max": 3}, {"distribution": "uniform", "value": 6.0, "min": 3, "max": 9}, {3, 6, 9}),
    ],
)
def test_max_turns_matches_the_sessions_the_generator_builds(
    turns: Dict[str, object], expected: Dict[str, object], possible: Set[int]
) -> None:
    data = _agentic(turns_per_session=turns, tool_loop_depth={"type": "fixed", "mean": 2})
    standardized = _standardized({"data": data, "api": {"type": "chat"}, "load": _SESSIONS})
    assert standardized.get("multi_turn") == {"enabled": True, "max_turns": expected}

    config = SyntheticAgenticConfig.model_validate(data["synthetic_agentic"])
    tokenizer = Mock(spec=CustomTokenizer)
    tokenizer.count_tokens.side_effect = lambda text: len(text.split())
    sent = {len(build_graph_for_session(config, GENERIC_THEME, tokenizer, session).events) for session in range(8)}
    assert sent <= possible


# Without tools and sub-agents every request is an answer of output_tokens_per_turn tokens. With tools the requests turn
# ignore_eos off, and with sub-agents some of them are short acknowledgements, so no output length is enforced.
@pytest.mark.parametrize(
    ("fields", "expected"),
    [
        ({**_TWO_TURNS, **_NO_TOOLS}, {"distribution": "fixed", "value": 60}),
        (_TWO_TURNS, None),
        ({**_TWO_TURNS, **_NO_TOOLS, "fanout_probability": 0.5}, None),
        ({**_TWO_TURNS, **_NO_TOOLS, "fanout_probability": 0.5, "max_depth": 0}, {"distribution": "fixed", "value": 60}),
    ],
)
def test_synthetic_agentic_reports_an_output_length_only_for_plain_answers(
    fields: Dict[str, object], expected: object
) -> None:
    config = {"data": _agentic(**fields), "server": _SERVER, "api": {"type": "chat"}, "load": _SESSIONS}

    assert _standardized(config).get("output_seq_len") == expected


# ShareGPT data that also carries shared_prefix and conversation_replay blocks, which only their own data types read,
# with a server that enforces output lengths: no output length, prefix or multi_turn comes from either block, and the
# input is the mean of the 100 and 300 tokens sent.
def test_the_blocks_of_other_data_types_are_not_read() -> None:
    data = {
        "type": "shareGPT",
        "shared_prefix": {
            "num_groups": 4,
            "num_prompts_per_group": 3,
            "system_prompt_len": 100,
            "output_len": 40,
            "enable_multi_turn_chat": True,
        },
        "conversation_replay": {
            "output_tokens_per_turn": {"type": "fixed", "mean": 128},
            "turns_per_conversation": {"type": "uniform", "min": 2, "max": 6},
        },
    }

    standardized = _standardized({"data": data, "server": _SERVER, "api": {"type": "chat"}, "load": {"type": "concurrent"}})

    assert standardized["input_seq_len"] == {"distribution": "other", "value": 200.0}
    assert {"output_seq_len", "prefix", "multi_turn"}.isdisjoint(standardized)


# A config with an API key: native.config carries the run's config with the key redacted and
# no null fields (data.path is unset), so the partial stays merge-safe.
def test_native_config_is_the_redacted_config_without_nulls() -> None:
    scenario = _partial({"data": _RANDOM, "server": {**_SERVER, "api_key": "sk-secret"}})["scenario"]
    assert isinstance(scenario, dict)
    native = scenario["load"]["native"]["config"]

    assert native["server"]["api_key"] == "[REDACTED]"
    assert native["data"]["type"] == "random"
    assert "path" not in native["data"]


# Without installed package metadata, tool_version reads "unknown" rather than failing the report.
def test_tool_version_is_unknown_when_inference_perf_is_not_installed() -> None:
    with patch("inference_perf.reportgen.br.v0_2.scenario.version", side_effect=PackageNotFoundError):
        partial = build_partial_report([_request(100)], None, run_uid="uid", config=Config(), stage_info=_stage())

    assert partial["scenario"]["load"]["standardized"]["tool_version"] == "unknown"


# No scenario when no input length is known (ShareGPT, nothing sent), or when the stage info or the config is not given.
@pytest.mark.parametrize(
    ("data", "requests", "stage_info"),
    [({"type": "shareGPT"}, [], _stage()), (_RANDOM, [_request(100)], None), (None, [_request(100)], _stage())],
    ids=["no input length", "no stage info", "no config"],
)
def test_no_scenario_without_an_input_length_a_stage_or_a_config(
    data: Optional[Dict[str, object]], requests: List[RequestLifecycleMetric], stage_info: Optional[StageRuntimeInfo]
) -> None:
    config = Config.model_validate({"data": data}) if data is not None else None

    partial = build_partial_report(requests, None, run_uid="uid", config=config, stage_info=stage_info)

    assert "scenario" not in partial


# A two-stage run at 2 and 4 requests/s through generate_reports: each stage partial
# describes its own stage and rate.
async def test_generate_reports_describes_each_stage_load() -> None:
    stages = [{"rate": 2.0, "duration": 10}, {"rate": 4.0, "duration": 10}]
    config = Config.model_validate({"data": _RANDOM, "load": {"type": "constant", "stages": stages}})
    collector = Mock(get_metrics=Mock(return_value=[_request(100, stage_id=0), _request(300, stage_id=1)]))
    generator = ReportGenerator(metrics_client=None, metrics_collector=collector, config=config)
    runtime = PerfRuntimeParameters(
        start_time=0.0, duration=20.0, model_server_metrics=Mock(), stages={0: _stage(0, rate=2.0), 1: _stage(1, rate=4.0)}
    )

    reports = await generator.generate_reports(ReportConfig(prometheus=None), runtime)

    partials = [r.contents for r in reports if r.name.startswith("inference-perf.partial.stage_")]
    loads = [p.get("scenario", {}).get("load", {}).get("standardized", {}) for p in partials]
    assert [(load.get("stage"), load.get("rate_qps")) for load in loads] == [(0, 2.0), (1, 4.0)]
