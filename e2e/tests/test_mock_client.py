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
import asyncio
import json
from pathlib import Path

import pytest

from utils.benchmark import run_benchmark_minimal

# Absolute, because run_benchmark_minimal starts the run from a temp directory.
_OTEL_TRACES = Path(__file__).resolve().parents[2] / "examples" / "otel" / "test_traces" / "simple"


@pytest.mark.asyncio
async def test_simple_mock_client_benchmark():
    result = await run_benchmark_minimal("e2e/configs/e2e_simple_mock_client.yaml", timeout_sec=None)
    assert result.success, "Benchmark failed"
    assert result.reports, "No reports generated from benchmark"
    assert result.reports["per_request_lifecycle_metrics.json"], "Missing requests report"
    assert result.reports["stage_0_lifecycle_metrics.json"], "Missing stage report"
    assert result.reports["summary_lifecycle_metrics.json"], "Missing summary report"

    requests_report = result.reports["per_request_lifecycle_metrics.json"]
    stage_report = result.reports["stage_0_lifecycle_metrics.json"]
    summary_report = result.reports["summary_lifecycle_metrics.json"]

    assert len(requests_report) == 10, "the number of requests should be 10"
    assert stage_report["load_summary"]["achieved_rate"] > 1 or stage_report["load_summary"]["achieved_rate"] == pytest.approx(
        1, abs=0.2
    ), "the achieved rate should be close to 1.0"
    assert summary_report["successes"]["count"] == 10


# Two chat requests against the mock server with api.response_format json_object. Expects each
# per-request entry's "request" to be JSON that carries the response_format the config sets.
@pytest.mark.asyncio
async def test_recorded_request_carries_the_response_format() -> None:
    config = {
        "data": {"type": "mock"},
        "load": {"type": "constant", "stages": [{"rate": 2, "duration": 1}], "num_workers": 1},
        "api": {"type": "chat", "response_format": {"type": "json_object"}},
        "server": {"type": "mock", "base_url": "http://0.0.0.0:8000"},
        "report": {"request_lifecycle": {"summary": True, "per_stage": True, "per_request": True}},
    }

    result = await run_benchmark_minimal(config, timeout_sec=120)

    assert result.success, f"Benchmark failed (rc={result.return_code}, timed_out={result.timed_out}).\n{result.stdout}"
    entries = result.reports["per_request_lifecycle_metrics.json"]
    assert len(entries) == 2
    for entry in entries:
        assert json.loads(entry["request"])["response_format"] == {"type": "json_object"}


# Two concurrent stages against the mock server: 8 requests at concurrency 1, then 4 at concurrency 4.
# Their reports carry requested_rate 8.0 then 4.0, the stages' num_requests (#1246), and validation.json
# has no cross_report.stage_rates warning, since a concurrent run has no request rate to ramp.
@pytest.mark.asyncio
async def test_concurrent_stages_sending_fewer_requests_do_not_warn_about_rates() -> None:
    config = {
        "data": {"type": "mock"},
        "load": {
            "type": "concurrent",
            "stages": [{"num_requests": 8, "concurrency_level": 1}, {"num_requests": 4, "concurrency_level": 4}],
            "num_workers": 1,
        },
        "api": {"type": "chat"},
        "server": {"type": "mock", "base_url": "http://0.0.0.0:8000"},
        "report": {"request_lifecycle": {"summary": True, "per_stage": True, "per_request": False}},
    }

    result = await run_benchmark_minimal(config, timeout_sec=180)

    assert result.success, f"Benchmark failed (rc={result.return_code}, timed_out={result.timed_out}).\n{result.stdout}"
    requested = [result.reports[f"stage_{i}_lifecycle_metrics.json"]["load_summary"]["requested_rate"] for i in (0, 1)]
    assert requested == [8.0, 4.0]
    warnings = result.reports["validation.json"]["global"]["warnings"]
    assert not any(w["check"] == "cross_report.stage_rates" for w in warnings), warnings


# A billsum_conversations file whose turns are from "human" and "gpt", sent as chat to the mock server.
# Both requests carry the bill as "user" and the summary as "assistant", the roles chat templates know.
@pytest.mark.asyncio
async def test_billsum_chat_sends_api_roles(tmp_path: Path) -> None:
    data_file = tmp_path / "rows.json"
    row = {"conversations": [{"from": "human", "value": "A bill."}, {"from": "gpt", "value": "A summary."}]}
    data_file.write_text(json.dumps([row, row]), encoding="utf-8")
    config = {
        "data": {"type": "billsum_conversations", "path": data_file.as_posix()},
        "load": {"type": "constant", "stages": [{"rate": 2, "duration": 1}], "num_workers": 1},
        "api": {"type": "chat"},
        "server": {"type": "mock", "base_url": "http://0.0.0.0:8000"},
        "tokenizer": {"pretrained_model_name_or_path": "gpt2"},
        "report": {"request_lifecycle": {"summary": True, "per_stage": True, "per_request": True}},
    }

    result = await run_benchmark_minimal(config, timeout_sec=120)

    assert result.success, f"Benchmark failed (rc={result.return_code}, timed_out={result.timed_out}).\n{result.stdout}"
    entries = result.reports["per_request_lifecycle_metrics.json"]
    assert len(entries) == 2
    for entry in entries:
        messages = json.loads(entry["request"])["messages"]
        assert [(m["role"], m["content"]) for m in messages] == [("user", "A bill."), ("assistant", "A summary.")]


# A two-row infinity_instruct file and a stage of 5 requests against the mock server. The rows are
# sent again once they run out, so all 5 requests succeed and both prompts appear.
@pytest.mark.asyncio
async def test_infinity_instruct_stage_longer_than_the_dataset(tmp_path: Path) -> None:
    data_file = tmp_path / "rows.json"
    rows = [
        {"conversations": [{"from": "human", "value": prompt}, {"from": "gpt", "value": "An answer."}]}
        for prompt in ("What is a pod?", "What is a node?")
    ]
    data_file.write_text(json.dumps(rows), encoding="utf-8")
    config = {
        "data": {"type": "infinity_instruct", "path": data_file.as_posix()},
        "load": {"type": "constant", "stages": [{"rate": 5, "duration": 1}], "num_workers": 1},
        "api": {"type": "completion"},
        "server": {"type": "mock", "base_url": "http://0.0.0.0:8000"},
        "tokenizer": {"pretrained_model_name_or_path": "gpt2"},
        "report": {"request_lifecycle": {"summary": True, "per_stage": True, "per_request": True}},
    }

    result = await run_benchmark_minimal(config, timeout_sec=120)

    assert result.success, f"Benchmark failed (rc={result.return_code}, timed_out={result.timed_out}).\n{result.stdout}"
    assert result.reports["summary_lifecycle_metrics.json"]["successes"]["count"] == 5
    prompts = {json.loads(entry["request"])["prompt"] for entry in result.reports["per_request_lifecycle_metrics.json"]}
    assert prompts == {"What is a pod?", "What is a node?"}


# OTel replay of the two sample chains (6 requests) against the mock server, with one span
# attribute the traces carry and one they lack mapped to labels. Every per-request entry
# records provider=openai and the missing attribute's fallback, tier=default.
# `--analyze <report-dir> --analyze-group-by-labels provider` then writes label_slices.json with one
# group, provider=openai, whose summary equals the run's summary_lifecycle_metrics.json.
@pytest.mark.asyncio
async def test_otel_replay_records_request_labels() -> None:
    config = {
        "data": {
            "type": "otel_trace_replay",
            "otel_trace_replay": {
                "trace_files": [
                    str(_OTEL_TRACES / "simple_chain.json"),
                    str(_OTEL_TRACES / "simple_chain_alt.json"),
                ],
                "use_static_model": True,
                "static_model_name": "mock_model",
                "attribute_to_label_map": {"gen_ai.provider.name": "provider", "no.such.attribute": "tier"},
            },
        },
        "load": {
            "type": "trace_session_replay",
            "stages": [{"concurrent_sessions": 2}],
            "num_workers": 2,
            "worker_max_concurrency": 4,
        },
        "api": {"type": "chat"},
        "server": {"type": "mock", "base_url": "http://0.0.0.0:8000"},
        "tokenizer": {"pretrained_model_name_or_path": "gpt2"},
        "report": {"request_lifecycle": {"summary": True, "per_stage": True, "per_request": True}},
    }

    result = await run_benchmark_minimal(config, timeout_sec=180)

    assert result.success, f"Benchmark failed (rc={result.return_code}, timed_out={result.timed_out}).\n{result.stdout}"
    entries = result.reports["per_request_lifecycle_metrics.json"]
    assert len(entries) == 6
    for entry in entries:
        assert entry["info"]["labels"] == {"provider": "openai", "tier": "default"}

    analyze = await asyncio.create_subprocess_exec(
        "inference-perf", "--analyze", str(result.work_dir), "--analyze-group-by-labels", "provider"
    )
    assert await analyze.wait() == 0
    (group,) = json.loads((result.work_dir / "label_slices.json").read_text())
    assert group.pop("labels") == {"provider": "openai"}
    assert group == result.reports["summary_lifecycle_metrics.json"]


# OTel replay of the two sample chains (3 chained events each) against the mock server.
# Expects each of the 6 per-request entries to name its session and its graph event, so the
# entries group into the two chains with the same three events in each.
@pytest.mark.asyncio
async def test_otel_replay_records_session_and_event_identity() -> None:
    config = {
        "data": {
            "type": "otel_trace_replay",
            "otel_trace_replay": {
                "trace_files": [
                    str(_OTEL_TRACES / "simple_chain.json"),
                    str(_OTEL_TRACES / "simple_chain_alt.json"),
                ],
                "use_static_model": True,
                "static_model_name": "mock_model",
            },
        },
        "load": {
            "type": "trace_session_replay",
            "stages": [{"concurrent_sessions": 2}],
            "num_workers": 2,
            "worker_max_concurrency": 4,
        },
        "api": {"type": "chat"},
        "server": {"type": "mock", "base_url": "http://0.0.0.0:8000"},
        "tokenizer": {"pretrained_model_name_or_path": "gpt2"},
        "report": {"request_lifecycle": {"summary": True, "per_stage": True, "per_request": True}},
    }

    result = await run_benchmark_minimal(config, timeout_sec=180)

    assert result.success, f"Benchmark failed (rc={result.return_code}, timed_out={result.timed_out}).\n{result.stdout}"
    entries = result.reports["per_request_lifecycle_metrics.json"]
    events = ["event_000_capital_question", "event_001_landmarks_question", "event_002_eiffel_tower_height"]
    # Session ids are trace{slot}_{trace_id}. The replay shuffles the slots, so only the trace id is compared.
    identities = [(entry["session_id"].partition("_")[2], entry["info"]["graph_event_id"]) for entry in entries]
    assert sorted(identities) == [
        (trace_id, event) for trace_id in ("paris_conversation_chain", "paris_conversation_chain_COPY") for event in events
    ]


# Two shared-prefix users in multi-turn chat against the mock server, three turns each
# (6 requests), with and without a request timeout shorter than the mock latency.
# Expects the run to end with all 6 recorded: a turn that completes or times out hands
# its session to the next turn.
@pytest.mark.asyncio
@pytest.mark.parametrize("request_timeout, expected_error", [(None, None), (0.2, "TimeoutError")])
async def test_multi_turn_sessions_run_every_turn(request_timeout: float | None, expected_error: str | None) -> None:
    config = {
        "data": {
            "type": "shared_prefix",
            "shared_prefix": {
                "num_unique_system_prompts": 1,
                "num_users_per_system_prompt": 2,
                "system_prompt_len": 20,
                "question_len": 10,
                "output_len": 10,
                "enable_multi_turn_chat": True,
            },
        },
        "load": {
            "type": "constant",
            "stages": [{"rate": 2, "duration": 3}],
            "num_workers": 1,
            "worker_max_concurrency": 10,
            "request_timeout": request_timeout,
        },
        "api": {"type": "completion"},
        "server": {"type": "mock", "base_url": "http://0.0.0.0:8000"},
        "tokenizer": {"pretrained_model_name_or_path": "gpt2"},
        "report": {"request_lifecycle": {"summary": True, "per_stage": True, "per_request": True}},
    }

    result = await run_benchmark_minimal(config, timeout_sec=120)

    assert result.success, f"Benchmark failed (rc={result.return_code}, timed_out={result.timed_out}).\n{result.stdout}"
    entries = result.reports["per_request_lifecycle_metrics.json"]
    assert len(entries) == 6
    for entry in entries:
        assert (entry["error"] or {}).get("error_type") == expected_error


# OTel replay of the two sample chains (3 chained events each) against the mock server,
# with a request timeout shorter than the mock latency.
# Expects the run to end with 2 entries, both TimeoutError: each chain's first event
# times out and fails its session, so the 4 events after them are not sent.
@pytest.mark.asyncio
async def test_otel_replay_timeout_fails_the_session_and_ends_the_run() -> None:
    config = {
        "data": {
            "type": "otel_trace_replay",
            "otel_trace_replay": {
                "trace_files": [
                    str(_OTEL_TRACES / "simple_chain.json"),
                    str(_OTEL_TRACES / "simple_chain_alt.json"),
                ],
                "use_static_model": True,
                "static_model_name": "mock_model",
            },
        },
        "load": {
            "type": "trace_session_replay",
            "stages": [{"concurrent_sessions": 2}],
            "num_workers": 2,
            "worker_max_concurrency": 4,
            "request_timeout": 0.2,
        },
        "api": {"type": "chat"},
        "server": {"type": "mock", "base_url": "http://0.0.0.0:8000"},
        "tokenizer": {"pretrained_model_name_or_path": "gpt2"},
        "report": {"request_lifecycle": {"summary": True, "per_stage": True, "per_request": True}},
    }

    result = await run_benchmark_minimal(config, timeout_sec=120)

    assert result.success, f"Benchmark failed (rc={result.return_code}, timed_out={result.timed_out}).\n{result.stdout}"
    entries = result.reports["per_request_lifecycle_metrics.json"]
    assert [entry["error"]["error_type"] for entry in entries] == ["TimeoutError"] * 2


# Azure trace with a blank line between the header and its 3 rows, sent 0.5 s apart, against the
# mock server. Expects the run to end with all 3 requests: the offsets count from the first row,
# not from the epoch, which would put the first send decades away.
@pytest.mark.asyncio
async def test_azure_trace_replay_with_a_blank_first_row_sends_every_request(tmp_path: Path) -> None:
    trace = tmp_path / "trace.csv"
    trace.write_text(
        "TIMESTAMP,ContextTokens,GeneratedTokens\n"
        "\n"
        "2023-01-01 00:00:00.000000,15,5\n"
        "2023-01-01 00:00:00.500000,20,6\n"
        "2023-01-01 00:00:01.000000,25,7\n"
    )
    trace_config = {"file": str(trace), "format": "AzurePublicDataset"}
    config = {
        "data": {"type": "random", "trace": trace_config},
        "load": {
            "type": "trace_replay",
            "trace": trace_config,
            "stages": [{"rate": 1, "duration": 3}],
            "num_workers": 1,
        },
        "api": {"type": "completion"},
        "server": {"type": "mock", "base_url": "http://0.0.0.0:8000"},
        "tokenizer": {"pretrained_model_name_or_path": "gpt2"},
        "report": {"request_lifecycle": {"summary": True, "per_stage": True, "per_request": True}},
    }

    result = await run_benchmark_minimal(config, timeout_sec=120)

    assert result.success, f"Benchmark failed (rc={result.return_code}, timed_out={result.timed_out}).\n{result.stdout}"
    assert len(result.reports["per_request_lifecycle_metrics.json"]) == 3


# A two-stage trace_replay run builds one trace reader in LoadGenerator and a new load timer for each
# stage, and both stages replay the same two-request trace. The trace is parsed once for the whole run,
# so the run's output carries exactly one "Loading traces from" line rather than one per stage.
@pytest.mark.asyncio
async def test_trace_replay_parses_the_trace_once_across_stages(tmp_path: Path) -> None:
    trace_file = tmp_path / "trace.csv"
    trace_file.write_text(
        "TIMESTAMP,ContextTokens,GeneratedTokens\n2024-01-01 00:00:00.000000,10,5\n2024-01-01 00:00:00.050000,10,5\n"
    )
    config = {
        "data": {"type": "mock"},
        "load": {
            "type": "trace_replay",
            "num_workers": 1,
            "trace": {"file": str(trace_file)},
            # The trace sets the send times; the stage rate only sizes the planned request count
            # for a mock datagen, which carries no trace of its own.
            "stages": [{"rate": 1, "duration": 2}, {"rate": 1, "duration": 2}],
        },
        "api": {"type": "completion"},
        "server": {"type": "mock", "base_url": "http://0.0.0.0:8000"},
        "report": {"request_lifecycle": {"summary": True, "per_stage": True, "per_request": True}},
    }
    result = await run_benchmark_minimal(config, timeout_sec=None)
    assert result.success, f"Benchmark failed: {result.stdout[-2000:]}"
    assert result.stdout.count("Loading traces from") == 1, result.stdout
    # Both stages replay the trace's two requests, so four requests reach the mock server.
    summary = result.reports["summary_lifecycle_metrics.json"]
    assert summary["successes"]["count"] == 4, summary
