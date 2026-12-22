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
"""Top-level Config assembly: read_config, deep_merge, and cross-field validators.

Per-surface schema rules live in the sibling modules that mirror the
``inference_perf.config`` package (``loadgen/``, ``datagen/``, ``client/``,
etc.). This file covers only the glue: loading YAML into a ``Config``,
merging overrides, timestamp substitution, and the whole-config validators
defined on ``Config`` itself.
"""

import logging
import os
import tempfile
from pathlib import Path
from typing import IO, Any

import pytest
import yaml

from inference_perf.config import (
    APIType,
    Config,
    DataGenType,
    LoadType,
    MetricsClientType,
    deep_merge,
    read_config,
)
from inference_perf.config.loadgen import BatchLoadStage, ConcurrentLoadStage, StandardLoadStage, TraceSessionReplayLoadStage

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))


def test_read_config() -> None:
    config = read_config(os.path.join(REPO_ROOT, "config.yml"))

    assert isinstance(config, Config)
    assert config.api.type == APIType.Completion
    assert config.data.type == DataGenType.ShareGPT
    assert config.load.type == LoadType.CONSTANT
    if config.metrics:
        assert config.metrics.type == MetricsClientType.PROMETHEUS
    assert config.report.request_lifecycle.summary is True


def test_read_config_empty_yaml_uses_defaults() -> None:
    """An empty config file is valid; the resulting Config is all defaults."""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as tmp:
        tmp.write("")
        tmp_path = tmp.name
    try:
        config = read_config(tmp_path)
        assert config == Config()
    finally:
        os.remove(tmp_path)


def test_read_config_decodes_utf8_regardless_of_locale(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A UTF-8 config loads the same on a host whose locale encoding is not UTF-8.

    Text-mode ``open()`` without ``encoding=`` decodes with the locale encoding, which is
    cp1252 on most Windows hosts. The default ``open`` is swapped for one that falls back to
    cp1252, as Windows does, so the test checks this on every platform.
    """
    import builtins

    import inference_perf.config.config as config_module

    def cp1252_default_open(file: str, mode: str = "r", encoding: str | None = None) -> IO[str]:
        return builtins.open(file, mode, encoding=encoding or "cp1252")

    monkeypatch.setattr(config_module, "open", cp1252_default_open, raising=False)

    # "\u00e9" decodes to mojibake under cp1252; the CJK bytes include 0x81, which cp1252 cannot decode.
    config_path = tmp_path / "config.yml"
    config_path.write_text('api:\n  headers:\n    X-Team: "caf\u00e9 \u6771\u4eac"\n', encoding="utf-8")

    config = read_config(str(config_path))

    assert config.api.headers == {"X-Team": "caf\u00e9 \u6771\u4eac"}


def test_read_config_no_file_returns_defaults() -> None:
    assert read_config() == Config()


def test_deep_merge() -> None:
    base = {
        "api": APIType.Chat,
        "data": {"type": DataGenType.ShareGPT},
        "load": {"type": LoadType.CONSTANT},
        "metrics": {"type": MetricsClientType.PROMETHEUS},
    }
    override = {
        "data": {"type": DataGenType.Mock},
        "load": {"type": LoadType.POISSON},
    }
    merged = deep_merge(base, override)

    assert merged["api"] == APIType.Chat
    assert merged["data"]["type"] == DataGenType.Mock
    assert merged["load"]["type"] == LoadType.POISSON
    assert merged["metrics"]["type"] == MetricsClientType.PROMETHEUS


def test_deep_merge_does_not_mutate_inputs() -> None:
    base = {"data": {"type": "mock", "path": "keep"}}
    override = {"data": {"type": "synthetic"}}

    merged = deep_merge(base, override)

    assert merged["data"] == {"type": "synthetic", "path": "keep"}
    # Originals untouched.
    assert base == {"data": {"type": "mock", "path": "keep"}}
    assert override == {"data": {"type": "synthetic"}}


def test_read_config_cli_overrides_win() -> None:
    config_content = {"data": {"type": "shareGPT"}}
    with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as tmp:
        yaml.dump(config_content, tmp)
        tmp_path = tmp.name
    try:
        config = read_config(tmp_path, cli_overrides={"data": {"type": "mock"}})
        assert config.data.type == DataGenType.Mock
    finally:
        os.remove(tmp_path)


# A constant stage with a named stop condition and two concurrent stages: the config echoed at startup
# loads with yaml.safe_load, and its load.stages are the stages' fields, e.g. {"rate": 4.0, "duration": 30, ...}.
@pytest.mark.parametrize(
    "load",
    [
        {
            "type": "constant",
            "stages": [{"rate": 4, "duration": 30, "stop_conditions": [{"name": "enough", "condition": "completed >= 6"}]}],
        },
        {
            "type": "concurrent",
            "stages": [{"num_requests": 8, "concurrency_level": 1}, {"num_requests": 4, "concurrency_level": 4}],
        },
    ],
)
def test_read_config_echoes_stages_as_plain_yaml(load: dict[str, object], caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.INFO, logger="inference_perf.config.config"):
        config = read_config(cli_overrides={"data": {"type": "mock"}, "load": load})

    echoed = caplog.text.split("Benchmarking with the following config:\n\n", 1)[1]
    assert "!!python" not in echoed
    assert yaml.safe_load(echoed)["load"]["stages"] == [stage.model_dump(mode="json") for stage in config.load.stages]


def test_read_config_timestamp_substitution() -> None:
    # Create a minimalistic config with {timestamp} in the storage path
    config_content = {
        "storage": {
            "local_storage": {"path": "reports-{timestamp}"},
            "google_cloud_storage": {"bucket_name": "my-bucket", "path": "gcs-reports-{timestamp}"},
            "simple_storage_service": {"bucket_name": "my-bucket", "path": "s3-reports-{timestamp}"},
        }
    }

    with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as tmp:
        yaml.dump(config_content, tmp)
        tmp_path = tmp.name

    try:
        config = read_config(tmp_path)
        # Verify substitution happened
        assert config.storage is not None
        assert "{timestamp}" not in config.storage.local_storage.path
        assert config.storage.local_storage.path.startswith("reports-")

        assert config.storage.google_cloud_storage is not None
        assert "{timestamp}" not in config.storage.google_cloud_storage.path
        assert config.storage.google_cloud_storage.path.startswith("gcs-reports-")

        assert config.storage.simple_storage_service is not None
        assert "{timestamp}" not in config.storage.simple_storage_service.path
        assert config.storage.simple_storage_service.path.startswith("s3-reports-")
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def test_otel_trace_replay_requires_trace_session_replay_load() -> None:
    """Config-level validator: otel_trace_replay data demands session-replay load."""
    with pytest.raises(ValueError, match="requires load.type 'trace_session_replay'"):
        Config.model_validate(
            {
                "data": {"type": "otel_trace_replay"},
                "load": {"type": "constant"},
            }
        )


def test_otel_trace_replay_with_session_replay_load_ok() -> None:
    config = Config.model_validate(
        {
            "data": {"type": "otel_trace_replay"},
            "load": {"type": "trace_session_replay"},
        }
    )
    assert config.data.type == DataGenType.OTelTraceReplay
    assert config.load.type == LoadType.TRACE_SESSION_REPLAY


# --- duration-bounded stages vs datagen settings -------------------------
#
# A duration-bounded session-replay stage replays the corpus once it runs out, which
# turns two datagen settings into silent contradictions. Both settings live under
# ``data`` and ``duration`` lives under ``load``, so neither surface's own validator
# can see the conflict — it has to be caught here.

_OTEL_SOURCE = {"hf_dataset_path": "org/dataset"}


def _replay_config(
    datagen_overrides: dict[str, Any], stage: dict[str, Any], data_type: str = "otel_trace_replay"
) -> dict[str, Any]:
    """A minimal session-replay config, parameterized on the bits under test."""
    source = _OTEL_SOURCE if data_type == "otel_trace_replay" else {"trace_directory": "/traces"}
    return {
        "data": {"type": data_type, data_type: {**source, **datagen_overrides}},
        "load": {"type": "trace_session_replay", "stages": [stage]},
    }


def test_duration_stage_rejects_duplicate_sessions_target_for_otel_replay() -> None:
    """Padding the corpus and replaying it mint colliding ``_dupN`` session IDs.

    ``duplicate_sessions_target`` numbers its copies with one global counter, while
    corpus cycling numbers per source trace, so the two independently produce the same
    ID — and session state, completion tracking and cleanup are all keyed by ID.
    Cycling makes the padding redundant, so the fix is to drop it.
    """
    with pytest.raises(ValueError, match="duplicate_sessions_target cannot be combined with"):
        Config.model_validate(_replay_config({"duplicate_sessions_target": 100}, {"concurrent_sessions": 4, "duration": 1800}))


def test_duration_stage_rejects_disable_output_substitution() -> None:
    """A replayed session triggers the substitution this setting asks to turn off.

    ``OTelTraceReplayConfig`` already rejects ``disable_output_substitution`` alongside
    the two other ways of producing duplicate sessions. Corpus cycling is a third way,
    and it is switched on from ``load``, where that validator cannot see it.
    """
    with pytest.raises(ValueError, match="disable_output_substitution=True cannot be combined with"):
        Config.model_validate(
            _replay_config({"disable_output_substitution": True}, {"concurrent_sessions": 4, "duration": 1800})
        )


def test_count_bounded_stage_still_allows_duplicate_sessions_target() -> None:
    """Guard: the rejection is about cycling, not about the setting itself."""
    config = Config.model_validate(
        _replay_config({"duplicate_sessions_target": 100}, {"concurrent_sessions": 4, "num_sessions": 50})
    )
    assert config.data.otel_trace_replay is not None
    assert config.data.otel_trace_replay.duplicate_sessions_target == 100


def test_duration_stage_allows_duplicate_sessions_target_for_weka_replay() -> None:
    """Guard: weka_trace_replay cannot cycle, so padding is how duration covers a window.

    Weka builds every session up front (the eager path), so it has no way to resolve an
    index past its corpus. A duration-bounded weka stage ends when its corpus does, which
    makes ``duplicate_sessions_target`` the only way to fill the window — the opposite of
    the otel case above.
    """
    config = Config.model_validate(
        _replay_config(
            {"duplicate_sessions_target": 100},
            {"concurrent_sessions": 4, "duration": 1800},
            data_type="weka_trace_replay",
        )
    )
    assert config.data.weka_trace_replay is not None
    assert config.data.weka_trace_replay.duplicate_sessions_target == 100


def test_disable_output_substitution_without_duration_still_allowed() -> None:
    """Guard: verbatim replay is fine on its own; only cycling contradicts it."""
    config = Config.model_validate(
        _replay_config({"disable_output_substitution": True}, {"concurrent_sessions": 4, "num_sessions": 50})
    )
    assert config.data.otel_trace_replay is not None
    assert config.data.otel_trace_replay.disable_output_substitution is True


def test_duration_stage_rejects_unlimited_concurrency_without_a_rate() -> None:
    """Nothing would bound admission: an unlimited pool drawing from a replaying corpus.

    ``concurrent_sessions: 0`` means "start everything at once", which is well defined
    for a fixed corpus and meaningless for one that replays -- "everything" is unbounded.
    The dispatch loop admits sessions until something says stop, and with no concurrency
    cap and no rate the only thing left is the deadline, so a single loop iteration starts
    sessions as fast as the process can build them for the whole window. Measured at ~120k
    sessions/second against a scripted generator, each one permanently growing the
    generator's index tables: a 30-minute stage would try for hundreds of millions.
    """
    with pytest.raises(ValueError, match="concurrent_sessions: 0 cannot be combined with"):
        Config.model_validate(_replay_config({}, {"concurrent_sessions": 0, "duration": 1800}))


def test_duration_stage_allows_unlimited_concurrency_with_a_rate() -> None:
    """Guard: session_rate bounds admission on its own, so the pool need not.

    This is a legitimate open-loop shape -- offer N sessions per second for the window and
    let the pool grow to whatever that implies -- so it must keep working.
    """
    config = Config.model_validate(_replay_config({}, {"concurrent_sessions": 0, "duration": 1800, "session_rate": 10}))
    stage = config.load.stages[0]
    assert isinstance(stage, TraceSessionReplayLoadStage)
    assert stage.concurrent_sessions == 0


def test_count_bounded_stage_still_allows_unlimited_concurrency() -> None:
    """Guard: the documented stress mode is untouched. A fixed corpus bounds itself."""
    config = Config.model_validate(_replay_config({}, {"concurrent_sessions": 0, "num_sessions": 50}))
    stage = config.load.stages[0]
    assert isinstance(stage, TraceSessionReplayLoadStage)
    assert stage.concurrent_sessions == 0


def test_duration_stage_allows_unlimited_concurrency_for_weka_replay() -> None:
    """Guard: weka cannot replay, so its corpus still bounds admission by itself."""
    config = Config.model_validate(
        _replay_config({}, {"concurrent_sessions": 0, "duration": 1800}, data_type="weka_trace_replay")
    )
    assert config.data.weka_trace_replay is not None


# --- sglang_generate and LoRA ---------------------------------------------

_LORA_SPLIT = {"lora_traffic_split": [{"name": "adapter-a", "split": 1.0}]}


# api.type sglang_generate with a LoRA traffic split -> rejected: /generate would serve the base model.
def test_sglang_generate_rejects_lora_traffic_split() -> None:
    with pytest.raises(ValueError, match="lora_traffic_split is not supported with api.type 'sglang_generate'"):
        Config.model_validate({"api": {"type": "sglang_generate"}, "load": _LORA_SPLIT})


# api.type completion with the same split -> accepted, as before.
def test_lora_traffic_split_accepted_for_completion() -> None:
    config = Config.model_validate({"api": {"type": "completion"}, "load": _LORA_SPLIT})
    assert config.load.lora_traffic_split is not None


# api.type sglang_generate with no split -> accepted.
def test_sglang_generate_accepted_without_lora_traffic_split() -> None:
    config = Config.model_validate({"api": {"type": "sglang_generate"}})
    assert config.load.lora_traffic_split is None


# --- batch load type -----------------------------------------------------

# One batch stage of one job of 2 records.
_BATCH_LOAD = {"type": "batch", "stages": [{"batches": [{"batch_size": 2}]}]}


# A config file with load.type batch and one stage of jobs of 3 (30m window) and 2 records, read the way the CLI
# reads it -> the stage is a BatchLoadStage with those jobs, not a constant-rate stage missing rate and duration.
def test_read_config_reads_batch_stages(tmp_path: Path) -> None:
    config_file = tmp_path / "batch.yml"
    config_file.write_text(
        yaml.safe_dump(
            {
                "load": {
                    "type": "batch",
                    "stages": [{"batches": [{"batch_size": 3, "completion_window": "30m"}, {"batch_size": 2}]}],
                }
            }
        )
    )

    config = read_config(str(config_file))

    (stage,) = config.load.stages
    assert isinstance(stage, BatchLoadStage)
    assert [(job.batch_size, job.completion_window) for job in stage.batches] == [(3, "30m"), (2, "24h")]


# load.type batch with api.type completion, chat or embeddings (each has a Batch API endpoint) -> accepted.
@pytest.mark.parametrize("api_type", ["completion", "chat", "embeddings"])
def test_batch_load_accepts_api_types_with_a_batch_endpoint(api_type: str) -> None:
    config = Config.model_validate({"api": {"type": api_type}, "load": _BATCH_LOAD})
    assert config.load.type == LoadType.BATCH


# load.type batch with api.type rerank, anthropic_messages or sglang_generate -> rejected, naming the api.type:
# the Batch API has no endpoint for them.
@pytest.mark.parametrize("api_type", ["rerank", "anthropic_messages", "sglang_generate"])
def test_batch_load_rejects_api_types_without_a_batch_endpoint(api_type: str) -> None:
    with pytest.raises(ValueError, match=f"load.type 'batch' does not support api.type '{api_type}'"):
        Config.model_validate({"api": {"type": api_type}, "load": _BATCH_LOAD})


# load.type batch with api.streaming true -> rejected: a batch returns whole responses, so nothing would stream.
def test_batch_load_rejects_streaming() -> None:
    with pytest.raises(ValueError, match="load.type 'batch' needs api.streaming false"):
        Config.model_validate({"api": {"type": "chat", "streaming": True}, "load": _BATCH_LOAD})


# load.type batch with server.type mock -> rejected when the config loads, before the tokenizer and the data do:
# the mock server type has no Batch API.
def test_batch_load_rejects_the_mock_server_type() -> None:
    with pytest.raises(ValueError, match="load.type 'batch' needs an OpenAI-compatible server.type"):
        Config.model_validate({"server": {"type": "mock", "base_url": "http://localhost:8000"}, "load": _BATCH_LOAD})


# load.type batch with server.type ollama and api.type completion -> rejected naming ollama: Ollama has no Batch API.
def test_batch_load_rejects_the_ollama_server_type() -> None:
    with pytest.raises(ValueError, match="needs an OpenAI-compatible server.type .*, not ollama"):
        Config.model_validate(
            {
                "api": {"type": "completion"},
                "server": {"type": "ollama", "base_url": "http://localhost:11434"},
                "load": _BATCH_LOAD,
            }
        )


# load.type batch with server.type vllm -> accepted.
def test_batch_load_accepts_an_openai_compatible_server_type() -> None:
    config = Config.model_validate({"server": {"type": "vllm", "base_url": "http://localhost:8000"}, "load": _BATCH_LOAD})
    assert config.server is not None


# load.type batch with a LoRA traffic split of adapter-a at 1.0 -> rejected: every line of a batch names the
# run's one model.
def test_batch_load_rejects_lora_traffic_split() -> None:
    with pytest.raises(ValueError, match="load.lora_traffic_split is not supported with load.type 'batch'"):
        Config.model_validate({"api": {"type": "completion"}, "load": {**_BATCH_LOAD, **_LORA_SPLIT}})


# --- server.type ollama with Prometheus metrics ----------------------------

_PROMETHEUS_METRICS = {"type": "prometheus", "prometheus": {"url": "http://localhost:9090"}}


# server.type ollama with metrics.type prometheus -> rejected: Ollama exports no metrics to query.
def test_ollama_rejects_prometheus_metrics() -> None:
    with pytest.raises(ValueError, match="metrics.type 'prometheus' is not supported with server.type 'ollama'"):
        Config.model_validate(
            {"server": {"type": "ollama", "base_url": "http://localhost:11434"}, "metrics": _PROMETHEUS_METRICS}
        )


# server.type vllm with the same metrics -> accepted.
def test_prometheus_metrics_accepted_for_vllm() -> None:
    config = Config.model_validate(
        {"server": {"type": "vllm", "base_url": "http://localhost:8000"}, "metrics": _PROMETHEUS_METRICS}
    )
    assert config.metrics is not None


# server.type ollama with no metrics section, or metrics.type default -> accepted.
@pytest.mark.parametrize("metrics", [None, {"type": "default"}])
def test_ollama_accepted_without_prometheus_metrics(metrics: object) -> None:
    config = Config.model_validate({"server": {"type": "ollama", "base_url": "http://localhost:11434"}, "metrics": metrics})
    assert config.server is not None


# No server section with metrics.type prometheus -> accepted: the rule is about Ollama alone.
def test_prometheus_metrics_accepted_without_a_server() -> None:
    config = Config.model_validate({"metrics": _PROMETHEUS_METRICS})
    assert config.metrics is not None


# --- conversation replay load-type and concurrency validation ------------


def test_conversation_replay_requires_concurrent_load() -> None:
    with pytest.raises(ValueError, match="requires load.type 'concurrent'"):
        Config.model_validate(
            {
                "data": {"type": "conversation_replay", "conversation_replay": {"num_conversations": 4}},
                "load": {"type": "constant"},
            }
        )


def test_conversation_replay_rejects_concurrency_above_conversation_count() -> None:
    with pytest.raises(ValueError, match=r"concurrency_level \(5\) cannot exceed.*num_conversations \(4\)"):
        Config.model_validate(
            {
                "data": {"type": "conversation_replay", "conversation_replay": {"num_conversations": 4}},
                "load": {
                    "type": "concurrent",
                    "stages": [{"num_requests": 10, "concurrency_level": 5}],
                },
            }
        )


# Expressions whose peak exceeds num_conversations are rejected with both the expression and its peak named.
# Inputs: 'floor(Min(1 + t, 6))' vs 4 conversations (peak 6) and 'floor(Max(1, Min(t/2, 120 - t/2)))' vs 50 (peak 59).
@pytest.mark.parametrize(
    ("expr", "num_conversations", "expected_pattern"),
    [
        (
            "floor(Min(1 + t, 6))",
            4,
            r"concurrency_level \(floor\(Min\(1 \+ t, 6\)\), peak 6\) cannot exceed.*num_conversations \(4\)",
        ),
        (
            "floor(Max(1, Min(t/2, 120 - t/2)))",
            50,
            r"concurrency_level \(floor\(Max\(1, Min\(t/2, 120 - t/2\)\)\), peak 59\) cannot exceed.*num_conversations \(50\)",
        ),
    ],
)
def test_conversation_replay_rejects_an_expression_whose_peak_exceeds_conversation_count(
    expr: str,
    num_conversations: int,
    expected_pattern: str,
) -> None:
    with pytest.raises(ValueError, match=expected_pattern):
        Config.model_validate(
            {
                "data": {"type": "conversation_replay", "conversation_replay": {"num_conversations": num_conversations}},
                "load": {
                    "type": "concurrent",
                    "stages": [{"num_requests": 10, "concurrency_level": expr}],
                },
            }
        )


def test_conversation_replay_accepts_concurrency_at_or_below_conversation_count() -> None:
    config = Config.model_validate(
        {
            "data": {"type": "conversation_replay", "conversation_replay": {"num_conversations": 4}},
            "load": {
                "type": "concurrent",
                "stages": [
                    {"num_requests": 10, "concurrency_level": 2},
                    {"num_requests": 10, "concurrency_level": 4},
                ],
            },
        }
    )

    assert config.data.type == DataGenType.ConversationReplay
    assert config.load.type == LoadType.CONCURRENT


# --- conversation replay concurrency default ------------------------------
#
# `concurrency_level` is required on every concurrent stage, but conversation replay has
# a pool size in `data.conversation_replay.num_conversations` that a stage can be sized
# from, so leaving it out means "run the whole pool". These tests pin that default to
# conversation replay alone.


# Builds the smallest conversation replay config: `num_conversations` blueprints and the
# given concurrent stages, with no other settings.
def _conversation_replay_config(
    stages: list[dict[str, object]], num_conversations: int | float | str = 4
) -> dict[str, object]:
    return {
        "data": {"type": "conversation_replay", "conversation_replay": {"num_conversations": num_conversations}},
        "load": {"type": "concurrent", "stages": stages},
    }


# An omitted concurrency_level on a conversation replay stage resolves to the pool size:
# num_conversations 4 with one bare stage {num_requests: 10} yields concurrency_level 4.
def test_conversation_replay_omitted_concurrency_defaults_to_num_conversations() -> None:
    config = Config.model_validate(_conversation_replay_config([{"num_requests": 10}]))

    stage = config.load.stages[0]
    assert isinstance(stage, ConcurrentLoadStage)
    assert stage.concurrency_level == 4


# An explicit value is never replaced by the default: a stage of 2 out of 4 conversations
# keeps concurrency_level 2, and a sibling that omits it still gets 4.
def test_conversation_replay_explicit_concurrency_is_kept() -> None:
    config = Config.model_validate(_conversation_replay_config([{"num_requests": 10, "concurrency_level": 2}]))
    defaulted = Config.model_validate(
        _conversation_replay_config([{"num_requests": 10, "concurrency_level": 2}, {"num_requests": 10}])
    )

    explicit_stage = config.load.stages[0]
    assert isinstance(explicit_stage, ConcurrentLoadStage)
    assert explicit_stage.concurrency_level == 2
    sibling_stage = defaulted.load.stages[1]
    assert isinstance(sibling_stage, ConcurrentLoadStage)
    assert sibling_stage.concurrency_level == 4


# The default is conversation replay only: with any other data generator an omitted
# concurrency_level is still a validation error naming the missing field.
def test_non_conversation_replay_still_requires_concurrency() -> None:
    with pytest.raises(ValueError, match="concurrency_level"):
        Config.model_validate({"data": {"type": "mock"}, "load": {"type": "concurrent", "stages": [{"num_requests": 10}]}})


# Guard: the unchanged path still accepts an explicit concurrency_level, so the test above
# fails because the field is required rather than because plain concurrent load broke.
def test_non_conversation_replay_explicit_concurrency_still_loads() -> None:
    config = Config.model_validate(
        {"data": {"type": "mock"}, "load": {"type": "concurrent", "stages": [{"num_requests": 10, "concurrency_level": 3}]}}
    )

    stage = config.load.stages[0]
    assert isinstance(stage, ConcurrentLoadStage)
    assert stage.concurrency_level == 3


# Defaulting fills gaps, it does not relax the ceiling: with one stage defaulted and a
# sibling asking for 5 of 4 conversations, the num_conversations check still fires.
def test_conversation_replay_still_rejects_concurrency_above_num_conversations() -> None:
    with pytest.raises(ValueError, match=r"concurrency_level \(5\) cannot exceed.*num_conversations \(4\)"):
        Config.model_validate(
            _conversation_replay_config([{"num_requests": 10}, {"num_requests": 10, "concurrency_level": 5}])
        )


# read_config turns stages into models before Config validates them, so the default has to
# be filled in there too: a YAML file with a bare stage loads and ends up at 7.
def test_read_config_defaults_conversation_replay_concurrency() -> None:
    config_content = _conversation_replay_config([{"num_requests": 10}], num_conversations=7)
    with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as tmp:
        yaml.dump(config_content, tmp)
        tmp_path = tmp.name
    try:
        config = read_config(tmp_path)
    finally:
        os.remove(tmp_path)

    stage = config.load.stages[0]
    assert isinstance(stage, ConcurrentLoadStage)
    assert stage.concurrency_level == 7


# Writes a conversation replay config to a temporary YAML file and returns the path; the
# caller removes it.
def _write_conversation_replay_config(stages: list[dict[str, object]], num_conversations: int | float | str) -> str:
    with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as tmp:
        yaml.dump(_conversation_replay_config(stages, num_conversations), tmp)
        return tmp.name


# read_config builds the stage models before Config validates anything, so a fractional count
# has to be reported against the field the file sets: num_conversations 4.7 names
# data.conversation_replay.num_conversations rather than only the copied concurrency_level.
def test_read_config_reports_a_fractional_num_conversations_by_its_data_field() -> None:
    path = _write_conversation_replay_config([{"num_requests": 10}], 4.7)
    try:
        with pytest.raises(ValueError, match=r"data\.conversation_replay\.num_conversations"):
            read_config(path)
    finally:
        os.remove(path)


# A zero count is rejected by num_conversations and by the stage size copied from it, so the
# error has to name the field the file writes instead of the stage field it was copied to.
def test_read_config_reports_a_zero_num_conversations_by_its_data_field() -> None:
    path = _write_conversation_replay_config([{"num_requests": 10}], 0)
    try:
        with pytest.raises(ValueError, match=r"data\.conversation_replay\.num_conversations"):
            read_config(path)
    finally:
        os.remove(path)


# A quoted count reaches the stage as written and the field coerces it, so num_conversations
# "4" sizes the stage at 4 rather than at the field's own default, which the ceiling check
# would then reject against the real count.
def test_conversation_replay_default_follows_a_quoted_num_conversations() -> None:
    config = Config.model_validate(_conversation_replay_config([{"num_requests": 10}], num_conversations="4"))

    stage = config.load.stages[0]
    assert isinstance(stage, ConcurrentLoadStage)
    assert stage.concurrency_level == 4


# A fractional count is rejected with an error that names the field the user wrote, not a
# rounded stage size: the message points at data.conversation_replay.num_conversations.
def test_conversation_replay_fractional_num_conversations_is_rejected_by_data() -> None:
    with pytest.raises(ValueError, match=r"data\.conversation_replay\.num_conversations"):
        Config.model_validate(_conversation_replay_config([{"num_requests": 10}], num_conversations=4.7))


# The same for a count that is not a number at all: the error names
# data.conversation_replay.num_conversations, so the stage default never hides it.
def test_conversation_replay_non_integer_num_conversations_is_reported_by_data() -> None:
    with pytest.raises(ValueError, match=r"data\.conversation_replay\.num_conversations"):
        Config.model_validate(_conversation_replay_config([{"num_requests": 10}], num_conversations="four"))


# A missing conversation_replay block keeps the specific message instead of a stage error:
# the stage is filled in with the field's own default, so the data validator runs and
# reports that data.conversation_replay is what is missing.
def test_conversation_replay_without_the_block_keeps_the_specific_error() -> None:
    with pytest.raises(ValueError, match=r"data\.conversation_replay is required when data\.type is 'conversation_replay'"):
        Config.model_validate(
            {"data": {"type": "conversation_replay"}, "load": {"type": "concurrent", "stages": [{"num_requests": 10}]}}
        )


# An empty conversation_replay block is valid, so the stage follows the field's own default
# and the two agree: an empty block still yields concurrency_level == num_conversations.
def test_conversation_replay_default_follows_the_num_conversations_field_default() -> None:
    config = Config.model_validate(
        {
            "data": {"type": "conversation_replay", "conversation_replay": {}},
            "load": {"type": "concurrent", "stages": [{"num_requests": 10}]},
        }
    )

    stage = config.load.stages[0]
    conversation_config = config.data.conversation_replay
    assert isinstance(stage, ConcurrentLoadStage)
    assert conversation_config is not None
    assert stage.concurrency_level == conversation_config.num_conversations


# A validated config is dumped with concurrency_level already on every stage, in JSON mode
# ("concurrent") and in python mode (LoadType.CONCURRENT), so reloading either dump leaves
# the resolved size alone instead of needing the null-safe rewrite to run again.
def test_conversation_replay_default_survives_a_round_trip() -> None:
    config = Config.model_validate(_conversation_replay_config([{"num_requests": 10}]))

    for reloaded in (Config.model_validate(config.model_dump(mode="json")), Config.model_validate(config.model_dump())):
        stage = reloaded.load.stages[0]
        assert isinstance(stage, ConcurrentLoadStage)
        assert stage.concurrency_level == 4


# A YAML file whose stage sets stop_condition 't >= 30' instead of duration loads through read_config; the stage's effective_duration is 30.0.
def test_read_config_stop_condition_stage() -> None:
    config_content = {
        "data": {"type": "mock"},
        "load": {"type": "constant", "stages": [{"rate": 2, "stop_condition": "t >= 30"}]},
    }
    with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as tmp:
        yaml.dump(config_content, tmp)
        tmp_path = tmp.name
    try:
        config = read_config(tmp_path)
        stage = config.load.stages[0]
        assert isinstance(stage, StandardLoadStage)
        assert stage.duration is None
        assert stage.stop_condition == "t >= 30"
        assert stage.effective_duration == 30.0
    finally:
        os.remove(tmp_path)


# A YAML stage whose stop_condition is the object form {condition: '(t >= 300) |
# (quantile_over_time(0.99, ttft[30s]) > 2)', hold: 2} loads through read_config with that hold; effective_duration
# is the 300s deadline.
def test_read_config_stop_condition_object_form() -> None:
    config_content = {
        "data": {"type": "mock"},
        "load": {
            "type": "constant",
            "stages": [
                {
                    "rate": 2,
                    "stop_condition": {"condition": "(t >= 300) | (quantile_over_time(0.99, ttft[30s]) > 2)", "hold": 2},
                }
            ],
        },
    }
    with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as tmp:
        yaml.dump(config_content, tmp)
        tmp_path = tmp.name
    try:
        config = read_config(tmp_path)
        stage = config.load.stages[0]
        assert isinstance(stage, StandardLoadStage)
        assert stage.stop_settings.condition == "(t >= 300) | (quantile_over_time(0.99, ttft[30s]) > 2)"
        assert stage.stop_settings.hold == 2
        assert stage.effective_duration == 300.0
    finally:
        os.remove(tmp_path)


# Config with both string and object stop_condition round-trips through pickle and model_dump(mode="json") ->
# model_validate without failing on cached SymPy Predicate internals.
def test_stop_condition_config_pickles_and_json_round_trips() -> None:
    import pickle

    from inference_perf.config import LoadConfig, LoadType, StopConditionConfig

    cfg = Config(
        load=LoadConfig(
            type=LoadType.CONSTANT,
            stages=[
                StandardLoadStage(rate=2, stop_condition="t >= 30"),
                StandardLoadStage(rate=5, stop_condition=StopConditionConfig(condition="(t >= 60) | (errors >= 3)", hold=2)),
            ],
        )
    )
    restored_pickle = pickle.loads(pickle.dumps(cfg))
    assert isinstance(restored_pickle, Config)
    p0, p1 = restored_pickle.load.stages
    assert isinstance(p0, StandardLoadStage) and isinstance(p1, StandardLoadStage)
    assert p0.effective_duration == 30.0
    assert p1.stop_settings.hold == 2

    dumped = cfg.model_dump(mode="json")
    restored_json = Config.model_validate(dumped)
    j0, j1 = restored_json.load.stages
    assert isinstance(j0, StandardLoadStage) and isinstance(j1, StandardLoadStage)
    assert j0.stop_condition == "t >= 30"
    assert j1.stop_settings == StopConditionConfig(condition="(t >= 60) | (errors >= 3)", hold=2)


# An otel_trace_replay stage bounded by stop_condition '(t >= 1800) | (errors >= 10)' cycles its corpus the way a
# duration stage does, so it gets the same checks: duplicate_sessions_target and concurrent_sessions 0 with no
# session_rate are both rejected.
def test_stop_condition_stage_gets_the_corpus_cycling_checks() -> None:
    stage = {"concurrent_sessions": 4, "stop_condition": "(t >= 1800) | (errors >= 10)"}
    with pytest.raises(ValueError, match="duplicate_sessions_target cannot be combined with"):
        Config.model_validate(_replay_config({"duplicate_sessions_target": 100}, stage))
    with pytest.raises(ValueError, match="concurrent_sessions: 0 cannot be combined with"):
        Config.model_validate(_replay_config({}, {**stage, "concurrent_sessions": 0}))


# load.type batch with audio_transcription or audio_translation -> rejected: the Batch API has no audio endpoint.
@pytest.mark.parametrize("api_type", ["audio_transcription", "audio_translation"])
def test_batch_load_rejects_audio_api_types(api_type: str) -> None:
    with pytest.raises(ValueError, match=f"load.type 'batch' does not support api.type '{api_type}'"):
        Config.model_validate({"api": {"type": api_type}, "load": _BATCH_LOAD})


# examples/audio/config.yml loads cleanly via read_config with audio_transcription and synthetic audio durations.
def test_audio_example_config_loads() -> None:
    from pathlib import Path

    example_path = Path(__file__).resolve().parents[3] / "examples" / "audio" / "config.yml"
    config = read_config(str(example_path))
    assert config.api.type.value == "audio_transcription"
    assert config.data.multimodal is not None
    assert config.data.multimodal.audio is not None
    assert config.data.multimodal.audio.durations == 5.0


# Writes a config dict to a temporary YAML file and loads it through read_config, the path the CLI takes.
def _read_config_from(config_content: dict[str, object]) -> Config:
    with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as tmp:
        yaml.dump(config_content, tmp)
        tmp_path = tmp.name
    try:
        return read_config(tmp_path)
    finally:
        os.remove(tmp_path)


# A YAML file with request_interval 0.1 for 3s loads through read_config whether load.type is omitted
# or explicitly set to constant, and model_dump -> model_validate round-trips cleanly.
def test_read_config_request_interval_stage_with_omitted_or_constant_load_type() -> None:
    for load_cfg in (
        {"stages": [{"request_interval": 0.1, "duration": 3}]},
        {"type": "constant", "stages": [{"request_interval": 0.1, "duration": 3}]},
    ):
        config = _read_config_from({"data": {"type": "mock"}, "load": load_cfg})
        stage = config.load.stages[0]
        assert isinstance(stage, StandardLoadStage)
        assert stage.request_interval == 0.1
        assert stage.request_schedule.expected_requests == 30
        for mode in ("python", "json"):
            reloaded = Config.model_validate(config.model_dump(mode=mode))
            reloaded_stage = reloaded.load.stages[0]
            assert isinstance(reloaded_stage, StandardLoadStage)
            assert reloaded_stage.request_interval == 0.1


# load.type: poisson and load.type: trace_replay are rejected alongside request_interval through read_config
# and CLI overrides.
def test_read_config_request_interval_stage_rejects_conflicting_load_type() -> None:
    for load_type in ("poisson", "trace_replay"):
        with pytest.raises(ValueError, match="request_interval"):
            _read_config_from(
                {"data": {"type": "mock"}, "load": {"type": load_type, "stages": [{"request_interval": 0.1, "duration": 3}]}}
            )

    with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as tmp:
        yaml.dump({"data": {"type": "mock"}, "load": {"stages": [{"request_interval": 0.1, "duration": 3}]}}, tmp)
        tmp_path = tmp.name
    try:
        with pytest.raises(ValueError, match="load.type"):
            read_config(tmp_path, {"load": {"type": "poisson"}})
    finally:
        os.remove(tmp_path)
