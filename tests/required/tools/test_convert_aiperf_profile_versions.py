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
"""The ``aiperf profile`` rows whose meaning differs between v0.12.0 and v0.14.0.

Each test runs the same argv at both verified tags, so a v0.14.0 row cannot
leak into a v0.12.0 conversion and the reverse.
"""

from typing import List

import pytest

from inference_perf.config import APIType, ConcurrentLoadStage, StandardLoadStage
from inference_perf.tools.convert import convert_aiperf_profile
from inference_perf.tools.convert.model import Conversion, PeerUsageError
from inference_perf.tools.convert.versions import AIPERF_PROFILE_PINNED, AIPERF_PROFILE_VERSIONS

V012 = "v0.12.0"
V014 = "v0.14.0"
# completions, the path these rows were verified on. The chat path has its own --isl test below.
BASE = ["--model", "m", "--endpoint-type", "completions", "--osl", "64", "--num-dataset-entries", "10"]


# Converts BASE plus extra args at one tag, e.g. at("v0.14.0", "--reset-kv-cache").
def at(version: str, *extra: str) -> Conversion:
    return convert_aiperf_profile(BASE + list(extra), version)


# The registry keeps v0.12.0 next to the new pin. Expects both tags to
# resolve and the pin to read "v0.14.0".
def test_pin_moved_and_v0_12_0_stays_verified() -> None:
    assert AIPERF_PROFILE_PINNED == V014
    assert sorted(AIPERF_PROFILE_VERSIONS) == [V012, V014]


# The completions parity argv (rate 40, 600 requests, ISL 128, OSL 64) at
# each tag. Expects the same config at both, since no row it touches moved.
def test_unchanged_rows_emit_the_same_config_at_both_tags() -> None:
    argv = ["--model", "m", "--endpoint-type", "completions", "--streaming", "--request-rate", "40"]
    argv += ["--request-count", "600", "--isl", "128", "--osl", "64", "--num-dataset-entries", "600"]
    old = convert_aiperf_profile(argv, V012)
    new = convert_aiperf_profile(argv, V014)
    assert old.config is not None and new.config is not None
    assert old.config.model_dump(exclude_unset=True) == new.config.model_dump(exclude_unset=True)


@pytest.mark.parametrize(
    "extra",
    [
        ["--allow-empty-content"],
        ["--auth-type", "sigv4"],
        ["--aws-profile", "dev"],
        ["--aws-region", "us-east-1"],
        ["--aws-service", "sagemaker"],
        ["--cache-bust-media-uuids"],
        ["--end-conversation-on-truncation"],
        ["--hf-mooncake-dataset", "org/repo"],
        ["--hf-mooncake-split", "train"],
        ["--mooncake-trace-to-hf-mapping", "messages=conversation"],
        ["--per-chunk-usage"],
        ["--random-corpus-style", "vllm"],
        ["--random-range-ratio", "0.5"],
        ["--reset-kv-cache"],
        ["--reset-kv-cache-path", "/flush"],
        ["--reset-kv-cache-timeout-seconds", "5"],
        ["--sagemaker-endpoint-name", "my-ep"],
        ["--sagemaker-inference-component-name", "ic-1"],
        ["--sagemaker-target-model", "model.tar.gz"],
        ["--sagemaker-target-variant", "AllTraffic"],
        ["--server-profiler"],
        ["--server-profiler-start-body", '{"num_steps": 5}'],
        ["--server-profiler-start-path", "/start"],
        ["--server-profiler-stop-path", "/stop"],
        ["--server-profiler-timeout-seconds", "5"],
        ["--server-profiler-url", "http://localhost:9000"],
        ["--system-prompt", "be brief"],
        ["--system-prompt-file", "prompt.txt"],
        ["--warmup-requests-per-lane", "10"],
        ["--weka-nested-timestamp-basis", "relative"],
    ],
)
# One of the thirty flags v0.14.0 adds on top of v0.12.0, e.g. --reset-kv-cache.
# At v0.12.0 it refuses as unknown. At v0.14.0 no refusal calls it unknown.
def test_flags_added_in_v0_14_0_are_unknown_at_v0_12_0(extra: List[str]) -> None:
    old = at(V012, *extra)
    assert old.refusals == [f"{extra[0]}: not in the verified aiperf profile v0.12.0 flag surface"]
    new = at(V014, *extra)
    assert not any("flag surface" in refusal for refusal in new.refusals), new.refusals


# --bogus at each tag. Expects the unknown-flag refusal to name the tag the
# argv was checked against.
def test_unknown_flag_refusal_names_the_tag() -> None:
    assert at(V012, "--bogus").refusals == ["--bogus: not in the verified aiperf profile v0.12.0 flag surface"]
    assert at(V014, "--bogus").refusals == ["--bogus: not in the verified aiperf profile v0.14.0 flag surface"]


# --endpoint-type audio_transcription. v0.12.0 has no such plugin, so it is
# outside the registry. v0.14.0 registers it, and it has no API type.
def test_audio_transcription_joins_the_registry_at_v0_14_0() -> None:
    old = at(V012, "--endpoint-type", "audio_transcription")
    assert old.refusals == ["--endpoint-type: 'audio_transcription' is not in the verified v0.12.0 endpoint registry"]
    new = at(V014, "--endpoint-type", "audio_transcription")
    assert new.config is None
    assert any("'audio_transcription' has no API type" in refusal for refusal in new.refusals), new.refusals


# --transport http, sagemaker, and grpc across both tags. v0.12.0 registers
# only http and refuses sagemaker/grpc as outside its registry; v0.14.0
# registers sagemaker too, refusing it as unsupported while grpc stays unknown.
def test_transport_handling_differs_by_tag() -> None:
    http_old = at(V012, "--transport", "http")
    assert http_old.config is not None
    assert "--transport (only http is registered at v0.12.0)" in http_old.dropped
    for name in ("sagemaker", "grpc"):
        old = at(V012, "--transport", name)
        assert old.config is None
        assert old.refusals == [f"--transport: '{name}' is not in the verified v0.12.0 transport registry"]
    http_new = at(V014, "--transport", "http")
    assert http_new.config is not None
    assert "--transport http (inference-perf uses HTTP)" in http_new.dropped
    sm = at(V014, "--transport", "sagemaker")
    assert sm.config is None
    assert sm.refusals == ["--transport: transport 'sagemaker' has no equivalent (only http converts)"]
    bogus = at(V014, "--transport", "grpc")
    assert bogus.config is None
    assert bogus.refusals == ["--transport: 'grpc' is not in the verified v0.14.0 transport registry"]


# --export-outputs-json and --no-export-outputs-json across both tags. The
# positive flag drops at v0.12.0; --no-export-outputs-json raises PeerUsageError
# at v0.12.0 and converts and drops at v0.14.0.
def test_no_export_outputs_json_differs_by_tag() -> None:
    positive_old = at(V012, "--export-outputs-json")
    assert positive_old.config is not None
    assert "--export-outputs-json" in positive_old.dropped
    with pytest.raises(PeerUsageError, match="--no-export-outputs-json is not an aiperf flag at v0.12.0"):
        at(V012, "--no-export-outputs-json")
    new = at(V014, "--no-export-outputs-json")
    assert new.config is not None
    assert "--export-outputs-json" in new.dropped


# --end-conversation-on-truncation and --no-end-conversation-on-truncation.
# Both are unknown at v0.12.0 and drop as inert for single-turn runs at v0.14.0.
def test_end_conversation_on_truncation_and_negation() -> None:
    assert at(V012, "--no-end-conversation-on-truncation").refusals == [
        "--no-end-conversation-on-truncation: not in the verified aiperf profile v0.12.0 flag surface"
    ]
    for flag in ("--end-conversation-on-truncation", "--no-end-conversation-on-truncation"):
        new = at(V014, flag)
        assert new.config is not None
        assert "--end-conversation-on-truncation (inert for single-turn synthetic runs)" in new.dropped


@pytest.mark.parametrize(("concurrency", "expected_v14"), [("1", 10), ("4", 10), ("16", 32)])
# Unbounded concurrency runs at v0.12.0 vs v0.14.0. v0.12.0 sends 10 requests
# regardless of concurrency; v0.14.0 sends max(10, 2 * concurrency).
def test_unbounded_concurrency_request_count_differs_by_tag(concurrency: str, expected_v14: int) -> None:
    argv = ["--model", "m", "--endpoint-type", "completions", "--osl", "64", "--concurrency", concurrency]
    old = convert_aiperf_profile(argv, V012)
    new = convert_aiperf_profile(argv, V014)
    assert old.config is not None and new.config is not None
    old_stage = old.config.load.stages[0]
    new_stage = new.config.load.stages[0]
    assert isinstance(old_stage, ConcurrentLoadStage) and isinstance(new_stage, ConcurrentLoadStage)
    assert old_stage.num_requests == 10
    assert new_stage.num_requests == expected_v14
    assert any(f"max(10, 2 x concurrency {concurrency})" in item for item in new.assumptions), new.assumptions


# Unbounded --concurrency 64 at v0.14.0 needs 128 requests, exceeding the
# default 100-entry pool, so it refuses prompt reuse unless the pool is raised.
def test_unbounded_concurrency_past_default_pool_refuses_at_v0_14_0() -> None:
    argv = ["--model", "m", "--endpoint-type", "completions", "--osl", "64", "--concurrency", "64"]
    refused = convert_aiperf_profile(argv, V014)
    assert refused.config is None
    assert any(r.startswith("--num-dataset-entries:") and "128 requests" in r for r in refused.refusals), refused.refusals
    sized = convert_aiperf_profile(argv + ["--num-dataset-entries", "128"], V014)
    assert sized.config is not None
    stage = sized.config.load.stages[0]
    assert isinstance(stage, ConcurrentLoadStage)
    assert stage.num_requests == 128


# Unbounded --request-rate 5 at both tags sends 10 requests (2s stage), citing
# _validate_profiling at v0.12.0 and _default_stop_condition at v0.14.0.
def test_unbounded_rate_run_still_sends_ten_requests_at_v0_14_0() -> None:
    old = at(V012, "--request-rate", "5")
    assert old.config is not None
    assert any('prof.setdefault("requests", 10)' in item for item in old.assumptions), old.assumptions
    conversion = at(V014, "--request-rate", "5")
    assert conversion.config is not None
    stage = conversion.config.load.stages[0]
    assert isinstance(stage, StandardLoadStage)
    assert stage.rate == 5.0
    assert stage.duration == 2
    assert any("aiperf v0.14.0 rate run sends 10 requests" in item for item in conversion.assumptions)


# --isl 128 at each tag on completions. Both emit a fixed 128-token input.
# v0.12.0 records the one-token shortfall on a BOS-prepending server. v0.14.0
# subtracts the BOS itself, so it records the length the server sees and no
# shortfall. Neither records the chat reading (content in the user message,
# the template on top of --isl).
def test_isl_special_token_reading_differs_by_tag() -> None:
    old = at(V012, "--isl", "128")
    new = at(V014, "--isl", "128")
    assert old.config is not None and new.config is not None
    assert old.config.data.input_distribution == new.config.data.input_distribution
    old_isl = [item for item in old.assumptions if item.startswith("--isl 128:")]
    new_isl = [item for item in new.assumptions if item.startswith("--isl 128:")]
    assert len(old_isl) == 1 and len(new_isl) == 1
    assert old_isl[0].startswith("--isl 128: aiperf puts") and "BOS-prepending" in old_isl[0]
    assert "one token shorter" in old_isl[0]
    assert new_isl[0].startswith("--isl 128: aiperf v0.14.0 subtracts") and "server sees" in new_isl[0]
    assert not any("one token shorter" in item for item in new.assumptions), new.assumptions
    assert "user message" not in old_isl[0] and "on top of --isl" not in new_isl[0]


# --isl 128 on aiperf's default chat endpoint at each tag. Both emit a fixed
# 128-token input. v0.12.0 records one token less in the user message with a
# BOS tokenizer. v0.14.0 subtracts the special tokens as inference-perf does,
# so it records equal content. Neither records the completions reading (the
# length the server sees), since the chat template comes on top of --isl.
def test_isl_reading_on_chat_differs_by_tag() -> None:
    argv = ["--model", "m", "--osl", "64", "--num-dataset-entries", "10", "--isl", "128"]
    old = convert_aiperf_profile(argv, V012)
    new = convert_aiperf_profile(argv, V014)
    assert old.config is not None and new.config is not None
    assert old.config.api.type == new.config.api.type == APIType.Chat
    assert old.config.data.input_distribution == new.config.data.input_distribution
    old_isl = [item for item in old.assumptions if item.startswith("--isl 128:")]
    new_isl = [item for item in new.assumptions if item.startswith("--isl 128:")]
    assert len(old_isl) == 1 and len(new_isl) == 1
    assert "in the user message" in old_isl[0] and "one token shorter" in old_isl[0]
    assert "aiperf v0.14.0 subtracts" in new_isl[0] and "on top of --isl" in new_isl[0]
    assert "server sees" not in new_isl[0] and "BOS-prepending" not in old_isl[0]


@pytest.mark.parametrize("extra", [[], ["--session-header", "X-Session"]])
# A bare run and one with --session-header X-Session. Only v0.14.0 adds the
# no-equivalent note for the X-Session-Affinity header it sends by default.
def test_session_affinity_header_note_at_v0_14_0_only(extra: List[str]) -> None:
    old = at(V012, *extra)
    new = at(V014, *extra)
    assert old.config is not None and new.config is not None
    assert not any("X-Session-Affinity" in item for item in old.no_equivalents)
    assert any(item.startswith("X-Session-Affinity: aiperf v0.14.0") for item in new.no_equivalents)


# --session-header X-Session-Affinity at v0.14.0. The flag already maps that
# header to api.session_id_header_key, so no "sends no such header" note.
def test_session_header_naming_the_affinity_header_skips_the_note() -> None:
    conversion = at(V014, "--session-header", "X-Session-Affinity")
    assert conversion.config is not None
    assert conversion.config.api.session_id_header_key == "X-Session-Affinity"
    assert not any(item.startswith("X-Session-Affinity:") for item in conversion.no_equivalents)


@pytest.mark.parametrize("name", ["X-Session-Affinity", "x-session-affinity"])
# --header <name>:pin with X-B:b. v0.12.0 sends both headers. v0.14.0 overwrites
# the affinity one with the correlation id, so only X-B is written.
def test_affinity_header_from_the_argv_drops_at_v0_14_0(name: str) -> None:
    old = at(V012, "--header", f"{name}:pin", "X-B:b")
    assert old.config is not None
    assert old.config.api.headers == {name: "pin", "X-B": "b"}
    new = at(V014, "--header", f"{name}:pin", "X-B:b")
    assert new.config is not None
    assert new.config.api.headers == {"X-B": "b"}
    assert f"--header {name} (aiperf v0.14.0 replaces it with the correlation id)" in new.dropped


@pytest.mark.parametrize(
    ("flag", "reason_fragment"),
    [
        ("--per-chunk-usage", "continuous_usage_stats"),
        ("--allow-empty-content", "TTFT and timeline metrics"),
        ("--cache-bust-media-uuids", "media UUID cache busting"),
    ],
)
# Boolean flags added in v0.14.0 that refuse when enabled and drop as inert
# when explicitly disabled with =false.
def test_v0_14_0_boolean_flags_refuse_and_false_drops(flag: str, reason_fragment: str) -> None:
    refused = at(V014, flag)
    assert refused.config is None
    assert any(refusal.startswith(f"{flag}:") and reason_fragment in refusal for refusal in refused.refusals)
    inert = at(V014, f"{flag}=false")
    assert inert.config is not None
    assert f"{flag} (explicitly disabled; inert)" in inert.dropped


@pytest.mark.parametrize("flag", ["--no-per-chunk-usage", "--no-allow-empty-content", "--no-cache-bust-media-uuids"])
# Negations of v0.14.0 boolean flags that declare no negative=. At v0.12.0
# the positive does not exist, so they refuse as unknown; at v0.14.0 they raise
# PeerUsageError, as aiperf does.
def test_undeclared_v0_14_0_negations_are_unknown_at_v0_12_0_and_usage_error_at_v0_14_0(flag: str) -> None:
    assert at(V012, flag).refusals == [f"{flag}: not in the verified aiperf profile v0.12.0 flag surface"]
    with pytest.raises(PeerUsageError, match=f"{flag} is not an aiperf flag at v0.14.0"):
        at(V014, flag)


@pytest.mark.parametrize(
    ("extra", "path"),
    [
        (["--reset-kv-cache"], "/reset_prefix_cache"),
        (["--reset-kv-cache-path", "/flush"], "/flush"),
        (["--reset-kv-cache-timeout-seconds", "5"], "/reset_prefix_cache"),
    ],
)
# The switch alone, a path alone (/flush), or a timeout alone each turn the
# hook on in aiperf. Expects a config, the path in the note, and the flag dropped.
def test_reset_kv_cache_converts_with_a_note(extra: List[str], path: str) -> None:
    conversion = at(V014, *extra)
    assert conversion.config is not None
    assert any(item.startswith(f"KV-cache reset: aiperf POSTs {path} ") for item in conversion.no_equivalents)
    assert extra[0] in conversion.dropped


@pytest.mark.parametrize(
    ("extra", "start", "stop"),
    [
        (["--server-profiler"], "/start_profile", "/stop_profile"),
        (["--server-profiler-start-path", "/go"], "/go", "/stop_profile"),
        (["--server-profiler-stop-path", "/halt"], "/start_profile", "/halt"),
        (["--server-profiler-timeout-seconds", "5"], "/start_profile", "/stop_profile"),
        (["--server-profiler-url", "http://host:9000", "http://host:9001"], "/start_profile", "/stop_profile"),
        (["--server-profiler-start-body", '{"num_steps": 20}'], "/start_profile", "/stop_profile"),
    ],
)
# The switch alone or any profiler option turns the profiler hook on.
# Expects a config, note with the active start/stop paths, and the flag dropped.
def test_server_profiler_converts_with_a_note(extra: List[str], start: str, stop: str) -> None:
    conversion = at(V014, *extra)
    assert conversion.config is not None
    assert any(
        item.startswith(f"server profiler: aiperf POSTs {start} before each profiling phase and {stop} after")
        for item in conversion.no_equivalents
    ), conversion.no_equivalents
    assert extra[0] in conversion.dropped


@pytest.mark.parametrize(
    ("flag", "note_prefix"),
    [
        ("--reset-kv-cache", "KV-cache reset:"),
        ("--server-profiler", "server profiler:"),
    ],
)
# Explicitly disabled control-hook switches (--reset-kv-cache=false,
# --server-profiler=false) drop the flag without emitting a hook note.
def test_disabled_control_hook_switches_emit_no_note(flag: str, note_prefix: str) -> None:
    conversion = at(V014, f"{flag}=false")
    assert conversion.config is not None
    assert flag in conversion.dropped
    assert not any(item.startswith(note_prefix) for item in conversion.no_equivalents), conversion.no_equivalents


@pytest.mark.parametrize("flag", ["--server-profiler-url", "--mooncake-trace-to-hf-mapping"])
# Both new consume_multiple flags followed immediately by --streaming carry no
# value tokens, so they leave the field at its default and stay inert.
def test_empty_v0_14_0_multi_value_flags_are_inert(flag: str) -> None:
    conversion = at(V014, flag, "--streaming")
    assert conversion.refusals == []
    assert conversion.config is not None
    assert conversion.config.api.streaming is True
    assert flag not in conversion.dropped
    assert not any(item.startswith("server profiler:") for item in conversion.no_equivalents), conversion.no_equivalents


@pytest.mark.parametrize("body", ["not-json", "[1, 2, 3]", '"string"'])
# --server-profiler-start-body rejects invalid JSON and non-object JSON values
# in aiperf. Expects PeerUsageError naming the flag.
def test_server_profiler_start_body_rejects_non_object_json(body: str) -> None:
    with pytest.raises(PeerUsageError, match="--server-profiler-start-body must be a JSON object"):
        at(V014, "--server-profiler-start-body", body)


@pytest.mark.parametrize("path", ["flush", "http://host/flush", "/http://host/flush"])
# A hook path aiperf's require_relative_path rejects: no leading slash, a full
# URL, or a leading-slash path containing "://". Expects a usage error.
def test_control_hook_path_aiperf_rejects_is_a_usage_error(path: str) -> None:
    with pytest.raises(PeerUsageError, match="--reset-kv-cache-path must be a relative path"):
        at(V014, "--reset-kv-cache-path", path)


@pytest.mark.parametrize(
    ("extra", "reason_fragment"),
    [
        (["--random-range-ratio", "0.5"], "ratio window"),
        (["--system-prompt", "be brief"], "verbatim system prompt"),
        (["--system-prompt-file", "prompt.txt"], "verbatim system prompt"),
        (["--auth-type", "sigv4"], "AWS SigV4"),
        (["--aws-region", "us-east-1"], "AWS SigV4"),
        (["--aws-profile", "dev"], "AWS SigV4"),
        (["--aws-service", "sagemaker"], "AWS SigV4"),
        (["--sagemaker-endpoint-name", "ep"], "SageMaker Runtime"),
        (["--sagemaker-target-model", "m.tar.gz"], "SageMaker Runtime"),
        (["--sagemaker-inference-component-name", "ic"], "SageMaker Runtime"),
        (["--sagemaker-target-variant", "v1"], "SageMaker Runtime"),
        (["--hf-mooncake-dataset", "org/ds"], "dataset loaders"),
        (["--hf-mooncake-split", "train"], "dataset loaders"),
        (["--mooncake-trace-to-hf-mapping", "messages=msgs", "tools=t"], "dataset loaders"),
        (["--weka-nested-timestamp-basis", "absolute"], "dataset loaders"),
        (["--warmup-requests-per-lane", "10"], "agentic replay warmup"),
    ],
)
# A v0.14.0 flag without a verified equivalent, e.g. --sagemaker-endpoint-name ep.
# Expects no config and a refusal carrying the named reason.
def test_v0_14_0_unsupported_flags_refuse(extra: List[str], reason_fragment: str) -> None:
    conversion = at(V014, *extra)
    assert conversion.config is None
    assert any(refusal.startswith(f"{extra[0]}: ") and reason_fragment in refusal for refusal in conversion.refusals)


# --random-corpus-style sglang without a ratio only picks the random corpus
# token pool. Expects a config and the flag dropped.
def test_random_corpus_style_drops() -> None:
    conversion = at(V014, "--random-corpus-style", "sglang")
    assert conversion.config is not None
    assert any(item.startswith("--random-corpus-style (") for item in conversion.dropped)
