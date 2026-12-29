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
"""``aiperf profile`` argv -> inference-perf config, keyed to AIPerf v0.12.0 and v0.14.0.

The flag surface is the CLI-named fields of AIPerf's ``CLIConfig``
(``src/aiperf/config/flags/cli_config.py``): 252 at v0.12.0 and 282 at
v0.14.0, which adds thirty and adds ``--no-export-outputs-json`` to
``export_outputs_json``. They are mirrored below as a flat table so an unknown
flag is a refusal rather than a silent drop. A field a later tag adds is
unknown at an earlier one. Aliases
(``--isl``/``--synthetic-input-tokens-mean``) resolve to one field.
AIPerf's ``CLIParameter`` defaults ``negative=False``, so no boolean flag
grows an automatic ``--no-`` spelling: the only negations are the ``negative=``
declarations mirrored in the rows below (nine at v0.12.0, eleven at v0.14.0),
plus four fields whose own primary name starts with ``--no-``, the same at both
tags. Any other ``--no-`` token whose positive spelling is a known flag at the
tag is a usage error here, as it is for aiperf.

Verified behavior the rows rely on, the same at both tags unless the v0.14.0
list below says otherwise:

- Synthetic lengths sample a positive normal (ceiling, floor 1, no upper
  clamp); ``stddev <= 0`` returns a true fixed length.
- The completions endpoint sends ``max_tokens`` only when an OSL is set, and
  ``stream`` follows ``--streaming`` (default false; streaming is opt-in,
  unlike vllm bench, which always streams).
- No sampling parameters are injected by the client.
- At v0.12.0, ``--request-count`` unset on an unbounded run means exactly 10
  requests whatever the concurrency (``prof.setdefault("requests", 10)`` in
  ``_validate_profiling``); the ``max(10, concurrency * 2)`` in the flag's
  help string is not what the code does. v0.14.0 changes concurrency phases to
  ``max(10, 2 * concurrency)`` while rate runs still send 10. The default load
  shape is a concurrency phase at concurrency 1.
- A comma-separated value on a magic-list field (``--concurrency 8,16``,
  ``--request-count 100,500``, ``--request-rate 10,20``, the ISL and OSL
  means and stddevs, and the rest of ``MAGIC_LIST_FIELDS``) is a parameter
  sweep, one run per value, and refuses; a trailing comma collapses to the
  single value, as ``parse_int_or_int_list`` does.
- ``--api-key`` is never written into the emitted config, which is meant to
  be checked in; it is recorded as an assumption to set ``server.api_key``
  on the run host. A missing key fails on the first request and cannot
  change the offered workload. A ``--header`` whose name carries a credential
  (``CREDENTIAL_HEADER_FRAGMENTS`` in ``inference_perf/config/redaction.py``,
  the rule the config renderer applies to ``api.headers``) is dropped the
  same way, with an assumption to set ``api.headers`` on the run host, and
  its value is scrubbed from the recorded argv.
- ``--header`` takes what ``_parse_str_as_tuple_list`` takes: a value that
  starts with ``{`` is a JSON object, anything else is a comma-separated list
  of ``key:value`` items split at the first colon with both sides stripped.
  Its ``coerce_value`` turns a ``key:value`` value such as ``3``, ``true`` or
  ``null`` into a non-string, which the ``headers`` map on AIPerf's endpoint
  config (string values only) then rejects, so such a value is a usage error
  here. A name that is not an HTTP token (a JSON object with a leading space,
  say, whose name would come out as ``{"X-C"``) refuses.
- Twelve fields at v0.12.0 and fourteen at v0.14.0 are ``consume_multiple``
  flags (``--url``, ``--server-profiler-url``, ``--extra-inputs``,
  ``--header``, ``--mooncake-trace-to-hf-mapping``, ``--dataset-filter``,
  ``--stream``, ``--otel-resource-attributes``, ``--mlflow-tag``,
  ``--mlflow-artifact-glob``, ``--wandb-tag``, ``--server-metrics``,
  ``--server-metrics-formats``, ``--gpu-telemetry``): each keeps taking value
  tokens, negative numbers included, until the next flag, so
  ``--header X-A:a X-B:b`` is two headers. The ``=`` spelling keeps consuming
  after its inline value, and an occurrence with no value tokens leaves the
  field at its default (verified against cyclopts 4.25.3, the current
  resolution of the pin's ``cyclopts>=4,<5``. The 4.23.2 that v0.14.0's
  ``uv.lock`` pins has the same consume loop).
- ``--num-dataset-entries`` (default 100) is a pool of unique entries reused
  across requests, a false friend of vllm's ``--num-prompts``. An explicit
  ``--request-count`` sizes the pool to itself when the entry count is not
  set (``_resolve_entries`` in ``_converter_dataset.py``), so the pool only
  falls short of the converted request count when it is set smaller on
  purpose, when a ``--benchmark-duration`` run derives a count past the
  default, or at v0.14.0 when an unbounded concurrency run exceeds 50 slots.
- The default endpoint is ``chat``. It sends each synthetic prompt as one
  user message whose content is the bare prompt text
  (``_render_turn_content`` in ``endpoints/base_endpoint.py``), which is what
  the emitted ``data.type: random`` sends on ``api.type: chat``, so chat
  converts. ``messages`` refuses: ``RandomDataGenerator`` serves only the
  completions and chat paths and refuses any other API type at load.
- Media input flags refuse: the emitted random generator sends only text and
  does not read ``data.multimodal``. The multimodal generator requires the
  synthetic data type and the chat path.
- ``--apply-chat-template`` compensates synthetic lengths for template
  overhead in ``dataset/composer/base.py`` but leaves the completions wire
  prompt bare. It refuses because ``data.use_chat_template`` wraps the wire
  prompt instead of reproducing that length compensation, and cannot be
  combined with ``api.type: chat``, where the server applies the template.
- ``--isl`` is content tokens on the wire and a BOS-prepending server reads
  one more; inference-perf counts the BOS inside the input length, so the
  converted prompts run one token shorter on such servers. v0.14.0 changes
  this. On the chat path the content is the user message, and the server's
  chat template adds its tokens on top of ``--isl`` in both tools.

What v0.14.0 changes (``AiperfProfileFacts`` carries each difference):

- ``_default_stop_condition`` sizes unbounded concurrency runs to
  ``max(10, 2 * concurrency)`` requests (rate runs still default to 10).
- ``_get_turn_sequence_lengths`` subtracts the tokenizer's
  ``num_special_tokens_to_add()`` from the ``--isl`` mean, so on completions
  ``--isl`` is the length the server sees, which is how
  ``data.input_distribution`` counts. The emitted distribution is the same at
  both tags. Each tag records its own reading, and only v0.12.0 runs one token
  shorter on a completions server that prepends a BOS. On chat the template's
  tokens come on top of ``--isl`` at both tags.
- A single-text turn becomes a parts list instead of the bare string when
  ``AIPERF_ENDPOINT_FORCE_CONTENT_PARTS`` is set (default false). The argv
  does not show it, and the chat conversion assumes the default.
- ``build_headers`` also sends ``X-Session-Affinity`` with the correlation id
  on every request (``AIPERF_HTTP_X_SESSION_AFFINITY_FROM_CORRELATION_ID``
  defaults to true) and replaces a ``--header`` of that name.
- ``audio_transcription`` joins the endpoint registry, and ``sagemaker`` joins
  the transport registry alongside ``http`` (refusing ``--transport sagemaker``
  and unknown transports).
- Streaming completions and chat send ``stream_options.include_usage`` on every
  streaming run (matching inference-perf's clients), whereas v0.12.0 sent it
  only under ``--use-server-token-count``.
- ``--export-outputs-json`` gains ``--no-export-outputs-json`` (dropped in
  ``OUTPUT`` at v0.14.0; stays a usage error at v0.12.0).
- New flags: ``--per-chunk-usage``, ``--allow-empty-content``,
  ``--cache-bust-media-uuids``, ``--random-range-ratio``, ``--system-prompt``,
  ``--system-prompt-file``, ``--warmup-requests-per-lane``, AWS SigV4 flags
  (``--auth-type``, ``--aws-region``, ``--aws-profile``, ``--aws-service``),
  AWS SageMaker flags (``--sagemaker-*``), and HuggingFace Mooncake/Weka trace
  flags (``--hf-mooncake-dataset``, ``--hf-mooncake-split``,
  ``--mooncake-trace-to-hf-mapping``, ``--weka-nested-timestamp-basis``)
  refuse. ``--reset-kv-cache`` and ``--server-profiler`` (including
  ``--server-profiler-url`` and ``--server-profiler-start-body``) act on the
  server outside the request stream and drop with a note.
  ``--random-corpus-style`` and ``--end-conversation-on-truncation`` (with
  ``--no-end-conversation-on-truncation``) are inert for convertible runs and
  drop.

Whole subsystems inference-perf does not have (multi-run sweeps and searches,
accuracy evaluation, trace and file datasets, rankings endpoints, agentic
synthesis) refuse with one named reason each; flags whose subsystem is not
active in the given argv are inert in AIPerf too and are dropped with an
annotation instead, since an inert flag cannot change the offered workload.
"""

import json
import math
import re
from typing import Callable, Dict, FrozenSet, List, NamedTuple, Optional, Set, Tuple, Union

from pydantic import ValidationError

from inference_perf.config import (
    APIConfig,
    APIType,
    Config,
    CustomTokenizerConfig,
    DataConfig,
    DataGenType,
    Distribution,
    GoodputConfig,
    LoadConfig,
    LoadType,
    MetricsClientConfig,
    MetricsClientType,
    ModelServerClientConfig,
    PrometheusClientConfig,
    ReportConfig,
    RequestLifecycleMetricsReportConfig,
    StandardLoadStage,
    ConcurrentLoadStage,
    StorageConfig,
    StorageConfigBase,
)
from inference_perf.config.redaction import CREDENTIAL_HEADER_FRAGMENTS
from inference_perf.tools.convert.model import (
    REDACTED,
    Conversion,
    PeerUsageError,
    fixed_dist,
    is_value_token,
    normal_dist,
    rewrite_values,
)
from inference_perf.tools.convert.versions import (
    AIPERF_PROFILE_VERSIONS,
    AiperfProfileFacts,
    resolve_aiperf_profile,
    unverified_version_reason,
)

TOOL_NAME = "aiperf profile"

ParsedValue = Union[bool, str, List[str]]


class _F(NamedTuple):
    field: str
    aliases: Tuple[str, ...]
    # "flag", "value", "list" (comma-separated items) or "entries" (one item
    # per occurrence, kept whole for a parser of its own).
    kind: str
    group: str
    # ``consume_multiple=True`` in cli_config.py: the flag keeps taking value
    # tokens until the next flag, so ``--header X-A:a X-B:b`` is two entries.
    multi: bool = False
    # The ``negative=`` spelling cli_config.py declares for this field, when
    # it declares one. ``CLIParameter`` defaults ``negative=False``, so no
    # other flag has a negation.
    negative: Optional[str] = None


# The verified surface: field name, CLI aliases, arity kind, and the
# CLIParameter group, in v0.14.0 cli_config.py order. v0.12.0 is the same
# table minus the fields AiperfProfileFacts.added_fields names for v0.14.0
# and minus the negations added_negations names.
# Edits here mean the pin moved and every affected table row was re-verified.
_FIELDS: Tuple[_F, ...] = (
    _F(
        "model_names",
        (
            "--model-names",
            "--model",
            "-m",
        ),
        "list",
        "ENDPOINT",
    ),
    _F("model_selection_strategy", ("--model-selection-strategy",), "value", "ENDPOINT"),
    _F(
        "custom_endpoint",
        (
            "--custom-endpoint",
            "--endpoint",
        ),
        "value",
        "ENDPOINT",
    ),
    _F("endpoint_type", ("--endpoint-type",), "value", "ENDPOINT"),
    _F("streaming", ("--streaming",), "flag", "ENDPOINT"),
    _F("allow_empty_content", ("--allow-empty-content",), "flag", "ENDPOINT"),
    _F(
        "urls",
        (
            "--url",
            "-u",
        ),
        "list",
        "ENDPOINT",
        multi=True,
    ),
    _F("url_selection_strategy", ("--url-strategy",), "value", "ENDPOINT"),
    _F("timeout_seconds", ("--request-timeout-seconds",), "value", "ENDPOINT"),
    _F("wait_for_model_timeout", ("--wait-for-model-timeout",), "value", "ENDPOINT"),
    _F("wait_for_model_mode", ("--wait-for-model-mode",), "value", "ENDPOINT"),
    _F("wait_for_model_interval", ("--wait-for-model-interval",), "value", "ENDPOINT"),
    _F("reset_kv_cache", ("--reset-kv-cache",), "flag", "ENDPOINT"),
    _F("reset_kv_cache_timeout_seconds", ("--reset-kv-cache-timeout-seconds",), "value", "ENDPOINT"),
    _F("reset_kv_cache_path", ("--reset-kv-cache-path",), "value", "ENDPOINT"),
    _F("server_profiler", ("--server-profiler",), "flag", "ENDPOINT"),
    _F("server_profiler_urls", ("--server-profiler-url",), "list", "ENDPOINT", multi=True),
    _F("server_profiler_start_body", ("--server-profiler-start-body",), "value", "ENDPOINT"),
    _F("server_profiler_timeout_seconds", ("--server-profiler-timeout-seconds",), "value", "ENDPOINT"),
    _F("server_profiler_start_path", ("--server-profiler-start-path",), "value", "ENDPOINT"),
    _F("server_profiler_stop_path", ("--server-profiler-stop-path",), "value", "ENDPOINT"),
    _F("api_key", ("--api-key",), "value", "ENDPOINT"),
    _F(
        "transport",
        (
            "--transport",
            "--transport-type",
        ),
        "value",
        "ENDPOINT",
    ),
    _F("aws_region", ("--aws-region",), "value", "ENDPOINT"),
    _F("aws_profile", ("--aws-profile",), "value", "ENDPOINT"),
    _F("auth_type", ("--auth-type",), "value", "ENDPOINT"),
    _F("aws_service", ("--aws-service",), "value", "ENDPOINT"),
    _F("sagemaker_endpoint_name", ("--sagemaker-endpoint-name",), "value", "ENDPOINT"),
    _F("sagemaker_target_model", ("--sagemaker-target-model",), "value", "ENDPOINT"),
    _F("sagemaker_inference_component_name", ("--sagemaker-inference-component-name",), "value", "ENDPOINT"),
    _F("sagemaker_target_variant", ("--sagemaker-target-variant",), "value", "ENDPOINT"),
    _F("use_legacy_max_tokens", ("--use-legacy-max-tokens",), "flag", "ENDPOINT"),
    _F("use_server_token_count", ("--use-server-token-count",), "flag", "ENDPOINT"),
    _F("per_chunk_usage", ("--per-chunk-usage",), "flag", "ENDPOINT"),
    _F("connection_reuse_strategy", ("--connection-reuse-strategy",), "value", "ENDPOINT"),
    _F("download_video_content", ("--download-video-content",), "flag", "ENDPOINT"),
    _F("request_content_type", ("--request-content-type",), "value", "ENDPOINT"),
    _F("session_header", ("--session-header",), "value", "ENDPOINT"),
    _F("uuid_and_strip", ("--uuid-and-strip",), "flag", "ENDPOINT"),
    _F("tokenizer_name", ("--tokenizer",), "value", "TOKENIZER"),
    _F("tokenizer_revision", ("--tokenizer-revision",), "value", "TOKENIZER"),
    _F("trust_remote_code", ("--tokenizer-trust-remote-code",), "flag", "TOKENIZER"),
    _F("apply_chat_template", ("--apply-chat-template",), "flag", "TOKENIZER"),
    _F("extra_inputs", ("--extra-inputs",), "list", "INPUT", multi=True),
    _F(
        "headers",
        (
            "--header",
            "-H",
        ),
        "entries",
        "INPUT",
        multi=True,
    ),
    _F("input_file", ("--input-file",), "value", "INPUT"),
    _F("public_dataset", ("--public-dataset",), "value", "INPUT"),
    _F("hf_dataset_subset", ("--hf-subset",), "value", "INPUT"),
    _F("hf_mooncake_dataset", ("--hf-mooncake-dataset",), "value", "INPUT"),
    _F("hf_mooncake_split", ("--hf-mooncake-split",), "value", "INPUT"),
    _F("mooncake_trace_to_hf_mapping", ("--mooncake-trace-to-hf-mapping",), "list", "INPUT", multi=True),
    _F("hf_weka_dataset", ("--hf-weka-dataset",), "value", "INPUT"),
    _F("weka_nested_timestamp_basis", ("--weka-nested-timestamp-basis",), "value", "INPUT"),
    _F("dataset_filters", ("--dataset-filter",), "list", "INPUT", multi=True),
    _F("custom_dataset_type", ("--custom-dataset-type",), "value", "INPUT"),
    _F("ignore_trace_delays", ("--ignore-trace-delays",), "flag", "INPUT"),
    _F("use_think_time_only", ("--use-think-time-only",), "flag", "INPUT"),
    _F("max_context_length", ("--max-context-length",), "value", "INPUT"),
    _F("dataset_sampling_strategy", ("--dataset-sampling-strategy",), "value", "INPUT"),
    _F("allow_dataset_wrap", ("--allow-dataset-wrap",), "flag", "INPUT", negative="--no-allow-dataset-wrap"),
    _F("random_seed", ("--random-seed",), "value", "INPUT"),
    _F("trace_session_sample_ratio", ("--trace-session-sample-ratio",), "value", "INPUT"),
    _F(
        "config_file",
        (
            "--config",
            "-f",
        ),
        "value",
        "INPUT",
    ),
    _F("fixed_schedule", ("--fixed-schedule",), "flag", "FIXED_SCHEDULE"),
    _F("disable_auto_fixed_schedule", ("--no-fixed-schedule",), "flag", "FIXED_SCHEDULE"),
    _F("fixed_schedule_auto_offset", ("--fixed-schedule-auto-offset",), "flag", "FIXED_SCHEDULE"),
    _F("fixed_schedule_start_offset", ("--fixed-schedule-start-offset",), "value", "FIXED_SCHEDULE"),
    _F("fixed_schedule_end_offset", ("--fixed-schedule-end-offset",), "value", "FIXED_SCHEDULE"),
    _F("goodput", ("--goodput",), "list", "GOODPUT"),
    _F(
        "conversation_num",
        (
            "--conversation-num",
            "--num-conversations",
            "--num-sessions",
        ),
        "value",
        "CONVERSATION_INPUT",
    ),
    _F(
        "conversation_num_dataset_entries",
        (
            "--num-dataset-entries",
            "--num-prompts",
        ),
        "value",
        "CONVERSATION_INPUT",
    ),
    _F(
        "conversation_turn_mean",
        (
            "--conversation-turn-mean",
            "--session-turns-mean",
        ),
        "value",
        "CONVERSATION_INPUT",
    ),
    _F(
        "conversation_turn_stddev",
        (
            "--conversation-turn-stddev",
            "--session-turns-stddev",
        ),
        "value",
        "CONVERSATION_INPUT",
    ),
    _F(
        "conversation_turn_delay_mean",
        (
            "--conversation-turn-delay-mean",
            "--session-turn-delay-mean",
        ),
        "value",
        "CONVERSATION_INPUT",
    ),
    _F(
        "conversation_turn_delay_stddev",
        (
            "--conversation-turn-delay-stddev",
            "--session-turn-delay-stddev",
        ),
        "value",
        "CONVERSATION_INPUT",
    ),
    _F(
        "conversation_turn_delay_ratio",
        (
            "--conversation-turn-delay-ratio",
            "--session-delay-ratio",
        ),
        "value",
        "CONVERSATION_INPUT",
    ),
    _F("inter_turn_delay_cap_seconds", ("--inter-turn-delay-cap-seconds",), "value", "CONVERSATION_INPUT"),
    _F(
        "end_conversation_on_truncation",
        ("--end-conversation-on-truncation",),
        "flag",
        "CONVERSATION_INPUT",
        negative="--no-end-conversation-on-truncation",
    ),
    _F("max_idle_gap_cap_seconds", ("--max-idle-gap-cap-seconds",), "value", "CONVERSATION_INPUT"),
    _F("replay_speedup", ("--replay-speedup",), "value", "CONVERSATION_INPUT"),
    _F("open_loop_replay", ("--open-loop-replay",), "flag", "CONVERSATION_INPUT", negative="--no-open-loop-replay"),
    _F("open_loop_strict", ("--open-loop-strict",), "flag", "CONVERSATION_INPUT"),
    _F("omit_kv_hints", ("--omit-kv-hints",), "flag", "CONVERSATION_INPUT"),
    _F("force_min_tokens", ("--force-min-tokens",), "flag", "CONVERSATION_INPUT", negative="--no-force-min-tokens"),
    _F(
        "prompt_batch_size",
        (
            "--prompt-batch-size",
            "--batch-size-text",
            "--batch-size",
            "-b",
        ),
        "value",
        "PROMPT",
    ),
    _F("prompt_corpus", ("--prompt-corpus",), "value", "PROMPT"),
    _F("cache_bust", ("--cache-bust",), "value", "CACHE_BUST"),
    _F("cache_bust_media_uuids", ("--cache-bust-media-uuids",), "flag", "CACHE_BUST"),
    _F("system_prompt", ("--system-prompt",), "value", "PREFIX_PROMPT"),
    _F("system_prompt_file", ("--system-prompt-file",), "value", "PREFIX_PROMPT"),
    _F(
        "prompt_prefix_pool_size",
        (
            "--prompt-prefix-pool-size",
            "--prefix-prompt-pool-size",
            "--num-prefix-prompts",
        ),
        "value",
        "PREFIX_PROMPT",
    ),
    _F(
        "prompt_prefix_length",
        (
            "--prompt-prefix-length",
            "--prefix-prompt-length",
        ),
        "value",
        "PREFIX_PROMPT",
    ),
    _F("prompt_prefix_shared_system_length", ("--shared-system-prompt-length",), "value", "PREFIX_PROMPT"),
    _F("prompt_prefix_user_context_length", ("--user-context-prompt-length",), "value", "PREFIX_PROMPT"),
    _F(
        "prompt_input_tokens_mean",
        (
            "--prompt-input-tokens-mean",
            "--synthetic-input-tokens-mean",
            "--isl",
        ),
        "value",
        "ISL",
    ),
    _F(
        "prompt_input_tokens_stddev",
        (
            "--prompt-input-tokens-stddev",
            "--synthetic-input-tokens-stddev",
            "--isl-stddev",
        ),
        "value",
        "ISL",
    ),
    _F(
        "prompt_input_tokens_block_size",
        (
            "--prompt-input-tokens-block-size",
            "--synthetic-input-tokens-block-size",
            "--isl-block-size",
        ),
        "value",
        "ISL",
    ),
    _F(
        "prompt_sequence_distribution",
        (
            "--seq-dist",
            "--sequence-distribution",
        ),
        "value",
        "ISL",
    ),
    _F("prompt_random_range_ratio", ("--random-range-ratio",), "value", "ISL"),
    _F("prompt_random_corpus_style", ("--random-corpus-style",), "value", "ISL"),
    _F(
        "prompt_output_tokens_mean",
        (
            "--prompt-output-tokens-mean",
            "--output-tokens-mean",
            "--osl",
        ),
        "value",
        "OSL",
    ),
    _F(
        "prompt_output_tokens_stddev",
        (
            "--prompt-output-tokens-stddev",
            "--output-tokens-stddev",
            "--osl-stddev",
        ),
        "value",
        "OSL",
    ),
    _F(
        "audio_batch_size",
        (
            "--audio-batch-size",
            "--batch-size-audio",
        ),
        "value",
        "AUDIO_INPUT",
    ),
    _F("audio_length_mean", ("--audio-length-mean",), "value", "AUDIO_INPUT"),
    _F("audio_length_stddev", ("--audio-length-stddev",), "value", "AUDIO_INPUT"),
    _F("audio_format", ("--audio-format",), "value", "AUDIO_INPUT"),
    _F("audio_depths", ("--audio-depths",), "list", "AUDIO_INPUT"),
    _F("audio_sample_rates", ("--audio-sample-rates",), "list", "AUDIO_INPUT"),
    _F("audio_num_channels", ("--audio-num-channels",), "value", "AUDIO_INPUT"),
    _F("image_width_mean", ("--image-width-mean",), "value", "IMAGE_INPUT"),
    _F("image_width_stddev", ("--image-width-stddev",), "value", "IMAGE_INPUT"),
    _F("image_height_mean", ("--image-height-mean",), "value", "IMAGE_INPUT"),
    _F("image_height_stddev", ("--image-height-stddev",), "value", "IMAGE_INPUT"),
    _F(
        "image_batch_size",
        (
            "--image-batch-size",
            "--batch-size-image",
        ),
        "value",
        "IMAGE_INPUT",
    ),
    _F("image_format", ("--image-format",), "value", "IMAGE_INPUT"),
    _F("image_source", ("--image-source",), "value", "IMAGE_INPUT"),
    _F("image_source_sampling", ("--image-source-sampling",), "value", "IMAGE_INPUT"),
    _F(
        "video_batch_size",
        (
            "--video-batch-size",
            "--batch-size-video",
        ),
        "value",
        "VIDEO_INPUT",
    ),
    _F("video_duration", ("--video-duration",), "value", "VIDEO_INPUT"),
    _F("video_fps", ("--video-fps",), "value", "VIDEO_INPUT"),
    _F("video_width", ("--video-width",), "value", "VIDEO_INPUT"),
    _F("video_height", ("--video-height",), "value", "VIDEO_INPUT"),
    _F("video_synth_type", ("--video-synth-type",), "value", "VIDEO_INPUT"),
    _F("video_format", ("--video-format",), "value", "VIDEO_INPUT"),
    _F("video_codec", ("--video-codec",), "value", "VIDEO_INPUT"),
    _F("video_audio_sample_rate", ("--video-audio-sample-rate",), "value", "VIDEO_INPUT"),
    _F("video_audio_channels", ("--video-audio-num-channels",), "value", "VIDEO_INPUT"),
    _F("video_audio_codec", ("--video-audio-codec",), "value", "VIDEO_INPUT"),
    _F("video_audio_depth", ("--video-audio-depth",), "value", "VIDEO_INPUT"),
    _F("rankings_passages_mean", ("--rankings-passages-mean",), "value", "RANKINGS"),
    _F("rankings_passages_stddev", ("--rankings-passages-stddev",), "value", "RANKINGS"),
    _F("rankings_passages_prompt_token_mean", ("--rankings-passages-prompt-token-mean",), "value", "RANKINGS"),
    _F("rankings_passages_prompt_token_stddev", ("--rankings-passages-prompt-token-stddev",), "value", "RANKINGS"),
    _F("rankings_query_prompt_token_mean", ("--rankings-query-prompt-token-mean",), "value", "RANKINGS"),
    _F("rankings_query_prompt_token_stddev", ("--rankings-query-prompt-token-stddev",), "value", "RANKINGS"),
    _F("synthesis_speedup_ratio", ("--synthesis-speedup-ratio",), "value", "SYNTHESIS"),
    _F("synthesis_prefix_len_multiplier", ("--synthesis-prefix-len-multiplier",), "value", "SYNTHESIS"),
    _F("synthesis_prefix_root_multiplier", ("--synthesis-prefix-root-multiplier",), "value", "SYNTHESIS"),
    _F("synthesis_prompt_len_multiplier", ("--synthesis-prompt-len-multiplier",), "value", "SYNTHESIS"),
    _F("synthesis_output_len_multiplier", ("--synthesis-output-len-multiplier",), "value", "SYNTHESIS"),
    _F("synthesis_max_isl", ("--synthesis-max-isl",), "value", "SYNTHESIS"),
    _F("synthesis_max_osl", ("--synthesis-max-osl",), "value", "SYNTHESIS"),
    _F("benchmark_duration", ("--benchmark-duration",), "value", "LOAD_GENERATOR"),
    _F("benchmark_grace_period", ("--benchmark-grace-period",), "value", "LOAD_GENERATOR"),
    _F("concurrency", ("--concurrency",), "value", "LOAD_GENERATOR"),
    _F("prefill_concurrency", ("--prefill-concurrency",), "value", "LOAD_GENERATOR"),
    _F("request_rate", ("--request-rate",), "value", "LOAD_GENERATOR"),
    _F(
        "arrival_pattern",
        (
            "--arrival-pattern",
            "--request-rate-mode",
        ),
        "value",
        "LOAD_GENERATOR",
    ),
    _F(
        "arrival_smoothness",
        (
            "--arrival-smoothness",
            "--vllm-burstiness",
        ),
        "value",
        "LOAD_GENERATOR",
    ),
    _F(
        "request_count",
        (
            "--request-count",
            "--num-requests",
        ),
        "value",
        "LOAD_GENERATOR",
    ),
    _F("concurrency_ramp_duration", ("--concurrency-ramp-duration",), "value", "LOAD_GENERATOR"),
    _F("prefill_concurrency_ramp_duration", ("--prefill-concurrency-ramp-duration",), "value", "LOAD_GENERATOR"),
    _F("request_rate_ramp_duration", ("--request-rate-ramp-duration",), "value", "LOAD_GENERATOR"),
    _F("request_rate_series", ("--request-rate-series",), "value", "LOAD_GENERATOR"),
    _F("failed_request_threshold", ("--failed-request-threshold",), "value", "LOAD_GENERATOR"),
    _F("trajectory_start_min_ratio", ("--trajectory-start-min-ratio",), "value", "LOAD_GENERATOR"),
    _F("trajectory_start_max_ratio", ("--trajectory-start-max-ratio",), "value", "LOAD_GENERATOR"),
    _F("burst_phase_starts", ("--burst-phase-starts",), "flag", "LOAD_GENERATOR"),
    _F("trace_idle_gap_cap_seconds", ("--trace-idle-gap-cap-seconds",), "value", "LOAD_GENERATOR"),
    _F("system_idle_gap_cap_seconds", ("--system-idle-gap-cap-seconds",), "value", "LOAD_GENERATOR"),
    _F("scenario", ("--scenario",), "value", "SCENARIO"),
    _F("unsafe_override", ("--unsafe-override",), "flag", "SCENARIO"),
    _F(
        "warmup_request_count",
        (
            "--warmup-request-count",
            "--num-warmup-requests",
        ),
        "value",
        "WARMUP",
    ),
    _F("warmup_duration", ("--warmup-duration",), "value", "WARMUP"),
    _F("agentic_cache_warmup_duration", ("--agentic-cache-warmup-duration",), "value", "WARMUP"),
    _F("warmup_requests_per_lane", ("--warmup-requests-per-lane",), "value", "WARMUP"),
    _F("agentic_warmup_grace_period", ("--agentic-warmup-grace-period",), "value", "WARMUP"),
    _F("warmup_num_sessions", ("--num-warmup-sessions",), "value", "WARMUP"),
    _F("warmup_concurrency", ("--warmup-concurrency",), "value", "WARMUP"),
    _F("warmup_prefill_concurrency", ("--warmup-prefill-concurrency",), "value", "WARMUP"),
    _F("warmup_request_rate", ("--warmup-request-rate",), "value", "WARMUP"),
    _F("warmup_arrival_pattern", ("--warmup-arrival-pattern",), "value", "WARMUP"),
    _F("warmup_grace_period", ("--warmup-grace-period",), "value", "WARMUP"),
    _F("warmup_concurrency_ramp_duration", ("--warmup-concurrency-ramp-duration",), "value", "WARMUP"),
    _F("warmup_prefill_concurrency_ramp_duration", ("--warmup-prefill-concurrency-ramp-duration",), "value", "WARMUP"),
    _F("warmup_request_rate_ramp_duration", ("--warmup-request-rate-ramp-duration",), "value", "WARMUP"),
    _F("user_centric_rate", ("--user-centric-rate",), "value", "USER_CENTRIC"),
    _F("num_users", ("--num-users",), "value", "USER_CENTRIC"),
    _F("request_cancellation_rate", ("--request-cancellation-rate",), "value", "REQUEST_CANCELLATION"),
    _F("request_cancellation_delay", ("--request-cancellation-delay",), "value", "REQUEST_CANCELLATION"),
    _F(
        "artifact_directory",
        (
            "--output-artifact-dir",
            "--artifact-dir",
        ),
        "value",
        "OUTPUT",
    ),
    _F(
        "profile_export_prefix",
        (
            "--profile-export-prefix",
            "--profile-export-file",
        ),
        "value",
        "OUTPUT",
    ),
    _F(
        "export_level",
        (
            "--export-level",
            "--profile-export-level",
        ),
        "value",
        "OUTPUT",
    ),
    _F("slice_duration", ("--slice-duration",), "value", "OUTPUT"),
    _F("auto_plot", ("--auto-plot",), "flag", "OUTPUT", negative="--no-auto-plot"),
    _F("plot_required", ("--plot-required",), "flag", "OUTPUT"),
    _F("export_outputs_json", ("--export-outputs-json",), "flag", "OUTPUT", negative="--no-export-outputs-json"),
    _F("otel_url", ("--otel-url",), "value", "OUTPUT"),
    _F("stream", ("--stream",), "list", "OUTPUT", multi=True),
    _F("otel_resource_attributes", ("--otel-resource-attributes",), "list", "OUTPUT", multi=True),
    _F("gen_ai_provider", ("--gen-ai-provider",), "value", "OUTPUT"),
    _F("mlflow_tracking_uri", ("--mlflow-tracking-uri",), "value", "OUTPUT"),
    _F("mlflow_experiment", ("--mlflow-experiment",), "value", "OUTPUT"),
    _F("mlflow_run_name", ("--mlflow-run-name",), "value", "OUTPUT"),
    _F("mlflow_tags", ("--mlflow-tag",), "list", "OUTPUT", multi=True),
    _F("mlflow_parent_run_id", ("--mlflow-parent-run-id",), "value", "OUTPUT"),
    _F("mlflow_artifact_globs", ("--mlflow-artifact-glob",), "list", "OUTPUT", multi=True),
    _F("wandb_project", ("--wandb-project",), "value", "OUTPUT"),
    _F("wandb_entity", ("--wandb-entity",), "value", "OUTPUT"),
    _F("wandb_run_name", ("--wandb-run-name",), "value", "OUTPUT"),
    _F("wandb_tags", ("--wandb-tag",), "list", "OUTPUT", multi=True),
    _F("export_http_trace", ("--export-http-trace",), "flag", "HTTP_TRACE"),
    _F("show_trace_timing", ("--show-trace-timing",), "flag", "HTTP_TRACE"),
    _F("server_metrics", ("--server-metrics",), "list", "SERVER_METRICS", multi=True),
    _F("no_server_metrics", ("--no-server-metrics",), "flag", "SERVER_METRICS"),
    _F("server_metrics_formats", ("--server-metrics-formats",), "list", "SERVER_METRICS", multi=True),
    _F("network_latency_automatic", ("--network-latency-automatic",), "flag", "NETWORK_LATENCY"),
    _F("network_latency_mean", ("--network-latency-mean",), "value", "NETWORK_LATENCY"),
    _F("network_latency_ping_interval", ("--network-latency-ping-interval",), "value", "NETWORK_LATENCY"),
    _F("gpu_telemetry", ("--gpu-telemetry",), "list", "GPU_TELEMETRY", multi=True),
    _F("no_gpu_telemetry", ("--no-gpu-telemetry",), "flag", "GPU_TELEMETRY"),
    _F(
        "ui_type",
        (
            "--ui-type",
            "--ui",
        ),
        "value",
        "UI",
    ),
    _F("num_profile_runs", ("--num-profile-runs",), "value", "MULTI_RUN"),
    _F("profile_run_cooldown_seconds", ("--profile-run-cooldown-seconds",), "value", "MULTI_RUN"),
    _F("confidence_level", ("--confidence-level",), "value", "MULTI_RUN"),
    _F(
        "profile_run_disable_warmup_after_first",
        ("--profile-run-disable-warmup-after-first",),
        "flag",
        "MULTI_RUN",
        negative="--no-profile-run-disable-warmup-after-first",
    ),
    _F("set_consistent_seed", ("--set-consistent-seed",), "flag", "MULTI_RUN", negative="--no-set-consistent-seed"),
    _F("vary_seed_per_trial", ("--vary-seed-per-trial",), "flag", "MULTI_RUN", negative="--no-vary-seed-per-trial"),
    _F("convergence_metric", ("--convergence-metric",), "value", "MULTI_RUN"),
    _F("convergence_stat", ("--convergence-stat",), "value", "MULTI_RUN"),
    _F("convergence_threshold", ("--convergence-threshold",), "value", "MULTI_RUN"),
    _F("convergence_mode", ("--convergence-mode",), "value", "MULTI_RUN"),
    _F("parameter_sweep_cooldown_seconds", ("--parameter-sweep-cooldown-seconds",), "value", "MULTI_RUN"),
    _F(
        "parameter_sweep_same_seed",
        ("--parameter-sweep-same-seed",),
        "flag",
        "MULTI_RUN",
        negative="--no-parameter-sweep-same-seed",
    ),
    _F("parameter_sweep_mode", ("--parameter-sweep-mode",), "value", "MULTI_RUN"),
    _F("sweep_type", ("--sweep-type",), "value", "MULTI_RUN"),
    _F("no_sweep_table", ("--no-sweep-table",), "flag", "MULTI_RUN"),
    _F("search_space", ("--search-space",), "list", "MULTI_RUN"),
    _F("search_metric", ("--search-metric",), "value", "MULTI_RUN"),
    _F("search_stat", ("--search-stat",), "value", "MULTI_RUN"),
    _F("search_direction", ("--search-direction",), "value", "MULTI_RUN"),
    _F("search_max_iterations", ("--search-max-iterations",), "value", "MULTI_RUN"),
    _F("search_initial_points", ("--search-initial-points",), "value", "MULTI_RUN"),
    _F("search_random_seed", ("--search-random-seed",), "value", "MULTI_RUN"),
    _F("search_planner", ("--search-planner",), "value", "MULTI_RUN"),
    _F("optuna_sampler", ("--optuna-sampler",), "value", "MULTI_RUN"),
    _F("optuna_acquisition", ("--optuna-acquisition",), "value", "MULTI_RUN"),
    _F("optuna_terminator", ("--optuna-terminator",), "value", "MULTI_RUN"),
    _F("search_percentile_pooling", ("--search-percentile-pooling",), "value", "MULTI_RUN"),
    _F("bo_constraint_mode", ("--bo-constraint-mode",), "value", "MULTI_RUN"),
    _F(
        "sweep_variants",
        (
            "--variant",
            "--sweep-variant",
        ),
        "list",
        "MULTI_RUN",
    ),
    _F("search_sla", ("--search-sla",), "list", "MULTI_RUN"),
    _F("search_sla_tier", ("--search-sla-tier",), "list", "MULTI_RUN"),
    _F("search_recipe", ("--search-recipe",), "value", "MULTI_RUN"),
    _F("ttft_sla_ms", ("--ttft-sla-ms",), "value", "MULTI_RUN"),
    _F("isl_osl_pairs", ("--isl-osl-pairs",), "value", "MULTI_RUN"),
    _F("itl_sla_ms", ("--itl-sla-ms",), "value", "MULTI_RUN"),
    _F("tpot_sla_ms", ("--tpot-sla-ms",), "value", "MULTI_RUN"),
    _F("e2e_sla_ms", ("--e2e-sla-ms",), "value", "MULTI_RUN"),
    _F("error_rate_sla", ("--error-rate-sla",), "value", "MULTI_RUN"),
    _F("slo_attainment_fraction", ("--slo-attainment-fraction",), "value", "MULTI_RUN"),
    _F("search_style", ("--search-style",), "value", "MULTI_RUN"),
    _F("degradation_threshold", ("--degradation-threshold",), "value", "MULTI_RUN"),
    _F("degradation_metric_tag", ("--degradation-metric-tag",), "value", "MULTI_RUN"),
    _F("degradation_stat", ("--degradation-stat",), "value", "MULTI_RUN"),
    _F("isl_min", ("--isl-min",), "value", "MULTI_RUN"),
    _F("isl_max", ("--isl-max",), "value", "MULTI_RUN"),
    _F("isl_steps", ("--isl-steps",), "value", "MULTI_RUN"),
    _F("concurrency_min", ("--concurrency-min",), "value", "MULTI_RUN"),
    _F("concurrency_max", ("--concurrency-max",), "value", "MULTI_RUN"),
    _F("concurrency_steps", ("--concurrency-steps",), "value", "MULTI_RUN"),
    _F("osl_min", ("--osl-min",), "value", "MULTI_RUN"),
    _F("osl_max", ("--osl-max",), "value", "MULTI_RUN"),
    _F("osl_steps", ("--osl-steps",), "value", "MULTI_RUN"),
    _F("accuracy_benchmark", ("--accuracy-benchmark",), "value", "ACCURACY"),
    _F("accuracy_tasks", ("--accuracy-tasks",), "list", "ACCURACY"),
    _F("accuracy_n_shots", ("--accuracy-n-shots",), "value", "ACCURACY"),
    _F("accuracy_enable_cot", ("--accuracy-enable-cot",), "flag", "ACCURACY", negative="--accuracy-no-enable-cot"),
    _F("accuracy_grader", ("--accuracy-grader",), "value", "ACCURACY"),
    _F("accuracy_system_prompt", ("--accuracy-system-prompt",), "value", "ACCURACY"),
    _F("accuracy_verbose", ("--accuracy-verbose",), "flag", "ACCURACY"),
    _F("log_level", ("--log-level",), "value", "SERVICE"),
    _F(
        "verbose",
        (
            "--verbose",
            "-v",
        ),
        "flag",
        "SERVICE",
    ),
    _F(
        "extra_verbose",
        (
            "--extra-verbose",
            "-vv",
        ),
        "flag",
        "SERVICE",
    ),
    _F(
        "record_processor_service_count",
        (
            "--record-processor-service-count",
            "--record-processors",
        ),
        "value",
        "SERVICE",
    ),
    _F("api_port", ("--api-port",), "value", "SERVICE"),
    _F("api_host", ("--api-host",), "value", "SERVICE"),
    _F("stats_interval", ("--stats-interval",), "value", "SERVICE"),
    _F(
        "workers_max",
        (
            "--workers-max",
            "--max-workers",
        ),
        "value",
        "WORKERS",
    ),
    _F("zmq_tcp_host", ("--zmq-host",), "value", "ZMQ_COMMUNICATION"),
    _F("zmq_ipc_path", ("--zmq-ipc-path",), "value", "ZMQ_COMMUNICATION"),
    _F("zmq_dual_bind", ("--zmq-dual-bind",), "flag", "ZMQ_COMMUNICATION"),
)

_GROUP_REFUSALS: Dict[str, str] = {
    "FIXED_SCHEDULE": "timestamp replay of trace datasets is not convertible"
    " (different trace formats; offset windowing has no equivalent)",
    "SYNTHESIS": "agentic trace synthesis has no verified mapping (synthetic_agentic is a structurally different generator)",
    "MULTI_RUN": "multi-run, sweep and search flags orchestrate many runs; the converter emits one config"
    " for one run, and load.sweep is a saturation finder with different semantics",
    "ACCURACY": "accuracy evaluation has no inference-perf counterpart",
    "USER_CENTRIC": "per-user gap pacing with blocking turns is a load model outside constant/poisson/concurrent stages",
    "REQUEST_CANCELLATION": "deliberate mid-flight cancellations are part of the offered workload and are not expressible",
    "RANKINGS": "rankings endpoints have no API type",
    "AUDIO_INPUT": "audio media cannot run on data.type random, which sends only text;"
    " multimodal generation requires data.type synthetic on the chat path",
    "IMAGE_INPUT": "image media cannot run on data.type random, which sends only text;"
    " multimodal generation requires data.type synthetic on the chat path",
    "VIDEO_INPUT": "video media cannot run on data.type random, which sends only text;"
    " multimodal generation requires data.type synthetic on the chat path",
}

_ANNOTATE_GROUPS: Set[str] = {
    "OUTPUT",
    "HTTP_TRACE",
    "NETWORK_LATENCY",
    "GPU_TELEMETRY",
    "UI",
    "SERVICE",
    "ZMQ_COMMUNICATION",
    "SERVER_METRICS",
}

# Fields with their own handling in convert_aiperf_profile; the group default
# does not apply to them.
_BESPOKE: Set[str] = {
    "model_names",
    "model_selection_strategy",
    "custom_endpoint",
    "endpoint_type",
    "streaming",
    "allow_empty_content",
    "urls",
    "url_selection_strategy",
    "timeout_seconds",
    "wait_for_model_timeout",
    "wait_for_model_mode",
    "wait_for_model_interval",
    "reset_kv_cache",
    "reset_kv_cache_timeout_seconds",
    "reset_kv_cache_path",
    "server_profiler",
    "server_profiler_urls",
    "server_profiler_start_body",
    "server_profiler_timeout_seconds",
    "server_profiler_start_path",
    "server_profiler_stop_path",
    "api_key",
    "transport",
    "aws_region",
    "aws_profile",
    "auth_type",
    "aws_service",
    "sagemaker_endpoint_name",
    "sagemaker_target_model",
    "sagemaker_inference_component_name",
    "sagemaker_target_variant",
    "use_legacy_max_tokens",
    "use_server_token_count",
    "per_chunk_usage",
    "connection_reuse_strategy",
    "download_video_content",
    "request_content_type",
    "session_header",
    "uuid_and_strip",
    "tokenizer_name",
    "tokenizer_revision",
    "trust_remote_code",
    "apply_chat_template",
    "extra_inputs",
    "headers",
    "input_file",
    "public_dataset",
    "hf_dataset_subset",
    "hf_mooncake_dataset",
    "hf_mooncake_split",
    "mooncake_trace_to_hf_mapping",
    "hf_weka_dataset",
    "weka_nested_timestamp_basis",
    "dataset_filters",
    "custom_dataset_type",
    "ignore_trace_delays",
    "use_think_time_only",
    "max_context_length",
    "dataset_sampling_strategy",
    "allow_dataset_wrap",
    "random_seed",
    "trace_session_sample_ratio",
    "config_file",
    "goodput",
    "conversation_num",
    "conversation_num_dataset_entries",
    "conversation_turn_mean",
    "conversation_turn_stddev",
    "conversation_turn_delay_mean",
    "conversation_turn_delay_stddev",
    "conversation_turn_delay_ratio",
    "inter_turn_delay_cap_seconds",
    "end_conversation_on_truncation",
    "max_idle_gap_cap_seconds",
    "replay_speedup",
    "open_loop_replay",
    "open_loop_strict",
    "omit_kv_hints",
    "force_min_tokens",
    "prompt_batch_size",
    "prompt_corpus",
    "cache_bust",
    "cache_bust_media_uuids",
    "system_prompt",
    "system_prompt_file",
    "prompt_prefix_pool_size",
    "prompt_prefix_length",
    "prompt_prefix_shared_system_length",
    "prompt_prefix_user_context_length",
    "prompt_input_tokens_mean",
    "prompt_input_tokens_stddev",
    "prompt_input_tokens_block_size",
    "prompt_sequence_distribution",
    "prompt_random_range_ratio",
    "prompt_random_corpus_style",
    "prompt_output_tokens_mean",
    "prompt_output_tokens_stddev",
    "benchmark_duration",
    "benchmark_grace_period",
    "concurrency",
    "prefill_concurrency",
    "request_rate",
    "arrival_pattern",
    "arrival_smoothness",
    "request_count",
    "concurrency_ramp_duration",
    "prefill_concurrency_ramp_duration",
    "request_rate_ramp_duration",
    "request_rate_series",
    "failed_request_threshold",
    "trajectory_start_min_ratio",
    "trajectory_start_max_ratio",
    "burst_phase_starts",
    "trace_idle_gap_cap_seconds",
    "system_idle_gap_cap_seconds",
    "scenario",
    "unsafe_override",
    "workers_max",
    "artifact_directory",
    "server_metrics",
}

_WARMUP_AGENTIC: Set[str] = {
    "agentic_cache_warmup_duration",
    "warmup_requests_per_lane",
    "agentic_warmup_grace_period",
}


def _field_aliases(field: str) -> FrozenSet[str]:
    """Every CLI alias of ``field``, for the argv scrubbers."""
    return frozenset(alias for spec in _FIELDS if spec.field == field for alias in spec.aliases)


def _multi_value_aliases() -> FrozenSet[str]:
    """Every alias that keeps taking value tokens until the next flag; the

    argv scrubber must walk the same tokens the parser consumed.
    """
    return frozenset(alias for spec in _FIELDS if spec.multi for alias in spec.aliases)


# Flags whose value is a credential: scrubbed from the recorded argv.
_SECRET_FLAGS = _field_aliases("api_key")
# Flags whose value may carry a credential under a header name: scrubbed by name.
_HEADER_FLAGS = _field_aliases("headers")
_MULTI_VALUE_FLAGS = _multi_value_aliases()

WARMUP_NOTE = (
    "warmup: aiperf excludes its warmup phase from the measured window; inference-perf measures every"
    " request it sends. Workaround per docs/comparability.md: add a short first stage to load.stages and"
    " compare later stages only. The converted run includes cold-start effects the aiperf run excluded"
)

UNBOUNDED_COUNT_NOTE = (
    "--request-count unset: an unbounded aiperf run sends exactly {count} requests whatever the"
    " concurrency (_validate_profiling in aiperf/config/flags/_converter_profiling.py,"
    ' prof.setdefault("requests", {count})); the max(10, concurrency * 2) in the --request-count help'
    " string is not what the code does"
)

UNBOUNDED_CONCURRENCY_COUNT_NOTE = (
    "--request-count unset: an unbounded aiperf {version} concurrency run sends {count} requests"
    " (max({floor}, {multiplier} x concurrency {concurrency}) in _default_stop_condition,"
    " aiperf/config/flags/_converter_profiling.py)"
)

UNBOUNDED_RATE_COUNT_NOTE = (
    "--request-count unset: an unbounded aiperf {version} rate run sends {count} requests"
    " (_default_stop_condition in aiperf/config/flags/_converter_profiling.py)"
)

SYNTHETIC_NOTE = (
    "synthetic data: aiperf assembles prompts from its corpus, inference-perf 'random' generates token-id"
    " text to the same target lengths; prompt text never transfers between tools, token lengths define the"
    " workload"
)


class _Parsed:
    """The peer argv resolved against the mirrored surface."""

    def __init__(self) -> None:
        self.values: Dict[str, ParsedValue] = {}
        self.negated: Set[str] = set()
        # The alias the caller spelled, for messages that name the flag.
        self.spelled: Dict[str, str] = {}

    def present(self, field: str) -> bool:
        return field in self.values

    def flag(self, field: str, default: bool = False) -> bool:
        value = self.values.get(field)
        if value is None:
            return default
        return bool(value)

    def raw(self, field: str) -> Optional[str]:
        value = self.values.get(field)
        if value is None or isinstance(value, bool):
            return None
        if isinstance(value, list):
            return value[-1] if value else None
        return value

    def items(self, field: str) -> List[str]:
        value = self.values.get(field)
        if value is None or isinstance(value, bool):
            return []
        if isinstance(value, str):
            return [value]
        return list(value)

    def integer(self, field: str, flag: str) -> Optional[int]:
        raw = self.raw(field)
        if raw is None:
            return None
        try:
            return int(raw)
        except ValueError as exc:
            raise PeerUsageError(f"{flag} expects an integer, got '{raw}'") from exc

    def floating(self, field: str, flag: str) -> Optional[float]:
        raw = self.raw(field)
        if raw is None:
            return None
        try:
            return float(raw)
        except ValueError as exc:
            raise PeerUsageError(f"{flag} expects a number, got '{raw}'") from exc


def _alias_index() -> Dict[str, Tuple[_F, bool]]:
    """CLI alias -> (field, is_negation). Only the negations cli_config.py

    declares exist: ``CLIParameter`` defaults ``negative=False``, so cyclopts
    generates no ``--no-`` spelling of its own at either verified tag.
    """
    index: Dict[str, Tuple[_F, bool]] = {}
    for spec in _FIELDS:
        for alias in spec.aliases:
            index[alias] = (spec, False)
        if spec.negative is not None:
            index[spec.negative] = (spec, True)
    return index


_ALIASES: Dict[str, Tuple[_F, bool]] = _alias_index()

# A field one tag adds has to refuse as unknown at every tag that lacks it.
_ADDED_FIELDS: FrozenSet[str] = frozenset().union(*(facts.added_fields for facts in AIPERF_PROFILE_VERSIONS.values()))
# A negation one tag adds to an existing field has to fail as a usage error at earlier tags.
_ADDED_NEGATIONS: FrozenSet[str] = frozenset().union(*(facts.added_negations for facts in AIPERF_PROFILE_VERSIONS.values()))


def _known_at(spec: _F, facts: AiperfProfileFacts) -> bool:
    return spec.field not in _ADDED_FIELDS or spec.field in facts.added_fields


def _negation_known_at(spec: _F, facts: AiperfProfileFacts) -> bool:
    return spec.field not in _ADDED_NEGATIONS or spec.field in facts.added_negations


def _parse(argv: List[str], conversion: Conversion, facts: AiperfProfileFacts) -> _Parsed:
    parsed = _Parsed()
    i = 0
    while i < len(argv):
        token = argv[i]
        i += 1
        if is_value_token(token):
            conversion.refuse(token, f"{TOOL_NAME} takes no positional arguments here")
            continue
        name, eq, inline = token.partition("=")
        entry = _ALIASES.get(name)
        if entry is not None and (not _known_at(entry[0], facts) or (entry[1] and not _negation_known_at(entry[0], facts))):
            entry = None
        if entry is None:
            positive = _ALIASES.get("--" + name[len("--no-") :]) if name.startswith("--no-") else None
            if positive is not None and _known_at(positive[0], facts):
                # The positive spelling exists at this tag, so this is an
                # attempted negation; aiperf declares none for it (CLIParameter
                # defaults negative=False) and rejects the token.
                raise PeerUsageError(
                    f"{name} is not an aiperf flag at {facts.version}: boolean flags take no automatic --no-"
                    f" negation there, and cli_config.py declares none for --{name[len('--no-') :]}"
                )
            conversion.refuse(name, f"not in the verified {TOOL_NAME} {facts.version} flag surface")
            # Consume the flag's one value, a negative number included, so an
            # unknown flag refuses once rather than once per token.
            if not eq and i < len(argv) and is_value_token(argv[i]):
                i += 1
            continue
        spec, negation = entry
        parsed.spelled[spec.field] = name
        if spec.kind == "flag":
            if eq:
                value = inline.strip().lower()
                if value not in ("true", "false", "1", "0"):
                    raise PeerUsageError(f"{name} expects true or false, got '{inline}'")
                state = value in ("true", "1")
            else:
                state = True
            if negation:
                state = not state
                parsed.negated.add(spec.field)
            parsed.values[spec.field] = state
            continue
        tokens: List[str] = []
        if spec.multi:
            # A consume_multiple flag keeps taking value tokens, negative
            # numbers included, until the next flag; the ``=`` spelling takes
            # its inline value and keeps consuming; an occurrence with no
            # tokens leaves the field as it was, the no-op it is for aiperf.
            if eq:
                tokens.append(inline)
            while i < len(argv) and is_value_token(argv[i]):
                tokens.append(argv[i])
                i += 1
            if not tokens:
                continue
        elif eq:
            tokens.append(inline)
        else:
            if i >= len(argv):
                raise PeerUsageError(f"{name} expects a value")
            tokens.append(argv[i])
            i += 1
        if spec.kind in ("list", "entries"):
            existing = parsed.values.get(spec.field)
            items: List[str] = list(existing) if isinstance(existing, list) else []
            for value_str in tokens:
                if spec.kind == "list":
                    items.extend(part.strip() for part in value_str.split(",") if part.strip())
                else:
                    items.append(value_str)
            parsed.values[spec.field] = items
        else:
            parsed.values[spec.field] = tokens[-1]
    return parsed


def _refuse_sweeps(conversion: Conversion, parsed: _Parsed, facts: AiperfProfileFacts) -> None:
    """Refuse the magic-list sweep spelling on the fields that parse it.

    At both verified tags ``parse_int_or_int_list`` and ``parse_float_or_float_list``
    turn ``--concurrency 8,16`` into a parameter sweep, one run per value, and
    collapse a lone value with a trailing comma to that value. The converter
    emits one config for one run, and the peer accepts the argv, so a sweep is
    a refusal rather than a usage error. The first value is kept in place so
    the row that reads the field does not raise a usage error on top of the
    refusal; no config is emitted once a refusal exists.
    """
    for field in sorted(facts.sweep_fields):
        raw = parsed.raw(field)
        if raw is None or "," not in raw:
            continue
        parts = [part.strip() for part in raw.split(",") if part.strip()]
        if not parts:
            continue  # the peer's int() rejects it as well; left to the usage error
        if len(parts) > 1:
            conversion.refuse(
                parsed.spelled.get(field, "--" + field.replace("_", "-")),
                f"'{raw}' is a parameter sweep at {facts.version} (a magic list, one run per value);"
                " the converter emits one config for one run, so pass a single value per conversion",
            )
        parsed.values[field] = parts[0]


def _norm(value: Optional[str]) -> str:
    return (value or "").strip().lower().replace("-", "_")


def _positive_normal(conversion: Conversion, flag: str, mean: float, stddev: float) -> Distribution:
    upper = int(math.ceil(mean + 6 * stddev))
    conversion.assume(
        f"{flag}: aiperf samples a positive normal with no upper clamp (floor 1); the converted"
        f" distribution clamps to [1, {upper}] (mean + 6 sigma), clipping the same far tail"
    )
    return normal_dist(mean=mean, std_dev=stddev, min_value=1, max_value=upper)


def _convert_api_type(conversion: Conversion, parsed: _Parsed, facts: AiperfProfileFacts) -> Optional[APIType]:
    raw = parsed.raw("endpoint_type")
    endpoint = _norm(raw) if raw is not None else "chat"
    if raw is None:
        conversion.assume(
            "no --endpoint-type given: aiperf defaults to chat (unlike vllm bench, whose default is the completions path)"
        )
    mapping = {"completions": APIType.Completion, "chat": APIType.Chat, "messages": APIType.AnthropicMessages}
    if endpoint in mapping:
        if mapping[endpoint] is APIType.Chat:
            conversion.assume(
                "chat path: aiperf sends each synthetic prompt as a single user message holding the bare prompt"
                " text, as data.type random does on api.type chat; neither models chat-template overhead, so the"
                " server adds the same template tokens on both sides"
            )
        return mapping[endpoint]
    if endpoint in facts.endpoint_types:
        conversion.refuse(
            "--endpoint-type",
            f"endpoint type '{endpoint}' has no API type (only completions and chat convert with random data)",
        )
    else:
        conversion.refuse("--endpoint-type", f"'{endpoint}' is not in the verified {facts.version} endpoint registry")
    return None


def _convert_extra_inputs(conversion: Conversion, parsed: _Parsed) -> Optional[bool]:
    """Returns the ignore_eos value carried in --extra-inputs (None: absent)."""
    ignore_eos: Optional[bool] = None
    sampling_keys = {"temperature", "top_p", "top_k", "min_p", "repetition_penalty", "frequency_penalty", "presence_penalty"}
    for occurrence, entry in enumerate(parsed.items("extra_inputs"), start=1):
        key, sep, value = entry.partition(":")
        key = key.strip()
        if not sep:
            # The entry is not echoed: an injected payload value can carry a
            # credential, and a usage error lands in CI logs.
            raise PeerUsageError(f"--extra-inputs #{occurrence} is not in 'key:value' format")
        if key == "ignore_eos":
            ignore_eos = value.strip().lower() in ("true", "1")
            continue
        if key in sampling_keys:
            conversion.refuse(
                "--extra-inputs " + key,
                "sampling parameters are not configurable for synthetic data; a guessed value would misstate the decode work",
            )
        else:
            conversion.refuse(
                "--extra-inputs " + key,
                "no generic extra-body passthrough exists; silently dropping an injected payload field is"
                " the quiet failure this converter exists to prevent",
            )
    return ignore_eos


# An HTTP header name is an RFC 7230 token. Anything else would go out
# malformed, or not at all, whichever client sends it.
_HEADER_NAME = re.compile(r"^[!#$%&'*+\-.^_`|~0-9A-Za-z]+$")


def _is_credential_header(name: str) -> bool:
    """The rule redaction.py applies to a config's header map: the name holds a credential fragment, ignoring case."""
    lowered = name.lower()
    return any(fragment in lowered for fragment in CREDENTIAL_HEADER_FRAGMENTS)


def _header_pairs(entry: str, occurrence: int) -> Tuple[bool, List[Tuple[str, object]]]:
    """One ``--header`` occurrence as AIPerf's ``_parse_str_as_tuple_list`` reads it.

    Returns whether the entry was a JSON object and its (name, value) pairs.
    JSON values come back as parsed; ``key:value`` values come back stripped
    and before ``coerce_value``. Raises ``PeerUsageError`` where AIPerf
    raises, naming the occurrence (``--header #2``) instead of quoting the
    entry: a mistyped entry can carry a credential, and a usage error lands in
    CI logs.
    """
    if entry.startswith("{"):
        try:
            loaded = json.loads(entry)
        except json.JSONDecodeError as exc:
            raise PeerUsageError(f"--header #{occurrence} must be a valid JSON string") from exc
        return True, [(str(name), value) for name, value in loaded.items()]
    pairs: List[Tuple[str, object]] = []
    for item in entry.split(","):
        name, sep, value = item.partition(":")
        if not sep:
            raise PeerUsageError(f"--header #{occurrence}: each item must be in 'key:value' format")
        pairs.append((name.strip(), value.strip()))
    return False, pairs


def _coerced_type(value: str) -> Optional[str]:
    """The non-string type AIPerf's ``coerce_value`` gives a ``key:value`` value, or None when it stays a string."""
    lowered = value.lower()
    if lowered in ("true", "false"):
        return "bool"
    if lowered in ("none", "null"):
        return "None"
    unsigned = value[1:] if value.startswith("-") else value
    if unsigned.isdigit() and (not unsigned.startswith("0") or unsigned == "0"):
        return "int"
    if unsigned.count(".") == 1 and unsigned.replace(".", "").isdigit():
        return "float"
    return None


def _scrub_header_entry(entry: str) -> str:
    """The entry with every credential header's value replaced, for the recorded argv.

    An entry that does not parse is replaced whole, since nothing says where a
    credential sits in it.
    """
    try:
        # The occurrence is unknown here and the message is swallowed anyway.
        is_json, pairs = _header_pairs(entry, occurrence=0)
    except PeerUsageError:
        return REDACTED
    if not any(_is_credential_header(name) for name, _ in pairs):
        return entry
    scrubbed = [(name, REDACTED if _is_credential_header(name) else value) for name, value in pairs]
    if is_json:
        return json.dumps(dict(scrubbed))
    return ", ".join(f"{name}: {value}" for name, value in scrubbed)


def _redact_argv(argv: List[str]) -> List[str]:
    """The argv for the comment block: api key values and credential header values gone."""
    rewriters: Dict[str, Callable[[str], str]] = {flag: (lambda _value: REDACTED) for flag in _SECRET_FLAGS}
    rewriters.update({flag: _scrub_header_entry for flag in _HEADER_FLAGS})
    return rewrite_values(argv, rewriters, multi_flags=_MULTI_VALUE_FLAGS)


def _convert_headers(conversion: Conversion, parsed: _Parsed, facts: AiperfProfileFacts) -> Optional[Dict[str, str]]:
    """``api.headers`` from every ``--header`` occurrence, minus the credentials.

    Each occurrence is read the way AIPerf reads it (``_header_pairs``). A
    value AIPerf's ``headers`` map would reject is a usage error, a name that
    is not an HTTP token refuses, and a credential header is dropped with an
    assumption to set it on the run host, as ``--api-key`` is. A header AIPerf
    overwrites with the correlation id never reaches its server, so it drops.
    An SLO header whose value ``api.headers`` rejects refuses.
    """
    headers: Dict[str, str] = {}
    affinity = facts.session_affinity_header
    for occurrence, entry in enumerate(parsed.items("headers"), start=1):
        is_json, pairs = _header_pairs(entry, occurrence)
        for name, value in pairs:
            if not _HEADER_NAME.match(name):
                conversion.refuse(
                    "--header",
                    f"'{name}' is not an HTTP header name; a JSON object has to start at the first character and a"
                    " key:value item puts the name before its first colon",
                )
                return None
            if not isinstance(value, str):
                raise PeerUsageError(
                    f"--header {name}: aiperf reads this value as {type(value).__name__} and its headers map takes strings"
                )
            coerced = None if is_json else _coerced_type(value)
            if coerced is not None:
                raise PeerUsageError(
                    f"--header {name}: aiperf reads this value as {coerced} and its headers map takes strings"
                )
            # build_headers strips a caller's copy case-insensitively before adding its own.
            if affinity is not None and name.lower() == affinity.lower():
                conversion.drop(f"--header {name} (aiperf {facts.version} replaces it with the correlation id)")
                continue
            if _is_credential_header(name):
                conversion.assume(
                    f"--header {name} is not written: the converted file is meant to be checked in, so set"
                    f" api.headers {name} on the run host instead (a missing credential fails on the first request"
                    " and cannot change the offered workload)"
                )
                continue
            if name in headers:
                conversion.refuse("--header", f"duplicate header '{name}'; refusing to pick one instead of last-wins")
                return None
            try:
                APIConfig(headers={name: value})
            except ValidationError as error:
                conversion.refuse("--header", error.errors()[0]["msg"].removeprefix("Value error, "))
                continue
            headers[name] = value
    return headers or None


_RESET_KV_CACHE_OPTIONS = (
    ("reset_kv_cache_path", "--reset-kv-cache-path"),
    ("reset_kv_cache_timeout_seconds", "--reset-kv-cache-timeout-seconds"),
)
_SERVER_PROFILER_OPTIONS = (
    ("server_profiler_urls", "--server-profiler-url"),
    ("server_profiler_start_body", "--server-profiler-start-body"),
    ("server_profiler_start_path", "--server-profiler-start-path"),
    ("server_profiler_stop_path", "--server-profiler-stop-path"),
    ("server_profiler_timeout_seconds", "--server-profiler-timeout-seconds"),
)


def _hook_path(parsed: _Parsed, field: str, flag: str, default: str) -> str:
    """A control-hook path as aiperf's ``require_relative_path`` accepts it, or its default."""
    path = parsed.raw(field)
    if path is None:
        return default
    if "://" in path or not path.startswith("/"):
        raise PeerUsageError(f"{flag} must be a relative path starting with '/', got '{path}'")
    return path


def _validate_profiler_start_body(parsed: _Parsed) -> None:
    """Validate --server-profiler-start-body as a JSON object, matching aiperf."""
    raw = parsed.raw("server_profiler_start_body")
    if raw is None:
        return
    try:
        loaded = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise PeerUsageError("--server-profiler-start-body must be a JSON object") from exc
    if not isinstance(loaded, dict):
        raise PeerUsageError("--server-profiler-start-body must be a JSON object")


def _convert_control_hooks(conversion: Conversion, parsed: _Parsed) -> None:
    """Note the server-side hooks aiperf fires outside the request stream.

    A hook is on when its switch is set or any of its options is
    (``_maybe_build_reset_kv_cache`` and ``_maybe_build_server_profiler`` in
    ``_converter_endpoint.py``). Neither changes the requests sent, so the
    flags drop with a note on what the converted run leaves undone.
    """
    if parsed.flag("reset_kv_cache") or any(parsed.present(field) for field, _ in _RESET_KV_CACHE_OPTIONS):
        path = _hook_path(parsed, "reset_kv_cache_path", "--reset-kv-cache-path", "/reset_prefix_cache")
        conversion.no_equivalent(
            f"KV-cache reset: aiperf POSTs {path} to the server once before the run starts. The converted run"
            " sends no reset, so reset the server's prefix cache on the run host first"
        )
    if parsed.flag("server_profiler") or any(parsed.present(field) for field, _ in _SERVER_PROFILER_OPTIONS):
        _validate_profiler_start_body(parsed)
        start = _hook_path(parsed, "server_profiler_start_path", "--server-profiler-start-path", "/start_profile")
        stop = _hook_path(parsed, "server_profiler_stop_path", "--server-profiler-stop-path", "/stop_profile")
        conversion.no_equivalent(
            f"server profiler: aiperf POSTs {start} before each profiling phase and {stop} after it, and a"
            " profiled server runs slower. The converted run leaves the profiler off"
        )
    hooks = (
        ("reset_kv_cache", "--reset-kv-cache"),
        *_RESET_KV_CACHE_OPTIONS,
        ("server_profiler", "--server-profiler"),
        *_SERVER_PROFILER_OPTIONS,
    )
    for field, flag in hooks:
        if parsed.present(field):
            conversion.drop(flag)


def _convert_goodput(conversion: Conversion, parsed: _Parsed, facts: AiperfProfileFacts) -> Optional[GoodputConfig]:
    entries = parsed.items("goodput")
    if not entries:
        return None
    constraints: Dict[str, float] = {}
    refusals_before = len(conversion.refusals)
    for entry in entries:
        tag, sep, value = entry.partition(":")
        tag = _norm(tag)
        if not sep:
            raise PeerUsageError(f"--goodput entry '{entry}' is not TAG:VALUE")
        target = facts.goodput_tag_map.get(tag)
        if target is None:
            conversion.refuse(
                "--goodput",
                f"goodput tag '{tag}' has no GoodputConfig key"
                " (time_to_first_token, inter_token_latency and request_latency convert)",
            )
            continue
        try:
            millis = float(value)
        except ValueError as exc:
            raise PeerUsageError(f"--goodput value '{value}' is not a number") from exc
        # aiperf accepts any number here; GoodputConfig needs a positive, finite threshold.
        # Checked after the conversion: a tiny positive value can underflow to 0 seconds.
        seconds = millis / 1000.0
        if not (seconds > 0 and math.isfinite(seconds)):
            conversion.refuse("--goodput", f"goodput value '{value}' for '{tag}' is not a positive, finite threshold")
            continue
        constraints[target] = seconds
    if len(conversion.refusals) > refusals_before:
        return None
    conversion.assume("goodput thresholds are converted from aiperf's milliseconds to seconds")
    return GoodputConfig(constraints=constraints)


class _LoadShape(NamedTuple):
    load_type: LoadType
    stage: Union[StandardLoadStage, ConcurrentLoadStage]
    request_count: int


def _convert_load(conversion: Conversion, parsed: _Parsed, facts: AiperfProfileFacts) -> Optional[_LoadShape]:
    refusals_before = len(conversion.refusals)
    concurrency = parsed.integer("concurrency", "--concurrency")
    rate = parsed.floating("request_rate", "--request-rate")
    request_count = parsed.integer("request_count", "--request-count")
    duration = parsed.floating("benchmark_duration", "--benchmark-duration")
    # aiperf rejects nonpositive load values in its own validation; here they
    # would otherwise end in a stage-model error or a division by zero.
    if concurrency is not None and concurrency <= 0:
        raise PeerUsageError(f"--concurrency expects a positive integer, got '{concurrency}'")
    if rate is not None and rate <= 0:
        raise PeerUsageError(f"--request-rate expects a positive rate, got '{rate:g}'")
    if request_count is not None and request_count <= 0:
        raise PeerUsageError(f"--request-count expects a positive integer, got '{request_count}'")
    arrival = _norm(parsed.raw("arrival_pattern")) if parsed.present("arrival_pattern") else "poisson"

    for field, flag in (
        ("prefill_concurrency", "--prefill-concurrency"),
        ("concurrency_ramp_duration", "--concurrency-ramp-duration"),
        ("prefill_concurrency_ramp_duration", "--prefill-concurrency-ramp-duration"),
        ("request_rate_ramp_duration", "--request-rate-ramp-duration"),
        ("request_rate_series", "--request-rate-series"),
        ("trace_idle_gap_cap_seconds", "--trace-idle-gap-cap-seconds"),
        ("system_idle_gap_cap_seconds", "--system-idle-gap-cap-seconds"),
    ):
        if parsed.present(field):
            reasons = {
                "--prefill-concurrency": "phase-specific admission control has no equivalent",
                "--request-rate-series": "a piecewise-linear rate trajectory cannot be reproduced by"
                " stepwise-constant stages without fabricating a plausible staircase",
            }
            conversion.refuse(
                flag,
                reasons.get(flag, "a continuous ramp or trace-replay pacing knob is not expressible with stepwise stages"),
            )
    if parsed.flag("burst_phase_starts"):
        conversion.refuse("--burst-phase-starts", "agentic replay pacing has no equivalent")
    if parsed.present("failed_request_threshold"):
        conversion.refuse(
            "--failed-request-threshold",
            "the run-lifetime failure-ratio abort has no equivalent tripwire; configure circuit_breakers manually if needed",
        )
    if parsed.present("arrival_smoothness"):
        conversion.refuse(
            "--arrival-smoothness",
            "the gamma shape knob has no load type; use --arrival-pattern poisson for Poisson arrivals",
        )
    if parsed.present("trajectory_start_min_ratio") or parsed.present("trajectory_start_max_ratio"):
        conversion.drop("--trajectory-start-min-ratio/--trajectory-start-max-ratio (agentic replay only; inert here)")
    if len(conversion.refusals) > refusals_before:
        return None

    if concurrency is not None and rate is not None:
        conversion.refuse(
            "--concurrency with --request-rate",
            "a rate-limited closed loop fits neither constant/poisson stages (no concurrency cap) nor"
            " concurrent stages (no rate)",
        )
        return None

    if rate is not None:
        if arrival == "gamma":
            conversion.refuse("--arrival-pattern", "gamma-spaced arrivals have no load type")
            return None
        load_type = LoadType.CONSTANT if arrival == "constant" else LoadType.POISSON
        if arrival == "constant":
            conversion.assume(
                "aiperf's constant arrival is perfectly even spacing (period 1/rate); inference-perf's"
                " constant timer draws random gaps and rescales them to the stage duration, so the total"
                " time matches while individual gaps jitter"
            )
        if duration is not None and request_count is not None:
            conversion.refuse(
                "--benchmark-duration with --request-count",
                "aiperf stops at whichever bound hits first; a stage has exactly one bound",
            )
            return None
        if duration is not None:
            if duration <= 0 or duration != int(duration):
                conversion.refuse(
                    "--benchmark-duration",
                    f"{duration:g} is not a positive integer number of seconds (stage duration is int seconds)",
                )
                return None
            seconds = int(duration)
            count = int(rate * seconds)
        else:
            if request_count is None:
                request_count = facts.unbounded_request_count
                if facts.unbounded_concurrency_multiplier is None:
                    conversion.assume(UNBOUNDED_COUNT_NOTE.format(count=request_count))
                else:
                    conversion.assume(UNBOUNDED_RATE_COUNT_NOTE.format(version=facts.version, count=request_count))
            implied = request_count / rate
            if implied <= 0 or implied != int(implied):
                conversion.refuse(
                    "--request-count/--request-rate",
                    f"the implied stage duration {request_count}/{rate:g} is not a positive integer number"
                    " of seconds (stage duration is int seconds)",
                )
                return None
            seconds = int(implied)
            count = request_count
            conversion.assume(
                f"stages[0].duration: {seconds} = --request-count {request_count} / --request-rate {rate:g};"
                " the converted run matches the request count only if the offered rate is achieved"
                ' (docs/comparability.md "Count against duration")'
            )
        return _LoadShape(load_type, StandardLoadStage(rate=rate, duration=seconds), count)

    if duration is not None:
        conversion.refuse(
            "--benchmark-duration",
            "a duration-bounded concurrency phase has no equivalent (concurrent stages are bounded by num_requests only)",
        )
        return None
    level = concurrency
    if level is None:
        level = facts.default_concurrency
        conversion.assume(
            f"neither --concurrency nor --request-rate given: aiperf's default load is a concurrency phase"
            f" at concurrency {facts.default_concurrency}"
        )
    if request_count is None:
        if facts.unbounded_concurrency_multiplier is None:
            request_count = facts.unbounded_request_count
            conversion.assume(UNBOUNDED_COUNT_NOTE.format(count=request_count))
        else:
            request_count = max(facts.unbounded_request_count, level * facts.unbounded_concurrency_multiplier)
            conversion.assume(
                UNBOUNDED_CONCURRENCY_COUNT_NOTE.format(
                    version=facts.version,
                    count=request_count,
                    floor=facts.unbounded_request_count,
                    multiplier=facts.unbounded_concurrency_multiplier,
                    concurrency=level,
                )
            )
    conversion.assume(
        "the worker pool must cover the concurrency level: load.num_workers x load.worker_max_concurrency"
        f" (defaults: cpu count x 100) must be at least {level}"
    )
    return _LoadShape(
        LoadType.CONCURRENT, ConcurrentLoadStage(num_requests=request_count, concurrency_level=level), request_count
    )


def _convert_data(
    conversion: Conversion, parsed: _Parsed, facts: AiperfProfileFacts, api_type: Optional[APIType]
) -> Tuple[Optional[Distribution], Optional[Distribution]]:
    if api_type is not None and api_type not in (APIType.Completion, APIType.Chat):
        # The emitted synthetic twin is data.type random, and
        # RandomDataGenerator serves only the completions and chat paths, so
        # the emitted config would refuse to load with "Unsupported API type".
        endpoint = _norm(parsed.raw("endpoint_type"))
        conversion.refuse(
            "--endpoint-type",
            f"the {endpoint} endpoint cannot run on the converted synthetic data:"
            " data.type random serves the completions and chat paths only",
        )
    isl_mean = parsed.floating("prompt_input_tokens_mean", "--isl")
    if isl_mean is None:
        isl_mean = float(facts.default_isl_mean)
    isl_stddev = parsed.floating("prompt_input_tokens_stddev", "--isl-stddev") or 0.0
    if parsed.present("prompt_input_tokens_block_size"):
        conversion.refuse("--isl-block-size", "hash-id block synthesis shapes prefix-cache behavior; not expressible")
    if parsed.present("prompt_sequence_distribution"):
        conversion.refuse(
            "--seq-dist",
            "a correlated (ISL, OSL) pair mixture is not expressible with independent input and output distributions",
        )
    if parsed.present("prompt_random_range_ratio"):
        conversion.refuse(
            "--random-range-ratio",
            "a uniform ratio window around the ISL and OSL means (vllm or sglang formula) has no verified mapping",
        )
    if parsed.present("prompt_random_corpus_style"):
        conversion.drop(
            "--random-corpus-style (picks the random corpus token pool and the ratio-window formula,"
            " and prompt text never transfers between tools)"
        )

    osl_mean = parsed.floating("prompt_output_tokens_mean", "--osl")
    osl_stddev = parsed.floating("prompt_output_tokens_stddev", "--osl-stddev") or 0.0
    if osl_mean is None:
        conversion.refuse(
            "--osl",
            "unset --osl means aiperf sends no max_tokens field and the model picks its own stop;"
            " inference-perf always sends max_tokens from data.output_distribution, so unbounded output"
            " length is not expressible",
        )
        return None, None

    conversion.no_equivalent(SYNTHETIC_NOTE)
    if api_type is APIType.Chat:
        # On chat the content is one user message and the server's template
        # comes on top, so neither reading below (the length the server sees,
        # a BOS the server prepends) describes it.
        if facts.isl_counts_special_tokens:
            conversion.assume(
                f"--isl {isl_mean:g}: aiperf {facts.version} subtracts the tokenizer's special tokens"
                " (num_special_tokens_to_add, 1 for a BOS tokenizer) from the mean and inference-perf counts them"
                " inside the input length, so both put the same content in the user message; the chat template's"
                " tokens come on top of --isl. The tokenizer has to match the server's"
            )
        else:
            conversion.assume(
                f"--isl {isl_mean:g}: aiperf puts that many content tokens in the user message, while"
                " inference-perf counts the tokenizer's special tokens inside the input length, so the converted"
                " messages run one token shorter with a BOS tokenizer; mapped verbatim"
            )
    elif facts.isl_counts_special_tokens:
        conversion.assume(
            f"--isl {isl_mean:g}: aiperf {facts.version} subtracts the tokenizer's special tokens"
            " (num_special_tokens_to_add, 1 for a BOS tokenizer) from the mean, so --isl is the length the"
            " server sees, the length data.input_distribution targets. The tokenizer has to match the server's"
        )
    else:
        conversion.assume(
            f"--isl {isl_mean:g}: aiperf puts that many content tokens on the wire and a BOS-prepending server"
            " reads one more, while inference-perf counts the BOS inside the input length, so the converted"
            " prompts run one token shorter on such servers; mapped verbatim"
        )
    if isl_stddev <= 0:
        input_dist = fixed_dist(int(round(isl_mean)))
    else:
        input_dist = _positive_normal(conversion, "--isl-stddev", isl_mean, isl_stddev)
    if osl_stddev <= 0:
        output_dist = fixed_dist(int(round(osl_mean)))
    else:
        output_dist = _positive_normal(conversion, "--osl-stddev", osl_mean, osl_stddev)
    return input_dist, output_dist


def _apply_group_defaults(conversion: Conversion, parsed: _Parsed) -> None:
    for spec in _FIELDS:
        if spec.field in _BESPOKE or not parsed.present(spec.field):
            continue
        flag = spec.aliases[0]
        if spec.group == "WARMUP":
            if spec.field in _WARMUP_AGENTIC:
                conversion.refuse(flag, "agentic replay warmup has no equivalent")
            else:
                conversion.no_equivalent(WARMUP_NOTE)
                conversion.drop(flag)
            continue
        reason = _GROUP_REFUSALS.get(spec.group)
        if reason is not None:
            if spec.kind == "flag" and not parsed.flag(spec.field):
                conversion.drop(f"{flag} (explicitly disabled; inert)")
            else:
                conversion.refuse(flag, reason)
            continue
        if spec.group in _ANNOTATE_GROUPS:
            conversion.drop(flag)
            continue
        raise AssertionError(f"field {spec.field} has neither bespoke handling nor a group default")


def convert_aiperf_profile(argv: List[str], peer_version: str) -> Conversion:
    """Convert one ``aiperf profile`` argv. Never writes a partial config."""
    conversion = Conversion(source_tool=TOOL_NAME, source_version=peer_version, argv=list(argv))
    facts: Optional[AiperfProfileFacts] = resolve_aiperf_profile(peer_version)
    if facts is None:
        conversion.refuse("--peer-version", unverified_version_reason(TOOL_NAME, peer_version, dict(AIPERF_PROFILE_VERSIONS)))
        return conversion
    conversion.source_version = facts.version

    parsed = _parse(argv, conversion, facts)
    _refuse_sweeps(conversion, parsed, facts)
    # The comment block records the argv; no key or credential header value
    # may survive there either.
    conversion.argv = _redact_argv(conversion.argv)

    # Input and dataset flags that select loaders with no verified twin.
    for field, flag in (
        ("input_file", "--input-file"),
        ("public_dataset", "--public-dataset"),
        ("hf_dataset_subset", "--hf-subset"),
        ("hf_mooncake_dataset", "--hf-mooncake-dataset"),
        ("hf_mooncake_split", "--hf-mooncake-split"),
        ("mooncake_trace_to_hf_mapping", "--mooncake-trace-to-hf-mapping"),
        ("hf_weka_dataset", "--hf-weka-dataset"),
        ("weka_nested_timestamp_basis", "--weka-nested-timestamp-basis"),
        ("dataset_filters", "--dataset-filter"),
        ("custom_dataset_type", "--custom-dataset-type"),
        ("max_context_length", "--max-context-length"),
        ("trace_session_sample_ratio", "--trace-session-sample-ratio"),
    ):
        if parsed.present(field):
            conversion.refuse(
                flag, "file, public and trace dataset loaders have no verified twin; converting data files is out of scope"
            )
    for field, flag in (("ignore_trace_delays", "--ignore-trace-delays"), ("use_think_time_only", "--use-think-time-only")):
        if parsed.flag(field):
            conversion.refuse(flag, "trace replay pacing knobs ride refused trace datasets")
    if parsed.present("dataset_sampling_strategy"):
        conversion.refuse(
            "--dataset-sampling-strategy",
            "sequential/random/shuffle reuse of a finite entry pool is not expressible: inference-perf"
            " pre-generates at least one unique prompt per request",
        )
    if parsed.flag("allow_dataset_wrap"):
        conversion.refuse("--allow-dataset-wrap", "dataset wrapping reuses entries, which is not expressible")
    if parsed.present("config_file"):
        conversion.refuse("--config", "config-file input is not supported; pass the effective flags")
    if parsed.present("scenario"):
        conversion.refuse("--scenario", "a scenario preset expands into other flags inside aiperf; pass the expanded flags")
    if parsed.flag("unsafe_override"):
        conversion.drop("--unsafe-override")

    # Conversations and sessions.
    if parsed.present("conversation_num"):
        conversion.refuse("--conversation-num", "session-oriented synthetic benchmarking has no verified twin")
    turn_mean = parsed.integer("conversation_turn_mean", "--conversation-turn-mean")
    if turn_mean is not None and turn_mean != 1:
        conversion.refuse("--conversation-turn-mean", "multi-turn synthetic conversations have no verified twin")
    turn_stddev = parsed.integer("conversation_turn_stddev", "--conversation-turn-stddev")
    if turn_stddev is not None and turn_stddev != 0:
        conversion.refuse("--conversation-turn-stddev", "multi-turn synthetic conversations have no verified twin")
    for field, flag in (
        ("conversation_turn_delay_mean", "--conversation-turn-delay-mean"),
        ("conversation_turn_delay_stddev", "--conversation-turn-delay-stddev"),
        ("conversation_turn_delay_ratio", "--conversation-turn-delay-ratio"),
        ("end_conversation_on_truncation", "--end-conversation-on-truncation"),
        ("open_loop_replay", "--open-loop-replay"),
        ("open_loop_strict", "--open-loop-strict"),
        ("omit_kv_hints", "--omit-kv-hints"),
        ("force_min_tokens", "--force-min-tokens"),
    ):
        if parsed.present(field):
            conversion.drop(f"{flag} (inert for single-turn synthetic runs)")
    for field, flag in (
        ("inter_turn_delay_cap_seconds", "--inter-turn-delay-cap-seconds"),
        ("max_idle_gap_cap_seconds", "--max-idle-gap-cap-seconds"),
        ("replay_speedup", "--replay-speedup"),
    ):
        if parsed.present(field):
            conversion.refuse(flag, "trace loader pacing knobs ride refused trace datasets")

    # Prompt shape, cache busting and prefix pools.
    batch = parsed.integer("prompt_batch_size", "--prompt-batch-size")
    if batch is not None and batch != 1:
        conversion.drop("--prompt-batch-size (batching applies to embeddings/rankings endpoints; inert here)")
    if parsed.present("prompt_corpus"):
        conversion.drop("--prompt-corpus (corpus choice recorded; prompt text never transfers between tools)")
    if parsed.present("cache_bust") and _norm(parsed.raw("cache_bust")) != "none":
        conversion.refuse(
            "--cache-bust", "cache-bust markers shape prefix-cache behavior; approximating changes what is measured"
        )
    if parsed.flag("cache_bust_media_uuids"):
        conversion.refuse(
            "--cache-bust-media-uuids",
            "media UUID cache busting shapes multimodal processor-cache behavior and has no equivalent",
        )
    elif parsed.present("cache_bust_media_uuids"):
        conversion.drop("--cache-bust-media-uuids (explicitly disabled; inert)")
    pool = parsed.integer("prompt_prefix_pool_size", "--prompt-prefix-pool-size") or 0
    if pool > 0:
        conversion.refuse(
            "--prompt-prefix-pool-size",
            "a prefix pool sampled with replacement per request is a different cache-hit pattern from"
            " data.shared_prefix's grouped structure; mapping would misstate the cached fraction",
        )
    elif parsed.present("prompt_prefix_length"):
        conversion.drop("--prompt-prefix-length (inert with a prefix pool size of 0)")
    for field, flag in (
        ("prompt_prefix_shared_system_length", "--shared-system-prompt-length"),
        ("prompt_prefix_user_context_length", "--user-context-prompt-length"),
    ):
        if parsed.present(field):
            conversion.refuse(flag, "structured shared or per-session context has no verified equivalent")
    for field, flag in (("system_prompt", "--system-prompt"), ("system_prompt_file", "--system-prompt-file")):
        if parsed.present(field):
            conversion.refuse(flag, "a verbatim system prompt shared by every request has no verified equivalent")

    # Endpoint block.
    api_type = _convert_api_type(conversion, parsed, facts)
    if parsed.present("custom_endpoint"):
        conversion.refuse("--custom-endpoint", "a custom endpoint path is not expressible (the client owns its route)")
    models = parsed.items("model_names")
    model_name: Optional[str] = None
    if not models:
        raise PeerUsageError("--model is required")
    if len(models) > 1:
        conversion.refuse("--model-names", "multi-model traffic has no equivalent (a single server.model_name exists)")
    else:
        model_name = models[0]
    if parsed.present("model_selection_strategy"):
        conversion.drop("--model-selection-strategy (inert with a single model)")
    urls = parsed.items("urls")
    base_url = "http://localhost:8000"
    if len(urls) > 1:
        conversion.refuse("--url", "client-side load balancing across servers has no equivalent")
    elif urls:
        base_url = urls[0]
        if "://" not in base_url:
            base_url = "http://" + base_url
            conversion.assume(f"--url without a scheme is normalized to {base_url}, matching aiperf")
    else:
        conversion.assume("no --url given: aiperf defaults to http://localhost:8000")
    if parsed.present("url_selection_strategy"):
        conversion.drop("--url-strategy (inert with a single URL)")
    streaming = parsed.flag("streaming", default=False)
    if not parsed.present("streaming"):
        conversion.assume(
            "api.streaming: false emitted explicitly: aiperf streaming is opt-in (vllm bench cannot even express false)"
        )
    if parsed.flag("allow_empty_content"):
        conversion.refuse(
            "--allow-empty-content",
            "retaining empty streaming chat chunks as timed responses changes TTFT and timeline metrics,"
            " and has no counterpart",
        )
    elif parsed.present("allow_empty_content"):
        conversion.drop("--allow-empty-content (explicitly disabled; inert)")
    reuse = _norm(parsed.raw("connection_reuse_strategy")) if parsed.present("connection_reuse_strategy") else "pooled"
    if reuse != "pooled":
        conversion.refuse(
            "--connection-reuse-strategy",
            f"'{reuse}' is not expressible; pooled sessions are the only connection model, and connection reuse alters timing",
        )
    if parsed.present("request_content_type") and "multipart" in _norm(parsed.raw("request_content_type")):
        conversion.refuse("--request-content-type", "only JSON request bodies are sent")
    if parsed.flag("download_video_content"):
        conversion.refuse(
            "--download-video-content", "video endpoints are refused and the flag redefines what latency includes"
        )
    if parsed.flag("uuid_and_strip"):
        conversion.refuse("--uuid-and-strip", "the multimodal processor-cache stripping protocol has no equivalent")
    if parsed.present("transport"):
        transport = _norm(parsed.raw("transport"))
        if transport not in facts.transports:
            conversion.refuse(
                "--transport",
                f"'{transport}' is not in the verified {facts.version} transport registry",
            )
        elif facts.transports == frozenset({"http"}):
            conversion.drop(f"--transport (only http is registered at {facts.version})")
        elif transport == "http":
            conversion.drop("--transport http (inference-perf uses HTTP)")
        else:
            conversion.refuse(
                "--transport",
                f"transport '{transport}' has no equivalent (only http converts)",
            )
    for field, flag in (
        ("auth_type", "--auth-type"),
        ("aws_region", "--aws-region"),
        ("aws_profile", "--aws-profile"),
        ("aws_service", "--aws-service"),
    ):
        if parsed.present(field):
            conversion.refuse(flag, "AWS SigV4 request signing has no equivalent")
    for field, flag in (
        ("sagemaker_endpoint_name", "--sagemaker-endpoint-name"),
        ("sagemaker_target_model", "--sagemaker-target-model"),
        ("sagemaker_inference_component_name", "--sagemaker-inference-component-name"),
        ("sagemaker_target_variant", "--sagemaker-target-variant"),
    ):
        if parsed.present(field):
            conversion.refuse(flag, "AWS SageMaker Runtime transport has no equivalent")
    if parsed.flag("per_chunk_usage"):
        conversion.refuse(
            "--per-chunk-usage",
            "it adds stream_options.continuous_usage_stats to every chat request and divides inter-token"
            " latency by the server's first-chunk token count, and neither has a counterpart",
        )
    elif parsed.present("per_chunk_usage"):
        conversion.drop("--per-chunk-usage (explicitly disabled; inert)")
    _convert_control_hooks(conversion, parsed)
    for field, flag in (
        ("wait_for_model_timeout", "--wait-for-model-timeout"),
        ("wait_for_model_mode", "--wait-for-model-mode"),
        ("wait_for_model_interval", "--wait-for-model-interval"),
    ):
        if parsed.present(field):
            conversion.drop(f"{flag} (pre-benchmark readiness probe, outside the measured window)")

    # Tokenizer block.
    tokenizer_id = parsed.raw("tokenizer_name")
    if tokenizer_id is not None and _norm(tokenizer_id) == "builtin":
        conversion.refuse(
            "--tokenizer",
            "the builtin tiktoken tokenizer counts lengths in a different vocabulary; no tokenizer backend selector exists",
        )
    if parsed.present("tokenizer_revision") and parsed.raw("tokenizer_revision") != "main":
        conversion.refuse(
            "--tokenizer-revision",
            "no tokenizer revision field exists, and a different revision changes synthetic prompt construction",
        )
    if parsed.flag("apply_chat_template"):
        conversion.refuse(
            "--apply-chat-template",
            "aiperf applies template length compensation to synthetic prompts; data.use_chat_template instead wraps"
            " the prompt on the wire on the completions path and cannot be combined with api.type chat, so neither"
            " path is equivalent",
        )

    ignore_eos = _convert_extra_inputs(conversion, parsed)
    if ignore_eos is None:
        conversion.assume(
            "server.ignore_eos: false is emitted explicitly: inference-perf defaults it to true, while"
            " aiperf sends ignore_eos only when injected via --extra-inputs"
        )
    headers = _convert_headers(conversion, parsed, facts)
    goodput = _convert_goodput(conversion, parsed, facts)

    load_shape = _convert_load(conversion, parsed, facts)
    input_dist, output_dist = _convert_data(conversion, parsed, facts, api_type)

    # The dataset-entry pool must cover the converted request count, since the
    # generated data pool is unique per request and never reused. aiperf sizes
    # the pool itself (_resolve_entries in _converter_dataset.py, the same at both tags):
    # an explicit --num-dataset-entries wins, else an explicit --request-count
    # sizes the pool to itself, else the SyntheticDataset default applies.
    # --num-conversations sits between the two there, but it refuses above.
    entries = parsed.integer("conversation_num_dataset_entries", "--num-dataset-entries")
    explicit_count = parsed.integer("request_count", "--request-count")
    if entries is not None:
        pool_size = entries
    elif explicit_count is not None:
        # _convert_load already raised on a nonpositive --request-count.
        pool_size = explicit_count
    else:
        pool_size = facts.default_num_dataset_entries
    if load_shape is not None:
        if entries is None and explicit_count is not None:
            conversion.assume(
                f"--request-count {explicit_count} sizes aiperf's synthetic entry pool to itself when"
                " --num-dataset-entries is not set (_resolve_entries in _converter_dataset.py), so measured"
                " requests read unique entries; entries can repeat after warmup because the phases share"
                " a sampler, with a prefix added to warmup prompts"
            )
        if pool_size < load_shape.request_count:
            default_note = (
                "" if entries is not None else f" (the untouched default pool is {facts.default_num_dataset_entries})"
            )
            conversion.refuse(
                "--num-dataset-entries",
                f"prompt reuse is not expressible: aiperf samples a pool of {pool_size} unique entries"
                f" across {load_shape.request_count} requests{default_note}, while inference-perf"
                " pre-generates at least one unique prompt per request",
            )
        elif entries is not None:
            conversion.drop("--num-dataset-entries (inert: the pool covers the measured request count)")

    # Session headers ride the multi-turn path; note the default either way.
    if parsed.present("session_header"):
        conversion.assume(
            "--session-header maps to api.session_id_header_key; aiperf's default X-Correlation-ID header"
            " is not replicated when the flag is absent"
        )
    else:
        conversion.no_equivalent(
            "session header: aiperf sends its default X-Correlation-ID header on every request; the"
            " converted run sends no session header"
        )
    affinity = facts.session_affinity_header
    # --session-header naming the affinity header already maps it to api.session_id_header_key.
    if affinity is not None and (parsed.raw("session_header") or "").lower() != affinity.lower():
        conversion.no_equivalent(
            f"{affinity}: aiperf {facts.version} also sends the correlation id under {affinity} on every request"
            " (AIPERF_HTTP_X_SESSION_AFFINITY_FROM_CORRELATION_ID defaults to true), so a session-affinity router"
            f" pins each conversation to one replica. The converted run sends no {affinity} header"
        )

    if parsed.present("api_key"):
        conversion.assume(
            "--api-key is not written: the converted file is meant to be checked in, so set server.api_key"
            " on the run host instead (a missing key fails on the first request and cannot change the"
            " offered workload)"
        )
    if parsed.flag("use_legacy_max_tokens") and api_type == APIType.Chat:
        conversion.assume("--use-legacy-max-tokens matches inference-perf's chat payload, which sends legacy max_tokens")
    elif api_type == APIType.Chat:
        conversion.assume(
            "chat path wire fields differ: aiperf sends max_completion_tokens by default while"
            " inference-perf sends legacy max_tokens; OpenAI-compatible servers treat them the same"
        )

    grace = parsed.floating("benchmark_grace_period", "--benchmark-grace-period")
    if grace is not None and math.isinf(grace):
        conversion.refuse("--benchmark-grace-period", "an infinite grace period is not expressible (the field is finite)")
    elif grace is not None:
        conversion.assume(
            "--benchmark-grace-period maps to load.stage_teardown_grace_seconds, but the measurement"
            " windows differ: aiperf includes grace-period responses in metrics, inference-perf excludes"
            " the teardown window from stage metrics"
        )

    workers = parsed.integer("workers_max", "--workers-max")
    if workers is not None:
        conversion.assume(
            "--workers-max maps to load.num_workers: both cap client parallelism, but aiperf workers are"
            " asyncio services and inference-perf workers are processes; the offered load is defined by"
            " the load model provided the pool covers it"
        )

    seed = parsed.integer("random_seed", "--random-seed")
    if seed is not None:
        conversion.assume(
            f"load.base_seed: {seed} from --random-seed; seeds are tool-local, so this pins reproducibility"
            " of the converted run, not identical prompt text"
        )
    else:
        conversion.assume(
            "no --random-seed given: aiperf uses entropy and inference-perf defaults base_seed to the"
            " current time; both runs are unseeded"
        )

    metrics: Optional[MetricsClientConfig] = None
    scrape_urls = parsed.items("server_metrics")
    if len(scrape_urls) == 1:
        conversion.assume("--server-metrics maps to a prometheus metrics client; scrape cadence and format defaults differ")
        metrics = MetricsClientConfig(type=MetricsClientType.PROMETHEUS, prometheus=PrometheusClientConfig(url=scrape_urls[0]))
    elif len(scrape_urls) > 1:
        conversion.drop("--server-metrics (multiple scrape URLs; only a single prometheus url is expressible)")

    storage: Optional[StorageConfig] = None
    if parsed.present("artifact_directory"):
        artifact_dir = parsed.raw("artifact_directory")
        assert artifact_dir is not None
        conversion.assume(
            "--output-artifact-dir maps to storage.local_storage.path; inference-perf writes its own report"
            " file set there, not aiperf's artifact tree"
        )
        storage = StorageConfig(local_storage=StorageConfigBase(path=artifact_dir))

    _apply_group_defaults(conversion, parsed)

    if conversion.refusals:
        return conversion
    assert api_type is not None and load_shape is not None
    assert input_dist is not None and output_dist is not None and model_name is not None

    api_kwargs: Dict[str, object] = {"type": api_type, "streaming": streaming}
    if headers is not None:
        api_kwargs["headers"] = headers
    if parsed.present("session_header"):
        api_kwargs["session_id_header_key"] = parsed.raw("session_header")

    data_kwargs: Dict[str, object] = {
        "type": DataGenType.Random,
        "input_distribution": input_dist,
        "output_distribution": output_dist,
    }

    load_kwargs: Dict[str, object] = {"type": load_shape.load_type, "stages": [load_shape.stage]}
    if seed is not None:
        load_kwargs["base_seed"] = seed
    timeout = parsed.floating("timeout_seconds", "--request-timeout-seconds")
    if timeout is not None:
        load_kwargs["request_timeout"] = timeout
    if grace is not None and not math.isinf(grace):
        load_kwargs["stage_teardown_grace_seconds"] = grace
    if workers is not None:
        load_kwargs["num_workers"] = workers

    server_kwargs: Dict[str, object] = {
        "base_url": base_url,
        "model_name": model_name,
        "ignore_eos": bool(ignore_eos) if ignore_eos is not None else False,
    }

    tokenizer_kwargs: Dict[str, object] = {
        "pretrained_model_name_or_path": tokenizer_id if tokenizer_id is not None else model_name
    }
    if parsed.flag("trust_remote_code"):
        tokenizer_kwargs["trust_remote_code"] = True

    report: Optional[ReportConfig] = None
    report_kwargs: Dict[str, object] = {}
    if parsed.flag("use_server_token_count"):
        conversion.assume(
            "--use-server-token-count maps to report.request_lifecycle.use_server_output_tokens, the"
            " cross-tool recommendation for comparable token counting"
        )
        report_kwargs["request_lifecycle"] = RequestLifecycleMetricsReportConfig(use_server_output_tokens=True)
    if goodput is not None:
        report_kwargs["goodput"] = goodput
    if report_kwargs:
        report = ReportConfig.model_validate(report_kwargs)

    config_kwargs: Dict[str, object] = {
        "api": APIConfig.model_validate(api_kwargs),
        "data": DataConfig.model_validate(data_kwargs),
        "load": LoadConfig.model_validate(load_kwargs),
        "server": ModelServerClientConfig.model_validate(server_kwargs),
        "tokenizer": CustomTokenizerConfig.model_validate(tokenizer_kwargs),
    }
    if report is not None:
        config_kwargs["report"] = report
    if storage is not None:
        config_kwargs["storage"] = storage
    if metrics is not None:
        config_kwargs["metrics"] = metrics
    conversion.config = Config.model_validate(config_kwargs)
    return conversion
