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
from enum import Enum
from typing import Any, Dict, List, Literal, Optional, Union, cast

from pydantic import BaseModel, Field, field_validator, model_validator

from inference_perf.config.common import Distribution, StrictBaseModel, check_seconds, check_whole_number

# Sentinel for "do not clamp inter-event waits". The replay runtime clamps with
# ``min(event.wait_ms, max_wait_ms)``, so disabling a cap means raising that
# ceiling instead of reinterpreting 0 (which means "no wait at all").
UNCAPPED_WAIT_MS = 2**31 - 1


class TraceFormat(Enum):
    AZURE_PUBLIC_DATASET = "AzurePublicDataset"


class BadToolCallHandling(str, Enum):
    """How to handle a tool-call response whose `function.arguments` is not
    valid JSON.

    Some server-side tool-call parsers (e.g. vLLM's `qwen3_xml`) leak parser
    markers into the `arguments` JSON string at decode time. vLLM still
    returns 200 on the response, but on the *next* turn the chat template's
    `json.loads(arguments)` raises and vLLM returns HTTP 400. Replaying the
    bad bytes verbatim therefore halts the session.

    none
        Default. No mitigation. Bytes propagate; vLLM may HTTP-400 on the
        next turn. Use for benchmarking the upstream bug or for strict
        trace fidelity.

    use_recorded
        When the live model returns malformed `arguments` for a tool_call,
        discard the live response and substitute the recorded assistant
        message at this slot. The recorded `tool_call_id` flows naturally
        into the recorded role:tool successor that follows. The next-turn
        request is structurally identical to a healthy replay: same
        message count, same roles, valid JSON in arguments, matching
        tool_call_id pairs. The next-turn live model never sees its own
        malformed output.

        If the recorded message ALSO has malformed tool_calls (the trace
        was captured from a buggy parser too), the current event is
        hard-failed via _fail_and_notify(); EventFailedError cascades to
        downstream events that await this one's output. Parallel DAG
        branches continue.
    """

    NONE = "none"
    USE_RECORDED = "use_recorded"


class TruncatedOutputHandling(str, Enum):
    """How to handle a predecessor turn the server stopped for length.

    Replay normally bases `max_tokens` on the recording, with separate
    overrides such as `override_tool_call_max_tokens`. This policy does not
    change the budget. A reasoning model can spend it on reasoning and stop with
    `finish_reason: "length"` before producing the shape the recording had:
    no visible text, or no tool call where the recording made one. That turn
    would otherwise enter the successor's history as-is, leaving a recorded
    `role: tool` result answering a call that was never made, or an empty
    assistant turn where the recording had a full answer.

    none
        Default. No mitigation. The truncated message enters the next
        turn's history unchanged. Use for strict trace fidelity.

    use_recorded
        When the live turn was length-stopped and lacks the recorded shape,
        discard it and substitute the recorded assistant message at this
        slot. The recorded `tool_call_id`s line up with the recorded
        `role: tool` successor, so the next request is structurally valid
        and no ID rewrite is needed.

    fail
        Fail the session with cause `truncated_output`. The successor is not
        sent and unstarted events are skipped, including parallel branches.
    """

    NONE = "none"
    USE_RECORDED = "use_recorded"
    FAIL = "fail"


class ToolChoiceMode(str, Enum):
    """Whether replay injects a `tool_choice` policy on recorded tool-call turns.

    A replayed session is a graph: the successor turn already holds the
    `role: "tool"` messages that answer this turn's calls. If the live model
    replies in prose where the recording called a tool, those recorded results
    answer nothing, so replay forces a call by default.

    force_recorded
        Default. Inject a tool_choice derived from the recording: the exact
        function when the recorded turn made a single call whose name is in
        this turn's tool list, otherwise `"required"`.

        Caveat: vLLM compiles `"required"` into an unbounded array schema
        (`minItems: 1`, no `maxItems`), so nothing forces the model to stop
        after one call and it may repeat the same call until `max_tokens`.
        See kubernetes-sigs/inference-perf#772 and vllm-project/vllm#50399.

    as_recorded
        Inject nothing. Traces do not carry a tool_choice, so the request goes
        out without one, which the OpenAI spec reads as `auto` alongside
        `tools`. The model decides, at the cost of turns where it answers in
        prose and the recorded tool results no longer line up.
    """

    FORCE_RECORDED = "force_recorded"
    AS_RECORDED = "as_recorded"


class TraceConfig(StrictBaseModel):
    file: str = Field(description="Path to the trace file to replay.")
    format: TraceFormat = Field(default=TraceFormat.AZURE_PUBLIC_DATASET, description="Format of the trace file.")


class ConversationReplayConfig(StrictBaseModel):
    """Configuration for conversation replay data generator.

    Generates synthetic multi-turn conversations in-memory from configurable
    distributions. Each conversation has a two-part system prompt (shared prefix
    + dynamic per-conversation suffix) and a sequence of user/assistant turns
    with independently sampled input/output token lengths.
    """

    seed: int = Field(42, description="Random seed for deterministic generation")
    num_conversations: int = Field(200, gt=0, description="Number of conversation blueprints to generate")
    shared_system_prompt_len: int = Field(8359, ge=0, description="Fixed shared system prompt length in tokens")
    dynamic_system_prompt_len: Optional[Union[Distribution, str]] = Field(
        None, description="Per-conversation dynamic system prompt length distribution. At least 0."
    )
    turns_per_conversation: Optional[Union[Distribution, str]] = Field(
        None, description="Number of turns per conversation distribution. At least 1."
    )
    input_tokens_per_turn: Optional[Union[Distribution, str]] = Field(
        None, description="Input tokens per turn distribution. At least 1."
    )
    output_tokens_per_turn: Optional[Union[Distribution, str]] = Field(
        None, description="Output tokens per turn distribution. At least 1."
    )
    tool_call_latency_sec: Optional[Union[Distribution, str]] = Field(
        None,
        description=(
            "Per-turn tool execution latency distribution in seconds. "
            "When set, each turn sleeps for the sampled duration after model "
            "inference completes and before the next turn begins, simulating "
            "tool call round-trips. The sleep holds the session lock so the "
            "GPU is free to serve other concurrent conversations — correctly "
            "modelling offline agentic workloads. Omit for pure GPU throughput "
            "measurement. Values are in seconds; min/max are whole seconds, "
            "mean/std_dev may be fractional. At least 0."
        ),
    )
    max_model_len: Optional[int] = Field(None, description="Maximum model context length in tokens")

    # an expression string is checked when the config loads; sampling sites build their own Expression
    @field_validator("dynamic_system_prompt_len", mode="after")
    @classmethod
    def validate_counts(cls, value: Optional[Union[Distribution, str]]) -> Optional[Union[Distribution, str]]:
        check_whole_number(value, 0)
        return value

    @field_validator("turns_per_conversation", "input_tokens_per_turn", "output_tokens_per_turn", mode="after")
    @classmethod
    def validate_positive_counts(cls, value: Optional[Union[Distribution, str]]) -> Optional[Union[Distribution, str]]:
        check_whole_number(value, 1)
        return value

    @field_validator("tool_call_latency_sec", mode="after")
    @classmethod
    def validate_seconds(cls, value: Optional[Union[Distribution, str]]) -> Optional[Union[Distribution, str]]:
        check_seconds(value)
        return value


class SessionReplayConfig(StrictBaseModel):
    """Base configuration for session replay data generators."""

    # Model configuration
    use_static_model: bool = Field(False, description="Use a single static model for all requests")
    static_model_name: str = Field("", description="Static model name (required if use_static_model=True)")
    model_mapping: Optional[Dict[str, str]] = Field(None, description="Map recorded model names to target models")

    # Request configuration
    default_max_tokens: int = Field(1000, gt=0, description="Default max_tokens if not specified in trace")
    override_tool_call_max_tokens: bool = Field(
        True,
        description="Add tiered headroom to recorded tool-call max_tokens",
    )
    tool_choice_mode: ToolChoiceMode = Field(
        ToolChoiceMode.FORCE_RECORDED,
        description=(
            "Whether to inject a tool_choice policy on recorded tool-call turns. "
            "'force_recorded' (default) forces the recorded function, or 'required' when "
            "the recorded turn made several calls or named a tool absent from this turn's "
            "list. 'as_recorded' injects nothing, leaving the choice to the model, at the "
            "cost of turns where it answers in prose and the recorded tool results no "
            "longer match."
        ),
    )

    # KV-cache invalidation
    inject_random_session_id: bool = Field(
        False, description="Inject random string into unique segments to invalidate KV-cache between sessions"
    )

    # Session duplication
    duplicate_sessions_target: Optional[int] = Field(
        None,
        gt=0,
        description="Target number of sessions to reach by duplicating existing sessions. If None, no duplication occurs.",
    )

    # Timing
    max_wait_ms: int = Field(
        15000,
        ge=0,
        description="Maximum inter-event wait time in milliseconds. Caps the delay between predecessor completion and event dispatch to avoid reproducing unusually long tool/agent execution times from the original trace.",
    )
    predecessor_wait_timeout_sec: float = Field(
        3600.0,
        ge=0,
        description=(
            "Seconds to wait for predecessor events to complete before failing. "
            "0 waits indefinitely; use with care because a genuinely stuck predecessor "
            "will then never time out and successors will wait forever."
        ),
    )

    # Error handling
    include_errors: bool = Field(True, description="Include spans with error status")
    skip_invalid_files: bool = Field(False, description="Skip invalid trace files instead of failing")

    # Client-side mitigation for server-side tool-call parser bugs (e.g.
    # vLLM's `qwen3_xml` leaking closing XML markers into the JSON `arguments`
    # string at decode time). The default `none` preserves upstream behavior
    # (the bug reproduces). `use_recorded` substitutes the recorded
    # assistant message at the affected slot. See BadToolCallHandling.
    bad_tool_call_handling: BadToolCallHandling = Field(
        BadToolCallHandling.NONE,
        description=(
            "How to handle tool_calls whose function.arguments is not valid "
            "JSON. none (default): no mitigation, bytes propagate and vLLM "
            "may return HTTP 400 on the next turn. use_recorded: discard "
            "the live response and substitute the recorded assistant "
            "message at the affected slot; the recorded tool_call_id flows "
            "into the recorded role:tool successor unchanged."
        ),
    )

    @model_validator(mode="after")
    def validate_static_model(self) -> "SessionReplayConfig":
        # Validate static model configuration
        if self.use_static_model and not self.static_model_name:
            raise ValueError("static_model_name is required when use_static_model=True")
        if not self.use_static_model and self.static_model_name and not self.model_mapping:
            raise ValueError("Either use_static_model must be True or model_mapping must be provided")
        return self


class TraceReplayConfig(SessionReplayConfig):
    """What every recorded trace takes, whatever its format: where the rows
    are, which sessions are kept, and how recorded gaps are replayed. A
    format's own block extends this with the settings only it has."""

    trace_directory: Optional[str] = Field(None, description="Directory containing the trace files")
    trace_files: Optional[List[str]] = Field(None, description="List of paths to specific trace files")
    hf_dataset_path: Optional[Union[str, Dict[str, object]]] = Field(
        None,
        description=(
            "HuggingFace dataset path. Can be:\n"
            "  - String: 'username/dataset-name'\n"
            "  - Dict: {'path': 'username/dataset-name', 'revision': 'main', 'split': 'train'}\n"
            "Any extra keys in the dict are passed as kwargs to datasets.load_dataset()."
        ),
    )
    filter: Optional[str] = Field(
        None,
        description=(
            "Lambda expression to filter sessions. Applied uniformly to all data sources.\n"
            "Receives the session's summary as a dict: its session_id plus the aggregates\n"
            "the format derives (for TraceLab: max_tokens, total_tokens and num_rounds).\n"
            "Example: \"lambda x: x['max_tokens'] < 262144\"\n"
            "Security: Filter expressions use eval() and should only contain trusted input."
        ),
    )
    num_dataset_entries: Optional[int] = Field(
        None,
        description=(
            "Max number of sessions to load, applied to every source. Reading stops once this many "
            "sessions pass the filter. Null loads every session."
        ),
    )
    trace_idle_gap_cap_seconds: Optional[float] = Field(
        None,
        description=(
            "Cap recorded gaps between the requests of a session, in seconds. Null or <= 0 leaves them to max_wait_ms alone."
        ),
    )
    ignore_trace_delays: bool = Field(
        False,
        description=(
            "Ignore delays from original trace and run back-to-back. Overrides "
            "trace_idle_gap_cap_seconds: every inter-round gap is set to zero."
        ),
    )

    @model_validator(mode="after")
    def validate_trace_sources(self) -> "TraceReplayConfig":
        # Validate that exactly one of trace_directory, trace_files, or hf_dataset_path is provided
        sources_provided = sum(
            [
                self.trace_directory is not None,
                self.trace_files is not None,
                self.hf_dataset_path is not None,
            ]
        )

        if sources_provided == 0:
            raise ValueError("Either trace_directory, trace_files, or hf_dataset_path must be provided")
        if sources_provided > 1:
            raise ValueError(
                "Cannot specify multiple trace sources; choose one of: trace_directory, trace_files, or hf_dataset_path"
            )
        return self


class OTelTraceReplayConfig(SessionReplayConfig):
    """Configuration for OTel trace replay data generator."""

    trace_directory: Optional[str] = Field(None, description="Directory containing OTel JSON trace files")
    trace_files: Optional[List[str]] = Field(None, description="List of paths to specific OTel JSON trace files")
    hf_dataset_path: Optional[Union[str, Dict[str, Any]]] = Field(
        None,
        description=(
            "HuggingFace dataset path. Can be:\n"
            "  - String: 'username/dataset-name'\n"
            "  - Dict: {'path': 'username/dataset-name', 'revision': 'main', 'split': 'train'}\n"
            "Any extra keys in the dict are passed as kwargs to datasets.load_dataset()."
        ),
    )
    filter: Optional[str] = Field(
        None,
        description=(
            "Lambda expression to filter trace records. Applied uniformly to all data sources.\n"
            "Example: \"lambda x: x['benchmark'] == 'gsm8k'\" or \"lambda x: 'spans' in x and len(x['spans']) > 5\"\n"
            "Security: Filter expressions use eval() and should only contain trusted input."
        ),
    )
    disable_output_substitution: bool = Field(
        False,
        description=(
            "When True, replay each call with its recorded assistant output "
            "(text and tool calls) instead of substituting the live output from "
            "predecessor calls. Dependency timing (waiting for predecessors) is "
            "still enforced. Default False preserves faithful live-output replay."
        ),
    )
    truncated_output_handling: TruncatedOutputHandling = Field(
        TruncatedOutputHandling.NONE,
        description=(
            "How to handle a predecessor turn stopped for length "
            "(finish_reason 'length', Anthropic stop_reason 'max_tokens') "
            "whose live message lacks the recorded shape: a recorded tool "
            "call and no live tool call, or recorded text and no live "
            "content. none (default): keep the live message. use_recorded: "
            "substitute the recorded assistant message at the affected slot, "
            "keeping the recorded tool_call_id linkage intact. fail: fail "
            "the session with cause truncated_output. Malformed tool-call "
            "arguments are handled separately by bad_tool_call_handling."
        ),
    )
    attribute_to_header_map: Optional[Dict[str, str]] = Field(None, description="Map OTel span attributes to HTTP headers")
    attribute_to_label_map: Optional[Dict[str, str]] = Field(
        None, description="Map OTel span attributes to metrics reporting labels"
    )
    # Only OTel traces can record the effort: native spans carry
    # gen_ai.request.reasoning_effort, and the wire captures this config
    # replays record it as reasoning_effort, reasoning.effort or
    # output_config.effort. The other replay sources have nothing to forward,
    # so the knob lives here instead of on SessionReplayConfig.
    replay_request_params: List[Literal["reasoning_effort"]] = Field(
        default_factory=list,
        description="Recorded request parameters to replay when supported by the target API. Empty preserves default payloads.",
    )
    remote_cache_dir: Optional[str] = Field(
        None,
        description=(
            "Local directory caching traces read from s3:// entries (compressed, as stored). "
            "Defaults to <system temp dir>/inference-perf-<user>/trace-cache; in Kubernetes, point it at an emptyDir."
        ),
    )
    remote_cache_max_gb: float = Field(
        10.0,
        ge=0,
        description=(
            "Disk budget in GB for remote_cache_dir, enforced by least-recently-used eviction. When every "
            "matched object fits, all are downloaded before the run; otherwise upcoming sessions are "
            "downloaded ahead. A running session keeps its trace until it ends, so many concurrent "
            "sessions can exceed the budget by their own files. 0 keeps only running sessions' traces."
        ),
    )

    @model_validator(mode="after")
    def validate_remote_entries(self) -> "OTelTraceReplayConfig":
        for entry in [self.trace_directory or "", *(self.trace_files or [])]:
            if entry.startswith("s3://") and not entry[len("s3://") :].split("/", 1)[0]:
                raise ValueError(f"S3 URI is missing a bucket: {entry}")
        return self

    @model_validator(mode="after")
    def validate_trace_sources(self) -> "OTelTraceReplayConfig":
        # Validate that exactly one of trace_directory, trace_files, or hf_dataset_path is provided
        sources_provided = sum(
            [
                self.trace_directory is not None,
                self.trace_files is not None,
                self.hf_dataset_path is not None,
            ]
        )

        if sources_provided == 0:
            raise ValueError("Either trace_directory, trace_files, or hf_dataset_path must be provided")
        if sources_provided > 1:
            raise ValueError(
                "Cannot specify multiple trace sources; choose one of: trace_directory, trace_files, or hf_dataset_path"
            )
        return self

    @model_validator(mode="after")
    def validate_output_substitution(self) -> "OTelTraceReplayConfig":
        # disable_output_substitution sends recorded assistant outputs verbatim.
        # Random session-ID injection (via inject_random_session_id or session
        # duplication) rewrites 'unique' segments, which runs the substitution
        # pass that also replaces 'output'/'shared' segments with live predecessor
        # output — the exact behavior disable_output_substitution asks to turn off.
        # The two settings contradict, so reject the combination up front rather
        # than silently substituting anyway.
        if self.disable_output_substitution:
            conflicting = []
            if self.inject_random_session_id:
                conflicting.append("inject_random_session_id")
            if self.duplicate_sessions_target is not None:
                conflicting.append("duplicate_sessions_target")
            if conflicting:
                raise ValueError(
                    "disable_output_substitution=True cannot be combined with "
                    f"{' or '.join(conflicting)}: those options trigger random "
                    "session-ID injection, which substitutes live predecessor "
                    "output into output/shared segments — the opposite of replaying "
                    "recorded outputs as-is. Disable "
                    f"{' and '.join(conflicting)} to replay recorded outputs, or "
                    "set disable_output_substitution=False to allow substitution."
                )
        return self


class WekaTraceReplayConfig(SessionReplayConfig):
    """Configuration for Weka trace replay data generator."""

    separate_subagent_session_ids: bool = Field(
        False,
        description=(
            "Give each subagent stream its own request session ID, shaped as "
            "<parent_id>::sa:<agent_id>:s<stream_index>. Parent IDs stay unchanged. "
            "Defaults to False so all requests in a trace share the parent ID."
        ),
    )
    trace_directory: Optional[str] = Field(None, description="Directory containing Weka JSON trace files")
    trace_files: Optional[List[str]] = Field(None, description="List of paths to specific Weka JSON trace files")
    hf_dataset_path: Optional[Union[str, Dict[str, Any]]] = Field(
        None,
        description=(
            "HuggingFace dataset path. Can be:\n"
            "  - String: 'username/dataset-name'\n"
            "  - Dict: {'path': 'username/dataset-name', 'revision': 'main', 'split': 'train'}\n"
            "Any extra keys in the dict are passed as kwargs to datasets.load_dataset()."
        ),
    )
    filter: Optional[str] = Field(
        None,
        description=(
            "Lambda expression to filter traces. Applied uniformly to all data sources.\n"
            "Receives the trace dict plus derived aggregates: max_tokens (largest\n"
            "single-request input+output), total_tokens, and num_turns, which counts\n"
            "flattened requests, so a subagent making three calls contributes three.\n"
            "Example: \"lambda x: x['max_tokens'] < 262144\"\n"
            "Security: Filter expressions use eval() and should only contain trusted input."
        ),
    )
    trace_idle_gap_cap_seconds: float = Field(60.0, description="Cap idle timing gaps between turns in seconds")
    ignore_trace_delays: bool = Field(False, description="Ignore delays/delays from original trace and run back-to-back")
    use_think_time_only: bool = Field(False, description="Only use think_time attribute instead of timestamps")
    default_block_size: int = Field(64, description="Default block size if not specified in trace")
    num_dataset_entries: int = Field(100, description="Max number of dataset traces to load from HuggingFace")
    datagen_workers: Optional[int] = Field(
        None,
        ge=1,
        description=(
            "Number of processes used to reconstruct trace sessions during data generation. "
            "Defaults to the number of CPUs available to the process (the minimum of the "
            "scheduling affinity and the cgroup CPU quota), capped at the trace count. "
            "Set to 1 to disable multiprocessing. Parallel building requires Linux; other "
            "platforms build serially. Output is deterministic and identical regardless "
            "of this value."
        ),
    )

    @model_validator(mode="after")
    def validate_trace_sources(self) -> "WekaTraceReplayConfig":
        # Validate that exactly one of trace_directory, trace_files, or hf_dataset_path is provided
        sources_provided = sum(
            [
                self.trace_directory is not None,
                self.trace_files is not None,
                self.hf_dataset_path is not None,
            ]
        )

        if sources_provided == 0:
            raise ValueError("Either trace_directory, trace_files, or hf_dataset_path must be provided")
        if sources_provided > 1:
            raise ValueError(
                "Cannot specify multiple trace sources; choose one of: trace_directory, trace_files, or hf_dataset_path"
            )
        return self


class TraceLabTraceReplayConfig(SessionReplayConfig):
    """Configuration for TraceLab trace replay data generator.

    Replays UW TraceLab coding-agent traces (Claude Code / Codex), where each
    JSONL row is one LLM invocation with serving-relevant token accounting
    (``input_tokens_total`` / ``prefix_tokens`` / ``newly_append_tokens`` /
    ``output_tokens``), tool-call metadata, and timing. See
    https://tracelab.cs.washington.edu and https://arxiv.org/abs/2606.30560.
    """

    trace_directory: Optional[str] = Field(None, description="Directory containing TraceLab JSONL trace files")
    trace_files: Optional[List[str]] = Field(None, description="List of paths to specific TraceLab JSONL trace files")
    hf_dataset_path: Optional[Union[str, Dict[str, object]]] = Field(
        None,
        description=(
            "HuggingFace dataset path. Can be:\n"
            "  - String: 'username/dataset-name'\n"
            "  - Dict: {'path': 'username/dataset-name', 'revision': 'main', 'split': 'train'}\n"
            "Any extra keys in the dict are passed as kwargs to datasets.load_dataset()."
        ),
    )
    filter: Optional[str] = Field(
        None,
        description=(
            "Lambda expression to filter sessions. Applied uniformly to all data sources.\n"
            "Receives the session dict plus derived aggregates: max_tokens (largest\n"
            "single-round input+output), total_tokens, and num_rounds.\n"
            "Example: \"lambda x: x['max_tokens'] < 262144\"\n"
            "Security: Filter expressions use eval() and should only contain trusted input."
        ),
    )
    num_dataset_entries: int = Field(
        100,
        description=(
            "Max number of sessions to load, applied to every source (local files and HuggingFace). "
            "Reading stops once this many sessions pass the filter, so a small benchmark does not "
            "materialize the full corpus."
        ),
    )
    trace_idle_gap_cap_seconds: Optional[float] = Field(
        60.0,
        description=(
            "Cap idle timing gaps between rounds in seconds. Null or <= 0 disables the cap, "
            "which replays the recorded think time verbatim (useful for KV-cache TTL/eviction "
            "benchmarks). The runtime clamps every event wait to max_wait_ms, so when "
            "max_wait_ms is left unset it is raised to match this cap."
        ),
    )
    ignore_trace_delays: bool = Field(
        False,
        description=(
            "Ignore delays from original trace and run back-to-back. Overrides "
            "trace_idle_gap_cap_seconds: every inter-round gap is set to zero."
        ),
    )

    @model_validator(mode="after")
    def validate_trace_sources(self) -> "TraceLabTraceReplayConfig":
        # Validate that exactly one of trace_directory, trace_files, or hf_dataset_path is provided
        sources_provided = sum(
            [
                self.trace_directory is not None,
                self.trace_files is not None,
                self.hf_dataset_path is not None,
            ]
        )

        if sources_provided == 0:
            raise ValueError("Either trace_directory, trace_files, or hf_dataset_path must be provided")
        if sources_provided > 1:
            raise ValueError(
                "Cannot specify multiple trace sources; choose one of: trace_directory, trace_files, or hf_dataset_path"
            )

        # Reconcile the two timing knobs. ReplayGraphSessionGeneratorBase
        # clamps every event wait to max_wait_ms, whose default (15s) would
        # silently truncate the 60s gap cap (or any larger explicit cap).
        if "max_wait_ms" not in self.model_fields_set:
            if self.trace_idle_gap_cap_seconds is not None and self.trace_idle_gap_cap_seconds > 0:
                self.max_wait_ms = max(self.max_wait_ms, int(self.trace_idle_gap_cap_seconds * 1000.0))
            else:
                # Uncapped: raise the runtime clamp out of the way instead of
                # reinterpreting max_wait_ms=0 (which other replay types use to
                # mean "no waiting at all").
                self.max_wait_ms = UNCAPPED_WAIT_MS
        return self


class ContextCompactionConfig(BaseModel):
    """Context compaction policy: model long-horizon agents that COMPACT
    instead of growing the transcript forever.

    When present, and a round's accumulated principal input (message content +
    advertised tool catalog) would cross `trigger_tokens`, the NEXT round starts
    fresh: a `target_tokens`-sized summary block replaces the grown transcript
    instead of re-injecting it — a sharp prefill drop + KV-prefix reset that pure
    growth can't produce. Omit the whole block to never compact (pure growth).
    Both fields are required when the block is present.
    """

    trigger_tokens: Union[Distribution, str] = Field(
        ...,
        description=(
            "When a round's accumulated principal input (message content + advertised tool "
            "catalog) would cross this many tokens, the NEXT round starts fresh with a "
            "summary block replacing the grown transcript. Sampled per session. At least 1."
        ),
    )
    target_tokens: Union[Distribution, str] = Field(
        ...,
        description=(
            "Size (tokens) of the summary block that replaces the transcript on compaction. "
            "Sampled per session. Set it to the size you want the post-compaction context to "
            "have -- typically a fraction of the trigger (a real compaction reduces a bloated "
            "window to ~20-40% of its size). At least 1."
        ),
    )

    @field_validator("trigger_tokens", "target_tokens", mode="after")
    @classmethod
    def validate_positive_counts(cls, value: Union[Distribution, str]) -> Union[Distribution, str]:
        check_whole_number(value, 1)
        return value


class ThemeSpec(BaseModel):
    """Explicit per-theme entry in `theme_mix`: `{weight: W}`. A bare float in
    `theme_mix` is also accepted and is equivalent to `{weight: <float>}`. The
    block form leaves room for future per-theme overrides."""

    weight: float = Field(..., ge=0.0, description="Relative sampling weight for this theme")


class SyntheticAgenticConfig(SessionReplayConfig):
    """Procedural multi-agent agentic session generation."""

    # Required: load volume + per-turn token sizing (these drive the load, so the user
    # must choose them; there is no neutral default token profile).
    num_sessions: int = Field(..., gt=0, description="Number of sessions (load volume)")
    input_tokens_per_turn: Union[Distribution, str] = Field(..., description="per-turn input tokens. At least 1.")
    output_tokens_per_turn: Union[Distribution, str] = Field(
        ..., description="per-turn output tokens (plain-text turns). At least 1."
    )

    # Structural/content shape: sensible defaults, override to shape the workload.
    turns_per_session: Union[Distribution, str] = Field(
        default_factory=lambda: Distribution(type="fixed", mean=1),
        description="N user turns to the root agent (each triggers one agent run); default 1 = autonomous single-turn. At least 1.",
    )
    fanout_probability: float = Field(
        0.0,
        ge=0.0,
        le=1.0,
        description=(
            "Probability an agent spawns sub-agents (instead of just answering), rolled fresh for "
            "each of the root's turns and once for each sub-agent. Default 0 = single-agent; 1 = always "
            "spawn (full tree to max_depth)."
        ),
    )
    theme_mix: Dict[str, Union[float, ThemeSpec]] = Field(
        default_factory=lambda: cast(
            Dict[str, Union[float, ThemeSpec]],
            {
                "generic": ThemeSpec(weight=0.25),
                "db2_latency_incident": ThemeSpec(weight=0.25),
                "research_rag": ThemeSpec(weight=0.25),
                "code_change_task": ThemeSpec(weight=0.25),
            },
        ),
        description=(
            "theme name -> weight. Preferred form is an explicit block, `{name: {weight: W}}`; "
            "a bare float `{name: W}` is also accepted for brevity. Default is an equal mix of the "
            "four built-in themes. Use theme_weights() to read normalized {name: float}."
        ),
    )

    def theme_weights(self) -> Dict[str, float]:
        """Normalize theme_mix (bare-float or {weight: ...} block) to {name: float}."""
        return {name: (spec.weight if isinstance(spec, ThemeSpec) else float(spec)) for name, spec in self.theme_mix.items()}

    # Defaulted
    seed: int = Field(42, description="Base seed for stable per-session RNG")
    shared_system_prompt_len: int = Field(
        1000,
        ge=0,
        description=(
            "Tokens of a fixed system-prompt head that opens EVERY agent call (the standing "
            "'system head' real agents carry: tool instructions, policies). Defaults to 1000 "
            "because virtually every agentic flow ships a non-trivial system prompt; set 0 only "
            "for a deliberately head-less baseline."
        ),
    )
    tool_loop_depth: Optional[Union[Distribution, str]] = Field(
        None,
        description=(
            "How many times an agent goes around its tool loop before answering -- each iteration "
            "is a model call that emits a tool call and gets a result. 0 = answer directly (no tool "
            "loop). Then the agent makes one more model call for its final answer, so total model "
            "calls = this value + 1. Drawn fresh for each of the root's turns, and once for each "
            "sub-agent. Fallback fixed 2. At least 0."
        ),
    )
    sub_agents_per_spawn: Optional[Union[Distribution, str]] = Field(
        None, description="K children per spawn (fallback uniform 2-4). At least 0."
    )
    max_depth: int = Field(2, ge=0, description="Hard recursion terminator")
    max_events_per_session: int = Field(64, gt=0, description="Self-limiting event budget")
    tool_catalog_size_per_agent: Optional[Union[Distribution, str]] = Field(
        None, description="advertised tool-catalog size per agent (fallback fixed 8). At least 0."
    )
    parallel_tool_calls_per_step: Optional[Union[Distribution, str]] = Field(
        None, description="parallel tool calls emitted in one step's tool round (fallback fixed 1). At least 0."
    )
    tool_call_latency_sec: Optional[Union[Distribution, str]] = Field(
        None,
        description=(
            "Pause between an agent's steps, in seconds, modelling how long a tool takes "
            "to run (the tool round-trip). Held as an offline wait that frees the GPU. "
            "Omit to use the default (fixed 1s). At least 0."
        ),
    )
    user_think_time_sec: Optional[Union[Distribution, str]] = Field(
        None,
        description=(
            "Pause before each follow-up turn (turns 2..N), in seconds, modelling the user's "
            "read/think/reply time. Omit to use the default (fixed 10s). At least 0."
        ),
    )
    max_model_len: Optional[int] = Field(
        None,
        description=(
            "Fail-fast context-length ceiling (tokens). When set, a config whose single largest "
            "request -- worst-case inputs (system head + tool catalog + accumulated turns + tool "
            "loop) plus the output to generate -- would exceed this is rejected at load, instead "
            "of 400-ing mid-run. Uses each distribution's clip ceiling (`max`) as the worst case. "
            "Excludes the model's per-message chat-template wrapper (~10-15 tok/msg), so set this "
            "at or a little below your model's true window. Omit to skip the check."
        ),
    )

    # Context compaction: omit to never compact (pure growth). When set,
    # both trigger_tokens and target_tokens are required (enforced by the submodel).
    context_compaction: Optional[ContextCompactionConfig] = Field(
        None,
        description=(
            "Context compaction policy. When set, a round whose accumulated input crosses "
            "trigger_tokens is followed by a fresh round whose grown transcript is replaced "
            "by a target_tokens-sized summary block. Omit for pure growth (no compaction)."
        ),
    )

    # Inherited from SessionReplayConfig but inert for synthetic generation: pinned
    # so a synthetic config can't accidentally enable trace-replay-only behavior.
    inject_random_session_id: bool = Field(
        False,
        frozen=True,
        description=(
            "Not applicable to synthetic generation (pinned False): sessions are already "
            "generated with distinct content per session index, so there is no recorded "
            "session ID to randomize."
        ),
    )
    duplicate_sessions_target: Optional[int] = Field(
        None,
        frozen=True,
        description=(
            "Not applicable to synthetic generation (pinned None): raise num_sessions to "
            "generate more sessions instead of duplicating existing ones."
        ),
    )
    override_tool_call_max_tokens: bool = Field(
        False,
        description=(
            "Add tiered headroom to the generated tool call's own max_tokens. Defaults False "
            "here (unlike trace replay) because the generator sizes each tool call itself, so "
            "the generated length is already correct for this model."
        ),
    )
    skip_invalid_files: bool = Field(
        False,
        frozen=True,
        description=(
            "Not applicable to synthetic generation (pinned False): sessions are generated "
            "in-memory, not loaded from trace files, so there are no invalid files to skip."
        ),
    )
    include_errors: bool = Field(
        True,
        frozen=True,
        description=(
            "Not applicable to synthetic generation (pinned True): this filters recorded spans "
            "by error status when building a replay graph from a trace file; synthetic sessions "
            "have no recorded spans to filter."
        ),
    )

    # an expression string is checked when the config loads; sampling sites build their own Expression
    @field_validator("input_tokens_per_turn", "output_tokens_per_turn", "turns_per_session", mode="after")
    @classmethod
    def validate_positive_counts(cls, value: Optional[Union[Distribution, str]]) -> Optional[Union[Distribution, str]]:
        check_whole_number(value, 1)
        return value

    @field_validator(
        "tool_loop_depth", "sub_agents_per_spawn", "tool_catalog_size_per_agent", "parallel_tool_calls_per_step", mode="after"
    )
    @classmethod
    def validate_counts(cls, value: Optional[Union[Distribution, str]]) -> Optional[Union[Distribution, str]]:
        check_whole_number(value, 0)
        return value

    @field_validator("tool_call_latency_sec", "user_think_time_sec", mode="after")
    @classmethod
    def validate_seconds(cls, value: Optional[Union[Distribution, str]]) -> Optional[Union[Distribution, str]]:
        check_seconds(value)
        return value

    @model_validator(mode="after")
    def validate_pinned_replay_fields(self) -> "SyntheticAgenticConfig":
        # frozen=True only blocks assignment AFTER construction; Pydantic still
        # accepts a non-default value passed to the constructor (e.g. loaded
        # from YAML). Reject that explicitly so these fields stay pinned to the
        # values documented above for synthetic generation.
        if self.inject_random_session_id is not False:
            raise ValueError(
                "inject_random_session_id is pinned to False for synthetic_agentic: sessions are "
                "already generated with distinct content per session index, so there is no recorded "
                "session ID to randomize."
            )
        if self.duplicate_sessions_target is not None:
            raise ValueError(
                "duplicate_sessions_target is pinned to None for synthetic_agentic: raise num_sessions "
                "to generate more sessions instead of duplicating existing ones."
            )
        if self.skip_invalid_files is not False:
            raise ValueError(
                "skip_invalid_files is pinned to False for synthetic_agentic: sessions are generated "
                "in-memory, not loaded from trace files, so there are no invalid files to skip."
            )
        if self.include_errors is not True:
            raise ValueError(
                "include_errors is pinned to True for synthetic_agentic: this filters recorded spans "
                "by error status when building a replay graph from a trace file; synthetic sessions "
                "have no recorded spans to filter."
            )
        return self

    @model_validator(mode="after")
    def validate_theme_mix(self) -> "SyntheticAgenticConfig":
        if not self.theme_mix:
            raise ValueError("theme_mix must be non-empty (at least one theme name -> weight)")
        weights = self.theme_weights()  # normalizes bare-float and {weight: ...} forms
        if any(w < 0 for w in weights.values()):
            raise ValueError(f"theme_mix weights must all be >= 0, got: {weights}")
        if sum(weights.values()) <= 0:
            raise ValueError(f"theme_mix weights must sum to a positive value (at least one weight > 0), got: {weights}")
        return self

    @model_validator(mode="after")
    def validate_max_model_len(self) -> "SyntheticAgenticConfig":
        # Fail-fast context-length ceiling. Reject a config whose single
        # LARGEST request would exceed the model's window, so it fails at load
        # instead of 400-ing deep inside a live run. We model the whole final
        # message (all inputs + the output we must still generate), not just a
        # bare turn, because the naive one-turn check happily passes configs
        # (e.g. a 487-tool catalog) that then overrun live.
        #
        # Worst-case sizing per distribution. The sampler HARD-CLIPS every draw
        # to [min, max] (sample_from_distribution), so the realized value never
        # exceeds `max` -- for fixed it is exactly `mean` (max is ignored). We
        # therefore take the worst case as `max` for every distribution EXCEPT
        # fixed (which uses `mean`). This matters because Distribution's unset
        # fields carry stale defaults (`mean` defaults to 512, `max` to 1024),
        # and only the field a given type actually samples from is meaningful:
        # a uniform ignores `mean`, a fixed ignores `max`. Reading the wrong one
        # would inject a bogus 512/1024 into the projection. None-valued optional
        # knobs fall back to the SAME fixed defaults the generator uses (matched
        # by value, not import, to avoid a config -> datagen circular import).
        if self.max_model_len is None:
            return self

        import math

        from inference_perf.utils.numeric.distribution import value_ceiling

        def _hi(dist: Optional[Union[Distribution, str]], fallback_fixed_mean: float) -> int:
            # Worst-case value a knob can contribute. None => the generator's
            # fixed fallback (its `mean`). fixed => its `mean`. All other types
            # are clipped to `max`, so `max` is the true achievable ceiling. An
            # expression string contributes its provable upper bound, and one
            # without a finite bound can't be budgeted at all.
            if dist is None:
                return int(math.ceil(fallback_fixed_mean))
            ceiling = value_ceiling(dist)
            if ceiling is None or math.isinf(ceiling):
                raise ValueError(
                    f"{dist!r} has no provable upper bound, so the peak request can't be checked against "
                    f"max_model_len ({self.max_model_len}). Bound it, e.g. 'Min({dist}, N)', or unset max_model_len."
                )
            return int(math.ceil(ceiling))

        # ~380 tok per advertised tool: real serialized theme tool schemas
        # (name + description + JSON-Schema params) measure ~235-376 tok each
        # across the built-in themes; 380 is the rounded-up ceiling so the
        # estimate over-, never under-, counts the catalog.
        CATALOG_TOKENS_PER_TOOL = 380

        head = self.shared_system_prompt_len
        # input/output tokens are required fields (never None), so their fallback
        # is unreachable -- passed as 0 to make that explicit.
        in_hi = _hi(self.input_tokens_per_turn, 0)
        out_hi = _hi(self.output_tokens_per_turn, 0)
        turns_hi = _hi(self.turns_per_session, 1)
        k_hi = max(0, _hi(self.tool_loop_depth, 2))  # generator _FB_STEPS = fixed 2
        par_hi = max(1, _hi(self.parallel_tool_calls_per_step, 1))  # _FB_PARALLEL = fixed 1
        catalog = _hi(self.tool_catalog_size_per_agent, 8) * CATALOG_TOKENS_PER_TOOL  # _FB_TOOL_DEFS = fixed 8

        # A single agent turn runs a tool loop whose transcript GROWS each
        # iteration: iteration t re-injects the prior turn plus its output-call
        # message and `par` tool results. The deepest step therefore carries the
        # turn's input + k*(one output-call msg + par results). We size a tool
        # result as ~one output turn (results echo the payload-sized call args;
        # there is no separate tool-result-size knob), so the loop adds
        # k*(out + par*out) on top of the turn's input.
        per_turn_loop = in_hi + k_hi * (out_hi + par_hi * out_hi)

        # Peak A -- the ROOT's final turn: the whole accumulated transcript
        # (every prior turn's input AND answer) plus this turn's own loop, then
        # one more output to generate.
        root_peak = head + catalog + turns_hi * per_turn_loop + out_hi
        # Peak B -- a SUB-AGENT's single request: one input turn + its full tool
        # loop + one output (no user turns of its own). Today sub-agents share
        # the root's depth/catalog knobs, so root_peak >= sub_peak whenever
        # turns_hi >= 1; the max() keeps the check correct if sub-agents ever
        # get independent depth/catalog knobs.
        sub_peak = head + catalog + per_turn_loop + out_hi
        projected = max(root_peak, sub_peak)

        if projected > self.max_model_len:
            raise ValueError(
                f"max_model_len ({self.max_model_len}) is too small for this configuration: "
                f"the peak request is ~{projected} tokens and would overrun the model's context "
                f"window (prompt + generated output). Breakdown: system_head({head}) + "
                f"tool_catalog({_hi(self.tool_catalog_size_per_agent, 8)} tools x{CATALOG_TOKENS_PER_TOOL}"
                f"={catalog}) + turns({turns_hi}) x per_turn_loop({per_turn_loop}) + output({out_hi}), "
                f"where per_turn_loop = input({in_hi}) + tool_loop_depth({k_hi}) x "
                f"(output({out_hi}) + parallel({par_hi}) x output). Reduce input/output/catalog/turns/"
                f"tool_loop_depth, or raise max_model_len."
            )
        return self
