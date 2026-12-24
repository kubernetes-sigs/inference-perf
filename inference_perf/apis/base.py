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
from abc import abstractmethod
from dataclasses import dataclass
from typing import Any, List, Mapping, Optional
from aiohttp import ClientResponse
from pydantic import BaseModel, Field, SerializeAsAny, SerializerFunctionWrapHandler, computed_field, model_serializer
from inference_perf.payloads import Audios, Images, RequestBody, RequestMetrics, Videos
from inference_perf.utils.custom_tokenizer import CustomTokenizer
from inference_perf.config import APIConfig, APIType


# Undecorated so mutation testing reaches it: mutmut skips the body of the
# decorated serializer that calls this.
def _drop_absent_media(dumped: dict[str, object]) -> dict[str, object]:
    return {key: value for key, value in dumped.items() if value is not None or key not in ("image", "video", "audio")}


class ResponseMetrics(BaseModel):
    output_tokens: int = 0
    # Last-seen `usage` dict reported by the server (streaming: the trailing
    # usage chunk; non-streaming: the response body's `usage`).
    server_usage: Optional[dict[str, Any]] = None
    # Media the response returned, with the same per-modality records
    # RequestMetrics keeps for what the request sent. None on a text response.
    image: Optional[Images] = None
    video: Optional[Videos] = None
    audio: Optional[Audios] = None
    # Why the server stopped generating, verbatim as it reported it: OpenAI's
    # `finish_reason` (`stop`, `length`, `tool_calls`, ...), Anthropic's
    # `stop_reason` (`end_turn`, `max_tokens`, ...), SGLang `/generate`'s
    # `meta_info.finish_reason.type`, or Ollama's `done_reason`. None when the
    # server did not report one.
    finish_reason: Optional[str] = None

    @model_serializer(mode="wrap")
    def _omit_absent_media(self, handler: SerializerFunctionWrapHandler) -> dict[str, object]:
        """Drop the media fields from a response that returned no media.

        Keeps per_request_lifecycle_metrics.json byte-identical for text runs,
        which would otherwise carry three nulls on every request.
        """
        return _drop_absent_media(handler(self))


class UnaryResponseMetrics(ResponseMetrics):
    pass


class StreamedResponseMetrics(ResponseMetrics):
    response_chunks: List[str] = []
    chunk_times: List[float] = []
    # Every generated token, reasoning included. The basis for TTFT, TPOT and
    # ITL, since the server generates and counts reasoning tokens like any
    # other (#559).
    output_token_times: List[float] = []
    # Reasoning-only chunks (delta.reasoning_content / delta.reasoning, or
    # Anthropic thinking deltas). Kept apart from response_chunks/chunk_times,
    # which stay the content channel alone; TTFO also includes tool output.
    reasoning_chunks: List[str] = []
    reasoning_chunk_times: List[float] = []
    # Tool-only deltas; content and reasoning mixtures stay in their original channel.
    tool_chunks: List[str] = []
    tool_chunk_times: List[float] = []
    has_tool_calls: bool = False
    # True when the server returned token ids: output_token_times then holds one
    # arrival time per id and is not re-tokenized from the chunk text.
    token_ids_returned: bool = False


class InferenceInfo(BaseModel):
    request_metrics: RequestMetrics
    response_metrics: Optional[SerializeAsAny[ResponseMetrics]] = None
    extra_info: dict[str, Any] = {}
    lora_adapter: Optional[str] = None
    graph_event_id: Optional[str] = None
    labels: dict[str, str] = {}
    # Extra attempts spent on connection faults raised before a response was
    # established, and whether one of them went on to succeed. 0/False on the
    # overwhelming majority of requests; a request that used up its attempts reports
    # the count with retries_recovered False. See LoadConfig.request_retries.
    retries_attempted: int = 0
    retries_recovered: bool = False
    # Time this request spent on attempts that failed, plus the backoff waited between
    # them: the share of its end-to-end latency that bought nothing. Counted on
    # requests that never succeeded too, where every attempt was wasted. None unless a
    # retry happened, so RequestLifecycleMetric.start_time stays the single definition
    # of when the request was dispatched.
    retry_wasted_sec: Optional[float] = None

    @model_serializer(mode="wrap")
    def _omit_retry_fields_when_absent(self, handler: Any) -> dict[str, Any]:
        """Drop every retry field from a request that never retried.

        Keeps per_request_lifecycle_metrics.json free of `retries_attempted: 0`,
        `retries_recovered: false` and `retry_wasted_sec: null` on every entry of a run
        that hit no transport faults. `retries_attempted` is the discriminator: the
        client always sets it, and it is non-zero on exactly the requests the other two
        fields describe.
        """
        dumped: dict[str, Any] = handler(self)
        if not dumped.get("retries_attempted"):
            for key in ("retries_attempted", "retries_recovered", "retry_wasted_sec"):
                dumped.pop(key, None)
        elif dumped.get("retry_wasted_sec") is None:
            dumped.pop("retry_wasted_sec", None)
        return dumped

    # DEPRECATED: mirror of request_metrics.text.input_tokens kept at the top
    # level for back-compat with parsers of pre-multimodal
    # per_request_lifecycle_metrics.json. Slated for removal alongside the
    # lifecycle-report rewrite — new consumers should read
    # request_metrics.text.input_tokens.
    @computed_field  # type: ignore[prop-decorator]
    @property
    def input_tokens(self) -> int:
        return self.request_metrics.text.input_tokens


class ErrorResponseInfo(BaseModel):
    error_type: str
    error_msg: str


def parse_error_message(raw: str) -> str:
    """Extract the human-readable message from a raw error_msg string.

    error_msg is typically a JSON body like:
      {"error": {"message": "...", "type": "...", ...}}
    Returns the inner message string when present, otherwise raw as-is.
    """
    try:
        body = json.loads(raw)
        if isinstance(body, dict):
            error = body.get("error") or body
            if isinstance(error, dict) and "message" in error:
                return str(error["message"])
    except (json.JSONDecodeError, TypeError, ValueError):
        pass
    return raw


# Error type of a request the load generator cancelled while it was in flight.
# This is the stage's deadline, not the request's: the stage ended and the
# request had still not finished when stage_teardown_grace_seconds ran out.
# Kept apart from "TimeoutError", which means request_timeout was hit and so
# describes the server under one fixed limit; how long a request gets before
# teardown cancels it depends on when in the stage it was sent.
STAGE_TEARDOWN_CANCELLED_ERROR_TYPE = "StageTeardownCancelled"
STAGE_TEARDOWN_CANCELLED_ERROR_MSG = (
    "Cancelled by the load generator: the stage ended and the request was still in flight "
    "when stage_teardown_grace_seconds ran out. This is the stage's deadline, not request_timeout."
)


def stage_teardown_cancelled_error() -> ErrorResponseInfo:
    return ErrorResponseInfo(
        error_type=STAGE_TEARDOWN_CANCELLED_ERROR_TYPE,
        error_msg=STAGE_TEARDOWN_CANCELLED_ERROR_MSG,
    )


def is_stage_teardown_cancelled(error: Optional[ErrorResponseInfo]) -> bool:
    """A cancelled request is its own outcome, neither a success nor a failure.

    The server never answered it and never refused it, so every consumer that
    splits requests into successes and failures keeps it out of both.
    """
    return error is not None and error.error_type == STAGE_TEARDOWN_CANCELLED_ERROR_TYPE


# Error type of a request the client cancelled on purpose while it was in flight, as a user
# who stops a chat would. Part of the load, so it is reported beside StageTeardownCancelled,
# not as a failure.
CLIENT_CANCELLED_ERROR_TYPE = "ClientCancelled"
CLIENT_CANCELLED_ERROR_MSG = "Cancelled by the client while in flight, as part of the load: not a server error or a timeout."
# The message a deliberate client-side cancel passes to Task.cancel(); asyncio hands it to
# the CancelledError the client sees. A cancel without it is the stage's teardown.
CLIENT_CANCEL_MESSAGE = "client cancel"


def client_cancelled_error() -> ErrorResponseInfo:
    return ErrorResponseInfo(error_type=CLIENT_CANCELLED_ERROR_TYPE, error_msg=CLIENT_CANCELLED_ERROR_MSG)


def cancelled_error(cancelled: asyncio.CancelledError) -> ErrorResponseInfo:
    """The error to record for a request cancelled in flight: the client's on purpose, else the stage's teardown."""
    if cancelled.args == (CLIENT_CANCEL_MESSAGE,):
        return client_cancelled_error()
    return stage_teardown_cancelled_error()


def is_cancelled(error: Optional[ErrorResponseInfo]) -> bool:
    """Cancelled at stage teardown or by the client on purpose: neither a success nor a failure."""
    return error is not None and error.error_type in (STAGE_TEARDOWN_CANCELLED_ERROR_TYPE, CLIENT_CANCELLED_ERROR_TYPE)


class RequestLifecycleMetric(BaseModel):
    stage_id: Optional[int] = None
    session_id: Optional[str] = None
    request_session_id: Optional[str] = None
    scheduled_time: float
    start_time: float
    end_time: float
    request_data: str
    response_data: Optional[str] = None
    info: InferenceInfo
    error: Optional[ErrorResponseInfo]
    # The output token budget the request body asked for, so requested-versus-
    # delivered output length is computable at report time. None when the body
    # carried no budget (e.g. embeddings, rerank, or a trace that omitted one).
    max_tokens: Optional[int] = None
    # Whether the request body asked the server to ignore EOS. Read from the
    # wire payload rather than the client config so APIs that do not send it
    # (Anthropic) and replay turns that turn it off per request stay distinct.
    ignore_eos: Optional[bool] = None

    ttft_slo_sec: Optional[float] = None
    tpot_slo_sec: Optional[float] = None
    request_latency_slo_sec: Optional[float] = None


class SessionLifecycleMetric(BaseModel):
    session_id: str
    stage_id: int
    file_path: str
    start_time: float
    end_time: float
    duration_sec: float
    num_events: int
    num_events_completed: int
    num_events_cancelled: Optional[int] = None
    # True when the stage boundary (its configured duration, or a timeout or
    # interrupt) cut this session short before its graph finished. The event and
    # token counts are real, but the duration is an artifact of where the boundary
    # fell, so summarize_sessions keeps a truncated session out of the
    # success/failure counts and the duration percentiles and reports it under
    # num_sessions_truncated instead. The requests it did complete still count in
    # the request-level metrics.
    truncated: bool = False
    # Per-session count of predecessor outputs replaced with recorded assistant
    # messages (malformed tool calls or truncated turns). None if no
    # substitution occurred.
    n_recorded_substitutions: Optional[int] = None
    recorded_substitution_event_ids: Optional[List[str]] = None
    # Per-session sum of extra attempts spent on connection faults raised before
    # response headers were obtained, and how many of those requests went on to
    # succeed. Omitted from the serialized session when the session hit no transport
    # faults, so per_session_lifecycle_metrics.json is unchanged for a run that never
    # retried. See LoadConfig.request_retries.
    retries_attempted: int = 0
    retries_recovered: int = 0
    success: Optional[bool] = None
    error: Optional[ErrorResponseInfo] = None
    total_input_tokens: Optional[int] = None
    total_output_tokens: Optional[int] = None
    # Per-session sum of prompt tokens served from the server-side KV/prefix
    # cache (usage.prompt_tokens_details.cached_tokens). None when no request in
    # the session reported server usage (non-streaming, or a vLLM build that
    # omits or nulls prompt_tokens_details) — distinct from 0, which means the
    # field was present but no tokens were cached.
    total_cached_tokens: Optional[int] = None
    # Denominator for the per-session cache hit rate: sum of the server-reported
    # usage.prompt_tokens over exactly the requests that contributed to
    # total_cached_tokens. This is deliberately NOT total_input_tokens, which is
    # the client-side re-tokenized count — mixing a server numerator with a
    # client denominator skews the ratio by the tokenizer's disagreement with the
    # server (chat template and tool-schema overhead the client does not model)
    # and can push it above 1.0. None whenever total_cached_tokens is None.
    total_cacheable_input_tokens: Optional[int] = None
    # TFUT (Time to First User Token) — per-session user-perceived latency.
    # Anchored on session dispatch time (includes client-side queue delay),
    # not the moment the first request reached the server.
    user_facing_event_ids: Optional[List[str]] = None
    num_structured_output_excluded: Optional[int] = None
    tfut_sec: Optional[float] = None
    tfut_none_reason: Optional[str] = None
    dispatch_perf_counter: Optional[float] = Field(default=None, exclude=True)

    @model_serializer(mode="wrap")
    def _omit_retry_fields_when_absent(self, handler: Any) -> dict[str, Any]:
        """Drop both retry counters from a session that never retried.

        Mirrors InferenceInfo, so per_session_lifecycle_metrics.json does not carry a
        pair of zeros on every session of a run that hit no transport faults.
        """
        dumped: dict[str, Any] = handler(self)
        if not dumped.get("retries_attempted"):
            dumped.pop("retries_attempted", None)
            dumped.pop("retries_recovered", None)
        return dumped


@dataclass(frozen=True)
class MultipartFile:
    """One file part of a multipart/form-data request, independent of HTTP transport.

    Used by endpoints that upload binary files (#960); #909 replaces this hook
    with ``Request.files``.
    """

    field: str
    filename: str
    content: bytes
    content_type: str


class InferenceAPIData(BaseModel):
    # loadgen should assign this request to preferred worker if possible
    preferred_worker_id: int = -1  # no preferred worker by default
    session_id: Optional[str] = None  # set by loadgen for session-based workloads
    # Optional wire identity for a conversation within the enclosing replay
    # session. session_id remains the scheduler/reporting identity.
    request_session_id: Optional[str] = None
    graph_event_id: Optional[str] = None
    otel_context: Optional[dict[str, str]] = None  # OTEL trace context for distributed tracing
    stage_id: int = 0  # stage id
    headers: Optional[dict[str, str]] = None
    labels: dict[str, str] = {}

    @abstractmethod
    def get_api_type(self) -> APIType:
        raise NotImplementedError

    @abstractmethod
    def get_route(self) -> str:
        raise NotImplementedError

    @abstractmethod
    async def to_request_body(
        self, effective_model_name: str, max_tokens: int, ignore_eos: bool, streaming: bool
    ) -> RequestBody:
        raise NotImplementedError

    def requested_max_tokens(self, payload: Mapping[str, object]) -> Optional[int]:
        """Output token budget carried by a request body built by this API, or None."""
        value = payload.get("max_tokens")
        return value if isinstance(value, int) and not isinstance(value, bool) else None

    def requested_ignore_eos(self, payload: Mapping[str, object]) -> Optional[bool]:
        """Whether a request body built by this API asked to ignore EOS, or None if absent."""
        value = payload.get("ignore_eos")
        return value if isinstance(value, bool) else None

    def to_multipart_files(self) -> Optional[List[MultipartFile]]:
        """Return file parts for multipart/form-data endpoints, or None for JSON endpoints.

        Kept free of ``aiohttp`` types so the transport can rebuild ``FormData`` per
        retry attempt and #909 can move this directly onto ``Request.files``.
        """
        return None

    @abstractmethod
    async def process_response(
        self, response: ClientResponse, config: APIConfig, tokenizer: CustomTokenizer, lora_adapter: Optional[str] = None
    ) -> InferenceInfo:
        raise NotImplementedError

    def on_completion(self, info: InferenceInfo) -> None:
        """Called by the mock client when a request completes. Override to add post-completion side effects.

        The real clients do not call this: data that needs the same side effects on a real
        response calls it from its own ``process_response``.
        """
        pass

    def on_request_finished(self) -> None:
        """Called by the worker exactly once when a scheduled request task ends."""
        pass

    async def process_failure(
        self,
        response: Optional[ClientResponse],
        config: APIConfig,
        tokenizer: Optional[CustomTokenizer],
        exception: Exception,
        lora_adapter: Optional[str] = None,
    ) -> Optional[InferenceInfo]:
        pass  # no-op by default


class LazyLoadInferenceAPIData(InferenceAPIData):
    """
    InferenceAPIData that loads data lazily.
    This is useful for multiprocessing where the data cannot be pickled or need to be initialized in worker space.
    this class shouldn't go with any data but payload for data generator to return API data later.
    in most cases, generator should depends on data_index as reference. If more payload needed, try to extend this class.
    """

    data_index: int

    def get_api_type(self) -> APIType:
        raise NotImplementedError("LazyLoadInferenceAPIData doesn't support this operation")

    def get_route(self) -> str:
        raise NotImplementedError("LazyLoadInferenceAPIData doesn't support this operation")

    async def to_request_body(
        self, effective_model_name: str, max_tokens: int, ignore_eos: bool, streaming: bool
    ) -> RequestBody:
        raise NotImplementedError("LazyLoadInferenceAPIData doesn't support this operation")

    def to_multipart_files(self) -> Optional[List[MultipartFile]]:
        raise NotImplementedError("LazyLoadInferenceAPIData doesn't support this operation")

    async def process_response(
        self, response: ClientResponse, config: APIConfig, tokenizer: CustomTokenizer, lora_adapter: Optional[str] = None
    ) -> InferenceInfo:
        raise NotImplementedError("LazyLoadInferenceAPIData doesn't support this operation")

    async def process_failure(
        self,
        response: Optional[ClientResponse],
        config: APIConfig,
        tokenizer: Optional[CustomTokenizer],
        exception: Exception,
        lora_adapter: Optional[str] = None,
    ) -> Optional[InferenceInfo]:
        raise NotImplementedError("LazyLoadInferenceAPIData doesn't support this operation")
