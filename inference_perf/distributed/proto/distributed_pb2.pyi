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
from google.protobuf.internal import containers as _containers
from google.protobuf.internal import enum_type_wrapper as _enum_type_wrapper
from google.protobuf import descriptor as _descriptor
from google.protobuf import message as _message
from collections.abc import Iterable as _Iterable, Mapping as _Mapping
from typing import ClassVar as _ClassVar, Optional as _Optional, Union as _Union

DESCRIPTOR: _descriptor.FileDescriptor

class StageKind(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    STAGE_KIND_UNSPECIFIED: _ClassVar[StageKind]
    STAGE_KIND_STANDARD: _ClassVar[StageKind]
    STAGE_KIND_SESSION_REPLAY: _ClassVar[StageKind]

class StopReason(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    STOP_REASON_UNSPECIFIED: _ClassVar[StopReason]
    STOP_REASON_COMPLETED: _ClassVar[StopReason]
    STOP_REASON_DURATION_ELAPSED: _ClassVar[StopReason]
    STOP_REASON_STOP_CONDITION: _ClassVar[StopReason]
    STOP_REASON_CIRCUIT_BREAKER: _ClassVar[StopReason]
    STOP_REASON_TIMED_OUT: _ClassVar[StopReason]
    STOP_REASON_INTERRUPTED: _ClassVar[StopReason]
    STOP_REASON_ABORT_WORKER_LOSS: _ClassVar[StopReason]

STAGE_KIND_UNSPECIFIED: StageKind
STAGE_KIND_STANDARD: StageKind
STAGE_KIND_SESSION_REPLAY: StageKind
STOP_REASON_UNSPECIFIED: StopReason
STOP_REASON_COMPLETED: StopReason
STOP_REASON_DURATION_ELAPSED: StopReason
STOP_REASON_STOP_CONDITION: StopReason
STOP_REASON_CIRCUIT_BREAKER: StopReason
STOP_REASON_TIMED_OUT: StopReason
STOP_REASON_INTERRUPTED: StopReason
STOP_REASON_ABORT_WORKER_LOSS: StopReason

class RegisterWorker(_message.Message):
    __slots__ = ("worker_id", "hostname", "pid", "cpu_count", "worker_incarnation", "local_clock_wall_ns")
    WORKER_ID_FIELD_NUMBER: _ClassVar[int]
    HOSTNAME_FIELD_NUMBER: _ClassVar[int]
    PID_FIELD_NUMBER: _ClassVar[int]
    CPU_COUNT_FIELD_NUMBER: _ClassVar[int]
    WORKER_INCARNATION_FIELD_NUMBER: _ClassVar[int]
    LOCAL_CLOCK_WALL_NS_FIELD_NUMBER: _ClassVar[int]
    worker_id: str
    hostname: str
    pid: int
    cpu_count: int
    worker_incarnation: str
    local_clock_wall_ns: int
    def __init__(
        self,
        worker_id: _Optional[str] = ...,
        hostname: _Optional[str] = ...,
        pid: _Optional[int] = ...,
        cpu_count: _Optional[int] = ...,
        worker_incarnation: _Optional[str] = ...,
        local_clock_wall_ns: _Optional[int] = ...,
    ) -> None: ...

class RegisterAck(_message.Message):
    __slots__ = (
        "run_id",
        "worker_rank",
        "num_workers",
        "resolved_config_json",
        "pinned_manifest_json",
        "lease_ttl_sec",
        "heartbeat_interval_sec",
        "artifact_chunk_requests",
        "artifact_chunk_interval_sec",
        "telemetry_interval_sec",
        "shared_artifact_dir",
        "api_key",
    )
    RUN_ID_FIELD_NUMBER: _ClassVar[int]
    WORKER_RANK_FIELD_NUMBER: _ClassVar[int]
    NUM_WORKERS_FIELD_NUMBER: _ClassVar[int]
    RESOLVED_CONFIG_JSON_FIELD_NUMBER: _ClassVar[int]
    PINNED_MANIFEST_JSON_FIELD_NUMBER: _ClassVar[int]
    LEASE_TTL_SEC_FIELD_NUMBER: _ClassVar[int]
    HEARTBEAT_INTERVAL_SEC_FIELD_NUMBER: _ClassVar[int]
    ARTIFACT_CHUNK_REQUESTS_FIELD_NUMBER: _ClassVar[int]
    ARTIFACT_CHUNK_INTERVAL_SEC_FIELD_NUMBER: _ClassVar[int]
    TELEMETRY_INTERVAL_SEC_FIELD_NUMBER: _ClassVar[int]
    SHARED_ARTIFACT_DIR_FIELD_NUMBER: _ClassVar[int]
    API_KEY_FIELD_NUMBER: _ClassVar[int]
    run_id: str
    worker_rank: int
    num_workers: int
    resolved_config_json: str
    pinned_manifest_json: str
    lease_ttl_sec: float
    heartbeat_interval_sec: float
    artifact_chunk_requests: int
    artifact_chunk_interval_sec: float
    telemetry_interval_sec: float
    shared_artifact_dir: str
    api_key: str
    def __init__(
        self,
        run_id: _Optional[str] = ...,
        worker_rank: _Optional[int] = ...,
        num_workers: _Optional[int] = ...,
        resolved_config_json: _Optional[str] = ...,
        pinned_manifest_json: _Optional[str] = ...,
        lease_ttl_sec: _Optional[float] = ...,
        heartbeat_interval_sec: _Optional[float] = ...,
        artifact_chunk_requests: _Optional[int] = ...,
        artifact_chunk_interval_sec: _Optional[float] = ...,
        telemetry_interval_sec: _Optional[float] = ...,
        shared_artifact_dir: _Optional[str] = ...,
        api_key: _Optional[str] = ...,
    ) -> None: ...

class ClockPing(_message.Message):
    __slots__ = ("probe_id", "t1_coord_wall_ns")
    PROBE_ID_FIELD_NUMBER: _ClassVar[int]
    T1_COORD_WALL_NS_FIELD_NUMBER: _ClassVar[int]
    probe_id: int
    t1_coord_wall_ns: int
    def __init__(self, probe_id: _Optional[int] = ..., t1_coord_wall_ns: _Optional[int] = ...) -> None: ...

class ClockPong(_message.Message):
    __slots__ = ("probe_id", "t1_coord_wall_ns", "t2_worker_recv_wall_ns", "t3_worker_send_wall_ns", "t3_worker_mono_ns")
    PROBE_ID_FIELD_NUMBER: _ClassVar[int]
    T1_COORD_WALL_NS_FIELD_NUMBER: _ClassVar[int]
    T2_WORKER_RECV_WALL_NS_FIELD_NUMBER: _ClassVar[int]
    T3_WORKER_SEND_WALL_NS_FIELD_NUMBER: _ClassVar[int]
    T3_WORKER_MONO_NS_FIELD_NUMBER: _ClassVar[int]
    probe_id: int
    t1_coord_wall_ns: int
    t2_worker_recv_wall_ns: int
    t3_worker_send_wall_ns: int
    t3_worker_mono_ns: int
    def __init__(
        self,
        probe_id: _Optional[int] = ...,
        t1_coord_wall_ns: _Optional[int] = ...,
        t2_worker_recv_wall_ns: _Optional[int] = ...,
        t3_worker_send_wall_ns: _Optional[int] = ...,
        t3_worker_mono_ns: _Optional[int] = ...,
    ) -> None: ...

class PrepareStage(_message.Message):
    __slots__ = ("run_id", "stage_id", "stage_kind", "stage_seed", "planned_total_requests", "stage_config_json")
    RUN_ID_FIELD_NUMBER: _ClassVar[int]
    STAGE_ID_FIELD_NUMBER: _ClassVar[int]
    STAGE_KIND_FIELD_NUMBER: _ClassVar[int]
    STAGE_SEED_FIELD_NUMBER: _ClassVar[int]
    PLANNED_TOTAL_REQUESTS_FIELD_NUMBER: _ClassVar[int]
    STAGE_CONFIG_JSON_FIELD_NUMBER: _ClassVar[int]
    run_id: str
    stage_id: int
    stage_kind: StageKind
    stage_seed: int
    planned_total_requests: int
    stage_config_json: str
    def __init__(
        self,
        run_id: _Optional[str] = ...,
        stage_id: _Optional[int] = ...,
        stage_kind: _Optional[_Union[StageKind, str]] = ...,
        stage_seed: _Optional[int] = ...,
        planned_total_requests: _Optional[int] = ...,
        stage_config_json: _Optional[str] = ...,
    ) -> None: ...

class StageReady(_message.Message):
    __slots__ = (
        "run_id",
        "stage_id",
        "worker_rank",
        "prefetch_duration_sec",
        "planned_local_requests",
        "manifest_verified",
        "error_message",
    )
    RUN_ID_FIELD_NUMBER: _ClassVar[int]
    STAGE_ID_FIELD_NUMBER: _ClassVar[int]
    WORKER_RANK_FIELD_NUMBER: _ClassVar[int]
    PREFETCH_DURATION_SEC_FIELD_NUMBER: _ClassVar[int]
    PLANNED_LOCAL_REQUESTS_FIELD_NUMBER: _ClassVar[int]
    MANIFEST_VERIFIED_FIELD_NUMBER: _ClassVar[int]
    ERROR_MESSAGE_FIELD_NUMBER: _ClassVar[int]
    run_id: str
    stage_id: int
    worker_rank: int
    prefetch_duration_sec: float
    planned_local_requests: int
    manifest_verified: bool
    error_message: str
    def __init__(
        self,
        run_id: _Optional[str] = ...,
        stage_id: _Optional[int] = ...,
        worker_rank: _Optional[int] = ...,
        prefetch_duration_sec: _Optional[float] = ...,
        planned_local_requests: _Optional[int] = ...,
        manifest_verified: _Optional[bool] = ...,
        error_message: _Optional[str] = ...,
    ) -> None: ...

class StartStage(_message.Message):
    __slots__ = ("run_id", "stage_id", "stage_wall_t0_ns", "clock_offset_ns", "lease_deadline_wall_ns")
    RUN_ID_FIELD_NUMBER: _ClassVar[int]
    STAGE_ID_FIELD_NUMBER: _ClassVar[int]
    STAGE_WALL_T0_NS_FIELD_NUMBER: _ClassVar[int]
    CLOCK_OFFSET_NS_FIELD_NUMBER: _ClassVar[int]
    LEASE_DEADLINE_WALL_NS_FIELD_NUMBER: _ClassVar[int]
    run_id: str
    stage_id: int
    stage_wall_t0_ns: int
    clock_offset_ns: int
    lease_deadline_wall_ns: int
    def __init__(
        self,
        run_id: _Optional[str] = ...,
        stage_id: _Optional[int] = ...,
        stage_wall_t0_ns: _Optional[int] = ...,
        clock_offset_ns: _Optional[int] = ...,
        lease_deadline_wall_ns: _Optional[int] = ...,
    ) -> None: ...

class TelemetrySample(_message.Message):
    __slots__ = (
        "end_offset_sec",
        "scheduled_offset_sec",
        "sent_index",
        "has_sent_index",
        "failed",
        "cancelled",
        "schedule_delay_sec",
        "request_latency_sec",
        "has_request_latency",
        "ttft_sec",
        "has_ttft",
        "ttfo_sec",
        "has_ttfo",
        "tpot_sec",
        "has_tpot",
        "ntpot_sec",
        "has_ntpot",
        "itl_sec",
        "has_itl",
        "prompt_tokens",
        "has_prompt_tokens",
        "output_tokens",
        "has_output_tokens",
    )
    END_OFFSET_SEC_FIELD_NUMBER: _ClassVar[int]
    SCHEDULED_OFFSET_SEC_FIELD_NUMBER: _ClassVar[int]
    SENT_INDEX_FIELD_NUMBER: _ClassVar[int]
    HAS_SENT_INDEX_FIELD_NUMBER: _ClassVar[int]
    FAILED_FIELD_NUMBER: _ClassVar[int]
    CANCELLED_FIELD_NUMBER: _ClassVar[int]
    SCHEDULE_DELAY_SEC_FIELD_NUMBER: _ClassVar[int]
    REQUEST_LATENCY_SEC_FIELD_NUMBER: _ClassVar[int]
    HAS_REQUEST_LATENCY_FIELD_NUMBER: _ClassVar[int]
    TTFT_SEC_FIELD_NUMBER: _ClassVar[int]
    HAS_TTFT_FIELD_NUMBER: _ClassVar[int]
    TTFO_SEC_FIELD_NUMBER: _ClassVar[int]
    HAS_TTFO_FIELD_NUMBER: _ClassVar[int]
    TPOT_SEC_FIELD_NUMBER: _ClassVar[int]
    HAS_TPOT_FIELD_NUMBER: _ClassVar[int]
    NTPOT_SEC_FIELD_NUMBER: _ClassVar[int]
    HAS_NTPOT_FIELD_NUMBER: _ClassVar[int]
    ITL_SEC_FIELD_NUMBER: _ClassVar[int]
    HAS_ITL_FIELD_NUMBER: _ClassVar[int]
    PROMPT_TOKENS_FIELD_NUMBER: _ClassVar[int]
    HAS_PROMPT_TOKENS_FIELD_NUMBER: _ClassVar[int]
    OUTPUT_TOKENS_FIELD_NUMBER: _ClassVar[int]
    HAS_OUTPUT_TOKENS_FIELD_NUMBER: _ClassVar[int]
    end_offset_sec: float
    scheduled_offset_sec: float
    sent_index: int
    has_sent_index: bool
    failed: bool
    cancelled: bool
    schedule_delay_sec: float
    request_latency_sec: float
    has_request_latency: bool
    ttft_sec: float
    has_ttft: bool
    ttfo_sec: float
    has_ttfo: bool
    tpot_sec: float
    has_tpot: bool
    ntpot_sec: float
    has_ntpot: bool
    itl_sec: float
    has_itl: bool
    prompt_tokens: float
    has_prompt_tokens: bool
    output_tokens: float
    has_output_tokens: bool
    def __init__(
        self,
        end_offset_sec: _Optional[float] = ...,
        scheduled_offset_sec: _Optional[float] = ...,
        sent_index: _Optional[int] = ...,
        has_sent_index: _Optional[bool] = ...,
        failed: _Optional[bool] = ...,
        cancelled: _Optional[bool] = ...,
        schedule_delay_sec: _Optional[float] = ...,
        request_latency_sec: _Optional[float] = ...,
        has_request_latency: _Optional[bool] = ...,
        ttft_sec: _Optional[float] = ...,
        has_ttft: _Optional[bool] = ...,
        ttfo_sec: _Optional[float] = ...,
        has_ttfo: _Optional[bool] = ...,
        tpot_sec: _Optional[float] = ...,
        has_tpot: _Optional[bool] = ...,
        ntpot_sec: _Optional[float] = ...,
        has_ntpot: _Optional[bool] = ...,
        itl_sec: _Optional[float] = ...,
        has_itl: _Optional[bool] = ...,
        prompt_tokens: _Optional[float] = ...,
        has_prompt_tokens: _Optional[bool] = ...,
        output_tokens: _Optional[float] = ...,
        has_output_tokens: _Optional[bool] = ...,
    ) -> None: ...

class BreakerHit(_message.Message):
    __slots__ = ("breaker_name", "sample_time_sec", "matched", "hit")
    BREAKER_NAME_FIELD_NUMBER: _ClassVar[int]
    SAMPLE_TIME_SEC_FIELD_NUMBER: _ClassVar[int]
    MATCHED_FIELD_NUMBER: _ClassVar[int]
    HIT_FIELD_NUMBER: _ClassVar[int]
    breaker_name: str
    sample_time_sec: float
    matched: bool
    hit: int
    def __init__(
        self,
        breaker_name: _Optional[str] = ...,
        sample_time_sec: _Optional[float] = ...,
        matched: _Optional[bool] = ...,
        hit: _Optional[int] = ...,
    ) -> None: ...

class Heartbeat(_message.Message):
    __slots__ = (
        "run_id",
        "stage_id",
        "worker_rank",
        "seq",
        "in_flight",
        "queued",
        "streaming",
        "finished",
        "skipped",
        "active_sessions",
        "telemetry_samples",
        "breaker_hits",
    )
    RUN_ID_FIELD_NUMBER: _ClassVar[int]
    STAGE_ID_FIELD_NUMBER: _ClassVar[int]
    WORKER_RANK_FIELD_NUMBER: _ClassVar[int]
    SEQ_FIELD_NUMBER: _ClassVar[int]
    IN_FLIGHT_FIELD_NUMBER: _ClassVar[int]
    QUEUED_FIELD_NUMBER: _ClassVar[int]
    STREAMING_FIELD_NUMBER: _ClassVar[int]
    FINISHED_FIELD_NUMBER: _ClassVar[int]
    SKIPPED_FIELD_NUMBER: _ClassVar[int]
    ACTIVE_SESSIONS_FIELD_NUMBER: _ClassVar[int]
    TELEMETRY_SAMPLES_FIELD_NUMBER: _ClassVar[int]
    BREAKER_HITS_FIELD_NUMBER: _ClassVar[int]
    run_id: str
    stage_id: int
    worker_rank: int
    seq: int
    in_flight: int
    queued: int
    streaming: int
    finished: int
    skipped: int
    active_sessions: int
    telemetry_samples: _containers.RepeatedCompositeFieldContainer[TelemetrySample]
    breaker_hits: _containers.RepeatedCompositeFieldContainer[BreakerHit]
    def __init__(
        self,
        run_id: _Optional[str] = ...,
        stage_id: _Optional[int] = ...,
        worker_rank: _Optional[int] = ...,
        seq: _Optional[int] = ...,
        in_flight: _Optional[int] = ...,
        queued: _Optional[int] = ...,
        streaming: _Optional[int] = ...,
        finished: _Optional[int] = ...,
        skipped: _Optional[int] = ...,
        active_sessions: _Optional[int] = ...,
        telemetry_samples: _Optional[_Iterable[_Union[TelemetrySample, _Mapping[str, object]]]] = ...,
        breaker_hits: _Optional[_Iterable[_Union[BreakerHit, _Mapping[str, object]]]] = ...,
    ) -> None: ...

class HeartbeatAck(_message.Message):
    __slots__ = ("run_id", "stage_id", "seq", "lease_deadline_wall_ns")
    RUN_ID_FIELD_NUMBER: _ClassVar[int]
    STAGE_ID_FIELD_NUMBER: _ClassVar[int]
    SEQ_FIELD_NUMBER: _ClassVar[int]
    LEASE_DEADLINE_WALL_NS_FIELD_NUMBER: _ClassVar[int]
    run_id: str
    stage_id: int
    seq: int
    lease_deadline_wall_ns: int
    def __init__(
        self,
        run_id: _Optional[str] = ...,
        stage_id: _Optional[int] = ...,
        seq: _Optional[int] = ...,
        lease_deadline_wall_ns: _Optional[int] = ...,
    ) -> None: ...

class AssignSession(_message.Message):
    __slots__ = ("run_id", "stage_id", "session_index", "session_id")
    RUN_ID_FIELD_NUMBER: _ClassVar[int]
    STAGE_ID_FIELD_NUMBER: _ClassVar[int]
    SESSION_INDEX_FIELD_NUMBER: _ClassVar[int]
    SESSION_ID_FIELD_NUMBER: _ClassVar[int]
    run_id: str
    stage_id: int
    session_index: int
    session_id: str
    def __init__(
        self,
        run_id: _Optional[str] = ...,
        stage_id: _Optional[int] = ...,
        session_index: _Optional[int] = ...,
        session_id: _Optional[str] = ...,
    ) -> None: ...

class SessionCompleted(_message.Message):
    __slots__ = ("run_id", "stage_id", "worker_rank", "session_index", "session_id", "skipped", "session_metric_json")
    RUN_ID_FIELD_NUMBER: _ClassVar[int]
    STAGE_ID_FIELD_NUMBER: _ClassVar[int]
    WORKER_RANK_FIELD_NUMBER: _ClassVar[int]
    SESSION_INDEX_FIELD_NUMBER: _ClassVar[int]
    SESSION_ID_FIELD_NUMBER: _ClassVar[int]
    SKIPPED_FIELD_NUMBER: _ClassVar[int]
    SESSION_METRIC_JSON_FIELD_NUMBER: _ClassVar[int]
    run_id: str
    stage_id: int
    worker_rank: int
    session_index: int
    session_id: str
    skipped: bool
    session_metric_json: str
    def __init__(
        self,
        run_id: _Optional[str] = ...,
        stage_id: _Optional[int] = ...,
        worker_rank: _Optional[int] = ...,
        session_index: _Optional[int] = ...,
        session_id: _Optional[str] = ...,
        skipped: _Optional[bool] = ...,
        session_metric_json: _Optional[str] = ...,
    ) -> None: ...

class StopStage(_message.Message):
    __slots__ = ("run_id", "stage_id", "reason", "grace_deadline_wall_ns")
    RUN_ID_FIELD_NUMBER: _ClassVar[int]
    STAGE_ID_FIELD_NUMBER: _ClassVar[int]
    REASON_FIELD_NUMBER: _ClassVar[int]
    GRACE_DEADLINE_WALL_NS_FIELD_NUMBER: _ClassVar[int]
    run_id: str
    stage_id: int
    reason: StopReason
    grace_deadline_wall_ns: int
    def __init__(
        self,
        run_id: _Optional[str] = ...,
        stage_id: _Optional[int] = ...,
        reason: _Optional[_Union[StopReason, str]] = ...,
        grace_deadline_wall_ns: _Optional[int] = ...,
    ) -> None: ...

class ArtifactChunkRef(_message.Message):
    __slots__ = ("chunk_id", "sha256", "byte_size", "record_count", "relative_path", "streamed_via_rpc")
    CHUNK_ID_FIELD_NUMBER: _ClassVar[int]
    SHA256_FIELD_NUMBER: _ClassVar[int]
    BYTE_SIZE_FIELD_NUMBER: _ClassVar[int]
    RECORD_COUNT_FIELD_NUMBER: _ClassVar[int]
    RELATIVE_PATH_FIELD_NUMBER: _ClassVar[int]
    STREAMED_VIA_RPC_FIELD_NUMBER: _ClassVar[int]
    chunk_id: str
    sha256: str
    byte_size: int
    record_count: int
    relative_path: str
    streamed_via_rpc: bool
    def __init__(
        self,
        chunk_id: _Optional[str] = ...,
        sha256: _Optional[str] = ...,
        byte_size: _Optional[int] = ...,
        record_count: _Optional[int] = ...,
        relative_path: _Optional[str] = ...,
        streamed_via_rpc: _Optional[bool] = ...,
    ) -> None: ...

class StageDone(_message.Message):
    __slots__ = (
        "run_id",
        "stage_id",
        "worker_rank",
        "finished_requests",
        "skipped_requests",
        "cancelled_requests",
        "dropped_requests",
        "dropped_requests_exact",
        "max_schedule_delay_sec",
        "stage_end_wall_sec",
        "artifact_chunks",
        "truncated_session_metrics_json",
        "error_message",
    )
    RUN_ID_FIELD_NUMBER: _ClassVar[int]
    STAGE_ID_FIELD_NUMBER: _ClassVar[int]
    WORKER_RANK_FIELD_NUMBER: _ClassVar[int]
    FINISHED_REQUESTS_FIELD_NUMBER: _ClassVar[int]
    SKIPPED_REQUESTS_FIELD_NUMBER: _ClassVar[int]
    CANCELLED_REQUESTS_FIELD_NUMBER: _ClassVar[int]
    DROPPED_REQUESTS_FIELD_NUMBER: _ClassVar[int]
    DROPPED_REQUESTS_EXACT_FIELD_NUMBER: _ClassVar[int]
    MAX_SCHEDULE_DELAY_SEC_FIELD_NUMBER: _ClassVar[int]
    STAGE_END_WALL_SEC_FIELD_NUMBER: _ClassVar[int]
    ARTIFACT_CHUNKS_FIELD_NUMBER: _ClassVar[int]
    TRUNCATED_SESSION_METRICS_JSON_FIELD_NUMBER: _ClassVar[int]
    ERROR_MESSAGE_FIELD_NUMBER: _ClassVar[int]
    run_id: str
    stage_id: int
    worker_rank: int
    finished_requests: int
    skipped_requests: int
    cancelled_requests: int
    dropped_requests: int
    dropped_requests_exact: bool
    max_schedule_delay_sec: float
    stage_end_wall_sec: float
    artifact_chunks: _containers.RepeatedCompositeFieldContainer[ArtifactChunkRef]
    truncated_session_metrics_json: _containers.RepeatedScalarFieldContainer[str]
    error_message: str
    def __init__(
        self,
        run_id: _Optional[str] = ...,
        stage_id: _Optional[int] = ...,
        worker_rank: _Optional[int] = ...,
        finished_requests: _Optional[int] = ...,
        skipped_requests: _Optional[int] = ...,
        cancelled_requests: _Optional[int] = ...,
        dropped_requests: _Optional[int] = ...,
        dropped_requests_exact: _Optional[bool] = ...,
        max_schedule_delay_sec: _Optional[float] = ...,
        stage_end_wall_sec: _Optional[float] = ...,
        artifact_chunks: _Optional[_Iterable[_Union[ArtifactChunkRef, _Mapping[str, object]]]] = ...,
        truncated_session_metrics_json: _Optional[_Iterable[str]] = ...,
        error_message: _Optional[str] = ...,
    ) -> None: ...

class WorkerError(_message.Message):
    __slots__ = ("run_id", "stage_id", "worker_rank", "fatal", "error_type", "error_message", "traceback_text")
    RUN_ID_FIELD_NUMBER: _ClassVar[int]
    STAGE_ID_FIELD_NUMBER: _ClassVar[int]
    WORKER_RANK_FIELD_NUMBER: _ClassVar[int]
    FATAL_FIELD_NUMBER: _ClassVar[int]
    ERROR_TYPE_FIELD_NUMBER: _ClassVar[int]
    ERROR_MESSAGE_FIELD_NUMBER: _ClassVar[int]
    TRACEBACK_TEXT_FIELD_NUMBER: _ClassVar[int]
    run_id: str
    stage_id: int
    worker_rank: int
    fatal: bool
    error_type: str
    error_message: str
    traceback_text: str
    def __init__(
        self,
        run_id: _Optional[str] = ...,
        stage_id: _Optional[int] = ...,
        worker_rank: _Optional[int] = ...,
        fatal: _Optional[bool] = ...,
        error_type: _Optional[str] = ...,
        error_message: _Optional[str] = ...,
        traceback_text: _Optional[str] = ...,
    ) -> None: ...

class AbortRun(_message.Message):
    __slots__ = ("run_id", "reason")
    RUN_ID_FIELD_NUMBER: _ClassVar[int]
    REASON_FIELD_NUMBER: _ClassVar[int]
    run_id: str
    reason: str
    def __init__(self, run_id: _Optional[str] = ..., reason: _Optional[str] = ...) -> None: ...

class Shutdown(_message.Message):
    __slots__ = ("run_id",)
    RUN_ID_FIELD_NUMBER: _ClassVar[int]
    run_id: str
    def __init__(self, run_id: _Optional[str] = ...) -> None: ...

class WorkerMessage(_message.Message):
    __slots__ = (
        "run_id",
        "worker_rank",
        "worker_incarnation",
        "register_worker",
        "clock_pong",
        "stage_ready",
        "heartbeat",
        "session_completed",
        "stage_done",
        "worker_error",
    )
    RUN_ID_FIELD_NUMBER: _ClassVar[int]
    WORKER_RANK_FIELD_NUMBER: _ClassVar[int]
    WORKER_INCARNATION_FIELD_NUMBER: _ClassVar[int]
    REGISTER_WORKER_FIELD_NUMBER: _ClassVar[int]
    CLOCK_PONG_FIELD_NUMBER: _ClassVar[int]
    STAGE_READY_FIELD_NUMBER: _ClassVar[int]
    HEARTBEAT_FIELD_NUMBER: _ClassVar[int]
    SESSION_COMPLETED_FIELD_NUMBER: _ClassVar[int]
    STAGE_DONE_FIELD_NUMBER: _ClassVar[int]
    WORKER_ERROR_FIELD_NUMBER: _ClassVar[int]
    run_id: str
    worker_rank: int
    worker_incarnation: str
    register_worker: RegisterWorker
    clock_pong: ClockPong
    stage_ready: StageReady
    heartbeat: Heartbeat
    session_completed: SessionCompleted
    stage_done: StageDone
    worker_error: WorkerError
    def __init__(
        self,
        run_id: _Optional[str] = ...,
        worker_rank: _Optional[int] = ...,
        worker_incarnation: _Optional[str] = ...,
        register_worker: _Optional[_Union[RegisterWorker, _Mapping[str, object]]] = ...,
        clock_pong: _Optional[_Union[ClockPong, _Mapping[str, object]]] = ...,
        stage_ready: _Optional[_Union[StageReady, _Mapping[str, object]]] = ...,
        heartbeat: _Optional[_Union[Heartbeat, _Mapping[str, object]]] = ...,
        session_completed: _Optional[_Union[SessionCompleted, _Mapping[str, object]]] = ...,
        stage_done: _Optional[_Union[StageDone, _Mapping[str, object]]] = ...,
        worker_error: _Optional[_Union[WorkerError, _Mapping[str, object]]] = ...,
    ) -> None: ...

class CoordinatorMessage(_message.Message):
    __slots__ = (
        "run_id",
        "register_ack",
        "clock_ping",
        "prepare_stage",
        "start_stage",
        "heartbeat_ack",
        "assign_session",
        "stop_stage",
        "abort_run",
        "shutdown",
    )
    RUN_ID_FIELD_NUMBER: _ClassVar[int]
    REGISTER_ACK_FIELD_NUMBER: _ClassVar[int]
    CLOCK_PING_FIELD_NUMBER: _ClassVar[int]
    PREPARE_STAGE_FIELD_NUMBER: _ClassVar[int]
    START_STAGE_FIELD_NUMBER: _ClassVar[int]
    HEARTBEAT_ACK_FIELD_NUMBER: _ClassVar[int]
    ASSIGN_SESSION_FIELD_NUMBER: _ClassVar[int]
    STOP_STAGE_FIELD_NUMBER: _ClassVar[int]
    ABORT_RUN_FIELD_NUMBER: _ClassVar[int]
    SHUTDOWN_FIELD_NUMBER: _ClassVar[int]
    run_id: str
    register_ack: RegisterAck
    clock_ping: ClockPing
    prepare_stage: PrepareStage
    start_stage: StartStage
    heartbeat_ack: HeartbeatAck
    assign_session: AssignSession
    stop_stage: StopStage
    abort_run: AbortRun
    shutdown: Shutdown
    def __init__(
        self,
        run_id: _Optional[str] = ...,
        register_ack: _Optional[_Union[RegisterAck, _Mapping[str, object]]] = ...,
        clock_ping: _Optional[_Union[ClockPing, _Mapping[str, object]]] = ...,
        prepare_stage: _Optional[_Union[PrepareStage, _Mapping[str, object]]] = ...,
        start_stage: _Optional[_Union[StartStage, _Mapping[str, object]]] = ...,
        heartbeat_ack: _Optional[_Union[HeartbeatAck, _Mapping[str, object]]] = ...,
        assign_session: _Optional[_Union[AssignSession, _Mapping[str, object]]] = ...,
        stop_stage: _Optional[_Union[StopStage, _Mapping[str, object]]] = ...,
        abort_run: _Optional[_Union[AbortRun, _Mapping[str, object]]] = ...,
        shutdown: _Optional[_Union[Shutdown, _Mapping[str, object]]] = ...,
    ) -> None: ...

class ArtifactChunkMeta(_message.Message):
    __slots__ = ("run_id", "stage_id", "worker_rank", "chunk_id", "sha256", "byte_size", "record_count")
    RUN_ID_FIELD_NUMBER: _ClassVar[int]
    STAGE_ID_FIELD_NUMBER: _ClassVar[int]
    WORKER_RANK_FIELD_NUMBER: _ClassVar[int]
    CHUNK_ID_FIELD_NUMBER: _ClassVar[int]
    SHA256_FIELD_NUMBER: _ClassVar[int]
    BYTE_SIZE_FIELD_NUMBER: _ClassVar[int]
    RECORD_COUNT_FIELD_NUMBER: _ClassVar[int]
    run_id: str
    stage_id: int
    worker_rank: int
    chunk_id: str
    sha256: str
    byte_size: int
    record_count: int
    def __init__(
        self,
        run_id: _Optional[str] = ...,
        stage_id: _Optional[int] = ...,
        worker_rank: _Optional[int] = ...,
        chunk_id: _Optional[str] = ...,
        sha256: _Optional[str] = ...,
        byte_size: _Optional[int] = ...,
        record_count: _Optional[int] = ...,
    ) -> None: ...

class ArtifactChunkUpload(_message.Message):
    __slots__ = ("meta", "data")
    META_FIELD_NUMBER: _ClassVar[int]
    DATA_FIELD_NUMBER: _ClassVar[int]
    meta: ArtifactChunkMeta
    data: bytes
    def __init__(
        self, meta: _Optional[_Union[ArtifactChunkMeta, _Mapping[str, object]]] = ..., data: _Optional[bytes] = ...
    ) -> None: ...

class ArtifactChunkAck(_message.Message):
    __slots__ = ("chunk_id", "accepted", "error_message")
    CHUNK_ID_FIELD_NUMBER: _ClassVar[int]
    ACCEPTED_FIELD_NUMBER: _ClassVar[int]
    ERROR_MESSAGE_FIELD_NUMBER: _ClassVar[int]
    chunk_id: str
    accepted: bool
    error_message: str
    def __init__(
        self, chunk_id: _Optional[str] = ..., accepted: _Optional[bool] = ..., error_message: _Optional[str] = ...
    ) -> None: ...
