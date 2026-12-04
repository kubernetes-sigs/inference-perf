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
"""Distributed worker pod runtime.

Connects to the coordinator over a single bidirectional gRPC control stream
(never imported inside forkserver children). Executes locally assigned stride
slices of rate/request_interval schedules or dynamically leased agentic
sessions, enforces a dead-man heartbeat lease that immediately cancels all
in-flight HTTP work on partition, runs ``correct_streamed_response_metrics``
locally, and flushes compact append-only gzip request-log chunks.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import math
import os
import queue
import socket
import threading
import time
import traceback
import uuid
from bisect import bisect_right
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import AsyncIterator, Callable, Optional

import grpc
import grpc.aio
import jmespath
import numpy as np

from inference_perf.apis import (
    InferenceAPIData,
    RequestLifecycleMetric,
    SessionLifecycleMetric,
    StreamedResponseMetrics,
)
from inference_perf.apis.base import is_stage_teardown_cancelled
from inference_perf.apis.request_phase import watch_first_token
from inference_perf.apis.user_session import LocalUserSession
from inference_perf.client.modelserver import ModelServerClient
from inference_perf.config import (
    CircuitBreakerConfig,
    Config,
    DistributedConfig,
    ModelServerType,
    StandardLoadStage,
    WaitFor,
)
from inference_perf.datagen import DataGenerator, LazyLoadDataMixin, SessionGenerator
from inference_perf.datagen.base import BaseGenerator
from inference_perf.datagen.replay.replay_graph_session_datagen import (
    ReplayGraphSessionGeneratorBase,
    SessionChatCompletionAPIData,
)
from inference_perf.distributed.artifacts import (
    ClosedArtifactChunk,
    GzipChunkWriter,
    SealedChunkBuffer,
    compact_from_lifecycle_metric,
    compress_sealed_chunk,
)
from inference_perf.distributed.clock import StageClock
from inference_perf.distributed.factory import (
    build_datagen,
    build_model_server_client,
    deserialize_resolved_config,
    linger_runtime_metrics_async,
    start_runtime_metrics_server,
)
from inference_perf.distributed.manifest import PinnedManifest, verify_pinned_manifest
from inference_perf.distributed.proto import distributed_pb2 as pb
from inference_perf.distributed.proto import distributed_pb2_grpc as pb_grpc
from inference_perf.distributed.sharding import (
    ScheduledRequest,
    build_global_arrival_offsets,
    build_worker_stage_requests,
    derive_worker_seed,
)
from inference_perf.metrics.request_collector import RequestMetricCollector
from inference_perf.observability.metrics import (
    MetricsHub,
    PrometheusMetricsServer,
    RunContext,
    StageContext,
    WorkerContext,
    build_metrics,
)
from inference_perf.utils import CustomTokenizer

logger = logging.getLogger(__name__)

_UPLOAD_SLICE_BYTES = 256 * 1024
_GRPC_MAX_MESSAGE_BYTES = 64 * 1024 * 1024
_DATAGEN_BUILD_LOCK = threading.Lock()


class WorkerLeaseExpiredError(RuntimeError):
    """Raised when the worker fails to renew its coordinator lease and self-fences."""


class WorkerAbortedError(RuntimeError):
    """Raised when the coordinator aborts the run."""


class _LocalBreakerMatcher:
    """Stateless JMESPath evaluator that turns a local metric into a compact breaker hit."""

    def __init__(self, config: CircuitBreakerConfig) -> None:
        self.name = config.name
        self._matches = [jmespath.compile(expr) for expr in config.metrics.matches]
        self._rules = [jmespath.compile(expr) for expr in config.metrics.rules]
        self._failed_exprs: set[str] = set()

    def _any_match(self, exprs: list[jmespath.parser.ParsedResult], payload: dict[str, object]) -> bool:
        for expr in exprs:
            try:
                if bool(expr.search(payload)):
                    return True
            except Exception as exc:
                if expr.expression not in self._failed_exprs:
                    self._failed_exprs.add(expr.expression)
                    logger.warning("Local breaker '%s' expression %r failed: %s", self.name, expr.expression, exc)
        return False

    def evaluate(self, payload: dict[str, object], sample_time_sec: float) -> Optional[pb.BreakerHit]:
        if not self._any_match(self._matches, payload):
            return None
        hit = 1 if (not self._rules or self._any_match(self._rules, payload)) else 0
        return pb.BreakerHit(
            breaker_name=self.name,
            sample_time_sec=sample_time_sec,
            matched=True,
            hit=hit,
        )


def _calibrate_metric_timestamps(
    metric: RequestLifecycleMetric,
    stage_clock: StageClock,
    *,
    client_mono_shift: float = 0.0,
) -> None:
    """Rewrite a worker-local monotonic ``RequestLifecycleMetric`` onto calibrated coordinator seconds.

    ``client_mono_shift`` is ``0.0`` in production where ``StageClock`` and the
    HTTP client both read ``time.perf_counter()``. In tests that inject a custom
    ``mono_fn`` to simulate pods with distinct monotonic boot times, shifting
    client-recorded ``perf_counter()`` timestamps into the simulated pod clock
    domain ensures ``start_time``, ``end_time``, ``scheduled_time``, and streamed
    token timestamps all share the simulated pod's monotonic origin before
    ``StageClock`` translates them to the shared calibrated epoch.
    """
    metric.start_time = stage_clock.to_calibrated_seconds(metric.start_time + client_mono_shift)
    metric.end_time = stage_clock.to_calibrated_seconds(metric.end_time + client_mono_shift)
    metric.scheduled_time = stage_clock.to_calibrated_seconds(metric.scheduled_time)
    resp = metric.info.response_metrics
    if isinstance(resp, StreamedResponseMetrics):
        resp.chunk_times = [stage_clock.to_calibrated_seconds(t + client_mono_shift) for t in resp.chunk_times]
        resp.output_token_times = [stage_clock.to_calibrated_seconds(t + client_mono_shift) for t in resp.output_token_times]
        resp.reasoning_chunk_times = [
            stage_clock.to_calibrated_seconds(t + client_mono_shift) for t in resp.reasoning_chunk_times
        ]
        resp.tool_chunk_times = [stage_clock.to_calibrated_seconds(t + client_mono_shift) for t in resp.tool_chunk_times]


def _timed_compress_sealed_chunk(sealed: SealedChunkBuffer) -> tuple[ClosedArtifactChunk, float]:
    """Compress a sealed chunk and return ``(closed_chunk, compress_duration_sec)``."""
    t0 = time.perf_counter()
    chunk = compress_sealed_chunk(sealed)
    return chunk, time.perf_counter() - t0


class DistributedWorkerMetricCollector(RequestMetricCollector):
    """Per-worker collector that compacts records inline and offloads chunk gzip/SHA-256 to a C-only thread.

    Running pure-Python compaction inline avoids per-request CPython GIL contention
    with the HTTP/SSE event loop, while offloading chunk-boundary ``gzip.compress``,
    SHA-256 hashing, and optional disk writes to a single-thread executor keeps
    periodic chunk flushes from stalling dispatch pacing.
    """

    def __init__(
        self,
        tokenizer: Optional[CustomTokenizer],
        *,
        use_server_output_tokens: bool,
        breaker_matchers: list[_LocalBreakerMatcher],
        on_chunk_ready: Callable[[ClosedArtifactChunk], None],
        on_compaction_error: Optional[Callable[[Exception], None]] = None,
        mono_fn: Callable[[], float] = time.perf_counter,
        metrics_hub: Optional[MetricsHub] = None,
    ) -> None:
        super().__init__()
        self._tokenizer = tokenizer
        self._use_server_output_tokens = use_server_output_tokens
        self._breaker_matchers = breaker_matchers
        self._on_chunk_ready = on_chunk_ready
        self._on_compaction_error = on_compaction_error
        self._mono_fn = mono_fn
        self._metrics_hub = metrics_hub

        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._stage_clock: Optional[StageClock] = None
        self._chunk_writer: Optional[GzipChunkWriter] = None
        self._collect_telemetry = False
        self._sent_index_by_scheduled_mono: dict[float, list[int]] = {}

        self._gzip_executor: Optional[ThreadPoolExecutor] = None
        self._pending_compress_tasks: list[asyncio.Task[None]] = []
        self._compression_error: Optional[Exception] = None
        self._closed = False

        self.pending_telemetry: list[pb.TelemetrySample] = []
        self.pending_breaker_hits: list[pb.BreakerHit] = []
        self.recorded_count = 0
        self.cancelled_count = 0
        self.max_schedule_delay_sec = 0.0

    def _ensure_executor(self) -> ThreadPoolExecutor:
        if self._gzip_executor is None:
            self._closed = False
            self._gzip_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="distributed-chunk-gzip")
        return self._gzip_executor

    def _submit_sealed_chunk(self, chunk_writer: GzipChunkWriter, sealed: SealedChunkBuffer) -> None:
        loop = self._loop
        if loop is None or loop.is_closed():
            chunk, compress_sec = _timed_compress_sealed_chunk(sealed)
            if self._metrics_hub is not None:
                self._metrics_hub.on_chunk_compressed(compress_sec)
            chunk_writer.record_closed_chunk(chunk)
            self._on_chunk_ready(chunk)
            return

        executor = self._ensure_executor()
        prev_task = self._pending_compress_tasks[-1] if self._pending_compress_tasks else None

        async def _compress_and_deliver() -> None:
            try:
                chunk, compress_sec = await loop.run_in_executor(executor, _timed_compress_sealed_chunk, sealed)
                if self._metrics_hub is not None:
                    self._metrics_hub.on_chunk_compressed(compress_sec)
                if prev_task is not None:
                    await prev_task
                chunk_writer.record_closed_chunk(chunk)
                self._on_chunk_ready(chunk)
            except Exception as exc:
                logger.exception("Distributed chunk compression failed for %s", sealed.chunk_id)
                if self._compression_error is None:
                    self._compression_error = exc
                if self._on_compaction_error is not None:
                    self._on_compaction_error(exc)

        task: asyncio.Task[None] = loop.create_task(_compress_and_deliver())
        self._pending_compress_tasks.append(task)
        task.add_done_callback(lambda t: self._pending_compress_tasks.remove(t) if t in self._pending_compress_tasks else None)

    def configure_stage(
        self,
        stage_clock: StageClock,
        chunk_writer: GzipChunkWriter,
        *,
        collect_telemetry: bool,
    ) -> None:
        try:
            self._loop = asyncio.get_running_loop()
        except RuntimeError:
            self._loop = None
        self._stage_clock = stage_clock
        self._chunk_writer = chunk_writer
        self._collect_telemetry = collect_telemetry
        self._sent_index_by_scheduled_mono.clear()
        self.pending_telemetry.clear()
        self.pending_breaker_hits.clear()
        self.recorded_count = 0
        self.cancelled_count = 0
        self.max_schedule_delay_sec = 0.0

    def register_sent_index(self, scheduled_mono: float, global_index: int) -> None:
        self._sent_index_by_scheduled_mono.setdefault(scheduled_mono, []).append(global_index)

    def record_metric(self, metric: RequestLifecycleMetric) -> None:
        raw_scheduled = metric.scheduled_time
        sent_idx_list = self._sent_index_by_scheduled_mono.get(raw_scheduled)
        sent_index: Optional[int] = sent_idx_list.pop(0) if sent_idx_list else None
        if sent_idx_list is not None and not sent_idx_list:
            self._sent_index_by_scheduled_mono.pop(raw_scheduled, None)

        stage_clock = self._stage_clock
        if stage_clock is not None:
            client_shift = 0.0 if self._mono_fn is time.perf_counter else (self._mono_fn() - time.perf_counter())
            _calibrate_metric_timestamps(metric, stage_clock, client_mono_shift=client_shift)

        self.recorded_count += 1
        if is_stage_teardown_cancelled(metric.error):
            self.cancelled_count += 1

        schedule_delay = metric.start_time - metric.scheduled_time
        if schedule_delay > self.max_schedule_delay_sec:
            self.max_schedule_delay_sec = schedule_delay

        if self._breaker_matchers:
            dumped = metric.model_dump(mode="json", exclude_unset=True, exclude_none=True)
            for matcher in self._breaker_matchers:
                hit = matcher.evaluate(dumped, metric.end_time)
                if hit is not None:
                    self.pending_breaker_hits.append(hit)

        compact = compact_from_lifecycle_metric(
            metric,
            self._tokenizer,
            use_server_output_tokens=self._use_server_output_tokens,
        )
        if self._metrics_hub is not None:
            obs_series: dict[str, float] = {"schedule_delay": schedule_delay}
            if metric.error is None:
                obs_series["prompt_tokens"] = float(compact.input_tokens)
                obs_series["output_tokens"] = float(compact.effective_output_tokens)
                obs_series["latency"] = compact.request_latency
                if compact.ttft is not None:
                    obs_series["ttft"] = compact.ttft
                if compact.tpot is not None:
                    obs_series["tpot"] = compact.tpot
                if compact.ntpot is not None:
                    obs_series["ntpot"] = compact.ntpot
            self._metrics_hub.observe_request(
                metric,
                series=obs_series,
                output_tokens=compact.effective_output_tokens if metric.error is None else 0,
                end_time_wall=compact.end_time,
            )
        if self._chunk_writer is not None:
            sealed = self._chunk_writer.append_and_seal(compact)
            if sealed is not None:
                self._submit_sealed_chunk(self._chunk_writer, sealed)

        if self._collect_telemetry and stage_clock is not None:
            stage_t0 = stage_clock.stage_wall_t0_sec
            self.pending_telemetry.append(
                pb.TelemetrySample(
                    end_offset_sec=compact.end_time - stage_t0,
                    scheduled_offset_sec=compact.scheduled_time - stage_t0,
                    sent_index=sent_index if sent_index is not None else 0,
                    has_sent_index=sent_index is not None,
                    failed=compact.error_type is not None and not compact.cancelled,
                    cancelled=compact.cancelled,
                    schedule_delay_sec=schedule_delay,
                    request_latency_sec=compact.request_latency,
                    has_request_latency=compact.error_type is None,
                    ttft_sec=compact.ttft if compact.ttft is not None else 0.0,
                    has_ttft=compact.ttft is not None,
                    ttfo_sec=compact.ttfo if compact.ttfo is not None else 0.0,
                    has_ttfo=compact.ttfo is not None,
                    tpot_sec=compact.tpot if compact.tpot is not None else 0.0,
                    has_tpot=compact.tpot is not None,
                    ntpot_sec=compact.ntpot if compact.ntpot is not None else 0.0,
                    has_ntpot=compact.ntpot is not None,
                    itl_sec=compact.itl if compact.itl is not None else 0.0,
                    has_itl=compact.itl is not None,
                    prompt_tokens=float(compact.input_tokens),
                    has_prompt_tokens=compact.error_type is None,
                    output_tokens=float(compact.effective_output_tokens),
                    has_output_tokens=compact.error_type is None,
                )
            )

    async def drain_pending(self) -> None:
        """Raise any background chunk-compression error observed so far."""
        if self._compression_error is not None:
            raise self._compression_error

    async def flush_stage(self, chunk_writer: GzipChunkWriter) -> None:
        """Seal the trailing buffer and wait for every background chunk compression to finish."""
        sealed = chunk_writer.seal()
        if sealed is not None:
            self._submit_sealed_chunk(chunk_writer, sealed)
        while self._pending_compress_tasks:
            pending = list(self._pending_compress_tasks)
            await asyncio.gather(*pending)
        if self._compression_error is not None:
            raise self._compression_error

    def close(self) -> None:
        """Shut down the chunk-compression executor cleanly."""
        if self._closed:
            return
        self._closed = True
        executor = self._gzip_executor
        self._gzip_executor = None
        if executor is not None:
            executor.shutdown(wait=True)

    def drain_telemetry(self) -> tuple[list[pb.TelemetrySample], list[pb.BreakerHit]]:
        samples = self.pending_telemetry
        hits = self.pending_breaker_hits
        self.pending_telemetry = []
        self.pending_breaker_hits = []
        return samples, hits

    def get_metrics(self) -> list[RequestLifecycleMetric]:
        return []


@dataclass
class _ActiveSessionRuntime:
    session_index: int
    session_id: str
    start_wall: float
    dispatch_calibrated: float
    tasks: list[asyncio.Task[None]]
    done_event: asyncio.Event


class DistributedWorker:
    """Remote worker executing coordinator-assigned stages over gRPC."""

    def __init__(
        self,
        distributed_config: DistributedConfig,
        *,
        initial_config: Optional[Config] = None,
        wall_ns_fn: Callable[[], int] = time.time_ns,
        mono_fn: Callable[[], float] = time.perf_counter,
        mock_latency: float = 0.0,
        metrics_hub: Optional[MetricsHub] = None,
        auto_stop_metrics: bool = True,
    ) -> None:
        self.distributed_config = distributed_config
        self._initial_config = initial_config
        self._wall_ns_fn = wall_ns_fn
        self._mono_fn = mono_fn
        self._mock_latency = mock_latency
        self.metrics_hub: Optional[MetricsHub] = metrics_hub
        self._metrics_server: Optional[PrometheusMetricsServer] = None
        self._metrics_started = False
        self._metrics_linger_sec = 0.0
        self._auto_stop_metrics = auto_stop_metrics

        hostname = socket.gethostname()
        pid = os.getpid()
        self.worker_id = distributed_config.worker_id or f"{hostname}-{pid}-{uuid.uuid4().hex[:8]}"
        self.worker_incarnation = uuid.uuid4().hex

        self.run_id: str = ""
        self.worker_rank: int = -1
        self.num_workers: int = 1
        self.config: Optional[Config] = None
        self.pinned_manifest: Optional[PinnedManifest] = None
        self._api_key: Optional[str] = None
        self._lease_ttl_sec: float = distributed_config.lease_ttl_sec
        self._heartbeat_interval_sec: float = distributed_config.heartbeat_interval_sec
        self._artifact_chunk_requests: int = distributed_config.artifact_chunk_requests
        self._artifact_chunk_interval_sec: float = distributed_config.artifact_chunk_interval_sec
        self._telemetry_interval_sec: float = distributed_config.telemetry_interval_sec
        self._shared_artifact_dir: Optional[Path] = (
            Path(distributed_config.shared_artifact_dir) if distributed_config.shared_artifact_dir else None
        )

        self._client: Optional[ModelServerClient] = None
        self._tokenizer: Optional[CustomTokenizer] = None
        self._datagen: Optional[BaseGenerator] = None
        self._collector: Optional[DistributedWorkerMetricCollector] = None

        self._send_queue: asyncio.Queue[Optional[pb.WorkerMessage]] = asyncio.Queue()
        self._upload_queue: asyncio.Queue[Optional[ClosedArtifactChunk]] = asyncio.Queue()
        self._upload_tasks: list[asyncio.Task[None]] = []
        self._upload_error: Optional[Exception] = None

        self._lease_deadline_mono: float = float("inf")
        self._fenced_event = asyncio.Event()
        self._abort_reason: Optional[str] = None
        self._heartbeat_seq = 0

        # Per-stage live phase counters for heartbeats and stop conditions.
        self._current_stage_id: int = -1
        self._in_flight = 0
        self._streaming = 0
        self._finished = 0
        self._skipped = 0
        self._stage_scheduled_monos: list[float] = []
        self._active_sessions: dict[str, _ActiveSessionRuntime] = {}

        # Stage control signals driven by incoming coordinator messages.
        self._start_stage_msg: Optional[pb.StartStage] = None
        self._start_stage_event = asyncio.Event()
        self._stop_stage_msg: Optional[pb.StopStage] = None
        self._stop_stage_event = asyncio.Event()
        self._stage_halt_event = asyncio.Event()
        self._assign_session_queue: asyncio.Queue[pb.AssignSession] = asyncio.Queue()
        self._prepare_task: Optional[asyncio.Task[None]] = None
        self._stage_task: Optional[asyncio.Task[None]] = None
        self._fast_telemetry: bool = False
        self._shutdown_event = asyncio.Event()
        self._stub: Optional[pb_grpc.DistributedLoadGenStub] = None
        self._active_call: Optional[grpc.aio.StreamStreamCall[pb.WorkerMessage, pb.CoordinatorMessage]] = None

    @property
    def metrics_bound_port(self) -> Optional[int]:
        """TCP port the worker's runtime ``/metrics`` endpoint is bound to, if started."""
        if self._metrics_server is None:
            return None
        return self._metrics_server.bound_port

    def stop_metrics_server(self) -> None:
        """Stop the worker's runtime ``/metrics`` HTTP server if running."""
        if self._metrics_server is not None:
            self._metrics_server.stop()
            self._metrics_server = None

    def _requests_by_phase(self) -> dict[str, int]:
        waiting = max(0, self._in_flight - self._streaming)
        return {
            "waiting": waiting,
            "streaming": self._streaming,
            "queued": self._compute_queued_count(),
        }

    def _worker_fenced_gauge(self) -> int:
        return 1 if self._fenced_event.is_set() else 0

    def _lease_remaining_seconds(self) -> float:
        if self._fenced_event.is_set() or math.isinf(self._lease_deadline_mono):
            return 0.0
        return max(0.0, self._lease_deadline_mono - self._mono_fn())

    def _upload_queue_depth(self) -> int:
        return self._upload_queue.qsize()

    def _ensure_metrics_started(self, cfg: Config) -> None:
        if self._metrics_started:
            return
        worker_cfg = cfg.model_copy(update={"distributed": self.distributed_config})
        if self.metrics_hub is None and worker_cfg.observability.metrics is None:
            self._metrics_started = True
            return
        self._metrics_started = True
        if self.metrics_hub is None:
            self.metrics_hub = build_metrics(worker_cfg)
        self._metrics_server = start_runtime_metrics_server(
            self.metrics_hub.registry,
            worker_cfg.observability.metrics,
        )
        self._metrics_linger_sec = (
            worker_cfg.observability.metrics.linger_seconds if worker_cfg.observability.metrics is not None else 0.0
        )
        self.metrics_hub.on_run_start(
            RunContext(
                config=worker_cfg,
                requests_by_phase=self._requests_by_phase,
                worker=WorkerContext(
                    fenced=self._worker_fenced_gauge,
                    lease_remaining_seconds=self._lease_remaining_seconds,
                    upload_queue_depth=self._upload_queue_depth,
                ),
            )
        )

    def _enqueue_msg(self, msg: pb.WorkerMessage) -> None:
        msg.run_id = self.run_id
        msg.worker_rank = self.worker_rank
        msg.worker_incarnation = self.worker_incarnation
        self._send_queue.put_nowait(msg)

    def _trigger_fence(self) -> None:
        self._fenced_event.set()
        self._stage_halt_event.set()

    def _trigger_stop_stage(self) -> None:
        self._stop_stage_event.set()
        self._stage_halt_event.set()

    def _on_compaction_error(self, exc: Exception) -> None:
        self._abort_reason = f"Worker {self.worker_rank} metric compaction failed: {type(exc).__name__}: {exc}"
        self._trigger_fence()

    def _on_chunk_closed(self, chunk: ClosedArtifactChunk) -> None:
        if chunk.streamed_via_rpc:
            self._upload_queue.put_nowait(chunk)

    async def _chunk_uploader_loop(self) -> None:
        assert self._stub is not None
        while True:
            chunk = await self._upload_queue.get()
            if chunk is None:
                self._upload_queue.task_done()
                return
            try:
                await self._upload_single_chunk(chunk)
                if self.metrics_hub is not None:
                    self.metrics_hub.on_chunk_uploaded(chunk.stage_id, chunk.byte_size)
            except Exception as exc:
                self._upload_error = exc
                if self.metrics_hub is not None:
                    self.metrics_hub.on_chunk_upload_failed(chunk.stage_id)
                logger.error("[Worker %d] failed uploading chunk %s: %s", self.worker_rank, chunk.chunk_id, exc)
                self._trigger_fence()
            finally:
                self._upload_queue.task_done()

    async def _upload_single_chunk(self, chunk: ClosedArtifactChunk) -> None:
        assert self._stub is not None

        async def _parts() -> AsyncIterator[pb.ArtifactChunkUpload]:
            yield pb.ArtifactChunkUpload(
                meta=pb.ArtifactChunkMeta(
                    run_id=self.run_id,
                    stage_id=chunk.stage_id,
                    worker_rank=self.worker_rank,
                    chunk_id=chunk.chunk_id,
                    sha256=chunk.sha256,
                    byte_size=chunk.byte_size,
                    record_count=chunk.record_count,
                )
            )
            data = chunk.compressed_bytes
            for offset in range(0, len(data), _UPLOAD_SLICE_BYTES):
                yield pb.ArtifactChunkUpload(data=data[offset : offset + _UPLOAD_SLICE_BYTES])

        ack = await self._stub.UploadArtifactChunk(_parts())
        if not ack.accepted:
            raise RuntimeError(f"Coordinator rejected artifact chunk {chunk.chunk_id}: {ack.error_message}")

    def _build_runtime_components(self) -> None:
        assert self.config is not None
        if self._client is not None and self._datagen is not None:
            return

        enabled_names = set(self.config.load.circuit_breakers)
        matchers: list[_LocalBreakerMatcher] = []
        if self.config.circuit_breakers and enabled_names:
            for cb_cfg in self.config.circuit_breakers:
                if cb_cfg.name in enabled_names:
                    matchers.append(_LocalBreakerMatcher(cb_cfg))

        # Build tokenizer first so collector has it available immediately.
        use_srv_out = self.config.report.request_lifecycle.use_server_output_tokens
        temp_collector = DistributedWorkerMetricCollector(
            tokenizer=None,
            use_server_output_tokens=use_srv_out,
            breaker_matchers=matchers,
            on_chunk_ready=self._on_chunk_closed,
            on_compaction_error=self._on_compaction_error,
            mono_fn=self._mono_fn,
            metrics_hub=self.metrics_hub,
        )
        # Coordinator already verified readiness and resolved model_name + tokenizer,
        # so workers skip /v1/models probing unless running against MockModelServerClient.
        wait_override = WaitFor.NONE if self.config.server and self.config.server.type != ModelServerType.MOCK else None
        client, tokenizer = build_model_server_client(
            self.config,
            temp_collector,
            api_key_override=self._api_key,
            wait_for_override=wait_override,
            mock_latency=self._mock_latency,
        )
        temp_collector._tokenizer = tokenizer
        self._collector = temp_collector
        self._client = client
        self._tokenizer = tokenizer

        # Seed worker-local numpy RNG independently via SeedSequence before building datagen.
        # Datagens that take an explicit seed from config (Synthetic, Random, SharedPrefix,
        # trace replay) keep their pinned global seed so prefix working sets and sharded indices
        # match single-host runs exactly.
        worker_seed = derive_worker_seed(self.config.load.base_seed, self.worker_rank)
        with _DATAGEN_BUILD_LOCK:
            np.random.seed(worker_seed)
            self._datagen = build_datagen(self.config, self._tokenizer)

    def _compute_queued_count(self) -> int:
        if not self._stage_scheduled_monos:
            return 0
        due = bisect_right(self._stage_scheduled_monos, self._mono_fn())
        return max(0, due - self._finished - self._in_flight)

    async def _lease_watchdog(self) -> None:
        tick = max(0.05, min(0.2, self._lease_ttl_sec / 5.0))
        while not self._shutdown_event.is_set() and not self._fenced_event.is_set():
            if self._mono_fn() > self._lease_deadline_mono:
                self._abort_reason = (
                    f"Worker {self.worker_rank} lease expired after {self._lease_ttl_sec:.2f}s "
                    "without coordinator HeartbeatAck; self-fencing immediately."
                )
                logger.error(self._abort_reason)
                self._trigger_fence()
                if self._active_call is not None:
                    self._active_call.cancel()
                return
            await asyncio.sleep(tick)

    async def _run_heartbeat_loop(self) -> None:
        while not self._shutdown_event.is_set() and not self._fenced_event.is_set():
            interval = (
                min(self._heartbeat_interval_sec, self._telemetry_interval_sec)
                if self._fast_telemetry
                else self._heartbeat_interval_sec
            )
            interval = max(0.05, interval)
            with contextlib.suppress(asyncio.TimeoutError):
                await asyncio.wait_for(self._shutdown_event.wait(), timeout=interval)
            if self._shutdown_event.is_set() or self._fenced_event.is_set():
                return
            self._send_heartbeat(self._current_stage_id)

    def _send_heartbeat(self, stage_id: int) -> None:
        self._heartbeat_seq += 1
        samples, hits = self._collector.drain_telemetry() if self._collector is not None else ([], [])
        self._enqueue_msg(
            pb.WorkerMessage(
                heartbeat=pb.Heartbeat(
                    run_id=self.run_id,
                    stage_id=stage_id,
                    worker_rank=self.worker_rank,
                    seq=self._heartbeat_seq,
                    in_flight=self._in_flight,
                    queued=self._compute_queued_count(),
                    streaming=self._streaming,
                    finished=self._finished,
                    skipped=self._skipped,
                    active_sessions=len(self._active_sessions),
                    telemetry_samples=samples,
                    breaker_hits=hits,
                )
            )
        )

    def _prepare_stage_blocking(self, msg: pb.PrepareStage) -> tuple[int, list[ScheduledRequest]]:
        assert self.config is not None
        if self.pinned_manifest is not None:
            verify_pinned_manifest(self.pinned_manifest)
        self._build_runtime_components()
        assert self._datagen is not None

        planned_local = 0
        prepared_requests: list[ScheduledRequest] = []
        if msg.stage_kind == pb.STAGE_KIND_STANDARD:
            stage = self.config.load.stages[msg.stage_id]
            if not isinstance(stage, StandardLoadStage):
                raise TypeError(f"Stage {msg.stage_id} expected StandardLoadStage, got {type(stage).__name__}")
            if not isinstance(self._datagen, DataGenerator):
                raise TypeError(f"Standard stage {msg.stage_id} requires DataGenerator.")
            offsets = build_global_arrival_offsets(stage, self.config.load.type, int(msg.stage_seed))
            lora_adapters = (
                [c.name for c in self.config.load.lora_traffic_split] if self.config.load.lora_traffic_split else None
            )
            lora_weights = (
                [c.split for c in self.config.load.lora_traffic_split] if self.config.load.lora_traffic_split else None
            )
            prepared_requests = build_worker_stage_requests(
                msg.stage_id,
                offsets,
                self._datagen,
                self.worker_rank,
                self.num_workers,
                lora_adapters=lora_adapters,
                lora_weights=lora_weights,
                stage_seed=int(msg.stage_seed),
            )
            planned_local = len(prepared_requests)
        elif msg.stage_kind == pb.STAGE_KIND_SESSION_REPLAY:
            if not isinstance(self._datagen, SessionGenerator):
                raise TypeError(f"Session stage {msg.stage_id} requires SessionGenerator.")
            # Touch session count during prepare so trace indexes/caches are warm before READY.
            _ = self._datagen.get_session_count()
        else:
            raise ValueError(f"Unsupported stage kind: {msg.stage_kind}")
        return planned_local, prepared_requests

    async def _handle_prepare_stage(self, msg: pb.PrepareStage) -> None:
        assert self.config is not None
        if self._stage_task is not None and not self._stage_task.done():
            await self._stage_task
        # Reset live per-stage counters BEFORE switching _current_stage_id so the
        # run-wide heartbeat loop never reports the previous stage's finished count
        # under the new stage_id.
        self._in_flight = 0
        self._streaming = 0
        self._finished = 0
        self._skipped = 0
        self._stage_scheduled_monos = []
        self._active_sessions.clear()
        self._current_stage_id = msg.stage_id
        self._start_stage_msg = None
        self._start_stage_event.clear()
        self._stop_stage_msg = None
        self._stop_stage_event.clear()
        if not self._fenced_event.is_set():
            self._stage_halt_event.clear()
        while not self._assign_session_queue.empty():
            self._assign_session_queue.get_nowait()

        t0 = self._mono_fn()
        try:
            planned_local, prepared_requests = await asyncio.to_thread(self._prepare_stage_blocking, msg)
            if self._fenced_event.is_set() or self._shutdown_event.is_set():
                return

            prefetch_sec = self._mono_fn() - t0
            self._enqueue_msg(
                pb.WorkerMessage(
                    stage_ready=pb.StageReady(
                        run_id=self.run_id,
                        stage_id=msg.stage_id,
                        worker_rank=self.worker_rank,
                        prefetch_duration_sec=prefetch_sec,
                        planned_local_requests=planned_local,
                        manifest_verified=True,
                    )
                )
            )
            if msg.stage_kind == pb.STAGE_KIND_STANDARD:
                self._stage_task = asyncio.create_task(self._execute_standard_stage(msg.stage_id, prepared_requests))
            else:
                self._stage_task = asyncio.create_task(self._execute_session_stage(msg.stage_id))
        except Exception as exc:
            logger.exception("[Worker %d] PrepareStage %d failed", self.worker_rank, msg.stage_id)
            self._enqueue_msg(
                pb.WorkerMessage(
                    stage_ready=pb.StageReady(
                        run_id=self.run_id,
                        stage_id=msg.stage_id,
                        worker_rank=self.worker_rank,
                        prefetch_duration_sec=self._mono_fn() - t0,
                        planned_local_requests=0,
                        manifest_verified=False,
                        error_message=f"{type(exc).__name__}: {exc}",
                    )
                )
            )

    async def _wait_for_start_or_fence(self) -> Optional[pb.StartStage]:
        start_wait = asyncio.create_task(self._start_stage_event.wait())
        fence_wait = asyncio.create_task(self._fenced_event.wait())
        stop_wait = asyncio.create_task(self._stop_stage_event.wait())
        _done, pending = await asyncio.wait(
            {start_wait, fence_wait, stop_wait},
            return_when=asyncio.FIRST_COMPLETED,
        )
        for task in pending:
            task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await asyncio.gather(*pending, return_exceptions=True)
        if self._fenced_event.is_set():
            return None
        if self._start_stage_msg is not None:
            return self._start_stage_msg
        return None

    async def _execute_standard_stage(self, stage_id: int, scheduled: list[ScheduledRequest]) -> None:
        assert self.config is not None
        assert self._client is not None
        assert self._datagen is not None
        assert self._collector is not None

        start_msg = await self._wait_for_start_or_fence()
        if start_msg is None:
            return

        stage = self.config.load.stages[stage_id]
        assert isinstance(stage, StandardLoadStage)
        stage_clock = StageClock(
            start_msg.stage_wall_t0_ns,
            start_msg.clock_offset_ns,
            wall_ns_fn=self._wall_ns_fn,
            mono_fn=self._mono_fn,
        )
        self._lease_deadline_mono = self._mono_fn() + self._lease_ttl_sec

        output_dir = (self._shared_artifact_dir / self.run_id) if self._shared_artifact_dir is not None else None
        chunk_writer = GzipChunkWriter(
            self.run_id,
            stage_id,
            self.worker_rank,
            max_records=self._artifact_chunk_requests,
            max_interval_sec=self._artifact_chunk_interval_sec,
            output_dir=output_dir,
        )
        has_measured_stop = bool(stage.predicate.terms or stage.predicate.signals)
        has_breakers = bool(self.config.load.circuit_breakers)
        self._collector.configure_stage(stage_clock, chunk_writer, collect_telemetry=has_measured_stop)

        self._in_flight = 0
        self._streaming = 0
        self._finished = 0
        self._skipped = 0
        self._stage_scheduled_monos = [stage_clock.local_mono_for_offset(r.offset_sec) for r in scheduled]
        self._fast_telemetry = has_measured_stop or has_breakers
        stage_ctx = StageContext(stage_id=stage_id, worker_planned_requests=len(scheduled))
        if self.metrics_hub is not None:
            self.metrics_hub.on_stage_start(stage_ctx)

        max_conc = self.config.load.worker_max_concurrency
        semaphore: Optional[asyncio.Semaphore] = asyncio.Semaphore(max_conc) if max_conc > 0 else None
        active_tasks: set[asyncio.Task[None]] = set()
        dropped_requests = 0

        async def _run_one(req: ScheduledRequest, target_mono: float) -> None:
            nonlocal dropped_requests
            inflight = False
            streaming = False
            acquired = False

            def on_first_token() -> None:
                nonlocal streaming
                if not streaming:
                    streaming = True
                    self._streaming += 1

            try:
                if self._stage_halt_event.is_set():
                    dropped_requests += 1
                    return
                if semaphore is not None:
                    await semaphore.acquire()
                    acquired = True
                    if self._stage_halt_event.is_set():
                        dropped_requests += 1
                        return

                assert self._datagen is not None
                assert self._client is not None
                assert self._collector is not None
                materialized = LazyLoadDataMixin.get_request(self._datagen, req.data)
                self._collector.register_sent_index(target_mono, req.global_index)
                self._in_flight += 1
                inflight = True
                watch_first_token(on_first_token)
                await self._client.process_request(materialized, stage_id, target_mono, req.lora_adapter)
            except asyncio.CancelledError:
                if not inflight:
                    dropped_requests += 1
                raise
            except Exception as exc:
                logger.exception("[Worker %d] request %d failed: %s", self.worker_rank, req.global_index, exc)
                if not inflight:
                    self._skipped += 1
            finally:
                if inflight:
                    self._in_flight -= 1
                    self._finished += 1
                if streaming:
                    self._streaming -= 1
                if acquired and semaphore is not None:
                    semaphore.release()

        try:
            mono_fn = self._mono_fn
            halt_event = self._stage_halt_event
            scheduled_monos = self._stage_scheduled_monos
            for idx, req in enumerate(scheduled):
                if halt_event.is_set():
                    dropped_requests += len(scheduled) - idx
                    break
                target_mono = scheduled_monos[idx]
                # Task-free pacing loop: use bare sleep for short sub-5ms waits (zero
                # per-request waiter task churn) and re-check clock to never fire early (#1104).
                rem = target_mono - mono_fn()
                while rem > 0 and not halt_event.is_set():
                    if rem > 0.005:
                        with contextlib.suppress(asyncio.TimeoutError):
                            await asyncio.wait_for(halt_event.wait(), timeout=rem)
                    else:
                        await asyncio.sleep(rem)
                    rem = target_mono - mono_fn()
                if halt_event.is_set():
                    dropped_requests += len(scheduled) - idx
                    break

                req_task = asyncio.create_task(_run_one(req, target_mono))
                active_tasks.add(req_task)
                req_task.add_done_callback(active_tasks.discard)

            # Wait for all still-active tasks to finish, OR StopStage / fence.
            if active_tasks:
                remaining_tasks = list(active_tasks)

                async def _await_all_requests() -> None:
                    await asyncio.gather(*remaining_tasks, return_exceptions=True)

                async def _wait_halt() -> None:
                    await halt_event.wait()

                gather_task: asyncio.Task[None] = asyncio.create_task(_await_all_requests())
                wait_halt: asyncio.Task[None] = asyncio.create_task(_wait_halt())
                _done_futs, pending_futs = await asyncio.wait(
                    {gather_task, wait_halt},
                    return_when=asyncio.FIRST_COMPLETED,
                )
                for pf in pending_futs:
                    if pf is not gather_task:
                        pf.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await asyncio.gather(*(pf for pf in pending_futs if pf is not gather_task), return_exceptions=True)

                if self._fenced_event.is_set():
                    for rt in remaining_tasks:
                        if not rt.done():
                            rt.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await asyncio.gather(*remaining_tasks, return_exceptions=True)
                    return

                if not gather_task.done() and self._stop_stage_msg is not None:
                    grace_mono = stage_clock.local_mono_for_coord_wall_ns(self._stop_stage_msg.grace_deadline_wall_ns)
                    grace_rem = max(0.0, grace_mono - self._mono_fn())
                    if grace_rem > 0:
                        with contextlib.suppress(asyncio.TimeoutError):
                            await asyncio.wait_for(asyncio.shield(gather_task), timeout=grace_rem)
                    if not gather_task.done():
                        for rt in remaining_tasks:
                            if not rt.done():
                                rt.cancel()
                        with contextlib.suppress(asyncio.CancelledError):
                            await asyncio.gather(*remaining_tasks, return_exceptions=True)
                else:
                    await gather_task

            # Ensure all queued metrics have compacted into telemetry/breaker queues before
            # pushing the final heartbeat so stop_condition and breakers observe every request.
            await self._collector.drain_pending()
            self._send_heartbeat(stage_id)

            # Wait for coordinator StopStage barrier before closing stage (unless already received).
            if not halt_event.is_set():
                await halt_event.wait()
            if self._fenced_event.is_set():
                return

            # Flush final gzip chunk on the background thread and wait for all RPC uploads before StageDone.
            await self._collector.flush_stage(chunk_writer)
            await self._upload_queue.join()
            if self._upload_error is not None:
                raise self._upload_error

            LocalUserSession.clear_instances()
            chunk_refs = [
                pb.ArtifactChunkRef(
                    chunk_id=c.chunk_id,
                    sha256=c.sha256,
                    byte_size=c.byte_size,
                    record_count=c.record_count,
                    relative_path=c.relative_path,
                    streamed_via_rpc=c.streamed_via_rpc,
                )
                for c in chunk_writer.closed_chunks
            ]
            self._enqueue_msg(
                pb.WorkerMessage(
                    stage_done=pb.StageDone(
                        run_id=self.run_id,
                        stage_id=stage_id,
                        worker_rank=self.worker_rank,
                        finished_requests=self._finished,
                        skipped_requests=self._skipped,
                        cancelled_requests=self._collector.cancelled_count,
                        dropped_requests=dropped_requests,
                        dropped_requests_exact=True,
                        max_schedule_delay_sec=self._collector.max_schedule_delay_sec,
                        stage_end_wall_sec=stage_clock.to_calibrated_seconds(self._mono_fn()),
                        artifact_chunks=chunk_refs,
                    )
                )
            )
        except Exception as exc:
            logger.exception("[Worker %d] stage %d failed", self.worker_rank, stage_id)
            self._enqueue_msg(
                pb.WorkerMessage(
                    worker_error=pb.WorkerError(
                        run_id=self.run_id,
                        stage_id=stage_id,
                        worker_rank=self.worker_rank,
                        fatal=True,
                        error_type=type(exc).__name__,
                        error_message=str(exc),
                        traceback_text=traceback.format_exc(),
                    )
                )
            )
        finally:
            self._fast_telemetry = False
            self._stage_scheduled_monos = []
            if self.metrics_hub is not None:
                self.metrics_hub.on_stage_end(stage_ctx)

    async def _execute_session_stage(self, stage_id: int) -> None:
        assert self.config is not None
        assert self._client is not None
        assert isinstance(self._datagen, SessionGenerator)
        assert self._collector is not None

        start_msg = await self._wait_for_start_or_fence()
        if start_msg is None:
            return

        stage_clock = StageClock(
            start_msg.stage_wall_t0_ns,
            start_msg.clock_offset_ns,
            wall_ns_fn=self._wall_ns_fn,
            mono_fn=self._mono_fn,
        )
        self._lease_deadline_mono = self._mono_fn() + self._lease_ttl_sec

        output_dir = (self._shared_artifact_dir / self.run_id) if self._shared_artifact_dir is not None else None
        chunk_writer = GzipChunkWriter(
            self.run_id,
            stage_id,
            self.worker_rank,
            max_records=self._artifact_chunk_requests,
            max_interval_sec=self._artifact_chunk_interval_sec,
            output_dir=output_dir,
        )
        has_breakers = bool(self.config.load.circuit_breakers)
        self._collector.configure_stage(stage_clock, chunk_writer, collect_telemetry=False)

        self._in_flight = 0
        self._streaming = 0
        self._finished = 0
        self._skipped = 0
        self._active_sessions.clear()
        self._fast_telemetry = has_breakers
        stage_ctx = StageContext(stage_id=stage_id)
        if self.metrics_hub is not None:
            self.metrics_hub.on_stage_start(stage_ctx)

        max_conc = self.config.load.worker_max_concurrency
        semaphore: Optional[asyncio.Semaphore] = asyncio.Semaphore(max_conc) if max_conc > 0 else None
        datagen = self._datagen
        client = self._client
        if isinstance(datagen, ReplayGraphSessionGeneratorBase) and datagen.session_completion_queue is None:
            datagen.session_completion_queue = queue.Queue()
        lora_adapters = [c.name for c in self.config.load.lora_traffic_split] if self.config.load.lora_traffic_split else None
        lora_weights = [c.split for c in self.config.load.lora_traffic_split] if self.config.load.lora_traffic_split else None
        lora_rng = np.random.default_rng(derive_worker_seed(self.config.load.base_seed, self.worker_rank))
        session_runner_tasks: list[asyncio.Task[None]] = []
        dropped_requests = 0

        async def _run_session_event(
            session_id: str,
            lazy_data: InferenceAPIData,
            lora_adapter: Optional[str],
        ) -> None:
            nonlocal dropped_requests
            inflight = False
            streaming = False
            acquired = False

            def on_first_token() -> None:
                nonlocal streaming
                if not streaming:
                    streaming = True
                    self._streaming += 1

            try:
                materialized = LazyLoadDataMixin.get_request(datagen, lazy_data)
                # Defer session graph eviction to _run_assigned_session so build_session_metric()
                # can read session_graph_state after all events finish.
                if isinstance(materialized, SessionChatCompletionAPIData):
                    materialized.generator = None
                wait_pred = getattr(materialized, "wait_for_predecessors_and_substitute", None)
                if callable(wait_pred):
                    await wait_pred()
                if getattr(materialized, "skip_request", False):
                    self._skipped += 1
                    return
                if self._stop_stage_event.is_set() or self._fenced_event.is_set():
                    dropped_requests += 1
                    return
                if semaphore is not None:
                    await semaphore.acquire()
                    acquired = True
                if self._stop_stage_event.is_set() or self._fenced_event.is_set():
                    dropped_requests += 1
                    return
                skip_failed = getattr(materialized, "skip_if_session_failed", None)
                if callable(skip_failed) and skip_failed("post-permit check"):
                    self._skipped += 1
                    return
                self._in_flight += 1
                inflight = True
                watch_first_token(on_first_token)
                scheduled_mono = self._mono_fn()
                await client.process_request(materialized, stage_id, scheduled_mono, lora_adapter)
            except asyncio.CancelledError:
                if not inflight:
                    dropped_requests += 1
                raise
            except Exception as exc:
                logger.exception("[Worker %d] session %s event failed: %s", self.worker_rank, session_id, exc)
                if not inflight:
                    self._skipped += 1
            finally:
                if inflight:
                    self._in_flight -= 1
                    self._finished += 1
                if streaming:
                    self._streaming -= 1
                if acquired and semaphore is not None:
                    semaphore.release()

        def _evict_session(sid: str) -> None:
            evict_fn = getattr(datagen, "evict_worker_session", None)
            if callable(evict_fn):
                evict_fn(sid)
            else:
                datagen.cleanup_session(sid)

        async def _run_assigned_session(assign: pb.AssignSession) -> None:
            session_idx = int(assign.session_index)
            runtime: Optional[_ActiveSessionRuntime] = None
            try:
                is_buildable = getattr(datagen, "is_session_buildable", None)
                if callable(is_buildable) and not is_buildable(session_idx):
                    self._enqueue_msg(
                        pb.WorkerMessage(
                            session_completed=pb.SessionCompleted(
                                run_id=self.run_id,
                                stage_id=stage_id,
                                worker_rank=self.worker_rank,
                                session_index=session_idx,
                                session_id=assign.session_id,
                                skipped=True,
                            )
                        )
                    )
                    return

                session_info = datagen.get_session_info(session_idx)
                session_id = str(session_info["session_id"])
                datagen.activate_session(session_id)
                start_mono = self._mono_fn()
                start_calibrated = stage_clock.to_calibrated_seconds(start_mono)
                events = datagen.get_session_events(session_idx)

                event_tasks: list[asyncio.Task[None]] = []
                for ev in events:
                    ev.session_id = session_id
                    ev.stage_id = stage_id
                    lora: Optional[str] = None
                    if lora_adapters and lora_weights:
                        lora = str(lora_rng.choice(lora_adapters, p=lora_weights))
                    event_tasks.append(asyncio.create_task(_run_session_event(session_id, ev, lora)))

                runtime = _ActiveSessionRuntime(
                    session_index=session_idx,
                    session_id=session_id,
                    start_wall=start_calibrated,
                    dispatch_calibrated=start_calibrated,
                    tasks=event_tasks,
                    done_event=asyncio.Event(),
                )
                self._active_sessions[session_id] = runtime
                await asyncio.gather(*event_tasks, return_exceptions=True)
                if self._fenced_event.is_set() or self._stop_stage_event.is_set():
                    return
                # Drain in-process session_completion_queue into session_graph_state before building metrics.
                datagen.check_session_completed(session_id)
                end_calibrated = stage_clock.to_calibrated_seconds(self._mono_fn())
                metric: SessionLifecycleMetric = datagen.build_session_metric(
                    session_id, stage_id, start_calibrated, end_calibrated
                )
                metric.dispatch_perf_counter = start_calibrated
                self._active_sessions.pop(session_id, None)
                _evict_session(session_id)
                self._enqueue_msg(
                    pb.WorkerMessage(
                        session_completed=pb.SessionCompleted(
                            run_id=self.run_id,
                            stage_id=stage_id,
                            worker_rank=self.worker_rank,
                            session_index=session_idx,
                            session_id=session_id,
                            skipped=False,
                            session_metric_json=metric.model_dump_json(),
                        )
                    )
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.exception("[Worker %d] assigned session %s failed", self.worker_rank, assign.session_id)
                self._enqueue_msg(
                    pb.WorkerMessage(
                        worker_error=pb.WorkerError(
                            run_id=self.run_id,
                            stage_id=stage_id,
                            worker_rank=self.worker_rank,
                            fatal=True,
                            error_type=type(exc).__name__,
                            error_message=str(exc),
                            traceback_text=traceback.format_exc(),
                        )
                    )
                )
            finally:
                if runtime is not None:
                    runtime.done_event.set()

        try:
            while not self._stop_stage_event.is_set() and not self._fenced_event.is_set():
                assign_wait = asyncio.create_task(self._assign_session_queue.get())
                stop_wait = asyncio.create_task(self._stop_stage_event.wait())
                fence_wait = asyncio.create_task(self._fenced_event.wait())
                done, pending = await asyncio.wait(
                    {assign_wait, stop_wait, fence_wait},
                    return_when=asyncio.FIRST_COMPLETED,
                )
                for p in pending:
                    p.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await asyncio.gather(*pending, return_exceptions=True)

                if self._fenced_event.is_set() or self._stop_stage_event.is_set():
                    break
                if assign_wait in done:
                    assign_msg = assign_wait.result()
                    session_runner_tasks.append(asyncio.create_task(_run_assigned_session(assign_msg)))

            if self._fenced_event.is_set():
                for runtime in list(self._active_sessions.values()):
                    for t in runtime.tasks:
                        if not t.done():
                            t.cancel()
                for st in session_runner_tasks:
                    if not st.done():
                        st.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await asyncio.gather(*session_runner_tasks, return_exceptions=True)
                return

            # Gracefully wind down active sessions until grace_deadline_wall_ns.
            all_event_tasks = [t for rt in self._active_sessions.values() for t in rt.tasks if not t.done()]
            if all_event_tasks and self._stop_stage_msg is not None:
                grace_mono = stage_clock.local_mono_for_coord_wall_ns(self._stop_stage_msg.grace_deadline_wall_ns)
                grace_rem = max(0.0, grace_mono - self._mono_fn())
                gather_ev: asyncio.Future[list[object]] = asyncio.gather(*all_event_tasks, return_exceptions=True)
                if grace_rem > 0:
                    with contextlib.suppress(asyncio.TimeoutError):
                        await asyncio.wait_for(asyncio.shield(gather_ev), timeout=grace_rem)
                if not gather_ev.done():
                    for t in all_event_tasks:
                        if not t.done():
                            t.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await gather_ev

            truncated_json: list[str] = []
            flush_incomplete = getattr(datagen, "flush_incomplete_sessions", None)
            if callable(flush_incomplete):
                flush_incomplete()
            end_calibrated = stage_clock.to_calibrated_seconds(self._mono_fn())
            for sid, rt in list(self._active_sessions.items()):
                completed_flag = datagen.check_session_completed(sid)
                sm: SessionLifecycleMetric = datagen.build_session_metric(sid, stage_id, rt.start_wall, end_calibrated)
                sm.dispatch_perf_counter = rt.dispatch_calibrated
                if not completed_flag:
                    sm.truncated = True
                truncated_json.append(sm.model_dump_json())
                _evict_session(sid)
            self._active_sessions.clear()

            if session_runner_tasks:
                with contextlib.suppress(asyncio.CancelledError):
                    await asyncio.gather(*session_runner_tasks, return_exceptions=True)

            await self._collector.flush_stage(chunk_writer)
            await self._upload_queue.join()
            if self._upload_error is not None:
                raise self._upload_error

            chunk_refs = [
                pb.ArtifactChunkRef(
                    chunk_id=c.chunk_id,
                    sha256=c.sha256,
                    byte_size=c.byte_size,
                    record_count=c.record_count,
                    relative_path=c.relative_path,
                    streamed_via_rpc=c.streamed_via_rpc,
                )
                for c in chunk_writer.closed_chunks
            ]
            self._enqueue_msg(
                pb.WorkerMessage(
                    stage_done=pb.StageDone(
                        run_id=self.run_id,
                        stage_id=stage_id,
                        worker_rank=self.worker_rank,
                        finished_requests=self._finished,
                        skipped_requests=self._skipped,
                        cancelled_requests=self._collector.cancelled_count,
                        dropped_requests=dropped_requests,
                        dropped_requests_exact=True,
                        max_schedule_delay_sec=self._collector.max_schedule_delay_sec,
                        stage_end_wall_sec=end_calibrated,
                        artifact_chunks=chunk_refs,
                        truncated_session_metrics_json=truncated_json,
                    )
                )
            )
        except Exception as exc:
            logger.exception("[Worker %d] session stage %d failed", self.worker_rank, stage_id)
            self._enqueue_msg(
                pb.WorkerMessage(
                    worker_error=pb.WorkerError(
                        run_id=self.run_id,
                        stage_id=stage_id,
                        worker_rank=self.worker_rank,
                        fatal=True,
                        error_type=type(exc).__name__,
                        error_message=str(exc),
                        traceback_text=traceback.format_exc(),
                    )
                )
            )
        finally:
            self._fast_telemetry = False
            if self.metrics_hub is not None:
                self.metrics_hub.on_stage_end(stage_ctx)

    async def run(self) -> None:
        """Connect to the coordinator and run until clean Shutdown, AbortRun, or lease fence.

        Before registration completes (``worker_rank < 0``), transient
        ``StatusCode.UNAVAILABLE`` errors (such as a Kubernetes coordinator pod
        still finishing model/tokenizer resolution or DNS propagation) are
        retried with bounded backoff up to ``distributed_config.startup_timeout_sec``.
        Once registered, any stream error or disconnect immediately self-fences
        with zero retries.
        """
        options = [
            ("grpc.max_send_message_length", _GRPC_MAX_MESSAGE_BYTES),
            ("grpc.max_receive_message_length", _GRPC_MAX_MESSAGE_BYTES),
            ("grpc.keepalive_time_ms", 5_000),
            ("grpc.keepalive_timeout_ms", 3_000),
            ("grpc.keepalive_permit_without_calls", 1),
        ]
        if self._initial_config is not None and (
            self._initial_config.observability.metrics is not None or self.metrics_hub is not None
        ):
            self._ensure_metrics_started(self._initial_config)

        connect_deadline = self._mono_fn() + self.distributed_config.startup_timeout_sec
        retry_backoff_sec = 0.2
        attempt = 0

        while True:
            attempt += 1
            should_retry = False
            self._send_queue = asyncio.Queue()

            async with grpc.aio.insecure_channel(self.distributed_config.coordinator_address, options=options) as channel:
                self._stub = pb_grpc.DistributedLoadGenStub(channel)

                async def _outbound() -> AsyncIterator[pb.WorkerMessage]:
                    while True:
                        item = await self._send_queue.get()
                        if item is None:
                            return
                        yield item

                # Queue initial registration before opening the bidirectional stream.
                self._send_queue.put_nowait(
                    pb.WorkerMessage(
                        worker_incarnation=self.worker_incarnation,
                        register_worker=pb.RegisterWorker(
                            worker_id=self.worker_id,
                            hostname=socket.gethostname(),
                            pid=os.getpid(),
                            cpu_count=os.cpu_count() or 1,
                            worker_incarnation=self.worker_incarnation,
                            local_clock_wall_ns=self._wall_ns_fn(),
                        ),
                    )
                )

                call = self._stub.ControlStream(_outbound())
                self._active_call = call
                uploader_task = asyncio.create_task(self._chunk_uploader_loop())
                watchdog_task: Optional[asyncio.Task[None]] = None
                heartbeat_task: Optional[asyncio.Task[None]] = None

                try:
                    async for coord_msg in call:
                        which = coord_msg.WhichOneof("payload")
                        if which == "register_ack":
                            ack = coord_msg.register_ack
                            self.run_id = ack.run_id
                            self.worker_rank = ack.worker_rank
                            self.num_workers = ack.num_workers
                            self._lease_ttl_sec = ack.lease_ttl_sec
                            self._heartbeat_interval_sec = ack.heartbeat_interval_sec
                            self._artifact_chunk_requests = ack.artifact_chunk_requests
                            self._artifact_chunk_interval_sec = ack.artifact_chunk_interval_sec
                            self._telemetry_interval_sec = ack.telemetry_interval_sec
                            self._shared_artifact_dir = Path(ack.shared_artifact_dir) if ack.shared_artifact_dir else None
                            self._api_key = ack.api_key or None
                            self.config = deserialize_resolved_config(ack.resolved_config_json)
                            self._ensure_metrics_started(self.config)
                            self.pinned_manifest = PinnedManifest.from_json(ack.pinned_manifest_json)
                            self._lease_deadline_mono = self._mono_fn() + max(self._lease_ttl_sec, 10.0)
                            watchdog_task = asyncio.create_task(self._lease_watchdog())
                            heartbeat_task = asyncio.create_task(self._run_heartbeat_loop())
                            logger.info(
                                "[Worker %d/%d] registered for run %s (lease_ttl=%.1fs)",
                                self.worker_rank,
                                self.num_workers,
                                self.run_id,
                                self._lease_ttl_sec,
                            )
                        elif which == "clock_ping":
                            recv_wall = self._wall_ns_fn()
                            ping = coord_msg.clock_ping
                            send_wall = self._wall_ns_fn()
                            send_mono = int(self._mono_fn() * 1_000_000_000)
                            self._enqueue_msg(
                                pb.WorkerMessage(
                                    clock_pong=pb.ClockPong(
                                        probe_id=ping.probe_id,
                                        t1_coord_wall_ns=ping.t1_coord_wall_ns,
                                        t2_worker_recv_wall_ns=recv_wall,
                                        t3_worker_send_wall_ns=send_wall,
                                        t3_worker_mono_ns=send_mono,
                                    )
                                )
                            )
                        elif which == "prepare_stage":
                            self._prepare_task = asyncio.create_task(self._handle_prepare_stage(coord_msg.prepare_stage))
                        elif which == "start_stage":
                            self._start_stage_msg = coord_msg.start_stage
                            self._lease_deadline_mono = self._mono_fn() + self._lease_ttl_sec
                            self._start_stage_event.set()
                        elif which == "heartbeat_ack":
                            self._lease_deadline_mono = self._mono_fn() + self._lease_ttl_sec
                        elif which == "assign_session":
                            self._assign_session_queue.put_nowait(coord_msg.assign_session)
                        elif which == "stop_stage":
                            self._stop_stage_msg = coord_msg.stop_stage
                            self._trigger_stop_stage()
                        elif which == "abort_run":
                            self._abort_reason = coord_msg.abort_run.reason
                            logger.error("[Worker %d] Coordinator aborted run: %s", self.worker_rank, self._abort_reason)
                            self._trigger_fence()
                            break
                        elif which == "shutdown":
                            logger.info("[Worker %d] Shutdown received for run %s", self.worker_rank, self.run_id)
                            self._shutdown_event.set()
                            break
                except asyncio.CancelledError:
                    if not self._fenced_event.is_set() and not self._shutdown_event.is_set():
                        raise
                except grpc.aio.AioRpcError as exc:
                    remaining = connect_deadline - self._mono_fn()
                    if (
                        self.worker_rank < 0
                        and exc.code() == grpc.StatusCode.UNAVAILABLE
                        and not self._shutdown_event.is_set()
                        and not self._fenced_event.is_set()
                        and remaining > 0
                    ):
                        should_retry = True
                        sleep_for = min(retry_backoff_sec, remaining)
                        logger.info(
                            "Coordinator %s unavailable on startup attempt %d (%s); retrying in %.2fs (%.1fs remaining).",
                            self.distributed_config.coordinator_address,
                            attempt,
                            exc.details(),
                            sleep_for,
                            remaining,
                        )
                    elif not self._shutdown_event.is_set() and not self._fenced_event.is_set():
                        self._abort_reason = f"Control stream broken ({exc.code()}): {exc.details()}"
                        logger.error("[Worker %d] %s; self-fencing.", self.worker_rank, self._abort_reason)
                        self._trigger_fence()
                finally:
                    self._active_call = None
                    if not should_retry:
                        if not self._shutdown_event.is_set() and not self._fenced_event.is_set():
                            # Control stream ended before explicit Shutdown: self-fence immediately.
                            self._abort_reason = "Coordinator control stream closed unexpectedly; self-fencing."
                            self._trigger_fence()

                        if self._prepare_task is not None and not self._prepare_task.done():
                            self._prepare_task.cancel()
                            with contextlib.suppress(asyncio.CancelledError):
                                await self._prepare_task

                        if self._stage_task is not None and not self._stage_task.done():
                            with contextlib.suppress(asyncio.CancelledError):
                                await self._stage_task

                        self._shutdown_event.set()

                    if heartbeat_task is not None:
                        heartbeat_task.cancel()
                        with contextlib.suppress(asyncio.CancelledError):
                            await heartbeat_task
                    if watchdog_task is not None:
                        watchdog_task.cancel()
                        with contextlib.suppress(asyncio.CancelledError):
                            await watchdog_task

                    self._upload_queue.put_nowait(None)
                    with contextlib.suppress(asyncio.CancelledError):
                        await uploader_task

                    self._send_queue.put_nowait(None)
                    if not should_retry and self._collector is not None:
                        self._collector.close()
                    if not should_retry and self._client is not None:
                        close_fn = getattr(self._client, "close", None)
                        if callable(close_fn):
                            res = close_fn()
                            if asyncio.iscoroutine(res):
                                await res

            if not should_retry:
                break
            remaining = connect_deadline - self._mono_fn()
            if remaining <= 0:
                self._abort_reason = (
                    f"Timed out after {self.distributed_config.startup_timeout_sec:.1f}s waiting to connect to "
                    f"coordinator at {self.distributed_config.coordinator_address}."
                )
                self._trigger_fence()
                break
            await asyncio.sleep(min(retry_backoff_sec, remaining))
            retry_backoff_sec = min(retry_backoff_sec * 1.5, 2.0)

        run_end_mono = self._mono_fn()
        if self._auto_stop_metrics and self._metrics_server is not None:
            await linger_runtime_metrics_async(
                self._metrics_server,
                self._metrics_linger_sec,
                run_end_mono,
                mono_fn=self._mono_fn,
            )
            self._metrics_server = None

        if self._fenced_event.is_set():
            reason = self._abort_reason or "Worker fenced due to lease expiration or coordinator abort."
            if "lease expired" in reason.lower():
                raise WorkerLeaseExpiredError(reason)
            raise WorkerAbortedError(reason)
