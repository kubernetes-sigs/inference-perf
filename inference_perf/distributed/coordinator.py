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
"""Distributed load generation coordinator runtime.

Runs a single-process gRPC control plane with no external broker:
* Resolves model name, tokenizer, and pinned dataset/trace manifests once.
* Registers all configured workers and validates NTP-style RTT clock skew.
* Executes two-phase READY/START/STOP/STAGE_DONE barriers across workers.
* Evaluates fleet-global ``SimpleCircuitBreaker`` and ``StopConditionMonitor``.
* Dynamically schedules session replay workloads longest-first (LPT).
* Fails the entire run immediately on any worker loss or lease timeout, keeping
  closed raw chunks tagged ``status: "FAILED"`` and emitting no passing reports.
* Streams closed gzip chunks into memory-bounded numeric aggregators to produce
  exact fleet reports on clean completion.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import logging
import tempfile
import time
import uuid
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import AsyncIterator, Callable, Optional, Sequence

import grpc
import grpc.aio

from inference_perf.apis import SessionLifecycleMetric
from inference_perf.circuit_breaker.simple_breaker import SimpleCircuitBreaker
from inference_perf.circuit_breaker.triggers.base import HitSample
from inference_perf.client.modelserver.metrics import BaseMetrics
from inference_perf.client.server_metrics.base import (
    ModelServerMetrics,
    PerfRuntimeParameters,
    StageRuntimeInfo,
    StageStatus,
)
from inference_perf.client.server_metrics.prometheus_client import PrometheusMetricsClient
from inference_perf.config import (
    Config,
    DistributedConfig,
    StandardLoadStage,
    TraceSessionReplayLoadStage,
)
from inference_perf.datagen.base import SessionGenerator
from inference_perf.distributed.artifacts import (
    RunManifest,
    StreamingSummaryAggregator,
    enrich_sessions_from_chunks,
    iter_chunk_records,
)
from inference_perf.distributed.clock import (
    ClockCalibration,
    ClockProbeResult,
    calibrate_worker_clock,
    validate_clock_skew,
)
from inference_perf.distributed.factory import (
    build_datagen,
    build_model_server_client,
    build_server_metrics_client,
    build_storage_clients,
    is_session_replay_data,
    linger_runtime_metrics_async,
    serialize_resolved_config,
    start_runtime_metrics_server,
)
from inference_perf.distributed.manifest import (
    PinnedManifest,
    SessionPlanItem,
    build_pinned_manifest,
    plan_sessions_lpt,
)
from inference_perf.distributed.proto import distributed_pb2 as pb
from inference_perf.distributed.proto import distributed_pb2_grpc as pb_grpc
from inference_perf.distributed.sharding import build_global_arrival_offsets, derive_stage_seed
from inference_perf.loadgen.stop_condition import StopConditionMonitor
from inference_perf.metrics.request_collector import LocalRequestMetricCollector
from inference_perf.metrics.session_collector import SessionMetricsCollector
from inference_perf.observability.metrics import (
    CoordinatorContext,
    MetricsHub,
    PrometheusMetricsServer,
    RunContext,
    StageContext,
    build_metrics,
)
from inference_perf.reportgen import ReportGenerator
from inference_perf.utils import CustomTokenizer, ReportFile
from inference_perf.utils.numeric.expression import Observation

logger = logging.getLogger(__name__)

_CLOCK_PROBE_ROUNDS = 5
_GRPC_MAX_MESSAGE_BYTES = 64 * 1024 * 1024
_TEARDOWN_MARGIN_SEC = 15.0


class DistributedRunFailedError(RuntimeError):
    """Raised when a distributed run fails due to worker loss, lease expiry, or accounting mismatch."""


@dataclass
class _WorkerPeer:
    worker_rank: int
    worker_id: str
    hostname: str
    pid: int
    cpu_count: int
    incarnation: str
    send_queue: asyncio.Queue[Optional[pb.CoordinatorMessage]] = field(default_factory=asyncio.Queue)
    last_seen_mono: float = 0.0
    alive: bool = True
    drop_outbound: bool = False
    calibration: Optional[ClockCalibration] = None

    # Live per-stage counters updated by heartbeats.
    in_flight: int = 0
    queued: int = 0
    streaming: int = 0
    finished: int = 0
    skipped: int = 0
    active_sessions: int = 0

    def send(self, run_id: str, msg: pb.CoordinatorMessage) -> None:
        if self.drop_outbound:
            return
        msg.run_id = run_id
        self.send_queue.put_nowait(msg)


@dataclass
class DistributedRunResult:
    """Outputs of a completed distributed run."""

    run_id: str
    manifest_path: Path
    artifact_dir: Path
    reports: list[ReportFile]
    max_clock_skew_ms: float
    stage_runtime_info: dict[int, StageRuntimeInfo]


class _CoordinatorServicer(pb_grpc.DistributedLoadGenServicer):
    """gRPC servicer delegating worker streams and chunk uploads to ``DistributedCoordinator``."""

    def __init__(self, coordinator: "DistributedCoordinator") -> None:
        self._coordinator = coordinator

    async def ControlStream(
        self,
        request_iterator: AsyncIterator[pb.WorkerMessage],
        context: grpc.aio.ServicerContext[pb.WorkerMessage, pb.CoordinatorMessage],
    ) -> AsyncIterator[pb.CoordinatorMessage]:
        async for outbound in self._coordinator._handle_worker_stream(request_iterator, context):
            yield outbound

    async def UploadArtifactChunk(
        self,
        request_iterator: AsyncIterator[pb.ArtifactChunkUpload],
        context: grpc.aio.ServicerContext[pb.ArtifactChunkUpload, pb.ArtifactChunkAck],
    ) -> pb.ArtifactChunkAck:
        return await self._coordinator._handle_chunk_upload(request_iterator)


class DistributedCoordinator:
    """Single-process gRPC coordinator for multi-pod ``inference-perf`` runs."""

    def __init__(
        self,
        config: Config,
        *,
        run_id: Optional[str] = None,
        artifact_dir: Optional[Path] = None,
        wall_ns_fn: Callable[[], int] = time.time_ns,
        mono_fn: Callable[[], float] = time.perf_counter,
        save_reports: bool = True,
        metrics_hub: Optional[MetricsHub] = None,
        auto_stop_metrics: bool = True,
    ) -> None:
        if config.distributed is None:
            raise ValueError("DistributedCoordinator requires config.distributed to be set.")
        self.config = config
        self.distributed_config: DistributedConfig = config.distributed
        self.run_id = run_id or f"run-{uuid.uuid4().hex[:12]}"
        self._wall_ns_fn = wall_ns_fn
        self._mono_fn = mono_fn
        self._save_reports_enabled = save_reports
        self.metrics_hub: MetricsHub = metrics_hub if metrics_hub is not None else build_metrics(config)
        self._metrics_server: Optional[PrometheusMetricsServer] = None
        self._metrics_started = False
        self._auto_stop_metrics = auto_stop_metrics
        self._watchdog_active = False
        self._stage_workers_lost: dict[int, list[str]] = defaultdict(list)
        self._failure_cause: Optional[str] = None

        if artifact_dir is not None:
            self.artifact_dir = artifact_dir
        elif self.distributed_config.shared_artifact_dir is not None:
            self.artifact_dir = Path(self.distributed_config.shared_artifact_dir) / self.run_id
        elif config.storage and config.storage.local_storage:
            self.artifact_dir = Path(config.storage.local_storage.path) / f"distributed-{self.run_id}"
        else:
            self.artifact_dir = Path(tempfile.mkdtemp(prefix=f"inference-perf-dist-{self.run_id}-"))
        self.artifact_dir.mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.artifact_dir / "run_manifest.json"

        self._resolved_config_json: str = ""
        self._api_key: str = ""
        self._pinned_manifest: Optional[PinnedManifest] = None
        self._tokenizer: Optional[CustomTokenizer] = None
        self._model_server_metrics_metadata: Optional[BaseMetrics] = None
        self._session_datagen: Optional[SessionGenerator] = None

        self._server: Optional[grpc.aio.Server] = None
        self.bound_port: int = 0

        self._peers_lock = asyncio.Lock()
        self._peers: dict[int, _WorkerPeer] = {}
        self._all_registered_event = asyncio.Event()

        # Pending RPC handshake tables keyed by (worker_rank, id).
        self._clock_pongs: dict[tuple[int, int], asyncio.Future[tuple[pb.ClockPong, int]]] = {}
        self._stage_ready: dict[int, dict[int, pb.StageReady]] = defaultdict(dict)
        self._stage_ready_events: dict[int, asyncio.Event] = {}
        self._stage_done: dict[int, dict[int, pb.StageDone]] = defaultdict(dict)
        self._stage_done_events: dict[int, asyncio.Event] = {}
        self._session_completed_queue: asyncio.Queue[pb.SessionCompleted] = asyncio.Queue()

        # Global breaker and stop-condition state for the active stage.
        self._breakers: dict[str, SimpleCircuitBreaker] = {}
        self._active_stop_monitor: Optional[StopConditionMonitor] = None
        self._active_stage_id: int = -1
        self._stage_running: bool = False
        self._active_stage_t0_sec: float = 0.0
        self._stage_stop_reason_event = asyncio.Event()
        self._stage_stop_reason: pb.StopReason = pb.STOP_REASON_UNSPECIFIED

        self._run_failed_event = asyncio.Event()
        self._failure_reason: Optional[str] = None
        self._run_complete = False
        self._session_cursor = 0

        # Recorded outputs across stages.
        self._stage_runtime_info: dict[int, StageRuntimeInfo] = {}
        self._recorded_chunks: dict[
            str, tuple[Path, str, int, int, int]
        ] = {}  # chunk_id -> (path, sha256, stage_id, rank, count)
        self._stage_chunk_ids: dict[int, list[str]] = defaultdict(list)
        self._session_metrics: list[SessionLifecycleMetric] = []
        self._max_clock_skew_ms: float = 0.0
        self._manifest = RunManifest(
            run_id=self.run_id,
            status="RUNNING",
            num_workers=self.distributed_config.num_workers,
            max_clock_skew_budget_ms=self.distributed_config.max_clock_skew_ms,
        )

    def _resolve_once(self) -> None:
        """Resolve server readiness, model_name, tokenizer, distribution counts, and pinned manifest once."""
        if self.config.server is None:
            raise ValueError("Coordinator config requires 'server' to be configured.")
        if not self.config.load.stages:
            raise ValueError("Coordinator config requires at least one stage in load.stages.")

        # Resolve model_name, server readiness, and tokenizer once on the coordinator.
        temp_collector = LocalRequestMetricCollector()
        api_key = self.config.server.api_key.get_secret_value() if self.config.server.api_key else ""
        self._api_key = api_key
        client, tokenizer = build_model_server_client(self.config, temp_collector, api_key_override=api_key or None)
        self._tokenizer = tokenizer
        self._model_server_metrics_metadata = client.get_prometheus_metric_metadata()

        # Copy resolved model_name and tokenizer back into config so every worker sees identical settings.
        if self.config.server.model_name is None:
            inferred_model = getattr(client, "model_name", None)
            if isinstance(inferred_model, str) and inferred_model:
                self.config.server.model_name = inferred_model
        if (self.config.tokenizer is None or not self.config.tokenizer.pretrained_model_name_or_path) and (
            client.tokenizer_config is not None
        ):
            self.config.tokenizer = client.tokenizer_config

        # Build lightweight session index once on the coordinator for LPT dynamic scheduling.
        if is_session_replay_data(self.config.data.type):
            dg = build_datagen(self.config, self._tokenizer)
            if not isinstance(dg, SessionGenerator):
                raise TypeError(f"Expected SessionGenerator for {self.config.data.type.value}")
            self._session_datagen = dg

        self._pinned_manifest = build_pinned_manifest(self.config)
        self._resolved_config_json = serialize_resolved_config(self.config)

        # Initialize fleet-global circuit breakers on the coordinator.
        self._breakers.clear()
        enabled = set(self.config.load.circuit_breakers)
        if self.config.circuit_breakers and enabled:
            for cb_cfg in self.config.circuit_breakers:
                if cb_cfg.name in enabled:
                    self._breakers[cb_cfg.name] = SimpleCircuitBreaker(cb_cfg)

        self._manifest.pinned_manifest = {
            "data_type": self._pinned_manifest.data_type,
            "hf_dataset_path": self._pinned_manifest.hf_dataset_path,
            "hf_revision": self._pinned_manifest.hf_revision,
            "files": [
                {
                    "uri": f.uri,
                    "digest_kind": f.digest_kind,
                    "digest": f.digest,
                    "byte_size": f.byte_size,
                }
                for f in self._pinned_manifest.files
            ],
        }
        self._manifest.write(self.manifest_path)

    @property
    def metrics_bound_port(self) -> Optional[int]:
        """TCP port the coordinator's runtime ``/metrics`` endpoint is bound to, if started."""
        if self._metrics_server is None:
            return None
        return self._metrics_server.bound_port

    def stop_metrics_server(self) -> None:
        """Stop the coordinator's runtime ``/metrics`` HTTP server if running."""
        if self._metrics_server is not None:
            self._metrics_server.stop()
            self._metrics_server = None

    def _workers_registered_count(self) -> int:
        return len(self._peers)

    def _workers_alive_count(self) -> int:
        return sum(1 for peer in self._peers.values() if peer.alive)

    def _clock_skew_seconds(self) -> float:
        return self._max_clock_skew_ms / 1000.0

    def _max_lease_age_seconds(self) -> float:
        if not self._watchdog_active:
            return 0.0
        now_mono = self._mono_fn()
        return max((max(0.0, now_mono - peer.last_seen_mono) for peer in self._peers.values() if peer.alive), default=0.0)

    def _ensure_metrics_started(self) -> None:
        if self._metrics_started:
            return
        self._metrics_started = True
        self._metrics_server = start_runtime_metrics_server(
            self.metrics_hub.registry,
            self.config.observability.metrics,
        )
        self.metrics_hub.on_run_start(
            RunContext(
                config=self.config,
                coordinator=CoordinatorContext(
                    workers_expected=self.distributed_config.num_workers,
                    workers_registered=self._workers_registered_count,
                    workers_alive=self._workers_alive_count,
                    clock_skew_seconds=self._clock_skew_seconds,
                    max_lease_age_seconds=self._max_lease_age_seconds,
                ),
            )
        )

    async def start(self) -> int:
        """Resolve config once (off the event loop) and start listening for worker gRPC connections."""
        self._ensure_metrics_started()
        await asyncio.to_thread(self._resolve_once)
        options = [
            ("grpc.max_send_message_length", _GRPC_MAX_MESSAGE_BYTES),
            ("grpc.max_receive_message_length", _GRPC_MAX_MESSAGE_BYTES),
            ("grpc.keepalive_time_ms", 5_000),
            ("grpc.keepalive_timeout_ms", 3_000),
            ("grpc.keepalive_permit_without_calls", 1),
            ("grpc.http2.min_recv_ping_interval_without_data_ms", 1_000),
        ]
        server = grpc.aio.server(options=options)
        pb_grpc.add_DistributedLoadGenServicer_to_server(_CoordinatorServicer(self), server)
        bound = server.add_insecure_port(self.distributed_config.coordinator_address)
        if bound == 0:
            raise RuntimeError(f"Failed to bind gRPC coordinator on {self.distributed_config.coordinator_address}")
        await server.start()
        self._server = server
        self.bound_port = bound
        logger.info(
            "Distributed coordinator started for run %s on %s (bound port %d, expecting %d worker(s))",
            self.run_id,
            self.distributed_config.coordinator_address,
            self.bound_port,
            self.distributed_config.num_workers,
        )
        return self.bound_port

    async def stop_server(self) -> None:
        if self._server is not None:
            await self._server.stop(grace=2.0)
            self._server = None

    def _fail_run(self, reason: str, *, cause: str = "RunFailed") -> None:
        """Mark the entire run FAILED, write forensic manifest, and abort surviving workers."""
        if self._run_failed_event.is_set():
            return
        self._failure_reason = reason
        self._failure_cause = cause
        self._run_failed_event.set()
        self._stage_stop_reason_event.set()
        self._manifest.status = "FAILED"
        self._manifest.failure_reason = reason
        self._manifest.write(self.manifest_path)
        self.metrics_hub.on_run_failed(cause)
        if self._active_stage_id >= 0 and cause in ("WorkerLost", "LeaseExpired", "WorkerError", "ControlStreamError"):
            self._stage_workers_lost[self._active_stage_id].append(cause)
        logger.error("Distributed run %s FAILED: %s", self.run_id, reason)
        for peer in list(self._peers.values()):
            if peer.alive:
                peer.send(self.run_id, pb.CoordinatorMessage(abort_run=pb.AbortRun(run_id=self.run_id, reason=reason)))

    async def _handle_chunk_upload(self, request_iterator: AsyncIterator[pb.ArtifactChunkUpload]) -> pb.ArtifactChunkAck:
        meta: Optional[pb.ArtifactChunkMeta] = None
        buf = bytearray()
        async for part in request_iterator:
            which = part.WhichOneof("part")
            if which == "meta":
                meta = part.meta
            elif which == "data":
                buf.extend(part.data)
        if meta is None:
            return pb.ArtifactChunkAck(chunk_id="", accepted=False, error_message="Missing ArtifactChunkMeta.")
        if meta.run_id != self.run_id:
            return pb.ArtifactChunkAck(
                chunk_id=meta.chunk_id,
                accepted=False,
                error_message=f"Fencing token mismatch: expected run_id={self.run_id}, got {meta.run_id}.",
            )
        raw = bytes(buf)
        actual_sha = hashlib.sha256(raw).hexdigest()
        if len(raw) != meta.byte_size or actual_sha != meta.sha256:
            return pb.ArtifactChunkAck(
                chunk_id=meta.chunk_id,
                accepted=False,
                error_message=(
                    f"Chunk digest/size mismatch: expected sha256={meta.sha256} ({meta.byte_size} bytes), "
                    f"got sha256={actual_sha} ({len(raw)} bytes)."
                ),
            )
        rel_path = f"chunks/worker_{meta.worker_rank}/{meta.chunk_id}.jsonl.gz"
        target = self.artifact_dir / rel_path
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(".gz.tmp")
        tmp.write_bytes(raw)
        tmp.replace(target)

        self._record_chunk(
            meta.chunk_id, target, actual_sha, meta.stage_id, meta.worker_rank, meta.record_count, rel_path, True
        )
        return pb.ArtifactChunkAck(chunk_id=meta.chunk_id, accepted=True)

    def _record_chunk(
        self,
        chunk_id: str,
        path: Path,
        sha256: str,
        stage_id: int,
        worker_rank: int,
        record_count: int,
        relative_path: str,
        streamed_via_rpc: bool,
    ) -> None:
        if chunk_id in self._recorded_chunks:
            return
        self._recorded_chunks[chunk_id] = (path, sha256, stage_id, worker_rank, record_count)
        self._stage_chunk_ids[stage_id].append(chunk_id)
        self._manifest.chunks.append(
            {
                "chunk_id": chunk_id,
                "stage_id": stage_id,
                "worker_rank": worker_rank,
                "sha256": sha256,
                "byte_size": path.stat().st_size,
                "record_count": record_count,
                "relative_path": relative_path,
                "streamed_via_rpc": streamed_via_rpc,
            }
        )
        self._manifest.write(self.manifest_path)
        self.metrics_hub.on_chunk_received(stage_id)

    async def _handle_worker_stream(
        self,
        request_iterator: AsyncIterator[pb.WorkerMessage],
        context: grpc.aio.ServicerContext[pb.WorkerMessage, pb.CoordinatorMessage],
    ) -> AsyncIterator[pb.CoordinatorMessage]:
        peer: Optional[_WorkerPeer] = None

        async def _reader() -> None:
            nonlocal peer
            try:
                async for msg in request_iterator:
                    which = msg.WhichOneof("payload")
                    now_mono = self._mono_fn()
                    if which == "register_worker":
                        reg = msg.register_worker
                        async with self._peers_lock:
                            if len(self._peers) >= self.distributed_config.num_workers:
                                await context.abort(
                                    grpc.StatusCode.RESOURCE_EXHAUSTED,
                                    f"Coordinator already registered {self.distributed_config.num_workers} worker(s).",
                                )
                                return
                            rank = len(self._peers)
                            peer = _WorkerPeer(
                                worker_rank=rank,
                                worker_id=reg.worker_id,
                                hostname=reg.hostname,
                                pid=reg.pid,
                                cpu_count=reg.cpu_count,
                                incarnation=reg.worker_incarnation,
                                last_seen_mono=now_mono,
                            )
                            self._peers[rank] = peer
                            self._manifest.workers.append(
                                {
                                    "worker_rank": rank,
                                    "worker_id": reg.worker_id,
                                    "hostname": reg.hostname,
                                    "pid": reg.pid,
                                    "cpu_count": reg.cpu_count,
                                    "incarnation": reg.worker_incarnation,
                                }
                            )
                            assert self._pinned_manifest is not None
                            peer.send(
                                self.run_id,
                                pb.CoordinatorMessage(
                                    register_ack=pb.RegisterAck(
                                        run_id=self.run_id,
                                        worker_rank=rank,
                                        num_workers=self.distributed_config.num_workers,
                                        resolved_config_json=self._resolved_config_json,
                                        pinned_manifest_json=self._pinned_manifest.to_json(),
                                        lease_ttl_sec=self.distributed_config.lease_ttl_sec,
                                        heartbeat_interval_sec=self.distributed_config.heartbeat_interval_sec,
                                        artifact_chunk_requests=self.distributed_config.artifact_chunk_requests,
                                        artifact_chunk_interval_sec=self.distributed_config.artifact_chunk_interval_sec,
                                        telemetry_interval_sec=self.distributed_config.telemetry_interval_sec,
                                        shared_artifact_dir=self.distributed_config.shared_artifact_dir or "",
                                        api_key=self._api_key,
                                    )
                                ),
                            )
                            if len(self._peers) == self.distributed_config.num_workers:
                                self._all_registered_event.set()
                        continue

                    if peer is None:
                        continue
                    if msg.run_id != self.run_id or msg.worker_incarnation != peer.incarnation:
                        logger.warning(
                            "Ignoring message with stale fencing token (run_id=%s, rank=%d)", msg.run_id, msg.worker_rank
                        )
                        continue
                    peer.last_seen_mono = now_mono

                    if which == "clock_pong":
                        t4_wall_ns = self._wall_ns_fn()
                        pong = msg.clock_pong
                        fut = self._clock_pongs.get((peer.worker_rank, pong.probe_id))
                        if fut is not None and not fut.done():
                            fut.set_result((pong, t4_wall_ns))
                    elif which == "stage_ready":
                        ready = msg.stage_ready
                        self._stage_ready[ready.stage_id][peer.worker_rank] = ready
                        if not ready.manifest_verified or ready.error_message:
                            self._fail_run(
                                f"Worker {peer.worker_rank} failed PrepareStage {ready.stage_id}: {ready.error_message}",
                                cause="PrepareStageFailed",
                            )
                        ev = self._stage_ready_events.get(ready.stage_id)
                        if ev is not None and len(self._stage_ready[ready.stage_id]) >= self.distributed_config.num_workers:
                            ev.set()
                    elif which == "heartbeat":
                        self._handle_heartbeat(peer, msg.heartbeat)
                    elif which == "session_completed":
                        self._session_completed_queue.put_nowait(msg.session_completed)
                    elif which == "stage_done":
                        done_msg = msg.stage_done
                        if done_msg.error_message:
                            self._fail_run(
                                f"Worker {peer.worker_rank} failed StageDone {done_msg.stage_id}: {done_msg.error_message}",
                                cause="StageDoneFailed",
                            )
                        self._stage_done[done_msg.stage_id][peer.worker_rank] = done_msg
                        ev = self._stage_done_events.get(done_msg.stage_id)
                        if ev is not None and len(self._stage_done[done_msg.stage_id]) >= self.distributed_config.num_workers:
                            ev.set()
                    elif which == "worker_error":
                        err = msg.worker_error
                        if err.fatal:
                            self._fail_run(
                                f"Worker {peer.worker_rank} fatal {err.error_type} in stage {err.stage_id}: {err.error_message}",
                                cause="WorkerError",
                            )
            except Exception as exc:
                if not self._run_complete and not self._run_failed_event.is_set():
                    rank_desc = peer.worker_rank if peer is not None else -1
                    self._fail_run(
                        f"Worker {rank_desc} control stream error: {type(exc).__name__}: {exc}",
                        cause="ControlStreamError",
                    )
            finally:
                if peer is not None:
                    peer.alive = False
                    peer.send_queue.put_nowait(None)
                    if not self._run_complete and not self._run_failed_event.is_set():
                        self._fail_run(
                            f"Worker {peer.worker_rank} ({peer.worker_id}) disconnected before run completed.",
                            cause="WorkerLost",
                        )

        reader_task = asyncio.create_task(_reader())
        try:
            # Wait briefly until peer is registered so we have its outbound queue.
            while peer is None and not reader_task.done():
                await asyncio.sleep(0.01)
            if peer is None:
                return
            while True:
                out_msg = await peer.send_queue.get()
                if out_msg is None:
                    return
                yield out_msg
        finally:
            if not reader_task.done():
                reader_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await reader_task

    def _fleet_phases(self) -> dict[str, int]:
        in_flight = sum(p.in_flight for p in self._peers.values())
        streaming = sum(p.streaming for p in self._peers.values())
        queued = sum(p.queued for p in self._peers.values())
        streaming = max(0, min(streaming, in_flight))
        return {"queued": queued, "waiting": in_flight - streaming, "streaming": streaming}

    def _handle_heartbeat(self, peer: _WorkerPeer, hb: pb.Heartbeat) -> None:
        if self._stage_running and hb.stage_id == self._active_stage_id:
            peer.in_flight = int(hb.in_flight)
            peer.queued = int(hb.queued)
            peer.streaming = int(hb.streaming)
            peer.finished = int(hb.finished)
            peer.skipped = int(hb.skipped)
            peer.active_sessions = int(hb.active_sessions)

            # Feed fleet-global circuit breakers from worker-evaluated JMESPath hits.
            for hit in hb.breaker_hits:
                breaker = self._breakers.get(hit.breaker_name)
                if breaker is None or not hit.matched:
                    continue
                sample = HitSample(hit.sample_time_sec, int(hit.hit))
                for trigger in breaker._triggers:
                    trigger.update(sample)
                    if trigger.fired():
                        breaker._open = True
                if breaker.is_open() and not self._stage_stop_reason_event.is_set():
                    logger.warning("Fleet-global circuit breaker '%s' opened during stage %d.", breaker.name, hb.stage_id)
                    self._stage_stop_reason = pb.STOP_REASON_CIRCUIT_BREAKER
                    self._stage_stop_reason_event.set()

            # Feed fleet-global StopConditionMonitor (#823) from batched compact samples.
            monitor = self._active_stop_monitor
            if monitor is not None and monitor.met_at is None and hb.telemetry_samples:
                phases = self._fleet_phases()
                now_sec = self._wall_ns_fn() / 1_000_000_000.0
                for s in hb.telemetry_samples:
                    values: dict[str, float] = {"schedule_delay": s.schedule_delay_sec}
                    if not s.failed and not s.cancelled:
                        if s.has_request_latency:
                            values["latency"] = s.request_latency_sec
                        if s.has_ttft:
                            values["ttft"] = s.ttft_sec
                        if s.has_tpot:
                            values["tpot"] = s.tpot_sec
                        if s.has_ntpot:
                            values["ntpot"] = s.ntpot_sec
                        if s.has_prompt_tokens:
                            values["prompt_tokens"] = s.prompt_tokens
                        if s.has_output_tokens:
                            values["output_tokens"] = s.output_tokens
                    obs = Observation(
                        t=s.end_offset_sec,
                        failed=s.failed,
                        values=values,
                        sent_index=int(s.sent_index) if s.has_sent_index else None,
                        cancelled=s.cancelled,
                    )
                    stage_now = max(s.end_offset_sec, now_sec - self._active_stage_t0_sec)
                    monitor.state.observe(obs, stage_now)
                    monitor._evaluate(self._active_stage_t0_sec + stage_now, phases)
                    if monitor.met_at is not None and not self._stage_stop_reason_event.is_set():
                        logger.info(
                            "Fleet-global stop_condition held at t=%.2fs for stage %d: %s",
                            monitor.met_at,
                            hb.stage_id,
                            monitor.values_when_met,
                        )
                        self._stage_stop_reason = pb.STOP_REASON_STOP_CONDITION
                        self._stage_stop_reason_event.set()
                        break

        lease_deadline_ns = self._wall_ns_fn() + int(self.distributed_config.lease_ttl_sec * 1_000_000_000)
        peer.send(
            self.run_id,
            pb.CoordinatorMessage(
                heartbeat_ack=pb.HeartbeatAck(
                    run_id=self.run_id,
                    stage_id=hb.stage_id,
                    seq=hb.seq,
                    lease_deadline_wall_ns=lease_deadline_ns,
                )
            ),
        )

    async def _lease_watchdog(self, done_event: asyncio.Event) -> None:
        tick = max(0.05, min(0.2, self.distributed_config.lease_ttl_sec / 5.0))
        while not done_event.is_set() and not self._run_failed_event.is_set():
            now_mono = self._mono_fn()
            for peer in list(self._peers.values()):
                if not peer.alive:
                    self._fail_run(f"Worker {peer.worker_rank} ({peer.worker_id}) died mid-run.", cause="WorkerLost")
                    return
                if (now_mono - peer.last_seen_mono) > self.distributed_config.lease_ttl_sec:
                    self._fail_run(
                        f"Worker {peer.worker_rank} ({peer.worker_id}) missed heartbeat lease "
                        f"({now_mono - peer.last_seen_mono:.2f}s > {self.distributed_config.lease_ttl_sec:.2f}s).",
                        cause="LeaseExpired",
                    )
                    return
            await asyncio.sleep(tick)

    async def _calibrate_all_clocks(self) -> float:
        calibrations: list[ClockCalibration] = []
        loop = asyncio.get_running_loop()
        for rank in sorted(self._peers):
            peer = self._peers[rank]
            probes: list[ClockProbeResult] = []
            for probe_id in range(_CLOCK_PROBE_ROUNDS):
                fut: asyncio.Future[tuple[pb.ClockPong, int]] = loop.create_future()
                self._clock_pongs[(rank, probe_id)] = fut
                t1_wall_ns = self._wall_ns_fn()
                peer.send(
                    self.run_id,
                    pb.CoordinatorMessage(clock_ping=pb.ClockPing(probe_id=probe_id, t1_coord_wall_ns=t1_wall_ns)),
                )
                try:
                    pong, t4_wall_ns = await asyncio.wait_for(fut, timeout=10.0)
                except asyncio.TimeoutError as exc:
                    raise DistributedRunFailedError(f"Worker {rank} timed out during clock calibration.") from exc
                finally:
                    self._clock_pongs.pop((rank, probe_id), None)
                probes.append(
                    ClockProbeResult(
                        probe_id=probe_id,
                        t1_coord_wall_ns=t1_wall_ns,
                        t2_worker_recv_wall_ns=pong.t2_worker_recv_wall_ns,
                        t3_worker_send_wall_ns=pong.t3_worker_send_wall_ns,
                        t4_coord_recv_wall_ns=t4_wall_ns,
                    )
                )
            cal = calibrate_worker_clock(rank, probes)
            peer.calibration = cal
            calibrations.append(cal)
            logger.info(
                "Clock calibration for worker %d: offset=%.2fms, rtt=%.2fms",
                rank,
                cal.offset_ns / 1_000_000.0,
                cal.rtt_ms,
            )

        if calibrations:
            self._max_clock_skew_ms = max(cal.abs_offset_ms for cal in calibrations)
        max_skew = validate_clock_skew(calibrations, self.distributed_config.max_clock_skew_ms)
        self._max_clock_skew_ms = max_skew
        self._manifest.max_clock_skew_ms = max_skew
        self._manifest.write(self.manifest_path)
        return max_skew

    async def _await_or_fail(
        self, event: asyncio.Event, timeout: float, label: str, *, timeout_cause: str = "BarrierTimeout"
    ) -> None:
        ev_task = asyncio.create_task(event.wait())
        fail_task = asyncio.create_task(self._run_failed_event.wait())
        done, pending = await asyncio.wait({ev_task, fail_task}, timeout=timeout, return_when=asyncio.FIRST_COMPLETED)
        for p in pending:
            p.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await asyncio.gather(*pending, return_exceptions=True)
        if self._run_failed_event.is_set():
            raise DistributedRunFailedError(self._failure_reason or f"Run failed while waiting for {label}.")
        if ev_task not in done:
            self._fail_run(f"Timed out after {timeout:.1f}s waiting for {label}.", cause=timeout_cause)
            raise DistributedRunFailedError(self._failure_reason or f"Timed out waiting for {label}.")

    def _reset_stage_counters(self, stage_id: int) -> None:
        self._stage_running = False
        self._active_stage_id = stage_id
        self._stage_stop_reason_event.clear()
        self._stage_stop_reason = pb.STOP_REASON_UNSPECIFIED
        self._active_stop_monitor = None
        for cb in self._breakers.values():
            cb.reset()
        for peer in self._peers.values():
            peer.in_flight = 0
            peer.queued = 0
            peer.streaming = 0
            peer.finished = 0
            peer.skipped = 0
            peer.active_sessions = 0
            peer.last_seen_mono = self._mono_fn()

    def _register_stage_done_chunks(self, stage_id: int, done_msgs: Sequence[pb.StageDone]) -> None:
        for done in done_msgs:
            for ref in done.artifact_chunks:
                if ref.chunk_id in self._recorded_chunks:
                    continue
                path = self.artifact_dir / ref.relative_path
                if not path.is_file():
                    self._fail_run(
                        f"Stage {stage_id}: worker {done.worker_rank} reported chunk {ref.chunk_id} at {path}, "
                        "but file does not exist.",
                        cause="ArtifactError",
                    )
                    raise DistributedRunFailedError(self._failure_reason or "Missing worker artifact chunk.")
                actual_sha = hashlib.sha256(path.read_bytes()).hexdigest()
                if actual_sha != ref.sha256:
                    self._fail_run(
                        f"Stage {stage_id}: digest mismatch for worker {done.worker_rank} chunk {ref.chunk_id}.",
                        cause="ArtifactError",
                    )
                    raise DistributedRunFailedError(self._failure_reason or "Artifact chunk digest mismatch.")
                self._record_chunk(
                    ref.chunk_id,
                    path,
                    ref.sha256,
                    stage_id,
                    done.worker_rank,
                    int(ref.record_count),
                    ref.relative_path,
                    ref.streamed_via_rpc,
                )

    async def _run_standard_stage(self, stage_id: int, stage: StandardLoadStage) -> None:
        self._reset_stage_counters(stage_id)
        stage_seed = derive_stage_seed(self.config.load.base_seed, stage_id)
        offsets = build_global_arrival_offsets(stage, self.config.load.type, stage_seed)
        planned_total = len(offsets)

        self._stage_ready[stage_id].clear()
        self._stage_ready_events[stage_id] = asyncio.Event()
        self._stage_done[stage_id].clear()
        self._stage_done_events[stage_id] = asyncio.Event()

        for peer in self._peers.values():
            peer.send(
                self.run_id,
                pb.CoordinatorMessage(
                    prepare_stage=pb.PrepareStage(
                        run_id=self.run_id,
                        stage_id=stage_id,
                        stage_kind=pb.STAGE_KIND_STANDARD,
                        stage_seed=stage_seed,
                        planned_total_requests=planned_total,
                    )
                ),
            )
        await self._await_or_fail(
            self._stage_ready_events[stage_id],
            self.distributed_config.startup_timeout_sec,
            f"Stage {stage_id} READY barrier",
        )

        # Verify partition completeness across all workers before sending a single request.
        sum_planned = sum(int(r.planned_local_requests) for r in self._stage_ready[stage_id].values())
        if sum_planned != planned_total:
            self._fail_run(
                f"Stage {stage_id} sharding mismatch: sum(worker planned)={sum_planned} != global planned={planned_total}.",
                cause="ShardingMismatch",
            )
            raise DistributedRunFailedError(self._failure_reason or "Sharding count mismatch.")

        now_wall_ns = self._wall_ns_fn()
        stage_wall_t0_ns = now_wall_ns + int(self.distributed_config.start_lead_time_sec * 1_000_000_000)
        stage_wall_t0_sec = stage_wall_t0_ns / 1_000_000_000.0
        self._active_stage_t0_sec = stage_wall_t0_sec

        has_measured_stop = bool(stage.predicate.terms or stage.predicate.signals)
        stop_monitor: Optional[StopConditionMonitor] = None
        if has_measured_stop:
            stop_monitor = StopConditionMonitor(
                stage_id,
                stage.predicate,
                stage.stop_settings.hold,
                use_server_output_tokens=self.config.report.request_lifecycle.use_server_output_tokens,
            )
            stop_monitor.start(stage_wall_t0_sec)
            self._active_stop_monitor = stop_monitor

        final_finished: Optional[int] = None
        final_skipped: Optional[int] = None
        stage_ctx = StageContext(
            stage_id=stage_id,
            planned_requests=planned_total,
            requests_finished=lambda: (
                final_finished if final_finished is not None else sum(p.finished + p.skipped for p in self._peers.values())
            ),
            requests_skipped=lambda: (
                final_skipped if final_skipped is not None else sum(p.skipped for p in self._peers.values())
            ),
            workers_lost=lambda: tuple(self._stage_workers_lost.get(stage_id, ())),
        )
        self.metrics_hub.on_stage_start(stage_ctx)

        lease_deadline_ns = stage_wall_t0_ns + int(self.distributed_config.lease_ttl_sec * 1_000_000_000)
        self._stage_running = True
        try:
            for peer in self._peers.values():
                assert peer.calibration is not None
                peer.last_seen_mono = self._mono_fn() + self.distributed_config.start_lead_time_sec
                peer.send(
                    self.run_id,
                    pb.CoordinatorMessage(
                        start_stage=pb.StartStage(
                            run_id=self.run_id,
                            stage_id=stage_id,
                            stage_wall_t0_ns=stage_wall_t0_ns,
                            clock_offset_ns=peer.calibration.offset_ns,
                            lease_deadline_wall_ns=lease_deadline_ns,
                        )
                    ),
                )

            effective_duration = float(stage.effective_duration)
            stage_status = StageStatus.COMPLETED

            # Wait until all requests complete, idle window elapses, stop_condition holds, breaker opens, or worker fails.
            while True:
                if self._run_failed_event.is_set():
                    raise DistributedRunFailedError(self._failure_reason or "Worker failure during stage.")

                now_sec = self._wall_ns_fn() / 1_000_000_000.0
                if stop_monitor is not None and now_sec >= stage_wall_t0_sec:
                    stop_monitor.tick(now_sec, self._fleet_phases())
                    if stop_monitor.met_at is not None and not self._stage_stop_reason_event.is_set():
                        self._stage_stop_reason = pb.STOP_REASON_STOP_CONDITION
                        self._stage_stop_reason_event.set()

                if self._stage_stop_reason_event.is_set():
                    if self._stage_stop_reason == pb.STOP_REASON_CIRCUIT_BREAKER:
                        stage_status = StageStatus.FAILED
                    break

                fleet_done = sum(p.finished + p.skipped for p in self._peers.values())
                if planned_total == 0:
                    if now_sec >= stage_wall_t0_sec + effective_duration:
                        self._stage_stop_reason = pb.STOP_REASON_DURATION_ELAPSED
                        break
                elif fleet_done >= planned_total:
                    self._stage_stop_reason = pb.STOP_REASON_COMPLETED
                    break

                await asyncio.sleep(0.05)

            self._stage_running = False

            stop_wall_ns = self._wall_ns_fn()
            grace_sec = float(self.config.load.stage_teardown_grace_seconds)
            grace_deadline_ns = stop_wall_ns + int(grace_sec * 1_000_000_000)
            for peer in self._peers.values():
                peer.send(
                    self.run_id,
                    pb.CoordinatorMessage(
                        stop_stage=pb.StopStage(
                            run_id=self.run_id,
                            stage_id=stage_id,
                            reason=self._stage_stop_reason,
                            grace_deadline_wall_ns=grace_deadline_ns,
                        )
                    ),
                )

            await self._await_or_fail(
                self._stage_done_events[stage_id],
                grace_sec + _TEARDOWN_MARGIN_SEC,
                f"Stage {stage_id} STAGE_DONE barrier",
            )
            done_msgs = list(self._stage_done[stage_id].values())
            self._register_stage_done_chunks(stage_id, done_msgs)

            total_finished = sum(int(d.finished_requests) for d in done_msgs)
            total_skipped = sum(int(d.skipped_requests) for d in done_msgs)
            total_cancelled = sum(int(d.cancelled_requests) for d in done_msgs)
            total_dropped = sum(int(d.dropped_requests) for d in done_msgs)
            accounted = total_finished + total_skipped + total_dropped
            final_finished = accounted
            final_skipped = total_skipped
            if accounted != planned_total:
                self._fail_run(
                    f"Stage {stage_id} accounting mismatch: planned={planned_total}, "
                    f"finished={total_finished} + skipped={total_skipped} + dropped={total_dropped} = {accounted}.",
                    cause="AccountingMismatch",
                )
                raise DistributedRunFailedError(self._failure_reason or "Accounting mismatch.")

            end_wall_sec = max((d.stage_end_wall_sec for d in done_msgs), default=stop_wall_ns / 1_000_000_000.0)
            teardown_duration = max(0.0, (self._wall_ns_fn() - stop_wall_ns) / 1_000_000_000.0)

            report_rate: Optional[float] = stage.mean_rate if stage.request_interval is None else None
            report_interval: Optional[str] = str(stage.request_interval) if stage.request_interval is not None else None
            self._stage_runtime_info[stage_id] = StageRuntimeInfo(
                stage_id=stage_id,
                rate=report_rate,
                request_interval=report_interval,
                start_time=stage_wall_t0_sec,
                end_time=end_wall_sec,
                status=stage_status,
                teardown_duration=teardown_duration,
                dropped_requests=total_dropped,
                dropped_requests_exact=all(d.dropped_requests_exact for d in done_msgs),
                stop_condition_met_at=stop_monitor.met_at if stop_monitor is not None else None,
            )
            self._manifest.stage_accounting[str(stage_id)] = {
                "planned_requests": planned_total,
                "finished_requests": total_finished,
                "skipped_requests": total_skipped,
                "cancelled_requests": total_cancelled,
                "dropped_requests": total_dropped,
                "max_schedule_delay_sec": max((d.max_schedule_delay_sec for d in done_msgs), default=0.0),
                "status": stage_status.name,
            }
            self._manifest.write(self.manifest_path)
        finally:
            self._stage_running = False
            self.metrics_hub.on_stage_end(stage_ctx)

    async def _run_session_stage(self, stage_id: int, stage: TraceSessionReplayLoadStage) -> None:
        assert self._session_datagen is not None
        self._reset_stage_counters(stage_id)

        total_sessions = self._session_datagen.get_session_count()
        can_cycle = self._session_datagen.supports_corpus_cycling()
        cycle_corpus = stage.duration is not None and can_cycle
        available = total_sessions - self._session_cursor
        if available <= 0 and not cycle_corpus:
            logger.warning("Stage %d: no sessions remaining, skipping.", stage_id)
            return

        effective_num_sessions = (
            0 if cycle_corpus else (min(stage.num_sessions, available) if stage.num_sessions is not None else available)
        )

        # Plan initial session queue longest-processing-time-first (LPT) to reduce drain tails.
        planned_queue: list[SessionPlanItem] = []
        if not cycle_corpus:
            planned_queue = plan_sessions_lpt(self._session_datagen, self._session_cursor, effective_num_sessions)
            self._session_cursor += effective_num_sessions
        else:
            # For cycling duration-bounded runs, order each corpus pass LPT on demand.
            base_pass = plan_sessions_lpt(self._session_datagen, 0, total_sessions)
            planned_queue = list(base_pass)
        next_cycle_offset = total_sessions

        self._stage_ready[stage_id].clear()
        self._stage_ready_events[stage_id] = asyncio.Event()
        self._stage_done[stage_id].clear()
        self._stage_done_events[stage_id] = asyncio.Event()
        while not self._session_completed_queue.empty():
            self._session_completed_queue.get_nowait()

        stage_seed = derive_stage_seed(self.config.load.base_seed, stage_id)
        for peer in self._peers.values():
            peer.send(
                self.run_id,
                pb.CoordinatorMessage(
                    prepare_stage=pb.PrepareStage(
                        run_id=self.run_id,
                        stage_id=stage_id,
                        stage_kind=pb.STAGE_KIND_SESSION_REPLAY,
                        stage_seed=stage_seed,
                        planned_total_requests=0,
                    )
                ),
            )
        await self._await_or_fail(
            self._stage_ready_events[stage_id],
            self.distributed_config.startup_timeout_sec,
            f"Session stage {stage_id} READY barrier",
        )

        now_wall_ns = self._wall_ns_fn()
        stage_wall_t0_ns = now_wall_ns + int(self.distributed_config.start_lead_time_sec * 1_000_000_000)
        stage_wall_t0_sec = stage_wall_t0_ns / 1_000_000_000.0
        self._active_stage_t0_sec = stage_wall_t0_sec
        lease_deadline_ns = stage_wall_t0_ns + int(self.distributed_config.lease_ttl_sec * 1_000_000_000)
        self._stage_running = True

        active_by_worker: dict[int, set[int]] = {rank: set() for rank in self._peers}
        completed_sessions = 0
        skipped_sessions = 0
        truncated_count = 0
        next_dispatch_wall = stage_wall_t0_sec
        stage_status = StageStatus.COMPLETED
        queue_pos = 0

        planned_dur = float(stage.duration) if (cycle_corpus and stage.duration is not None) else None
        stage_ctx = StageContext(
            stage_id=stage_id,
            planned_sessions=None if cycle_corpus else len(planned_queue),
            sessions_finished=lambda: completed_sessions + skipped_sessions + truncated_count,
            sessions_skipped=lambda: skipped_sessions,
            planned_duration_seconds=planned_dur,
            elapsed_seconds=lambda: (
                min(planned_dur, max(0.0, (self._wall_ns_fn() / 1_000_000_000.0) - stage_wall_t0_sec))
                if planned_dur is not None
                else 0.0
            ),
            workers_lost=lambda: tuple(self._stage_workers_lost.get(stage_id, ())),
        )
        self.metrics_hub.on_stage_start(stage_ctx)

        try:
            for peer in self._peers.values():
                assert peer.calibration is not None
                peer.last_seen_mono = self._mono_fn() + self.distributed_config.start_lead_time_sec
                peer.send(
                    self.run_id,
                    pb.CoordinatorMessage(
                        start_stage=pb.StartStage(
                            run_id=self.run_id,
                            stage_id=stage_id,
                            stage_wall_t0_ns=stage_wall_t0_ns,
                            clock_offset_ns=peer.calibration.offset_ns,
                            lease_deadline_wall_ns=lease_deadline_ns,
                        )
                    ),
                )

            # Wait until calibrated t0 before leasing sessions so workers start on time.
            wait_to_t0 = stage_wall_t0_sec - (self._wall_ns_fn() / 1_000_000_000.0)
            if wait_to_t0 > 0:
                await asyncio.sleep(wait_to_t0)

            def _total_active() -> int:
                return sum(len(s) for s in active_by_worker.values())

            def _next_plan_item() -> Optional[SessionPlanItem]:
                nonlocal queue_pos, next_cycle_offset
                if queue_pos < len(planned_queue):
                    item = planned_queue[queue_pos]
                    queue_pos += 1
                    return item
                if cycle_corpus and total_sessions > 0:
                    idx = next_cycle_offset
                    next_cycle_offset += 1
                    return SessionPlanItem(session_index=idx, session_id=f"cycle_{idx}", estimated_cost=1)
                return None

            while True:
                if self._run_failed_event.is_set():
                    raise DistributedRunFailedError(self._failure_reason or "Worker failure during session stage.")
                if self._stage_stop_reason_event.is_set():
                    stage_status = StageStatus.FAILED
                    break

                now_sec = self._wall_ns_fn() / 1_000_000_000.0
                elapsed = now_sec - stage_wall_t0_sec
                if stage.max_stage_duration is not None and elapsed >= stage.max_stage_duration:
                    stage_status = StageStatus.TIMED_OUT
                    self._stage_stop_reason = pb.STOP_REASON_TIMED_OUT
                    break
                if stage.duration is not None and elapsed >= stage.duration:
                    stage_status = StageStatus.COMPLETED
                    self._stage_stop_reason = pb.STOP_REASON_DURATION_ELAPSED
                    break

                # Dispatch sessions to least-loaded workers while concurrency and rate allow.
                while True:
                    if stage.concurrent_sessions > 0 and _total_active() >= stage.concurrent_sessions:
                        break
                    if stage.session_rate is not None and now_sec < next_dispatch_wall:
                        break
                    next_item = _next_plan_item()
                    if next_item is None:
                        break
                    target_rank = min(active_by_worker, key=lambda r: (len(active_by_worker[r]), r))
                    active_by_worker[target_rank].add(next_item.session_index)
                    self._peers[target_rank].send(
                        self.run_id,
                        pb.CoordinatorMessage(
                            assign_session=pb.AssignSession(
                                run_id=self.run_id,
                                stage_id=stage_id,
                                session_index=next_item.session_index,
                                session_id=next_item.session_id,
                            )
                        ),
                    )
                    if stage.session_rate is not None:
                        next_dispatch_wall = max(next_dispatch_wall + (1.0 / stage.session_rate), now_sec)

                if not cycle_corpus and queue_pos >= len(planned_queue) and _total_active() == 0:
                    self._stage_stop_reason = pb.STOP_REASON_COMPLETED
                    break

                # Drain any completed session notifications.
                try:
                    comp = await asyncio.wait_for(self._session_completed_queue.get(), timeout=0.05)
                    if comp.stage_id == stage_id:
                        active_by_worker[comp.worker_rank].discard(int(comp.session_index))
                        if comp.skipped:
                            skipped_sessions += 1
                        else:
                            completed_sessions += 1
                            if comp.session_metric_json:
                                self._session_metrics.append(
                                    SessionLifecycleMetric.model_validate_json(comp.session_metric_json)
                                )
                except asyncio.TimeoutError:
                    pass

            pending_unstarted = max(0, len(planned_queue) - queue_pos) if not cycle_corpus else 0
            self._stage_running = False
            stop_wall_ns = self._wall_ns_fn()
            grace_sec = float(self.config.load.stage_teardown_grace_seconds)
            grace_deadline_ns = stop_wall_ns + int(grace_sec * 1_000_000_000)
            for peer in self._peers.values():
                peer.send(
                    self.run_id,
                    pb.CoordinatorMessage(
                        stop_stage=pb.StopStage(
                            run_id=self.run_id,
                            stage_id=stage_id,
                            reason=self._stage_stop_reason or pb.STOP_REASON_COMPLETED,
                            grace_deadline_wall_ns=grace_deadline_ns,
                        )
                    ),
                )

            await self._await_or_fail(
                self._stage_done_events[stage_id],
                grace_sec + _TEARDOWN_MARGIN_SEC,
                f"Session stage {stage_id} STAGE_DONE barrier",
            )
            done_msgs = list(self._stage_done[stage_id].values())
            self._register_stage_done_chunks(stage_id, done_msgs)

            for done in done_msgs:
                for raw_sm in done.truncated_session_metrics_json:
                    sm = SessionLifecycleMetric.model_validate_json(raw_sm)
                    self._session_metrics.append(sm)
                    if sm.truncated:
                        truncated_count += 1

            end_wall_sec = max((d.stage_end_wall_sec for d in done_msgs), default=stop_wall_ns / 1_000_000_000.0)
            teardown_duration = max(0.0, (self._wall_ns_fn() - stop_wall_ns) / 1_000_000_000.0)
            self._stage_runtime_info[stage_id] = StageRuntimeInfo(
                stage_id=stage_id,
                rate=stage.session_rate if stage.session_rate else 0.0,
                start_time=stage_wall_t0_sec,
                end_time=end_wall_sec,
                status=stage_status,
                concurrency_level=stage.concurrent_sessions,
                max_stage_duration=stage.max_stage_duration,
                duration=stage.duration,
                teardown_duration=teardown_duration,
                dropped_requests=sum(int(d.dropped_requests) for d in done_msgs),
                dropped_requests_exact=all(d.dropped_requests_exact for d in done_msgs),
                sessions_not_completed_active=truncated_count,
                sessions_not_completed_pending=pending_unstarted,
            )
            self._manifest.stage_accounting[str(stage_id)] = {
                "completed_sessions": completed_sessions,
                "skipped_sessions": skipped_sessions,
                "truncated_sessions": truncated_count,
                "pending_sessions": pending_unstarted,
                "status": stage_status.name,
            }
            self._manifest.write(self.manifest_path)
        finally:
            self._stage_running = False
            self.metrics_hub.on_stage_end(stage_ctx)

    def _generate_reports_from_chunks(self, run_start_wall: float, run_end_wall: float) -> list[ReportFile]:
        """Stream closed gzip chunks into memory-bounded numeric aggregators and build reports."""
        report_cfg = self.config.report
        percentiles = report_cfg.request_lifecycle.percentiles
        max_err = report_cfg.request_lifecycle.max_error_messages
        goodput_cfg = report_cfg.goodput

        overall = StreamingSummaryAggregator(goodput_config=goodput_cfg, max_error_messages=max_err)
        by_stage: dict[int, StreamingSummaryAggregator] = {}
        by_adapter: dict[str, StreamingSummaryAggregator] = {}
        by_adapter_stage: dict[tuple[str, int], StreamingSummaryAggregator] = {}

        chunk_list: list[tuple[Path, Optional[str]]] = []
        for path, sha256, _stage_id, _rank, _count in self._recorded_chunks.values():
            chunk_list.append((path, sha256))
            for rec in iter_chunk_records(path, expected_sha256=sha256):
                overall.add(rec)
                if rec.stage_id not in by_stage:
                    by_stage[rec.stage_id] = StreamingSummaryAggregator(goodput_config=goodput_cfg, max_error_messages=max_err)
                by_stage[rec.stage_id].add(rec)
                if report_cfg.request_lifecycle.per_adapter and rec.lora_adapter is not None:
                    if rec.lora_adapter not in by_adapter:
                        by_adapter[rec.lora_adapter] = StreamingSummaryAggregator(
                            goodput_config=goodput_cfg, max_error_messages=max_err
                        )
                    by_adapter[rec.lora_adapter].add(rec)
                if report_cfg.request_lifecycle.per_adapter_stage and rec.lora_adapter is not None:
                    key = (rec.lora_adapter, rec.stage_id)
                    if key not in by_adapter_stage:
                        by_adapter_stage[key] = StreamingSummaryAggregator(
                            goodput_config=goodput_cfg, max_error_messages=max_err
                        )
                    by_adapter_stage[key].add(rec)

        reports: list[ReportFile] = []
        if report_cfg.request_lifecycle.summary and overall.total_count > 0:
            reports.append(ReportFile(name="summary_lifecycle_metrics", contents=overall.build_summary(percentiles)))

        if report_cfg.request_lifecycle.per_stage:
            for stage_id, sinfo in sorted(self._stage_runtime_info.items()):
                agg = by_stage.get(stage_id) or StreamingSummaryAggregator(
                    goodput_config=goodput_cfg, max_error_messages=max_err
                )
                reports.append(
                    ReportFile(
                        name=f"stage_{stage_id}_lifecycle_metrics",
                        contents=agg.build_summary(
                            percentiles,
                            stage_rate=sinfo.rate,
                            stage_request_interval=sinfo.request_interval,
                            stage_concurrency=sinfo.concurrency_level,
                        ),
                    )
                )

        if report_cfg.request_lifecycle.per_adapter:
            for adapter, agg in sorted(by_adapter.items()):
                reports.append(
                    ReportFile(name=f"adapter_{adapter}_lifecycle_metrics", contents=agg.build_summary(percentiles))
                )

        if report_cfg.request_lifecycle.per_adapter_stage:
            for (adapter, stage_id), agg in sorted(by_adapter_stage.items()):
                sinfo = self._stage_runtime_info[stage_id]
                reports.append(
                    ReportFile(
                        name=f"adapter_{adapter}_stage_{stage_id}_lifecycle_metrics",
                        contents=agg.build_summary(
                            percentiles,
                            stage_rate=sinfo.rate,
                            stage_request_interval=sinfo.request_interval,
                        ),
                    )
                )

        # Single coordinator ServerMetricsClient scrapes Prometheus over calibrated stage windows.
        metrics_client = build_server_metrics_client(self.config)
        if isinstance(metrics_client, PrometheusMetricsClient) and report_cfg.prometheus:
            reportgen = ReportGenerator(metrics_client, LocalRequestMetricCollector(), config=self.config)
            runtime_params = PerfRuntimeParameters(
                start_time=run_start_wall,
                duration=max(0.0, run_end_wall - run_start_wall),
                model_server_metrics=self._model_server_metrics_metadata or BaseMetrics(),
                stages=self._stage_runtime_info,
            )
            stage_srv_metrics: dict[int, ModelServerMetrics] = {}
            try:
                reports.extend(
                    reportgen.generate_prometheus_metrics_report(runtime_params, report_cfg.prometheus, stage_srv_metrics)
                )
            except Exception:
                logger.exception("Coordinator Prometheus report generation failed; continuing without it.")

        # Session lifecycle reports (enriched by streaming closed chunks).
        if self._session_metrics and report_cfg.session_lifecycle:
            enrich_sessions_from_chunks(self._session_metrics, chunk_list)
            sess_collector = SessionMetricsCollector()
            for sm in self._session_metrics:
                sess_collector.record_metric(sm)
            reportgen = ReportGenerator(None, LocalRequestMetricCollector(), config=self.config)
            reportgen.session_metrics_collector = sess_collector
            runtime_params = PerfRuntimeParameters(
                start_time=run_start_wall,
                duration=max(0.0, run_end_wall - run_start_wall),
                model_server_metrics=self._model_server_metrics_metadata or BaseMetrics(),
                stages=self._stage_runtime_info,
            )
            reports.extend(
                reportgen.generate_session_reports(
                    self._session_metrics,
                    report_cfg.session_lifecycle,
                    percentiles,
                    runtime_params,
                    max_err,
                )
            )

        # Always emit the redacted config report matching single-host runs.
        cfg_reportgen = ReportGenerator(None, LocalRequestMetricCollector(), config=self.config)
        reports.append(cfg_reportgen.generate_config_report())
        return reports

    async def wait_and_run(self) -> DistributedRunResult:
        """Wait for workers, calibrate clocks, run all stages, and emit reports on success."""
        if self._server is None:
            await self.start()

        watchdog_done = asyncio.Event()
        watchdog_task: Optional[asyncio.Task[None]] = None
        run_start_wall = time.time()
        run_end_mono: Optional[float] = None

        try:
            await self._await_or_fail(
                self._all_registered_event,
                self.distributed_config.startup_timeout_sec,
                f"registration of {self.distributed_config.num_workers} worker(s)",
                timeout_cause="StartupTimeout",
            )
            await self._calibrate_all_clocks()

            for peer in self._peers.values():
                peer.last_seen_mono = self._mono_fn()
            self._watchdog_active = True
            watchdog_task = asyncio.create_task(self._lease_watchdog(watchdog_done))

            run_start_wall = time.time()
            for stage_id, stage in enumerate(self.config.load.stages):
                if isinstance(stage, StandardLoadStage):
                    await self._run_standard_stage(stage_id, stage)
                elif isinstance(stage, TraceSessionReplayLoadStage):
                    await self._run_session_stage(stage_id, stage)
                else:
                    raise ValueError(f"Unsupported stage type in distributed mode: {type(stage).__name__}")
                if stage_id < len(self.config.load.stages) - 1 and self.config.load.interval > 0:
                    await asyncio.sleep(self.config.load.interval)

            run_end_wall = time.time()
            run_end_mono = self._mono_fn()
            self._run_complete = True
            self._watchdog_active = False
            watchdog_done.set()
            if watchdog_task is not None:
                await watchdog_task
                watchdog_task = None

            # Shut down workers cleanly before final report write.
            for peer in self._peers.values():
                peer.send(self.run_id, pb.CoordinatorMessage(shutdown=pb.Shutdown(run_id=self.run_id)))

            reports = self._generate_reports_from_chunks(run_start_wall, run_end_wall)
            self._manifest.status = "COMPLETED"
            self._manifest.write(self.manifest_path)

            if self._save_reports_enabled:
                for storage_client in build_storage_clients(self.config):
                    storage_client.save_report(reports)

            return DistributedRunResult(
                run_id=self.run_id,
                manifest_path=self.manifest_path,
                artifact_dir=self.artifact_dir,
                reports=reports,
                max_clock_skew_ms=self._max_clock_skew_ms,
                stage_runtime_info=dict(self._stage_runtime_info),
            )
        except Exception as exc:
            if not self._run_failed_event.is_set():
                self._fail_run(f"{type(exc).__name__}: {exc}", cause=type(exc).__name__)
            raise
        finally:
            self._watchdog_active = False
            watchdog_done.set()
            if watchdog_task is not None:
                watchdog_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await watchdog_task
            await self.stop_server()
            if self._auto_stop_metrics and self._metrics_server is not None:
                linger = (
                    self.config.observability.metrics.linger_seconds if self.config.observability.metrics is not None else 0.0
                )
                await linger_runtime_metrics_async(
                    self._metrics_server,
                    linger,
                    run_end_mono if run_end_mono is not None else self._mono_fn(),
                    mono_fn=self._mono_fn,
                )
                self._metrics_server = None

    async def run(self) -> DistributedRunResult:
        """Start the gRPC coordinator, execute the full distributed run, and stop cleanly."""
        await self.start()
        return await self.wait_and_run()
