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
"""Coordinator and worker health metrics for multi-pod worker runs.

These specs cover the control plane, worker fleet membership, lease health, and
artifact chunk pipeline so multi-pod runs are observable from Prometheus scrapes
without overlapping or double-counting standalone metrics.
"""

from typing import Union

from prometheus_client import Counter, Gauge, Histogram  # noqa: TID251 (declares each spec's metric_type)

from inference_perf.config import Config, DistributedRole
from inference_perf.observability.context import RunContext, StageContext
from inference_perf.observability.metrics.registry import MetricSpec

WorkerMetricSpec = Union[MetricSpec[Counter], MetricSpec[Gauge], MetricSpec[Histogram]]

# Seconds. Chunk gzip compression on a worker C thread normally takes 1 to 50 ms.
CHUNK_COMPRESS_BUCKETS = (0.0005, 0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0)


def coordinator_only(config: Config) -> bool:
    """Coordinator role only (distributed.role == coordinator)."""
    return config.distributed is not None and config.distributed.role == DistributedRole.COORDINATOR


def worker_only(config: Config) -> bool:
    """Worker role only (distributed.role == worker)."""
    return config.distributed is not None and config.distributed.role == DistributedRole.WORKER


def _set_workers_expected(gauge: Gauge, context: RunContext) -> None:
    if context.coordinator is not None:
        gauge.set(context.coordinator.workers_expected)


def _bind_workers_registered(gauge: Gauge, context: RunContext) -> None:
    if context.coordinator is not None:
        gauge.set_function(context.coordinator.workers_registered)


def _bind_workers_alive(gauge: Gauge, context: RunContext) -> None:
    if context.coordinator is not None:
        gauge.set_function(context.coordinator.workers_alive)


def _bind_clock_skew(gauge: Gauge, context: RunContext) -> None:
    if context.coordinator is not None:
        gauge.set_function(context.coordinator.clock_skew_seconds)


def _bind_max_lease_age(gauge: Gauge, context: RunContext) -> None:
    if context.coordinator is not None:
        gauge.set_function(context.coordinator.max_lease_age_seconds)


def _count_chunk_received(counter: Counter, stage_id: int) -> None:
    counter.labels(str(stage_id)).inc()


def _mark_run_failed(gauge: Gauge, cause: str) -> None:
    gauge.labels(cause).set(1)


def _set_worker_requests_planned(gauge: Gauge, context: StageContext) -> None:
    if context.worker_planned_requests is not None:
        gauge.labels(context.stage_label).set(context.worker_planned_requests)


def _bind_worker_fenced(gauge: Gauge, context: RunContext) -> None:
    if context.worker is not None:
        gauge.set_function(context.worker.fenced)


def _bind_worker_lease_remaining(gauge: Gauge, context: RunContext) -> None:
    if context.worker is not None:
        gauge.set_function(context.worker.lease_remaining_seconds)


def _observe_chunk_compress(histogram: Histogram, duration_sec: float) -> None:
    histogram.observe(duration_sec)


def _count_chunk_upload_bytes(counter: Counter, stage_id: int, byte_size: int) -> None:
    counter.labels(str(stage_id)).inc(byte_size)


def _count_chunk_upload_failure(counter: Counter, stage_id: int) -> None:
    counter.labels(str(stage_id)).inc()


def _bind_upload_queue_depth(gauge: Gauge, context: RunContext) -> None:
    if context.worker is not None:
        gauge.set_function(context.worker.upload_queue_depth)


COORDINATOR_WORKER_SPECS: tuple[WorkerMetricSpec, ...] = (
    MetricSpec(
        name="inference_perf_workers_expected",
        documentation="Number of remote worker pods configured for this run.",
        metric_type=Gauge,
        enabled=coordinator_only,
        on_run_start=_set_workers_expected,
    ),
    MetricSpec(
        name="inference_perf_workers_registered",
        documentation="Remote worker pods that have registered with the coordinator so far.",
        metric_type=Gauge,
        enabled=coordinator_only,
        on_run_start=_bind_workers_registered,
    ),
    MetricSpec(
        name="inference_perf_workers_alive",
        documentation="Registered worker pods currently connected and within their heartbeat lease.",
        metric_type=Gauge,
        enabled=coordinator_only,
        on_run_start=_bind_workers_alive,
    ),
    MetricSpec(
        name="inference_perf_workers_clock_skew_seconds",
        documentation="Maximum absolute calibrated clock offset observed across registered workers, in seconds.",
        metric_type=Gauge,
        enabled=coordinator_only,
        on_run_start=_bind_clock_skew,
    ),
    MetricSpec(
        name="inference_perf_workers_max_lease_age_seconds",
        documentation="Seconds elapsed since the stalest live worker was last heard from by the coordinator.",
        metric_type=Gauge,
        enabled=coordinator_only,
        on_run_start=_bind_max_lease_age,
    ),
    MetricSpec(
        name="inference_perf_worker_chunks_received",
        documentation="Closed gzip request-log chunks recorded by the coordinator, by stage.",
        metric_type=Counter,
        labelnames=("stage",),
        enabled=coordinator_only,
        on_chunk_received=_count_chunk_received,
    ),
    MetricSpec(
        name="inference_perf_run_failed",
        documentation="Set to 1 when the coordinator aborts the run, labelled by bounded failure cause.",
        metric_type=Gauge,
        labelnames=("cause",),
        enabled=coordinator_only,
        on_run_failed=_mark_run_failed,
    ),
)

WORKER_RUNTIME_SPECS: tuple[WorkerMetricSpec, ...] = (
    MetricSpec(
        name="inference_perf_worker_requests_planned",
        documentation="Requests assigned to this worker pod for the stage. Absent for stages with no fixed shard count.",
        metric_type=Gauge,
        labelnames=("stage",),
        enabled=worker_only,
        on_stage_start=_set_worker_requests_planned,
    ),
    MetricSpec(
        name="inference_perf_worker_fenced",
        documentation="1 once this worker has self-fenced due to lease expiry, coordinator abort, or stream loss; 0 otherwise.",
        metric_type=Gauge,
        enabled=worker_only,
        on_run_start=_bind_worker_fenced,
    ),
    MetricSpec(
        name="inference_perf_worker_lease_remaining_seconds",
        documentation="Seconds remaining before this worker's local heartbeat lease expires and triggers self-fencing.",
        metric_type=Gauge,
        enabled=worker_only,
        on_run_start=_bind_worker_lease_remaining,
    ),
    MetricSpec(
        name="inference_perf_worker_chunk_compress_seconds",
        documentation="Time spent compressing and hashing each sealed artifact chunk on the worker.",
        metric_type=Histogram,
        buckets=CHUNK_COMPRESS_BUCKETS,
        enabled=worker_only,
        on_chunk_compressed=_observe_chunk_compress,
    ),
    MetricSpec(
        name="inference_perf_worker_chunk_upload_bytes",
        documentation="Compressed artifact chunk bytes successfully uploaded from this worker to the coordinator, by stage.",
        metric_type=Counter,
        labelnames=("stage",),
        enabled=worker_only,
        on_chunk_uploaded=_count_chunk_upload_bytes,
    ),
    MetricSpec(
        name="inference_perf_worker_chunk_upload_failures",
        documentation="Artifact chunk uploads from this worker that failed or were rejected by the coordinator, by stage.",
        metric_type=Counter,
        labelnames=("stage",),
        enabled=worker_only,
        on_chunk_upload_failed=_count_chunk_upload_failure,
    ),
    MetricSpec(
        name="inference_perf_worker_upload_queue_depth",
        documentation="Closed artifact chunks currently queued on this worker waiting to upload to the coordinator.",
        metric_type=Gauge,
        enabled=worker_only,
        on_run_start=_bind_upload_queue_depth,
    ),
)

WORKERS_SPECS: tuple[WorkerMetricSpec, ...] = (*COORDINATOR_WORKER_SPECS, *WORKER_RUNTIME_SPECS)
