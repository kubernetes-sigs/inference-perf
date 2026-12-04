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
"""Unit tests for multi-pod coordinator and worker metric sets and role partitioning."""

from __future__ import annotations

from typing import Optional

from prometheus_client.exposition import generate_latest

from inference_perf.apis.base import (
    InferenceInfo,
    RequestLifecycleMetric,
    StreamedResponseMetrics,
)
from inference_perf.config import APIConfig, Config, DistributedConfig, DistributedRole
from inference_perf.observability.metrics import (
    CoordinatorContext,
    MetricsHub,
    RunContext,
    StageContext,
    WorkerContext,
    build_metrics,
)
from inference_perf.observability.metrics.registry import exposition_name
from inference_perf.observability.metrics.sets import (
    ALL_SPECS,
    COORDINATOR_SPECS,
    COORDINATOR_WORKER_SPECS,
    WORKER_RUNTIME_SPECS,
    WORKER_SPECS,
)
from inference_perf.payloads import RequestMetrics, Text


# Reads one metric sample from a MetricsHub registry, or None when absent.
def _sample(hub: MetricsHub, name: str, **labels: str) -> Optional[float]:
    return hub.registry.get_sample_value(name, labels or None)


# Renders the registry into Prometheus text exposition format.
def _exposition(hub: MetricsHub) -> str:
    return generate_latest(hub.registry).decode()


# Checks COORDINATOR_SPECS and WORKER_SPECS against ALL_SPECS.
# Expects zero overlapping metric names between coordinator and worker pods and exact union coverage of ALL_SPECS.
def test_coordinator_and_worker_specs_are_disjoint_and_cover_all_specs() -> None:
    coord_names = {spec.name for spec in COORDINATOR_SPECS}
    worker_names = {spec.name for spec in WORKER_SPECS}
    all_names = {spec.name for spec in ALL_SPECS}

    assert coord_names & worker_names == set()
    assert coord_names | worker_names == all_names


# Builds registries for standalone, coordinator, and worker (streaming on and off) configs.
# Expects standalone to omit role-specific specs, coordinator to export only coordinator specs, and worker to export only worker specs with TTFT/TPOT gated on streaming.
def test_build_metrics_role_gating_prevents_double_counting() -> None:
    standalone_body = _exposition(build_metrics(Config()))
    for spec in (*COORDINATOR_WORKER_SPECS, *WORKER_RUNTIME_SPECS):
        assert exposition_name(spec) not in standalone_body

    coord_cfg = Config(distributed=DistributedConfig(role=DistributedRole.COORDINATOR, num_workers=2))
    coord_body = _exposition(build_metrics(coord_cfg))
    assert "inference_perf_workers_expected" in coord_body
    assert "inference_perf_stage_requests_planned" in coord_body
    assert "inference_perf_requests_total" not in coord_body
    assert "inference_perf_worker_fenced" not in coord_body

    worker_unary_cfg = Config(
        api=APIConfig(streaming=False),
        distributed=DistributedConfig(role=DistributedRole.WORKER),
    )
    worker_unary_body = _exposition(build_metrics(worker_unary_cfg))
    assert "inference_perf_requests_total" in worker_unary_body
    assert "inference_perf_worker_fenced" in worker_unary_body
    assert "inference_perf_workers_expected" not in worker_unary_body
    assert "inference_perf_stage_requests_planned" not in worker_unary_body
    assert "inference_perf_time_to_first_token_seconds" not in worker_unary_body

    worker_stream_cfg = Config(
        api=APIConfig(streaming=True),
        distributed=DistributedConfig(role=DistributedRole.WORKER),
    )
    worker_stream_body = _exposition(build_metrics(worker_stream_cfg))
    assert "inference_perf_time_to_first_token_seconds" in worker_stream_body
    assert "inference_perf_time_per_output_token_seconds" in worker_stream_body


# Drives every coordinator-only metric spec through RunContext probes, chunk events, and failure events.
# Expects live probe updates to reflect immediately and counter/failure series to record exact values.
def test_coordinator_worker_metric_hooks_and_none_context_safety() -> None:
    coord_cfg = Config(distributed=DistributedConfig(role=DistributedRole.COORDINATOR, num_workers=3))
    # Default RunContext with coordinator=None must be a safe no-op.
    safe_hub = build_metrics(coord_cfg)
    safe_hub.on_run_start(RunContext(config=coord_cfg))
    assert _sample(safe_hub, "inference_perf_workers_expected") == 0.0

    state: dict[str, float] = {"reg": 1.0, "alive": 1.0, "skew": 0.002, "age": 0.4}
    hub = build_metrics(coord_cfg)
    hub.on_run_start(
        RunContext(
            config=coord_cfg,
            coordinator=CoordinatorContext(
                workers_expected=3,
                workers_registered=lambda: int(state["reg"]),
                workers_alive=lambda: int(state["alive"]),
                clock_skew_seconds=lambda: state["skew"],
                max_lease_age_seconds=lambda: state["age"],
            ),
        )
    )
    assert _sample(hub, "inference_perf_workers_expected") == 3.0
    assert _sample(hub, "inference_perf_workers_registered") == 1.0
    assert _sample(hub, "inference_perf_workers_alive") == 1.0
    assert _sample(hub, "inference_perf_workers_clock_skew_seconds") == 0.002
    assert _sample(hub, "inference_perf_workers_max_lease_age_seconds") == 0.4

    state.update({"reg": 3.0, "alive": 2.0, "skew": 0.015, "age": 3.5})
    assert _sample(hub, "inference_perf_workers_registered") == 3.0
    assert _sample(hub, "inference_perf_workers_alive") == 2.0
    assert _sample(hub, "inference_perf_workers_clock_skew_seconds") == 0.015
    assert _sample(hub, "inference_perf_workers_max_lease_age_seconds") == 3.5

    hub.on_chunk_received(0)
    hub.on_chunk_received(0)
    hub.on_chunk_received(1)
    assert _sample(hub, "inference_perf_worker_chunks_received_total", stage="0") == 2.0
    assert _sample(hub, "inference_perf_worker_chunks_received_total", stage="1") == 1.0

    hub.on_run_failed("LeaseExpired")
    assert _sample(hub, "inference_perf_run_failed", cause="LeaseExpired") == 1.0


# Drives every worker-only metric spec through RunContext probes, StageContext, compression, and upload events.
# Expects planned shard counts, fenced/lease/queue probes, compression histogram, and upload byte/failure counters to match.
def test_worker_runtime_metric_hooks_and_none_context_safety() -> None:
    worker_cfg = Config(api=APIConfig(streaming=True), distributed=DistributedConfig(role=DistributedRole.WORKER))
    # Default RunContext with worker=None and StageContext with worker_planned_requests=None must not fail or create stray series.
    safe_hub = build_metrics(worker_cfg)
    safe_hub.on_run_start(RunContext(config=worker_cfg))
    safe_hub.on_stage_start(StageContext(stage_id=0))
    assert _sample(safe_hub, "inference_perf_worker_fenced") == 0.0
    assert _sample(safe_hub, "inference_perf_worker_requests_planned", stage="0") is None

    state: dict[str, float] = {"fenced": 0.0, "lease": 8.5, "qdepth": 2.0}
    hub = build_metrics(worker_cfg)
    hub.on_run_start(
        RunContext(
            config=worker_cfg,
            worker=WorkerContext(
                fenced=lambda: int(state["fenced"]),
                lease_remaining_seconds=lambda: state["lease"],
                upload_queue_depth=lambda: int(state["qdepth"]),
            ),
        )
    )
    hub.on_stage_start(StageContext(stage_id=0, worker_planned_requests=42))
    assert _sample(hub, "inference_perf_worker_requests_planned", stage="0") == 42.0
    assert _sample(hub, "inference_perf_worker_fenced") == 0.0
    assert _sample(hub, "inference_perf_worker_lease_remaining_seconds") == 8.5
    assert _sample(hub, "inference_perf_worker_upload_queue_depth") == 2.0

    state.update({"fenced": 1.0, "lease": 0.0, "qdepth": 0.0})
    assert _sample(hub, "inference_perf_worker_fenced") == 1.0
    assert _sample(hub, "inference_perf_worker_lease_remaining_seconds") == 0.0
    assert _sample(hub, "inference_perf_worker_upload_queue_depth") == 0.0

    hub.on_chunk_compressed(0.012)
    hub.on_chunk_compressed(0.028)
    assert _sample(hub, "inference_perf_worker_chunk_compress_seconds_count") == 2.0
    assert _sample(hub, "inference_perf_worker_chunk_compress_seconds_sum") == 0.04

    hub.on_chunk_uploaded(0, 1024)
    hub.on_chunk_uploaded(0, 512)
    hub.on_chunk_upload_failed(0)
    assert _sample(hub, "inference_perf_worker_chunk_upload_bytes_total", stage="0") == 1536.0
    assert _sample(hub, "inference_perf_worker_chunk_upload_failures_total", stage="0") == 1.0


# Calls observe_request with precomputed series, output_tokens, and calibrated end_time_wall.
# Expects latency histograms, token counters, and last_completion_timestamp_seconds to use the precomputed values directly.
def test_observe_request_with_precomputed_series_and_calibrated_wall_time() -> None:
    worker_cfg = Config(api=APIConfig(streaming=True), distributed=DistributedConfig(role=DistributedRole.WORKER))
    hub = build_metrics(worker_cfg)
    calibrated_end = 1_796_000_123.5
    metric = RequestLifecycleMetric(
        stage_id=0,
        scheduled_time=calibrated_end - 2.05,
        start_time=calibrated_end - 2.0,
        end_time=calibrated_end,
        request_data="r",
        info=InferenceInfo(
            request_metrics=RequestMetrics(text=Text(input_tokens=11)),
            response_metrics=StreamedResponseMetrics(output_tokens=6),
        ),
        error=None,
    )
    hub.observe_request(
        metric,
        series={
            "schedule_delay": 0.05,
            "latency": 2.0,
            "ttft": 0.25,
            "tpot": 0.35,
            "ntpot": 2.0 / 6.0,
        },
        output_tokens=6,
        end_time_wall=calibrated_end,
    )
    assert _sample(hub, "inference_perf_requests_total", stage="0", status="success", error_type="") == 1.0
    assert _sample(hub, "inference_perf_prompt_tokens_total", stage="0") == 11.0
    assert _sample(hub, "inference_perf_output_tokens_total", stage="0") == 6.0
    assert _sample(hub, "inference_perf_last_completion_timestamp_seconds", stage="0") == calibrated_end
    assert _sample(hub, "inference_perf_request_latency_seconds_sum", stage="0") == 2.0
    assert _sample(hub, "inference_perf_time_to_first_token_seconds_sum", stage="0") == 0.25
    assert _sample(hub, "inference_perf_time_per_output_token_seconds_sum", stage="0") == 0.35
    assert _sample(hub, "inference_perf_schedule_delay_seconds_sum", stage="0") == 0.05
