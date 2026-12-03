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
"""Configuration for multi-pod distributed load generation."""

from enum import Enum
from typing import Optional

from pydantic import Field, model_validator

from inference_perf.config.common import StrictBaseModel


class DistributedRole(Enum):
    """Execution role of this inference-perf process."""

    STANDALONE = "standalone"
    COORDINATOR = "coordinator"
    WORKER = "worker"


def _validate_lease_timing(lease_ttl_sec: float, heartbeat_interval_sec: float) -> None:
    if lease_ttl_sec <= heartbeat_interval_sec:
        raise ValueError(
            f"distributed.lease_ttl_sec ({lease_ttl_sec}) must be greater than "
            f"distributed.heartbeat_interval_sec ({heartbeat_interval_sec})."
        )


class DistributedConfig(StrictBaseModel):
    """Settings for coordinating load generation across multiple hosts or pods."""

    role: DistributedRole = Field(
        default=DistributedRole.STANDALONE,
        description=(
            "Execution role: 'standalone' runs single-host load generation, 'coordinator' drives a multi-worker "
            "run over gRPC, and 'worker' connects to a coordinator to execute assigned load."
        ),
    )
    coordinator_address: str = Field(
        default="127.0.0.1:50051",
        description=(
            "gRPC address in 'host:port' form. The coordinator binds to this address (port 0 binds an ephemeral "
            "port); workers dial it to register."
        ),
    )
    num_workers: int = Field(
        default=1,
        ge=1,
        description=(
            "Number of remote worker pods the coordinator waits for before starting any stage. "
            "Every worker must register and pass clock calibration before load begins."
        ),
    )
    worker_id: Optional[str] = Field(
        default=None,
        description="Optional stable worker identifier reported during registration. Defaults to hostname and PID.",
    )
    startup_timeout_sec: float = Field(
        default=300.0,
        gt=0,
        description="Seconds the coordinator waits for all configured workers to register and reach readiness.",
    )
    heartbeat_interval_sec: float = Field(
        default=2.0,
        gt=0,
        description="Seconds between worker heartbeat and lease-renewal messages on the control stream.",
    )
    lease_ttl_sec: float = Field(
        default=10.0,
        gt=0,
        description=(
            "Worker lease lifetime in seconds. A worker whose lease is not renewed before expiry self-fences "
            "immediately; the coordinator fails the run if any worker misses its lease."
        ),
    )
    max_clock_skew_ms: float = Field(
        default=50.0,
        gt=0,
        description=(
            "Maximum allowed absolute clock offset in milliseconds between any worker and the coordinator. "
            "A run fails readiness before sending load if observed skew exceeds this budget."
        ),
    )
    start_lead_time_sec: float = Field(
        default=2.0,
        ge=0.05,
        description="Seconds ahead of the readiness barrier at which the coordinator schedules stage start time t0.",
    )
    artifact_chunk_requests: int = Field(
        default=10_000,
        ge=1,
        description="Maximum compact request records buffered on a worker before flushing a closed gzip chunk.",
    )
    artifact_chunk_interval_sec: float = Field(
        default=10.0,
        gt=0,
        description="Maximum seconds between closed gzip request-log chunk flushes on a worker.",
    )
    telemetry_interval_sec: float = Field(
        default=0.25,
        gt=0,
        description="Seconds between compact telemetry and circuit-breaker hit batches sent from workers.",
    )
    shared_artifact_dir: Optional[str] = Field(
        default=None,
        description=(
            "Optional shared directory or PVC mount where workers write closed gzip request-log chunks directly. "
            "When unset, workers stream closed compressed chunks to the coordinator over gRPC."
        ),
    )

    @model_validator(mode="after")
    def validate_lease_timing(self) -> "DistributedConfig":
        _validate_lease_timing(self.lease_ttl_sec, self.heartbeat_interval_sec)
        return self
