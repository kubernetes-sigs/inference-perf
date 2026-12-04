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
"""Distributed load generation over gRPC without an external broker.

Imports of ``grpc`` stay inside ``coordinator.py`` and ``worker.py`` so importing
this package never initializes gRPC C-core threads inside forkserver workers.
"""

from inference_perf.distributed.artifacts import (
    ClosedArtifactChunk,
    CompactRequestRecord,
    GzipChunkWriter,
    RunManifest,
    StreamingSummaryAggregator,
)
from inference_perf.distributed.clock import (
    ClockCalibration,
    ClockProbeResult,
    ClockSkewExceededError,
    StageClock,
    calibrate_worker_clock,
    validate_clock_skew,
)
from inference_perf.distributed.manifest import (
    ManifestVerificationError,
    PinnedFile,
    PinnedManifest,
    build_pinned_manifest,
    plan_sessions_lpt,
    verify_pinned_manifest,
)
from inference_perf.distributed.sharding import (
    ScheduledRequest,
    build_global_arrival_offsets,
    build_worker_stage_requests,
    derive_stage_seed,
    derive_worker_seed,
)

__all__ = [
    "ClockCalibration",
    "ClockProbeResult",
    "ClockSkewExceededError",
    "ClosedArtifactChunk",
    "CompactRequestRecord",
    "GzipChunkWriter",
    "ManifestVerificationError",
    "PinnedFile",
    "PinnedManifest",
    "RunManifest",
    "ScheduledRequest",
    "StageClock",
    "StreamingSummaryAggregator",
    "build_global_arrival_offsets",
    "build_pinned_manifest",
    "build_worker_stage_requests",
    "calibrate_worker_clock",
    "derive_stage_seed",
    "derive_worker_seed",
    "plan_sessions_lpt",
    "validate_clock_skew",
    "verify_pinned_manifest",
]
