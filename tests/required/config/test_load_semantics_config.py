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
"""Validation of load.worker_max_concurrency (including 0 = unlimited / open-loop)."""

import pytest

from inference_perf.config import (
    BatchJobConfig,
    BatchLoadStage,
    ConcurrentLoadStage,
    LoadConfig,
    LoadType,
    StandardLoadStage,
    TraceSessionReplayLoadStage,
)


# The default keeps the historical bounded dispatch behavior.
def test_defaults_leave_behavior_unchanged() -> None:
    config = LoadConfig(stages=[StandardLoadStage(rate=1, duration=1)])

    assert config.worker_max_concurrency == 100


# worker_max_concurrency=0 (unlimited / open-loop) is accepted for constant,
# poisson, and trace_replay loads.
@pytest.mark.parametrize("load_type", [LoadType.CONSTANT, LoadType.POISSON, LoadType.TRACE_REPLAY])
def test_unlimited_concurrency_accepted_for_rate_based_loads(load_type: LoadType) -> None:
    config = LoadConfig(type=load_type, stages=[StandardLoadStage(rate=1, duration=1)], worker_max_concurrency=0)

    assert config.worker_max_concurrency == 0


# worker_max_concurrency=0 is accepted for concurrent loads (main.py writes 0 into
# saved config.yaml bundles, and concurrent stages size concurrency per stage).
def test_zero_worker_max_concurrency_accepted_for_concurrent_load() -> None:
    config = LoadConfig(
        type=LoadType.CONCURRENT,
        stages=[ConcurrentLoadStage(num_requests=10, concurrency_level=2)],
        worker_max_concurrency=0,
    )

    assert config.worker_max_concurrency == 0


# worker_max_concurrency=0 is rejected for trace_session_replay (dependency-driven
# dispatch) and batch loads.
def test_unlimited_concurrency_rejected_for_non_rate_load_types() -> None:
    with pytest.raises(ValueError, match="worker_max_concurrency=0 .* is not supported for the TRACE_SESSION_REPLAY"):
        LoadConfig(
            type=LoadType.TRACE_SESSION_REPLAY,
            stages=[TraceSessionReplayLoadStage(concurrent_sessions=1)],
            worker_max_concurrency=0,
        )
    with pytest.raises(ValueError, match="worker_max_concurrency=0 .* is not supported for the BATCH"):
        LoadConfig(
            type=LoadType.BATCH,
            stages=[BatchLoadStage(batches=[BatchJobConfig(batch_size=4)])],
            worker_max_concurrency=0,
        )


# Negative worker_max_concurrency is rejected by Pydantic's ge=0 constraint.
def test_negative_worker_max_concurrency_rejected() -> None:
    with pytest.raises(ValueError):
        LoadConfig(
            type=LoadType.CONSTANT,
            stages=[StandardLoadStage(rate=1, duration=1)],
            worker_max_concurrency=-1,
        )
