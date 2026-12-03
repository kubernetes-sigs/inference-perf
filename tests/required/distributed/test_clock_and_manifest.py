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
"""Unit tests for distributed clock calibration, pinned manifests, LPT planning, and config validation."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import pytest
from pydantic import ValidationError

from inference_perf.apis import LazyLoadInferenceAPIData
from inference_perf.config import (
    APIConfig,
    APIType,
    BatchJobConfig,
    BatchLoadStage,
    ConcurrentLoadStage,
    Config,
    DataConfig,
    DataGenType,
    DistributedConfig,
    DistributedRole,
    LoadConfig,
    LoadType,
    ModelServerClientConfig,
    ModelServerType,
    StandardLoadStage,
    SweepConfig,
    StageGenType,
)
from inference_perf.datagen.base import SessionGenerator
from inference_perf.distributed.clock import (
    ClockProbeResult,
    ClockSkewExceededError,
    StageClock,
    calibrate_worker_clock,
    validate_clock_skew,
)
from inference_perf.distributed.manifest import (
    ManifestVerificationError,
    PinnedManifest,
    build_pinned_manifest,
    plan_sessions_lpt,
    verify_pinned_manifest,
)


# Computes RTT and offset from four NTP-style timestamps where worker reads 20ms ahead with 4ms RTT.
# Minimum-RTT probe is selected over noisy higher-RTT probes.
def test_calibrate_worker_clock_picks_minimum_rtt_probe() -> None:
    probes = [
        ClockProbeResult(
            probe_id=0,
            t1_coord_wall_ns=1_000_000_000,
            t2_worker_recv_wall_ns=1_030_000_000,
            t3_worker_send_wall_ns=1_031_000_000,
            t4_coord_recv_wall_ns=1_021_000_000,
        ),
        ClockProbeResult(
            probe_id=1,
            t1_coord_wall_ns=2_000_000_000,
            t2_worker_recv_wall_ns=2_022_000_000,
            t3_worker_send_wall_ns=2_022_500_000,
            t4_coord_recv_wall_ns=2_004_500_000,
        ),
    ]
    cal = calibrate_worker_clock(worker_rank=2, probes=probes)
    assert cal.worker_rank == 2
    assert cal.rtt_ns == 4_000_000
    assert cal.offset_ns == 20_000_000
    assert cal.abs_offset_ms == pytest.approx(20.0)


# Validates skew budget enforcement: passes at 20ms under a 50ms budget, raises ClockSkewExceededError at 150ms.
def test_validate_clock_skew_enforces_budget() -> None:
    ok_cal = calibrate_worker_clock(
        0,
        [
            ClockProbeResult(
                probe_id=0,
                t1_coord_wall_ns=1_000_000_000,
                t2_worker_recv_wall_ns=1_021_000_000,
                t3_worker_send_wall_ns=1_021_000_000,
                t4_coord_recv_wall_ns=1_002_000_000,
            )
        ],
    )
    assert validate_clock_skew([ok_cal], max_clock_skew_ms=50.0) == pytest.approx(20.0)

    bad_cal = calibrate_worker_clock(
        1,
        [
            ClockProbeResult(
                probe_id=0,
                t1_coord_wall_ns=1_000_000_000,
                t2_worker_recv_wall_ns=1_151_000_000,
                t3_worker_send_wall_ns=1_151_000_000,
                t4_coord_recv_wall_ns=1_002_000_000,
            )
        ],
    )
    with pytest.raises(ClockSkewExceededError, match="Worker 1 clock skew"):
        validate_clock_skew([ok_cal, bad_cal], max_clock_skew_ms=50.0)


# Anchors two StageClocks with 10,000s different monotonic origins and 25ms wall-clock offset.
# Both map the same physical instant to identical calibrated coordinator seconds and preserve monotonic deltas.
def test_stage_clock_aligns_unrelated_monotonic_origins() -> None:
    coord_now_ns = 1_700_000_000_000_000_000
    stage_t0_ns = coord_now_ns + 2_000_000_000  # 2s ahead on coordinator wall clock

    # Worker 0: 0ms wall offset, monotonic uptime 100s.
    w0_clock = StageClock(
        stage_wall_t0_ns=stage_t0_ns,
        clock_offset_ns=0,
        wall_ns_fn=lambda: coord_now_ns,
        mono_fn=lambda: 100.0,
    )
    # Worker 1: +25ms wall offset, monotonic uptime 10,100s.
    w1_clock = StageClock(
        stage_wall_t0_ns=stage_t0_ns,
        clock_offset_ns=25_000_000,
        wall_ns_fn=lambda: coord_now_ns + 25_000_000,
        mono_fn=lambda: 10_100.0,
    )

    # Physical instant 3.5s after registration = 1.5s after stage_t0 on both hosts.
    w0_ts = w0_clock.to_calibrated_seconds(103.5)
    w1_ts = w1_clock.to_calibrated_seconds(10_103.5)
    assert w0_ts == pytest.approx(w1_ts, abs=1e-6)
    assert w0_ts - (stage_t0_ns / 1e9) == pytest.approx(1.5, abs=1e-6)
    # Intra-request delta is purely monotonic (float64 ULP around 1.7e9s is ~2.4e-7s).
    assert w1_clock.to_calibrated_seconds(10_103.85) - w1_ts == pytest.approx(0.35, abs=1e-6)


# Builds a PinnedManifest over a local data file, round-trips JSON, verifies cleanly, then detects tampering.
def test_pinned_manifest_detects_file_mutation(tmp_path: Path) -> None:
    data_file = tmp_path / "sharegpt.json"
    data_file.write_text('[{"conversations": []}]', encoding="utf-8")
    cfg = Config(
        data=DataConfig(type=DataGenType.ShareGPT, path=str(data_file)),
        load=LoadConfig(stages=[StandardLoadStage(rate=1, duration=1)]),
        server=ModelServerClientConfig(type=ModelServerType.MOCK, base_url="http://localhost:8000"),
    )
    manifest = build_pinned_manifest(cfg)
    restored = PinnedManifest.from_json(manifest.to_json())
    assert len(restored.files) == 1
    assert restored.files[0].digest_kind == "sha256"
    verify_pinned_manifest(restored)

    data_file.write_text('[{"conversations": ["mutated"]}]', encoding="utf-8")
    with pytest.raises(ManifestVerificationError, match="digest mismatch"):
        verify_pinned_manifest(restored)


class _StubSessionGenerator(SessionGenerator):
    def __init__(self, costs: list[int]) -> None:
        super().__init__(APIConfig(type=APIType.Chat), DataConfig(type=DataGenType.Mock), None)
        self._costs = costs

    def get_supported_apis(self) -> List[APIType]:
        return [APIType.Chat]

    def get_session_count(self) -> int:
        return len(self._costs)

    def get_session_info(self, session_index: int) -> Dict[str, object]:
        return {"session_id": f"sess-{session_index}", "num_events": self._costs[session_index]}

    def get_session_event_indices(self, session_index: int) -> List[int]:
        return list(range(self._costs[session_index]))

    def get_session_events(self, session_index: int) -> List[LazyLoadInferenceAPIData]:  # pragma: no cover
        return []

    def activate_session(self, session_id: str) -> None:
        pass

    def check_session_completed(self, session_id: str) -> bool:
        return True

    def build_session_metric(self, session_id: str, stage_id: int, start_time: float, end_time: float) -> object:
        return {}

    def cleanup_session(self, session_id: str) -> None:
        pass

    def get_session_state(self, session_id: str) -> object:
        return None


# Plans 4 sessions with costs [2, 10, 5, 10] longest-first, breaking ties deterministically by session_index.
def test_plan_sessions_lpt_orders_longest_first() -> None:
    gen = _StubSessionGenerator([2, 10, 5, 10])
    plan = plan_sessions_lpt(gen, start_cursor=0, count=4)
    assert [p.session_index for p in plan] == [1, 3, 2, 0]
    assert [p.estimated_cost for p in plan] == [10, 10, 5, 2]


# Rejects invalid lease timing (lease_ttl_sec <= heartbeat_interval_sec) and unsupported v0 distributed load types.
def test_distributed_config_validation_rejects_unsupported_modes() -> None:
    with pytest.raises(ValidationError, match="lease_ttl_sec"):
        DistributedConfig(role=DistributedRole.COORDINATOR, heartbeat_interval_sec=5.0, lease_ttl_sec=5.0)

    with pytest.raises(ValidationError, match="does not support load.type 'concurrent'"):
        Config(
            load=LoadConfig(
                type=LoadType.CONCURRENT,
                stages=[ConcurrentLoadStage(num_requests=10, concurrency_level=4)],
            ),
            distributed=DistributedConfig(role=DistributedRole.COORDINATOR, num_workers=2),
        )

    with pytest.raises(ValidationError, match="does not support load.type 'batch'"):
        Config(
            api=APIConfig(type=APIType.Completion, streaming=False),
            load=LoadConfig(
                type=LoadType.BATCH,
                stages=[BatchLoadStage(batches=[BatchJobConfig(batch_size=5)])],
            ),
            distributed=DistributedConfig(role=DistributedRole.COORDINATOR, num_workers=2),
        )

    with pytest.raises(ValidationError, match="does not support load.sweep"):
        Config(
            load=LoadConfig(
                type=LoadType.CONSTANT,
                sweep=SweepConfig(type=StageGenType.LINEAR),
            ),
            distributed=DistributedConfig(role=DistributedRole.COORDINATOR, num_workers=2),
        )
