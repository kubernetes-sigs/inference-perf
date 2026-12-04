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
"""Clock calibration and monotonic stage-relative timestamping for distributed runs.

Workers run on distinct hosts whose ``time.perf_counter()`` epochs are unrelated
and whose wall clocks may drift or step under NTP. Each stage anchors on a
coordinator-scheduled wall time ``stage_wall_t0`` adjusted by the worker's
calibrated clock offset, then advances exclusively on the worker's monotonic
``perf_counter()``. Intra-request deltas (TTFT, ITL, latency, schedule delay)
stay strictly monotonic while cross-host ``min(start_time)`` and
``max(end_time)`` align to within half an intra-cluster RTT.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable, Sequence

_NS_PER_SEC = 1_000_000_000.0


@dataclass(frozen=True)
class ClockProbeResult:
    """One 4-timestamp NTP-style exchange between coordinator and worker."""

    probe_id: int
    t1_coord_wall_ns: int
    t2_worker_recv_wall_ns: int
    t3_worker_send_wall_ns: int
    t4_coord_recv_wall_ns: int

    @property
    def rtt_ns(self) -> int:
        """Round-trip network delay excluding worker processing time."""
        return max(
            0,
            (self.t4_coord_recv_wall_ns - self.t1_coord_wall_ns) - (self.t3_worker_send_wall_ns - self.t2_worker_recv_wall_ns),
        )

    @property
    def offset_ns(self) -> int:
        """Estimated (worker_wall - coordinator_wall) in nanoseconds.

        Positive means the worker's wall clock reads ahead of the coordinator's.
        Adding ``offset_ns`` to a coordinator wall timestamp yields the matching
        instant on the worker's wall clock.
        """
        return (
            (self.t2_worker_recv_wall_ns - self.t1_coord_wall_ns) + (self.t3_worker_send_wall_ns - self.t4_coord_recv_wall_ns)
        ) // 2

    @property
    def abs_offset_ms(self) -> float:
        """Absolute clock offset in milliseconds."""
        return abs(self.offset_ns) / 1_000_000.0

    @property
    def rtt_ms(self) -> float:
        """Measured RTT in milliseconds."""
        return self.rtt_ns / 1_000_000.0


@dataclass(frozen=True)
class ClockCalibration:
    """Selected calibration sample for one worker, choosing the minimum-RTT probe."""

    worker_rank: int
    offset_ns: int
    rtt_ns: int
    sample_count: int

    @property
    def abs_offset_ms(self) -> float:
        return abs(self.offset_ns) / 1_000_000.0

    @property
    def rtt_ms(self) -> float:
        return self.rtt_ns / 1_000_000.0


class ClockSkewExceededError(RuntimeError):
    """Raised when one or more workers exceed the configured clock skew budget."""


def calibrate_worker_clock(worker_rank: int, probes: Sequence[ClockProbeResult]) -> ClockCalibration:
    """Select the lowest-RTT probe as the least noisy clock offset estimate."""
    if not probes:
        raise ValueError(f"Worker {worker_rank}: at least one clock probe is required for calibration.")
    best = min(probes, key=lambda p: p.rtt_ns)
    return ClockCalibration(
        worker_rank=worker_rank,
        offset_ns=best.offset_ns,
        rtt_ns=best.rtt_ns,
        sample_count=len(probes),
    )


def validate_clock_skew(calibrations: Sequence[ClockCalibration], max_clock_skew_ms: float) -> float:
    """Verify every worker is within ``max_clock_skew_ms`` and return the max observed skew in ms."""
    if not calibrations:
        return 0.0
    worst = max(calibrations, key=lambda c: c.abs_offset_ms)
    if worst.abs_offset_ms > max_clock_skew_ms:
        raise ClockSkewExceededError(
            f"Worker {worst.worker_rank} clock skew ({worst.abs_offset_ms:.2f} ms, rtt={worst.rtt_ms:.2f} ms) "
            f"exceeds distributed.max_clock_skew_ms ({max_clock_skew_ms:.2f} ms). "
            "Synchronize node clocks (NTP/chrony) or raise distributed.max_clock_skew_ms before running."
        )
    return worst.abs_offset_ms


class StageClock:
    """Anchors a worker's monotonic ``perf_counter`` to a coordinator stage start timestamp.

    All timestamps produced by ``to_calibrated_seconds`` lie on a shared
    coordinator-epoch seconds timeline while advancing purely by local monotonic
    differences, preventing NTP step anomalies and per-node uptime mismatches.
    """

    def __init__(
        self,
        stage_wall_t0_ns: int,
        clock_offset_ns: int,
        *,
        wall_ns_fn: Callable[[], int] = time.time_ns,
        mono_fn: Callable[[], float] = time.perf_counter,
    ) -> None:
        self._mono_fn = mono_fn
        self.stage_wall_t0_ns = stage_wall_t0_ns
        self.stage_wall_t0_sec = stage_wall_t0_ns / _NS_PER_SEC
        self.clock_offset_ns = clock_offset_ns

        # Convert the coordinator's target wall time into this worker's local
        # wall clock, then map the remaining delta onto local monotonic time.
        now_wall_ns = wall_ns_fn()
        now_mono = mono_fn()
        local_target_wall_ns = stage_wall_t0_ns + clock_offset_ns
        delta_sec = (local_target_wall_ns - now_wall_ns) / _NS_PER_SEC
        self.mono_t0 = now_mono + delta_sec

    def stage_offset_now(self) -> float:
        """Elapsed seconds since ``stage_wall_t0`` (negative before stage start)."""
        return self._mono_fn() - self.mono_t0

    def local_mono_for_offset(self, offset_sec: float) -> float:
        """Local ``perf_counter`` deadline matching ``offset_sec`` after stage start."""
        return self.mono_t0 + offset_sec

    def to_calibrated_seconds(self, local_mono: float) -> float:
        """Translate a local ``perf_counter`` reading to coordinator-anchored epoch seconds."""
        return self.stage_wall_t0_sec + (local_mono - self.mono_t0)

    def to_stage_offset(self, local_mono: float) -> float:
        """Translate a local ``perf_counter`` reading to seconds since ``stage_wall_t0``."""
        return local_mono - self.mono_t0

    def local_mono_for_coord_wall_ns(self, coord_wall_ns: int) -> float:
        """Translate a coordinator wall-clock deadline (ns) to this worker's local ``perf_counter``."""
        delta_from_t0_sec = (coord_wall_ns - self.stage_wall_t0_ns) / _NS_PER_SEC
        return self.mono_t0 + delta_from_t0_sec
