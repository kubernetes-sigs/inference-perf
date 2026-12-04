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

"""What the run tells its observers when a run or a stage begins.

These carry live probes, not snapshots: a gauge bound to
:attr:`StageContext.requests_finished` reads the workers' shared counter at
scrape time, so it never lags behind the run the way a value copied at stage
start would. Kept in a leaf module with no inference-perf imports so the load
generator can build a context without importing the metrics package.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Mapping, Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from inference_perf.config import Config


def _no_requests_in_flight() -> int:
    return 0


def _no_requests_by_phase() -> Mapping[str, int]:
    return {}


def _zero() -> int:
    return 0


def _no_time_elapsed() -> float:
    return 0.0


def _no_workers_lost() -> tuple[str, ...]:
    return ()


def _no_stop_reason() -> Optional[str]:
    return None


@dataclass(frozen=True)
class CoordinatorContext:
    """Live probes into a distributed coordinator for worker-fleet metrics."""

    workers_expected: int = 0
    workers_registered: Callable[[], int] = _zero
    workers_alive: Callable[[], int] = _zero
    clock_skew_seconds: Callable[[], float] = _no_time_elapsed
    max_lease_age_seconds: Callable[[], float] = _no_time_elapsed


@dataclass(frozen=True)
class WorkerContext:
    """Live probes into a distributed worker pod for worker-local health metrics."""

    fenced: Callable[[], int] = _zero
    lease_remaining_seconds: Callable[[], float] = _no_time_elapsed
    upload_queue_depth: Callable[[], int] = _zero


@dataclass(frozen=True)
class RunContext:
    """What ``on_run_start`` hooks may read: the static run config plus live
    probes into the load generator that gauges can sample on every scrape."""

    config: "Config"
    in_flight_requests: Callable[[], int] = _no_requests_in_flight
    # Requests the load generator is holding, by phase: queued, waiting and streaming.
    # A phase missing from the mapping reads 0.
    requests_by_phase: Callable[[], Mapping[str, int]] = _no_requests_by_phase
    # The load generator's live stage count. None reads the configured stages,
    # which are final on every run except a sweep: that configures none and
    # generates them once its saturation probe finishes, after the run starts.
    stage_count: Optional[Callable[[], int]] = None
    coordinator: Optional[CoordinatorContext] = None
    worker: Optional[WorkerContext] = None


@dataclass(frozen=True)
class StageContext:
    """What ``on_stage_start`` / ``on_stage_end`` hooks may read about one stage.

    The ``planned_*`` counts are the denominators the stage is working towards
    and are ``None`` when the stage does not have one (a session stage has no
    request count up front, a request stage has no session count at all). A
    hook must not create a series for a count that is ``None``.

    The ``*_finished`` probes are read live, and they count every unit the
    stage is done with, including work abandoned before dispatch. That is what
    makes them the right denominator-mates for a progress bar: they are the
    same numbers the stage's own termination check reads.

    The ``*_skipped`` probes are the subset of finished work that was
    abandoned before it reached the server and so produced no lifecycle
    metric. They are what makes the two metric families reconcilable: at stage
    end, ``finished`` equals ``skipped`` plus the outcome counters. The one
    exception is a request still in flight when the teardown grace expires:
    it is cancelled after being sent, so it is finished but neither skipped
    nor an outcome, and it is absent from the report as well.

    ``planned_duration_seconds`` is the window a duration-bounded stage runs for,
    and ``elapsed_seconds`` reads how far into it the stage is. Such a stage
    replays its corpus instead of working through a fixed count, so the window is
    the denominator it progresses towards. ``None`` for any other stage.

    ``workers_lost`` reports one cause string per worker process that died
    during this stage, so it is only meaningful once the stage has ended. It
    stays empty for a run with no worker processes.

    ``stop_reason`` reads why the stage ended, once it has: the name of the
    ``stop_conditions`` entry that held, ``"stop_condition"`` for a single
    ``stop_condition``, ``"duration"`` when a time-bounded stage ran to its
    deadline, or the lowercase status of a stage that ended ``failed``,
    ``timed_out`` or ``interrupted``. ``None`` for any other ending, such as a
    stage that finished its request or session count.
    """

    stage_id: int
    planned_requests: Optional[int] = None
    planned_sessions: Optional[int] = None
    requests_finished: Callable[[], int] = _zero
    sessions_finished: Callable[[], int] = _zero
    requests_skipped: Callable[[], int] = _zero
    sessions_skipped: Callable[[], int] = _zero
    planned_duration_seconds: Optional[float] = None
    elapsed_seconds: Callable[[], float] = _no_time_elapsed
    workers_lost: Callable[[], "tuple[str, ...]"] = _no_workers_lost
    stop_reason: Callable[[], Optional[str]] = _no_stop_reason
    worker_planned_requests: Optional[int] = None

    @property
    def stage_label(self) -> str:
        return str(self.stage_id)
