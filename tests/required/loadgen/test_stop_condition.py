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
"""``stop_condition`` must be indistinguishable from ``duration`` in the load generator.

With ``t`` as the only symbol, ``stop_condition: "t >= 60"`` and ``duration: 60``
bound the same dispatch window. These tests pin that equivalence at every layer
the stage flows through: the timer schedule, the in-process run loop, and the
multiprocess run loop.
"""

import asyncio
import logging
import time
import unittest.mock
from typing import Generator, Mapping, Optional, Union

import numpy as np
import pytest
from pydantic import BaseModel

from inference_perf.apis import InferenceAPIData, InferenceInfo, RequestLifecycleMetric
from inference_perf.circuit_breaker.base import CircuitBreaker
from inference_perf.client.modelserver import MockModelServerClient
from inference_perf.client.server_metrics.base import StageRuntimeInfo, StageStatus
from inference_perf.config import (
    APIConfig,
    APIType,
    DataConfig,
    DataGenType,
    LoadConfig,
    LoadType,
    NamedStopCondition,
    StandardLoadStage,
    StopConditionConfig,
    TraceSessionReplayLoadStage,
)
from inference_perf.config.loadgen.config import ABNORMAL_STOP_REASONS
from inference_perf.datagen import DataGenerator
from inference_perf.datagen.synthetic.mock_datagen import MockDataGenerator
from inference_perf.loadgen.load_generator import LoadGenerator, StageLifecycleObserver, _stage_stop_reason
from inference_perf.loadgen.load_timer import ConstantLoadTimer, PoissonLoadTimer
from inference_perf.loadgen.stop_condition import StopConditionMonitor
from inference_perf.metrics.request_collector import MultiprocessRequestMetricCollector
from inference_perf.metrics.request_collector.local import LocalRequestMetricCollector
from inference_perf.observability.context import StageContext
from inference_perf.payloads import RequestMetrics, Text


# Builds a CONSTANT-load LoadGenerator around a mocked datagen, with the circuit-breaker lookup patched out.
def _loadgen(load_config: LoadConfig) -> LoadGenerator:
    with unittest.mock.patch("inference_perf.loadgen.load_generator.get_circuit_breaker"):
        return LoadGenerator(unittest.mock.MagicMock(spec=DataGenerator), load_config)


# Two stages at rate 4, one with duration=60 and one with stop_condition 't >= 60', are handed the same
# (rate, duration) pair; with the timer rng seeded identically both yield the identical 240-entry schedule.
def test_timer_schedule_identical_for_duration_and_stop_condition() -> None:
    by_duration = StandardLoadStage(rate=4, duration=60)
    by_condition = StandardLoadStage(rate=4, stop_condition="t >= 60")
    loadgen = _loadgen(LoadConfig(type=LoadType.CONSTANT, stages=[by_duration, by_condition], num_workers=1))

    schedules = []
    for stage in (by_duration, by_condition):
        timer = loadgen.get_timer(stage.rate_schedule, stage.effective_duration)
        assert isinstance(timer, ConstantLoadTimer)
        timer._rand = np.random.default_rng(7)
        schedules.append(list(timer.start_timer(initial=0.0)))

    assert len(schedules[0]) == int(4 * 60) == 240
    assert schedules[0] == schedules[1]


# For the POISSON timer the schedule cannot be pinned by seeding (it nests a fresh unseeded ConstantLoadTimer per
# second), so this pins the layer below: both stages hand the timer the same rate 4 and the same duration 10.0.
def test_poisson_timer_receives_same_rate_and_duration() -> None:
    by_duration = StandardLoadStage(rate=4, duration=10)
    by_condition = StandardLoadStage(rate=4, stop_condition="t >= 10")
    loadgen = _loadgen(LoadConfig(type=LoadType.POISSON, stages=[by_duration, by_condition], num_workers=1))

    timers = [loadgen.get_timer(stage.rate_schedule, stage.effective_duration) for stage in (by_duration, by_condition)]
    assert all(isinstance(t, PoissonLoadTimer) for t in timers)
    assert [(t._rate, t._duration) for t in timers if isinstance(t, PoissonLoadTimer)] == [(4.0, 10.0), (4.0, 10.0)]


# Runs one CONSTANT stage in-process (num_workers=0) against the mock server and returns how many requests it recorded.
async def _run_in_process(stage: StandardLoadStage) -> tuple[str, int]:
    api_config = APIConfig(type=APIType.Chat)
    datagen = MockDataGenerator(api_config, DataConfig(type=DataGenType.Mock), None)
    load_config = LoadConfig(type=LoadType.CONSTANT, stages=[stage], num_workers=0, worker_max_concurrency=4)
    loadgen = LoadGenerator(datagen, load_config)
    collector = LocalRequestMetricCollector()
    client = MockModelServerClient(collector, api_config, mock_latency=0.01)
    await loadgen.run(client)
    return loadgen.stage_runtime_info[0].status.name, len(collector.get_metrics())


# In-process run at rate 4: duration=1 and stop_condition 't >= 1' both COMPLETE and record all 4 requests.
async def test_in_process_run_dispatches_same_count() -> None:
    for stage in (StandardLoadStage(rate=4, duration=1), StandardLoadStage(rate=4, stop_condition="t >= 1")):
        status, count = await _run_in_process(stage)
        assert status == "COMPLETED"
        assert count == 4, f"{stage}: dispatched {count}"


# Multiprocess run with two workers: a duration=1 stage followed by a stop_condition 't >= 1' stage, both at rate 4;
# both stages COMPLETE with zero dropped requests, so the stop_condition stage survives the real worker lifecycle.
async def test_mp_run_completes_stop_condition_stage() -> None:
    api_config = APIConfig(type=APIType.Chat)
    datagen = MockDataGenerator(api_config, DataConfig(type=DataGenType.Mock), None)
    load_config = LoadConfig(
        type=LoadType.CONSTANT,
        interval=0.1,
        stages=[StandardLoadStage(rate=4, duration=1), StandardLoadStage(rate=4, stop_condition="t >= 1")],
        num_workers=2,
        worker_max_concurrency=4,
        stage_teardown_grace_seconds=10.0,
    )
    loadgen = LoadGenerator(datagen, load_config)
    client = MockModelServerClient(LocalRequestMetricCollector(), api_config, mock_latency=0.05)
    await loadgen.run(client)
    try:
        for stage_id in (0, 1):
            assert loadgen.stage_runtime_info[stage_id].status.name == "COMPLETED"
            assert loadgen.stage_runtime_info[stage_id].dropped_requests == 0
    finally:
        await loadgen.stop()


# Runs one CONSTANT stage in-process against a mock server, by default one whose every request times out (so every
# result is an error), with the load generator observing the collector as main wires it; returns the stage's
# runtime info and how many results were recorded.
async def _run_in_process_with_errors(
    stage: StandardLoadStage,
    *,
    timeout: Optional[float] = 0.001,
    mock_latency: float = 0.01,
    stage_observer: Optional[StageLifecycleObserver] = None,
) -> tuple[StageRuntimeInfo, int]:
    api_config = APIConfig(type=APIType.Chat)
    datagen = MockDataGenerator(api_config, DataConfig(type=DataGenType.Mock), None)
    load_config = LoadConfig(type=LoadType.CONSTANT, stages=[stage], num_workers=0, worker_max_concurrency=4)
    loadgen = LoadGenerator(datagen, load_config, stage_observer=stage_observer)
    collector = LocalRequestMetricCollector()
    collector.add_observer(loadgen.observe_result)
    client = MockModelServerClient(collector, api_config, timeout=timeout, mock_latency=mock_latency)
    await loadgen.run(client)
    return loadgen.stage_runtime_info[0], len(collector.get_metrics())


# In-process at rate 50 with '(t >= 10) | (errors >= 5)': the stage ends COMPLETED on its fifth failed result, long
# before the 500 requests its 10s deadline would send, and stop_condition_met_at records the stage second.
async def test_in_process_run_ends_on_measured_condition() -> None:
    stage = StandardLoadStage(rate=50, stop_condition="(t >= 10) | (errors >= 5)")
    info, count = await _run_in_process_with_errors(stage)
    assert info.status.name == "COMPLETED"
    assert info.stop_condition_met_at is not None and info.stop_condition_met_at < 5
    assert 5 <= count < 100, count


# The object form flows through the run: hold=3 on the same condition needs errors >= 5 on three consecutive
# results, so at least seven results are recorded before the stage ends COMPLETED.
async def test_in_process_run_honours_hold() -> None:
    stage = StandardLoadStage(rate=50, stop_condition=StopConditionConfig(condition="(t >= 10) | (errors >= 5)", hold=3))
    info, count = await _run_in_process_with_errors(stage)
    assert info.status.name == "COMPLETED"
    assert info.stop_condition_met_at is not None
    assert 7 <= count < 100, count


# A window term ends the run too: at rate 50 with '(t >= 10) | (avg_over_last(error, 5) >= 1)' and every request
# failing, the stage ends COMPLETED once five results fill the window, long before its 500 scheduled requests.
async def test_in_process_run_ends_on_a_window_term() -> None:
    stage = StandardLoadStage(rate=50, stop_condition="(t >= 10) | (avg_over_last(error, 5) >= 1)")
    info, count = await _run_in_process_with_errors(stage)
    assert info.status.name == "COMPLETED"
    assert info.stop_condition_met_at is not None and info.stop_condition_met_at < 5
    assert 5 <= count < 100, count


# The loop records dispatch order, so an _over_sent term completes: at rate 50 with every request failing,
# '(t >= 10) | (count_over_sent(error, 0, 5) >= 5)' ends the stage once the first five requests sent have finished.
async def test_in_process_run_places_results_by_dispatch_order() -> None:
    stage = StandardLoadStage(rate=50, stop_condition="(t >= 10) | (count_over_sent(error, 0, 5) >= 5)")
    info, count = await _run_in_process_with_errors(stage)
    assert info.status.name == "COMPLETED"
    assert info.stop_condition_met_at is not None and info.stop_condition_met_at < 5
    assert 5 <= count < 100, count


# stop_conditions flow through the in-process run: at rate 50 with every request failing, under duration 10,
# 'avg_over_last(latency, 5) > 60' (named slow) never holds and 'errors >= 5' (named error_limit) ends the stage
# COMPLETED on the fifth failure; stop_condition_met_by names it.
async def test_in_process_run_records_the_rule_that_held() -> None:
    stage = StandardLoadStage(
        rate=50,
        duration=10,
        stop_conditions=[
            NamedStopCondition(name="slow", condition="avg_over_last(latency, 5) > 60"),
            NamedStopCondition(name="error_limit", condition="errors >= 5"),
        ],
    )
    info, count = await _run_in_process_with_errors(stage)
    assert info.status.name == "COMPLETED"
    assert info.stop_condition_met_at is not None and info.stop_condition_met_at < 5
    assert info.stop_condition_met_by == "error_limit"
    assert 5 <= count < 100, count


# A stage that runs to its deadline has no stop_condition_met_by: rate 4 for 1s with 'errors >= 1' named
# error_limit against a server that answers every request records all 4 requests and neither met_at nor met_by.
async def test_in_process_run_to_deadline_has_no_rule() -> None:
    stage = StandardLoadStage(
        rate=4, duration=1, stop_conditions=[NamedStopCondition(name="error_limit", condition="errors >= 1")]
    )
    info, count = await _run_in_process_with_errors(stage, timeout=None)
    assert (info.status.name, info.stop_condition_met_at, info.stop_condition_met_by) == ("COMPLETED", None, None)
    assert count == 4


# A single stop_condition that ends the stage is recorded as met by 'stop_condition'.
async def test_in_process_run_single_condition_is_met_by_stop_condition() -> None:
    stage = StandardLoadStage(rate=50, stop_condition="(t >= 10) | (errors >= 5)")
    info, _ = await _run_in_process_with_errors(stage)
    assert info.stop_condition_met_by == "stop_condition"


# Keeps the stop reason each ended stage reports, read when the stage ends.
class _StopReasons:
    def __init__(self) -> None:
        self.reasons: list[Optional[str]] = []

    def on_stage_start(self, context: StageContext) -> None:
        pass

    def on_stage_end(self, context: StageContext) -> None:
        self.reasons.append(context.stop_reason())


# The stage that ends on its 'error_limit' entry (as in test_in_process_run_records_the_rule_that_held) reports
# 'error_limit' as its stop reason when it ends.
async def test_in_process_run_reports_the_rule_that_held_as_stop_reason() -> None:
    stage = StandardLoadStage(
        rate=50, duration=10, stop_conditions=[NamedStopCondition(name="error_limit", condition="errors >= 5")]
    )
    observer = _StopReasons()
    await _run_in_process_with_errors(stage, stage_observer=observer)
    assert observer.reasons == ["error_limit"]


# A stage with a single measured stop_condition that holds reports 'stop_condition'.
async def test_in_process_run_reports_a_single_condition_as_stop_reason() -> None:
    observer = _StopReasons()
    await _run_in_process_with_errors(
        StandardLoadStage(rate=50, stop_condition="(t >= 10) | (errors >= 5)"), stage_observer=observer
    )
    assert observer.reasons == ["stop_condition"]


# rate 4 for 1s with 'errors >= 1' named error_limit against a server that answers every request runs to its
# deadline, so it reports 'duration'.
async def test_in_process_run_to_deadline_reports_duration() -> None:
    stage = StandardLoadStage(
        rate=4, duration=1, stop_conditions=[NamedStopCondition(name="error_limit", condition="errors >= 1")]
    )
    observer = _StopReasons()
    await _run_in_process_with_errors(stage, timeout=None, stage_observer=observer)
    assert observer.reasons == ["duration"]


# A stop_conditions list with a single entry, 'errors >= 5' named error_limit under duration 10, is logged by that
# name when it ends the stage, not by its compiled form with the deadline attached.
async def test_in_process_run_logs_a_single_entry_by_its_name(caplog: pytest.LogCaptureFixture) -> None:
    stage = StandardLoadStage(
        rate=50, duration=10, stop_conditions=[NamedStopCondition(name="error_limit", condition="errors >= 5")]
    )
    with caplog.at_level(logging.INFO, logger="inference_perf.loadgen.load_generator"):
        await _run_in_process_with_errors(stage)
    assert "stop condition 'error_limit' held" in caplog.text


# A single stop_condition '(t >= 10) | (errors >= 5)' is logged as written when it ends the stage.
async def test_in_process_run_logs_a_single_stop_condition_as_written(caplog: pytest.LogCaptureFixture) -> None:
    stage = StandardLoadStage(rate=50, stop_condition="(t >= 10) | (errors >= 5)")
    with caplog.at_level(logging.INFO, logger="inference_perf.loadgen.load_generator"):
        await _run_in_process_with_errors(stage)
    assert "stop condition '(t >= 10) | (errors >= 5)' held" in caplog.text


# Runs the stage in process against a mock server whose requests all fail after timeout seconds, raising the
# interrupt signal interrupt_after seconds in when given; returns the stage's runtime info and stop reasons.
async def _run_in_process_with_late_errors(
    stage: StandardLoadStage, timeout: float, interrupt_after: Optional[float] = None
) -> tuple[StageRuntimeInfo, list[Optional[str]]]:
    api_config = APIConfig(type=APIType.Chat)
    datagen = MockDataGenerator(api_config, DataConfig(type=DataGenType.Mock), None)
    load_config = LoadConfig(type=LoadType.CONSTANT, stages=[stage], num_workers=0, worker_max_concurrency=16)
    observer = _StopReasons()
    loadgen = LoadGenerator(datagen, load_config, stage_observer=observer)
    collector = LocalRequestMetricCollector()
    collector.add_observer(loadgen.observe_result)
    client = MockModelServerClient(collector, api_config, timeout=timeout, mock_latency=timeout * 2)

    async def interrupt() -> None:
        assert interrupt_after is not None
        await asyncio.sleep(interrupt_after)
        loadgen.interrupt_sig = True

    task = asyncio.create_task(interrupt()) if interrupt_after is not None else None
    try:
        await loadgen.run(client)
    finally:
        if task is not None:
            await task
    return loadgen.stage_runtime_info[0], observer.reasons


# Rate 50 under duration 10 with 'errors >= 1' named error_limit, every request failing 0.3s after it is sent and
# the signal raised at 0.1s: the stage stops dispatching INTERRUPTED with requests in flight, and their failures
# land while those drain. The stage still reports 'interrupted', with no rule recorded as met.
@pytest.mark.timeout(30)
async def test_in_process_interrupt_is_not_overridden_by_failures_in_the_drain() -> None:
    stage = StandardLoadStage(
        rate=50, duration=10, stop_conditions=[NamedStopCondition(name="error_limit", condition="errors >= 1")]
    )
    info, reasons = await _run_in_process_with_late_errors(stage, timeout=0.3, interrupt_after=0.1)
    assert info.status == StageStatus.INTERRUPTED
    assert (info.stop_condition_met_at, info.stop_condition_met_by) == (None, None)
    assert reasons == ["interrupted"]


# A breaker the test opens once the stop condition has already met, so the stage ends FAILED with the rule set.
class _FlagBreaker(CircuitBreaker):
    def __init__(self) -> None:
        self.name = "errors"
        self._open = False

    def feed(self, metric: BaseModel) -> None:
        return None

    def is_open(self) -> bool:
        return self._open

    def reset(self) -> None:
        self._open = False

    def trip(self) -> None:
        self._open = True


# One chat request, so the in-process loop finishes dispatching while that request is still in flight.
class _OneRequestDataGenerator(MockDataGenerator):
    def get_data(self) -> Generator[InferenceAPIData, None, None]:
        yield next(super().get_data())


# The first failed result meets 'errors >= 1' (named error_limit) and, in that same observe call, raises the
# interrupt or opens the breaker. The wait loop checks those before the condition, so the stage ends
# INTERRUPTED or FAILED while the monitor is already met, and the recorded reason stays the abnormal status.
# Scheduling the interrupt on a concurrent sleep races that check. With both delays at 0.05s, 1 of 36
# parallel runs completed on error_limit instead of the interrupt.
@pytest.mark.timeout(30)
@pytest.mark.parametrize(
    ("trip", "status", "reason"),
    [("interrupt", StageStatus.INTERRUPTED, "interrupted"), ("breaker", StageStatus.FAILED, "failed")],
)
async def test_met_condition_does_not_override_interrupt_or_open_breaker(trip: str, status: StageStatus, reason: str) -> None:
    # "50" is an exact schedule (request k at t = k/50). The mock client's sleep is instant, so the failure is
    # recorded during the wait for the next slot, before that slot's deadline, and the wait loop then sees the trip.
    stage = StandardLoadStage(
        rate="50", duration=10, stop_conditions=[NamedStopCondition(name="error_limit", condition="errors >= 1")]
    )
    api_config = APIConfig(type=APIType.Chat)
    datagen = MockDataGenerator(api_config, DataConfig(type=DataGenType.Mock), None)
    observer = _StopReasons()
    loadgen = LoadGenerator(
        datagen, LoadConfig(type=LoadType.CONSTANT, stages=[stage], num_workers=0), stage_observer=observer
    )
    breaker = _FlagBreaker()
    if trip == "breaker":
        loadgen.circuit_breakers.append(breaker)
    held: list[StopConditionMonitor] = []
    original_for = LoadGenerator._stop_monitor_for
    original_observe = StopConditionMonitor.observe

    def capturing(
        self: LoadGenerator,
        stage_id: int,
        stage_arg: Union[StandardLoadStage, TraceSessionReplayLoadStage],
    ) -> Optional[StopConditionMonitor]:
        monitor = original_for(self, stage_id, stage_arg)
        if monitor is not None:
            held.append(monitor)
        return monitor

    def observe_and_trip(
        self: StopConditionMonitor,
        metric: RequestLifecycleMetric,
        now: float,
        phases: Optional[Mapping[str, int]] = None,
    ) -> None:
        original_observe(self, metric, now, phases)
        if self.met_at is None:
            return
        if trip == "breaker":
            breaker.trip()
        else:
            loadgen.interrupt_sig = True

    async def fail_immediately(_delay: float) -> None:
        return None

    collector = LocalRequestMetricCollector()
    collector.add_observer(loadgen.observe_result)
    client = MockModelServerClient(collector, api_config, timeout=0.01, mock_latency=1.0)
    with (
        unittest.mock.patch.object(LoadGenerator, "_stop_monitor_for", capturing),
        unittest.mock.patch.object(StopConditionMonitor, "observe", observe_and_trip),
        unittest.mock.patch("inference_perf.client.modelserver.mock_client.asyncio.sleep", fail_immediately),
    ):
        await loadgen.run(client)

    info = loadgen.stage_runtime_info[0]
    assert len(held) == 1
    assert held[0].met_at is not None
    assert info.status == status
    assert (info.stop_condition_met_at, info.stop_condition_met_by) == (None, None)
    assert info.stop_condition_values_when_met == {}
    assert observer.reasons == [reason]


# One request at rate 50 under duration 30 with 'errors >= 1' named error_limit, scheduled immediately and failing
# 0.05s after it is sent. The corpus ends before that failure, while the stage is still RUNNING and well short of
# its deadline, and the failure lands as the in-flight request drains. Detaching the monitor before the drain is
# what keeps the rule from being recorded; the deadline guard would not, because the failure is before it.
@pytest.mark.timeout(30)
async def test_in_process_drain_before_the_deadline_does_not_meet_on_a_running_stage() -> None:
    stage = StandardLoadStage(
        rate=50, duration=30, stop_conditions=[NamedStopCondition(name="error_limit", condition="errors >= 1")]
    )
    api_config = APIConfig(type=APIType.Chat)
    datagen = _OneRequestDataGenerator(api_config, DataConfig(type=DataGenType.Mock), None)
    observer = _StopReasons()
    loadgen = LoadGenerator(
        datagen, LoadConfig(type=LoadType.CONSTANT, stages=[stage], num_workers=0), stage_observer=observer
    )
    held: list[StopConditionMonitor] = []
    original_for = LoadGenerator._stop_monitor_for

    def capturing(
        self: LoadGenerator,
        stage_id: int,
        stage_arg: Union[StandardLoadStage, TraceSessionReplayLoadStage],
    ) -> Optional[StopConditionMonitor]:
        monitor = original_for(self, stage_id, stage_arg)
        if monitor is not None:
            held.append(monitor)
        return monitor

    def immediate(self: ConstantLoadTimer, initial: Optional[float] = None) -> Generator[float, None, None]:
        yield time.perf_counter() if initial is None else initial

    collector = LocalRequestMetricCollector()
    collector.add_observer(loadgen.observe_result)
    client = MockModelServerClient(collector, api_config, timeout=0.05, mock_latency=0.2)
    with (
        unittest.mock.patch.object(LoadGenerator, "_stop_monitor_for", capturing),
        unittest.mock.patch.object(ConstantLoadTimer, "start_timer", immediate),
    ):
        await loadgen.run(client)

    info = loadgen.stage_runtime_info[0]
    assert any(metric.error is not None for metric in collector.get_metrics())
    assert info.end_time - info.start_time < stage.effective_duration
    assert len(held) == 1
    assert held[0].met_at is None
    assert info.status == StageStatus.COMPLETED
    assert (info.stop_condition_met_at, info.stop_condition_met_by) == (None, None)
    assert observer.reasons == ["duration"]


# Rate 2 for 1s with 'errors >= 1' named error_limit, every request failing 1.2s after it is sent: no failure lands
# before the deadline, so the stage runs to it, and the failures that land while its requests drain do not count.
# The stage reports 'duration', with no rule recorded as met.
@pytest.mark.timeout(30)
async def test_in_process_deadline_is_not_overridden_by_failures_in_the_drain() -> None:
    stage = StandardLoadStage(
        rate=2, duration=1, stop_conditions=[NamedStopCondition(name="error_limit", condition="errors >= 1")]
    )
    info, reasons = await _run_in_process_with_late_errors(stage, timeout=1.2)
    assert info.status == StageStatus.COMPLETED
    assert (info.stop_condition_met_at, info.stop_condition_met_by) == (None, None)
    assert reasons == ["duration"]


# Builds the runtime info of a stage that ended with status, optionally met by a named rule.
def _ended(status: StageStatus, met_by: Optional[str] = None) -> StageRuntimeInfo:
    return StageRuntimeInfo(stage_id=0, rate=1.0, start_time=0.0, end_time=1.0, status=status, stop_condition_met_by=met_by)


# FAILED, TIMED_OUT and INTERRUPTED report their lowercase names, time-bounded or not, and those are exactly the
# names stop_conditions reserves for them.
def test_stage_stop_reason_names_an_abnormal_status() -> None:
    reasons = [
        _stage_stop_reason(_ended(s), b)
        for s in (StageStatus.FAILED, StageStatus.TIMED_OUT, StageStatus.INTERRUPTED)
        for b in (True, False)
    ]
    assert reasons == ["failed", "failed", "timed_out", "timed_out", "interrupted", "interrupted"]
    assert set(reasons) == set(ABNORMAL_STOP_REASONS)


# A rule that held is the reason even when the teardown after it failed the stage.
def test_stage_stop_reason_prefers_the_rule_that_held() -> None:
    assert _stage_stop_reason(_ended(StageStatus.FAILED, met_by="error_limit"), True) == "error_limit"


# A COMPLETED stage the runner says ran its time window to the end reports 'duration'.
def test_stage_stop_reason_completed_time_window_is_duration() -> None:
    assert _stage_stop_reason(_ended(StageStatus.COMPLETED), True) == "duration"


# A COMPLETED stage that finished a request or session count, or ran out of corpus early, reports none.
def test_stage_stop_reason_completed_without_a_time_window_is_none() -> None:
    assert _stage_stop_reason(_ended(StageStatus.COMPLETED), False) is None


# A stage with no runtime info yet reports no reason.
def test_stage_stop_reason_without_runtime_info_is_none() -> None:
    assert _stage_stop_reason(None, True) is None


# A SKIPPED stage never ran, so it reports no reason.
def test_stage_stop_reason_skipped_is_none() -> None:
    assert _stage_stop_reason(_ended(StageStatus.SKIPPED), True) is None


# The load generator passes the report's output-token rule to each stage's monitor.
def test_monitor_follows_use_server_output_tokens() -> None:
    stage = StandardLoadStage(rate=1, stop_condition="(t >= 10) | (errors >= 1)")
    load_config = LoadConfig(type=LoadType.CONSTANT, stages=[stage], num_workers=0)
    for flag in (False, True):
        loadgen = LoadGenerator(unittest.mock.MagicMock(spec=DataGenerator), load_config, use_server_output_tokens=flag)
        monitor = loadgen._stop_monitor_for(0, stage)
        assert monitor is not None and monitor.use_server_output_tokens is flag
    assert loadgen._stop_monitor_for(0, StandardLoadStage(rate=1, duration=10)) is None


# observe_result hands the monitor the live in-flight count: with 3 requests in flight, one result ends a stage on
# '(t >= 300) | (in_flight >= 3)' right away, without waiting for a tick.
def test_observe_result_reads_in_flight() -> None:
    stage = StandardLoadStage(rate=1, stop_condition="(t >= 300) | (in_flight >= 3)")
    loadgen = _loadgen(LoadConfig(type=LoadType.CONSTANT, stages=[stage], num_workers=0))
    monitor = loadgen._stop_monitor_for(0, stage)
    assert monitor is not None
    monitor.start(time.perf_counter())
    loadgen._stop_monitor = monitor
    loadgen._local_in_flight = 3
    metric = RequestLifecycleMetric(
        stage_id=0,
        scheduled_time=0.0,
        start_time=0.0,
        end_time=0.0,
        request_data="x",
        info=InferenceInfo(request_metrics=RequestMetrics(text=Text(input_tokens=1))),
        error=None,
    )
    loadgen.observe_result(metric)
    assert monitor.met_at is not None
    assert monitor.values_when_met == {"in_flight": 3.0}


# A stalled server ends the stage on the loop's tick, with no result arriving: at rate 20 every request takes 3s,
# and '(t >= 10) | ((in_flight > 0) & (since_last_completion > 1))' holds after t=1, before the first one finishes.
async def test_in_process_run_ends_a_stall_on_tick() -> None:
    stage = StandardLoadStage(rate=20, stop_condition="(t >= 10) | ((in_flight > 0) & (since_last_completion > 1))")
    info, _count = await _run_in_process_with_errors(stage, timeout=None, mock_latency=3.0)
    assert info.status.name == "COMPLETED"
    assert info.stop_condition_met_at is not None and 1 < info.stop_condition_met_at < 3


# A time-only stage (duration=1 at rate 4, every request failing) runs to its deadline: COMPLETED with
# stop_condition_met_at None and all 4 requests recorded.
async def test_time_only_stage_records_no_measured_stop() -> None:
    info, count = await _run_in_process_with_errors(StandardLoadStage(rate=4, duration=1))
    assert info.status.name == "COMPLETED"
    assert info.stop_condition_met_at is None
    assert count == 4, count


# Multiprocess run, two workers at rate 20 with '(t >= 10) | (count_over_sent(error, 0, 5) >= 5)', every request
# timing out, results drained by the multiprocess collector in the main process: each result's scheduled time comes
# back from its worker unchanged, so dispatch order places it, and the stage COMPLETES early with
# stop_condition_met_at set, far fewer than its 200 scheduled requests recorded, the remainder reported as dropped.
async def test_mp_run_ends_on_measured_condition() -> None:
    api_config = APIConfig(type=APIType.Chat)
    datagen = MockDataGenerator(api_config, DataConfig(type=DataGenType.Mock), None)
    load_config = LoadConfig(
        type=LoadType.CONSTANT,
        interval=0.1,
        stages=[StandardLoadStage(rate=20, stop_condition="(t >= 10) | (count_over_sent(error, 0, 5) >= 5)")],
        num_workers=2,
        worker_max_concurrency=4,
        stage_teardown_grace_seconds=10.0,
    )
    loadgen = LoadGenerator(datagen, load_config)
    collector = MultiprocessRequestMetricCollector()
    collector.add_observer(loadgen.observe_result)
    client = MockModelServerClient(collector, api_config, timeout=0.001, mock_latency=0.01)
    try:
        async with collector.start():
            await loadgen.run(client)
        info = loadgen.stage_runtime_info[0]
        assert info.status.name == "COMPLETED"
        assert info.stop_condition_met_at is not None
        assert info.dropped_requests is not None and info.dropped_requests > 0
        assert 5 <= len(collector.get_metrics()) < 200, len(collector.get_metrics())
    finally:
        await loadgen.stop()


# Multiprocess run, two workers at rate 20 for up to 10s, every request timing out: 'count_over_sent(error, 0, 5) >=
# 5' named first_five_failed ends the stage, and the run records it as stop_condition_met_by.
async def test_mp_run_records_the_rule_that_held() -> None:
    api_config = APIConfig(type=APIType.Chat)
    datagen = MockDataGenerator(api_config, DataConfig(type=DataGenType.Mock), None)
    stage = StandardLoadStage(
        rate=20,
        duration=10,
        stop_conditions=[
            NamedStopCondition(name="slow", condition="avg_over_last(latency, 5) > 60"),
            NamedStopCondition(name="first_five_failed", condition="count_over_sent(error, 0, 5) >= 5"),
        ],
    )
    load_config = LoadConfig(
        type=LoadType.CONSTANT,
        interval=0.1,
        stages=[stage],
        num_workers=2,
        worker_max_concurrency=4,
        stage_teardown_grace_seconds=10.0,
    )
    loadgen = LoadGenerator(datagen, load_config)
    collector = MultiprocessRequestMetricCollector()
    collector.add_observer(loadgen.observe_result)
    client = MockModelServerClient(collector, api_config, timeout=0.001, mock_latency=0.01)
    try:
        async with collector.start():
            await loadgen.run(client)
        info = loadgen.stage_runtime_info[0]
        assert info.status.name == "COMPLETED"
        assert info.stop_condition_met_by == "first_five_failed"
        assert 5 <= len(collector.get_metrics()) < 200, len(collector.get_metrics())
    finally:
        await loadgen.stop()


# A multiprocess CONSTANT run of one stage against a mock server that answers in `mock_latency` seconds,
# with `workers` workers of `permits` concurrent requests each. Returns the stage's runtime info and how
# many results were collected.
async def _run_multiprocess(
    stage: StandardLoadStage, *, mock_latency: float, workers: int = 2, permits: int = 4
) -> tuple[StageRuntimeInfo, int]:
    api_config = APIConfig(type=APIType.Chat)
    datagen = MockDataGenerator(api_config, DataConfig(type=DataGenType.Mock), None)
    load_config = LoadConfig(
        type=LoadType.CONSTANT,
        interval=0.1,
        stages=[stage],
        num_workers=workers,
        worker_max_concurrency=permits,
        stage_teardown_grace_seconds=10.0,
    )
    loadgen = LoadGenerator(datagen, load_config)
    collector = MultiprocessRequestMetricCollector()
    collector.add_observer(loadgen.observe_result)
    client = MockModelServerClient(collector, api_config, timeout=5.0, mock_latency=mock_latency)
    try:
        async with collector.start():
            await loadgen.run(client)
        return loadgen.stage_runtime_info[0], len(collector.get_metrics())
    finally:
        await loadgen.stop()


# Overload: 20 requests/s offered to one worker that holds 1 request at a time against a 0.5s server, so 2/s
# are sent and the rest pile up unsent. '(t >= 10) | (queued >= 10)' ends the stage well before 10s on the
# backlog alone, and the unsent requests are reported as dropped.
async def test_mp_run_ends_when_the_load_generator_falls_behind() -> None:
    stage = StandardLoadStage(rate=20, stop_condition="(t >= 10) | (queued >= 10)")
    info, results = await _run_multiprocess(stage, mock_latency=0.5, workers=1, permits=1)
    assert info.status.name == "COMPLETED"
    assert info.stop_condition_met_at is not None and info.stop_condition_met_at < 5
    assert info.dropped_requests is not None and info.dropped_requests >= 10
    assert results < 20, results


# A stage bounded by a request count or a time, whichever comes first: 20 requests/s against a 10ms server
# with '(t >= 10) | (completed >= 10)' ends on the tenth result, around half a second in, not at 10s.
async def test_mp_run_ends_on_a_request_count_before_its_time_bound() -> None:
    stage = StandardLoadStage(rate=20, stop_condition="(t >= 10) | (completed >= 10)")
    info, results = await _run_multiprocess(stage, mock_latency=0.01)
    assert info.status.name == "COMPLETED"
    assert info.stop_condition_met_at is not None and info.stop_condition_met_at < 5
    assert 10 <= results < 200, results


# A measured stop_condition whose measured clause never holds runs cleanly to its deadline even when tail
# requests finish after t >= boundary: stop_condition_met_at stays None and zero requests are dropped.
async def test_mp_measured_stage_reaching_deadline_keeps_met_at_none_and_drops_nothing() -> None:
    stage = StandardLoadStage(rate=10, stop_condition="(t >= 1) | (errors >= 100)")
    info, results = await _run_multiprocess(stage, mock_latency=0.25)
    assert info.status.name == "COMPLETED"
    assert info.stop_condition_met_at is None
    assert info.dropped_requests == 0
    assert results == 10


# Low-rate in-process stage with requests scheduled at 0.05s and 8.0s: when request 0 fails right
# away, the loop wakes during its 8s inter-arrival sleep and exits without dispatching request 1.
async def test_in_process_low_rate_wakes_during_sleep_and_does_not_dispatch_extra(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _FixedTimer:
        def start_timer(self, initial: float) -> object:
            return iter([initial + 0.05, initial + 8.0])

    monkeypatch.setattr(LoadGenerator, "get_timer", lambda self, rate, duration: _FixedTimer())
    stage = StandardLoadStage(rate=0.5, stop_condition="(t >= 10) | (errors >= 1)")
    started = time.perf_counter()
    info, count = await _run_in_process_with_errors(stage, timeout=0.001, mock_latency=0.01)
    elapsed = time.perf_counter() - started
    assert info.status.name == "COMPLETED"
    assert info.stop_condition_met_at is not None
    assert count == 1, f"expected 1 request before stop, got {count}"
    assert elapsed < 2.0, f"loop slept through the stop condition ({elapsed:.2f}s)"


# In-process (num_workers=0) observe_result sees the finishing request already removed from in_flight:
# with 1 request at a time, '(t >= 1) | (in_flight >= 1)' does not falsely trigger on completion, while
# '(t >= 10) | ((completed >= 1) & (in_flight <= 0))' triggers right on the first completion.
async def test_in_process_observe_result_does_not_overcount_finishing_request_in_flight(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _SpacedTimer:
        def start_timer(self, initial: float) -> object:
            return iter([initial + 0.05, initial + 0.5])

    monkeypatch.setattr(LoadGenerator, "get_timer", lambda self, rate, duration: _SpacedTimer())
    no_trigger = StandardLoadStage(rate=2, stop_condition="(t >= 1) | (in_flight >= 1)")
    info_none, count_none = await _run_in_process_with_errors(no_trigger, timeout=None, mock_latency=0.01)
    assert info_none.stop_condition_met_at is None
    assert count_none == 2

    triggers = StandardLoadStage(rate=2, stop_condition="(t >= 10) | ((completed >= 1) & (in_flight <= 0))")
    info_met, count_met = await _run_in_process_with_errors(triggers, timeout=None, mock_latency=0.01)
    assert info_met.stop_condition_met_at is not None
    assert count_met == 1
