# Copyright 2026 The Kubernetes Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""A worker's concurrency limit can change while requests are in flight.

The unit tests drive _ConcurrencyLimit directly. The worker tests run a real
Worker process, change its shared limit in the middle of a stage, and sample
the shared in-flight counter from the test process, which is what the main
process sees too.
"""

import asyncio
import json
import logging
import threading
import time
from pathlib import Path
from typing import Generator, List, Optional
from unittest.mock import Mock

import pytest

from inference_perf.analysis.analyze import analyze_reports
from inference_perf.apis.base import InferenceAPIData, InferenceInfo, RequestLifecycleMetric
from inference_perf.apis.chat import ChatCompletionAPIData, ChatMessage
from inference_perf.client.modelserver.base import ModelServerClient
from inference_perf.client.modelserver.metrics import BaseMetrics
from inference_perf.client.server_metrics.base import PerfRuntimeParameters, StageRuntimeInfo, StageStatus
from inference_perf.config import (
    APIConfig,
    APIType,
    ConcurrentLoadStage,
    Config,
    DataConfig,
    DataGenType,
    LoadConfig,
    LoadType,
    ReportConfig,
    StandardLoadStage,
)
from inference_perf.datagen import MockDataGenerator
from inference_perf.loadgen.load_generator import LoadGenerator, RequestQueueData, RequestSlots, Worker, _ConcurrencyLimit
from inference_perf.payloads import RequestMetrics, Text
from inference_perf.reportgen.base import ReportGenerator, summarize_requests
from inference_perf.utils.mp_context import MP_CONTEXT
from inference_perf.utils.numeric.concurrency_schedule import ConcurrencySchedule
from inference_perf.utils.request_queue import RequestQueue


# Acquire a limit of 2 twice, then try a third time.
# Expected: the third acquire is still waiting 50ms later; 2 permits are in use.
async def test_acquire_waits_at_the_limit() -> None:
    limit = _ConcurrencyLimit(2)
    await limit.acquire()
    await limit.acquire()
    third = asyncio.ensure_future(limit.acquire())
    await asyncio.sleep(0.05)
    assert not third.done()
    assert limit.in_use == 2
    third.cancel()


# A third acquire is waiting at limit 2, then the limit is raised to 3.
# Expected: the waiting acquire gets in straight away, with nothing released.
async def test_raising_the_limit_admits_a_waiter_without_a_release() -> None:
    limit = _ConcurrencyLimit(2)
    await limit.acquire()
    await limit.acquire()
    third = asyncio.ensure_future(limit.acquire())
    await asyncio.sleep(0.01)
    limit.set_limit(3)
    await asyncio.wait_for(third, timeout=1.0)
    assert limit.in_use == 3


# 4 permits are held at limit 4, then the limit is lowered to 2.
# Expected: nothing held is taken back (4 still in use). A new acquire waits
# through 2 releases (4 -> 2 in use) and gets in after the 3rd (2 -> 1).
async def test_lowering_the_limit_waits_for_in_flight_to_drain_below_it() -> None:
    limit = _ConcurrencyLimit(4)
    for _ in range(4):
        await limit.acquire()
    limit.set_limit(2)
    assert limit.in_use == 4
    waiter = asyncio.ensure_future(limit.acquire())
    for _ in range(2):
        limit.release()
        await asyncio.sleep(0.01)
        assert not waiter.done()
    limit.release()
    await asyncio.wait_for(waiter, timeout=1.0)
    assert limit.in_use == 2


# Limit 0, one acquire waiting; then the limit goes to 1.
# Expected: the acquire waits while the limit is 0 and gets in once it is 1.
async def test_zero_parks_until_the_limit_rises() -> None:
    limit = _ConcurrencyLimit(0)
    waiter = asyncio.ensure_future(limit.acquire())
    await asyncio.sleep(0.05)
    assert not waiter.done()
    limit.set_limit(1)
    await asyncio.wait_for(waiter, timeout=1.0)
    assert limit.in_use == 1


# An acquire times out (the worker loop bounds each acquire with wait_for),
# then the limit is raised.
# Expected: the timed-out acquire took no permit (0 in use), and a new one
# gets in at once.
async def test_a_timed_out_acquire_takes_no_permit() -> None:
    limit = _ConcurrencyLimit(0)
    with pytest.raises(asyncio.TimeoutError):
        await asyncio.wait_for(limit.acquire(), timeout=0.05)
    assert limit.in_use == 0
    limit.set_limit(1)
    await asyncio.wait_for(limit.acquire(), timeout=1.0)
    assert limit.in_use == 1


# With 4 waiters queued at limit 1, raising the limit to 2 wakes only 1 waiter (not all 4),
# and if a woken waiter is cancelled before resuming, it passes the permit to the next waiter.
async def test_wake_only_wakes_available_slots_and_hands_off_on_cancel() -> None:
    limit = _ConcurrencyLimit(1)
    await limit.acquire()
    waiters = [asyncio.create_task(limit.acquire()) for _ in range(4)]
    await asyncio.sleep(0.01)
    assert len(limit._waiters) == 4
    limit.set_limit(2)
    # Exactly one waiter popped for the single newly available slot; 3 remain queued.
    assert len(limit._waiters) == 3
    # Cancel the woken waiter before it resumes; it must hand off to waiter[1].
    waiters[0].cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiters[0]
    await asyncio.wait_for(waiters[1], timeout=1.0)
    assert limit.in_use == 2
    for w in waiters[2:]:
        assert not w.done()
        w.cancel()
        with pytest.raises(asyncio.CancelledError):
            await w


# MockDataGenerator that pins requests round-robin to 4 preferred workers (like conversation_replay).
class _PinnedMockDataGenerator(MockDataGenerator):
    def is_preferred_worker_requested(self) -> bool:
        return True

    def preferred_worker_count(self) -> int:
        return 4

    def get_data(self) -> Generator[InferenceAPIData, None, None]:
        i = 0
        while True:
            yield ChatCompletionAPIData(
                messages=[ChatMessage(role="user", content=f"pinned prompt {i}")],
                preferred_worker_id=i % 4,
            )
            i += 1


# Worker tests below: every request takes REQUEST_SECONDS, so the in-flight
# count follows the limit closely and a drain takes one request's time.
REQUEST_SECONDS = 0.4


# A client whose requests take REQUEST_SECONDS and do nothing else.
# Input: any request. Expected: returns after REQUEST_SECONDS.
class _SleepClient(ModelServerClient):
    def __init__(self) -> None:
        super().__init__(APIConfig(type=APIType.Chat))

    def get_supported_apis(self) -> List[APIType]:
        return [APIType.Chat]

    def get_prometheus_metric_metadata(self) -> BaseMetrics:
        raise NotImplementedError("not used in concurrency tests")

    async def process_request(
        self, data: InferenceAPIData, stage_id: int, scheduled_time: float, lora_adapter: Optional[str] = None
    ) -> None:
        await asyncio.sleep(REQUEST_SECONDS)


# MockDataGenerator whose first request yields immediately and subsequent requests
# block synchronously on the main thread, simulating a large synchronous enqueue loop.
class _SlowEnqueueMockDataGenerator(MockDataGenerator):
    def __init__(
        self,
        api_config: APIConfig,
        config: DataConfig,
        per_request_delay: float,
    ) -> None:
        super().__init__(api_config, config, None)
        self.per_request_delay = per_request_delay
        self.last_yielded_at = 0.0

    def get_data(self) -> Generator[InferenceAPIData, None, None]:
        i = 0
        while True:
            if i > 0:
                time.sleep(self.per_request_delay)
            self.last_yielded_at = time.perf_counter()
            yield ChatCompletionAPIData(messages=[ChatMessage(role="user", content=f"slow prompt {i}")])
            i += 1


# One Worker process with a shared concurrency limit, driven like a concurrent
# stage: every request is queued at once and the limit alone paces them.
# Input: the worker's starting limit (and optional datagen). Expected: a running
# worker whose limit the test can change with set_limit() and whose in-flight count it can read.
class _WorkerHarness:
    def __init__(self, initial_limit: int, datagen: Optional[MockDataGenerator] = None) -> None:
        api_config = APIConfig(type=APIType.Chat)
        self.datagen = datagen or MockDataGenerator(api_config, DataConfig(type=DataGenType.Mock), None)
        load_config = LoadConfig(type=LoadType.CONSTANT, stages=[StandardLoadStage(rate=1, duration=1)], num_workers=1)
        self.loadgen = LoadGenerator(self.datagen, load_config)
        self.request_queue: RequestQueue[RequestQueueData] = RequestQueue(1)
        self.finished_counter = MP_CONTEXT.Value("i", 0)
        self.request_slots = RequestSlots(1)
        self.skipped_counter = MP_CONTEXT.Value("i", 0)
        self.shared_limit = MP_CONTEXT.Value("i", initial_limit)
        self.request_phase = MP_CONTEXT.Event()
        self.stop_signal = MP_CONTEXT.Event()
        self.cancel_signal = MP_CONTEXT.Event()
        self.request_phase.set()
        self.loadgen._force_stop_signal = MP_CONTEXT.Event()
        self.loadgen._stage_boundary_seq = MP_CONTEXT.Value("i", 0)
        worker = Worker(
            0,
            _SleepClient(),
            self.request_queue.get_channel(0),
            self.datagen,
            initial_limit,
            self.stop_signal,
            self.cancel_signal,
            self.request_phase,
            self.finished_counter,
            self.request_slots,
            self.skipped_counter,
            self.shared_limit,
            base_seed=42,
            force_stop_signal=self.loadgen._force_stop_signal,
            stage_done_counter=MP_CONTEXT.Value("i", 0),
            stage_boundary_seq=self.loadgen._stage_boundary_seq,
            teardown_grace_seconds=5.0,
        )
        worker.start()
        self.loadgen.workers = [worker]

    def set_limit(self, limit: int) -> None:
        with self.shared_limit.get_lock():
            self.shared_limit.value = limit

    def in_flight(self) -> int:
        return self.request_slots.in_flight()

    async def run_stage(self, num_requests: int, concurrency: Optional[ConcurrencySchedule] = None) -> None:
        # Same shape main.py gives a concurrent stage: rate = num_requests over 1s.
        await self.loadgen.run_stage(
            0,
            rate=num_requests,
            duration=1,
            request_queue=self.request_queue,
            finished_requests_counter=self.finished_counter,
            skipped_requests_counter=self.skipped_counter,
            request_phase=self.request_phase,
            cancel_signal=self.cancel_signal,
            timeout=60.0,
            concurrency=concurrency,
        )

    def shutdown(self) -> None:
        self.stop_signal.set()
        self.request_phase.set()
        for worker in self.loadgen.workers:
            worker.join(timeout=3.0)
            if worker.is_alive():
                worker.terminate()
                worker.join(timeout=3.0)


# Sample the in-flight count every 10ms for `seconds`.
# Input: a harness and a duration. Expected: the list of samples, in order.
async def _sample(harness: _WorkerHarness, seconds: float) -> List[int]:
    samples = []
    deadline = time.perf_counter() + seconds
    while time.perf_counter() < deadline:
        samples.append(harness.in_flight())
        await asyncio.sleep(0.01)
    return samples


# The longest stretch of consecutive samples below `floor`, in samples (10ms each).
# Input: samples [2, 1, 1, 2, 0, 2] and floor 2. Expected: 2 (the "1, 1").
# A handoff between one request finishing and the next starting dips for a
# sample or two; a drain lasts a whole request (REQUEST_SECONDS = 40 samples).
def _longest_run_below(samples: List[int], floor: int) -> int:
    longest = run = 0
    for sample in samples:
        run = run + 1 if sample < floor else 0
        longest = max(longest, run)
    return longest


# Verifies _longest_run_below counts the longest consecutive dip below floor (2 for [1, 1], 0 when none).
def test_longest_run_below_counts_consecutive_dips() -> None:
    assert _longest_run_below([2, 1, 1, 2, 0, 2], 2) == 2
    assert _longest_run_below([3, 3], 2) == 0


# A worker at limit 3 serves 30 requests that all arrive together.
# Expected: in flight never exceeds 3, reaches 3, and all 30 finish.
# This is the fixed-concurrency behaviour a plain integer level has always had.
async def test_fixed_limit_caps_in_flight() -> None:
    harness = _WorkerHarness(initial_limit=3)
    try:
        stage = asyncio.ensure_future(harness.run_stage(30))
        samples = await _sample(harness, 3.5)
        await stage
        assert max(samples) == 3
        assert harness.finished_counter.value == 30
    finally:
        harness.shutdown()


# A worker starts at limit 2 with 80 requests queued. Once 2 are in flight the
# limit rises to 6, and later falls to 1.
# Expected: in flight reaches 6 within one request time of the rise, and never
# dips below 2 for longer than a handoff (no drain before resizing up). After
# the fall it settles at 1 within one request time (at most 1 in flight, and
# 1 nearly all the time), and never sits at 0 longer than a handoff.
async def test_limit_changes_mid_stage_without_draining() -> None:
    harness = _WorkerHarness(initial_limit=2)
    try:
        stage = asyncio.ensure_future(harness.run_stage(80))
        # Requests start 1s after run_stage is called; let the first ones run.
        before = await _sample(harness, 1.8)
        assert max(before) == 2

        harness.set_limit(6)
        after_rise = await _sample(harness, REQUEST_SECONDS + 0.2)
        assert max(after_rise) == 6
        assert _longest_run_below(after_rise, 2) <= 5, "in flight drained while resizing up"

        harness.set_limit(1)
        settling = await _sample(harness, REQUEST_SECONDS + 0.2)
        settled = await _sample(harness, 1.0)
        assert _longest_run_below(settling, 1) <= 5, "resizing down must not drain the worker"
        assert max(settled) == 1
        assert settled.count(1) >= 0.8 * len(settled), f"1 in flight only {settled.count(1)}/{len(settled)} samples"

        harness.set_limit(20)
        await stage
        assert harness.finished_counter.value == 80
    finally:
        harness.shutdown()


# A worker starts at limit 0 (a concurrency level below the worker count gives
# some workers 0), then its limit rises to 2 mid-stage.
# Expected: nothing is in flight while the limit is 0, then the worker picks
# the requests up and all 10 finish.
async def test_worker_at_zero_resumes_when_the_limit_rises() -> None:
    harness = _WorkerHarness(initial_limit=0)
    try:
        stage = asyncio.ensure_future(harness.run_stage(10))
        parked = await _sample(harness, 1.5)
        assert max(parked) == 0
        harness.set_limit(2)
        resumed = await _sample(harness, REQUEST_SECONDS + 0.3)
        assert max(resumed) == 2
        await stage
        assert harness.finished_counter.value == 10
    finally:
        harness.shutdown()


# The full path: a stage whose level is an expression, 1 before t=1.5s and 4
# after, run by the load generator against a real worker.
# Expected: 1 in flight before the step, 4 after it (the load generator moves
# the worker's limit on its own), all 40 requests finish, and the stage
# records its peak (4) and the expression.
async def test_stage_follows_a_concurrency_expression() -> None:
    raw = "Piecewise((1, t < 1.5), (4, True))"
    schedule = ConcurrencySchedule(raw)
    harness = _WorkerHarness(initial_limit=schedule.initial)
    try:
        stage = asyncio.ensure_future(harness.run_stage(40, concurrency=schedule))
        # t=0 is 1s after run_stage starts, so the step lands at about 2.5s.
        before_step = await _sample(harness, 2.3)
        await asyncio.sleep(0.3)
        after_step = await _sample(harness, 1.0)
        await stage
        assert max(before_step) == 1
        assert max(after_step) == 4
        assert harness.finished_counter.value == 40
        info = harness.loadgen.stage_runtime_info[0]
        assert (info.concurrency_level, info.concurrency_expression) == (4, raw)
    finally:
        harness.shutdown()


# A constant concurrency stage (integer or constant expression) records concurrency_expression=None
# on StageRuntimeInfo; a varying one records the expression string.
async def test_constant_concurrency_stage_records_no_expression() -> None:
    harness = _WorkerHarness(initial_limit=2)
    try:
        await harness.run_stage(6, concurrency=ConcurrencySchedule("2"))
        info = harness.loadgen.stage_runtime_info[0]
        assert (info.concurrency_level, info.concurrency_expression) == (2, None)
    finally:
        harness.shutdown()


# Regression for preferred-worker deadlock: 2 workers, a preferred-worker datagen, and a concurrency
# schedule that drops from 4 to 1 at t=0.2s. Routing at min_level keeps all pinned requests on
# workers that retain >= 1 permit throughout the stage, so all 16 requests complete cleanly.
@pytest.mark.timeout(30)
async def test_preferred_worker_dropping_concurrency_does_not_deadlock() -> None:
    api_config = APIConfig(type=APIType.Chat)
    datagen = _PinnedMockDataGenerator(api_config, DataConfig(type=DataGenType.Mock), None)
    stage = ConcurrentLoadStage(num_requests=16, concurrency_level="Piecewise((4, t < 0.2), (1, True))")
    stage.rate = 16
    stage.duration = 1
    load_config = LoadConfig(
        type=LoadType.CONCURRENT,
        stages=[stage],
        num_workers=2,
        interval=0,
        stage_teardown_grace_seconds=5.0,
    )
    loadgen = LoadGenerator(datagen, load_config)
    try:
        await loadgen.mp_run(_SleepClient())
        info = loadgen.stage_runtime_info[0]
        assert info.status == StageStatus.COMPLETED
        assert info.dropped_requests == 0
    finally:
        await loadgen.stop()


# Regression for multi-stage burst: Stage 0 runs at concurrency 8, Stage 1 drops to concurrency 1
# on the same worker. The worker refreshes its semaphore synchronously at the start of Stage 1 so
# in-flight requests in Stage 1 never burst above 1.
@pytest.mark.timeout(30)
async def test_multi_stage_drop_does_not_burst_above_new_limit() -> None:
    api_config = APIConfig(type=APIType.Chat)
    datagen = MockDataGenerator(api_config, DataConfig(type=DataGenType.Mock), None)
    stage0 = ConcurrentLoadStage(num_requests=8, concurrency_level=8)
    stage0.rate = 8
    stage0.duration = 1
    stage1 = ConcurrentLoadStage(num_requests=4, concurrency_level=1)
    stage1.rate = 4
    stage1.duration = 1
    load_config = LoadConfig(
        type=LoadType.CONCURRENT,
        stages=[stage0, stage1],
        num_workers=1,
        interval=0,
        stage_teardown_grace_seconds=5.0,
    )
    loadgen = LoadGenerator(datagen, load_config)
    stage1_samples: List[int] = []
    done = asyncio.Event()

    async def poll_stage1() -> None:
        while not done.is_set():
            if 0 in loadgen.stage_runtime_info and loadgen._request_slots is not None:
                stage1_samples.append(loadgen.in_flight_requests())
            await asyncio.sleep(0.01)

    poller = asyncio.create_task(poll_stage1())
    try:
        await loadgen.mp_run(_SleepClient())
    finally:
        done.set()
        await poller
        await loadgen.stop()
    assert loadgen.stage_runtime_info[0].status == StageStatus.COMPLETED
    assert loadgen.stage_runtime_info[1].status == StageStatus.COMPLETED
    assert stage1_samples and max(stage1_samples) == 1


# Varying concurrency reports emit peak_concurrency and concurrency_expression while omitting fixed
# concurrency; constant concurrency reports emit concurrency alone; analyze_reports skips varying
# stages so they do not pollute steady-state concurrency or QPS charts.
async def test_varying_concurrency_report_fields_and_analysis(tmp_path: Path) -> None:
    metric = RequestLifecycleMetric(
        stage_id=0,
        scheduled_time=0.0,
        start_time=0.0,
        end_time=0.5,
        request_data="prompt",
        info=InferenceInfo(request_metrics=RequestMetrics(text=Text(input_tokens=10, output_tokens=5))),
        error=None,
    )
    fixed = summarize_requests([metric], [50], stage_rate=10.0, stage_concurrency=4).model_dump()
    assert fixed["load_summary"]["concurrency"] == 4
    assert "peak_concurrency" not in fixed["load_summary"]
    assert "concurrency_expression" not in fixed["load_summary"]

    varying = summarize_requests(
        [metric],
        [50],
        stage_rate=10.0,
        stage_concurrency=8,
        stage_concurrency_expression="Piecewise((2, t < 4), (8, True))",
    ).model_dump()
    assert "concurrency" not in varying["load_summary"]
    assert varying["load_summary"]["peak_concurrency"] == 8
    assert varying["load_summary"]["concurrency_expression"] == "Piecewise((2, t < 4), (8, True))"

    # Generate full stage report via ReportGenerator and confirm validation passes cleanly.
    stage_cfg = ConcurrentLoadStage(num_requests=10, concurrency_level="Piecewise((2, t < 4), (8, True))")
    config = Config(load=LoadConfig(type=LoadType.CONCURRENT, stages=[stage_cfg]))
    generator = ReportGenerator(
        metrics_client=None, metrics_collector=Mock(get_metrics=Mock(return_value=[metric])), config=config
    )
    runtime_params = PerfRuntimeParameters(
        start_time=0.0,
        duration=1.0,
        model_server_metrics=BaseMetrics(),
        stages={
            0: StageRuntimeInfo(
                stage_id=0,
                rate=10.0,
                start_time=0.0,
                end_time=1.0,
                status=StageStatus.COMPLETED,
                concurrency_level=8,
                concurrency_expression="Piecewise((2, t < 4), (8, True))",
            )
        },
    )
    reports = {r.name: r for r in await generator.generate_reports(ReportConfig(), runtime_params)}
    stage_summary = reports["stage_0_lifecycle_metrics"].get_contents()["load_summary"]
    assert "concurrency" not in stage_summary
    assert stage_summary["peak_concurrency"] == 8
    assert stage_summary["concurrency_expression"] == "Piecewise((2, t < 4), (8, True))"
    validation = reports["validation"].get_contents()
    assert validation["global"]["errors"] == []

    # Writing the varying stage report into a directory and running analyze_reports skips it
    # instead of generating misleading latency_vs_concurrency or latency_vs_qps charts.
    (tmp_path / "stage_0_lifecycle_metrics.json").write_text(json.dumps(reports["stage_0_lifecycle_metrics"].get_contents()))
    analyze_reports([str(tmp_path)])
    assert not (tmp_path / "latency_vs_concurrency.png").exists()
    assert not (tmp_path / "latency_vs_qps.png").exists()


# Enqueue takes ~2s synchronously while a step from 1 to 6 is due at t=0.3s (1.3s after run_stage starts).
# Expected: the shared limit updates to 6 near t=0.3s while enqueueing is still in progress, not after it ends.
@pytest.mark.timeout(30)
async def test_schedule_changes_apply_during_slow_enqueue() -> None:
    api_config = APIConfig(type=APIType.Chat)
    datagen = _SlowEnqueueMockDataGenerator(api_config, DataConfig(type=DataGenType.Mock), per_request_delay=0.22)
    schedule = ConcurrencySchedule("Piecewise((1, t < 0.3), (6, True))")
    harness = _WorkerHarness(initial_limit=schedule.initial, datagen=datagen)
    applied_at: List[float] = []
    stop_sampler = threading.Event()

    # Poll the shared limit from a thread so sampling continues while the event loop is blocked.
    def _sampler() -> None:
        while not stop_sampler.is_set():
            if harness.shared_limit.value == 6:
                applied_at.append(time.perf_counter())
                return
            stop_sampler.wait(0.005)

    sampler = threading.Thread(target=_sampler, daemon=True)
    sampler.start()
    try:
        called = time.perf_counter()
        await harness.run_stage(10, concurrency=schedule)
        t0 = called + 1.0
        assert applied_at, "shared concurrency limit never updated to 6"
        assert applied_at[0] < datagen.last_yielded_at, (
            f"step applied after enqueue finished (applied={applied_at[0] - t0:.2f}s, "
            f"enqueue_done={datagen.last_yielded_at - t0:.2f}s)"
        )
        assert 0.25 <= applied_at[0] - t0 <= 0.65, f"step due at t=0.30s applied at t={applied_at[0] - t0:.2f}s"
        assert harness.finished_counter.value == 10
    finally:
        stop_sampler.set()
        sampler.join(timeout=1.0)
        harness.shutdown()


# 2 workers with pinned vs unpinned datagens and schedules whose min_level either caps active workers or does not.
# Expected: mp_run logs the worker cap only when preferred-worker routing is enabled and min_level < peak worker count.
@pytest.mark.timeout(30)
@pytest.mark.parametrize(
    ("pinned", "level", "expect_log"),
    [
        pytest.param(True, "Piecewise((1, t < 0.2), (4, True))", True, id="pinned_capped"),
        pytest.param(True, "Piecewise((2, t < 0.2), (4, True))", False, id="pinned_uncapped"),
        pytest.param(False, "Piecewise((1, t < 0.2), (4, True))", False, id="unpinned_ramp"),
    ],
)
async def test_pinned_worker_cap_logs_only_when_min_level_caps_workers(
    pinned: bool,
    level: str,
    expect_log: bool,
    caplog: pytest.LogCaptureFixture,
) -> None:
    api_config = APIConfig(type=APIType.Chat)
    data_config = DataConfig(type=DataGenType.Mock)
    datagen: MockDataGenerator = (
        _PinnedMockDataGenerator(api_config, data_config, None) if pinned else MockDataGenerator(api_config, data_config, None)
    )
    stage = ConcurrentLoadStage(num_requests=4, concurrency_level=level)
    stage.rate = 4
    stage.duration = 1
    load_config = LoadConfig(
        type=LoadType.CONCURRENT,
        stages=[stage],
        num_workers=2,
        interval=0,
        stage_teardown_grace_seconds=5.0,
    )
    loadgen = LoadGenerator(datagen, load_config)
    with caplog.at_level(logging.INFO, logger="inference_perf.loadgen.load_generator"):
        try:
            await loadgen.mp_run(_SleepClient())
        finally:
            await loadgen.stop()
    if expect_log:
        assert "caps active workers at 1" in caplog.text
        assert "min concurrency 1" in caplog.text
        assert "peak concurrency 4" in caplog.text
    else:
        assert "caps active workers" not in caplog.text
