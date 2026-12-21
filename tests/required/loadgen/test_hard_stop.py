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
"""load.hard_stop: a stage ends at start + duration, with no drain and no grace."""

import asyncio
import contextlib
import gc
import multiprocessing as mp
import threading
import time
import unittest
import warnings
from typing import Generator, List, Optional
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from inference_perf.apis import CompletionAPIData, InferenceAPIData, LazyLoadInferenceAPIData
from inference_perf.client.modelserver import ModelServerClient
from inference_perf.config import (
    APIType,
    BatchJobConfig,
    BatchLoadStage,
    ConcurrentLoadStage,
    LoadConfig,
    LoadType,
    StandardLoadStage,
    TraceSessionReplayLoadStage,
)
from inference_perf.datagen import DataGenerator, LazyLoadDataMixin
from inference_perf.loadgen.load_generator import LoadGenerator, RequestQueueData, RequestSlots, Worker
from inference_perf.utils.request_queue import RequestQueue


# A CONSTANT-load LoadGenerator over a MagicMock datagen yielding MagicMock requests,
# with `num_workers` workers (none started) and the given hard_stop setting.
def _make_load_generator(
    hard_stop: bool,
    num_workers: int = 2,
    rate: float = 10,
    duration: int = 1,
    max_items: int = 100000,
) -> LoadGenerator:
    datagen = MagicMock(spec=DataGenerator)
    datagen.trace = None
    datagen.is_preferred_worker_requested.return_value = False
    datagen.get_data.side_effect = lambda: iter(MagicMock(preferred_worker_id=-1) for _ in range(max_items))
    load_config = LoadConfig(
        type=LoadType.CONSTANT,
        num_workers=num_workers,
        stages=[StandardLoadStage(rate=rate, duration=duration)],
        base_seed=42,
        hard_stop=hard_stop,
        stage_teardown_grace_seconds=120,
    )
    with patch("inference_perf.loadgen.load_generator.get_circuit_breaker"):
        return LoadGenerator(datagen, load_config)


# hard_stop is accepted for constant and poisson loads.
@pytest.mark.parametrize("load_type", [LoadType.CONSTANT, LoadType.POISSON])
def test_hard_stop_accepted_for_constant_and_poisson(load_type: LoadType) -> None:
    cfg = LoadConfig(type=load_type, stages=[StandardLoadStage(rate=1, duration=1)], hard_stop=True)
    assert cfg.hard_stop is True


# hard_stop is rejected at config time for concurrent, trace_replay, trace_session_replay, and batch load types.
def test_hard_stop_rejected_for_unsupported_load_types() -> None:
    with pytest.raises(ValueError, match="hard_stop is not supported for the CONCURRENT"):
        LoadConfig(
            type=LoadType.CONCURRENT,
            stages=[ConcurrentLoadStage(num_requests=10, concurrency_level=2)],
            hard_stop=True,
        )
    with pytest.raises(ValueError, match="hard_stop is not supported for the TRACE_REPLAY"):
        LoadConfig(
            type=LoadType.TRACE_REPLAY,
            stages=[StandardLoadStage(rate=1, duration=1)],
            hard_stop=True,
        )
    with pytest.raises(ValueError, match="hard_stop is not supported for the TRACE_SESSION_REPLAY"):
        LoadConfig(
            type=LoadType.TRACE_SESSION_REPLAY,
            stages=[TraceSessionReplayLoadStage(concurrent_sessions=1)],
            hard_stop=True,
        )
    with pytest.raises(ValueError, match="hard_stop is not supported for the BATCH"):
        LoadConfig(
            type=LoadType.BATCH,
            stages=[BatchLoadStage(batches=[BatchJobConfig(batch_size=4)])],
            hard_stop=True,
        )


# With hard_stop the configured stage_teardown_grace_seconds (120) is not applied:
# the effective grace is 0, so in-flight requests are cancelled at once. Without
# hard_stop the configured 120 s stays.
def test_hard_stop_zeroes_the_teardown_grace() -> None:
    assert _make_load_generator(hard_stop=True).teardown_grace_seconds == 0.0
    assert _make_load_generator(hard_stop=False).teardown_grace_seconds == 120.0


class TestRunStageStopAtDeadline(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.load_generator = _make_load_generator(hard_stop=True)
        self.load_generator.workers = []  # no worker processes: teardown has nobody to wait for
        self.request_queue = MagicMock(spec=RequestQueue)
        self.request_queue.num_channels = 1
        self.finished = mp.Value("i", 0)

    # Runs one stage of rate=10 for `duration` seconds on which no request ever finishes.
    async def _run(
        self,
        stop_at_deadline: bool,
        duration: float = 0.5,
        timeout: Optional[float] = None,
    ) -> float:
        started = time.perf_counter()
        await self.load_generator.run_stage(
            stage_id=0,
            rate=10,
            duration=duration,
            request_queue=self.request_queue,
            finished_requests_counter=self.finished,
            skipped_requests_counter=mp.Value("i", 0),
            request_phase=MagicMock(),
            cancel_signal=MagicMock(),
            timeout=timeout,
            stop_at_deadline=stop_at_deadline,
        )
        return time.perf_counter() - started

    # stop_at_deadline=True with duration=0.5 on a stage whose requests never finish: the stage ends as
    # COMPLETED 1 s (schedule lead-in) + 0.5 s after it began, not when the last
    # request finishes (never) and not at the 1 s poll granularity (it would be 2 s).
    async def test_stage_ends_at_planned_end_as_completed(self) -> None:
        elapsed = await self._run(stop_at_deadline=True, duration=0.5)

        self.assertEqual(self.load_generator.stage_runtime_info[0].status.name, "COMPLETED")
        self.assertGreaterEqual(elapsed, 1.45)
        self.assertLess(elapsed, 1.9)

    # The same stuck stage with stop_at_deadline=False and timeout=0.5 ends TIMED_OUT,
    # which is how a cap reads, unlike a planned end.
    async def test_timeout_without_stop_at_deadline_still_reads_timed_out(self) -> None:
        await self._run(stop_at_deadline=False, duration=1.0, timeout=0.5)

        self.assertEqual(self.load_generator.stage_runtime_info[0].status.name, "TIMED_OUT")

    # When a signal arrives before or at the hard_stop deadline, run_stage records
    # INTERRUPTED rather than masking the signal as COMPLETED.
    async def test_signal_at_deadline_is_not_masked_as_completed(self) -> None:
        now = 100.0

        # Advances the deterministic clock past the stage deadline and raises interrupt_sig.
        async def _advance_and_interrupt(_delay: float) -> None:
            nonlocal now
            now = 200.0
            self.load_generator.interrupt_sig = True

        with (
            patch("inference_perf.loadgen.load_generator.time.perf_counter", side_effect=lambda: now),
            patch("inference_perf.loadgen.load_generator.sleep", side_effect=_advance_and_interrupt),
        ):
            await self._run(stop_at_deadline=True, duration=0.5)

        self.assertEqual(self.load_generator.stage_runtime_info[0].status.name, "INTERRUPTED")


# A client whose requests never finish; records which ones were cancelled.
class _HangingClient:
    def __init__(self) -> None:
        self.started: List[float] = []
        self.cancelled: List[float] = []
        self.first_started = asyncio.Event()

    async def process_request(
        self, data: InferenceAPIData, stage_id: int, scheduled_time: float, lora: Optional[str] = None
    ) -> None:
        self.started.append(scheduled_time)
        self.first_started.set()
        try:
            await asyncio.sleep(3600)
        except asyncio.CancelledError:
            self.cancelled.append(time.perf_counter())
            raise


# In-process run (num_workers=0) of one stage at 20 qps for 1 s against a server
# that never answers: with hard_stop the stage returns about 1 s after it began,
# with all ~20 sent requests cancelled at the planned end (none survives it).
@pytest.mark.asyncio
async def test_in_process_hard_stop_cancels_in_flight_requests_at_planned_end() -> None:
    load_generator = _make_load_generator(hard_stop=True, num_workers=0, rate=20, duration=1)
    client = _HangingClient()
    model_server = MagicMock(spec=ModelServerClient)
    model_server.process_request = client.process_request

    started = time.perf_counter()
    await load_generator.run(model_server)
    elapsed = time.perf_counter() - started

    assert 0.95 <= elapsed < 1.6
    assert 18 <= len(client.started) <= 21
    assert len(client.cancelled) == len(client.started)
    assert all(t - started < 1.3 for t in client.cancelled)
    assert load_generator.stage_runtime_info[0].status.name == "COMPLETED"


# mp_run forwards stop_at_deadline=self.hard_stop to run_stage for StandardLoadStage.
@pytest.mark.asyncio
@pytest.mark.parametrize("hard_stop", [True, False])
async def test_mp_run_passes_stop_at_deadline_from_hard_stop(hard_stop: bool) -> None:
    load_generator = _make_load_generator(hard_stop=hard_stop, num_workers=1, rate=1, duration=1)
    load_generator.stageInterval = 0
    seen_stop_at_deadline: List[bool] = []

    # Captures stop_at_deadline passed by mp_run without running a real worker stage.
    async def _fake_run_stage(*_args: object, **kwargs: object) -> None:
        seen_stop_at_deadline.append(bool(kwargs.get("stop_at_deadline")))

    # No-op worker replacement so mp_run spawns no child processes.
    class _StubWorker:
        def __init__(self, *_args: object, **_kwargs: object) -> None:
            self.id = 0
            self.exitcode: Optional[int] = None
            self.ready_event = mp.Event()
            self.ready_event.set()

        def start(self) -> None:
            pass

        def is_alive(self) -> bool:
            return False

        def join(self, timeout: Optional[float] = None) -> None:
            pass

    model_server = MagicMock(spec=ModelServerClient)
    with (
        patch("inference_perf.loadgen.load_generator.Worker", _StubWorker),
        patch.object(load_generator, "run_stage", side_effect=_fake_run_stage),
    ):
        await load_generator.mp_run(model_server)

    assert seen_stop_at_deadline == [hard_stop]


# With teardown_grace_seconds=0 and a saturated semaphore (max_concurrency=1),
# Worker.loop wakes within the 20 ms poll window (well under the 0.5 s default)
# when cancel_signal is set, cancelling the hung in-flight request promptly.
@pytest.mark.asyncio
async def test_worker_loop_wakes_within_20ms_when_saturated_and_zero_grace() -> None:
    request_queue: RequestQueue[RequestQueueData] = RequestQueue(1)
    stop_signal = mp.Event()
    cancel_signal = mp.Event()
    request_phase = mp.Event()
    force_stop_signal = mp.Event()
    finished = mp.Value("i", 0)
    skipped = mp.Value("i", 0)
    stage_done = mp.Value("i", 0)
    stage_seq = mp.Value("i", 0)
    slots = RequestSlots(1)
    datagen = MagicMock(spec=DataGenerator)

    client = _HangingClient()
    model_server = MagicMock(spec=ModelServerClient)
    model_server.process_request = client.process_request

    worker = Worker(
        0,
        model_server,
        request_queue.get_channel(0),
        datagen,
        1,
        stop_signal,
        cancel_signal,
        request_phase,
        finished,
        slots,
        skipped,
        None,
        42,
        force_stop_signal=force_stop_signal,
        stage_done_counter=stage_done,
        stage_boundary_seq=stage_seq,
        teardown_grace_seconds=0.0,
    )

    request_phase.set()
    now = time.perf_counter()
    request_queue.put(RequestQueueData(0, CompletionAPIData(prompt="a", max_tokens=1), now, None), 0)
    request_queue.put(RequestQueueData(0, CompletionAPIData(prompt="b", max_tokens=1), now, None), 0)

    loop_task = asyncio.create_task(worker.loop())
    deadline = time.perf_counter() + 5.0
    while slots.in_flight() < 1 and time.perf_counter() < deadline:
        await asyncio.sleep(0.01)
    assert slots.in_flight() == 1

    # Give the worker a moment to block on semaphore.acquire() for the 2nd item.
    await asyncio.sleep(0.03)
    t_cancel = time.perf_counter()
    wake_elapsed_box: List[float] = []

    # Drives the stage boundary and stop_signal from another thread, because
    # Worker.loop waits on mp.Event.wait() at the stage rendezvous.
    def _controller() -> None:
        with stage_seq.get_lock():
            stage_seq.value = 1
        request_phase.clear()
        cancel_signal.set()
        while stage_done.value < 1 and time.perf_counter() < t_cancel + 5.0:
            time.sleep(0.005)
        wake_elapsed_box.append(time.perf_counter() - t_cancel)
        stop_signal.set()
        request_phase.set()

    ctrl = threading.Thread(target=_controller, daemon=True)
    ctrl.start()
    try:
        await asyncio.wait_for(loop_task, timeout=5.0)
    finally:
        ctrl.join(timeout=5.0)

    wake_elapsed = wake_elapsed_box[0]
    assert stage_done.value == 1
    assert len(client.cancelled) == 1
    assert wake_elapsed < 0.25, f"saturated zero-grace worker took {wake_elapsed:.3f}s to wake (expected << 0.5s)"


# In-process hard_stop stage stopped early by an open circuit breaker during
# dispatch cancels in-flight requests immediately and records FAILED.
@pytest.mark.asyncio
async def test_in_process_hard_stop_early_stop_on_open_circuit_breaker() -> None:
    load_generator = _make_load_generator(hard_stop=True, num_workers=0, rate=10, duration=5)
    breaker = MagicMock()
    breaker.name = "trip"
    breaker.is_open.return_value = False
    load_generator.circuit_breakers = [breaker]

    client = _HangingClient()
    model_server = MagicMock(spec=ModelServerClient)

    # Trips the circuit breaker once two requests are in flight.
    async def _trip_after_two(
        data: InferenceAPIData, stage_id: int, scheduled_time: float, lora: Optional[str] = None
    ) -> None:
        if len(client.started) >= 1:
            breaker.is_open.return_value = True
        await client.process_request(data, stage_id, scheduled_time, lora)

    model_server.process_request = _trip_after_two

    started = time.perf_counter()
    await load_generator.run(model_server)
    elapsed = time.perf_counter() - started

    assert elapsed < 1.5
    assert len(client.cancelled) == len(client.started) >= 1
    assert load_generator.stage_runtime_info[0].status.name == "FAILED"


# In-process hard_stop non-expression stage where the last request is dispatched
# well before end_time still monitors circuit breakers during the remaining gap
# and exits promptly as FAILED when one trips.
@pytest.mark.asyncio
async def test_in_process_hard_stop_circuit_breaker_trips_in_post_dispatch_gap() -> None:
    # Yield a single request so dispatch finishes at ~0.1 s and the stage enters
    # the post-dispatch wait until end_time (4 s).
    load_generator = _make_load_generator(hard_stop=True, num_workers=0, rate=10, duration=4, max_items=1)
    breaker = MagicMock()
    breaker.name = "gap-trip"
    breaker.is_open.return_value = False
    load_generator.circuit_breakers = [breaker]

    client = _HangingClient()
    model_server = MagicMock(spec=ModelServerClient)
    model_server.process_request = client.process_request

    # Trips the breaker once the single request is in flight, well before the 4 s stage deadline.
    async def _trip_later() -> None:
        await asyncio.wait_for(client.first_started.wait(), timeout=2.0)
        breaker.is_open.return_value = True

    tripper = asyncio.create_task(_trip_later())
    started = time.perf_counter()
    try:
        await load_generator.run(model_server)
    finally:
        if not tripper.done():
            tripper.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await tripper
    elapsed = time.perf_counter() - started

    assert elapsed < 1.5, f"expected early exit on breaker trip, took {elapsed:.2f}s"
    assert len(client.cancelled) == len(client.started) == 1
    assert load_generator.stage_runtime_info[0].status.name == "FAILED"


# Worker._sleep_until_due caps its poll sleep at 20 ms when teardown_grace_seconds <= 0
# (load.hard_stop) and keeps the 50 ms open-loop poll when grace is positive.
@pytest.mark.asyncio
@pytest.mark.parametrize(("grace_seconds", "expected_poll"), [(0.0, 0.02), (10.0, 0.05)])
async def test_sleep_until_due_caps_poll_interval_when_zero_grace(grace_seconds: float, expected_poll: float) -> None:
    request_queue: RequestQueue[RequestQueueData] = RequestQueue(1)
    request_phase = mp.Event()
    request_phase.set()
    worker = Worker(
        0,
        MagicMock(spec=ModelServerClient),
        request_queue.get_channel(0),
        MagicMock(spec=DataGenerator),
        0,
        mp.Event(),
        mp.Event(),
        request_phase,
        mp.Value("i", 0),
        RequestSlots(1),
        mp.Value("i", 0),
        None,
        42,
        teardown_grace_seconds=grace_seconds,
    )
    slept: List[float] = []

    # Records the first sleep duration and ends the stage phase so _sleep_until_due exits.
    async def _capture_sleep(delay: float) -> None:
        slept.append(delay)
        request_phase.clear()

    with patch("inference_perf.loadgen.load_generator.sleep", side_effect=_capture_sleep):
        result = await worker._sleep_until_due(time.perf_counter() + 60.0)

    assert result is False
    assert slept == [expected_poll]


# In-process numeric-rate hard_stop stage (hold_window=False) whose two requests finish
# early at 30 ms and 200 ms exits promptly as COMPLETED instead of waiting out duration=5 s.
@pytest.mark.asyncio
async def test_in_process_hard_stop_exits_early_when_all_tasks_finish() -> None:
    load_generator = _make_load_generator(hard_stop=True, num_workers=0, rate=50, duration=5, max_items=2)
    delays = iter([0.03, 0.20])
    completed: List[float] = []

    # Completes each request after its scripted delay (30 ms, then 200 ms).
    async def _finish_early(data: InferenceAPIData, stage_id: int, scheduled_time: float, lora: Optional[str] = None) -> None:
        await asyncio.sleep(next(delays))
        completed.append(scheduled_time)

    model_server = MagicMock(spec=ModelServerClient)
    model_server.process_request = _finish_early

    started = time.perf_counter()
    await load_generator.run(model_server)
    elapsed = time.perf_counter() - started

    assert elapsed < 0.5, f"expected early exit after tasks finished, took {elapsed:.3f}s"
    assert len(completed) == 2
    assert load_generator.stage_runtime_info[0].status.name == "COMPLETED"


# In-process hard_stop stage interrupted during the post-dispatch wait cancels in-flight
# tasks promptly before end_time and records INTERRUPTED.
@pytest.mark.asyncio
async def test_in_process_hard_stop_interrupt_in_post_dispatch_gap() -> None:
    load_generator = _make_load_generator(hard_stop=True, num_workers=0, rate=10, duration=5, max_items=1)
    client = _HangingClient()
    model_server = MagicMock(spec=ModelServerClient)
    model_server.process_request = client.process_request

    # Raises interrupt_sig once the single request is in flight, well before the 5 s deadline.
    async def _interrupt_later() -> None:
        await asyncio.wait_for(client.first_started.wait(), timeout=2.0)
        load_generator.interrupt_sig = True

    interrupter = asyncio.create_task(_interrupt_later())
    started = time.perf_counter()
    try:
        await load_generator.run(model_server)
    finally:
        if not interrupter.done():
            interrupter.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await interrupter
    elapsed = time.perf_counter() - started

    assert elapsed < 1.0, f"expected early exit on interrupt, took {elapsed:.2f}s"
    assert len(client.cancelled) == len(client.started) == 1
    assert load_generator.stage_runtime_info[0].status.name == "INTERRUPTED"


# Minimal stateless lazy DataGenerator yielding one LazyLoadInferenceAPIData whose
# materialized request tracks on_request_finished() calls.
class _SingleLazyGenerator(DataGenerator, LazyLoadDataMixin):
    def __init__(self, materialized: CompletionAPIData) -> None:
        self._materialized = materialized

    def is_preferred_worker_requested(self) -> bool:
        return False

    def get_supported_apis(self) -> List[APIType]:
        return []

    def is_io_distribution_supported(self) -> bool:
        return False

    def is_shared_prefix_supported(self) -> bool:
        return False

    def get_data(self) -> Generator[InferenceAPIData, None, None]:
        yield LazyLoadInferenceAPIData(data_index=0)

    def load_lazy_data(self, data: LazyLoadInferenceAPIData) -> InferenceAPIData:
        return self._materialized


# When a request is scheduled at exact time_index == end_time under hard_stop=True,
# _run_in_process_stage breaks before stop_monitor.dispatched and tg.create_task,
# and finalizes any off-loop materialized request_data via on_request_finished().
@pytest.mark.asyncio
async def test_in_process_hard_stop_skips_dispatch_at_exact_end_time() -> None:
    materialized = CompletionAPIData(prompt="hello", max_tokens=5)
    datagen = _SingleLazyGenerator(materialized)
    load_config = LoadConfig(
        type=LoadType.CONSTANT,
        num_workers=0,
        stages=[StandardLoadStage(rate=1, duration=1)],
        base_seed=42,
        hard_stop=True,
    )
    with patch("inference_perf.loadgen.load_generator.get_circuit_breaker"):
        load_generator = LoadGenerator(datagen, load_config)

    # First perf_counter() is start_time=100.0 (so end_time=101.0); every later call
    # returns 101.0 (exact equality with end_time) to pin the >= boundary.
    clock_values = iter([100.0])

    # Returns 100.0 once for stage start, then exact end_time=101.0 thereafter.
    def _fake_clock() -> float:
        return next(clock_values, 101.0)

    # Yields one item scheduled at exact end_time (start_time + 1.0 = 101.0).
    fake_timer = MagicMock()
    fake_timer.start_timer.side_effect = lambda start: iter([start + 1.0])

    spy_monitor = MagicMock()
    spy_monitor.evaluate_and_record.return_value = False
    spy_monitor.met_at = None
    spy_monitor.met_by = None

    mock_tg = MagicMock()
    mock_tg.create_task = MagicMock()

    # Async context manager returning the mocked TaskGroup.
    class _MockTaskGroup:
        async def __aenter__(self) -> MagicMock:
            return mock_tg

        async def __aexit__(self, *_exc: object) -> None:
            return None

    finalized = False

    # Records that on_request_finished() ran on the materialized lazy payload.
    def _on_finished() -> None:
        nonlocal finalized
        finalized = True

    model_server = MagicMock(spec=ModelServerClient)
    with (
        patch("inference_perf.loadgen.load_generator.time.perf_counter", side_effect=_fake_clock),
        patch("inference_perf.loadgen.load_generator.TaskGroup", _MockTaskGroup),
        patch.object(load_generator, "get_timer", return_value=fake_timer),
        patch.object(load_generator, "_stop_monitor_for", return_value=spy_monitor),
        patch.object(CompletionAPIData, "on_request_finished", side_effect=_on_finished),
    ):
        await load_generator.run(model_server)

    spy_monitor.dispatched.assert_not_called()
    mock_tg.create_task.assert_not_called()
    assert finalized, "off-loop materialized request_data must be finalized on hard_stop break"


# Cancelling a newly created in-process task before its first event-loop step must
# emit zero RuntimeWarnings (guards the lazy _send_request task wrapper against
# reverting to eager client.process_request(...) coroutine creation).
@pytest.mark.asyncio
async def test_in_process_hard_stop_unstepped_cancel_emits_no_runtime_warning() -> None:
    load_generator = _make_load_generator(hard_stop=True, num_workers=0, rate=1, duration=1, max_items=1)
    client = _HangingClient()
    model_server = MagicMock(spec=ModelServerClient)
    model_server.process_request = client.process_request

    # Clock returns 100.0 for start_time (end_time=101.0), 100.5 for the dispatch-loop
    # cutoff check (so tg.create_task runs), then 101.0 for _wait_in_process_until (so it
    # returns without yielding and _cancel_in_flight cancels the unstepped task at once).
    clock_values = iter([100.0, 100.5])

    # Steps deterministic clock across start_time, dispatch cutoff, and end_time.
    def _fake_clock() -> float:
        return next(clock_values, 101.0)

    fake_timer = MagicMock()
    fake_timer.start_timer.side_effect = lambda start: iter([start + 0.5])

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        with (
            patch("inference_perf.loadgen.load_generator.time.perf_counter", side_effect=_fake_clock),
            patch("inference_perf.loadgen.load_generator._wait_until", new_callable=AsyncMock),
            patch.object(load_generator, "get_timer", return_value=fake_timer),
        ):
            await load_generator.run(model_server)
        await asyncio.sleep(0)
        gc.collect()

    runtime_warnings = [str(w.message) for w in caught if issubclass(w.category, RuntimeWarning)]
    assert runtime_warnings == [], f"unexpected RuntimeWarnings on unstepped cancel: {runtime_warnings}"
    assert client.started == [], "expected task to be cancelled before process_request stepped"
    assert load_generator.stage_runtime_info[0].status.name == "COMPLETED"


# _cancel_in_flight cancels pending tasks immediately and leaves completed tasks untouched.
@pytest.mark.asyncio
async def test_cancel_in_flight_cancels_only_pending_tasks() -> None:
    load_generator = _make_load_generator(hard_stop=True, num_workers=0)

    # Completes immediately.
    async def _quick() -> None:
        return None

    # Sleeps until cancelled.
    async def _hang() -> None:
        await asyncio.sleep(3600)

    t_done = asyncio.create_task(_quick())
    await t_done
    t_hang = asyncio.create_task(_hang())
    await asyncio.sleep(0)

    load_generator._cancel_in_flight({t_done, t_hang})
    assert t_done.done() and not t_done.cancelled()
    with pytest.raises(asyncio.CancelledError):
        await t_hang
