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
"""In-process tests for the real Worker.loop dispatch path.

The Worker is constructed directly with multiprocessing primitives and its
async loop() is awaited on the test's event loop. It is never .start()ed, so the
dispatch loop that produces every latency metric runs under coverage and
plain CI. Stage-boundary signals (request_phase plus the stage_done_counter /
stage_boundary_seq rendezvous) are driven from a controller thread in the
order _teardown_stage uses, and stop_signal is set last, as mp_run does after
its final stage.
"""

import asyncio
import inspect
import multiprocessing as mp
import threading
import time
import unittest
from typing import Any, Awaitable, Callable, Generator, List, Optional, Tuple, cast
from unittest.mock import AsyncMock, MagicMock, patch

from inference_perf.apis import CompletionAPIData, InferenceAPIData, LazyLoadInferenceAPIData
from inference_perf.apis.request_phase import notify_first_token
from inference_perf.client.modelserver import ModelServerClient
from inference_perf.config import APIType, LoadConfig, LoadType, StandardLoadStage
from inference_perf.datagen import DataGenerator, LazyLoadDataMixin
from inference_perf.loadgen import load_generator
from inference_perf.loadgen.load_generator import LoadGenerator, RequestQueueData, RequestSlots, Worker
from inference_perf.utils.request_queue import RequestQueue


# A real CompletionAPIData (prompt "hello", max_tokens 5). Queue items are pickled by the mp.Queue feeder thread,
# so a MagicMock would not survive the trip.
def _make_data() -> CompletionAPIData:
    return CompletionAPIData(prompt="hello", max_tokens=5)


# Measures event-loop responsiveness every `interval` seconds until `stop` is set,
# returning (tick_count, max_inter_tick_gap_seconds) to detect blocking stalls on the loop.
async def _measure_loop_gaps(stop: asyncio.Event, interval: float = 0.02) -> Tuple[int, float]:
    ticks = 0
    max_gap = 0.0
    prev = time.perf_counter()
    while not stop.is_set():
        await asyncio.sleep(interval)
        now = time.perf_counter()
        max_gap = max(max_gap, now - prev)
        prev = now
        ticks += 1
    return ticks, max_gap


class _ProbeClient:
    """Client double that records calls and observed in-flight concurrency."""

    def __init__(self, latency: float = 0.0) -> None:
        self.latency = latency
        self.active = 0
        self.max_active = 0
        self.calls: List[Tuple[InferenceAPIData, int, float, Optional[str]]] = []

    async def process_request(
        self, data: InferenceAPIData, stage_id: int, scheduled_time: float, lora_adapter: Optional[str] = None
    ) -> None:
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        self.calls.append((data, stage_id, scheduled_time, lora_adapter))
        try:
            if self.latency:
                await asyncio.sleep(self.latency)
        finally:
            self.active -= 1


class _TimingProbeClient(_ProbeClient):
    """_ProbeClient that also records when each request reached the client."""

    def __init__(self) -> None:
        super().__init__()
        self.sent: List[float] = []

    async def process_request(
        self, data: InferenceAPIData, stage_id: int, scheduled_time: float, lora_adapter: Optional[str] = None
    ) -> None:
        self.sent.append(time.perf_counter())
        await super().process_request(data, stage_id, scheduled_time, lora_adapter)


class _SlowLazyGenerator(LazyLoadDataMixin):
    """Lazy-load generator whose payloads take build_seconds of blocking work."""

    def __init__(self, build_seconds: float) -> None:
        self.build_seconds = build_seconds

    def is_preferred_worker_requested(self) -> bool:
        return False

    def load_lazy_data(self, data: LazyLoadInferenceAPIData) -> InferenceAPIData:
        time.sleep(self.build_seconds)
        return _make_data()


class _InProcessSlowLazyGenerator(DataGenerator, LazyLoadDataMixin):
    """DataGenerator + LazyLoadDataMixin yielding two items: fast eager then slow lazy."""

    def __init__(self, build_seconds: float) -> None:
        self.build_seconds = build_seconds

    def is_preferred_worker_requested(self) -> bool:
        return False

    def get_supported_apis(self) -> List[APIType]:
        return []

    def is_io_distribution_supported(self) -> bool:
        return False

    def is_shared_prefix_supported(self) -> bool:
        return False

    def get_data(self) -> Generator[InferenceAPIData, None, None]:
        yield _make_data()
        yield LazyLoadInferenceAPIData(data_index=0)

    def load_lazy_data(self, data: LazyLoadInferenceAPIData) -> InferenceAPIData:
        time.sleep(self.build_seconds)
        return _make_data()


class _StreamingClient:
    """Client double whose requests wait for first_token, report it twice, then wait for finish."""

    def __init__(self) -> None:
        self.first_token = asyncio.Event()
        self.finish = asyncio.Event()

    async def process_request(
        self, data: InferenceAPIData, stage_id: int, scheduled_time: float, lora_adapter: Optional[str] = None
    ) -> None:
        await self.first_token.wait()
        notify_first_token()
        notify_first_token()
        await self.finish.wait()


class _RaisingClient:
    """Client double whose requests raise RuntimeError, after reporting their first token when streamed is True."""

    # streamed=True reports a first token before raising, streamed=False raises before any.
    def __init__(self, streamed: bool) -> None:
        self.streamed = streamed

    # Raises RuntimeError("stream dropped") for every request, after notify_first_token() when streamed is True.
    async def process_request(
        self, data: InferenceAPIData, stage_id: int, scheduled_time: float, lora_adapter: Optional[str] = None
    ) -> None:
        if self.streamed:
            notify_first_token()
        raise RuntimeError("stream dropped")


class TestWorkerLoop(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.request_queue: RequestQueue[RequestQueueData] = RequestQueue(1)
        self.channel = self.request_queue.get_channel(0)
        self.stop_signal = mp.Event()
        self.cancel_signal = mp.Event()
        self.request_phase = mp.Event()
        # Lets a stage end cancel in-flight work now instead of after the worker's 120 s teardown grace.
        self.force_stop_signal = mp.Event()
        self.finished_counter = mp.Value("i", 0)
        self.request_slots = RequestSlots(1)
        self.skipped_counter = mp.Value("i", 0)
        self.datagen = MagicMock(spec=DataGenerator)
        # The stage rendezvous is a published sequence number, not a Barrier:
        # the main side publishes stage_boundary_seq and each worker copies it
        # into its own stage_done_counter once it reaches the boundary.
        self.stage_done_counter = mp.Value("i", 0)
        self.stage_boundary_seq = mp.Value("i", 0)
        self.controller: Optional[threading.Thread] = None

    def tearDown(self) -> None:
        if self.controller is not None:
            self.controller.join(timeout=15)

    # Worker 0 on this test's queue channel and signals, base_seed 42, max_concurrency 4 unless given.
    # Passing shared_max_concurrency models the CONCURRENT load type, where main can resize it mid-stage.
    def _make_worker(
        self,
        client: Any,
        max_concurrency: int = 4,
        shared_max_concurrency: Optional[Any] = None,
    ) -> Worker:
        return Worker(
            0,
            cast(ModelServerClient, client),
            self.channel,
            self.datagen,
            max_concurrency,
            self.stop_signal,
            self.cancel_signal,
            self.request_phase,
            self.finished_counter,
            self.request_slots,
            self.skipped_counter,
            shared_max_concurrency,
            base_seed=42,
            force_stop_signal=self.force_stop_signal,
            stage_done_counter=self.stage_done_counter,
            stage_boundary_seq=self.stage_boundary_seq,
        )

    # Queues n requests on channel 0, scheduled at time 0.0, so they dispatch at once.
    # _put(3, stage_id=7) adds three stage-7 items. stage_id defaults to 3.
    def _put(self, n: int, stage_id: int = 3, lora_adapter: Optional[str] = None) -> None:
        for _ in range(n):
            self.request_queue.put(RequestQueueData(stage_id, _make_data(), 0.0, lora_adapter), 0)

    # Polls predicate every 10 ms while yielding to the worker. Fails the test if it is still false after
    # timeout seconds (10 by default).
    async def _wait_until(self, predicate: Any, timeout: float = 10.0) -> None:
        deadline = time.perf_counter() + timeout
        while time.perf_counter() < deadline:
            if predicate():
                return
            await asyncio.sleep(0.01)
        self.fail("condition not met within timeout")

    # Ends one stage in _teardown_stage's order and fails unless the worker acks it. The first call publishes
    # stage_boundary_seq=1 and expects stage_done_counter=1. With a task it then sets stop_signal last, as mp_run
    # does, and waits for loop() to return. Without one the worker must carry on into the next stage within 15 s.
    async def _end_stage(self, task: "Optional[asyncio.Task[None]]" = None, cancel: bool = False) -> None:
        acked = threading.Event()

        def _run() -> None:
            try:
                # Publish before signalling so a worker that reaches the
                # boundary can only read the current sequence.
                with self.stage_boundary_seq.get_lock():
                    self.stage_boundary_seq.value += 1
                    expected = self.stage_boundary_seq.value
                if cancel:
                    self.cancel_signal.set()
                    # Stands in for an expired teardown grace, so in-flight work
                    # is cancelled now instead of after teardown_grace_seconds.
                    self.force_stop_signal.set()
                self.request_phase.clear()
                deadline = time.perf_counter() + 10
                while time.perf_counter() < deadline:
                    if self.stage_done_counter.value >= expected:
                        acked.set()
                        break
                    time.sleep(0.01)
            finally:
                # Release the worker even without an ack, so the test fails on
                # its assertions instead of hanging.
                self.force_stop_signal.clear()
                self.cancel_signal.clear()
                self.request_phase.set()
                # Stopping any earlier lets the worker leave before it acks.
                if task is not None:
                    self.stop_signal.set()

        # A thread, not a coroutine: once the worker parks in its boundary
        # wait it blocks the shared event loop in mp.Event.wait().
        self.controller = threading.Thread(target=_run, daemon=True)
        # With no stop to follow, a worker that never leaves the boundary wait
        # would hold the event loop for good. Stopping it lets the test fail.
        watchdog = threading.Timer(15, self.stop_signal.set) if task is None else None
        self.controller.start()
        if watchdog is not None:
            watchdog.daemon = True
            watchdog.start()
        if task is not None:
            await asyncio.wait_for(task, timeout=15)
        await asyncio.to_thread(self.controller.join, 15)
        if watchdog is not None:
            watchdog.cancel()
            self.assertFalse(self.stop_signal.is_set(), "worker never left the boundary wait for the next stage")
        self.assertTrue(acked.is_set(), "worker never acknowledged the stage boundary")
        self.assertEqual(self.stage_done_counter.value, self.stage_boundary_seq.value)

    # 3 stage-7 requests on adapter-a. Expects 3 client calls carrying stage 7, scheduled time 0.0 and adapter-a,
    # with finished=3 and active=0 after the stage end.
    async def test_processes_requests_and_updates_counters(self) -> None:
        client = _ProbeClient()
        worker = self._make_worker(client)
        self.request_phase.set()
        self._put(3, stage_id=7, lora_adapter="adapter-a")

        task = asyncio.get_event_loop().create_task(worker.loop())
        await self._wait_until(lambda: self.finished_counter.value == 3)
        await self._end_stage(task)

        self.assertEqual(len(client.calls), 3)
        for data, stage_id, scheduled_time, lora_adapter in client.calls:
            self.assertIsInstance(data, CompletionAPIData)
            self.assertEqual(stage_id, 7)
            self.assertEqual(scheduled_time, 0.0)
            self.assertEqual(lora_adapter, "adapter-a")
        self.assertEqual(self.finished_counter.value, 3)
        self.assertEqual(self.request_slots.in_flight(), 0)

    # A lazy item the datagen cannot materialize (it is not a LazyLoadDataMixin), then 1 normal request.
    # Expects 1 client call and finished=2: the failed item still counts and the loop keeps serving.
    async def test_lazy_load_failure_is_counted_and_loop_continues(self) -> None:
        client = _ProbeClient()
        worker = self._make_worker(client)
        self.request_phase.set()
        self.request_queue.put(RequestQueueData(0, LazyLoadInferenceAPIData(data_index=0), 0.0, None), 0)
        self._put(1)

        task = asyncio.get_event_loop().create_task(worker.loop())
        await self._wait_until(lambda: self.finished_counter.value == 2)
        await self._end_stage(task)

        self.assertEqual(len(client.calls), 1, "only the materializable request reaches the client")
        self.assertEqual(self.finished_counter.value, 2, "the failed request still counts as finished")
        self.assertEqual(self.request_slots.in_flight(), 0)

    # 6 requests at 50 ms each with max_concurrency=2. Expects all 6 served and never more than 2 in flight.
    async def test_semaphore_bounds_in_flight_concurrency(self) -> None:
        client = _ProbeClient(latency=0.05)
        worker = self._make_worker(client, max_concurrency=2)
        self.request_phase.set()
        self._put(6)

        task = asyncio.get_event_loop().create_task(worker.loop())
        await self._wait_until(lambda: self.finished_counter.value == 6)
        await self._end_stage(task)

        self.assertEqual(len(client.calls), 6)
        self.assertLessEqual(client.max_active, 2)

    # The same 6 requests (all due now, 0.3 s each) with max_concurrency=0
    # (unlimited / open-loop): no permit is taken, so all 6 are in flight at once.
    async def test_unbounded_concurrency_ignores_the_permit(self) -> None:
        client = _ProbeClient(latency=0.3)
        worker = self._make_worker(client, max_concurrency=0)
        self.request_phase.set()
        self._put(6)

        task = asyncio.get_event_loop().create_task(worker.loop())
        await self._wait_until(lambda: self.finished_counter.value == 6)
        await self._end_stage(task)

        self.assertEqual(len(client.calls), 6)
        self.assertEqual(client.max_active, 6)

    # Unbounded mode (max_concurrency=0) with per-worker channels: requests due
    # 0.2 s, 0.5 s, and 0.8 s from now. The worker materializes one request at a
    # time, sleeps until its due time, and dispatches on schedule (verified via
    # actual send timestamps on _TimingProbeClient, not scheduled_time).
    async def test_unbounded_dispatches_on_schedule_with_bounded_prefetch(self) -> None:
        client = _TimingProbeClient()
        worker = self._make_worker(client, max_concurrency=0)
        self.request_phase.set()
        now = time.perf_counter()
        dues = (now + 0.2, now + 0.5, now + 0.8)
        for due in dues:
            self.request_queue.put(RequestQueueData(0, _make_data(), due, None), 0)

        task = asyncio.get_event_loop().create_task(worker.loop())
        await asyncio.sleep(0.1)
        self.assertFalse(self.channel.empty(), "later requests should stay queued until earlier ones are due")
        await self._wait_until(lambda: self.finished_counter.value == 3)
        await self._end_stage(task)

        self.assertEqual(len(client.sent), 3)
        for sent_at, due in zip(client.sent, dues, strict=True):
            self.assertGreaterEqual(sent_at, due - 0.01)
            self.assertLess(sent_at - due, 0.1, f"request dispatched {(sent_at - due) * 1000:.0f} ms late")

    # Exercise all three early-exit guards in _sleep_until_due independently:
    # clearing request_phase, setting cancel_signal, and setting stop_signal
    # must each wake a worker parked on a far-future request promptly.
    async def test_sleep_until_due_early_exit_guards(self) -> None:
        for guard in ("request_phase", "cancel_signal", "stop_signal"):
            with self.subTest(guard=guard):
                self.request_phase.set()
                self.cancel_signal.clear()
                self.stop_signal.clear()
                worker = self._make_worker(_ProbeClient(), max_concurrency=0)
                far_future = time.perf_counter() + 60.0
                sleep_task = asyncio.get_event_loop().create_task(worker._sleep_until_due(far_future))
                await asyncio.sleep(0.02)
                self.assertFalse(sleep_task.done())
                if guard == "request_phase":
                    self.request_phase.clear()
                elif guard == "cancel_signal":
                    self.cancel_signal.set()
                else:
                    self.stop_signal.set()
                result = await asyncio.wait_for(sleep_task, timeout=1.0)
                self.assertFalse(result, f"_sleep_until_due should return False when {guard} triggers")

    # Lazy request payload building runs off the event loop on datagen_executor,
    # so building a slow lazy request (0.4 s) neither stalls the event loop (max inter-tick
    # gap stays < 0.2 s) nor delays an already-scheduled task in either unbounded (0) or bounded (4) mode.
    async def test_unbounded_builds_lazy_requests_off_the_event_loop(self) -> None:
        for max_concurrency in (0, 4):
            with self.subTest(max_concurrency=max_concurrency):
                self.setUp()
                client = _TimingProbeClient()
                slow = _SlowLazyGenerator(build_seconds=0.4)
                self.datagen = MagicMock(spec=_SlowLazyGenerator, wraps=slow)
                worker = self._make_worker(client, max_concurrency=max_concurrency)
                self.request_phase.set()
                now = time.perf_counter()
                t_a = now + (0.05 if max_concurrency == 0 else 0.3)
                t_b = now + (0.15 if max_concurrency == 0 else 0.5)
                self.request_queue.put(RequestQueueData(0, _make_data(), t_a, None), 0)
                self.request_queue.put(RequestQueueData(0, LazyLoadInferenceAPIData(data_index=0), t_b, None), 0)

                stop_ticker = asyncio.Event()
                ticker_task = asyncio.get_event_loop().create_task(_measure_loop_gaps(stop_ticker))
                try:
                    task = asyncio.get_event_loop().create_task(worker.loop())
                    await self._wait_until(lambda: self.finished_counter.value == 2)
                    await self._end_stage(task)
                finally:
                    stop_ticker.set()
                    ticks, max_gap = await ticker_task

                self.assertEqual(len(client.calls), 2)
                self.assertGreaterEqual(ticks, 5)
                self.assertLess(
                    max_gap,
                    0.2,
                    f"event loop stalled for {max_gap * 1000:.0f} ms during 400 ms lazy build "
                    f"(max_concurrency={max_concurrency})",
                )
                first_delay = client.sent[0] - client.calls[0][2]
                self.assertLess(first_delay, 0.08, f"request A was sent {first_delay * 1000:.0f} ms late")

    # CONCURRENT load with max_concurrency=0 (saved config.yaml) and a non-None
    # shared_max_concurrency must stay bounded by shared_max_concurrency, not open-loop.
    async def test_concurrent_load_with_zero_max_concurrency_stays_bounded(self) -> None:
        shared = mp.Value("i", 1)
        client = _ProbeClient(latency=0.05)
        worker = self._make_worker(client, max_concurrency=0, shared_max_concurrency=shared)
        self.request_phase.set()
        self._put(4)

        task = asyncio.get_event_loop().create_task(worker.loop())
        await self._wait_until(lambda: self.finished_counter.value == 4)
        await self._end_stage(task)

        self.assertEqual(len(client.calls), 4)
        self.assertEqual(client.max_active, 1)

    # Unbounded Worker.loop() waiting in _sleep_until_due on a far-future request
    # finalizes the request and increments skipped/finished counters when the stage
    # ends via request_phase.clear() or cancel_signal.set().
    async def test_unbounded_far_future_request_aborted_on_stage_end_finalizes_and_counts(self) -> None:
        for trigger in ("request_phase", "cancel_signal"):
            with self.subTest(trigger=trigger):
                self.setUp()
                client = _ProbeClient()
                worker = self._make_worker(client, max_concurrency=0)
                self.request_phase.set()
                data = _make_data()
                finalized = False

                # Tracks that on_request_finished() runs when _sleep_until_due aborts.
                def _on_finished() -> None:
                    nonlocal finalized
                    finalized = True

                self.request_queue.put(RequestQueueData(0, data, time.perf_counter() + 60.0, None), 0)

                entered = asyncio.Event()
                real_sleep_until_due = worker._sleep_until_due

                # Signals once the worker is parked inside _sleep_until_due.
                async def _spy_sleep(
                    when: float,
                    _entered: asyncio.Event = entered,
                    _real: Callable[[float], Awaitable[bool]] = real_sleep_until_due,
                ) -> bool:
                    _entered.set()
                    return await _real(when)

                with (
                    patch.object(worker, "_sleep_until_due", side_effect=_spy_sleep),
                    patch.object(CompletionAPIData, "on_request_finished", side_effect=_on_finished),
                ):
                    task = asyncio.get_event_loop().create_task(worker.loop())
                    await asyncio.wait_for(entered.wait(), timeout=5.0)
                    await self._end_stage(task, cancel=(trigger == "cancel_signal"))

                self.assertTrue(finalized, f"on_request_finished not called on {trigger}")
                self.assertEqual(client.calls, [])
                self.assertEqual(self.skipped_counter.value, 1)
                self.assertEqual(self.finished_counter.value, 1)

    # In-process mode (num_workers=0) offloads slow stateless LazyLoadDataMixin
    # payload building (0.3 s) off the event loop so the max inter-tick gap stays < 0.18 s.
    async def test_in_process_stage_offloads_slow_lazy_datagen_off_event_loop(self) -> None:
        datagen = _InProcessSlowLazyGenerator(build_seconds=0.3)
        load_config = LoadConfig(
            type=LoadType.CONSTANT,
            num_workers=0,
            worker_max_concurrency=0,
            stages=[StandardLoadStage(rate=2, duration=1)],
            base_seed=42,
        )
        with patch("inference_perf.loadgen.load_generator.get_circuit_breaker"):
            lg = LoadGenerator(datagen, load_config)

        probe = _TimingProbeClient()
        client = MagicMock(spec=ModelServerClient)
        client.process_request = AsyncMock(side_effect=probe.process_request)
        stop_ticker = asyncio.Event()
        ticker_task = asyncio.get_event_loop().create_task(_measure_loop_gaps(stop_ticker))
        try:
            await lg.run(client)
        finally:
            stop_ticker.set()
            ticks, max_gap = await ticker_task

        self.assertEqual(len(probe.calls), 2)
        self.assertGreaterEqual(ticks, 5)
        self.assertLess(
            max_gap,
            0.18,
            f"event loop stalled for {max_gap * 1000:.0f} ms during 300 ms in-process lazy build",
        )

    # 2 requests that wait, receive a first token and then finish. Expects streaming 0 while both wait,
    # 2 once each has a first token (reported twice, counted once), and 0 again once they finish.
    async def test_streaming_counter_follows_the_first_token(self) -> None:
        client = _StreamingClient()
        worker = self._make_worker(client)
        self.request_phase.set()
        self._put(2)

        task = asyncio.get_event_loop().create_task(worker.loop())
        await self._wait_until(lambda: self.request_slots.in_flight() == 2)
        self.assertEqual(self.request_slots.streaming(), 0)
        client.first_token.set()
        await self._wait_until(lambda: self.request_slots.streaming() == 2)
        self.assertEqual(self.request_slots.in_flight(), 2)
        client.finish.set()
        await self._wait_until(lambda: self.finished_counter.value == 2)
        await self._end_stage(task)

        self.assertEqual((self.request_slots.in_flight(), self.request_slots.streaming()), (0, 0))

    # 2 requests cancelled at a stage end while streaming. Expects the streaming counter back at 0.
    async def test_cancelled_streaming_requests_leave_the_streaming_counter(self) -> None:
        client = _StreamingClient()
        client.first_token.set()
        worker = self._make_worker(client)
        self.request_phase.set()
        self._put(2)

        task = asyncio.get_event_loop().create_task(worker.loop())
        await self._wait_until(lambda: self.request_slots.streaming() == 2)
        await self._end_stage(task, cancel=True)

        self.assertEqual((self.request_slots.in_flight(), self.request_slots.streaming()), (0, 0))

    # 2 requests that would each run 30 s, then a stage end with cancel and force set.
    # Expects both cancelled right away (active=0, finished=2) and the boundary acked.
    async def test_cancel_signal_cancels_in_flight_requests(self) -> None:
        client = _ProbeClient(latency=30.0)
        worker = self._make_worker(client)
        self.request_phase.set()
        self._put(2)

        task = asyncio.get_event_loop().create_task(worker.loop())
        await self._wait_until(lambda: self.request_slots.in_flight() == 2)

        await self._end_stage(task, cancel=True)

        self.assertEqual(self.request_slots.in_flight(), 0, "cancelled requests are no longer in flight")
        self.assertEqual(self.finished_counter.value, 2, "cancelled requests still count as finished")

    # 3 requests that finish without ever reporting a first token.
    # Expects the raw streaming count at 0, not -3, and in flight at 0.
    async def test_requests_without_a_first_token_leave_the_streaming_slot_at_zero(self) -> None:
        worker = self._make_worker(_ProbeClient())
        self.request_phase.set()
        self._put(3)

        task = asyncio.get_event_loop().create_task(worker.loop())
        await self._wait_until(lambda: self.finished_counter.value == 3)
        await self._end_stage(task)

        self.assertEqual((self.request_slots.in_flight(), self.request_slots.streaming()), (0, 0))

    # 2 requests whose client raises before any first token.
    # Expects both to finish and both raw counts back at 0.
    async def test_requests_that_raise_before_their_first_token_leave_both_slots_at_zero(self) -> None:
        worker = self._make_worker(_RaisingClient(streamed=False))
        self.request_phase.set()
        self._put(2)

        task = asyncio.get_event_loop().create_task(worker.loop())
        await self._wait_until(lambda: self.finished_counter.value == 2)
        await self._end_stage(task)

        self.assertEqual((self.request_slots.in_flight(), self.request_slots.streaming()), (0, 0))

    # 2 requests whose client raises after reporting a first token.
    # Expects both to finish and both raw counts back at 0.
    async def test_requests_that_raise_after_their_first_token_leave_both_slots_at_zero(self) -> None:
        worker = self._make_worker(_RaisingClient(streamed=True))
        self.request_phase.set()
        self._put(2)

        task = asyncio.get_event_loop().create_task(worker.loop())
        await self._wait_until(lambda: self.finished_counter.value == 2)
        await self._end_stage(task)

        self.assertEqual((self.request_slots.in_flight(), self.request_slots.streaming()), (0, 0))

    # Worker 0 shares slots with worker 1: worker 0 holds 2 requests and worker 1 holds 3.
    # Expects worker 0's crash report and its log line to give 5, the run-wide sum.
    def test_crash_report_counts_the_requests_of_every_worker(self) -> None:
        self.request_slots = RequestSlots(2)
        worker = self._make_worker(_ProbeClient())
        worker.crash_queue = mp.SimpleQueue()
        self.request_slots.add_in_flight(0, 2)
        self.request_slots.add_in_flight(1, 3)

        with self.assertLogs("inference_perf.loadgen.load_generator", level="ERROR") as logs:
            worker._report_crash(RuntimeError("boom"))

        self.assertEqual(worker.crash_queue.get().in_flight, 5)
        self.assertIn("with 5 request(s) in flight run-wide", logs.output[0])

    # The slots raise OSError when read, as a torn-down shared memory segment would.
    # Expects the crash report to carry in_flight -1 instead of failing to report.
    def test_crash_report_records_minus_one_when_the_slots_cannot_be_read(self) -> None:
        worker = self._make_worker(_ProbeClient())
        worker.crash_queue = mp.SimpleQueue()

        with patch.object(worker.request_slots, "in_flight", side_effect=OSError("segment gone")):
            with self.assertLogs("inference_perf.loadgen.load_generator", level="ERROR"):
                worker._report_crash(RuntimeError("boom"))

        self.assertEqual(worker.crash_queue.get().in_flight, -1)

    # CONCURRENT load, shared concurrency 0, 2 queued requests. Expects no calls after 0.3 s,
    # then both served once the shared value is raised to 2.
    async def test_zero_shared_concurrency_skips_until_raised(self) -> None:
        shared = mp.Value("i", 0)
        client = _ProbeClient()
        worker = self._make_worker(client, max_concurrency=4, shared_max_concurrency=shared)
        self.request_phase.set()
        self._put(2)

        task = asyncio.get_event_loop().create_task(worker.loop())
        await asyncio.sleep(0.3)
        self.assertEqual(len(client.calls), 0, "worker with 0 concurrency must not consume requests")
        self.assertEqual(self.finished_counter.value, 0)

        with shared.get_lock():
            shared.value = 2
        await self._wait_until(lambda: self.finished_counter.value == 2)
        await self._end_stage(task)
        self.assertEqual(len(client.calls), 2)

    # max_concurrency=4 but shared concurrency 1, 4 requests at 50 ms each.
    # Expects all 4 served one at a time (max_active=1), so the old semaphore was drained and replaced.
    async def test_shared_concurrency_update_rebinds_semaphore(self) -> None:
        shared = mp.Value("i", 1)
        client = _ProbeClient(latency=0.05)
        worker = self._make_worker(client, max_concurrency=4, shared_max_concurrency=shared)
        self.request_phase.set()
        self._put(4)

        task = asyncio.get_event_loop().create_task(worker.loop())
        await self._wait_until(lambda: self.finished_counter.value == 4)
        await self._end_stage(task)

        self.assertEqual(len(client.calls), 4)
        self.assertEqual(client.max_active, 1)

    # One stage of 2 requests, then one stage end. Expects stage_boundary_seq=1 and stage_done_counter=1:
    # the worker acks the published boundary once and never runs ahead of it.
    async def test_stage_rendezvous_acknowledges_published_boundary(self) -> None:
        client = _ProbeClient()
        worker = self._make_worker(client)
        self.request_phase.set()
        self._put(2)

        task = asyncio.get_event_loop().create_task(worker.loop())
        await self._wait_until(lambda: self.finished_counter.value == 2)
        await self._end_stage(task)

        self.assertEqual(len(client.calls), 2)
        self.assertEqual(self.stage_boundary_seq.value, 1, "main side must publish exactly one boundary")
        self.assertEqual(
            self.stage_done_counter.value,
            self.stage_boundary_seq.value,
            "worker must acknowledge the published boundary, never run ahead of it",
        )

    # Stage 0 serves 2 requests and ends with seq 1 acked. The same loop then serves 2 stage-1 requests.
    # Expects calls tagged [0, 0, 1, 1] and stage_done_counter=2 after the second stage end.
    async def test_worker_resumes_after_stage_boundary(self) -> None:
        client = _ProbeClient()
        worker = self._make_worker(client)
        self.request_phase.set()
        self._put(2, stage_id=0)

        task = asyncio.get_event_loop().create_task(worker.loop())
        await self._wait_until(lambda: self.finished_counter.value == 2)
        await self._end_stage()
        self.assertEqual(self.stage_done_counter.value, 1)

        self._put(2, stage_id=1)
        await self._wait_until(lambda: self.finished_counter.value == 4)
        await self._end_stage(task)

        self.assertEqual([stage_id for _, stage_id, _, _ in client.calls], [0, 0, 1, 1])
        self.assertEqual(self.stage_done_counter.value, 2)

    # One request scheduled at 100.0 on a fake clock that reads 99.9 when the worker starts.
    # The first schedule wait wakes 5 ms before its timeout, the second one on time, as uvloop timers can.
    # Expects two schedule waits and the client called at 100.0 or later, never before it.
    async def test_early_timer_wake_does_not_dispatch_before_scheduled_time(self) -> None:
        real_wait_for = asyncio.wait_for
        clock = [99.9]
        waits: List[float] = []
        called_at: List[float] = []
        fake_time = MagicMock(wraps=time)
        fake_time.perf_counter.side_effect = lambda: clock[0]

        # Fakes only the schedule wait on the draining event: it advances the fake clock and times out.
        # Every other wait_for in the worker runs for real.
        async def early_wait_for(awaitable: Awaitable[object], timeout: float) -> object:
            if not inspect.iscoroutine(awaitable) or awaitable.__qualname__ != "Event.wait":
                return await real_wait_for(awaitable, timeout=timeout)
            awaitable.close()
            clock[0] += timeout - 0.005 if not waits else timeout
            waits.append(timeout)
            raise asyncio.TimeoutError

        # Records the fake clock when the request reaches the client.
        class _ClockClient(_ProbeClient):
            # Appends the fake clock to called_at, then handles the request like _ProbeClient.
            async def process_request(
                self, data: InferenceAPIData, stage_id: int, scheduled_time: float, lora_adapter: Optional[str] = None
            ) -> None:
                called_at.append(clock[0])
                await super().process_request(data, stage_id, scheduled_time, lora_adapter)

        client = _ClockClient()
        worker = self._make_worker(client)
        self.request_phase.set()
        self.request_queue.put(RequestQueueData(3, _make_data(), 100.0, None), 0)

        with (
            patch("inference_perf.loadgen.load_generator.time", fake_time),
            patch("inference_perf.loadgen.load_generator.wait_for", early_wait_for),
        ):
            task = asyncio.get_event_loop().create_task(worker.loop())
            await self._wait_until(lambda: self.finished_counter.value == 1)
            await self._end_stage(task)

        self.assertEqual(len(called_at), 1)
        self.assertGreaterEqual(called_at[0], 100.0, "request reached the client before its scheduled time")
        self.assertEqual(len(waits), 2)

    # One request scheduled at 5.0, with the schedule wait reporting that the stage started draining.
    # Expects the wait to get the scheduled time and the worker's draining event, and the request to be
    # skipped without reaching the client.
    async def test_schedule_wait_cancelled_by_draining_drops_request(self) -> None:
        client = _ProbeClient()
        worker = self._make_worker(client)
        self.request_phase.set()
        self.request_queue.put(RequestQueueData(3, _make_data(), 5.0, None), 0)

        wait_until = AsyncMock(return_value=False)
        with patch("inference_perf.loadgen.load_generator._wait_until", wait_until):
            task = asyncio.get_event_loop().create_task(worker.loop())
            await self._wait_until(lambda: self.finished_counter.value == 1)
            await self._end_stage(task)

        wait_until.assert_awaited_once()
        assert wait_until.await_args is not None
        deadline, cancel_event = wait_until.await_args.args
        self.assertEqual(deadline, 5.0)
        self.assertIsInstance(cancel_event, asyncio.Event)
        self.assertEqual(client.calls, [])
        self.assertEqual(self.skipped_counter.value, 1)

    # One request scheduled an hour ahead, then the stage ends while the worker waits for it.
    # Expects the stage-end draining to wake that wait at once: the request is skipped without reaching the client,
    # and nothing waits out the hour or the 120 s teardown grace.
    async def test_stage_end_wakes_schedule_wait_and_drops_request(self) -> None:
        client = _ProbeClient()
        worker = self._make_worker(client)
        self.request_phase.set()
        self.request_queue.put(RequestQueueData(3, _make_data(), time.perf_counter() + 3600, None), 0)

        real_wait_until = load_generator._wait_until
        entered = asyncio.Event()

        # Signals once the worker is inside the real schedule wait.
        async def entered_wait_until(deadline: float, cancel_event: Optional[asyncio.Event] = None) -> bool:
            entered.set()
            return await real_wait_until(deadline, cancel_event)

        with patch("inference_perf.loadgen.load_generator._wait_until", entered_wait_until):
            task = asyncio.get_event_loop().create_task(worker.loop())
            await asyncio.wait_for(entered.wait(), timeout=10)
            await self._end_stage(task)

        self.assertEqual(client.calls, [])
        self.assertEqual(self.skipped_counter.value, 1)
        self.assertEqual(self.finished_counter.value, 1)

    # stop_signal and request_phase both set before loop() starts, nothing queued.
    # Expects loop() to return at once without calling the client.
    async def test_stop_signal_exits_loop_without_work(self) -> None:
        client = AsyncMock(spec=ModelServerClient)
        worker = self._make_worker(client)
        self.stop_signal.set()
        self.request_phase.set()
        await asyncio.wait_for(worker.loop(), timeout=15)
        client.process_request.assert_not_awaited()


if __name__ == "__main__":
    unittest.main()
