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

"""Regression tests for bounded stage teardown.

A stage that times out with work still in flight must never hang the run:
in-flight requests get the configured grace to finish, whatever remains is
cancelled, and a worker whose event loop is wedged (never observes the
cancellation) is terminated and respawned so later stages still run.

Timing assertions are two-sided on purpose. The lower bound pins that the
grace was actually waited for; the upper bound pins that teardown returned as
soon as the work was done instead of exhausting the grace, force, or reap
windows. Deterministic components per stage (with the default constants and
the per-test grace G): ~2s of stage run (1s scheduling offset + 1s stage
timeout), then G of wind-down when tasks are still pending, then sub-second
cancellation/rendezvous overhead.
"""

import asyncio
import os
import signal
import sys
import time
from contextlib import suppress
from multiprocessing.synchronize import Event as SyncEvent
from typing import Any, Awaitable, Callable, Concatenate, Generator, List, Optional, ParamSpec, Tuple

import pytest

import inference_perf.loadgen.load_generator as lg_module
from inference_perf.apis.base import InferenceAPIData
from inference_perf.apis.chat import ChatCompletionAPIData, ChatMessage
from inference_perf.client.modelserver.base import ModelServerClient
from inference_perf.client.modelserver.metrics import BaseMetrics
from inference_perf.client.server_metrics.base import StageRuntimeInfo
from inference_perf.config import (
    APIConfig,
    APIType,
    DataConfig,
    DataGenType,
    LoadConfig,
    LoadType,
    StageGenType,
    StandardLoadStage,
    SweepConfig,
    TraceSessionReplayLoadStage,
)
from inference_perf.datagen import MockDataGenerator, SessionGenerator
from inference_perf.loadgen.load_generator import LoadGenerator, RequestQueueData, RequestSlots, TeardownResult, Worker
from inference_perf.loadgen.load_timer import LoadTimer
from inference_perf.utils.mp_context import MP_CONTEXT
from inference_perf.utils.request_queue import Drained, RequestQueue


P = ParamSpec("P")


# Wraps LoadGenerator.run_stage so a test sees each stage start and end:
# before(0) runs as stage 0 starts, after(0) once it has returned.
def _around_run_stage(
    run_stage: Callable[Concatenate[int, P], Awaitable[None]],
    before: Callable[[int], None],
    after: Callable[[int], None],
) -> Callable[Concatenate[int, P], Awaitable[None]]:
    async def wrapped(stage_id: int, /, *args: P.args, **kwargs: P.kwargs) -> None:
        before(stage_id)
        await run_stage(stage_id, *args, **kwargs)
        after(stage_id)

    return wrapped


class _TestClientBase(ModelServerClient):
    def __init__(self) -> None:
        super().__init__(APIConfig(type=APIType.Chat))

    def get_supported_apis(self) -> List[APIType]:
        return [APIType.Chat]

    def get_prometheus_metric_metadata(self) -> BaseMetrics:
        raise NotImplementedError("not used in teardown tests")


class GatedCompletionClient(_TestClientBase):
    """Hold requests after dispatch until the test releases them."""

    # Inputs: paths/events shared with the parent test. Output: a client that signals once two requests have started.
    def __init__(self, completion_log: str, all_started: SyncEvent, release: SyncEvent) -> None:
        super().__init__()
        self.completion_log = completion_log
        self.all_started = all_started
        self.release = release
        self.started = 0

    # Each request signals entry before waiting; after release, it records a completion marker.
    async def process_request(
        self, data: InferenceAPIData, stage_id: int, scheduled_time: float, lora_adapter: Optional[str] = None
    ) -> None:
        self.started += 1
        if self.started == 2:
            self.all_started.set()
        while not self.release.is_set():
            await asyncio.sleep(0.01)
        with open(self.completion_log, "a") as f:
            f.write("completed\n")


class HangingAsyncClient(_TestClientBase):
    """Requests hang forever but respond to cancellation."""

    async def process_request(
        self, data: InferenceAPIData, stage_id: int, scheduled_time: float, lora_adapter: Optional[str] = None
    ) -> None:
        await asyncio.sleep(3600)


class QuickClient(_TestClientBase):
    """Requests complete almost immediately."""

    async def process_request(
        self, data: InferenceAPIData, stage_id: int, scheduled_time: float, lora_adapter: Optional[str] = None
    ) -> None:
        await asyncio.sleep(0.05)


class DispatchLogClient(_TestClientBase):
    """Records requests that reach the model server."""

    def __init__(self, dispatch_log: str) -> None:
        super().__init__()
        self.dispatch_log = dispatch_log

    async def process_request(
        self, data: InferenceAPIData, stage_id: int, scheduled_time: float, lora_adapter: Optional[str] = None
    ) -> None:
        with open(self.dispatch_log, "a") as f:
            f.write("dispatched\n")


class FixedScheduleTimer(LoadTimer):
    """Schedules requests at deterministic offsets from the stage start."""

    def __init__(self, offsets: Tuple[float, ...]) -> None:
        self.offsets = offsets

    def start_timer(self, initial: Optional[float] = None) -> Generator[float, None, None]:
        start = time.monotonic() if initial is None else initial
        for offset in self.offsets:
            yield start + offset


class CancelHostileClient(_TestClientBase):
    """Requests hang forever and raise a non-cancellation error when
    cancelled. The wind-down gather must absorb the error (return_exceptions)
    instead of letting it kill the worker process."""

    async def process_request(
        self, data: InferenceAPIData, stage_id: int, scheduled_time: float, lora_adapter: Optional[str] = None
    ) -> None:
        try:
            await asyncio.sleep(3600)
        except asyncio.CancelledError:
            raise RuntimeError("client failure during cancellation") from None


class WedgedSyncClient(_TestClientBase):
    """Blocks the worker's event loop synchronously: cancellation is never
    delivered, so only terminate-and-respawn can end the stage."""

    async def process_request(
        self, data: InferenceAPIData, stage_id: int, scheduled_time: float, lora_adapter: Optional[str] = None
    ) -> None:
        time.sleep(3600)


class DieOnceClient(_TestClientBase):
    """The first request ever dispatched kills the worker process abruptly
    (simulating an OOM kill). Requests served by the respawned worker behave
    like slow requests that record completion."""

    def __init__(self, death_marker: str, completion_log: str) -> None:
        super().__init__()
        self.death_marker = death_marker
        self.completion_log = completion_log

    async def process_request(
        self, data: InferenceAPIData, stage_id: int, scheduled_time: float, lora_adapter: Optional[str] = None
    ) -> None:
        if not os.path.exists(self.death_marker):
            with open(self.death_marker, "w") as f:
                f.write("died\n")
            os._exit(1)
        await asyncio.sleep(2.0)
        with open(self.completion_log, "a") as f:
            f.write("completed\n")


class ChainedChatData(ChatCompletionAPIData):
    """Chat data that optionally waits for a flag file before dispatch,
    modeling a session-replay successor parked on its predecessor."""

    wait_flag_path: Optional[str] = None
    permit_wait_ready_path: Optional[str] = None
    session_failed_flag_path: Optional[str] = None
    failure_check_log_path: Optional[str] = None

    async def wait_for_predecessors_and_substitute(self) -> None:
        if self.wait_flag_path is None:
            return
        while not os.path.exists(self.wait_flag_path):
            await asyncio.sleep(0.05)
        if self.permit_wait_ready_path is not None:
            with open(self.permit_wait_ready_path, "w") as f:
                f.write("ready\n")

    def skip_if_session_failed(self, context: str) -> bool:
        if self.session_failed_flag_path is None or not os.path.exists(self.session_failed_flag_path):
            return False
        if self.failure_check_log_path is not None:
            with open(self.failure_check_log_path, "a") as f:
                f.write(f"{context}\n")
        return True


class FinalizingChatData(ChatCompletionAPIData):
    finished_path: str

    def on_request_finished(self) -> None:
        with open(self.finished_path, "a") as f:
            f.write("finished\n")


class FinalizingDataGenerator(MockDataGenerator):
    def __init__(self, api_config: APIConfig, config: DataConfig, finished_path: str) -> None:
        super().__init__(api_config, config, None)
        self.finished_path = finished_path

    def get_data(self) -> Generator[InferenceAPIData, None, None]:
        while True:
            yield FinalizingChatData(
                messages=[ChatMessage(role="user", content="finalize me")],
                finished_path=self.finished_path,
            )


class ChainDataGenerator(MockDataGenerator):
    """Yields alternating plain / predecessor-gated requests."""

    def __init__(self, api_config: APIConfig, config: DataConfig, wait_flag_path: str) -> None:
        super().__init__(api_config, config, None)
        self.wait_flag_path = wait_flag_path

    def get_data(self) -> Generator[InferenceAPIData, None, None]:
        i = 0
        while True:
            i += 1
            yield ChainedChatData(
                messages=[ChatMessage(role="user", content=f"chained prompt {i}")],
                wait_flag_path=self.wait_flag_path if i % 2 == 0 else None,
            )


class StubSessionGenerator(SessionGenerator):
    """Minimal session generator used to select the session worker path."""

    def get_supported_apis(self) -> List[APIType]:
        return [APIType.Chat]

    def get_session_count(self) -> int:
        return 0

    def get_session_info(self, session_index: int) -> dict[str, Any]:
        raise NotImplementedError

    def get_session_events(self, session_index: int) -> List[Any]:
        raise NotImplementedError

    def activate_session(self, session_id: str) -> None:
        raise NotImplementedError

    def check_session_completed(self, session_id: str) -> bool:
        raise NotImplementedError

    def build_session_metric(self, session_id: str, stage_id: int, start_time: float, end_time: float) -> Any:
        raise NotImplementedError

    def cleanup_session(self, session_id: str) -> None:
        raise NotImplementedError

    def get_session_state(self, session_id: str) -> Any:
        raise NotImplementedError


class ChainClient(_TestClientBase):
    """Logs each dispatch, then completes after a delay and raises the flag
    the gated request is waiting on."""

    def __init__(self, dispatch_log: str, done_flag: str) -> None:
        super().__init__()
        self.dispatch_log = dispatch_log
        self.done_flag = done_flag

    async def process_request(
        self, data: InferenceAPIData, stage_id: int, scheduled_time: float, lora_adapter: Optional[str] = None
    ) -> None:
        with open(self.dispatch_log, "a") as f:
            f.write("dispatched\n")
        await asyncio.sleep(3.0)
        with open(self.done_flag, "w") as f:
            f.write("done\n")


class LargePromptDataGenerator(MockDataGenerator):
    """8 KB prompts, so a stage's backlog outgrows the queue's pipe and waits in its feeder buffer."""

    def get_data(self) -> Generator[InferenceAPIData, None, None]:
        while True:
            yield ChatCompletionAPIData(messages=[ChatMessage(role="user", content="x" * 8192)])


class StageLogClient(_TestClientBase):
    """Logs the stage of each dispatched request; stage 0 requests hang until cancelled."""

    def __init__(self, dispatch_log: str) -> None:
        super().__init__()
        self.dispatch_log = dispatch_log

    async def process_request(
        self, data: InferenceAPIData, stage_id: int, scheduled_time: float, lora_adapter: Optional[str] = None
    ) -> None:
        with open(self.dispatch_log, "a") as f:
            f.write(f"{stage_id}\n")
        if stage_id == 0:
            await asyncio.sleep(3600)


class RecordingGateClient(_TestClientBase):
    """Record dispatches while holding one selected request open."""

    def __init__(self, dispatch_log: str, release_flag: str) -> None:
        super().__init__()
        self.dispatch_log = dispatch_log
        self.release_flag = release_flag

    async def process_request(
        self, data: InferenceAPIData, stage_id: int, scheduled_time: float, lora_adapter: Optional[str] = None
    ) -> None:
        label = data.messages[0].content  # type: ignore[attr-defined]
        with open(self.dispatch_log, "a") as f:
            f.write(f"{label}\n")
        if label.endswith("-root"):
            while not os.path.exists(self.release_flag):
                await asyncio.sleep(0.01)


# A Worker whose _wind_down_stage waits until the file at allow_wind_down_path exists, then runs
# the real one. Defined at module level so the forkserver child unpickles this class; a
# monkeypatch in the parent never reaches the child.
class _HeldWindDownWorker(Worker):
    allow_wind_down_path = ""

    async def _wind_down_stage(self, tasks: List[asyncio.Task[None]], draining: asyncio.Event) -> None:
        while not os.path.exists(self.allow_wind_down_path):
            await asyncio.sleep(0.01)
        await super()._wind_down_stage(tasks, draining)


# A Worker that signals the parent as soon as _wind_down_stage starts, then runs
# the real grace wait. Defined at module level so the forkserver child unpickles
# this class; a monkeypatch in the parent never reaches the child.
class _SignalingWindDownWorker(Worker):
    wind_down_started: Optional[SyncEvent] = None

    # Input: the in-flight tasks and the worker's draining event. Output: none;
    # sets wind_down_started, then runs the real wind-down so the test releases
    # held requests only after the worker has entered _wind_down_stage.
    async def _wind_down_stage(self, tasks: List[asyncio.Task[None]], draining: asyncio.Event) -> None:
        if self.wind_down_started is not None:
            self.wind_down_started.set()
        await super()._wind_down_stage(tasks, draining)


def _line_count(path: str) -> int:
    if not os.path.exists(path):
        return 0
    with open(path) as f:
        return len(f.readlines())


async def _wait_for_line(path: str, expected: str, timeout: float = 2.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if os.path.exists(path):
            with open(path) as f:
                if expected in f.read().splitlines():
                    return
        await asyncio.sleep(0.01)
    raise AssertionError(f"{expected!r} was not dispatched within {timeout}s")


# How long the harness waits for a worker process to finish booting. Only a
# guard against a wedged worker hanging the suite; a healthy forkserver
# worker signals ready in well under a second.
_WORKER_BOOT_TIMEOUT_SEC = 60.0


class _Harness:
    def __init__(
        self,
        client: ModelServerClient,
        teardown_grace_seconds: float,
        datagen: Optional[MockDataGenerator | SessionGenerator] = None,
        worker_max_concurrency: int = 4,
        hold_wind_down_until: Optional[str] = None,
        wind_down_started: Optional[SyncEvent] = None,
    ) -> None:
        api_config = APIConfig(type=APIType.Chat)
        self.datagen = (
            datagen if datagen is not None else MockDataGenerator(api_config, DataConfig(type=DataGenType.Mock), None)
        )
        session_mode = isinstance(self.datagen, SessionGenerator)
        load_config = LoadConfig(
            type=LoadType.TRACE_SESSION_REPLAY if session_mode else LoadType.CONSTANT,
            stages=(
                [TraceSessionReplayLoadStage(concurrent_sessions=1)]
                if session_mode
                else [StandardLoadStage(rate=2, duration=1)]
            ),
            num_workers=1,
            worker_max_concurrency=worker_max_concurrency,
            stage_teardown_grace_seconds=teardown_grace_seconds,
        )
        self.loadgen = LoadGenerator(self.datagen, load_config)
        self.request_queue: RequestQueue[RequestQueueData] = RequestQueue(1)
        self.finished_counter = MP_CONTEXT.Value("i", 0)
        self.request_slots = RequestSlots(1)
        self.skipped_counter = MP_CONTEXT.Value("i", 0)
        self.request_phase = MP_CONTEXT.Event()
        self.stop_signal = MP_CONTEXT.Event()
        self.cancel_signal = MP_CONTEXT.Event()
        self.force_stop_signal = MP_CONTEXT.Event()
        self.stage_boundary_seq = MP_CONTEXT.Value("i", 0)
        self.worker_ready = MP_CONTEXT.Event()
        self.loadgen._force_stop_signal = self.force_stop_signal
        self.loadgen._stage_boundary_seq = self.stage_boundary_seq
        self.request_phase.set()

        worker_cls: type[Worker]
        if hold_wind_down_until is not None:
            worker_cls = _HeldWindDownWorker
        elif wind_down_started is not None:
            worker_cls = _SignalingWindDownWorker
        else:
            worker_cls = Worker
        worker = worker_cls(
            0,
            client,
            self.request_queue.get_channel(0),
            self.datagen,
            worker_max_concurrency,
            self.stop_signal,
            self.cancel_signal,
            self.request_phase,
            self.finished_counter,
            self.request_slots,
            self.skipped_counter,
            None,
            base_seed=42,
            force_stop_signal=self.force_stop_signal,
            stage_done_counter=MP_CONTEXT.Value("i", 0),
            stage_boundary_seq=self.stage_boundary_seq,
            teardown_grace_seconds=teardown_grace_seconds,
            ready_event=self.worker_ready,
        )
        if isinstance(worker, _HeldWindDownWorker) and hold_wind_down_until is not None:
            worker.allow_wind_down_path = hold_wind_down_until
        if isinstance(worker, _SignalingWindDownWorker) and wind_down_started is not None:
            worker.wind_down_started = wind_down_started
        worker.start()
        self._await_worker_ready()
        self.loadgen.workers = [worker]

    # Blocks until the worker process has finished booting and is about to start
    # consuming the request queue. Input: none; waits on self.worker_ready, which
    # the worker sets once its payload is unpickled. Output: returns once it is set,
    # or raises RuntimeError if the worker never gets there.
    #
    # Forkserver workers take real time to boot, unlike the forked workers these
    # tests were first written against. The load generator keeps that startup off
    # the stage clock (LoadGenerator._await_workers_ready); these tests must too,
    # because their timing assertions begin when the stage does.
    def _await_worker_ready(self) -> None:
        if not self.worker_ready.wait(_WORKER_BOOT_TIMEOUT_SEC):
            raise RuntimeError(f"worker did not signal ready within {_WORKER_BOOT_TIMEOUT_SEC}s")

    async def run_stage(self, stage_id: int, timeout: float, rate: float = 2) -> float:
        start = time.perf_counter()
        await self.loadgen.run_stage(
            stage_id,
            rate=rate,
            duration=1,
            request_queue=self.request_queue,
            finished_requests_counter=self.finished_counter,
            skipped_requests_counter=self.skipped_counter,
            request_phase=self.request_phase,
            cancel_signal=self.cancel_signal,
            timeout=timeout,
        )
        return time.perf_counter() - start

    def worker_pids(self) -> Tuple[Optional[int], ...]:
        return tuple(w.pid for w in self.loadgen.workers)

    def shutdown(self) -> None:
        self.stop_signal.set()
        self.request_phase.set()
        for worker in self.loadgen.workers:
            worker.join(timeout=3.0)
            if worker.is_alive():
                worker.terminate()
                worker.join(timeout=3.0)


async def test_dependency_wait_does_not_consume_request_concurrency(tmp_path: object) -> None:
    """A blocked successor must not prevent another session's root request."""
    dispatch_log = os.path.join(str(tmp_path), "dispatches.log")
    predecessor_done = os.path.join(str(tmp_path), "predecessor.done")
    api_config = APIConfig(type=APIType.Chat)
    datagen = StubSessionGenerator(api_config, DataConfig(type=DataGenType.Mock), None)
    harness = _Harness(
        RecordingGateClient(dispatch_log, predecessor_done),
        teardown_grace_seconds=1.0,
        datagen=datagen,
        worker_max_concurrency=2,
    )

    def request(label: str, wait_flag: Optional[str] = None) -> ChainedChatData:
        return ChainedChatData(messages=[ChatMessage(role="user", content=label)], wait_flag_path=wait_flag)

    now = time.perf_counter()
    harness.request_queue.put(RequestQueueData(0, request("session-a-root"), now, None), 0)
    harness.request_queue.put(RequestQueueData(0, request("session-a-successor", predecessor_done), now, None), 0)
    harness.request_queue.put(RequestQueueData(0, request("session-b-root"), now, None), 0)

    try:
        await _wait_for_line(dispatch_log, "session-a-root")
        await _wait_for_line(dispatch_log, "session-b-root", timeout=0.5)
        assert harness.request_slots.in_flight() == 2
    finally:
        with open(predecessor_done, "w") as f:
            f.write("done\n")
        harness.shutdown()


async def test_permit_released_after_teardown_does_not_dispatch_waiter(tmp_path: object) -> None:
    """A session request that acquires the only permit after the parent has
    signalled teardown must not be dispatched before the worker starts its
    local wind-down."""
    dispatch_log = os.path.join(str(tmp_path), "dispatches.log")
    release_root = os.path.join(str(tmp_path), "release-root.flag")
    predecessor_done = os.path.join(str(tmp_path), "predecessor.done")
    waiter_ready = os.path.join(str(tmp_path), "waiter-ready.flag")
    allow_wind_down = os.path.join(str(tmp_path), "allow-wind-down.flag")
    with open(predecessor_done, "w") as f:
        f.write("done\n")

    api_config = APIConfig(type=APIType.Chat)
    datagen = StubSessionGenerator(api_config, DataConfig(type=DataGenType.Mock), None)
    # Keep the worker's local draining event clear until the waiter has reacted
    # to the released permit. This isolates the shared-signal recheck added by
    # the fix: without it, the waiter dispatches before wind-down is allowed.
    harness = _Harness(
        RecordingGateClient(dispatch_log, release_root),
        teardown_grace_seconds=2.0,
        datagen=datagen,
        worker_max_concurrency=1,
        hold_wind_down_until=allow_wind_down,
    )

    now = time.perf_counter()
    root = ChainedChatData(messages=[ChatMessage(role="user", content="session-root")])
    waiter = ChainedChatData(
        messages=[ChatMessage(role="user", content="session-waiter")],
        wait_flag_path=predecessor_done,
        permit_wait_ready_path=waiter_ready,
    )
    harness.request_queue.put(RequestQueueData(0, root, now, None), 0)
    harness.request_queue.put(RequestQueueData(0, waiter, now, None), 0)

    teardown: Optional[asyncio.Task[TeardownResult]] = None
    try:
        await _wait_for_line(dispatch_log, "session-root")
        deadline = time.monotonic() + 5.0
        while not os.path.exists(waiter_ready) and time.monotonic() < deadline:
            await asyncio.sleep(0.01)
        assert os.path.exists(waiter_ready), "second request did not reach permit admission"
        await asyncio.sleep(0.1)

        teardown = asyncio.create_task(
            harness.loadgen._teardown_stage(
                0,
                harness.request_queue,
                harness.request_phase,
                harness.cancel_signal,
            )
        )
        deadline = time.monotonic() + 5.0
        while (not harness.cancel_signal.is_set() or harness.request_phase.is_set()) and time.monotonic() < deadline:
            await asyncio.sleep(0.01)
        assert harness.cancel_signal.is_set()
        assert not harness.request_phase.is_set()
        with open(release_root, "w") as f:
            f.write("done\n")

        deadline = time.monotonic() + 5.0
        while harness.finished_counter.value < 2 and time.monotonic() < deadline:
            await asyncio.sleep(0.01)
        assert harness.finished_counter.value == 2, "waiter did not react to the released permit"
        with open(dispatch_log) as f:
            dispatches_before_wind_down = f.read().splitlines()

        with open(allow_wind_down, "w") as f:
            f.write("continue\n")
        await teardown

        assert dispatches_before_wind_down == ["session-root"]
    finally:
        if not os.path.exists(allow_wind_down):
            with open(allow_wind_down, "w") as f:
                f.write("continue\n")
        if teardown is not None and not teardown.done():
            teardown.cancel()
            with suppress(asyncio.CancelledError):
                await teardown
        harness.shutdown()


async def test_session_failure_while_waiting_for_permit_skips_request(tmp_path: object) -> None:
    """A request must recheck session failure after waiting for capacity."""
    dispatch_log = os.path.join(str(tmp_path), "dispatches.log")
    release_root = os.path.join(str(tmp_path), "release-root.flag")
    predecessor_done = os.path.join(str(tmp_path), "predecessor.done")
    waiter_ready = os.path.join(str(tmp_path), "waiter-ready.flag")
    session_failed = os.path.join(str(tmp_path), "session-failed.flag")
    failure_check_log = os.path.join(str(tmp_path), "failure-checks.log")
    with open(predecessor_done, "w") as f:
        f.write("done\n")

    api_config = APIConfig(type=APIType.Chat)
    datagen = StubSessionGenerator(api_config, DataConfig(type=DataGenType.Mock), None)
    harness = _Harness(
        RecordingGateClient(dispatch_log, release_root),
        teardown_grace_seconds=1.0,
        datagen=datagen,
        worker_max_concurrency=1,
    )

    now = time.perf_counter()
    root = ChainedChatData(messages=[ChatMessage(role="user", content="session-root")])
    waiter = ChainedChatData(
        messages=[ChatMessage(role="user", content="session-waiter")],
        wait_flag_path=predecessor_done,
        permit_wait_ready_path=waiter_ready,
        session_failed_flag_path=session_failed,
        failure_check_log_path=failure_check_log,
    )
    harness.request_queue.put(RequestQueueData(0, root, now, None), 0)
    harness.request_queue.put(RequestQueueData(0, waiter, now, None), 0)

    try:
        await _wait_for_line(dispatch_log, "session-root")
        deadline = time.monotonic() + 5.0
        while not os.path.exists(waiter_ready) and time.monotonic() < deadline:
            await asyncio.sleep(0.01)
        assert os.path.exists(waiter_ready), "waiter did not reach permit admission"

        with open(session_failed, "w") as f:
            f.write("failed\n")
        with open(release_root, "w") as f:
            f.write("done\n")

        deadline = time.monotonic() + 5.0
        while harness.finished_counter.value < 2 and time.monotonic() < deadline:
            await asyncio.sleep(0.01)
        assert harness.finished_counter.value == 2
        assert harness.request_slots.in_flight() == 0
        assert harness.skipped_counter.value == 1
        with open(dispatch_log) as f:
            assert f.read().splitlines() == ["session-root"]
        with open(failure_check_log) as f:
            assert f.read().splitlines() == ["post-permit check"]
    finally:
        if not os.path.exists(release_root):
            with open(release_root, "w") as f:
                f.write("done\n")
        harness.shutdown()


# Two requests enter the client before the stage times out and remain blocked until the worker
# enters wind-down. Expects both to complete during the grace, with no dropped work or worker replacement.
async def test_grace_lets_inflight_requests_complete(tmp_path: object, monkeypatch: pytest.MonkeyPatch) -> None:
    completion_log = os.path.join(str(tmp_path), "completions.log")
    all_started = MP_CONTEXT.Event()
    release = MP_CONTEXT.Event()
    wind_down_started = MP_CONTEXT.Event()
    harness = _Harness(
        GatedCompletionClient(completion_log, all_started, release),
        teardown_grace_seconds=15.0,
        wind_down_started=wind_down_started,
    )

    def fixed_timer(_rate: float, _duration: float) -> LoadTimer:
        return FixedScheduleTimer((0.0, 0.0))

    monkeypatch.setattr(harness.loadgen, "get_timer", fixed_timer)
    stage_task: Optional[asyncio.Task[float]] = None
    try:
        pids_before = harness.worker_pids()
        stage_task = asyncio.create_task(harness.run_stage(0, timeout=3.0))
        assert await asyncio.to_thread(all_started.wait, 10.0), "both requests did not enter the client"

        deadline = time.monotonic() + 10.0
        while (
            (not harness.cancel_signal.is_set() or harness.request_phase.is_set())
            and not stage_task.done()
            and time.monotonic() < deadline
        ):
            await asyncio.sleep(0.01)
        assert harness.cancel_signal.is_set(), "stage teardown did not publish cancellation"
        assert not harness.request_phase.is_set(), "stage teardown did not stop dispatch"
        assert await asyncio.to_thread(wind_down_started.wait, 10.0), "worker did not enter wind-down"
        assert not stage_task.done(), "teardown returned without waiting for in-flight requests"

        release.set()
        await asyncio.wait_for(stage_task, timeout=12.0)

        assert harness.loadgen.stage_runtime_info[0].status.name == "TIMED_OUT"
        assert _line_count(completion_log) == 2
        assert harness.finished_counter.value == 2
        assert harness.loadgen.stage_runtime_info[0].dropped_requests == 0
        assert harness.worker_pids() == pids_before, "worker should not be respawned"
        assert harness.loadgen.workers[0].is_alive()
    finally:
        release.set()
        if stage_task is not None and not stage_task.done():
            stage_task.cancel()
            with suppress(asyncio.CancelledError):
                await stage_task
        harness.shutdown()


async def test_worker_finalizes_each_scheduled_request(tmp_path: object) -> None:
    finished_path = os.path.join(str(tmp_path), "finished.log")
    api_config = APIConfig(type=APIType.Chat)
    datagen = FinalizingDataGenerator(api_config, DataConfig(type=DataGenType.Mock), finished_path)
    harness = _Harness(QuickClient(), teardown_grace_seconds=1.0, datagen=datagen)
    try:
        await harness.run_stage(0, timeout=5.0)

        assert harness.finished_counter.value == 2
        assert _line_count(finished_path) == 2
    finally:
        harness.shutdown()


async def test_stuck_requests_cancelled_at_grace_expiry() -> None:
    """Requests that never finish are cancelled once the grace expires; the
    worker survives and the next stage still runs."""
    harness = _Harness(HangingAsyncClient(), teardown_grace_seconds=1.0)
    try:
        pids_before = harness.worker_pids()

        elapsed = await harness.run_stage(0, timeout=1.0)
        # Lower bound: ~2s of stage run plus the full 1s grace (the tasks
        # never finish, so the grace cannot be cut short). Upper bound:
        # cancellation must end the wind-down promptly; a reap that waits out
        # _WIND_DOWN_REAP_SECONDS (10s) because tasks were not cancelled would
        # exceed it.
        assert 3.0 <= elapsed < 8.0, f"teardown window violated: {elapsed:.1f}s"
        assert harness.loadgen.stage_runtime_info[0].status.name == "TIMED_OUT"
        assert harness.worker_pids() == pids_before, "cancellable tasks must not force a respawn"

        # Multi-stage: the next stage must run through the same worker.
        elapsed = await harness.run_stage(1, timeout=1.0)
        assert 3.0 <= elapsed < 8.0, f"second stage teardown window violated: {elapsed:.1f}s"
        assert 1 in harness.loadgen.stage_runtime_info
    finally:
        harness.shutdown()


async def test_saturated_worker_reaches_boundary_and_drops_backlog() -> None:
    """A worker whose concurrency permits are all held by hung requests must
    still observe the stage boundary (bounded semaphore acquire), cancel at
    grace expiry without being terminated, and the undispatched backlog must
    be counted as dropped."""
    harness = _Harness(HangingAsyncClient(), teardown_grace_seconds=1.0, worker_max_concurrency=4)
    try:
        pids_before = harness.worker_pids()

        # 20 requests, 4 permits: 4 hang in flight, 16 never leave the queue.
        elapsed = await harness.run_stage(0, timeout=1.0, rate=20)

        # Same window as the unsaturated hang case: the boundary must be
        # reached within the 0.5s acquire timeout, not via the force path
        # (grace + 15s margin + terminate).
        assert 3.0 <= elapsed < 9.0, f"teardown window violated: {elapsed:.1f}s"
        assert harness.loadgen.stage_runtime_info[0].status.name == "TIMED_OUT"
        assert harness.loadgen.stage_runtime_info[0].dropped_requests == 16
        assert harness.finished_counter.value == 4  # the cancelled in-flight tasks
        assert harness.worker_pids() == pids_before, "saturated worker must drain gracefully, not be terminated"
        assert harness.loadgen.workers[0].is_alive()
    finally:
        harness.shutdown()


async def test_forced_teardown_drops_the_whole_backlog(tmp_path: object) -> None:
    """Requests still in the queue's feeder buffer at teardown are dropped and counted,
    so none of them is dispatched in the next stage."""
    dispatch_log = os.path.join(str(tmp_path), "dispatch.log")
    api_config = APIConfig(type=APIType.Chat)
    datagen = LargePromptDataGenerator(api_config, DataConfig(type=DataGenType.Mock), None)
    harness = _Harness(StageLogClient(dispatch_log), teardown_grace_seconds=1.0, datagen=datagen)
    try:
        # Stage 0: 200 requests, 4 hang in flight, 196 never leave the queue.
        await harness.run_stage(0, timeout=1.0, rate=200)
        assert harness.loadgen.stage_runtime_info[0].dropped_requests == 196

        await harness.run_stage(1, timeout=3.0, rate=2)
        with open(dispatch_log) as f:
            dispatched_stage_ids = [int(line) for line in f]
        assert dispatched_stage_ids == [0, 0, 0, 0, 1, 1]
    finally:
        harness.shutdown()
        # Leftover items would otherwise block this process's exit when the assertions fail.
        for channel in harness.request_queue.queues:
            channel.cancel_join_thread()


async def test_an_inexact_drop_count_reaches_the_stage_info(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    harness = _Harness(QuickClient(), teardown_grace_seconds=1.0)
    real_drain = harness.request_queue.drain
    monkeypatch.setattr(harness.request_queue, "drain", lambda: Drained(real_drain().removed + 3, False))
    try:
        await harness.run_stage(0, timeout=1.0)

        info = harness.loadgen.stage_runtime_info[0]
        assert (info.dropped_requests, info.dropped_requests_exact) == (3, False)
        assert "Stage 0: dropped at least 3 request(s)" in caplog.text
    finally:
        harness.shutdown()


async def test_terminate_stops_a_worker_forked_after_the_load_generator() -> None:
    """Workers fork with the load generator's SIGTERM handler; terminate() must still end them."""
    harness = _Harness(QuickClient(), teardown_grace_seconds=1.0)
    worker = harness.loadgen.workers[0]
    try:
        await harness.run_stage(0, timeout=1.0)
        worker.terminate()
        worker.join(timeout=5.0)

        assert worker.exitcode == -signal.SIGTERM
    finally:
        # No harness.shutdown(): setting an event a killed waiter was blocked on never returns.
        if worker.is_alive():
            worker.kill()
            worker.join()


async def test_cancel_hostile_task_failure_does_not_kill_worker() -> None:
    """A task that raises a non-cancellation error while being cancelled must
    be absorbed by the wind-down gather; the worker survives and serves the
    next stage."""
    harness = _Harness(CancelHostileClient(), teardown_grace_seconds=1.0)
    try:
        pids_before = harness.worker_pids()

        elapsed = await harness.run_stage(0, timeout=1.0)
        assert 3.0 <= elapsed < 8.0, f"teardown window violated: {elapsed:.1f}s"
        assert harness.worker_pids() == pids_before, "task failure at cancellation must not kill the worker"
        assert harness.loadgen.workers[0].is_alive()

        elapsed = await harness.run_stage(1, timeout=1.0)
        assert 1 in harness.loadgen.stage_runtime_info
    finally:
        harness.shutdown()


async def test_wedged_worker_terminated_and_respawned(monkeypatch: pytest.MonkeyPatch) -> None:
    """A worker whose event loop is blocked never observes cancellation: it
    must be terminated at the force deadline and respawned so subsequent
    stages run at full capacity."""
    monkeypatch.setattr(lg_module, "_TEARDOWN_MARGIN_SECONDS", 2.0)
    monkeypatch.setattr(lg_module, "_FORCE_REAP_SECONDS", 2.0)

    harness = _Harness(WedgedSyncClient(), teardown_grace_seconds=0.5)
    try:
        pids_before = harness.worker_pids()

        elapsed = await harness.run_stage(0, timeout=1.0)
        # Lower bound: ~2s run + 0.5s grace + 2s margin + 2s force reap = 6.5s
        # of deterministic waiting before terminate. Upper bound: terminate
        # must kill the worker promptly; skipping terminate and relying on the
        # join(5s)-then-kill fallback would add ~5s and exceed it.
        assert 6.0 <= elapsed < 11.0, f"teardown window violated: {elapsed:.1f}s"
        assert harness.loadgen.stage_runtime_info[0].status.name == "TIMED_OUT"
        assert harness.worker_pids() != pids_before, "wedged worker should be respawned"
        assert harness.loadgen.workers[0].is_alive(), "replacement worker should be running"
        assert harness.request_slots.in_flight() == 0, "the terminated worker's request should no longer count"

        # Multi-stage: the respawned worker serves the next stage, which wedges
        # and is bounded again.
        elapsed = await harness.run_stage(1, timeout=1.0)
        assert 6.0 <= elapsed < 15.0, f"second stage teardown window violated: {elapsed:.1f}s"
        assert 1 in harness.loadgen.stage_runtime_info
    finally:
        harness.shutdown()


async def test_respawned_worker_resyncs_stage_rendezvous(tmp_path: object) -> None:
    """A worker respawned after dying mid-stage may pass a stage boundary it
    never served (it starts while request_phase is cleared). Its stage-done
    counter must converge on the published boundary sequence instead of
    running ahead, so the next stage's teardown still waits for real work."""
    death_marker = os.path.join(str(tmp_path), "death.marker")
    completion_log = os.path.join(str(tmp_path), "completions.log")
    harness = _Harness(DieOnceClient(death_marker, completion_log), teardown_grace_seconds=15.0)
    try:
        pids_before = harness.worker_pids()

        # Stage 0: the first dispatched request kills the worker; the stage
        # fails and the worker is respawned during teardown.
        await harness.run_stage(0, timeout=5.0)
        assert harness.loadgen.stage_runtime_info[0].status.name == "FAILED"
        assert harness.worker_pids() != pids_before, "dead worker should be respawned"
        assert harness.loadgen.workers[0].is_alive()
        pids_after_respawn = harness.worker_pids()

        # Gap between stages: the respawned worker passes the idle stage
        # boundary here. With a relative counter this desynchronized the
        # rendezvous permanently; the published sequence keeps it aligned.
        await asyncio.sleep(3.0)

        # Stage 1: two 2s requests against a 1s timeout. The teardown must
        # wait for both to complete during the grace; a desynchronized
        # rendezvous returns immediately with nothing completed.
        elapsed = await harness.run_stage(1, timeout=1.0)
        assert 3.0 <= elapsed < 12.0, f"teardown window violated: {elapsed:.1f}s"
        assert _line_count(completion_log) == 2, "in-flight requests must complete during the grace"
        assert harness.finished_counter.value == 2
        assert harness.worker_pids() == pids_after_respawn, "respawned worker must survive the next stage"
    finally:
        harness.shutdown()


# 4 requests at +0.1s, +30s, +31s, +32s with a 10s grace, interrupted at 1.5s.
# Expects teardown under 5s without waiting for the last three: 1 dispatch,
# 4 finished, 3 skipped, same worker.
async def test_interrupted_stage_drops_scheduled_ahead_requests(tmp_path: object, monkeypatch: pytest.MonkeyPatch) -> None:
    dispatch_log = os.path.join(str(tmp_path), "dispatch.log")
    harness = _Harness(DispatchLogClient(dispatch_log), teardown_grace_seconds=10.0)

    def fixed_timer(_rate: float, _duration: float) -> LoadTimer:
        return FixedScheduleTimer((0.1, 30.0, 31.0, 32.0))

    monkeypatch.setattr(harness.loadgen, "get_timer", fixed_timer)
    try:
        pids_before = harness.worker_pids()
        stage_task = asyncio.create_task(harness.run_stage(0, timeout=60.0, rate=4))
        await asyncio.sleep(1.5)
        harness.loadgen.interrupt_sig = True
        elapsed = await stage_task

        assert elapsed < 5.0, f"scheduled-ahead requests delayed teardown: {elapsed:.1f}s"
        assert harness.loadgen.stage_runtime_info[0].status.name == "INTERRUPTED"
        assert _line_count(dispatch_log) == 1
        assert harness.finished_counter.value == 4
        assert harness.skipped_counter.value == 3
        assert harness.worker_pids() == pids_before
        assert harness.loadgen.workers[0].is_alive()
    finally:
        harness.shutdown()


# Request A dispatches and raises the flag request B waits on 3s later; teardown
# starts first. Expects B to wake while draining and exit without dispatching:
# 1 dispatch, 2 finished, 1 skipped.
async def test_draining_gate_blocks_dependent_dispatch(tmp_path: object) -> None:
    """Session-replay dependency chains: a request parked on its predecessor
    that wakes up during teardown must exit without dispatching (draining
    gate), so the chain unwinds well before the grace expires."""
    dispatch_log = os.path.join(str(tmp_path), "dispatch.log")
    done_flag = os.path.join(str(tmp_path), "done.flag")
    api_config = APIConfig(type=APIType.Chat)
    datagen = ChainDataGenerator(api_config, DataConfig(type=DataGenType.Mock), done_flag)
    harness = _Harness(ChainClient(dispatch_log, done_flag), teardown_grace_seconds=15.0, datagen=datagen)
    try:
        pids_before = harness.worker_pids()

        # Request A dispatches (~1.5s) and completes at ~4.5s, raising the
        # flag. Request B waits on the flag; teardown starts at ~2s, so B
        # wakes while draining and must not dispatch.
        elapsed = await harness.run_stage(0, timeout=1.0)

        # Lower bound: teardown cannot end before A completes (~4.5s). Upper
        # bound: the chain must unwind at A's completion, not at grace +
        # margin (30s), and without B's extra 3s dispatch.
        assert 3.5 <= elapsed < 10.0, f"teardown window violated: {elapsed:.1f}s"
        assert _line_count(dispatch_log) == 1, "dependent request must not dispatch during teardown"
        assert harness.finished_counter.value == 2  # A completed, B exited via the gate
        assert harness.skipped_counter.value == 1  # B was never sent, so no lifecycle metric covers it
        assert harness.worker_pids() == pids_before
    finally:
        harness.shutdown()


# Request A dispatches and completes within the 4s grace; request B waits on a
# flag nobody raises. Expects B to be cancelled at grace expiry and counted as
# skipped: 1 dispatch, 2 finished, 1 skipped.
async def test_request_cancelled_while_waiting_counts_as_skipped(tmp_path: object) -> None:
    """A request cancelled at grace expiry before it was sent produces no
    lifecycle metric, so it must be counted as skipped for finished to
    reconcile with skipped plus the outcome counters."""
    dispatch_log = os.path.join(str(tmp_path), "dispatch.log")
    never_raised = os.path.join(str(tmp_path), "never.flag")
    api_config = APIConfig(type=APIType.Chat)
    datagen = ChainDataGenerator(api_config, DataConfig(type=DataGenType.Mock), never_raised)
    client = ChainClient(dispatch_log, os.path.join(str(tmp_path), "done.flag"))
    harness = _Harness(client, teardown_grace_seconds=4.0, datagen=datagen)
    try:
        await harness.run_stage(0, timeout=1.0)

        assert _line_count(dispatch_log) == 1
        assert harness.finished_counter.value == 2
        assert harness.skipped_counter.value == 1
    finally:
        harness.shutdown()


async def test_zero_request_stage_boundary_is_not_missed() -> None:
    """A stage with zero requests sets and tears down its signals within
    milliseconds, faster than a parked worker samples them. The worker must
    still acknowledge that boundary (via the published sequence) instead of
    waiting out the grace and being killed as unresponsive."""
    harness = _Harness(QuickClient(), teardown_grace_seconds=1.0)
    try:
        pids_before = harness.worker_pids()

        # Stage 0: normal, completes.
        elapsed = await harness.run_stage(0, timeout=10.0)
        assert harness.loadgen.stage_runtime_info[0].status.name == "COMPLETED"

        # Stage 1: rate*duration < 1 -> zero requests -> immediate teardown.
        elapsed = await harness.run_stage(1, timeout=10.0, rate=0.5)
        # A missed boundary parks the worker until the grace + margin (16s)
        # expires and then respawns it; an acknowledged boundary returns fast.
        assert elapsed < 5.0, f"zero-request stage teardown not acknowledged: {elapsed:.1f}s"
        assert harness.worker_pids() == pids_before, "healthy worker must not be killed at an empty boundary"

        # Stage 2: normal again, must run through the same worker.
        elapsed = await harness.run_stage(2, timeout=10.0)
        assert elapsed < 10.0, f"stage after empty boundary not bounded: {elapsed:.1f}s"
        assert harness.loadgen.stage_runtime_info[2].status.name == "COMPLETED"
        assert harness.finished_counter.value == 2
        assert harness.worker_pids() == pids_before
    finally:
        harness.shutdown()


async def test_multi_stage_happy_path_through_mp_run(monkeypatch: pytest.MonkeyPatch) -> None:
    """Normal multi-stage runs must be unaffected by the teardown rework: both
    stages complete cleanly through the real mp_run worker lifecycle.

    Each stage's reports are written by the after_stage hook (#817), so the
    hook must see every stage once, in order, with that stage's runtime info,
    and must have returned before the next stage starts."""
    from inference_perf.client.modelserver import MockModelServerClient
    from inference_perf.metrics.request_collector.local import LocalRequestMetricCollector

    api_config = APIConfig(type=APIType.Chat)
    datagen = MockDataGenerator(api_config, DataConfig(type=DataGenType.Mock), None)
    load_config = LoadConfig(
        type=LoadType.CONSTANT,
        interval=0.1,
        stages=[StandardLoadStage(rate=4, duration=1), StandardLoadStage(rate=4, duration=1)],
        num_workers=2,
        worker_max_concurrency=4,
        stage_teardown_grace_seconds=10.0,
    )
    loadgen = LoadGenerator(datagen, load_config)
    client = MockModelServerClient(LocalRequestMetricCollector(), api_config, mock_latency=0.05)

    events: List[Tuple[str, int]] = []
    hooked: List[StageRuntimeInfo] = []

    async def after_stage(info: StageRuntimeInfo) -> None:
        events.append(("hook started", info.stage_id))
        hooked.append(info)
        # Outlasts the 0.1s interval: a hook nobody waited for would still be
        # running when the next stage starts.
        await asyncio.sleep(0.3)
        events.append(("hook finished", info.stage_id))

    monkeypatch.setattr(
        loadgen,
        "run_stage",
        _around_run_stage(
            loadgen.run_stage,
            lambda stage_id: events.append(("stage started", stage_id)),
            lambda stage_id: events.append(("stage ended", stage_id)),
        ),
    )
    loadgen.after_stage = after_stage

    start = time.perf_counter()
    await loadgen.run(client)
    elapsed = time.perf_counter() - start

    try:
        assert elapsed < 60, f"multi-stage run not bounded: {elapsed:.1f}s"
        assert loadgen.stage_runtime_info[0].status.name == "COMPLETED"
        assert loadgen.stage_runtime_info[1].status.name == "COMPLETED"
        assert loadgen.stage_runtime_info[0].dropped_requests == 0
        assert loadgen.stage_runtime_info[1].dropped_requests == 0
        assert events == [
            ("stage started", 0),
            ("stage ended", 0),
            ("hook started", 0),
            ("hook finished", 0),
            ("stage started", 1),
            ("stage ended", 1),
            ("hook started", 1),
            ("hook finished", 1),
        ]
        assert hooked == [loadgen.stage_runtime_info[0], loadgen.stage_runtime_info[1]]
    finally:
        await loadgen.stop()


async def test_sweep_preprocess_timeout_is_bounded() -> None:
    """The sweep preprocess stage is designed to time out through the
    teardown machinery (#608 regression surface). With a hanging server it
    must still return promptly and record runtime info for the probe stage
    instead of deadlocking."""
    api_config = APIConfig(type=APIType.Chat)
    datagen = MockDataGenerator(api_config, DataConfig(type=DataGenType.Mock), None)
    load_config = LoadConfig(
        type=LoadType.CONSTANT,
        stages=[],
        sweep=SweepConfig(type=StageGenType.GEOM, num_requests=8, timeout=2.0, num_stages=2, stage_duration=1),
        num_workers=1,
        worker_max_concurrency=4,
        stage_teardown_grace_seconds=1.0,
    )
    loadgen = LoadGenerator(datagen, load_config)
    hooked: List[int] = []

    async def after_stage(info: StageRuntimeInfo) -> None:
        hooked.append(info.stage_id)

    loadgen.after_stage = after_stage

    start = time.perf_counter()
    await loadgen.run(HangingAsyncClient())
    elapsed = time.perf_counter() - start

    try:
        assert elapsed < 25, f"sweep preprocess not bounded: {elapsed:.1f}s"
        # The probe stage (stage_id=-1) timed out but still produced runtime info.
        assert -1 in loadgen.stage_runtime_info
        assert loadgen.stage_runtime_info[-1].status.name == "TIMED_OUT"
        # The preprocessing failure path waits for the workers to exit, so their metrics reach the collector (#1132).
        assert not any(w.is_alive() for w in loadgen.workers)
        # The probe only sizes the real stages and its reports are filtered
        # out, so it must never reach the stage-end report hook (#817).
        assert hooked == []
    finally:
        await loadgen.stop()


# A sweep whose probe (8 requests, 2 s) gets no answer from a hanging server: run returns, and
# preprocess_error says the probe could not gather enough samples, so main_cli can exit 1.
async def test_failed_sweep_probe_records_preprocess_error() -> None:
    api_config = APIConfig(type=APIType.Chat)
    datagen = MockDataGenerator(api_config, DataConfig(type=DataGenType.Mock), None)
    load_config = LoadConfig(
        type=LoadType.CONSTANT,
        stages=[],
        sweep=SweepConfig(type=StageGenType.GEOM, num_requests=8, timeout=2.0, num_stages=2, stage_duration=1),
        num_workers=1,
        worker_max_concurrency=4,
        stage_teardown_grace_seconds=1.0,
    )
    loadgen = LoadGenerator(datagen, load_config)
    assert loadgen.preprocess_error is None

    try:
        await loadgen.run(HangingAsyncClient())
        assert loadgen.preprocess_error is not None
        assert "failed to gather enough samples to determine saturation" in loadgen.preprocess_error
    finally:
        await loadgen.stop()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))


# --- partial progress flush at wind-down ----------------------------------
#
# A worker reports a session to the parent exactly once, when it reaches a terminal
# state. A stage bounded by duration stops with sessions mid-flight, which never reach
# one, so without a flush the parent has no record of them and reports zero events
# completed for a session that may have got most of the way through.


class _FlushRecordingDataGen:
    def __init__(self) -> None:
        self.flush_calls = 0

    def flush_incomplete_sessions(self) -> None:
        self.flush_calls += 1


def _wind_down_worker(datagen: Any) -> Worker:
    """A Worker with only the attributes _wind_down_stage reads."""
    worker = object.__new__(Worker)
    worker.id = 0
    worker.teardown_grace_seconds = 0.0
    worker.force_stop_signal = None
    worker.datagen = datagen
    return worker


@pytest.mark.asyncio
async def test_wind_down_flushes_partial_session_progress() -> None:
    datagen = _FlushRecordingDataGen()
    worker = _wind_down_worker(datagen)
    draining = asyncio.Event()

    await worker._wind_down_stage([], draining)

    assert datagen.flush_calls == 1, "the parent gets no record of a cut-short session without this"
    assert not draining.is_set()


@pytest.mark.asyncio
async def test_wind_down_flushes_even_when_a_task_had_to_be_cancelled() -> None:
    """The cancellation path is exactly the one that leaves sessions unfinished.

    If the flush only ran on the clean path it would never run when it matters.
    """
    datagen = _FlushRecordingDataGen()
    worker = _wind_down_worker(datagen)

    async def never_ends() -> None:
        await asyncio.sleep(3600)

    task = asyncio.ensure_future(never_ends())
    await worker._wind_down_stage([task], asyncio.Event())

    assert task.cancelled()
    assert datagen.flush_calls == 1


@pytest.mark.asyncio
async def test_wind_down_survives_a_datagen_that_cannot_flush() -> None:
    """Only session-replay generators track per-event progress; the rest have no flush.

    Wind-down must reach the stage rendezvous regardless, or the whole run hangs.
    """
    worker = _wind_down_worker(object())  # stands in for any non-replay generator
    draining = asyncio.Event()

    await worker._wind_down_stage([], draining)

    assert not draining.is_set()
