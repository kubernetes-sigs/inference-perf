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

"""Regression tests for the in-flight and streaming counts when a worker is killed mid-request (#1148)."""

import asyncio
import logging
import os
import signal
import threading
import time
from functools import partial
from multiprocessing.synchronize import Event as SyncEvent
from typing import Callable, List, Optional, Union
from unittest.mock import patch

import pytest

import inference_perf.loadgen.load_generator as lg_module
from inference_perf.apis.base import InferenceAPIData
from inference_perf.apis.chat import ChatCompletionAPIData, ChatMessage
from inference_perf.apis.request_phase import notify_first_token
from inference_perf.client.modelserver.base import ModelServerClient
from inference_perf.client.modelserver.metrics import BaseMetrics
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
)
from inference_perf.datagen import MockDataGenerator
from inference_perf.loadgen.load_generator import LoadGenerator, RequestQueueData, Worker
from inference_perf.utils.mp_context import MP_CONTEXT
from inference_perf.utils.request_queue import RequestQueue

_WAIT_TIMEOUT_SEC = 30.0
# How long a wait runs before it logs, once, what it is still waiting for.
_WAIT_LOG_AFTER_SEC = 5.0

logger = logging.getLogger(__name__)
_DIE = "die"


# A client whose request reports its first token at once.
# _DIE SIGKILLs the worker, and any other message stays open until the file at release_flag exists.
# Defined at module level so the forkserver child can unpickle it.
class _ScriptedClient(ModelServerClient):
    # Serves chat requests; release_flag is a path that does not exist yet.
    def __init__(self, release_flag: str) -> None:
        super().__init__(APIConfig(type=APIType.Chat))
        self.release_flag = release_flag

    # Returns [APIType.Chat].
    def get_supported_apis(self) -> List[APIType]:
        return [APIType.Chat]

    # Not reached: these tests read no server metrics.
    def get_prometheus_metric_metadata(self) -> BaseMetrics:
        raise NotImplementedError("not used in these tests")

    # Streams one token, then dies or holds the request open as the message asks.
    # A held request logs once, after _WAIT_LOG_AFTER_SEC, that it still waits for the release file.
    async def process_request(
        self, data: InferenceAPIData, stage_id: int, scheduled_time: float, lora_adapter: Optional[str] = None
    ) -> None:
        notify_first_token()
        if isinstance(data, ChatCompletionAPIData) and data.messages[0].content == _DIE:
            os.kill(os.getpid(), signal.SIGKILL)
        start = time.monotonic()
        logged = False
        while not os.path.exists(self.release_flag):
            elapsed = time.monotonic() - start
            if not logged and elapsed > _WAIT_LOG_AFTER_SEC:
                logger.warning("request still held after %.1fs, waiting for the release file %s", elapsed, self.release_flag)
                logged = True
            await asyncio.sleep(0.01)


# A client that SIGKILLs its worker after the first token of the run's first request, and answers every later one.
# The file at died_flag records the death, so the respawned worker does not die again.
class _DiesOnceClient(_ScriptedClient):
    # Dies on the first request it ever sees, across processes.
    async def process_request(
        self, data: InferenceAPIData, stage_id: int, scheduled_time: float, lora_adapter: Optional[str] = None
    ) -> None:
        notify_first_token()
        if not os.path.exists(self.release_flag):
            with open(self.release_flag, "w") as f:
                f.write("died\n")
            os.kill(os.getpid(), signal.SIGKILL)


# A client that holds each request for 1 s after its first token, so a sweep's probe sees its in-flight count rise and fall.
class _HoldsBrieflyClient(_ScriptedClient):
    # Streams one token, then answers after 1 s.
    async def process_request(
        self, data: InferenceAPIData, stage_id: int, scheduled_time: float, lora_adapter: Optional[str] = None
    ) -> None:
        notify_first_token()
        await asyncio.sleep(1.0)


# Polls condition every 0.01 s until it holds.
# Logs once what it still waits for after _WAIT_LOG_AFTER_SEC.
# Fails after _WAIT_TIMEOUT_SEC, naming what it waited for and for how long.
async def _wait_for(condition: Callable[[], bool], what: str) -> None:
    start = time.monotonic()
    logged = False
    while not condition():
        elapsed = time.monotonic() - start
        if elapsed > _WAIT_TIMEOUT_SEC:
            raise AssertionError(f"timed out waiting for {what} after {elapsed:.1f}s")
        if not logged and elapsed > _WAIT_LOG_AFTER_SEC:
            logger.warning("still waiting for %s after %.1fs", what, elapsed)
            logged = True
        await asyncio.sleep(0.01)


# A one-stage run with one worker, which is SIGKILLed after the first token of its first request.
# The stage's teardown respawns it, and the run ends with that stage.
# Expects the run's in-flight and streaming counts to read 0 once it returns, not the dead worker's request.
async def test_run_stops_counting_the_requests_of_a_killed_worker(tmp_path: object) -> None:
    api_config = APIConfig(type=APIType.Chat)
    datagen = MockDataGenerator(api_config, DataConfig(type=DataGenType.Mock), None)
    load_config = LoadConfig(
        type=LoadType.CONSTANT,
        stages=[StandardLoadStage(rate=4, duration=1)],
        num_workers=1,
        stage_teardown_grace_seconds=1.0,
    )
    loadgen = LoadGenerator(datagen, load_config)
    died_flag = os.path.join(str(tmp_path), "died")
    try:
        await asyncio.wait_for(loadgen.run(_DiesOnceClient(died_flag)), timeout=120)
        assert os.path.exists(died_flag), "the worker should have been killed mid-request"
        assert (loadgen.in_flight_requests(), loadgen.requests_by_phase()["streaming"]) == (0, 0)
    finally:
        await loadgen.stop()


# Of two workers, the survivor holds one request past its first token.
# The worker dead_id holds one, then is SIGKILLed mid-way through a second.
# Run once with dead_id 0 and once with 1, so clearing a slot other than the first is checked too.
# In flight and streaming then read 3, two of them the dead worker's.
# Respawning it drops its two and keeps the survivor's: both read 1, and the survivor is still alive.
# The replacement then counts a request of its own (2, 2), and once both end, both read 0, not -1.
@pytest.mark.parametrize("dead_id", [0, 1])
async def test_respawning_a_killed_worker_drops_only_its_own_requests(tmp_path: object, dead_id: int) -> None:
    survivor = 1 - dead_id
    api_config = APIConfig(type=APIType.Chat)
    datagen = MockDataGenerator(api_config, DataConfig(type=DataGenType.Mock), None)
    load_config = LoadConfig(type=LoadType.CONSTANT, stages=[StandardLoadStage(rate=1, duration=1)], num_workers=2)
    loadgen = LoadGenerator(datagen, load_config)
    slots = lg_module.RequestSlots(2)
    loadgen._request_slots = slots
    request_queue: RequestQueue[RequestQueueData] = RequestQueue(2)
    stop_signal = MP_CONTEXT.Event()
    request_phase = MP_CONTEXT.Event()
    request_phase.set()
    finished = MP_CONTEXT.Value("i", 0)
    release_flag = os.path.join(str(tmp_path), "release")
    client = _ScriptedClient(release_flag)
    loadgen.workers = [
        Worker(
            worker_id,
            client,
            request_queue.get_channel(worker_id),
            datagen,
            4,
            stop_signal,
            MP_CONTEXT.Event(),
            request_phase,
            finished,
            slots,
            MP_CONTEXT.Value("i", 0),
            None,
            base_seed=42,
            ready_event=MP_CONTEXT.Event(),
        )
        for worker_id in (0, 1)
    ]

    # Puts one chat request with the given message on the channel of worker_id, due now.
    def send(worker_id: int, content: str = "hold") -> None:
        request = ChatCompletionAPIData(messages=[ChatMessage(role="user", content=content)])
        request_queue.put(RequestQueueData(0, request, time.perf_counter(), None), worker_id)

    # Reads in flight and streaming from the slots directly.
    # requests_by_phase() clamps streaming to in flight, which would hide a streaming count left behind.
    def counts() -> tuple[int, int]:
        return slots.in_flight(), slots.streaming()

    try:
        for worker in loadgen.workers:
            worker.start()
        await loadgen._await_workers_ready()
        send(dead_id)
        send(survivor)
        await _wait_for(lambda: counts() == (2, 2), "one streaming request on each worker")

        dead = loadgen.workers[dead_id]
        send(dead_id, _DIE)
        await _wait_for(lambda: dead.exitcode is not None, f"worker {dead_id} to die from its request")
        assert dead.exitcode == -signal.SIGKILL
        # The kill skips the finally of both of the dead worker's requests, so they still count.
        assert counts() == (3, 3)

        replacement = loadgen._respawn_worker(dead, request_channel=request_queue.replace_channel(dead_id))
        loadgen.workers[dead_id] = replacement
        assert counts() == (1, 1)
        assert (loadgen.in_flight_requests(), loadgen.requests_by_phase()["streaming"]) == (1, 1)
        assert loadgen.workers[survivor].is_alive(), f"worker {survivor} must still hold its request"

        replacement.start()
        await loadgen._await_workers_ready([replacement])
        send(dead_id)
        await _wait_for(lambda: counts() == (2, 2), "the replacement's request")

        with open(release_flag, "w") as f:
            f.write("release\n")
        await _wait_for(lambda: finished.value == 2, "both held requests to finish")
        assert counts() == (0, 0)
    finally:
        stop_signal.set()
        for worker in loadgen.workers:
            # A replacement is unstarted when an assertion before its start() failed.
            if worker.pid is None:
                continue
            logger.info("waiting up to 5 s for worker %d to stop", worker.id)
            worker.join(timeout=5.0)
            if worker.is_alive():
                logger.warning("worker %d did not stop within 5 s; killing it", worker.id)
                worker.kill()
                worker.join(timeout=5.0)


# A one-stage run with one worker, whose request stays open past its first token until the release flag exists.
# Expects in_flight_requests() and requests_by_phase()["streaming"] to count that request while the run is going.
# Once it is released and the run returns, both read 0.
async def test_run_counts_a_held_request_as_in_flight_and_streaming(tmp_path: object) -> None:
    api_config = APIConfig(type=APIType.Chat)
    datagen = MockDataGenerator(api_config, DataConfig(type=DataGenType.Mock), None)
    load_config = LoadConfig(
        type=LoadType.CONSTANT,
        stages=[StandardLoadStage(rate=1, duration=1)],
        num_workers=1,
        stage_teardown_grace_seconds=60.0,
    )
    loadgen = LoadGenerator(datagen, load_config)
    release_flag = os.path.join(str(tmp_path), "release")
    run = asyncio.get_running_loop().create_task(loadgen.run(_ScriptedClient(release_flag)))
    try:
        await _wait_for(
            lambda: loadgen.in_flight_requests() >= 1 and loadgen.requests_by_phase()["streaming"] >= 1,
            "the held request to count as in flight and streaming",
        )
        assert not run.done(), "the run should still be waiting on the held request"
    finally:
        try:
            with open(release_flag, "w") as f:
                f.write("release\n")
            await asyncio.wait_for(run, timeout=120)
        finally:
            await loadgen.stop()
    assert (loadgen.in_flight_requests(), loadgen.requests_by_phase()["streaming"]) == (0, 0)


# A sweep over num_workers workers, with a linear plan of 4 stages from a probe of 8 requests.
# Its saturation is the given percentile of the sampled rates, and its probe times out after timeout seconds.
def _sweep_loadgen(num_workers: int, saturation_percentile: float = 95, timeout: float = 60.0) -> LoadGenerator:
    api_config = APIConfig(type=APIType.Chat)
    datagen = MockDataGenerator(api_config, DataConfig(type=DataGenType.Mock), None)
    sweep = SweepConfig(
        type=StageGenType.LINEAR,
        num_requests=8,
        timeout=timeout,
        num_stages=4,
        stage_duration=1,
        saturation_percentile=saturation_percentile,
    )
    load_config = LoadConfig(type=LoadType.CONSTANT, stages=[], sweep=sweep, num_workers=num_workers)
    return LoadGenerator(datagen, load_config)


# Runs loadgen.preprocess on slots with the probe stage stubbed out and a fake clock, and returns the planned stage rates.
# The fake clock starts at 100 s, so the probe's deadline is 100 s plus the sweep timeout.
# Each of the sampler's sleeps moves the clock by 0.5 s and runs the next of steps, so the next sample reads what it left.
# The probe returns once the sampler has slept once more than there are steps, so it has read every count.
# It logs once after 1 s of real time how far the sampler got, and fails after 10 s naming that progress.
async def _sweep_stage_rates(
    loadgen: LoadGenerator, slots: "lg_module.RequestSlots", steps: List[Callable[[], None]], tmp_path: object
) -> List[Union[float, str, None]]:
    pending = list(steps)
    clock = [100.0]
    sleeps = [0]

    # Moves the fake clock by the sampler's interval and runs the next step.
    async def sampler_sleep(seconds: float) -> None:
        sleeps[0] += 1
        clock[0] += seconds
        if pending:
            pending.pop(0)()
        await asyncio.sleep(0)

    # Stands in for the probe stage and returns once the sampler has read the count left by the last step.
    async def probe_stage(*args: object, **kwargs: object) -> None:
        start = time.monotonic()
        logged = False
        while sleeps[0] <= len(steps):
            elapsed = time.monotonic() - start
            if elapsed > 10.0:
                raise AssertionError(f"the sampler slept {sleeps[0]} of {len(steps) + 1} times in {elapsed:.1f}s")
            if not logged and elapsed > 1.0:
                logger.warning(
                    "still waiting for the sampler: %d of %d sleeps after %.1fs", sleeps[0], len(steps) + 1, elapsed
                )
                logged = True
            await asyncio.sleep(0.01)

    with (
        patch.object(lg_module, "sleep", sampler_sleep),
        patch.object(time, "perf_counter", lambda: clock[0]),
        patch.object(loadgen, "run_stage", probe_stage),
    ):
        await loadgen.preprocess(
            _ScriptedClient(os.path.join(str(tmp_path), "release")),
            RequestQueue(1),
            slots,
            MP_CONTEXT.Value("i", 0),
            MP_CONTEXT.Value("i", 0),
            MP_CONTEXT.Event(),
            MP_CONTEXT.Event(),
        )
    return [stage.rate for stage in loadgen.stages if isinstance(stage, StandardLoadStage)]


# Sweep preprocessing on one worker, whose slot the sampler reads at 8, 6, 4, 2 and 0, 0.5 s apart.
# Expects a saturation of 4 requests/s, from the drop of 2 per 0.5 s, and linear stages at rates 1, 2, 3 and 4.
async def test_sweep_derives_its_stages_from_the_in_flight_samples(tmp_path: object) -> None:
    loadgen = _sweep_loadgen(1)
    slots = lg_module.RequestSlots(1)
    slots.add_in_flight(0, 8)
    steps: List[Callable[[], None]] = [lambda: slots.add_in_flight(0, -2)] * 4
    assert await _sweep_stage_rates(loadgen, slots, steps, tmp_path) == [1.0, 2.0, 3.0, 4.0]


# Sweep preprocessing on one worker with a 2 s timeout, taking the fastest sampled rate as saturation.
# Before the deadline the sampler reads in flight at 10, 8, 6 and 4, 0.5 s apart.
# At the deadline it reads 0, then 8 and 0 after it, so the two late drops come at 8 and 16 requests/s.
# Expects only the drops of 2 before the deadline to count, so saturation is 4 requests/s.
# The stages are then linear at rates 1, 2, 3 and 4.
async def test_sweep_leaves_out_the_samples_from_its_timeout_on(tmp_path: object) -> None:
    loadgen = _sweep_loadgen(1, saturation_percentile=100, timeout=2.0)
    slots = lg_module.RequestSlots(1)
    slots.add_in_flight(0, 10)
    deltas = [-2, -2, -2, -4, 8, -8]
    steps: List[Callable[[], None]] = [partial(slots.add_in_flight, 0, delta) for delta in deltas]
    assert await _sweep_stage_rates(loadgen, slots, steps, tmp_path) == [1.0, 2.0, 3.0, 4.0]


# A full run() with a sweep on two workers, whose probe sends 40 requests over 5 s and holds each for 1 s.
# Expects the sweep to plan 2 linear stages from the workers' in-flight counts, starting at 1 request/s.
# Each drop the sampler counts is at least 1 request in 0.5 s, so the last stage is at least 2 requests/s.
# Sampling counts the workers do not write would read 0 throughout, and the sweep would refuse and plan no stage.
async def test_sweep_through_run_plans_its_stages_from_the_workers_counts(tmp_path: object) -> None:
    api_config = APIConfig(type=APIType.Chat)
    datagen = MockDataGenerator(api_config, DataConfig(type=DataGenType.Mock), None)
    sweep = SweepConfig(type=StageGenType.LINEAR, num_requests=40, timeout=30.0, num_stages=2, stage_duration=1)
    load_config = LoadConfig(type=LoadType.CONSTANT, stages=[], sweep=sweep, num_workers=2)
    loadgen = LoadGenerator(datagen, load_config)
    try:
        await asyncio.wait_for(loadgen.run(_HoldsBrieflyClient(os.path.join(str(tmp_path), "release"))), timeout=120)
    finally:
        await loadgen.stop()
    rates = [stage.rate for stage in loadgen.stages if isinstance(stage, StandardLoadStage)]
    assert len(rates) == 2, f"the sweep planned {rates}"
    assert rates[0] == 1.0
    assert isinstance(rates[1], float) and rates[1] >= 2.0, f"the sweep planned {rates}"


# Sweep preprocessing on two workers, taking the fastest sampled rate as saturation.
# The survivor finishes 2 requests in each of the first three 0.5 s intervals and 4 in the last.
# The worker dead_id dies holding 4, and the respawn clears its slot in the third interval.
# Run once with dead_id 0 and once with 1, so clearing a slot other than the first is checked too.
# The sampler reads in flight at 14, 12, 10, then 4 and 0.
# Expects the drop of 6 across the respawn to be left out, and the later drop of 4 kept.
# Saturation is then 8 requests/s, and the stages are linear at rates 1, 3.33, 5.67 and 8.
# Counting the drop across the respawn as finished requests would make it 12 requests/s instead.
@pytest.mark.parametrize("dead_id", [0, 1])
async def test_sweep_leaves_out_the_drop_from_clearing_a_dead_workers_slot(tmp_path: object, dead_id: int) -> None:
    survivor = 1 - dead_id
    loadgen = _sweep_loadgen(2, saturation_percentile=100)
    slots = lg_module.RequestSlots(2)
    slots.add_in_flight(dead_id, 4)
    slots.add_in_flight(survivor, 10)
    dead = Worker(
        dead_id,
        _ScriptedClient(os.path.join(str(tmp_path), "release")),
        RequestQueue[RequestQueueData](2).get_channel(dead_id),
        loadgen.datagen,
        4,
        MP_CONTEXT.Event(),
        MP_CONTEXT.Event(),
        MP_CONTEXT.Event(),
        MP_CONTEXT.Value("i", 0),
        slots,
        MP_CONTEXT.Value("i", 0),
        None,
        base_seed=42,
        ready_event=MP_CONTEXT.Event(),
    )

    # Clears the dead worker's slot the way the stage teardown does, through the real respawn, and lets the survivor finish 2.
    def respawn_dead_worker() -> None:
        loadgen._respawn_worker(dead)
        slots.add_in_flight(survivor, -2)

    # Lets the survivor finish 2 requests.
    def finish_two() -> None:
        slots.add_in_flight(survivor, -2)

    # Lets the survivor finish its last 4 requests.
    def finish_four() -> None:
        slots.add_in_flight(survivor, -4)

    steps = [finish_two, finish_two, respawn_dead_worker, finish_four]
    assert await _sweep_stage_rates(loadgen, slots, steps, tmp_path) == [1.0, 3.33, 5.67, 8.0]
    assert slots.in_flight() == 0


# Puts one request in worker 0's slot as a marker and sets updated, then raises and lowers the slot forever.
# From the marker on the slot reads 1 or 2, so the parent can tell the child really wrote to it.
# Runs in a forkserver child, so it is defined at module level.
def _update_slot_forever(slots: "lg_module.RequestSlots", updated: SyncEvent) -> None:
    slots.add_in_flight(0, 1)
    updated.set()
    while True:
        slots.add_in_flight(0, 1)
        slots.add_in_flight(0, -1)


# Reads in flight on a daemon thread and returns it, or None if the read has not returned within 2 s.
# Logs before it waits, and logs the time waited if the read did not return.
def _in_flight_within_2s(slots: "lg_module.RequestSlots") -> Optional[int]:
    result: List[int] = []
    reader = threading.Thread(target=lambda: result.append(slots.in_flight()), daemon=True)
    logger.info("reading the slots on a thread, waiting up to 2 s")
    start = time.monotonic()
    reader.start()
    reader.join(2.0)
    if not result:
        logger.error("reading the slots had not returned after %.1fs", time.monotonic() - start)
        return None
    return result[0]


# The slots hold no lock, so a worker killed in the middle of an update cannot leave one taken for every later reader.
# Expects the slot storage to offer no get_lock().
# Then 5 times, a child confirms it wrote to worker 0's slot, keeps updating it in a tight loop, and is SIGKILLed.
# After each kill the parent's read returns 1 or 2 within 2 s.
def test_request_slots_hold_no_lock_a_killed_writer_could_leave_taken() -> None:
    slots = lg_module.RequestSlots(1)
    assert not hasattr(slots._counts, "get_lock"), "the slots must not carry a cross-process lock"

    for kill in range(1, 6):
        updated = MP_CONTEXT.Event()
        writer = MP_CONTEXT.Process(target=_update_slot_forever, args=(slots, updated), daemon=True)
        writer.start()
        logger.info("waiting up to 10 s for writer %d to write to the slots", kill)
        start = time.monotonic()
        if not updated.wait(10.0):
            writer.kill()
            writer.join(5.0)
            raise AssertionError(f"writer {kill} had not written to the slots after {time.monotonic() - start:.1f}s")
        # Lets the writer into its update loop, so the kill can land in the middle of an update.
        time.sleep(0.05)
        assert writer.pid is not None
        os.kill(writer.pid, signal.SIGKILL)
        logger.info("waiting up to 5 s for writer %d to exit after SIGKILL", kill)
        start = time.monotonic()
        writer.join(5.0)
        assert writer.exitcode == -signal.SIGKILL, (
            f"writer {kill} had not exited {time.monotonic() - start:.1f}s after SIGKILL"
        )
        value = _in_flight_within_2s(slots)
        assert value is not None, f"reading the slots blocked after kill {kill}"
        assert value in (1, 2), f"writer {kill} left in flight at {value}, without the marker it writes first"
        slots.clear(0)
