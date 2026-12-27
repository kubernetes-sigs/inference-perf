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
"""Unit tests for the progress log of the stage-teardown wait at the stage boundary (#1150)."""

import logging
from types import SimpleNamespace
from typing import List
from unittest.mock import Mock

import pytest

import inference_perf.loadgen.load_generator as lg_module
from inference_perf.config import APIConfig, APIType, DataConfig, DataGenType, LoadConfig, LoadType, StandardLoadStage
from inference_perf.datagen import MockDataGenerator
from inference_perf.loadgen.load_generator import LoadGenerator, Worker


# A clock that starts at 0 s and moves only when the wait sleeps, by exactly the requested time.
# Installed as the module's time.perf_counter and sleep, so no outcome depends on the real scheduler.
class _FakeClock:
    # Starts at 0 s with no sleeps recorded.
    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps = 0

    # Returns the fake time, for example 1.0 after 4 sleeps of 0.25 s.
    def perf_counter(self) -> float:
        return self.now

    # Advances the fake time by the requested seconds at once and counts the sleep.
    async def sleep(self, seconds: float) -> None:
        self.now += seconds
        self.sleeps += 1


# Replaces the load generator module's time source and sleep with a fake clock for one test.
def _install_fake_clock(monkeypatch: pytest.MonkeyPatch) -> _FakeClock:
    clock = _FakeClock()
    monkeypatch.setattr(lg_module, "time", SimpleNamespace(perf_counter=clock.perf_counter))
    monkeypatch.setattr(lg_module, "sleep", clock.sleep)
    return clock


# A LoadGenerator whose workers are the given stubs and whose teardown grace is grace seconds; nothing is started.
def _loadgen_with(workers: List[Worker], grace: float) -> LoadGenerator:
    api_config = APIConfig(type=APIType.Completion)
    datagen = MockDataGenerator(api_config, DataConfig(type=DataGenType.Mock), None)
    load_config = LoadConfig(
        type=LoadType.CONSTANT,
        stages=[StandardLoadStage(rate=1, duration=1)],
        num_workers=len(workers),
        stage_teardown_grace_seconds=grace,
    )
    loadgen = LoadGenerator(datagen, load_config)
    loadgen.workers = workers
    return loadgen


# A live worker stub whose stage-done counter reaches the first boundary when the fake clock reaches done_at seconds.
def _worker_done_at(clock: _FakeClock, worker_id: int, done_at: float) -> Worker:
    worker = Mock(spec=Worker)
    worker.id = worker_id
    worker.exitcode = None
    worker.is_alive.return_value = True
    counter = Mock()
    counter.get_obj.side_effect = lambda: SimpleNamespace(value=1 if clock.now >= done_at else 0)
    worker.stage_done_counter = counter
    return worker


# A request queue stub with nothing left to drop.
def _empty_queue() -> Mock:
    queue = Mock()
    queue.drain.return_value = SimpleNamespace(removed=0, exact=True)
    queue.num_channels = 1
    return queue


# Runs the teardown of stage 0 with no cancel signal.
async def _teardown(loadgen: LoadGenerator) -> lg_module.TeardownResult:
    return await loadgen._teardown_stage(0, _empty_queue(), Mock(), None)


# A log handler that records the fake clock's time at each INFO record, to show when a line fired.
class _ClockStampHandler(logging.Handler):
    # Handles INFO and above, and starts with no recorded times.
    def __init__(self, clock: _FakeClock) -> None:
        super().__init__(logging.INFO)
        self.clock = clock
        self.info_times: List[float] = []

    # An INFO record logged at fake time 1.0 appends 1.0; a WARNING record appends nothing.
    def emit(self, record: logging.LogRecord) -> None:
        if record.levelno == logging.INFO:
            self.info_times.append(self.clock.now)


# The INFO messages the load generator logged during the test.
def _info_messages(caplog: pytest.LogCaptureFixture) -> List[str]:
    return [r.getMessage() for r in caplog.records if r.name == lg_module.__name__ and r.levelno == logging.INFO]


# One worker at the boundary at once and two at 5 s, with 30 s of grace plus the 15 s margin, polled every 0.25 s.
# Exactly one INFO line at the first poll past 1 s names 2 workers and 44 s left, and the stage ends clean.
async def test_logs_once_while_waiting_past_a_second(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    clock = _install_fake_clock(monkeypatch)
    loadgen = _loadgen_with(
        [_worker_done_at(clock, 0, 0.0), _worker_done_at(clock, 1, 5.0), _worker_done_at(clock, 2, 5.0)], grace=30.0
    )
    stamps = _ClockStampHandler(clock)
    lg_module.logger.addHandler(stamps)
    try:
        with caplog.at_level(logging.INFO):
            result = await _teardown(loadgen)
    finally:
        lg_module.logger.removeHandler(stamps)
    assert _info_messages(caplog) == [
        "Stage 0: waiting for 2 worker(s) to finish in-flight requests; forcing cancellation in 44s"
    ]
    assert "grace expired" not in caplog.text
    assert result.clean
    # The line fired at the first poll past 1 s on the fake clock, not before it and not much later.
    assert len(stamps.info_times) == 1
    assert 1.0 <= stamps.info_times[0] <= 1.0 + 0.25 + 1e-6
    # The wait kept polling past the threshold until the workers reached the boundary at 5 s.
    assert clock.now >= 5.0


# A worker at the boundary at 0.5 s, under the 1 s threshold: teardown logs no INFO line.
async def test_logs_nothing_when_workers_finish_within_a_second(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    clock = _install_fake_clock(monkeypatch)
    loadgen = _loadgen_with([_worker_done_at(clock, 0, 0.5)], grace=30.0)
    with caplog.at_level(logging.INFO):
        result = await _teardown(loadgen)
    assert _info_messages(caplog) == []
    assert result.clean
    # The wait polled until the worker reached the boundary, rather than returning early.
    assert 0.5 <= clock.now < 1.0


# A worker that reaches the boundary only after the force-stop, with no grace: the INFO line fires once, before the
# grace-expiry warning, and is not repeated while the force-reap window runs.
async def test_logs_once_before_the_grace_expires(monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    clock = _install_fake_clock(monkeypatch)
    monkeypatch.setattr(lg_module, "_TEARDOWN_MARGIN_SECONDS", 2.0)
    loadgen = _loadgen_with([_worker_done_at(clock, 0, 4.0)], grace=0.0)
    with caplog.at_level(logging.INFO):
        await _teardown(loadgen)
    assert _info_messages(caplog) == [
        "Stage 0: waiting for 1 worker(s) to finish in-flight requests; forcing cancellation in 1s"
    ]
    messages = [r.getMessage() for r in caplog.records if r.name == lg_module.__name__]
    assert messages.index(_info_messages(caplog)[0]) < next(i for i, m in enumerate(messages) if "grace expired" in m)
