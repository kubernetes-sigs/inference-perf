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
"""Unit tests for the progress log of the wait on worker startup (#1149)."""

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
# Installed as the module's time.monotonic and sleep, so no outcome depends on the real scheduler.
class _FakeClock:
    # Starts at 0 s with no sleeps recorded.
    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps = 0

    # Returns the fake time, for example 1.05 after 21 sleeps of 0.05 s.
    def monotonic(self) -> float:
        return self.now

    # Advances the fake time by the requested seconds at once and counts the sleep.
    async def sleep(self, seconds: float) -> None:
        self.now += seconds
        self.sleeps += 1


# Replaces the load generator module's time source and sleep with a fake clock for one test.
def _install_fake_clock(monkeypatch: pytest.MonkeyPatch) -> _FakeClock:
    clock = _FakeClock()
    monkeypatch.setattr(lg_module, "time", SimpleNamespace(monotonic=clock.monotonic))
    monkeypatch.setattr(lg_module, "sleep", clock.sleep)
    return clock


# A LoadGenerator whose workers are the given stubs; nothing is started.
def _loadgen_with(workers: List[Worker]) -> LoadGenerator:
    api_config = APIConfig(type=APIType.Completion)
    datagen = MockDataGenerator(api_config, DataConfig(type=DataGenType.Mock), None)
    load_config = LoadConfig(type=LoadType.CONSTANT, stages=[StandardLoadStage(rate=1, duration=1)], num_workers=len(workers))
    loadgen = LoadGenerator(datagen, load_config)
    loadgen.workers = workers
    return loadgen


# A live worker stub that is still starting until the fake clock reaches ready_at seconds, then reports it is ready.
def _worker_ready_at(clock: _FakeClock, ready_at: float) -> Worker:
    worker = Mock(spec=Worker)
    worker.exitcode = None
    worker.ready_event = Mock()
    worker.ready_event.is_set.side_effect = lambda: clock.now >= ready_at
    return worker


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


# One worker ready at once and two ready at 3 s on a fake clock, polled every 0.05 s, so about 40 polls pass the 1 s threshold.
# Exactly one INFO line names 2 of 3 workers, and nothing warns.
async def test_logs_once_while_waiting_past_a_second(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    clock = _install_fake_clock(monkeypatch)
    loadgen = _loadgen_with([_worker_ready_at(clock, 0.0), _worker_ready_at(clock, 3.0), _worker_ready_at(clock, 3.0)])
    stamps = _ClockStampHandler(clock)
    lg_module.logger.addHandler(stamps)
    try:
        with caplog.at_level(logging.INFO):
            await loadgen._await_workers_ready()
    finally:
        lg_module.logger.removeHandler(stamps)
    assert _info_messages(caplog) == ["Waiting for 2 of 3 worker(s) to start"]
    assert "did not become ready" not in caplog.text
    # The line fired at the first poll past 1 s on the fake clock, not before it and not much later.
    assert len(stamps.info_times) == 1
    assert 1.0 <= stamps.info_times[0] <= 1.0 + 0.05 + 1e-6
    # The wait kept polling past the threshold until the workers were ready at 3 s.
    assert clock.now >= 3.0
    assert clock.sleeps >= 60


# A worker ready at 0.3 s on a fake clock, under the 1 s threshold: the wait logs no INFO line.
async def test_logs_nothing_when_workers_start_within_a_second(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    clock = _install_fake_clock(monkeypatch)
    loadgen = _loadgen_with([_worker_ready_at(clock, 0.3)])
    with caplog.at_level(logging.INFO):
        await loadgen._await_workers_ready()
    assert _info_messages(caplog) == []
    # The wait polled until the worker was ready, rather than returning early.
    assert 0.3 <= clock.now < 1.0


# A respawned worker passed in explicitly, ready at 2 s: the line counts only the watched list, not every worker.
async def test_counts_only_the_watched_workers(monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    clock = _install_fake_clock(monkeypatch)
    replacement = _worker_ready_at(clock, 2.0)
    loadgen = _loadgen_with([_worker_ready_at(clock, 0.0), replacement])
    with caplog.at_level(logging.INFO):
        await loadgen._await_workers_ready([replacement])
    assert _info_messages(caplog) == ["Waiting for 1 of 1 worker(s) to start"]


# A worker that never starts, with a 2 s timeout: one INFO line at 1 s, then the timeout warning, and no second INFO line.
async def test_logs_once_then_warns_at_the_timeout(monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    clock = _install_fake_clock(monkeypatch)
    monkeypatch.setattr(lg_module, "WORKER_STARTUP_TIMEOUT_SEC", 2.0)
    loadgen = _loadgen_with([_worker_ready_at(clock, float("inf"))])
    with caplog.at_level(logging.INFO):
        await loadgen._await_workers_ready()
    assert _info_messages(caplog) == ["Waiting for 1 of 1 worker(s) to start"]
    assert "1 of 1 workers did not become ready within 2.0s" in caplog.text
