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
"""Unit tests for _wait_until, the wait both dispatch paths use before sending a request."""

import asyncio
import inspect
import logging
import sys
import time
import unittest
from typing import Awaitable, List
from unittest.mock import MagicMock, patch

import pytest

from inference_perf.loadgen import load_generator
from inference_perf.loadgen.load_generator import _wait_until

# Upper bound on fake sleeps in one call; reaching it means the wait loop is spinning.
_SPIN_LIMIT = 20


# A log handler that appends every record it gets to records, for example one DEBUG record per logged wait.
class _ListHandler(logging.Handler):
    # Handles every level and appends to the given list.
    def __init__(self, records: List[logging.LogRecord]) -> None:
        super().__init__(logging.DEBUG)
        self.records = records

    # Appends the record as it is.
    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)


class TestWaitUntil(unittest.IsolatedAsyncioTestCase):
    # Replaces the module's time.perf_counter with a fake clock that starts at 0.0 and moves only when a test moves it.
    def setUp(self) -> None:
        self.clock = [0.0]
        self.delays: List[float] = []
        fake_time = MagicMock(wraps=time)
        fake_time.perf_counter.side_effect = lambda: self.clock[0]
        time_patch = patch.object(load_generator, "time", fake_time)
        time_patch.start()
        self.addCleanup(time_patch.stop)

    # Records each delay and advances the fake clock by 5 ms less than asked on the first call, the full delay after.
    async def _early_then_on_time(self, delay: float) -> None:
        self.clock[0] += delay - 0.005 if not self.delays else delay
        self.delays.append(delay)

    # Records each delay and advances the fake clock as uvloop's call_later does: round(delay * 1000) whole
    # milliseconds, so a delay of 0.5 ms or less runs at once without moving the clock.
    async def _uvloop_rounded(self, delay: float) -> None:
        self.delays.append(delay)
        if len(self.delays) >= _SPIN_LIMIT:
            self.fail(f"wait loop spun: {len(self.delays)} sleeps")
        self.clock[0] += round(delay * 1000) / 1000

    # Deadline 0.1 with the clock at 0.0 and no cancel event; the first sleep wakes 5 ms early.
    # Expects True after two sleeps, with the clock at or past 0.1.
    async def test_early_wake_sleeps_again_until_deadline(self) -> None:
        with patch.object(load_generator, "sleep", self._early_then_on_time):
            self.assertTrue(await _wait_until(0.1))
        self.assertEqual(len(self.delays), 2)
        self.assertGreaterEqual(self.clock[0], 0.1)

    # Deadline 0.0003 with the clock at 0.0, under a sleep that rounds delays as uvloop does.
    # Expects one sleep of 1 ms and True, instead of zero-length sleeps that never move the clock.
    async def test_sub_half_millisecond_wait_is_rounded_up_to_one_millisecond(self) -> None:
        with patch.object(load_generator, "sleep", self._uvloop_rounded):
            self.assertTrue(await _wait_until(0.0003))
        self.assertEqual(self.delays, [0.001])
        self.assertGreaterEqual(self.clock[0], 0.0003)

    # Deadline 0.1 with an unset cancel event; the first timed wait wakes 5 ms early.
    # Expects True after two timed waits, with the clock at or past 0.1.
    async def test_early_wake_with_cancel_event_waits_again_until_deadline(self) -> None:
        cancel = asyncio.Event()

        # Times out every wait on the cancel event, advancing the fake clock like _early_then_on_time.
        async def fake_wait_for(awaitable: Awaitable[object], timeout: float) -> object:
            if inspect.iscoroutine(awaitable):
                awaitable.close()
            await self._early_then_on_time(timeout)
            raise asyncio.TimeoutError

        with patch.object(load_generator, "wait_for", fake_wait_for):
            self.assertTrue(await _wait_until(0.1, cancel))
        self.assertEqual(len(self.delays), 2)
        self.assertGreaterEqual(self.clock[0], 0.1)

    # Deadline 0.1; the first timed wait wakes 5 ms early and the cancel event is set before the second wait.
    # Expects False from the second wait, without waiting out the deadline.
    async def test_cancel_event_set_during_rewait_returns_false(self) -> None:
        cancel = asyncio.Event()
        real_wait_for = asyncio.wait_for

        # Times out the first wait early and sets the cancel event; later waits run for real.
        async def fake_wait_for(awaitable: Awaitable[object], timeout: float) -> object:
            self.delays.append(timeout)
            if len(self.delays) > 1:
                return await real_wait_for(awaitable, timeout=timeout)
            if inspect.iscoroutine(awaitable):
                awaitable.close()
            self.clock[0] += timeout - 0.005
            cancel.set()
            raise asyncio.TimeoutError

        with patch.object(load_generator, "wait_for", fake_wait_for):
            self.assertFalse(await _wait_until(0.1, cancel))
        self.assertEqual(len(self.delays), 2)
        self.assertLess(self.clock[0], 0.1)

    # Deadline 3600 on the fake clock, once with an unset cancel event and once without one; the task is cancelled
    # while it waits.
    # Expects the cancellation to end the call within 1 s instead of being taken for an early wake.
    async def test_task_cancellation_propagates_out_of_the_wait(self) -> None:
        for cancel in (asyncio.Event(), None):
            task = asyncio.ensure_future(_wait_until(3600.0, cancel))
            for _ in range(5):
                await asyncio.sleep(0)
            task.cancel()
            done, _ = await asyncio.wait({task}, timeout=1.0)
            if not done:
                # A wait that swallowed the cancellation is still looping; move the clock past its deadline to end it.
                self.clock[0] = 7200.0
                task.cancel()
                await asyncio.wait({task}, timeout=1.0)
            self.assertIn(task, done, f"cancellation was swallowed (cancel_event={cancel!r})")
            self.assertTrue(task.cancelled())

    # Deadline 150 s with the clock at 0.0 and sleeps that wake on time.
    # Expects sleeps of 60, 60 and 30 s, with a debug line before each one saying 150.0s, 90.0s and 30.0s remain.
    async def test_long_wait_logs_remaining_time_every_interval(self) -> None:
        logged_before_sleep: List[int] = []

        # Records each delay and how many lines were logged before it started, then advances the fake clock by it.
        async def on_time(delay: float) -> None:
            self.delays.append(delay)
            logged_before_sleep.append(len(logs.records))
            self.clock[0] += delay

        with (
            patch.object(load_generator, "sleep", on_time),
            self.assertLogs(load_generator.logger, level="DEBUG") as logs,
        ):
            self.assertTrue(await _wait_until(150.0))
        self.assertEqual(self.delays, [60.0, 60.0, 30.0])
        self.assertEqual(logged_before_sleep, [1, 2, 3])
        self.assertEqual(
            [r.getMessage() for r in logs.records],
            [
                "waiting 150.0s more for a request's scheduled time",
                "waiting 90.0s more for a request's scheduled time",
                "waiting 30.0s more for a request's scheduled time",
            ],
        )

    # Deadlines 1.0 s and 2.0 s with the clock at 0.0, once through sleep and once through a cancel event; waits wake on time.
    # Expects no debug line for the 1.0 s wait, and one line saying 2.0s remain, logged before the 2.0 s wait starts.
    async def test_wait_over_one_second_logs_before_waiting(self) -> None:
        for use_event in (False, True):
            for deadline, expected in ((1.0, []), (2.0, ["waiting 2.0s more for a request's scheduled time"])):
                with self.subTest(use_event=use_event, deadline=deadline):
                    self.clock[0] = 0.0
                    messages, logged_before_wait = await self._wait_and_collect_logs(deadline, use_event)
                    self.assertEqual(messages, expected)
                    self.assertEqual(logged_before_wait, [len(expected)])

    # Runs _wait_until(deadline) with waits that wake on time, through sleep or, with use_event, a cancel event.
    # Returns the debug messages logged and, for each wait, how many had been logged before it started; e.g. ([], [0]).
    async def _wait_and_collect_logs(self, deadline: float, use_event: bool) -> tuple[List[str], List[int]]:
        logged_before_wait: List[int] = []
        records: List[logging.LogRecord] = []
        handler = _ListHandler(records)

        # Records how many lines were logged before the wait started, then advances the fake clock by it.
        async def on_time(delay: float) -> None:
            logged_before_wait.append(len(records))
            self.clock[0] += delay

        # Times out the wait on the cancel event the same way, after on_time.
        async def on_time_wait_for(awaitable: Awaitable[object], timeout: float) -> object:
            if inspect.iscoroutine(awaitable):
                awaitable.close()
            await on_time(timeout)
            raise asyncio.TimeoutError

        old_level = load_generator.logger.level
        load_generator.logger.addHandler(handler)
        load_generator.logger.setLevel(logging.DEBUG)
        try:
            with (
                patch.object(load_generator, "sleep", on_time),
                patch.object(load_generator, "wait_for", on_time_wait_for),
            ):
                self.assertTrue(await _wait_until(deadline, asyncio.Event() if use_event else None))
        finally:
            load_generator.logger.removeHandler(handler)
            load_generator.logger.setLevel(old_level)
        return [r.getMessage() for r in records], logged_before_wait

    # Deadline 0.5 with the clock already at 1.0 and the cancel event set.
    # Expects True at once: a request whose time has come is not dropped here, and nothing waits.
    async def test_past_deadline_returns_true_without_waiting(self) -> None:
        self.clock[0] = 1.0
        cancel = asyncio.Event()
        cancel.set()
        sleep_mock = MagicMock()
        wait_for_mock = MagicMock()
        with patch.object(load_generator, "sleep", sleep_mock), patch.object(load_generator, "wait_for", wait_for_mock):
            self.assertTrue(await _wait_until(0.5, cancel))
        sleep_mock.assert_not_called()
        wait_for_mock.assert_not_called()


# Under a real uvloop loop: 20 deadlines 0.3 ms ahead and 20 deadlines 2.0 to 3.9 ms ahead, half with a cancel event.
# Expects every call to return at or after its deadline after at most 2 timer wakes.
# Without the millisecond rounding, a wait under 0.5 ms runs at once in uvloop and spins dozens of times.
@pytest.mark.skipif(sys.platform == "win32", reason="uvloop does not support Windows")
def test_real_uvloop_never_returns_early_and_does_not_spin() -> None:
    import uvloop

    real_sleep = asyncio.sleep
    real_wait_for = asyncio.wait_for

    # Runs the 40 waits and returns one line per call that returned early, returned False or woke more than twice.
    async def run() -> List[str]:
        failures: List[str] = []
        wakes = [0]

        # Counts each timer wake around the real sleep.
        async def counting_sleep(delay: float) -> None:
            wakes[0] += 1
            await real_sleep(delay)

        # Counts each timer wake around the real wait_for.
        async def counting_wait_for(awaitable: Awaitable[object], timeout: float) -> object:
            wakes[0] += 1
            return await real_wait_for(awaitable, timeout=timeout)

        with (
            patch.object(load_generator, "sleep", counting_sleep),
            patch.object(load_generator, "wait_for", counting_wait_for),
        ):
            for i in range(40):
                ahead = 0.0003 if i < 20 else 0.002 + (i - 20) * 0.0001
                cancel = asyncio.Event() if i % 2 else None
                wakes[0] = 0
                deadline = time.perf_counter() + ahead
                result = await _wait_until(deadline, cancel)
                now = time.perf_counter()
                if not result or now < deadline or wakes[0] > 2:
                    failures.append(f"ahead={ahead:.4f} result={result} early={now < deadline} wakes={wakes[0]}")
        return failures

    assert uvloop.run(run()) == []


if __name__ == "__main__":
    unittest.main()
