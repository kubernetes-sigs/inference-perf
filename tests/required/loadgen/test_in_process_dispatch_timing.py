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
"""Tests that the in-process run() path never sends a request before its scheduled time."""

import unittest
from typing import List, Optional
from unittest.mock import MagicMock, patch

from inference_perf.apis import InferenceAPIData
from inference_perf.client.modelserver import MockModelServerClient
from inference_perf.config import APIConfig, APIType, LoadConfig, LoadType, StandardLoadStage
from inference_perf.datagen import DataGenerator
from inference_perf.loadgen.load_generator import LoadGenerator
from inference_perf.metrics.request_collector.local import LocalRequestMetricCollector


class _ClockClient(MockModelServerClient):
    """Client double that records the fake clock and the scheduled time of every request it receives."""

    # Reads the time from clock[0], the fake clock the test advances, and starts with no calls.
    def __init__(self, clock: List[float]) -> None:
        super().__init__(LocalRequestMetricCollector(), APIConfig(type=APIType.Completion), mock_latency=0)
        self.clock = clock
        self.calls: List[tuple[float, float]] = []

    # Appends (fake clock now, scheduled_time) for each request and sends nothing.
    async def process_request(
        self, data: InferenceAPIData, stage_id: int, scheduled_time: float, lora_adapter: Optional[str] = None
    ) -> None:
        self.calls.append((self.clock[0], scheduled_time))


class TestInProcessDispatchTiming(unittest.IsolatedAsyncioTestCase):
    # One stage of one request scheduled 100 ms after the stage starts at 0.0 on a fake clock, with num_workers=0.
    # The first sleep wakes 5 ms before its delay, the second one on time, as a coarse timer can.
    # Expects two sleeps and the client called at 0.1 or later, never before it.
    async def test_early_sleep_wake_does_not_dispatch_before_scheduled_time(self) -> None:
        datagen = MagicMock(spec=DataGenerator)
        datagen.is_preferred_worker_requested.return_value = False
        data = MagicMock(spec=InferenceAPIData)
        data.preferred_worker_id = -1
        datagen.get_data.return_value = [data]
        load_config = LoadConfig(
            type=LoadType.CONSTANT,
            stages=[StandardLoadStage(rate=1.0, duration=1)],
            num_workers=0,
            worker_max_concurrency=10,
        )
        with patch("inference_perf.loadgen.load_generator.get_circuit_breaker"):
            load_generator = LoadGenerator(datagen, load_config)

        timer = MagicMock()
        timer.start_timer.side_effect = lambda start_time: iter([start_time + 0.1])
        clock = [0.0]
        delays: List[float] = []

        # Advances the fake clock by 5 ms less than asked on the first call and by the full delay after that.
        async def early_sleep(delay: float) -> None:
            clock[0] += delay - 0.005 if not delays else delay
            delays.append(delay)

        client = _ClockClient(clock)
        with (
            patch.object(load_generator, "get_timer", return_value=timer),
            patch("inference_perf.loadgen.load_generator.time.perf_counter", side_effect=lambda: clock[0]),
            patch("inference_perf.loadgen.load_generator.sleep", early_sleep),
        ):
            await load_generator.run(client)

        self.assertEqual(len(client.calls), 1)
        called_at, scheduled_time = client.calls[0]
        self.assertEqual(scheduled_time, 0.1)
        self.assertGreaterEqual(called_at, scheduled_time, "request reached the client before its scheduled time")
        self.assertEqual(len(delays), 2)


if __name__ == "__main__":
    unittest.main()
