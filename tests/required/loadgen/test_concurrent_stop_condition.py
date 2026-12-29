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
"""A concurrent stage ends at num_requests or at its stop_condition, whichever comes first.

Each test runs a whole load generator with real worker processes against a mock
server and reads what the stage recorded: how long its window was, how many
requests were answered or dropped, and why it ended.
"""

import time
from typing import Generator, List, Optional, Tuple, Union

import pytest

from inference_perf.apis import InferenceAPIData
from inference_perf.client.modelserver import MockModelServerClient
from inference_perf.client.server_metrics.base import StageRuntimeInfo
from inference_perf.config import (
    APIConfig,
    APIType,
    ConcurrentLoadStage,
    DataConfig,
    DataGenType,
    LoadConfig,
    LoadType,
    StandardLoadStage,
)
from inference_perf.datagen import MockDataGenerator
from inference_perf.loadgen.load_generator import LoadGenerator
from inference_perf.metrics.request_collector import MultiprocessRequestMetricCollector
from inference_perf.observability.context import StageContext

API = APIConfig(type=APIType.Chat)
# run_stage starts a stage's clock (t = 0) this long after its start_time
LEAD_IN_SEC = 1.0


# Keeps the stop reason each ended stage reports, read when the stage ends.
class _StopReasons:
    # Starts with no reasons.
    def __init__(self) -> None:
        self.reasons: List[Optional[str]] = []

    # Nothing to keep when a stage starts.
    def on_stage_start(self, context: StageContext) -> None:
        pass

    # Appends 'duration' for a stage its deadline ended, 'stop_condition' for one a measured term ended, and None for
    # one that ran out of requests.
    def on_stage_end(self, context: StageContext) -> None:
        self.reasons.append(context.stop_reason())


# A mock generator that takes `delay` seconds to build each request, as one that tokenizes every prompt does,
# and counts the requests it built.
class _SlowDataGenerator(MockDataGenerator):
    # E.g. delay=0.02 -> 50 requests a second.
    def __init__(self, delay: float) -> None:
        super().__init__(API, DataConfig(type=DataGenType.Mock), None)
        self.delay = delay
        self.built = 0

    # Yields the mock generator's requests, each one `delay` seconds after the last.
    def get_data(self) -> Generator[InferenceAPIData, None, None]:
        for data in super().get_data():
            time.sleep(self.delay)
            self.built += 1
            yield data


# One concurrent stage at 4 in flight, with rate and duration filled in the way main.py fills them before a run.
def _stage(num_requests: int, stop_condition: Optional[str]) -> ConcurrentLoadStage:
    stage = ConcurrentLoadStage(num_requests=num_requests, concurrency_level=4, stop_condition=stop_condition)
    stage.rate = num_requests
    stage.duration = 1
    return stage


# Runs `stages` on two workers against a mock server that answers in `mock_latency` seconds, or fails every request
# when `timeout` is shorter than that. Returns each stage's runtime info, how many results each recorded, and each
# stage's stop reason.
async def _run(
    stages: Union[List[ConcurrentLoadStage], List[StandardLoadStage]],
    *,
    load_type: LoadType = LoadType.CONCURRENT,
    hard_stop: bool = False,
    mock_latency: float = 0.05,
    timeout: Optional[float] = None,
    datagen: Optional[MockDataGenerator] = None,
) -> Tuple[List[StageRuntimeInfo], List[int], List[Optional[str]]]:
    load_config = LoadConfig(
        type=load_type,
        interval=0,
        stages=stages,
        num_workers=2,
        hard_stop=hard_stop,
        stage_teardown_grace_seconds=10.0,
    )
    observer = _StopReasons()
    loadgen = LoadGenerator(
        datagen or MockDataGenerator(API, DataConfig(type=DataGenType.Mock), None), load_config, stage_observer=observer
    )
    collector = MultiprocessRequestMetricCollector()
    collector.add_observer(loadgen.observe_result)
    client = MockModelServerClient(collector, API, timeout=timeout, mock_latency=mock_latency)
    try:
        async with collector.start():
            await loadgen.run(client)
        results = [sum(1 for m in collector.get_metrics() if m.stage_id == i) for i in range(len(stages))]
        return [loadgen.stage_runtime_info[i] for i in range(len(stages))], results, observer.reasons
    finally:
        await loadgen.stop()


# Seconds from the stage's t = 0 to the end of its window.
def _window(info: StageRuntimeInfo) -> float:
    return info.end_time - info.start_time - LEAD_IN_SEC


# Fails unless the answered and dropped requests add up to all `planned` ones, less at most the one request each of
# the two workers can be holding when the stage ends.
def _assert_all_accounted_for(info: StageRuntimeInfo, answered: int, planned: int) -> None:
    assert info.dropped_requests is not None and info.dropped_requests_exact
    assert planned - 2 <= answered + info.dropped_requests <= planned, (answered, info.dropped_requests)


# 2000 requests at 4 in flight, 50ms each, take 25s. 't >= 1.5' ends the stage at 1.5s instead: COMPLETED for the
# reason 'duration', the requests never sent reported as dropped. The next stage still sends all 8 of its own.
@pytest.mark.timeout(60)
async def test_time_bound_ends_the_stage_before_its_requests_run_out() -> None:
    infos, results, reasons = await _run([_stage(2000, "t >= 1.5"), _stage(8, None)])

    assert infos[0].status.name == "COMPLETED"
    assert 1.4 <= _window(infos[0]) < 2.0, _window(infos[0])
    # at most 4 every 50ms for 1.5s
    assert 0 < results[0] <= 124, results
    assert infos[0].dropped_requests is not None and infos[0].dropped_requests >= 2000 - 124 - 4
    # nothing measured held: the deadline alone ended it
    assert infos[0].stop_condition_met_at is None

    assert infos[1].status.name == "COMPLETED"
    assert (results[1], infos[1].dropped_requests) == (8, 0)
    assert reasons == ["duration", None]


# 8 requests under 't >= 30' finish within a couple of seconds, and the stage ends there with none dropped. It ran
# out of requests rather than time, so like a stage without a condition it reports no stop reason.
@pytest.mark.timeout(60)
async def test_request_count_ends_the_stage_before_its_time_bound() -> None:
    infos, results, reasons = await _run([_stage(8, "t >= 30")])

    assert infos[0].status.name == "COMPLETED"
    assert _window(infos[0]) < 5, _window(infos[0])
    assert (results[0], infos[0].dropped_requests) == (8, 0)
    assert reasons == [None]


# '(t >= 30) | (errors >= 5)' against a server that fails every request ends 2000 requests on the fifth failure,
# recorded as 'stop_condition'.
@pytest.mark.timeout(60)
async def test_measured_condition_ends_the_stage() -> None:
    infos, results, reasons = await _run([_stage(2000, "(t >= 30) | (errors >= 5)")], timeout=0.001)

    assert infos[0].status.name == "COMPLETED"
    assert infos[0].stop_condition_met_at is not None and infos[0].stop_condition_met_at < 5
    assert 5 <= results[0] < 1000, results
    assert reasons == ["stop_condition"]


# A generator that takes 20ms per request needs 8s to build all 400. 't >= 1' still ends the stage about 1s in,
# instead of after the last one is queued, and the requests never built count as dropped.
@pytest.mark.timeout(60)
async def test_time_bound_holds_while_requests_are_still_being_queued() -> None:
    datagen = _SlowDataGenerator(delay=0.02)
    infos, results, reasons = await _run([_stage(400, "t >= 1")], datagen=datagen)

    assert infos[0].status.name == "COMPLETED"
    assert 0.9 <= _window(infos[0]) < 2.0, _window(infos[0])
    assert 0 < datagen.built <= 100, datagen.built
    _assert_all_accounted_for(infos[0], results[0], 400)
    assert reasons == ["duration"]


# The same slow generator under a constant stage of 400 requests over 1s with hard_stop, which shares the deadline
# check: it too ends about 1s in, not after 8s of queuing, and counts the requests never built as dropped.
@pytest.mark.timeout(60)
async def test_hard_stop_holds_while_requests_are_still_being_queued() -> None:
    datagen = _SlowDataGenerator(delay=0.02)
    stage = StandardLoadStage(rate=400, duration=1)
    infos, results, _ = await _run([stage], load_type=LoadType.CONSTANT, hard_stop=True, datagen=datagen)

    assert infos[0].status.name == "COMPLETED"
    assert 0.9 <= _window(infos[0]) < 2.0, _window(infos[0])
    assert 0 < datagen.built <= 100, datagen.built
    _assert_all_accounted_for(infos[0], results[0], 400)
