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
"""Every stage the run visits reaches the stage observer as one start and one end.

The overall progress bar reads ``inference_perf_stages_completed`` against
``inference_perf_stages``, and only ``on_stage_end`` advances the first. A
stage runner that exits without ending its stage leaves the bar short for the
rest of the run, so the pairing is pinned across every runner here rather
than by one example per path.
"""

import os
import pathlib
import signal
import time
from types import SimpleNamespace
from typing import Any, Awaitable, Callable, Dict, List, Optional, Set, Tuple, Type

import pytest

from inference_perf.apis import LazyLoadInferenceAPIData
from inference_perf.client.modelserver import MockModelServerClient
from inference_perf.client.server_metrics.base import StageStatus
from inference_perf.config import (
    APIConfig,
    APIType,
    Config,
    ConcurrentLoadStage,
    DataConfig,
    DataGenType,
    LoadConfig,
    LoadType,
    StageGenType,
    StandardLoadStage,
    SweepConfig,
    TraceConfig,
    TraceFormat,
)
from inference_perf.config.loadgen.config import TraceSessionReplayLoadStage
from inference_perf.datagen import BaseGenerator, MockDataGenerator, SessionGenerator
from inference_perf.loadgen.load_generator import LoadGenerator
from inference_perf.metrics.request_collector.local import LocalRequestMetricCollector
from inference_perf.observability.context import RunContext, StageContext
from inference_perf.observability.metrics.registry import MetricsHub, build_metrics


# A corpus of num_sessions sessions with no events. Each session counts as
# complete once activated, so a session stage runs entirely in the parent.
class _InstantSessionGenerator(SessionGenerator):
    def __init__(self, num_sessions: int) -> None:
        self._num_sessions = num_sessions
        self._activated: Set[str] = set()

    def get_supported_apis(self) -> List[APIType]:
        return [APIType.Completion]

    def get_session_count(self) -> int:
        return self._num_sessions

    def get_session_info(self, session_index: int) -> Dict[str, Any]:
        return {"session_id": f"session-{session_index}"}

    def get_session_events(self, session_index: int) -> List[LazyLoadInferenceAPIData]:
        return []

    def activate_session(self, session_id: str) -> None:
        self._activated.add(session_id)

    def check_session_completed(self, session_id: str) -> bool:
        return session_id in self._activated

    def build_session_metric(self, session_id: str, stage_id: int, start_time: float, end_time: float) -> Any:
        return SimpleNamespace()

    def cleanup_session(self, session_id: str) -> None:
        pass

    def get_session_state(self, session_id: str) -> Any:
        return None


# The same corpus, but a session never completes once activated, so a stage
# that starts one waits on it until something else ends the stage.
class _StuckSessionGenerator(_InstantSessionGenerator):
    def check_session_completed(self, session_id: str) -> bool:
        return False


# Forwards stage events to the metrics hub and keeps their order, so a test
# can check the start/end pairing and the gauges the overall bar reads.
class _Recorder:
    def __init__(self, hub: MetricsHub) -> None:
        self.hub = hub
        self.events: List[Tuple[str, int]] = []
        self.ended: List[StageContext] = []

    def on_stage_start(self, context: StageContext) -> None:
        self.events.append(("start", context.stage_id))
        self.hub.on_stage_start(context)

    def on_stage_end(self, context: StageContext) -> None:
        self.events.append(("end", context.stage_id))
        self.ended.append(context)
        self.hub.on_stage_end(context)


# Builds a load generator for load_config with a metrics hub already past
# on_run_start, the way main.py wires them.
def _wired_loadgen(load_config: LoadConfig, datagen: BaseGenerator) -> Tuple[LoadGenerator, _Recorder]:
    hub = build_metrics(Config(load=load_config))
    recorder = _Recorder(hub)
    loadgen = LoadGenerator(datagen, load_config, stage_observer=recorder, metrics_registry=hub.registry)
    hub.on_run_start(
        RunContext(
            config=Config(load=load_config),
            in_flight_requests=loadgen.in_flight_requests,
            requests_by_phase=loadgen.requests_by_phase,
            stage_count=loadgen.stage_count,
        )
    )
    return loadgen, recorder


# Reads one sample from the recorder's registry, None when the series is absent.
def _sample(recorder: _Recorder, name: str, labels: Optional[Dict[str, str]] = None) -> Optional[float]:
    return recorder.hub.registry.get_sample_value(name, labels or {})


# Two concurrent stages of 4 requests each, with rate and duration filled in
# the way main.py fills them before the run starts.
def _concurrent_stages() -> List[ConcurrentLoadStage]:
    stages = [ConcurrentLoadStage(num_requests=4, concurrency_level=2) for _ in range(2)]
    for stage in stages:
        stage.rate = stage.num_requests
        stage.duration = 1
    return stages


_TWO_STANDARD_STAGES = [StandardLoadStage(rate=2, duration=1), StandardLoadStage(rate=2, duration=1)]
_SWEEP = SweepConfig(type=StageGenType.LINEAR, num_requests=4, num_stages=2, stage_duration=1)


# Each case runs a whole load generator and expects stages_completed to equal
# stages, with start/end alternating per stage id in order. The session case is
# 3 sessions across two open-ended stages: stage 0 takes all 3, stage 1 finds
# the corpus exhausted. The sweep case skips the saturation probe and plants
# the two stages it would generate. Each case also names the stop reason its
# stages report: standard stages run to their duration, while a concurrent stage
# finishing its requests and a session stage finishing its sessions report none.
@pytest.mark.parametrize(
    "load_config, reason",
    [
        pytest.param(
            LoadConfig(type=LoadType.CONSTANT, interval=0, stages=_TWO_STANDARD_STAGES, num_workers=0),
            "duration",
            id="in-process",
        ),
        pytest.param(
            LoadConfig(type=LoadType.CONSTANT, interval=0, stages=_TWO_STANDARD_STAGES, num_workers=2),
            "duration",
            id="multiprocess-constant",
        ),
        pytest.param(
            LoadConfig(type=LoadType.CONCURRENT, interval=0, stages=_concurrent_stages(), num_workers=2),
            None,
            id="multiprocess-concurrent",
        ),
        pytest.param(
            LoadConfig(type=LoadType.CONSTANT, interval=0, stages=[], sweep=_SWEEP, num_workers=2),
            "duration",
            id="sweep",
        ),
        pytest.param(
            LoadConfig(
                type=LoadType.TRACE_SESSION_REPLAY,
                interval=0,
                stages=[TraceSessionReplayLoadStage(concurrent_sessions=1) for _ in range(2)],
                num_workers=1,
            ),
            None,
            id="session-exhausted-corpus",
        ),
    ],
)
async def test_every_visited_stage_starts_and_ends_once(
    load_config: LoadConfig, reason: Optional[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    api_config = APIConfig(type=APIType.Completion)
    datagen: BaseGenerator
    if load_config.type == LoadType.TRACE_SESSION_REPLAY:
        datagen = _InstantSessionGenerator(3)
    else:
        datagen = MockDataGenerator(api_config, DataConfig(type=DataGenType.Mock), None)
    if load_config.sweep is not None:

        async def _plant_generated_stages(self: LoadGenerator, *args: Any, **kwargs: Any) -> None:
            self.stages = list(_TWO_STANDARD_STAGES)

        monkeypatch.setattr(LoadGenerator, "preprocess", _plant_generated_stages)
    loadgen, recorder = _wired_loadgen(load_config, datagen)
    client = MockModelServerClient(LocalRequestMetricCollector(), api_config, mock_latency=0)

    try:
        await loadgen.run(client)
    finally:
        await loadgen.stop()

    assert len(loadgen.stages) == 2
    assert recorder.events == [("start", 0), ("end", 0), ("start", 1), ("end", 1)]
    assert _sample(recorder, "inference_perf_stages") == 2
    assert _sample(recorder, "inference_perf_stages_completed") == 2
    assert [c.stop_reason() for c in recorder.ended] == [reason, reason]
    for stage_id in ("0", "1"):
        stops = _sample(recorder, "inference_perf_stage_stops_total", {"stage": stage_id, "reason": "duration"})
        assert stops == (1.0 if reason == "duration" else None)


# Runs load_config against the mock server with datagen and returns the
# recorder, so a test can read each ended stage's stop reason.
async def _run_and_record(load_config: LoadConfig, datagen: BaseGenerator) -> _Recorder:
    loadgen, recorder = _wired_loadgen(load_config, datagen)
    client = MockModelServerClient(LocalRequestMetricCollector(), APIConfig(type=APIType.Completion), mock_latency=0)
    try:
        await loadgen.run(client)
    finally:
        await loadgen.stop()
    return recorder


# One session that never completes, in a session stage with duration 1: the
# stage waits on it until its deadline, so it reports 'duration' and is counted
# under that reason.
@pytest.mark.timeout(60)
async def test_session_stage_run_to_its_duration_reports_duration() -> None:
    load_config = LoadConfig(
        type=LoadType.TRACE_SESSION_REPLAY,
        interval=0,
        stages=[TraceSessionReplayLoadStage(concurrent_sessions=1, duration=1)],
        num_workers=1,
        stage_teardown_grace_seconds=0.1,
    )
    recorder = await _run_and_record(load_config, _StuckSessionGenerator(1))
    assert [c.stop_reason() for c in recorder.ended] == ["duration"]
    assert _sample(recorder, "inference_perf_stage_stops_total", {"stage": "0", "reason": "duration"}) == 1.0


# 3 instant sessions in a session stage with duration 30: the corpus runs out
# long before the deadline (ran short), so the stage reports no reason and is
# not counted under 'duration'.
@pytest.mark.timeout(60)
async def test_session_stage_that_runs_out_of_corpus_reports_no_reason() -> None:
    load_config = LoadConfig(
        type=LoadType.TRACE_SESSION_REPLAY,
        interval=0,
        stages=[TraceSessionReplayLoadStage(concurrent_sessions=1, duration=30)],
        num_workers=1,
    )
    recorder = await _run_and_record(load_config, _InstantSessionGenerator(3))
    assert [c.stop_reason() for c in recorder.ended] == [None]
    assert _sample(recorder, "inference_perf_stage_stops_total", {"stage": "0", "reason": "duration"}) is None


# A trace_replay stage with duration 30 and a two-request trace (0ms and 50ms)
# ends when the trace does, in process (num_workers 0) and with a worker
# (num_workers 1). rate 0 as in test_zero_rate_stage.py's trace_replay tests,
# since the trace, not the rate, sets the sends. Its duration did not bound it,
# so it reports no reason and is not counted under 'duration'.
@pytest.mark.timeout(60)
@pytest.mark.parametrize("num_workers", [0, 1], ids=["in-process", "multiprocess"])
async def test_trace_replay_stage_reports_no_reason(tmp_path: pathlib.Path, num_workers: int) -> None:
    trace_file = tmp_path / "trace.csv"
    trace_file.write_text(
        "TIMESTAMP,ContextTokens,GeneratedTokens\n2024-01-01 00:00:00.000000,10,5\n2024-01-01 00:00:00.050000,10,5\n"
    )
    load_config = LoadConfig(
        type=LoadType.TRACE_REPLAY,
        interval=0,
        trace=TraceConfig(file=str(trace_file), format=TraceFormat.AZURE_PUBLIC_DATASET),
        stages=[StandardLoadStage(rate=0, duration=30)],
        num_workers=num_workers,
        stage_teardown_grace_seconds=5.0,
    )
    datagen = MockDataGenerator(APIConfig(type=APIType.Completion), DataConfig(type=DataGenType.Mock), None)
    recorder = await _run_and_record(load_config, datagen)
    assert [c.stop_reason() for c in recorder.ended] == [None]
    assert _sample(recorder, "inference_perf_stage_stops_total", {"stage": "0", "reason": "duration"}) is None


# 3 sessions across stages asking for 2, the rest, and the rest. Expects the
# stages to plan 2, 1 and 0 sessions, each to finish what it planned, and the
# exhausted third stage to export planned 0 rather than no series at all.
async def test_session_stages_slice_the_corpus_and_report_the_slice() -> None:
    load_config = LoadConfig(
        type=LoadType.TRACE_SESSION_REPLAY,
        interval=0,
        stages=[
            TraceSessionReplayLoadStage(concurrent_sessions=1, num_sessions=2),
            TraceSessionReplayLoadStage(concurrent_sessions=1),
            TraceSessionReplayLoadStage(concurrent_sessions=1),
        ],
        num_workers=1,
    )
    loadgen, recorder = _wired_loadgen(load_config, _InstantSessionGenerator(3))
    client = MockModelServerClient(LocalRequestMetricCollector(), APIConfig(type=APIType.Completion), mock_latency=0)

    try:
        await loadgen.run(client)
    finally:
        await loadgen.stop()

    assert [c.planned_sessions for c in recorder.ended] == [2, 1, 0]
    assert [c.sessions_finished() for c in recorder.ended] == [2, 1, 0]
    for stage_id, planned in enumerate([2, 1, 0]):
        stage = {"stage": str(stage_id)}
        assert _sample(recorder, "inference_perf_stage_sessions_planned", stage) == planned
        assert _sample(recorder, "inference_perf_stage_running", stage) == 0
    assert _sample(recorder, "inference_perf_stages_completed") == 3


# Two 1s stages at rate 4, run in process, the first one a warmup stage. Both finish their 4 requests, which /metrics counts
# under each stage label, and the run records warmup on stage 0 only.
async def test_warmup_stage_runs_like_any_other_and_is_recorded() -> None:
    stages = [StandardLoadStage(rate=4, duration=1, warmup=True), StandardLoadStage(rate=4, duration=1)]
    load_config = LoadConfig(type=LoadType.CONSTANT, stages=stages, interval=0, num_workers=0)
    api_config = APIConfig(type=APIType.Completion)
    loadgen, recorder = _wired_loadgen(load_config, MockDataGenerator(api_config, DataConfig(type=DataGenType.Mock), None))
    try:
        await loadgen.run(MockModelServerClient(LocalRequestMetricCollector(), api_config, mock_latency=0))
    finally:
        await loadgen.stop()

    assert [loadgen.stage_runtime_info[stage_id].warmup for stage_id in (0, 1)] == [True, False]
    finished = [_sample(recorder, "inference_perf_stage_requests_finished", {"stage": stage}) for stage in ("0", "1")]
    assert finished == [4.0, 4.0]


# A runner that raises after starting stage 0 with 5 planned requests.
async def _raises_after_starting(loadgen: LoadGenerator) -> None:
    loadgen._stage_started(StageContext(stage_id=0, planned_requests=5))
    raise RuntimeError("stage runner failed")


# A runner that returns before it ever reports stage 0.
async def _returns_before_starting(loadgen: LoadGenerator) -> None:
    return None


# Stage 0's runner either raises after starting or returns without starting.
# Either way the observer sees one start and one end for stage 0, the stage
# stops reading as running, and stages_completed reaches 1.
@pytest.mark.parametrize(
    "runner, raises",
    [
        pytest.param(_raises_after_starting, True, id="raises-after-start"),
        pytest.param(_returns_before_starting, False, id="returns-before-start"),
    ],
)
async def test_stage_is_ended_however_its_runner_exits(
    runner: Callable[[LoadGenerator], Awaitable[None]], raises: bool
) -> None:
    load_config = LoadConfig(type=LoadType.CONSTANT, stages=[StandardLoadStage(rate=1, duration=1)], num_workers=0)
    datagen = MockDataGenerator(APIConfig(type=APIType.Completion), DataConfig(type=DataGenType.Mock), None)
    loadgen, recorder = _wired_loadgen(load_config, datagen)

    if raises:
        with pytest.raises(RuntimeError, match="stage runner failed"):
            await loadgen._run_reported_stage(0, runner(loadgen))
    else:
        await loadgen._run_reported_stage(0, runner(loadgen))

    assert recorder.events == [("start", 0), ("end", 0)]
    assert _sample(recorder, "inference_perf_stage_running", {"stage": "0"}) == 0
    assert _sample(recorder, "inference_perf_stages_completed") == 1


# A client whose every request fails, so the stage's TaskGroup raises.
class _FailingClient(MockModelServerClient):
    async def process_request(self, *args: Any, **kwargs: Any) -> None:
        raise RuntimeError("request failed")


# Swaps the datagen for one the in-process path rejects, after construction
# so the swap is what fails rather than the constructor.
def _swap_in_session_datagen(loadgen: LoadGenerator) -> None:
    loadgen.datagen = _InstantSessionGenerator(1)


# The in-process run() (num_workers=0) over one stage of 2 requests, where the
# stage body raises after the stage started: either the datagen is not a
# DataGenerator (TypeError before any request) or every request fails inside
# the TaskGroup (ExceptionGroup). Expects the error to propagate out of run()
# with stage 0 still ended: one start, one end, stage_running 0 and
# stages_completed 1 rather than a stage left open for the rest of the run.
@pytest.mark.parametrize(
    "sabotage, client_cls, error",
    [
        pytest.param(_swap_in_session_datagen, MockModelServerClient, TypeError, id="bad-datagen"),
        pytest.param(lambda loadgen: None, _FailingClient, ExceptionGroup, id="failed-request"),
    ],
)
async def test_in_process_stage_is_ended_when_its_body_raises(
    sabotage: Callable[[LoadGenerator], None], client_cls: Type[MockModelServerClient], error: Type[BaseException]
) -> None:
    load_config = LoadConfig(type=LoadType.CONSTANT, stages=[StandardLoadStage(rate=2, duration=1)], num_workers=0)
    datagen = MockDataGenerator(APIConfig(type=APIType.Completion), DataConfig(type=DataGenType.Mock), None)
    loadgen, recorder = _wired_loadgen(load_config, datagen)
    sabotage(loadgen)
    client = client_cls(LocalRequestMetricCollector(), APIConfig(type=APIType.Completion), mock_latency=0)

    with pytest.raises(error):
        await loadgen.run(client)

    assert recorder.events == [("start", 0), ("end", 0)]
    assert _sample(recorder, "inference_perf_stage_running", {"stage": "0"}) == 0
    assert _sample(recorder, "inference_perf_stages_completed") == 1


# A client that sends SIGTERM to this process from its first request.
class _SigtermOnFirstRequestClient(MockModelServerClient):
    requests = 0

    async def process_request(self, *args: Any, **kwargs: Any) -> None:
        self.requests += 1
        if self.requests == 1:
            os.kill(os.getpid(), signal.SIGTERM)
        await super().process_request(*args, **kwargs)


# The in-process run() (num_workers=0) over two 30 s stages at rate 10, with a
# SIGTERM during stage 0. Expects stage 0 to end INTERRUPTED within a few
# requests and stage 1 never to start.
async def test_sigterm_interrupts_an_in_process_run() -> None:
    load_config = LoadConfig(
        type=LoadType.CONSTANT,
        interval=0,
        stages=[StandardLoadStage(rate=10, duration=30), StandardLoadStage(rate=10, duration=30)],
        num_workers=0,
    )
    datagen = MockDataGenerator(APIConfig(type=APIType.Completion), DataConfig(type=DataGenType.Mock), None)
    saved = signal.getsignal(signal.SIGTERM)
    loadgen, _ = _wired_loadgen(load_config, datagen)
    client = _SigtermOnFirstRequestClient(LocalRequestMetricCollector(), APIConfig(type=APIType.Completion), mock_latency=0)
    started = time.monotonic()
    try:
        await loadgen.run(client)
    finally:
        signal.signal(signal.SIGTERM, saved)

    assert time.monotonic() - started < 5
    assert loadgen.stage_runtime_info[0].status == StageStatus.INTERRUPTED
    assert 1 not in loadgen.stage_runtime_info
    assert client.requests < 5
