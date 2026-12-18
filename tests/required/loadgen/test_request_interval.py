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
"""A stage may set ``request_interval`` instead of ``rate``.

``request_interval`` is the gap in seconds between consecutive requests, as a number
or an expression that may draw from a distribution. It is the arrival process
itself, so ``load.type`` is not set alongside it, and the stage sends however
many requests fit in its window.
"""

import json
import logging
import pathlib
import pickle
import unittest.mock
import numpy as np
import pytest
import yaml
from pydantic import ValidationError

from inference_perf.analysis.analyze import analyze_reports
from inference_perf.client.modelserver import MockModelServerClient
from inference_perf.client.modelserver.metrics import BaseMetrics
from inference_perf.client.server_metrics.base import PerfRuntimeParameters, StageStatus
from inference_perf.config import (
    APIConfig,
    APIType,
    Config,
    DataConfig,
    DataGenType,
    LoadConfig,
    LoadType,
    ReportConfig,
    StandardLoadStage,
    read_config,
)
from inference_perf.config.loadgen.config import StageGenType, SweepConfig
from inference_perf.datagen import DataGenerator
from inference_perf.datagen.synthetic.mock_datagen import MockDataGenerator
from inference_perf.loadgen.load_generator import (
    LoadGenerator,
    _reported_request_interval,
    _reported_request_interval_rate,
)
from inference_perf.loadgen.load_timer import ConstantLoadTimer, RequestIntervalLoadTimer
from inference_perf.metrics.request_collector.local import LocalRequestMetricCollector
from inference_perf.reportgen.base import ReportGenerator


# Config: request_interval 0.1, "0.1" and "1/10" over 60s are all 600 evenly spaced requests.
# "Exponential(10)" over 60s is accepted, sends roughly 600, and works with stop_condition
# as well as duration. A stage that sets rate instead is unaffected.
def test_request_interval_forms_accepted() -> None:
    for request_interval in (0.1, "0.1", "1/10"):
        stage = StandardLoadStage(request_interval=request_interval, duration=60)
        assert stage.expected_requests == 600
        assert stage.mean_rate == 10.0
    for window in ({"duration": 60}, {"stop_condition": "t >= 60"}):
        stage = StandardLoadStage(request_interval="Exponential(10)", **window)
        assert 400 < stage.expected_requests < 800
    assert StandardLoadStage(rate=10, duration=60).expected_requests == 600


# Stage rejections, each at config load: both rate and request_interval; neither; a gap that
# can go negative (Normal(0.1, 0.05)); a gap that is zero at t=0 ("0.1 * t"); and a gap of 0.
@pytest.mark.parametrize(
    "fields, message",
    [
        ({"request_interval": 0.1, "rate": 10}, "Exactly one of rate or request_interval"),
        ({}, "Exactly one of rate or request_interval"),
        ({"request_interval": "Normal(0.1, 0.05)"}, "outside the permitted range"),
        ({"request_interval": "0.1 * t"}, "is zero at t=0"),
        ({"request_interval": 0}, "greater than 0"),
    ],
)
def test_bad_request_interval_rejected(fields: dict[str, object], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        StandardLoadStage.model_validate({"duration": 60, **fields})


# load.type: poisson and load.type: trace_replay are rejected when a stage sets request_interval.
# Leaving load.type out or setting load.type: constant is accepted, and so is mixing request_interval
# stages with rate stages. A sweep, which generates rate stages, is rejected too.
def test_load_type_compatibility_with_request_interval() -> None:
    stage = StandardLoadStage(request_interval="Exponential(10)", duration=60)
    with pytest.raises(ValidationError, match="load.type \\(poisson\\) cannot be used alongside it"):
        LoadConfig(type=LoadType.POISSON, stages=[stage])
    with pytest.raises(ValidationError, match="request_interval has no effect under TRACE_REPLAY"):
        LoadConfig(type=LoadType.TRACE_REPLAY, stages=[stage])
    LoadConfig(stages=[stage])
    LoadConfig(type=LoadType.CONSTANT, stages=[stage])
    LoadConfig(stages=[stage, StandardLoadStage(rate=10, duration=60)])
    with pytest.raises(ValidationError, match="sweep generates rate stages"):
        LoadConfig(stages=[stage], sweep=SweepConfig(type=StageGenType.LINEAR))


# load.type: poisson logs a deprecation warning naming the replacement (request_interval
# Exponential) and noting the fixed-window vs fixed-count difference when the config loads;
# the config still works, and load.type: constant does not warn.
def test_poisson_load_type_warns_deprecated(caplog: pytest.LogCaptureFixture) -> None:
    stage = StandardLoadStage(rate=10, duration=60)
    with caplog.at_level(logging.WARNING, logger="inference_perf.config.loadgen.config"):
        LoadConfig(type=LoadType.POISSON, stages=[stage])
    messages = [r.message for r in caplog.records if "deprecated" in r.message]
    assert len(messages) == 1
    assert 'Set request_interval: "Exponential(<rate>)" on each stage instead of rate, and remove load.type' in messages[0]
    assert "fixes the stage window" in messages[0]
    assert "fixed rate * duration count" in messages[0]
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="inference_perf.config.loadgen.config"):
        LoadConfig(type=LoadType.CONSTANT, stages=[stage])
    assert not [r for r in caplog.records if "deprecated" in r.message]


# The arrivals are drawn once: reading the stage twice gives the same schedule object,
# so the count read before the run is the count the run dispatches. Changing either
# request_interval or duration after construction redraws it: 0.1 -> 0.2 over 60s moves
# 600 -> 300, and duration 60 -> 30 moves 300 -> 150.
def test_schedule_is_kept_until_the_stage_changes() -> None:
    stage = StandardLoadStage(request_interval="Exponential(10)", duration=60)
    assert stage.request_schedule is stage.request_schedule
    assert stage.expected_requests == len(stage.request_schedule.offsets)
    fixed = StandardLoadStage(request_interval=0.1, duration=60)
    assert fixed.expected_requests == 600
    fixed.request_interval = 0.2
    assert fixed.expected_requests == 300
    fixed.duration = 30
    assert fixed.expected_requests == 150


# The load generator gives a request_interval stage the request_interval timer, and a rate
# stage in the same config the constant timer as before. The request_interval timer started
# at time 100 yields exactly the stage's arrival offsets shifted by 100, then stops.
def test_timer_follows_the_drawn_arrivals() -> None:
    by_gap = StandardLoadStage(request_interval="Uniform(0.05, 0.15)", duration=10)
    by_rate = StandardLoadStage(rate=10, duration=10)
    with unittest.mock.patch("inference_perf.loadgen.load_generator.get_circuit_breaker"):
        loadgen = LoadGenerator(unittest.mock.MagicMock(spec=DataGenerator), LoadConfig(stages=[by_gap, by_rate]))
    timer = loadgen.get_timer(by_gap.schedule, 10.0)
    assert isinstance(timer, RequestIntervalLoadTimer)
    assert isinstance(loadgen.get_timer(by_rate.schedule, 10.0), ConstantLoadTimer)
    times = list(timer.start_timer(initial=100.0))
    assert times == pytest.approx(100.0 + np.asarray(by_gap.request_schedule.offsets))


# In-process run of a 0.25s fixed gap over 1s (4 requests, at 0.25, 0.5, 0.75 and 1.0)
# against the mock server: the stage completes, sends all 4 requests, and its runtime info
# carries both the nominal rate 4.0 and the numeric request_interval 0.25.
async def test_in_process_run_sends_the_scheduled_requests() -> None:
    api_config = APIConfig(type=APIType.Chat)
    datagen = MockDataGenerator(api_config, DataConfig(type=DataGenType.Mock), None)
    stage = StandardLoadStage(request_interval=0.25, duration=1)
    loadgen = LoadGenerator(datagen, LoadConfig(stages=[stage], num_workers=0, worker_max_concurrency=4))
    collector = LocalRequestMetricCollector()
    await loadgen.run(MockModelServerClient(collector, api_config, mock_latency=0.01))
    info = loadgen.stage_runtime_info[0]
    assert info.status.name == "COMPLETED"
    assert (info.rate, info.request_interval) == (4.0, 0.25)
    assert len(collector.get_metrics()) == 4


# Multiprocess run with two workers: a random-gap stage (Exponential(8) over 1s) followed
# by a rate stage. Both complete with nothing dropped, so a stage whose request count is
# only known from the draw survives the real worker lifecycle. The first stage's runtime
# info carries both its nominal rate 8.0 and its request_interval string; the second carries rate 4 as before.
async def test_mp_run_completes_an_request_interval_stage() -> None:
    api_config = APIConfig(type=APIType.Chat)
    datagen = MockDataGenerator(api_config, DataConfig(type=DataGenType.Mock), None)
    load_config = LoadConfig(
        interval=0.1,
        stages=[StandardLoadStage(request_interval="Exponential(8)", duration=1), StandardLoadStage(rate=4, duration=1)],
        num_workers=2,
        worker_max_concurrency=4,
        stage_teardown_grace_seconds=10.0,
    )
    loadgen = LoadGenerator(datagen, load_config)
    client = MockModelServerClient(LocalRequestMetricCollector(), api_config, mock_latency=0.05)
    await loadgen.run(client)
    try:
        for stage_id in (0, 1):
            assert loadgen.stage_runtime_info[stage_id].status.name == "COMPLETED"
            assert loadgen.stage_runtime_info[stage_id].dropped_requests == 0
        assert (loadgen.stage_runtime_info[0].rate, loadgen.stage_runtime_info[0].request_interval) == (8.0, "Exponential(8)")
        assert (loadgen.stage_runtime_info[1].rate, loadgen.stage_runtime_info[1].request_interval) == (4.0, None)
    finally:
        await loadgen.stop()


# A random rate points at request_interval: rate "Exponential(10)" over 60s is rejected with
# "A rate is never random" and told to set request_interval instead.
def test_random_rate_error_points_at_request_interval() -> None:
    with pytest.raises(ValidationError, match="A rate is never random. For random arrivals set request_interval instead"):
        StandardLoadStage(rate="Exponential(10)", duration=60)


# load.type poisson next to the rate expression "t/10" is rejected, naming load.type 'constant'
# or omitting load.type and noting that Poisson arrivals are written as request_interval: "Exponential(<rate>)".
def test_load_type_with_rate_expression_points_at_request_interval() -> None:
    message = (
        "Use load.type 'constant' or omit load.type. "
        'Poisson arrivals are written as request_interval: "Exponential\\(<rate>\\)".'
    )
    with pytest.raises(ValidationError, match=message):
        LoadConfig(type=LoadType.POISSON, stages=[StandardLoadStage(rate="t/10", duration=60)])


# A zero-rate stage and a request_interval stage load side by side with no load.type: rate 0
# for 60s sends nothing, request_interval 0.1 for 60s sends 600, and only the rate stage is a zero rate.
def test_zero_rate_stage_next_to_a_request_interval_stage() -> None:
    idle = StandardLoadStage(rate=0, duration=60)
    paced = StandardLoadStage(request_interval=0.1, duration=60)
    LoadConfig(stages=[idle, paced])
    assert (idle.expected_requests, paced.expected_requests) == (0, 600)
    assert (idle.rate_is_zero, paced.rate_is_zero) == (True, False)


# A request_interval may vary with t. "1/t" over 10s is the rate t and sends 50 requests, bounded by a
# duration or by stop_condition "t >= 10", and the random "Exponential(5 + t/10)" over 60s loads.
def test_request_interval_over_time_loads() -> None:
    for window in ({"duration": 10}, {"stop_condition": "t >= 10"}):
        stage = StandardLoadStage(request_interval="1/t", **window)
        assert stage.expected_requests == 50
        assert stage.request_schedule.offsets[0] == pytest.approx(1.4142, abs=1e-3)
    assert StandardLoadStage(request_interval="Exponential(5 + t/10)", duration=60).expected_requests > 0


# A random request_interval over t that cannot be drawn from at every t is rejected at load: a rate of 0 at
# t=0, and a Pareto whose mean is infinite. The error names the condition and the t, and says a load that
# pauses or starts from zero is written with rate.
@pytest.mark.parametrize(
    ("request_interval", "message"),
    [
        (
            "Exponential(t)",
            r"requires 'rate > 0', which fails at t = 0 over \[0, 60\]. A load that pauses or starts from zero",
        ),
        (
            "Pareto(1 + t, 1)",
            r"requires 'alpha > 1 for a finite mean', which fails at t = 0 over \[0, 60\]. A load that pauses or starts",
        ),
    ],
)
def test_random_request_interval_over_time_rejected(request_interval: str, message: str) -> None:
    with pytest.raises(ValidationError, match=message) as raised:
        StandardLoadStage(request_interval=request_interval, duration=60)
    assert "is written with rate" in str(raised.value)


# A request_interval stage that sends nothing loads with a warning that says why: stage 0 has an
# infinite gap, stage 1 a 100s gap in a 60s stage. Stage 2, at 0.1s, gets none.
def test_request_interval_that_sends_nothing_warns_at_config_load(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING, logger="inference_perf.config.loadgen.config"):
        LoadConfig(
            stages=[
                StandardLoadStage(request_interval="oo", duration=60),
                StandardLoadStage(request_interval=100, duration=60),
                StandardLoadStage(request_interval=0.1, duration=60),
            ]
        )
    assert [record.getMessage() for record in caplog.records] == [
        "Stage 0 will send zero requests: its request_interval 'oo' is infinite for the whole stage.",
        "Stage 1 will send zero requests: no gap of its request_interval 100.0 fits in the stage.",
    ]


# In-process run of a stage whose gap is infinite for its whole 1s: it completes, sends nothing,
# lasts its 1s instead of ending at once, reports its request_interval, and logs why it sent nothing.
@pytest.mark.timeout(60)
async def test_in_process_infinite_request_interval_stage_lasts_its_duration(caplog: pytest.LogCaptureFixture) -> None:
    api_config = APIConfig(type=APIType.Chat)
    datagen = MockDataGenerator(api_config, DataConfig(type=DataGenType.Mock), None)
    stage = StandardLoadStage(request_interval="oo", duration=1)
    loadgen = LoadGenerator(datagen, LoadConfig(stages=[stage], num_workers=0, worker_max_concurrency=4))
    collector = LocalRequestMetricCollector()
    with caplog.at_level(logging.WARNING, logger="inference_perf.loadgen.load_generator"):
        await loadgen.run(MockModelServerClient(collector, api_config, mock_latency=0.01))
    info = loadgen.stage_runtime_info[0]
    assert info.status.name == "COMPLETED"
    assert (info.rate, info.request_interval) == (0.0, "oo")
    assert collector.get_metrics() == []
    assert 1.0 <= info.end_time - info.start_time < 5.0
    assert "Stage 0 sends zero requests: its request_interval 'oo' is infinite for the whole stage." in caplog.text


# Worker-process run of rate 4 for 1s, then an infinite gap for 1s, then rate 4 for 1s: all three
# complete with nothing dropped, and the middle stage holds its window (1s lead-in plus 1s).
@pytest.mark.timeout(120)
async def test_worker_run_infinite_request_interval_stage_between_two_normal_stages() -> None:
    api_config = APIConfig(type=APIType.Chat)
    datagen = MockDataGenerator(api_config, DataConfig(type=DataGenType.Mock), None)
    stages = [
        StandardLoadStage(rate=4, duration=1),
        StandardLoadStage(request_interval="oo", duration=1),
        StandardLoadStage(rate=4, duration=1),
    ]
    load_config = LoadConfig(
        interval=0, stages=stages, num_workers=1, worker_max_concurrency=4, stage_teardown_grace_seconds=10.0
    )
    loadgen = LoadGenerator(datagen, load_config)
    try:
        await loadgen.run(MockModelServerClient(LocalRequestMetricCollector(), api_config, mock_latency=0.01))
    finally:
        await loadgen.stop()
    infos = [loadgen.stage_runtime_info[stage_id] for stage_id in range(3)]
    assert [info.status.name for info in infos] == ["COMPLETED"] * 3
    assert [info.dropped_requests for info in infos] == [0, 0, 0]
    assert 2.0 <= infos[1].end_time - infos[1].start_time < 6.0


# The config a report saves loads again with request_interval stages. A file with request_interval 0.1
# for 3s and "Exponential(10)" for 3s and no load.type is loaded, its report config is written out
# the way a run writes it, and that file is loaded: load.type stays constant, and the stages come
# back the same.
def test_report_config_with_a_request_interval_loads_again(tmp_path: pathlib.Path) -> None:
    stages = [{"request_interval": 0.1, "duration": 3}, {"request_interval": "Exponential(10)", "duration": 3}]
    source = tmp_path / "config.yaml"
    source.write_text(yaml.dump({"data": {"type": "mock"}, "load": {"stages": stages}}))
    config = read_config(str(source))
    saved = ReportGenerator(None, unittest.mock.Mock(), config).generate_config_report()
    assert saved.get_contents()["load"]["type"] == "constant"

    written = tmp_path / saved.get_filename()
    with open(written, "w") as f:
        yaml.dump(saved.get_contents(), f, sort_keys=False, default_flow_style=False)
    again = read_config(str(written))
    assert [stage.model_dump() for stage in again.load.stages] == [stage.model_dump() for stage in config.load.stages]
    assert again.load.type == LoadType.CONSTANT


# A gap longer than the stage sends nothing whether it is fixed or random, and both warn at config
# load: a fixed 100s gap and a gap drawn between 100s and 200s, each in a 60s stage.
def test_gap_longer_than_the_stage_warns_fixed_or_random(caplog: pytest.LogCaptureFixture) -> None:
    fixed = StandardLoadStage(request_interval=100, duration=60)
    drawn = StandardLoadStage(request_interval="Uniform(100, 200)", duration=60)
    assert (fixed.expected_requests, drawn.expected_requests) == (0, 0)
    with caplog.at_level(logging.WARNING, logger="inference_perf.config.loadgen.config"):
        LoadConfig(stages=[fixed, drawn])
    assert [record.getMessage() for record in caplog.records] == [
        "Stage 0 will send zero requests: no gap of its request_interval 100.0 fits in the stage.",
        "Stage 1 will send zero requests: no gap of its request_interval 'Uniform(100, 200)' fits in the stage.",
    ]


# A gap that is not random and its rate are the same schedule. rate "t" and request_interval "1/t" over
# 10s give identical send times, all 50 of them. rate "10" and request_interval 0.1 over 60s give the
# same 600 times, 0.1s apart. Pairs with other shapes agree too.
@pytest.mark.parametrize(
    ("rate", "request_interval", "duration", "count"),
    [
        ("t", "1/t", 10, 50),
        ("10", 0.1, 60, 600),
        ("10 + 5*sin(2*pi*t/60)", "1/(10 + 5*sin(2*pi*t/60))", 60, 600),
        ("Piecewise((0, t < 5), (10, True))", "Piecewise((oo, t < 5), (0.1, True))", 10, 50),
    ],
)
def test_rate_and_its_request_interval_send_at_the_same_times(
    rate: str, request_interval: str | float, duration: int, count: int
) -> None:
    by_rate = StandardLoadStage(rate=rate, duration=duration)
    by_gap = StandardLoadStage(request_interval=request_interval, duration=duration)
    rate_times = list(ConstantLoadTimer(by_rate.rate_schedule, float(duration)).start_timer(initial=0.0))
    gap_times = list(RequestIntervalLoadTimer(by_gap.request_schedule).start_timer(initial=0.0))
    assert len(rate_times) == len(gap_times) == count
    assert rate_times == pytest.approx(gap_times, abs=1e-9)


# For the pair the ruling names the times are not just close but the same numbers: rate "t" and
# request_interval "1/t" over 10s go through one placement, so their 50 offsets are equal exactly.
def test_rate_t_and_request_interval_one_over_t_are_identical() -> None:
    by_rate = StandardLoadStage(rate="t", duration=10).rate_schedule.send_times()
    by_gap = StandardLoadStage(request_interval="1/t", duration=10).request_schedule.offsets
    assert np.array_equal(by_rate, by_gap)


# Weibull with a time-varying shape loads cleanly as a stage request_interval.
def test_weibull_with_time_varying_shape_loads() -> None:
    stage = StandardLoadStage(request_interval="Weibull(0.1, 2 + t/10)", duration=10)
    assert stage.expected_requests > 0


# Time-free random request_interval expressions that can draw negative values, NaN, or have
# infinite mean are rejected at config load just like time-varying ones.
@pytest.mark.parametrize(
    "request_interval",
    ["0.5 + Normal(0.5, 0.1)", "Poisson(0.5)/Poisson(0.5)", "Pareto(1, 1)"],
)
def test_invalid_time_free_random_request_interval_rejected(request_interval: str) -> None:
    with pytest.raises(ValidationError):
        StandardLoadStage(request_interval=request_interval, duration=10)


# A StandardLoadStage with a compiled request_schedule pickles cleanly by dropping the
# SymPy-backed private cache and rebuilding it lazily after unpickling.
def test_request_interval_stage_pickles_cleanly() -> None:
    stage = StandardLoadStage(request_interval="1/(2 + t)", duration=10)
    expected = stage.expected_requests
    restored = pickle.loads(pickle.dumps(stage))
    assert restored.expected_requests == expected


# Accessing rate_schedule on a request_interval stage or request_schedule on a rate stage raises
# ValueError, and a non-real request_interval expression such as sqrt(-1) is rejected at load.
def test_mismatched_schedule_property_and_nonreal_request_interval() -> None:
    with pytest.raises(ValueError, match="has no rate schedule"):
        _ = StandardLoadStage(request_interval=0.1, duration=10).rate_schedule
    with pytest.raises(ValueError, match="has no arrival schedule"):
        _ = StandardLoadStage(rate=10, duration=10).request_schedule
    with pytest.raises(ValidationError, match="not real"):
        StandardLoadStage(request_interval="sqrt(-1)", duration=10)


# Random request_interval schedules derive their RNG from LoadConfig.base_seed and stage index:
# repeated loads and model_dump/model_validate round-trips with base_seed=7 produce identical offsets,
# a different base_seed (8) or a second stage at index 1 produces different offsets, and negative
# base_seed (-42) is also deterministic.
def test_random_request_interval_uses_load_base_seed() -> None:
    configs = [
        LoadConfig(base_seed=7, stages=[StandardLoadStage(request_interval="Exponential(10)", duration=60)]) for _ in range(5)
    ]
    first_stage = configs[0].stages[0]
    assert isinstance(first_stage, StandardLoadStage)
    first_offsets = first_stage.request_schedule.offsets
    for cfg in configs[1:]:
        stage = cfg.stages[0]
        assert isinstance(stage, StandardLoadStage)
        assert np.array_equal(stage.request_schedule.offsets, first_offsets)

    reloaded = LoadConfig.model_validate(configs[0].model_dump())
    reloaded_stage = reloaded.stages[0]
    assert isinstance(reloaded_stage, StandardLoadStage)
    assert np.array_equal(reloaded_stage.request_schedule.offsets, first_offsets)

    other_seed = LoadConfig(base_seed=8, stages=[StandardLoadStage(request_interval="Exponential(10)", duration=60)])
    other_stage = other_seed.stages[0]
    assert isinstance(other_stage, StandardLoadStage)
    assert not np.array_equal(other_stage.request_schedule.offsets, first_offsets)

    two_stages = LoadConfig(
        base_seed=7,
        stages=[
            StandardLoadStage(request_interval="Exponential(10)", duration=60),
            StandardLoadStage(request_interval="Exponential(10)", duration=60),
        ],
    )
    stage0, stage1 = two_stages.stages[0], two_stages.stages[1]
    assert isinstance(stage0, StandardLoadStage) and isinstance(stage1, StandardLoadStage)
    assert np.array_equal(stage0.request_schedule.offsets, first_offsets)
    assert not np.array_equal(stage1.request_schedule.offsets, first_offsets)

    neg_a = LoadConfig(base_seed=-42, stages=[StandardLoadStage(request_interval="Exponential(10)", duration=60)])
    neg_b = LoadConfig(base_seed=-42, stages=[StandardLoadStage(request_interval="Exponential(10)", duration=60)])
    neg_stage_a, neg_stage_b = neg_a.stages[0], neg_b.stages[0]
    assert isinstance(neg_stage_a, StandardLoadStage) and isinstance(neg_stage_b, StandardLoadStage)
    assert np.array_equal(neg_stage_a.request_schedule.offsets, neg_stage_b.request_schedule.offsets)


# Pickling a random request_interval stage preserves its exact drawn schedule (both when seeded by
# LoadConfig.base_seed and for a standalone StandardLoadStage).
def test_random_request_interval_stage_pickle_preserves_schedule() -> None:
    cfg = LoadConfig(base_seed=7, stages=[StandardLoadStage(request_interval="Exponential(10)", duration=60)])
    seeded_stage = cfg.stages[0]
    assert isinstance(seeded_stage, StandardLoadStage)
    seeded_offsets = seeded_stage.request_schedule.offsets
    restored_seeded = pickle.loads(pickle.dumps(seeded_stage))
    assert np.array_equal(restored_seeded.request_schedule.offsets, seeded_offsets)

    standalone = StandardLoadStage(request_interval="Exponential(10)", duration=60)
    standalone_offsets = standalone.request_schedule.offsets
    restored_standalone = pickle.loads(pickle.dumps(standalone))
    assert np.array_equal(restored_standalone.request_schedule.offsets, standalone_offsets)


# A random request_interval without a nominal rate (time-varying Exponential(5 + t/10)) records
# StageRuntimeInfo.rate=None alongside its request_interval string.
async def test_request_interval_without_nominal_rate_omits_stage_rate() -> None:
    api_config = APIConfig(type=APIType.Chat)
    datagen = MockDataGenerator(api_config, DataConfig(type=DataGenType.Mock), None)
    stage = StandardLoadStage(request_interval="Exponential(5 + t/10)", duration=1)
    loadgen = LoadGenerator(datagen, LoadConfig(base_seed=7, stages=[stage], num_workers=0, worker_max_concurrency=4))
    collector = LocalRequestMetricCollector()
    await loadgen.run(MockModelServerClient(collector, api_config, mock_latency=0.01))
    info = loadgen.stage_runtime_info[0]
    assert info.status.name == "COMPLETED"
    assert (info.rate, info.request_interval) == (None, "Exponential(5 + t/10)")


# Early stop on a deterministic time-varying request_interval ("1/(5*t + 2)" over 10s, stopped after 3
# completions) records the prefix nominal rate averaged over [0, stop_condition_met_at] rather than the full 10s.
@pytest.mark.timeout(30)
async def test_deterministic_time_varying_request_interval_early_exit_reports_prefix_rate() -> None:
    api_config = APIConfig(type=APIType.Chat)
    datagen = MockDataGenerator(api_config, DataConfig(type=DataGenType.Mock), None)
    stage = StandardLoadStage(request_interval="1/(5*t + 2)", stop_condition="(t >= 10) | (completed >= 3)")
    loadgen = LoadGenerator(datagen, LoadConfig(stages=[stage], num_workers=0, worker_max_concurrency=4))
    collector = LocalRequestMetricCollector()
    collector.add_observer(loadgen.observe_result)
    await loadgen.run(MockModelServerClient(collector, api_config, mock_latency=0.01))
    info = loadgen.stage_runtime_info[0]
    assert info.status.name == "COMPLETED"
    assert info.stop_condition_met_at is not None
    expected_prefix = stage.request_schedule.nominal_rate_until(info.stop_condition_met_at)
    assert expected_prefix is not None
    assert info.rate is not None
    assert info.rate == pytest.approx(expected_prefix)
    full_nominal = stage.request_schedule.nominal_rate
    assert full_nominal is not None
    assert info.rate < full_nominal

    # Interrupted/non-completed status uses elapsed prefix rate; infinite float normalizes to "oo".
    assert _reported_request_interval_rate(stage.request_schedule, StageStatus.INTERRUPTED, 4.0, None) == pytest.approx(
        stage.request_schedule.nominal_rate_until(4.0)
    )
    assert _reported_request_interval(float("inf")) == "oo"


# A mixed run (stage 0 rate=10, stage 1 request_interval="Exponential(5)" with nominal rate 5.0 < 10.0)
# keeps requested_rate in both stage reports, so cross_report.stage_rates still flags the decreasing
# rate and analyze_reports(..., rate="requested") plots both stages instead of skipping stage 1.
async def test_mixed_rate_and_request_interval_stages_preserve_validation_and_analyze(
    tmp_path: pathlib.Path, caplog: pytest.LogCaptureFixture
) -> None:
    api_config = APIConfig(type=APIType.Chat)
    datagen = MockDataGenerator(api_config, DataConfig(type=DataGenType.Mock), None)
    load_config = LoadConfig(
        base_seed=7,
        interval=0,
        stages=[
            StandardLoadStage(rate=10, duration=1),
            StandardLoadStage(request_interval="Exponential(5)", duration=1),
        ],
        num_workers=0,
        worker_max_concurrency=8,
    )
    loadgen = LoadGenerator(datagen, load_config)
    collector = LocalRequestMetricCollector()
    await loadgen.run(MockModelServerClient(collector, api_config, mock_latency=0.01))

    config = Config(api=api_config, data=DataConfig(type=DataGenType.Mock), load=load_config)
    generator = ReportGenerator(metrics_client=None, metrics_collector=collector, config=config)
    runtime_parameters = PerfRuntimeParameters(
        start_time=0.0,
        duration=2.0,
        model_server_metrics=BaseMetrics(),
        stages=loadgen.stage_runtime_info,
    )
    reports = {r.name: r for r in await generator.generate_reports(ReportConfig(), runtime_parameters)}

    stage1_load = reports["stage_1_lifecycle_metrics"].get_contents()["load_summary"]
    assert stage1_load["requested_rate"] == pytest.approx(5.0)
    assert stage1_load["request_interval"] == "Exponential(5)"

    validation = reports["validation"].get_contents()
    stage_rate_warnings = [
        w for w in validation["global"]["warnings"] if isinstance(w, dict) and w.get("check") == "cross_report.stage_rates"
    ]
    assert len(stage_rate_warnings) == 1

    report_dir = tmp_path / "run"
    report_dir.mkdir()
    for name, report in reports.items():
        if name.endswith("_lifecycle_metrics"):
            (report_dir / report.get_filename()).write_text(json.dumps(report.get_contents()))

    with caplog.at_level(logging.WARNING, logger="inference_perf.analysis.analyze"):
        analyze_reports([str(report_dir)], rate="requested")
    assert not [r for r in caplog.records if "Could not find requested_rate" in r.getMessage()]
