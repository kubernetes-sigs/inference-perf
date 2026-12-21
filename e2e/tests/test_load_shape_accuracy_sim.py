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
"""Sim-backed load-shape accuracy e2e (#633).

Everything else in the e2e tier checks what inference-perf *reports* about
the responses it got. This checks the stimulus: that the load actually
offered matches the load that was configured. For a load generator that is
the more fundamental correctness claim, and `docs/loadgen.md` makes it
explicitly ("workers are dynamically allocated to achieve the exact
concurrency specified") without anything verifying it.

What is faked and what is the oracle
------------------------------------
Faked: the server. `llm-d-inference-sim` stands in for vLLM, with pinned
latencies so request duration is known and the run is short.

Oracle: the configured load, which is a known-good input, plus a
reconstruction of delivered rate, arrival spread and in-flight concurrency
computed in `utils.load_shape` from the raw per-request
`start_time`/`end_time` pairs. The reconstruction does not read reportgen's
summary numbers, so the reported `achieved_rate` can be checked against it
rather than merely restated.

This stays on the sim deliberately. Against a real vLLM these assertions
would measure the server's capacity, not the load generator: a slow server
delays responses, and under a concurrency limit that changes the offered
load itself.

Scope, versus the neighbouring issues
-------------------------------------
Dispatch scheduling arithmetic (what times the timers emit, how a
concurrency level is split across workers) is unit-level and belongs to
#659. What only a real process with real sockets can show is whether the
generator keeps up with its own schedule and holds its semaphore under load,
so that is all this file asserts.

Known limit of the oracle
-------------------------
The timestamps come from the client, so this measures the load generator's
own view of what it offered. That is enough to catch a generator that falls
behind, a semaphore that admits the wrong number of requests, and a reportgen
that derives the rate wrongly, but not a bug in the timestamping itself. A
server that recorded arrivals independently would be strictly stronger and
this test can be retargeted at one later without changing its assertions.
"""

import json
import re
import statistics
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from utils.accuracy import assert_successful_run, request_body
from utils.benchmark import run_benchmark_minimal
from utils.llm_d_inference_sim import LLMDInferenceSimRunner
from utils.load_shape import (
    arrival_bin_counts,
    assert_arrivals_spread,
    assert_delivered_concurrency,
    assert_session_events_run_in_order,
    assert_session_starts_follow_rate,
    assert_stage_gap,
    assert_stage_order,
    assert_stage_rates,
    fraction_at_level,
    inflight_segments,
    max_inflight,
    mean_inflight,
    observed_send_rate,
    parse_generated_stage_rates,
    plateau_window,
    rate_tolerance,
    requests_by_stage,
    session_intervals,
    spread_tolerance,
)
from utils.net import get_free_port
from utils.testdata import extract_tarball

TEST_MODEL_NAME = "google/gemma-3-270m"
TEST_MODEL_TARBALL = "e2e/testdata/models/google_gemma-3-270m.tar.gz"

# Rate stage: 600 requests is the smallest count at which a Poisson stage can
# be held to a tolerance worth gating on (see rate_tolerance), and 40 qps is
# already exercised by the existing sim suite (test_llm_d_inference_sim runs
# 100 qps), so the client is not the bottleneck.
RATE = 40
DURATION = 15
EXPECTED_RATE_REQUESTS = RATE * DURATION

# Concurrency stages: pinned sim latencies put each request at roughly
# 150ms + 15 * 15ms = 375ms, so 12 rounds of requests is about 4.5s of load.
SIM_TTFT_MS = 150
SIM_ITL_MS = 15
OUTPUT_TOKENS = 16
ROUNDS = 12

# Multi-stage rate run: three stages at different rates. 5s per stage keeps the
# #735 constant tolerance at 12% for the slowest stage (12/n with n = 100),
# tight enough that a stage which inherits a neighbour's tail reads as a
# failure, while the whole run stays under a minute with the 3s intervals.
STAGE_RATES = (20, 40, 60)
STAGE_DURATION = 5
# Well above the one-second head start loadgen gives a stage to fill its queue,
# so a skipped interval cannot pass as a real gap.
STAGE_INTERVAL = 3

# Sweep probe: 200 requests scheduled over the probe's fixed 5s window (40 qps)
# with the pinned latency below, which holds about 15 requests in flight, so the
# probe's 0.5s sampling of in-flight requests has completions to measure. The
# generated stages are what the test checks, not the saturation value.
SWEEP_PROBE_REQUESTS = 200
SWEEP_NUM_STAGES = 3
SWEEP_STAGE_DURATION = 4
SWEEP_INTERVAL = 2


# Sim flags every test here passes, plus any extras the caller adds.
def _sim_args(*extra: str) -> list[str]:
    return [
        # Default max-num-seqs is 5. Server-side queueing does not change what
        # the client offers, but it does stretch request duration and with it
        # the length of the run, so keep every request scheduled immediately.
        *("--max-num-seqs", "64"),
        *extra,
    ]


# The `server:` block of a config pointed at the running sim.
def _server_block(sim: LLMDInferenceSimRunner, model_name: str) -> dict:
    return {
        "type": "vllm",
        "model_name": model_name,
        "base_url": f"http://{sim.host}:{sim.port}",
        "ignore_eos": True,
    }


# Sim flags for the concurrency tests: --time-to-first-token 150ms and
# --inter-token-latency 15ms with zero jitter. Request duration must not vary,
# or the length of the plateau moves with it.
def _pinned_latency_sim_args() -> list[str]:
    return _sim_args(
        # The sim parses latencies as Go durations. A bare number fails to start it.
        *("--time-to-first-token", f"{SIM_TTFT_MS}ms"),
        *("--inter-token-latency", f"{SIM_ITL_MS}ms"),
        *("--time-to-first-token-std-dev", "0"),
        *("--inter-token-latency-std-dev", "0"),
        *("--seed", "42"),
    )


# One concurrent stage of `num_requests` requests at `concurrency` across
# `num_workers` workers, with the given `data:` block and per-request output.
# A list of counts gives a multi-stage run, every stage at the same concurrency.
def _concurrent_stage_config(
    sim: LLMDInferenceSimRunner,
    model_name: str,
    model_path: str,
    data: dict,
    concurrency: int,
    num_workers: int,
    num_requests: int | list[int],
) -> dict:
    requests_per_stage = [num_requests] if isinstance(num_requests, int) else num_requests
    return {
        "data": data,
        "load": {
            "type": "concurrent",
            "stages": [{"num_requests": count, "concurrency_level": concurrency} for count in requests_per_stage],
            "num_workers": num_workers,
        },
        "api": {"type": "completion", "streaming": True},
        "server": _server_block(sim, model_name),
        "tokenizer": {"pretrained_model_name_or_path": str(model_path)},
        "report": {
            "request_lifecycle": {
                "summary": True,
                "per_stage": True,
                "per_request": True,
            },
        },
    }


# 600 requests at a configured 40 qps for 15s, constant and poisson. Pins
# count=600 and requested_rate=40, the reported send_duration/achieved_rate
# equal to the values recomputed from per-request starts, the achieved rate
# within rate_tolerance of 40, and the arrivals spread across the window.
@pytest.mark.asyncio
@pytest.mark.skipif(not LLMDInferenceSimRunner.is_available(), reason="local environment missing llm-d-inference-sim")
@pytest.mark.parametrize("arrival", ["constant", "poisson"])
async def test_achieved_rate_matches_configured_rate(arrival: str):
    """A fixed-rate stage must deliver the rate it was configured with.

    Three separate claims, deliberately not collapsed into one:

    1. reportgen's `achieved_rate` is the gaps over the span of send times,
       recomputed here from the raw per-request timestamps. Checking the
       reported value against the independent recomputation is what makes
       this more than a restatement of the tool's own summary.
    2. that rate matches the configured `rate` within a tolerance derived
       from the arrival process (see `rate_tolerance`), not from a number
       chosen after watching a run.
    3. the requests were spread across the stage. Claims 1 and 2 only look
       at the first and last send, so a generator that stalled and then
       sent everything in a burst would still pass them.
    """
    model_name = TEST_MODEL_NAME
    model_path = extract_tarball(TEST_MODEL_TARBALL)

    async with LLMDInferenceSimRunner(model_name, *_sim_args(), port=get_free_port()) as sim:
        result = await run_benchmark_minimal(
            {
                "data": {"type": "mock"},
                "load": {
                    "type": arrival,
                    "stages": [{"rate": RATE, "duration": DURATION}],
                    "num_workers": 2,
                },
                "api": {"type": "completion", "streaming": True},
                "server": _server_block(sim, model_name),
                "tokenizer": {"pretrained_model_name_or_path": str(model_path)},
                "report": {
                    "request_lifecycle": {
                        "summary": True,
                        "per_stage": True,
                        "per_request": True,
                    },
                },
            },
            timeout_sec=180,
        )

    entries = assert_successful_run(result, EXPECTED_RATE_REQUESTS)

    stage = result.reports["stage_0_lifecycle_metrics.json"]["load_summary"]
    assert stage["count"] == EXPECTED_RATE_REQUESTS
    assert stage["requested_rate"] == RATE, f"stage echoed requested_rate {stage['requested_rate']}, configured {RATE}"

    # (1) reportgen's derivation, against the same quantity recomputed from
    # the raw per-request send times. Exact: it is the same arithmetic on the
    # same data, so any drift here is a reportgen bug, not timing noise.
    send_duration, recomputed_rate = observed_send_rate(entries)
    assert stage["send_duration"] == pytest.approx(send_duration, rel=1e-9), (
        f"reported send_duration {stage['send_duration']} != {send_duration} recomputed from per-request starts"
    )
    assert stage["achieved_rate"] == pytest.approx(recomputed_rate, rel=1e-9), (
        f"reported achieved_rate {stage['achieved_rate']} != {recomputed_rate} recomputed from per-request starts"
    )

    # (2) the load-shape claim itself.
    tolerance = rate_tolerance(EXPECTED_RATE_REQUESTS, arrival)
    error = abs(recomputed_rate - RATE) / RATE
    assert error <= tolerance, (
        f"{arrival} stage delivered {recomputed_rate:.3f} req/s against a configured {RATE} req/s "
        f"({error:.1%} off, tolerance {tolerance:.1%} for n={EXPECTED_RATE_REQUESTS})"
    )

    # (3) the rate held throughout, not just on average between the first
    # and last send.
    assert_arrivals_spread(entries)


# Three stages at 20, 40 and 60 qps for 5s each, with a 3s interval. Pins each
# stage to its own count and rate by stage_id, the stages to non-overlapping
# windows, and at least 3s of dead time between them.
@pytest.mark.asyncio
@pytest.mark.skipif(not LLMDInferenceSimRunner.is_available(), reason="local environment missing llm-d-inference-sim")
async def test_each_stage_delivers_its_own_rate_across_boundaries():
    """A multi-stage run must deliver each stage's own load, in order, with the configured gap.

    #735 checks a single stage in isolation. A real run is a sequence, and the
    claim that matters there is per stage: stage N delivers stage N's
    configuration, not a blend with stage N-1's tail. The three assertions are
    kept separate on purpose, because a stage can keep the right request count
    at the wrong rate, the stages can interleave, and the interval can be
    skipped, and each failure shows up in exactly one of them.
    """
    model_name = TEST_MODEL_NAME
    model_path = extract_tarball(TEST_MODEL_TARBALL)

    async with LLMDInferenceSimRunner(model_name, *_sim_args(), port=get_free_port()) as sim:
        result = await run_benchmark_minimal(
            {
                "data": {"type": "mock"},
                "load": {
                    "type": "constant",
                    "stages": [{"rate": rate, "duration": STAGE_DURATION} for rate in STAGE_RATES],
                    "interval": STAGE_INTERVAL,
                    "num_workers": 2,
                },
                "api": {"type": "completion", "streaming": True},
                "server": _server_block(sim, model_name),
                "tokenizer": {"pretrained_model_name_or_path": str(model_path)},
                "report": {
                    "request_lifecycle": {
                        "summary": True,
                        "per_stage": True,
                        "per_request": True,
                    },
                },
            },
            timeout_sec=240,
        )

    planned = [int(rate * STAGE_DURATION) for rate in STAGE_RATES]
    entries = assert_successful_run(result, sum(planned))

    assert_stage_rates(entries, dict(enumerate(STAGE_RATES)), duration=STAGE_DURATION, arrival="constant")
    assert_stage_order(entries)
    assert_stage_gap(entries, STAGE_INTERVAL)

    # reportgen must echo each stage's own configuration, not the run's first
    # rate or a blended one: the per-stage report is what a reader compares the
    # delivered rate against.
    for stage_id, (rate, count) in enumerate(zip(STAGE_RATES, planned, strict=True)):
        load_summary = result.reports[f"stage_{stage_id}_lifecycle_metrics.json"]["load_summary"]
        assert load_summary["requested_rate"] == rate, (
            f"stage {stage_id} reported requested_rate {load_summary['requested_rate']}, configured {rate}"
        )
        assert load_summary["count"] == count, (
            f"stage {stage_id} reported {load_summary['count']} requests, its {rate}/s for {STAGE_DURATION}s plans {count}"
        )


# A sweep with a 200-request probe and three 4s stages generated from it. Pins
# every generated stage to the rate the run logged generating it, with the
# generated rates read from the CLI's own "Generated load stages" line.
@pytest.mark.asyncio
@pytest.mark.skipif(not LLMDInferenceSimRunner.is_available(), reason="local environment missing llm-d-inference-sim")
async def test_sweep_stages_deliver_the_rates_it_reports_generating():
    """Each stage a sweep generates must deliver the rate the sweep logged generating.

    A sweep's stages do not exist until it has measured a saturation point, so
    nothing in the config says what they should be. The run logs ``Generated
    load stages: [...]``; this reads that line and holds every stage to it,
    which is the only per-stage reference a sweep has.

    The saturation value itself is not asserted: it is a property of the server
    under test, and what #825 asks is that the generated stages are what the
    run then delivers.
    """
    model_name = TEST_MODEL_NAME
    model_path = extract_tarball(TEST_MODEL_TARBALL)

    async with LLMDInferenceSimRunner(model_name, *_pinned_latency_sim_args(), port=get_free_port()) as sim:
        result = await run_benchmark_minimal(
            {
                "data": {
                    "type": "synthetic",
                    "input_distribution": {"type": "fixed", "min": 32, "max": 32, "mean": 32},
                    "output_distribution": {
                        "type": "fixed",
                        "min": OUTPUT_TOKENS,
                        "max": OUTPUT_TOKENS,
                        "mean": OUTPUT_TOKENS,
                    },
                },
                "load": {
                    "type": "constant",
                    "interval": SWEEP_INTERVAL,
                    "sweep": {
                        "type": "linear",
                        "num_requests": SWEEP_PROBE_REQUESTS,
                        "timeout": 60,
                        "num_stages": SWEEP_NUM_STAGES,
                        "stage_duration": SWEEP_STAGE_DURATION,
                        # The median of the observed rates, not the 95th
                        # percentile: the generated stages then sit at or below
                        # the probe's own rate, so the client cannot become the
                        # bottleneck the test is measuring.
                        "saturation_percentile": 50,
                    },
                    "num_workers": 2,
                },
                "api": {"type": "completion", "streaming": True},
                "server": _server_block(sim, model_name),
                "tokenizer": {"pretrained_model_name_or_path": str(model_path)},
                "report": {
                    "request_lifecycle": {
                        "summary": True,
                        "per_stage": True,
                        "per_request": True,
                    },
                },
            },
            timeout_sec=300,
        )

    # A failed probe leaves no generated-stage line, so fail on the run itself
    # first rather than on the missing log line it causes.
    assert result.success, (
        f"the sweep run failed (rc={result.return_code}, timed_out={result.timed_out}):\n{result.stdout[-2000:]}"
    )
    generated = parse_generated_stage_rates(result.stdout)
    assert len(generated) == SWEEP_NUM_STAGES, (
        f"sweep generated {len(generated)} stages, configured {SWEEP_NUM_STAGES}: {generated}"
    )

    planned = [int(rate * SWEEP_STAGE_DURATION) for rate in generated]
    entries = assert_successful_run(result, sum(planned))

    assert_stage_rates(entries, dict(enumerate(generated)), duration=SWEEP_STAGE_DURATION, arrival="constant")
    assert_stage_order(entries)
    assert_stage_gap(entries, SWEEP_INTERVAL)

    for stage_id, rate in enumerate(generated):
        load_summary = result.reports[f"stage_{stage_id}_lifecycle_metrics.json"]["load_summary"]
        assert load_summary["requested_rate"] == pytest.approx(rate), (
            f"stage {stage_id} reported requested_rate {load_summary['requested_rate']}, the sweep logged generating {rate}"
        )
        assert load_summary["count"] == planned[stage_id], (
            f"stage {stage_id} reported {load_summary['count']} requests, its {rate}/s for "
            f"{SWEEP_STAGE_DURATION}s plans {planned[stage_id]}"
        )

    # config.yaml has load.stages [] and load.sweep.num_stages SWEEP_NUM_STAGES, the stages the sweep ran: no finding (#1252).
    validation = result.reports["validation.json"]["global"]
    assert validation["warnings"] == [], validation["warnings"]
    assert validation["errors"] == [], validation["errors"]


# concurrency_level 8 and 5 across 2 workers, 12 rounds each. Pins the
# reported concurrency field to the configured value, in-flight never above
# it, and time-weighted in-flight over the plateau within half a slot of it.
@pytest.mark.asyncio
@pytest.mark.skipif(not LLMDInferenceSimRunner.is_available(), reason="local environment missing llm-d-inference-sim")
@pytest.mark.parametrize(
    ("concurrency", "num_workers"),
    [
        pytest.param(8, 2, id="c8_w2_divisible"),
        # concurrency_level % num_workers != 0: workers get 3 and 2. The split
        # arithmetic is unit-tested, but nothing has checked that the sum of
        # the split semaphores is what actually goes on the wire.
        pytest.param(5, 2, id="c5_w2_remainder"),
    ],
)
async def test_delivered_concurrency_matches_configured_level(concurrency: int, num_workers: int):
    """A fixed-concurrency stage must hold exactly `concurrency_level` in flight.

    `load_summary` carries a `concurrency` field, but reportgen copies it
    straight off the stage config, so asserting on it proves only that the
    value was threaded through. The delivered value has to be reconstructed
    from the per-request start and end timestamps; that reconstruction is
    the actual oracle and `assert_delivered_concurrency` explains its window.

    `achieved_rate` is not asserted for this load type. `inference_perf/main.py`
    rewrites a concurrent stage to `rate=num_requests, duration=1`, so the
    whole stage is enqueued over one second and the workers' semaphores set
    the pace. `requested_rate` on a concurrent stage is therefore a dispatch
    detail, not a load-shape claim.
    """
    model_name = TEST_MODEL_NAME
    model_path = extract_tarball(TEST_MODEL_TARBALL)
    num_requests = concurrency * ROUNDS
    data = {
        "type": "synthetic",
        "input_distribution": {"type": "fixed", "min": 32, "max": 32, "mean": 32},
        "output_distribution": {"type": "fixed", "min": OUTPUT_TOKENS, "max": OUTPUT_TOKENS, "mean": OUTPUT_TOKENS},
    }

    async with LLMDInferenceSimRunner(model_name, *_pinned_latency_sim_args(), port=get_free_port()) as sim:
        result = await run_benchmark_minimal(
            _concurrent_stage_config(sim, model_name, model_path, data, concurrency, num_workers, num_requests),
            timeout_sec=180,
        )

    entries = assert_successful_run(result, num_requests)

    # Wiring check only, called out as such: this field is an echo of config.
    stage = result.reports["stage_0_lifecycle_metrics.json"]["load_summary"]
    assert stage["concurrency"] == concurrency, f"stage echoed concurrency {stage['concurrency']}, configured {concurrency}"

    # The load-shape claim: what was actually in flight.
    assert_delivered_concurrency(entries, concurrency)


# concurrency_level 8 across 2 workers, but every request is pinned to worker
# 0 (shared_prefix multi-turn with one group). Pins the same delivered
# concurrency of 8: the split must follow the pins, not the worker count.
@pytest.mark.asyncio
@pytest.mark.skipif(not LLMDInferenceSimRunner.is_available(), reason="local environment missing llm-d-inference-sim")
async def test_delivered_concurrency_holds_under_pinned_routing():
    """Pinned routing must not strand part of `concurrency_level` on idle workers.

    Datagens that need worker affinity set `preferred_worker_id`, and the
    load generator routes each such request to `id % num_workers`. If the
    pins reach fewer workers than `num_workers`, the workers they never reach
    still hold their share of the semaphore budget, so the run delivers less
    concurrency than configured and nothing in the report says so.

    The smallest such case is one pin: `shared_prefix` with multi-turn on
    and `num_groups: 1` sends every request to worker 0. With two workers
    and `concurrency_level: 8`, an even split would leave worker 0 holding 4.

    One prompt per request, so each request is round 0 of its own session:
    a later round of a session blocks inside the worker until the earlier
    round finishes, and that wait would show up as under-delivery for a
    reason unrelated to routing.
    """
    concurrency, num_workers = 8, 2
    model_name = TEST_MODEL_NAME
    model_path = extract_tarball(TEST_MODEL_TARBALL)
    num_requests = concurrency * ROUNDS
    data = {
        "type": "shared_prefix",
        "shared_prefix": {
            "num_groups": 1,
            "num_prompts_per_group": num_requests,
            "system_prompt_len": 16,
            "question_len": 16,
            "output_len": OUTPUT_TOKENS,
            "enable_multi_turn_chat": True,
        },
    }

    async with LLMDInferenceSimRunner(model_name, *_pinned_latency_sim_args(), port=get_free_port()) as sim:
        result = await run_benchmark_minimal(
            _concurrent_stage_config(sim, model_name, model_path, data, concurrency, num_workers, num_requests),
            timeout_sec=180,
        )

    entries = assert_successful_run(result, num_requests)
    assert_delivered_concurrency(entries, concurrency)


@pytest.mark.asyncio
@pytest.mark.skipif(not LLMDInferenceSimRunner.is_available(), reason="local environment missing llm-d-inference-sim")
async def test_conversation_replay_replenishes_ready_conversations():
    """Conversation turns refill their slots without lock waits or rollover overlap."""
    # A remainder split also proves preferred-worker routing keeps each slot
    # owned by one worker when conversation count is not divisible by workers.
    concurrency, num_workers = 5, 2
    model_name = TEST_MODEL_NAME
    model_path = extract_tarball(TEST_MODEL_TARBALL)
    num_requests = concurrency * 8
    data = {
        "type": "conversation_replay",
        "conversation_replay": {
            "seed": 42,
            "num_conversations": concurrency,
            "shared_system_prompt_len": 16,
            "turns_per_conversation": {"type": "fixed", "min": 4, "max": 4, "mean": 4},
            "input_tokens_per_turn": {"type": "fixed", "min": 16, "max": 16, "mean": 16},
            # Heterogeneous request durations force conversations to become ready
            # out of the fixed queue order that triggered #906.
            "output_tokens_per_turn": {"type": "uniform", "min": 4, "max": 32, "mean": 18},
            "tool_call_latency_sec": {"type": "fixed", "min": 1, "max": 1, "mean": 1},
            "max_model_len": 4096,
        },
    }

    async with LLMDInferenceSimRunner(model_name, *_pinned_latency_sim_args(), port=get_free_port()) as sim:
        benchmark_config = _concurrent_stage_config(sim, model_name, model_path, data, concurrency, num_workers, num_requests)
        # The stage leaves concurrency_level out on purpose: conversation replay sizes it
        # from num_conversations, which is set to concurrency above.
        del benchmark_config["load"]["stages"][0]["concurrency_level"]
        result = await run_benchmark_minimal(benchmark_config, timeout_sec=180)

    entries = assert_successful_run(result, num_requests)
    assert_delivered_concurrency(entries, concurrency)

    by_slot: dict[int, list[dict]] = {}
    for entry in entries:
        session_id = entry["info"]["extra_info"]["user_session"]
        if session_id.startswith("conv_"):
            slot = int(session_id.removeprefix("conv_"))
        else:
            # Rollover ids are stage_{stage}_slot_{slot}_convo_{n}.
            slot = int(session_id.split("_")[3])
        by_slot.setdefault(slot, []).append(entry)

    assert set(by_slot) == set(range(concurrency))
    assert any(len(slot_entries) > 4 for slot_entries in by_slot.values()), "expected at least one conversation rollover"

    gaps = []
    for slot_entries in by_slot.values():
        ordered = sorted(slot_entries, key=lambda entry: entry["start_time"])
        for previous, current in zip(ordered, ordered[1:], strict=False):
            gap = current["start_time"] - previous["end_time"]
            assert gap >= 0, f"conversation slot overlapped across rollover by {-gap:.3f}s"
            gaps.append(gap)

    assert gaps
    assert max(gaps) < 0.1, f"slowest conversation handoff took {max(gaps):.3f}s"
    assert sum(gaps) / len(gaps) < 0.2, f"conversation handoffs averaged {sum(gaps) / len(gaps):.3f}s"


# --- Multi-stage conversation replay (#929). --------------------------------
# #701 fixed a hang that only shows up at a stage boundary, and changed what
# stage 1+ requests carry (system prompt and history, where main sent the bare
# turn). Both were proven by a manual 3-stage run and by nothing in CI, which is
# what this test pins.
STAGES = 3
CONVERSATIONS = 4
NUM_WORKERS = 2
TURNS_PER_CONVERSATION = 3
ROUNDS_PER_STAGE = 2
SHARED_SYSTEM_PROMPT_LEN = 512
INPUT_TOKENS_PER_TURN = 8
CONVERSATION_OUTPUT_TOKENS = 8
REQUESTS_PER_STAGE = CONVERSATIONS * TURNS_PER_CONVERSATION * ROUNDS_PER_STAGE
EXPECTED_CONVERSATION_REQUESTS = REQUESTS_PER_STAGE * STAGES
CONVERSATIONS_PER_STAGE = REQUESTS_PER_STAGE // TURNS_PER_CONVERSATION
# A stage-boundary hang returns nothing: no traceback, no report, no exit. It
# has to fail on a clock instead of riding out the harness's own timeout, so the
# run gets one of its own. The shape below takes about 20s on the sim.
CONVERSATION_TIMEOUT_SEC = 180
# Stages 1+ regenerate the shared system prompt from a stage-derived seed, so
# its text -- and with it the exact token count -- differs from stage 0's even
# though its length does not. The band is for that drift, not for slop: #701's
# bug moved the count by two orders of magnitude.
FIRST_TURN_TOKEN_TOLERANCE = 0.05
FIRST_TURN_TOKEN_SLACK = 8


# A per-request report entry, cut down to the fields the conversation
# assertions below read.
def _conversation_entry(stage_id: int, session_id: str, start_time: float, input_tokens: int) -> dict:
    return {
        "stage_id": stage_id,
        "start_time": start_time,
        "end_time": start_time + 0.1,
        "info": {
            "extra_info": {"user_session": session_id},
            "request_metrics": {"text": {"input_tokens": input_tokens}},
        },
    }


# (stage, session id) -> how many requests that conversation turned. Keyed by
# stage as well as session because a stage re-primes its slots under the id the
# previous stage rolled them over to, so one id names a conversation in each.
def _turns_per_conversation(entries: list[dict]) -> dict[tuple[int, str], int]:
    counts: dict[tuple[int, str], int] = {}
    for entry in entries:
        key = (int(entry["stage_id"]), str(entry["info"]["extra_info"]["user_session"]))
        counts[key] = counts.get(key, 0) + 1
    return counts


# stage id -> the input tokens of every conversation's first turn in it, in
# start order. Turns are serialized by the session lock, so a conversation's
# earliest-starting request is its turn 0.
def _first_turn_input_tokens(entries: list[dict]) -> dict[int, list[int]]:
    earliest: dict[tuple[int, str], dict] = {}
    for entry in entries:
        key = (int(entry["stage_id"]), str(entry["info"]["extra_info"]["user_session"]))
        held = earliest.get(key)
        if held is None or entry["start_time"] < held["start_time"]:
            earliest[key] = entry

    by_stage: dict[int, list[dict]] = {}
    for (stage_id, _), entry in earliest.items():
        by_stage.setdefault(stage_id, []).append(entry)

    return {
        stage_id: [
            int(entry["info"]["request_metrics"]["text"]["input_tokens"])
            for entry in sorted(stage, key=lambda e: e["start_time"])
        ]
        for stage_id, stage in sorted(by_stage.items())
    }


# Extract the slot from initial or rollover session IDs. A re-primed session
# may retain the previous stage's prefix; the report's stage_id is authoritative.
def _conversation_slot(session_id: str) -> int:
    match = re.fullmatch(r"conv_(\d+)", session_id) or re.fullmatch(r"stage_\d+_slot_(\d+)_convo_\d+", session_id)
    assert match is not None, f"unexpected conversation session ID: {session_id}"
    slot = int(match.group(1))
    assert 0 <= slot < CONVERSATIONS, f"unexpected conversation slot: {slot}"
    return slot


# No conversation may exceed its blueprint. Only the last conversation in each
# (stage, slot) may be short when the stage exhausts its request budget. Slots
# advance independently, so the number of conversations need not be exactly 8.
# Returns {stage: conversations}; every stage must still deliver all 24 requests.
def assert_conversations_match_blueprint(entries: list[dict]) -> dict[int, int]:
    turns = _turns_per_conversation(entries)
    first_starts: dict[tuple[int, str], float] = {}
    for entry in entries:
        key = (int(entry["stage_id"]), str(entry["info"]["extra_info"]["user_session"]))
        start = float(entry["start_time"])
        first_starts[key] = min(first_starts.get(key, start), start)

    last_by_slot: dict[tuple[int, int], tuple[int, str]] = {}
    for key in sorted(first_starts, key=lambda key: first_starts[key]):
        stage_id, session_id = key
        last_by_slot[(stage_id, _conversation_slot(session_id))] = key
    terminal = set(last_by_slot.values())
    misfit = {
        key: count
        for key, count in turns.items()
        if count > TURNS_PER_CONVERSATION or (count < TURNS_PER_CONVERSATION and key not in terminal)
    }
    assert not misfit, (
        f"conversations must have {TURNS_PER_CONVERSATION} turns, except short terminal conversations; these (stage, session) "
        f"pairs ran longer or shorter: {misfit}"
    )

    per_stage: dict[int, int] = {}
    requests_per_stage: dict[int, int] = {}
    for (stage_id, _), count in turns.items():
        per_stage[stage_id] = per_stage.get(stage_id, 0) + 1
        requests_per_stage[stage_id] = requests_per_stage.get(stage_id, 0) + count

    assert sorted(per_stage) == list(range(STAGES)), (
        f"expected a conversation in each of stages {list(range(STAGES))}, got {sorted(per_stage)}"
    )
    for stage_id, count in requests_per_stage.items():
        assert count == REQUESTS_PER_STAGE, f"stage {stage_id} ran {count} requests, expected {REQUESTS_PER_STAGE}"
    return per_stage


# A conversation's first turn carries the stage's system prompt plus one turn's
# input. Stage 1+ must carry it exactly as stage 0 does: before #701 a slot
# re-primed at the stage boundary sent the bare turn, roughly
# INPUT_TOKENS_PER_TURN tokens against stage 0's few hundred.
def assert_first_turns_match_stage_zero(entries: list[dict]) -> None:
    first_turns = _first_turn_input_tokens(entries)
    assert 0 in first_turns, "stage 0 sent no requests, so there is no baseline to compare against"
    baseline = int(statistics.median(first_turns[0]))

    # Guards the comparison below from passing vacuously: were the system prompt
    # missing everywhere, every stage would agree on the bare turn.
    assert baseline > 4 * INPUT_TOKENS_PER_TURN, (
        f"stage 0's first turn sent {baseline} input tokens, barely more than the {INPUT_TOKENS_PER_TURN}-token "
        f"turn prompt, so the {SHARED_SYSTEM_PROMPT_LEN}-token system prompt never made it into the request"
    )

    allowed = max(FIRST_TURN_TOKEN_SLACK, FIRST_TURN_TOKEN_TOLERANCE * baseline)
    # Include stage 0: its median can hide a rollover that lost the system prompt.
    for stage_id in range(STAGES):
        values = first_turns.get(stage_id, [])
        assert values, f"stage {stage_id} started no conversation"
        for value in values:
            assert abs(value - baseline) <= allowed, (
                f"stage {stage_id} first turn sent {value} input tokens against stage 0's {baseline} "
                f"(drift allowed {allowed:.0f}): the system prompt did not survive the stage boundary"
            )


@pytest.mark.asyncio
@pytest.mark.skipif(not LLMDInferenceSimRunner.is_available(), reason="local environment missing llm-d-inference-sim")
async def test_conversation_replay_survives_three_stage_boundaries():
    """A conversation_replay run must carry its sessions across two stage boundaries.

    Three stages, every request delivered, no conversation longer than its
    blueprint, and stages 1 and 2 starting their conversations with the same
    first-turn prompt stage 0 does.
    """
    model_name = TEST_MODEL_NAME
    model_path = extract_tarball(TEST_MODEL_TARBALL)
    data = {
        "type": "conversation_replay",
        "conversation_replay": {
            "seed": 42,
            "num_conversations": CONVERSATIONS,
            # Fixed per-turn sizes keep every conversation's token shape the same
            # in every stage, which is what the first-turn comparison needs: only
            # the regenerated system prompt text differs.
            "shared_system_prompt_len": SHARED_SYSTEM_PROMPT_LEN,
            "turns_per_conversation": {
                "type": "fixed",
                "min": TURNS_PER_CONVERSATION,
                "max": TURNS_PER_CONVERSATION,
                "mean": TURNS_PER_CONVERSATION,
            },
            "input_tokens_per_turn": {
                "type": "fixed",
                "min": INPUT_TOKENS_PER_TURN,
                "max": INPUT_TOKENS_PER_TURN,
                "mean": INPUT_TOKENS_PER_TURN,
            },
            "output_tokens_per_turn": {
                "type": "fixed",
                "min": CONVERSATION_OUTPUT_TOKENS,
                "max": CONVERSATION_OUTPUT_TOKENS,
                "mean": CONVERSATION_OUTPUT_TOKENS,
            },
            "max_model_len": 4096,
        },
    }

    async with LLMDInferenceSimRunner(model_name, *_pinned_latency_sim_args(), port=get_free_port()) as sim:
        result = await run_benchmark_minimal(
            _concurrent_stage_config(
                sim,
                model_name,
                model_path,
                data,
                CONVERSATIONS,
                NUM_WORKERS,
                [REQUESTS_PER_STAGE] * STAGES,
            ),
            timeout_sec=CONVERSATION_TIMEOUT_SEC,
        )

    # The #701 failure mode is a stage that never finishes: before the fix the
    # run never returns from stage 2, with no traceback and no report. Fail on the
    # clock first, so that shows up here as a timeout with the log attached.
    assert not result.timed_out, (
        f"the run did not finish within {CONVERSATION_TIMEOUT_SEC}s: a hang at a stage boundary (#701) "
        f"looks exactly like this. Last CLI output:\n{result.stdout[-2000:]}"
    )

    entries = assert_successful_run(result, EXPECTED_CONVERSATION_REQUESTS)
    assert result.reports is not None

    # The boundary was crossed three times: every stage reported its own load and
    # logged completion. A stage that was skipped, or that had to terminate a
    # worker wedged on the barrier, shows up here first.
    for stage_id in range(STAGES):
        assert f"Stage {stage_id} - run completed" in result.stdout, (
            f"stage {stage_id} did not complete cleanly:\n{result.stdout}"
        )
        stage_report_name = f"stage_{stage_id}_lifecycle_metrics.json"
        assert stage_report_name in result.reports, f"missing {stage_report_name} in {sorted(result.reports)}"
        stage_report = result.reports[stage_report_name]
        assert stage_report["successes"]["count"] == REQUESTS_PER_STAGE
        assert stage_report["failures"]["count"] == 0

    assert_conversations_match_blueprint(entries)
    assert_first_turns_match_stage_zero(entries)


# 8 blueprints, 4 concurrent slots, 2 workers, 2 turns each. At 24 requests per
# worker that is three passes over the 4 blueprints each worker is routed, so a
# scheduler that keeps every slot on its original blueprint (the pre-#1048
# behaviour) can only ever open the first 2 conversations per worker.
@pytest.mark.asyncio
@pytest.mark.skipif(not LLMDInferenceSimRunner.is_available(), reason="local environment missing llm-d-inference-sim")
async def test_conversation_replay_covers_the_pool_below_concurrency():
    """A pool larger than the concurrency level must still be fully dispatched."""
    concurrency, num_workers, pool_size = 4, 2, 8
    num_requests = 48
    model_name = TEST_MODEL_NAME
    model_path = extract_tarball(TEST_MODEL_TARBALL)
    data = {
        "type": "conversation_replay",
        "conversation_replay": {
            "seed": 42,
            "num_conversations": pool_size,
            "shared_system_prompt_len": 16,
            "turns_per_conversation": {"type": "fixed", "min": 2, "max": 2, "mean": 2},
            "input_tokens_per_turn": {"type": "fixed", "min": 16, "max": 16, "mean": 16},
            "output_tokens_per_turn": {"type": "fixed", "min": OUTPUT_TOKENS, "max": OUTPUT_TOKENS, "mean": OUTPUT_TOKENS},
            "max_model_len": 4096,
        },
    }

    async with LLMDInferenceSimRunner(model_name, *_pinned_latency_sim_args(), port=get_free_port()) as sim:
        result = await run_benchmark_minimal(
            _concurrent_stage_config(sim, model_name, model_path, data, concurrency, num_workers, num_requests),
            timeout_sec=180,
        )

    entries = assert_successful_run(result, num_requests)

    # The prompt a conversation opens with is generated per blueprint, so the
    # opening request of each session names the blueprint that slot was on.
    openings: dict[str, dict] = {}
    for entry in entries:
        session_id = entry["info"]["extra_info"]["user_session"]
        opened = openings.get(session_id)
        if opened is None or entry["start_time"] < opened["start_time"]:
            openings[session_id] = entry

    # Workers are pinned to slots by preferred_worker_id, so slot % num_workers
    # names the worker that ran a conversation. Session ids carry the slot:
    # `conv_{slot}` before a slot's first rollover, and
    # `stage_{stage}_slot_{slot}_convo_{n}` after it.
    def slot_of(session_id: str) -> int:
        if session_id.startswith("conv_"):
            return int(session_id.removeprefix("conv_"))
        return int(session_id.split("_")[3])

    by_worker: dict[int, set[str]] = {worker: set() for worker in range(num_workers)}
    for session_id, entry in openings.items():
        worker = slot_of(session_id) % num_workers
        by_worker[worker].add(request_body(entry)["prompt"])

    # Routing hands each worker half of the token stream, so each of its slots
    # must rotate through its own 4 blueprints and never touch the other half.
    for worker, prompts in by_worker.items():
        assert len(prompts) == pool_size // num_workers, (
            f"worker {worker} dispatched {len(prompts)} blueprints, expected {pool_size // num_workers}"
        )
    assert by_worker[0].isdisjoint(by_worker[1]), "a blueprint was dispatched by both workers"


# --- Session replay (#824). --------------------------------------------------
# trace_session_replay is the load type every shipped agentic config uses, and
# the pool that holds `concurrent_sessions` in flight was only unit-tested
# against a client double. These run it against the sim.
#
# The corpus is written per test: identical sessions, each a chain of events
# with no recorded wait between them, so a session is on the wire from its
# first request to its last and how long it lasts is known.

# Events in each session's chain.
EVENTS_PER_SESSION = 3

# Taken off each session's end before sessions in flight are counted: the pool
# frees a slot just before the client stamps the last request's end_time (see
# session_intervals). Measured handoffs against the sim are 1ms to 2ms.
SESSION_RELEASE_LEAD = 0.01


# Writes `sessions` OTel trace files into `directory`, one session each: a chat
# of `EVENTS_PER_SESSION` turns where each span starts the moment the previous
# one ends, so the replay graph is a chain with no wait between events.
def _write_chain_traces(directory: Path, sessions: int) -> None:
    recorded_at = datetime(2026, 1, 1, 10, 0, 0)
    for session in range(sessions):
        trace_id = f"chain_{session:03d}"
        messages: list[dict[str, str]] = []
        spans = []
        for event in range(EVENTS_PER_SESSION):
            messages = [*messages, {"role": "user", "content": f"Question {event} of session {session}."}]
            answer = f"Answer {event}."
            spans.append(
                {
                    "trace_id": trace_id,
                    "span_id": f"event_{event}",
                    "parent_span_id": None,
                    "name": "chat gpt-4",
                    "kind": "SPAN_KIND_INTERNAL",
                    "start_time": (recorded_at + timedelta(seconds=event)).isoformat(timespec="microseconds"),
                    "end_time": (recorded_at + timedelta(seconds=event + 1)).isoformat(timespec="microseconds"),
                    "attributes": {
                        "gen_ai.operation.name": "chat",
                        "gen_ai.provider.name": "openai",
                        "gen_ai.request.model": "gpt-4",
                        # Replay sizes the request from the recorded usage, so this is what
                        # pins every response at OUTPUT_TOKENS and every request at about 375ms.
                        "gen_ai.usage.output_tokens": OUTPUT_TOKENS,
                        "gen_ai.input.messages": json.dumps(messages),
                        "gen_ai.output.text": answer,
                    },
                    "resource_attributes": {"service.name": "test-service"},
                    "status": {"code": 1, "message": ""},
                }
            )
            messages = [*messages, {"role": "assistant", "content": answer}]
        trace = {
            "trace_id": trace_id,
            "span_count": EVENTS_PER_SESSION,
            "collected_at": recorded_at.isoformat(),
            "spans": spans,
        }
        (directory / f"{trace_id}.json").write_text(json.dumps(trace))


# One trace_session_replay stage over the traces in `trace_directory`, with the
# given `stage` block, worker count and per-worker request permits.
def _session_stage_config(
    sim: LLMDInferenceSimRunner,
    model_name: str,
    model_path: str,
    trace_directory: Path,
    stage: dict,
    num_workers: int,
    worker_max_concurrency: int,
) -> dict:
    return {
        "data": {
            "type": "otel_trace_replay",
            "otel_trace_replay": {
                "trace_directory": str(trace_directory),
                "use_static_model": True,
                "static_model_name": model_name,
            },
        },
        "load": {
            "type": "trace_session_replay",
            "stages": [stage],
            "num_workers": num_workers,
            "worker_max_concurrency": worker_max_concurrency,
        },
        "api": {"type": "chat", "streaming": True},
        "server": _server_block(sim, model_name),
        "tokenizer": {"pretrained_model_name_or_path": str(model_path)},
        "report": {
            "request_lifecycle": {
                "summary": True,
                "per_stage": True,
                "per_request": True,
            },
        },
    }


# 40 sessions of 3 chained events, concurrent_sessions 4, 2 workers with ample permits.
# Pins all 120 requests succeeding, sessions in flight never above 4 and within half a
# slot of 4 on the plateau, and each session's events sent in chain order, one at a time.
@pytest.mark.asyncio
@pytest.mark.skipif(not LLMDInferenceSimRunner.is_available(), reason="local environment missing llm-d-inference-sim")
async def test_session_replay_holds_concurrent_sessions(tmp_path: Path):
    """A session stage must hold `concurrent_sessions` sessions in flight and honor each session's chain.

    Sessions in flight are reconstructed from the per-request timestamps
    grouped by session id (`session_intervals`), not read from the session
    report, so the pool is checked from the wire.
    """
    model_name = TEST_MODEL_NAME
    model_path = extract_tarball(TEST_MODEL_TARBALL)
    sessions, concurrent_sessions = 40, 4
    _write_chain_traces(tmp_path, sessions)

    async with LLMDInferenceSimRunner(model_name, *_pinned_latency_sim_args(), port=get_free_port()) as sim:
        result = await run_benchmark_minimal(
            _session_stage_config(
                sim,
                model_name,
                model_path,
                tmp_path,
                {"concurrent_sessions": concurrent_sessions},
                num_workers=2,
                worker_max_concurrency=100,
            ),
            timeout_sec=180,
        )

    entries = assert_successful_run(result, sessions * EVENTS_PER_SESSION)
    # The fixture pins the response length, and with it how long a session lasts.
    assert {request_body(entry)["max_tokens"] for entry in entries} == {OUTPUT_TOKENS}
    intervals = session_intervals(entries, release_lead=SESSION_RELEASE_LEAD)
    assert len(intervals) == sessions

    assert_delivered_concurrency(intervals, concurrent_sessions)
    assert_session_events_run_in_order(entries, EVENTS_PER_SESSION)


# 24 sessions of 3 chained events, concurrent_sessions 4, one worker with 2 request permits.
# Pins all 72 requests succeeding, requests in flight never above 2 and within half a slot
# of 2, and sessions in flight peaking at exactly 4 and averaging above 2.5.
@pytest.mark.asyncio
@pytest.mark.skipif(not LLMDInferenceSimRunner.is_available(), reason="local environment missing llm-d-inference-sim")
async def test_session_replay_request_permits_cap_requests_not_sessions(tmp_path: Path):
    """`worker_max_concurrency` below `concurrent_sessions` caps requests, and the pool still admits its sessions.

    Since #901 an event takes a permit only when it is ready to send, so a
    session that is waiting holds none. With 2 permits and 4 sessions the pool
    admits 4, two of them send at a time, and the other two wait their turn.

    Sessions in flight are not held to `concurrent_sessions` on average.
    Measured from the wire, a session whose first request is still queued for a
    permit has not started, so the average comes out near 3.3 of 4 here, and
    how far below the configured value it falls depends on the ratio of permits
    to sessions. What is pinned is that the pool admits more sessions than
    there are permits: the peak reaches 4 and the average stays above
    permits + 0.5. A pool held back to the permits would sit at 2.
    """
    model_name = TEST_MODEL_NAME
    model_path = extract_tarball(TEST_MODEL_TARBALL)
    sessions, concurrent_sessions, permits = 24, 4, 2
    _write_chain_traces(tmp_path, sessions)

    async with LLMDInferenceSimRunner(model_name, *_pinned_latency_sim_args(), port=get_free_port()) as sim:
        result = await run_benchmark_minimal(
            _session_stage_config(
                sim,
                model_name,
                model_path,
                tmp_path,
                {"concurrent_sessions": concurrent_sessions},
                num_workers=1,
                worker_max_concurrency=permits,
            ),
            timeout_sec=180,
        )

    entries = assert_successful_run(result, sessions * EVENTS_PER_SESSION)

    assert_delivered_concurrency(entries, permits)

    intervals = session_intervals(entries, release_lead=SESSION_RELEASE_LEAD)
    segments = inflight_segments(intervals)
    peak_sessions = max_inflight(segments)
    assert peak_sessions == concurrent_sessions, (
        f"sessions in flight peaked at {peak_sessions}, the pool should admit concurrent_sessions={concurrent_sessions}"
    )
    mean_sessions = mean_inflight(segments, plateau_window(intervals, concurrent_sessions))
    assert mean_sessions > permits + 0.5, (
        f"sessions in flight averaged {mean_sessions:.3f}, no more than the {permits} request permits allow: "
        f"waiting sessions are being held out of the pool"
    )
    assert_session_events_run_in_order(entries, EVENTS_PER_SESSION)


# 12 sessions of 3 chained events at session_rate 4 per second, concurrent_sessions 16
# so the pool never holds one back. Pins all 36 requests succeeding and every session
# starting within a 100ms band of its slot on a 4 per second schedule.
@pytest.mark.asyncio
@pytest.mark.skipif(not LLMDInferenceSimRunner.is_available(), reason="local environment missing llm-d-inference-sim")
async def test_session_replay_respects_session_rate(tmp_path: Path):
    """`session_rate` must bound how fast sessions start when the pool has room for all of them."""
    model_name = TEST_MODEL_NAME
    model_path = extract_tarball(TEST_MODEL_TARBALL)
    sessions, session_rate = 12, 4.0
    _write_chain_traces(tmp_path, sessions)

    async with LLMDInferenceSimRunner(model_name, *_pinned_latency_sim_args(), port=get_free_port()) as sim:
        result = await run_benchmark_minimal(
            _session_stage_config(
                sim,
                model_name,
                model_path,
                tmp_path,
                {"concurrent_sessions": 16, "session_rate": session_rate},
                num_workers=2,
                worker_max_concurrency=100,
            ),
            timeout_sec=180,
        )

    entries = assert_successful_run(result, sessions * EVENTS_PER_SESSION)
    assert len(session_intervals(entries)) == sessions

    assert_session_starts_follow_rate(entries, session_rate)


# --- Helper self-tests: prove the assertions can actually fail. -------------
# Same guard as the golden accuracy suite: a load-shape assertion that cannot
# go red is worse than no assertion, because it reads as coverage. These run
# without the sim, so the reasoning stays checked even where the binary is
# absent.


# `delivered` requests in flight for `rounds` rounds, each taking `duration`.
# Round r has all `delivered` requests start at r*duration and end at
# (r+1)*duration, so in-flight is exactly `delivered` throughout.
def _closed_loop_entries(delivered: int, rounds: int, duration: float = 1.0) -> list[dict]:
    return [{"start_time": r * duration, "end_time": (r + 1) * duration} for r in range(rounds) for _ in range(delivered)]


# `n` requests spread evenly over `duration` seconds, one every duration/n.
def _even_entries(n: int, duration: float) -> list[dict]:
    return [{"start_time": i * duration / n, "end_time": i * duration / n + 0.1} for i in range(n)]


# Pins rate_tolerance at known n: poisson 2500 -> 8% (4/sqrt(n)), constant
# 2500 -> the 5% floor, poisson 10000 -> the floor too. Rejects an unknown
# arrival name and n=1.
def test_rate_tolerance_is_a_function_of_n_and_arrival():
    # Poisson tightens as 1/sqrt(n), constant as 1/n, so at equal n the
    # Poisson budget is the looser of the two.
    assert rate_tolerance(2_500, "poisson") == pytest.approx(0.08)  # 4/sqrt(n), above the floor
    assert rate_tolerance(2_500, "constant") == pytest.approx(0.05)  # 12/n is below the floor here
    assert rate_tolerance(2_500, "poisson") > rate_tolerance(2_500, "constant")
    assert rate_tolerance(10_000, "poisson") < rate_tolerance(2_500, "poisson")
    # The floor is a floor for both: no request count buys a tolerance under 5%.
    assert rate_tolerance(10_000, "poisson") == pytest.approx(0.05)
    with pytest.raises(ValueError, match="unknown arrival process"):
        rate_tolerance(100, "lognormal")
    with pytest.raises(ValueError, match="meaningless"):
        rate_tolerance(1, "constant")


# 4 requests at 0, 1, 2, 3s. Pins send_duration=3.0 and achieved_rate=3/3,
# the same gaps-over-span arithmetic reportgen uses.
def test_observed_send_rate_matches_reportgen_arithmetic():
    entries = [{"start_time": t, "end_time": t + 0.5} for t in [0.0, 1.0, 2.0, 3.0]]
    send_duration, rate = observed_send_rate(entries)
    assert send_duration == pytest.approx(3.0)
    # 4 requests spanning 3s are 3 gaps, so the 1.0/s they were sent at.
    assert rate == pytest.approx(1.0)


# 10 requests at 0, 1, ..., 9s in 5 slices. Pins counts [2, 2, 2, 2, 2]: the
# last start (9.0) lands in the final slice, not one past it.
def test_arrival_bin_counts_slices_the_send_window():
    entries = [{"start_time": float(t), "end_time": t + 0.5} for t in range(10)]
    assert arrival_bin_counts(entries, 5) == [2, 2, 2, 2, 2]
    with pytest.raises(ValueError, match="at least two bins"):
        arrival_bin_counts(entries, 1)


# 401 requests configured at 40 qps for 10s: one at t=0 and 400 at t=10.
# observed_send_rate reads exactly 40 qps (400 gaps / 10s) and passes the rate
# check; assert_arrivals_spread fails it, with 4 empty slices out of 5.
def test_arrivals_spread_rejects_a_burst_the_rate_check_accepts():
    entries = [{"start_time": 0.0, "end_time": 0.5}] + [{"start_time": 10.0, "end_time": 10.5}] * 400
    _, rate = observed_send_rate(entries)
    assert rate == pytest.approx(40.0)
    assert abs(rate - 40.0) / 40.0 <= rate_tolerance(401, "constant")
    with pytest.raises(AssertionError, match="not spread"):
        assert_arrivals_spread(entries)


# 600 requests one every 25ms over 15s. Pins that an even spread passes, and
# that the per-slice tolerance at n=600, 5 slices is 4.5/sqrt(120), about 41%.
def test_arrivals_spread_accepts_even_arrivals():
    assert_arrivals_spread(_even_entries(600, 15.0))
    assert spread_tolerance(600, 5) == pytest.approx(4.5 / 120**0.5)


# Two requests, one covering 0-3s and one 1-2s. Pins segments
# [(0,1,1), (1,2,2), (2,3,1)], peak 2, time-weighted mean 4/3 over 0-3s, and
# one third of that window spent at exactly 2.
def test_inflight_reconstruction_counts_overlap():
    segments = inflight_segments(
        [
            {"start_time": 0.0, "end_time": 3.0},
            {"start_time": 1.0, "end_time": 2.0},
        ]
    )
    assert segments == [(0.0, 1.0, 1), (1.0, 2.0, 2), (2.0, 3.0, 1)]
    assert max_inflight(segments) == 2
    assert mean_inflight(segments, (0.0, 3.0)) == pytest.approx(4.0 / 3.0)
    assert fraction_at_level(segments, (0.0, 3.0), 2) == pytest.approx(1.0 / 3.0)


# One request 0-1s and its replacement 1-2s. Pins peak in-flight 1, not 2:
# at t=1 the end is applied before the start.
def test_inflight_reconstruction_does_not_double_count_a_handoff():
    segments = inflight_segments(
        [
            {"start_time": 0.0, "end_time": 1.0},
            {"start_time": 1.0, "end_time": 2.0},
        ]
    )
    assert max_inflight(segments) == 1


# A perfect closed loop at 4 in flight for 5 rounds of 1s. Pins the plateau
# window (0.0, 4.0): the 4th earliest start is still 0.0, and the window ends
# at the last start, before the drain. One round is too few for a window.
def test_plateau_window_excludes_ramp_up_and_drain():
    entries = _closed_loop_entries(delivered=4, rounds=5)
    assert plateau_window(entries, 4) == (0.0, 4.0)
    with pytest.raises(ValueError, match="need at least"):
        plateau_window(_closed_loop_entries(delivered=4, rounds=1), 4)


# A perfect closed loop at 8 in flight, checked against a configured 8. Passes.
def test_delivered_concurrency_accepts_a_faithful_closed_loop():
    assert_delivered_concurrency(_closed_loop_entries(delivered=8, rounds=6), 8)


# A closed loop holding 7 in flight, checked against a configured 8. Fails on
# the plateau average: the #633 failure mode, where a distribution bug
# throttles the run to concurrency_level - 1 and every other e2e still passes.
def test_delivered_concurrency_rejects_under_delivery():
    with pytest.raises(AssertionError, match="averaged"):
        assert_delivered_concurrency(_closed_loop_entries(delivered=7, rounds=6), 8)


# A closed loop holding 9 in flight, checked against a configured 8. Fails on
# the peak: the semaphore is an upper bound.
def test_delivered_concurrency_rejects_over_delivery():
    with pytest.raises(AssertionError, match="peaked at"):
        assert_delivered_concurrency(_closed_loop_entries(delivered=9, rounds=6), 8)


# --- Helper self-tests for the stage-boundary assertions. --------------------
# Same rule as above: an assertion that cannot go red reads as coverage without
# being any, and none of these need the sim.


# `int(rate * duration)` requests of one stage starting at `start`, one every
# 1/rate seconds, each ending `latency` later. The starts are evenly spaced, so
# the stage's delivered rate is exactly `rate`.
def _rate_stage_entries(stage_id: int, rate: float, start: float, duration: float, *, latency: float = 0.1) -> list[dict]:
    return [
        {"stage_id": stage_id, "start_time": start + i / rate, "end_time": start + i / rate + latency}
        for i in range(int(rate * duration))
    ]


# Three requests, two in stage 1 and one in stage 0, listed out of order. Pins
# stage keys in ascending order and each stage's starts sorted.
def test_requests_by_stage_groups_and_orders():
    by_stage = requests_by_stage(
        [
            {"stage_id": 1, "start_time": 5.0, "end_time": 5.5},
            {"stage_id": 0, "start_time": 2.0, "end_time": 2.5},
            {"stage_id": 1, "start_time": 4.0, "end_time": 4.5},
        ]
    )
    assert list(by_stage) == [0, 1]
    assert [entry["start_time"] for entry in by_stage[0]] == [2.0]
    assert [entry["start_time"] for entry in by_stage[1]] == [4.0, 5.0]


# An entry with no stage_id, and a run with no entries at all. Both are refused:
# the first cannot be attributed, the second would let every per-stage check
# pass vacuously.
def test_requests_by_stage_refuses_unattributed_and_empty_runs():
    with pytest.raises(ValueError, match="no stage_id"):
        requests_by_stage([{"start_time": 0.0, "end_time": 1.0}])
    with pytest.raises(ValueError, match="no request entries"):
        requests_by_stage([])


# Three stages at 20, 40 and 60 qps for 5s each, one after another. Pins that
# per-stage counts (100/200/300) and per-stage rates both pass.
def test_stage_rates_accept_each_stage_at_its_own_rate():
    entries = _rate_stage_entries(0, 20, 0.0, 5) + _rate_stage_entries(1, 40, 10.0, 5) + _rate_stage_entries(2, 60, 20.0, 5)
    assert_stage_rates(entries, {0: 20, 1: 40, 2: 60}, duration=5, arrival="constant")


# Stage 1 keeps its planned 200 requests, but the first 100 arrive at stage 0's
# 20 qps before the rest arrive at 40 qps: the count matches while the span
# stretches, which is what a stage boundary blend looks like. The rate check
# must fail it (199 gaps over 7.475s is 26.6/s, 34% under 40).
def test_stage_rates_reject_a_stage_that_keeps_its_neighbours_tail():
    entries = _rate_stage_entries(0, 20, 0.0, 5)
    entries += _rate_stage_entries(1, 20, 5.0, 5)
    entries += _rate_stage_entries(1, 40, 10.0, 2.5)
    with pytest.raises(AssertionError, match="stage 1 delivered"):
        assert_stage_rates(entries, {0: 20, 1: 40}, duration=5, arrival="constant")


# Stage 1 loses 10 of its planned 200 requests. The count check must fail
# before the rate check can pass on the 190 it kept.
def test_stage_rates_reject_a_stage_that_lost_requests():
    entries = _rate_stage_entries(0, 20, 0.0, 5) + _rate_stage_entries(1, 40, 10.0, 5)[10:]
    with pytest.raises(AssertionError, match="sent 190 requests"):
        assert_stage_rates(entries, {0: 20, 1: 40}, duration=5, arrival="constant")


# A configured stage that produced no requests at all, e.g. a run that stopped
# after stage 0. Refused before any per-stage comparison, so a missing stage is
# never read as a passing one.
def test_stage_rates_reject_a_missing_stage():
    entries = _rate_stage_entries(0, 20, 0.0, 5)
    with pytest.raises(AssertionError, match=r"covers stages \[0\], configured stages are \[0, 1\]"):
        assert_stage_rates(entries, {0: 20, 1: 40}, duration=5, arrival="constant")


# Two stages back to back: stage 0 sends 0-5s, stage 1 sends 8-13s. Pins that
# non-overlapping stages pass.
def test_stage_order_accepts_sequential_stages():
    assert_stage_order(_rate_stage_entries(0, 10, 0.0, 5) + _rate_stage_entries(1, 10, 8.0, 5))


# Stage 0's last request is moved from 4.9s to 7.5s, still before stage 1's
# first at 8.0s. Pins that a late start is allowed as long as it precedes the
# next stage.
def test_stage_order_accepts_a_late_start_that_still_precedes_the_next_stage():
    entries = _rate_stage_entries(0, 10, 0.0, 5) + _rate_stage_entries(1, 10, 8.0, 5)
    entries[49]["start_time"] = 7.5
    assert_stage_order(entries)


# Stage 0's last request starts after stage 1's first. The stages overlap, so
# the check must fail even though both stages kept their counts.
def test_stage_order_rejects_a_request_that_starts_inside_the_next_stage():
    entries = _rate_stage_entries(0, 10, 0.0, 5) + _rate_stage_entries(1, 10, 6.0, 5)
    entries[49]["start_time"] = 6.5
    with pytest.raises(AssertionError, match="stage 0 sent a request at 6.5"):
        assert_stage_order(entries)


# Stage 0 ends at 5.0s and stage 1 starts at 8.0s: a 3s gap, over the
# configured 2s. Pins that a real interval passes.
def test_stage_gap_accepts_the_configured_interval():
    assert_stage_gap(_rate_stage_entries(0, 10, 0.0, 5) + _rate_stage_entries(1, 10, 8.0, 5), 2.0)


# The same run with stage 1 pulled forward to 5.5s: 0.5s of dead time, under
# the configured 2s. This is the skipped-sleep failure the check exists for.
def test_stage_gap_rejects_a_gap_shorter_than_the_interval():
    entries = _rate_stage_entries(0, 10, 0.0, 5) + _rate_stage_entries(1, 10, 5.5, 5)
    with pytest.raises(AssertionError, match="less than the configured 2s interval"):
        assert_stage_gap(entries, 2.0)


# A zero interval would make the check vacuous, so it is refused rather than
# silently passed.
def test_stage_gap_refuses_a_non_positive_interval():
    entries = _rate_stage_entries(0, 10, 0.0, 5) + _rate_stage_entries(1, 10, 8.0, 5)
    with pytest.raises(ValueError, match="meaningless"):
        assert_stage_gap(entries, 0.0)


# A DEBUG log line with the usual prefix. Pins the rates in stage order.
def test_parse_generated_stage_rates_reads_the_logged_list():
    stdout = "2026-12-08 10:00:00,000 INFO loadgen: Generated load stages: [1.0, 4.62, 20.0]\n"
    assert parse_generated_stage_rates(stdout) == [1.0, 4.62, 20.0]


# A run that never reached the sweep's stage generation, and a sweep that logged
# an empty list. Both are refused rather than read as "no stages".
def test_parse_generated_stage_rates_refuses_a_missing_or_empty_list():
    with pytest.raises(ValueError, match="did not log"):
        parse_generated_stage_rates("Stage 0 - run completed\n")
    with pytest.raises(ValueError, match="empty stage list"):
        parse_generated_stage_rates("Generated load stages: []\n")


# --- Helper self-tests for the multi-stage conversation assertions. ----------
# Same rule as above: a blueprint or stage-boundary assertion that cannot go red
# reads as coverage without being any.

# What a first turn costs with the configured system prompt in front of it, used
# as the synthetic stand-in for the sim's reported token count.
SYNTHETIC_FIRST_TURN_TOKENS = 520


# `turns` requests of one conversation in one stage, starting at `start`.
def _conversation_turns(stage_id: int, session_id: str, start: float, turns: int, first_turn_tokens: int) -> list[dict]:
    return [
        _conversation_entry(stage_id, session_id, start + turn, first_turn_tokens if turn == 0 else 2 * INPUT_TOKENS_PER_TURN)
        for turn in range(turns)
    ]


# A full-shape synthetic run: STAGES stages of CONVERSATIONS_PER_STAGE
# conversations with TURNS_PER_CONVERSATION turns each, every conversation's
# first turn carrying a full system prompt. `stage_first_turns` overrides a
# stage's first-turn count so a stage can be made to look like it dropped it.
def _synthetic_multi_stage_run(stage_first_turns: dict[int, int] | None = None) -> list[dict]:
    overrides = stage_first_turns or {}
    entries: list[dict] = []
    for stage_id in range(STAGES):
        first_turn = overrides.get(stage_id, SYNTHETIC_FIRST_TURN_TOKENS)
        for conversation in range(CONVERSATIONS_PER_STAGE):
            session_id = f"stage_{stage_id}_slot_{conversation % CONVERSATIONS}_convo_{conversation}"
            start = 10.0 * stage_id + 3.0 * conversation
            entries.extend(_conversation_turns(stage_id, session_id, start, TURNS_PER_CONVERSATION, first_turn))
    return entries


# One 3-turn conversation: turn 0 at 0s carrying 520 input tokens, turns 1 and 2
# at 1s and 2s carrying 16. Pins that the helpers read turn 0, not the last turn.
def test_conversation_helpers_read_turn_zero_only():
    entries = _conversation_turns(0, "conv_0", 0.0, TURNS_PER_CONVERSATION, SYNTHETIC_FIRST_TURN_TOKENS)
    assert _turns_per_conversation(entries) == {(0, "conv_0"): TURNS_PER_CONVERSATION}
    assert _first_turn_input_tokens(entries) == {0: [SYNTHETIC_FIRST_TURN_TOKENS]}


# A stage re-primes its slots under the previous stage's rollover id, so one id
# names a conversation in two stages. Pins that they are counted apart: 3 turns
# each, never 6 in one.
def test_turns_per_conversation_keeps_stages_apart():
    session_id = "stage_0_slot_0_convo_1"
    entries = _conversation_turns(0, session_id, 0.0, TURNS_PER_CONVERSATION, SYNTHETIC_FIRST_TURN_TOKENS)
    entries += _conversation_turns(1, session_id, 10.0, TURNS_PER_CONVERSATION, SYNTHETIC_FIRST_TURN_TOKENS)
    assert _turns_per_conversation(entries) == {
        (0, session_id): TURNS_PER_CONVERSATION,
        (1, session_id): TURNS_PER_CONVERSATION,
    }
    assert _first_turn_input_tokens(entries) == {0: [SYNTHETIC_FIRST_TURN_TOKENS], 1: [SYNTHETIC_FIRST_TURN_TOKENS]}


# The full-shape run passes both assertions, and reports one conversation count
# per stage.
def test_conversation_assertions_accept_a_faithful_multi_stage_run():
    entries = _synthetic_multi_stage_run()
    assert assert_conversations_match_blueprint(entries) == {stage_id: CONVERSATIONS_PER_STAGE for stage_id in range(STAGES)}
    assert_first_turns_match_stage_zero(entries)


# Stage 0's and stage 2's first turns stay at 520, stage 1's tokenize to 512 and
# 528: inside the 26-token band (5% of 520), so the run still passes.
def test_first_turn_check_allows_the_tokenizer_drift_between_stages():
    assert_first_turns_match_stage_zero(_synthetic_multi_stage_run({1: 512, 2: 528}))


# Stage 1's first turn carries only the bare turn, 8 tokens against stage 0's
# 520: the #701 regression, caught on the boundary.
def test_first_turn_check_rejects_a_stage_that_drops_the_system_prompt():
    with pytest.raises(AssertionError, match="did not survive the stage boundary"):
        assert_first_turns_match_stage_zero(_synthetic_multi_stage_run({1: INPUT_TOKENS_PER_TURN}))


# One rollover conversation sends 8, 480, or 560 tokens instead of 520, while
# stage 0's median remains 520. Reject that outlier in every stage, including 0.
@pytest.mark.parametrize("stage_id", range(STAGES))
@pytest.mark.parametrize("input_tokens", [INPUT_TOKENS_PER_TURN, 480, 560])
def test_first_turn_check_rejects_a_rollover_outlier_in_every_stage(stage_id: int, input_tokens: int) -> None:
    entries = _synthetic_multi_stage_run()
    session_id = f"stage_{stage_id}_slot_0_convo_{CONVERSATIONS}"
    first_turn = min(
        (entry for entry in entries if entry["info"]["extra_info"]["user_session"] == session_id),
        key=lambda entry: entry["start_time"],
    )
    first_turn["info"]["request_metrics"]["text"]["input_tokens"] = input_tokens
    with pytest.raises(AssertionError, match=f"stage {stage_id} first turn sent {input_tokens} input tokens"):
        assert_first_turns_match_stage_zero(entries)


# Stage 1 drifts 40 tokens off stage 0's 520, outside the 26-token band: the
# band is a band, not an absence check.
def test_first_turn_check_rejects_drift_beyond_the_band():
    with pytest.raises(AssertionError, match="did not survive the stage boundary"):
        assert_first_turns_match_stage_zero(_synthetic_multi_stage_run({1: 480}))


# No stage carries the system prompt: the baseline guard fires instead of the
# stages agreeing on the bare turn and the comparison passing vacuously.
def test_first_turn_check_refuses_a_run_with_no_system_prompt_anywhere():
    with pytest.raises(AssertionError, match="never made it into the request"):
        assert_first_turns_match_stage_zero(_synthetic_multi_stage_run({0: INPUT_TOKENS_PER_TURN}))


# Stage 1's first conversation gains a fourth turn, against a blueprint of 3:
# the check names the offending (stage, session) pair.
def test_blueprint_check_rejects_a_conversation_that_runs_past_its_turns():
    entries = _synthetic_multi_stage_run()
    entries.append(_conversation_entry(1, "stage_1_slot_0_convo_0", 99.0, SYNTHETIC_FIRST_TURN_TOKENS))
    with pytest.raises(AssertionError, match="ran longer or shorter"):
        assert_conversations_match_blueprint(entries)


# The last turn of stage 2's first conversation is missing (entries 48-50 of the
# synthetic run are its three turns): 2 turns against a blueprint of 3, the shape
# a boundary that cuts a conversation short leaves behind.
def test_blueprint_check_rejects_a_conversation_cut_short_at_a_boundary():
    entries = _synthetic_multi_stage_run()
    del entries[50]
    with pytest.raises(AssertionError, match="ran longer or shorter"):
        assert_conversations_match_blueprint(entries)


# Each stage distributes 24 requests as 7/5/6/6 across four slots. The faster
# slot ends with a 1-turn conversation and the slower one with a 2-turn tail.
# Carry each slot's last session ID into the next stage, as the generator does.
def _uneven_multi_stage_run(leading_slot: int) -> list[dict]:
    entries: list[dict] = []
    session_ids = {slot: f"conv_{slot}" for slot in range(CONVERSATIONS)}
    for stage_id in range(STAGES):
        for slot in range(CONVERSATIONS):
            requests = 6 + (slot == leading_slot) - (slot == (leading_slot + 1) % CONVERSATIONS)
            for turn in range(requests):
                if turn > 0 and turn % TURNS_PER_CONVERSATION == 0:
                    session_ids[slot] = f"stage_{stage_id}_slot_{slot}_convo_{turn // TURNS_PER_CONVERSATION}"
                entries.append(
                    _conversation_entry(
                        stage_id,
                        session_ids[slot],
                        100.0 * stage_id + turn + 0.1 * slot,
                        SYNTHETIC_FIRST_TURN_TOKENS,
                    )
                )
    return entries


# Any slot can get one request ahead. Nine conversations per stage then fit
# the same 24-request budget; only the two terminal conversations are short.
@pytest.mark.parametrize("leading_slot", range(CONVERSATIONS))
def test_blueprint_check_accepts_uneven_terminal_conversations(leading_slot: int) -> None:
    entries = _uneven_multi_stage_run(leading_slot)
    assert assert_conversations_match_blueprint(list(reversed(entries))) == {stage: 9 for stage in range(STAGES)}


# Move one request from slot 1's initial conversation to slot 0's final one.
# The budget stays 24, but a nonterminal conversation is short and must fail.
def test_blueprint_check_rejects_a_short_nonterminal_conversation() -> None:
    entries = _uneven_multi_stage_run(0)
    entries = [entry for entry in entries if not (entry["stage_id"] == 0 and entry["start_time"] == 2.1)]
    entries.append(_conversation_entry(0, "stage_0_slot_0_convo_2", 7.0, SYNTHETIC_FIRST_TURN_TOKENS))
    with pytest.raises(AssertionError, match="ran longer or shorter"):
        assert_conversations_match_blueprint(entries)


# A fourth turn is invalid even in a slot's final conversation. Remove a turn
# from another terminal conversation to keep the stage's budget at 24.
def test_blueprint_check_rejects_an_overlong_terminal_conversation() -> None:
    entries = _uneven_multi_stage_run(0)
    entries = [entry for entry in entries if not (entry["stage_id"] == 0 and entry["start_time"] == 4.1)]
    entries.append(_conversation_entry(0, "stage_0_slot_2_convo_1", 6.2, SYNTHETIC_FIRST_TURN_TOKENS))
    with pytest.raises(AssertionError, match="ran longer or shorter"):
        assert_conversations_match_blueprint(entries)


# Removing a terminal turn is allowed by the blueprint check alone, but the
# resulting 23-request stage must still fail the independent budget check.
def test_blueprint_check_rejects_a_short_stage() -> None:
    entries = _uneven_multi_stage_run(0)
    entries = [entry for entry in entries if not (entry["stage_id"] == 0 and entry["start_time"] == 4.1)]
    with pytest.raises(AssertionError, match="stage 0 ran 23 requests, expected 24"):
        assert_conversations_match_blueprint(entries)


# Extending a 1-turn terminal conversation to 2 turns respects its blueprint
# but exceeds the independent stage budget: 25 requests instead of 24.
def test_blueprint_check_rejects_an_overfull_stage() -> None:
    entries = _uneven_multi_stage_run(0)
    entries.append(_conversation_entry(0, "stage_0_slot_0_convo_2", 7.0, SYNTHETIC_FIRST_TURN_TOKENS))
    with pytest.raises(AssertionError, match="stage 0 ran 25 requests, expected 24"):
        assert_conversations_match_blueprint(entries)


# Dropping all entries from stage 1 must fail even though stages 0 and 2 each
# still have a valid request budget and valid terminal conversations.
def test_blueprint_check_rejects_a_missing_stage() -> None:
    entries = [entry for entry in _uneven_multi_stage_run(0) if entry["stage_id"] != 1]
    with pytest.raises(AssertionError, match="expected a conversation in each of stages"):
        assert_conversations_match_blueprint(entries)


# Unknown session formats and slots outside the configured four must not be
# silently grouped together and treated as a slot's terminal conversation.
@pytest.mark.parametrize("session_id", ["unknown", "conv_4", "stage_0_slot_4_convo_1"])
def test_conversation_slot_rejects_invalid_ids(session_id: str) -> None:
    with pytest.raises(AssertionError, match="unexpected conversation"):
        _conversation_slot(session_id)


# --- Helper self-tests for the session replay assertions. --------------------


# `sessions` sessions named s0, s1, ... Session k starts `spacing` seconds after
# session k-1 and sends `events` requests of 1s each, back to back, in chain order.
def _session_entries(sessions: int, events: int, spacing: float) -> list[dict]:
    return [
        {
            "session_id": f"s{session}",
            "start_time": session * spacing + event,
            "end_time": session * spacing + event + 1.0,
            "info": {"graph_event_id": f"event_{event:03d}_turn"},
        }
        for session in range(sessions)
        for event in range(events)
    ]


# Two sessions of 3 back-to-back 1s requests, the second starting 10s after the
# first. Pins one interval per session, from its first start to its last end.
def test_session_intervals_span_first_start_to_last_end():
    intervals = session_intervals(_session_entries(2, 3, spacing=10.0))
    assert intervals == [{"start_time": 0.0, "end_time": 3.0}, {"start_time": 10.0, "end_time": 13.0}]


# Two 1s sessions, the second starting exactly when the first ends, counted with
# a 0.25s release lead. Pins each end moved 0.25s earlier, and never before the start.
def test_session_intervals_take_the_release_lead_off_the_end():
    entries = _session_entries(2, 1, spacing=1.0)
    assert session_intervals(entries, release_lead=0.25) == [
        {"start_time": 0.0, "end_time": 0.75},
        {"start_time": 1.0, "end_time": 1.75},
    ]
    assert session_intervals(entries, release_lead=5.0)[0] == {"start_time": 0.0, "end_time": 0.0}


# A run with no entries, an entry with no session_id, and an entry with an empty
# session_id: every session helper refuses all three rather than grouping under a placeholder.
@pytest.mark.parametrize(
    "entries, error",
    [
        ([], "no request entries"),
        ([{"start_time": 0.0, "end_time": 1.0}], "no session_id"),
        ([{"session_id": "", "start_time": 0.0, "end_time": 1.0}], "no session_id"),
    ],
)
def test_session_helpers_refuse_a_run_they_cannot_group(entries: list[dict], error: str) -> None:
    with pytest.raises(ValueError, match=error):
        session_intervals(entries)
    with pytest.raises(ValueError, match=error):
        assert_session_events_run_in_order(entries, 3)
    with pytest.raises(ValueError, match=error):
        assert_session_starts_follow_rate(entries, 4.0)


# Negative release_lead and an entry whose end_time precedes start_time are both
# rejected rather than silently stretching or clamping the session interval.
def test_session_intervals_refuse_negative_release_lead_and_inverted_timestamps():
    entries = _session_entries(1, 1, spacing=0.0)
    with pytest.raises(ValueError, match="release_lead must be non-negative"):
        session_intervals(entries, release_lead=-0.1)

    inverted = [{"session_id": "s0", "start_time": 2.0, "end_time": 1.0}]
    with pytest.raises(ValueError, match="ends before it starts"):
        session_intervals(inverted)


# Back-to-back events pass. An event that starts 0.5s before its predecessor
# ends, and a session with 2 events of a 3-event chain, are both rejected.
def test_session_event_order_check_rejects_overlap_and_a_short_session():
    entries = _session_entries(1, 3, spacing=0.0)
    assert_session_events_run_in_order(entries, 3)

    overlapping = [dict(entry) for entry in entries]
    overlapping[1]["start_time"] -= 0.5
    with pytest.raises(AssertionError, match="before its predecessor ended"):
        assert_session_events_run_in_order(overlapping, 3)

    with pytest.raises(AssertionError, match="sent 2 requests"):
        assert_session_events_run_in_order(entries[:2], 3)


# A session that sends its 3 events one at a time but as event 2, 0, 1. Pins
# that it is rejected: no two requests overlap, and the chain order is still wrong.
def test_session_event_order_check_rejects_events_sent_out_of_chain_order():
    entries = _session_entries(1, 3, spacing=0.0)
    for entry, event in zip(entries, (2, 0, 1), strict=True):
        entry["info"] = {"graph_event_id": f"event_{event:03d}_turn"}

    with pytest.raises(AssertionError, match="out of chain order"):
        assert_session_events_run_in_order(entries, 3)


# Missing/null graph_event_id and duplicate graph_event_ids are both rejected so
# the order check cannot pass vacuously when event ids are unset or repeated.
@pytest.mark.parametrize("bad_id", [None, ""])
def test_session_event_order_check_rejects_missing_graph_event_id(bad_id: str | None) -> None:
    entries = _session_entries(1, 3, spacing=0.0)
    for entry in entries:
        entry["info"] = {"graph_event_id": bad_id}

    with pytest.raises(AssertionError, match="missing graph_event_id"):
        assert_session_events_run_in_order(entries, 3)


# Three back-to-back requests carrying the same graph_event_id fail rather than
# passing a non-strict sorted comparison.
def test_session_event_order_check_rejects_duplicate_graph_event_ids():
    entries = _session_entries(1, 3, spacing=0.0)
    for entry in entries:
        entry["info"] = {"graph_event_id": "event_000_turn"}

    with pytest.raises(AssertionError, match="out of chain order or with duplicates"):
        assert_session_events_run_in_order(entries, 3)


# 8 sessions started 0.25s apart pass a 4/s check.
def test_session_rate_check_accepts_sessions_on_schedule():
    assert_session_starts_follow_rate(_session_entries(8, 1, spacing=0.25), 4.0)


# 8 sessions against a 4/s check. Started 0.1s apart (too fast), 0.3s apart
# (3.3/s, too slow) and 1s apart they are rejected.
@pytest.mark.parametrize("spacing", [0.1, 0.3, 1.0])
def test_session_rate_check_rejects_a_rate_that_is_too_fast_or_too_slow(spacing: float) -> None:
    with pytest.raises(AssertionError, match="do not follow"):
        assert_session_starts_follow_rate(_session_entries(8, 1, spacing=spacing), 4.0)


# 12 sessions: the first at 0s and the other 11 together at 2.75s, the slot of
# the last one at 4/s. Pins that the burst is rejected although no session is early.
def test_session_rate_check_rejects_a_burst_that_ends_on_schedule():
    entries = _session_entries(1, 1, spacing=0.0)
    entries += [
        {**entry, "session_id": f"late{k}", "start_time": 2.75, "end_time": 3.75} for k, entry in enumerate(entries * 11)
    ]

    with pytest.raises(AssertionError, match="do not follow"):
        assert_session_starts_follow_rate(entries, 4.0)


# Invalid rate parameters (non-positive session_rate, negative band) and a
# single-session run are refused with ValueError.
def test_session_rate_check_refuses_invalid_inputs():
    entries = _session_entries(2, 1, spacing=0.25)
    with pytest.raises(ValueError, match="session_rate must be positive"):
        assert_session_starts_follow_rate(entries, 0.0)
    with pytest.raises(ValueError, match="session_rate must be positive"):
        assert_session_starts_follow_rate(entries, -1.0)
    with pytest.raises(ValueError, match="band must be non-negative"):
        assert_session_starts_follow_rate(entries, 4.0, band=-0.01)
    with pytest.raises(ValueError, match="at least 2 sessions"):
        assert_session_starts_follow_rate(_session_entries(1, 3, spacing=0.0), 4.0)
