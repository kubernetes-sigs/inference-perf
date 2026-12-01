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
"""Acceptance tests for open-loop load under overload.

A rate-based stage with ``load.worker_max_concurrency: 0`` issues requests on its arrival
schedule no matter how far completions lag. Nothing (a concurrency cap, a
connection pool) may turn it into a closed loop, where each new send waits for
an old request to finish and the offered load drops to what the server can
absorb.

What is faked and what is the oracle
------------------------------------
Faked: the server. ``AbsorberServer`` answers after a fixed delay (or never)
and records, on its own clock, when each request arrived and when the client
disconnected. That server-side record is the oracle: it does not depend on
anything inference-perf reports about itself. ``time.perf_counter()`` is
CLOCK_MONOTONIC on Linux and so shared with the inference-perf process, which
lets server arrivals be compared with the client's stage boundaries.

Each test runs the real CLI, with its worker processes, as a subprocess.
"""

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pytest

from inference_perf.apis.base import STAGE_TEARDOWN_CANCELLED_ERROR_TYPE
from utils.absorber import AbsorbedRequest, AbsorberServer
from utils.benchmark import BenchmarkResult, run_benchmark_minimal
from utils.load_shape import assert_arrivals_spread
from utils.net import get_free_port
from utils.testdata import extract_tarball

TEST_MODEL_TARBALL = "e2e/testdata/models/google_gemma-3-270m.tar.gz"

# How late a send may go out and still count as on schedule, at the 99th percentile.
SCHEDULE_DELAY_P99_LIMIT_S = 0.05
# Tolerance on "arrival inside the stage window": scheduling jitter of the last
# send plus the network hop to the server.
ARRIVAL_SLACK_S = 0.1


# The config for one run against `server`: random-free mock data, completion API
# with streaming, the given `load` block, and every lifecycle report written.
def _config(server: AbsorberServer, model_path: str, load: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "data": {"type": "mock"},
        "load": {"num_workers": 2, "request_retries": 0, **load},
        "api": {"type": "completion", "streaming": True},
        "server": {"type": "vllm", "model_name": server.model, "base_url": server.base_url, "ignore_eos": True},
        "tokenizer": {"pretrained_model_name_or_path": model_path},
        "report": {"request_lifecycle": {"summary": True, "per_stage": True, "per_request": True}},
    }


# An absorber that answers each request after `latency_s` (one chunk), or never
# when stall=True, and records client disconnects.
def _server(model_path: str, latency_s: float = 0.0, stall: bool = False) -> AbsorberServer:
    return AbsorberServer(
        port=get_free_port(),
        model=model_path,
        ttft_s=latency_s,
        itl_s=0.0,
        default_output_tokens=1,
        stall=stall,
        record_disconnects=True,
    )


# Runs the benchmark and returns (result, per-request entries).
async def _run(config: Dict[str, Any], timeout_sec: int = 240) -> Tuple[BenchmarkResult, List[Dict[str, Any]]]:
    result = await run_benchmark_minimal(config, timeout_sec=timeout_sec)
    assert result.success, f"inference-perf failed (rc={result.return_code}):\n{result.stdout[-4000:]}"
    assert result.reports is not None
    entries = result.reports["per_request_lifecycle_metrics.json"]
    return result, entries


# Server-side end of a request: when its reply finished or the client left.
def _server_end(request: AbsorbedRequest) -> float:
    ends = [t for t in (request.done_s, request.disconnect_s) if t is not None]
    return min(ends) if ends else float("inf")


# Most requests the server held at once, from its own arrival/end record.
def _server_max_inflight(requests: List[AbsorbedRequest]) -> int:
    events = sorted([(r.arrival_s, 1) for r in requests] + [(_server_end(r), -1) for r in requests])
    level = peak = 0
    for _, delta in events:
        level += delta
        peak = max(peak, level)
    return peak


# The end of constant-rate stage `stage_id` on the shared clock. ConstantLoadTimer
# schedules a stage's last request exactly at its end, so this is the latest
# scheduled_time, valid whenever every scheduled request was recorded (sent).
def _stage_end(entries: List[Dict[str, Any]], stage_id: int) -> float:
    return max(e["scheduled_time"] for e in entries if e.get("stage_id") == stage_id)


# Everything wrong with a run that was supposed to be open-loop at `rate` for a
# window ending at `end`, as human-readable strings (empty means open-loop):
# server-side arrivals inside the window must be rate * duration within 1%, and
# client-side sends must leave on schedule (start - scheduled p99 under 50 ms).
def _open_loop_violations(
    requests: List[AbsorbedRequest], entries: List[Dict[str, Any]], rate: float, duration: float, end: float
) -> List[str]:
    problems = []
    arrivals = sum(1 for r in requests if r.arrival_s <= end + ARRIVAL_SLACK_S)
    expected = rate * duration
    if abs(arrivals - expected) > 0.01 * expected:
        problems.append(f"server saw {arrivals} arrivals in the window, expected {expected:.0f} +/- 1%")
    delays = [e["start_time"] - e["scheduled_time"] for e in entries]
    p99 = float(np.percentile(delays, 99)) if delays else float("inf")
    if p99 >= SCHEDULE_DELAY_P99_LIMIT_S:
        problems.append(f"schedule delay p99 {p99 * 1000:.0f} ms >= {SCHEDULE_DELAY_P99_LIMIT_S * 1000:.0f} ms")
    return problems


# Most server arrivals inside any window of `width` seconds. Under a truly open
# loop with a fixed server latency, everything that arrived in the last `latency`
# seconds is still in flight, so this is the expected peak in-flight count.
def _max_arrivals_in_window(requests: List[AbsorbedRequest], width: float) -> int:
    arrivals = sorted(r.arrival_s for r in requests)
    lo = peak = 0
    for hi, t in enumerate(arrivals):
        while arrivals[lo] < t - width:
            lo += 1
        peak = max(peak, hi - lo + 1)
    return peak


# Entries the client recorded as cancelled, and those it recorded as successes.
def _split(entries: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    cancelled = [e for e in entries if (e.get("error") or {}).get("error_type") == STAGE_TEARDOWN_CANCELLED_ERROR_TYPE]
    successes = [e for e in entries if e.get("error") is None]
    return cancelled, successes


pytestmark = pytest.mark.xdist_group(name="open-loop")


# Test 1, open loop: 10 s server latency, 50 qps for 30 s. The server sees 1500
# +/- 1% arrivals inside the window, sends leave within 50 ms of schedule at
# p99, and about 500 requests (rate x latency) are in flight at the peak: as many
# as arrived in the busiest 10 s, so no send ever waited for a completion.
@pytest.mark.asyncio
async def test_open_loop_keeps_schedule_far_beyond_server_capacity() -> None:
    rate, duration, latency = 50, 30, 10.0
    model_path = str(extract_tarball(TEST_MODEL_TARBALL))
    async with _server(model_path, latency_s=latency) as server:
        load = {
            "type": "constant",
            "stages": [{"rate": rate, "duration": duration}],
            "worker_max_concurrency": 0,
            "worker_max_tcp_connections": 0,
        }
        _, entries = await _run(_config(server, model_path, load))
        requests = list(server.requests)

    end = _stage_end(entries, 0)
    assert _open_loop_violations(requests, entries, rate, duration, end) == []
    peak = _server_max_inflight(requests)
    assert peak >= _max_arrivals_in_window(requests, latency) - 2
    assert 0.85 * rate * latency <= peak <= 1.15 * rate * latency, f"peak in flight {peak}, expected ~{rate * latency:.0f}"
    cancelled, successes = _split(entries)
    assert cancelled == [] and len(successes) == len(entries)


# Test 2, stalled server: the server never answers. 50 qps for 10 s still puts
# 500 +/- 1% arrivals on the server, spread over the window like the timer's own
# schedule (each 2 s slice within 4.5 sigma of 100). A short per-request timeout
# lets the stage finish promptly once the window has elapsed.
@pytest.mark.asyncio
async def test_arrivals_follow_schedule_when_server_never_answers() -> None:
    rate, duration = 50, 10
    model_path = str(extract_tarball(TEST_MODEL_TARBALL))
    async with _server(model_path, stall=True) as server:
        load = {
            "type": "constant",
            "stages": [{"rate": rate, "duration": duration}],
            "worker_max_concurrency": 0,
            "request_timeout": 2.0,
            "worker_max_tcp_connections": 0,
        }
        _, entries = await _run(_config(server, model_path, load))
        requests = list(server.requests)

    assert _open_loop_violations(requests, entries, rate, duration, _stage_end(entries, 0)) == []
    assert_arrivals_spread([{"start_time": r.arrival_s} for r in requests])
    _, successes = _split(entries)
    assert successes == []


# Test 3, cap detector: the default bounded dispatch with 2 workers x 25 permits
# caps in-flight requests at 50. Against a 4 s server at 50 qps, sends go out
# late and far fewer than 300 arrive in 6 s, and the open-loop check of test 1
# flags it: this proves the check detects a closed loop.
@pytest.mark.asyncio
async def test_open_loop_check_detects_a_concurrency_cap() -> None:
    rate, duration, latency = 50, 6, 4.0
    model_path = str(extract_tarball(TEST_MODEL_TARBALL))
    async with _server(model_path, latency_s=latency) as server:
        load = {
            "type": "constant",
            "stages": [{"rate": rate, "duration": duration}],
            "worker_max_concurrency": 25,
        }
        _, entries = await _run(_config(server, model_path, load))
        requests = list(server.requests)

    # Not every scheduled request was sent in the window, so the end is taken
    # from the first send rather than the last; the arrival shortfall dwarfs
    # that approximation.
    end = min(e["scheduled_time"] for e in entries) + duration
    problems = _open_loop_violations(requests, entries, rate, duration, end)
    assert any("arrivals" in p for p in problems), problems
    assert _server_max_inflight(requests) <= 50


# Pins the helper the tests above rely on: two requests overlapping in [1, 2)
# plus one alone in [3, 4) give a peak of 2.
def test_server_max_inflight_counts_overlap() -> None:
    def req(arrival: float, done: Optional[float]) -> AbsorbedRequest:
        return AbsorbedRequest(route="/v1/completions", arrival_s=arrival, body={}, done_s=done)

    assert _server_max_inflight([req(0.0, 2.0), req(1.0, 2.5), req(3.0, 4.0)]) == 2
