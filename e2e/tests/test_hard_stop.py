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
"""Acceptance tests for load.hard_stop.

When a stage's window ends under ``load.hard_stop: true``, the generator stops
at once: nothing more is sent, every request still in flight is cancelled (not
drained), and those requests are reported as cancelled rather than as
successes, failures, or not at all.

Each test runs the real CLI, with its worker processes, as a subprocess against
``AbsorberServer`` (the server-side arrival/disconnect oracle).
"""

import time
from typing import Any, Dict, List, Optional, Tuple

import pytest

from inference_perf.apis.base import STAGE_TEARDOWN_CANCELLED_ERROR_TYPE
from utils.absorber import AbsorbedRequest, AbsorberServer
from utils.benchmark import BenchmarkResult, run_benchmark_minimal
from utils.net import get_free_port
from utils.testdata import extract_tarball

TEST_MODEL_TARBALL = "e2e/testdata/models/google_gemma-3-270m.tar.gz"

# How long after the end of a stage the client may still hold connections open.
DISCONNECT_LIMIT_S = 2.0
# Tolerance on "no arrival after the end of the stage": scheduling jitter of the
# last send plus the network hop to the server.
ARRIVAL_SLACK_S = 0.1
# How long a response the server has finished may sit unread in the client
# before the client processes it.
READ_LAG_S = 0.25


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


# An absorber that answers each request after `latency_s` (one chunk) and records client disconnects.
def _server(model_path: str, latency_s: float = 0.0) -> AbsorberServer:
    return AbsorberServer(
        port=get_free_port(),
        model=model_path,
        ttft_s=latency_s,
        itl_s=0.0,
        default_output_tokens=1,
        record_disconnects=True,
    )


# Runs the benchmark and returns (result, per-request entries, exit perf_counter).
async def _run(config: Dict[str, Any], timeout_sec: int = 240) -> Tuple[BenchmarkResult, List[Dict[str, Any]], float]:
    result = await run_benchmark_minimal(config, timeout_sec=timeout_sec)
    exited_at = time.perf_counter()
    assert result.success, f"inference-perf failed (rc={result.return_code}):\n{result.stdout[-4000:]}"
    assert result.reports is not None
    entries = result.reports["per_request_lifecycle_metrics.json"]
    return result, entries, exited_at


# Server-side end of a request: when its reply finished or the client left.
def _server_end(request: AbsorbedRequest) -> float:
    ends = [t for t in (request.done_s, request.disconnect_s) if t is not None]
    return min(ends) if ends else float("inf")


# The end of constant-rate stage `stage_id` on the shared clock.
def _stage_end(entries: List[Dict[str, Any]], stage_id: int) -> float:
    return max(e["scheduled_time"] for e in entries if e.get("stage_id") == stage_id)


# Number of requests the server held in flight at timestamp `t`.
def _server_inflight_at(requests: List[AbsorbedRequest], t: float) -> int:
    return sum(1 for r in requests if r.arrival_s <= t + ARRIVAL_SLACK_S and _server_end(r) > t)


# Reconciles client-reported cancellations against server-observed disconnects,
# allowing for finished-but-unread replies and one last unsent request.
def _cancelled_mismatch(cancelled: List[Dict[str, Any]], requests: List[AbsorbedRequest], end: float) -> Optional[str]:
    disconnects = sum(1 for r in requests if r.disconnect_s is not None)
    cancelled_by = max((e["end_time"] for e in cancelled), default=end)
    unread = sum(
        1 for r in requests if r.disconnect_s is None and r.done_s is not None and end - READ_LAG_S <= r.done_s <= cancelled_by
    )
    last_send = 1 if cancelled and max(e["start_time"] for e in cancelled) >= end - ARRIVAL_SLACK_S else 0
    if disconnects <= len(cancelled) <= disconnects + unread + last_send:
        return None
    return (
        f"{len(cancelled)} cancelled on the client, {disconnects} disconnects on the server "
        f"(+ up to {unread} finished-but-unread and {last_send} unsent)"
    )


# Entries the client recorded as cancelled, and those it recorded as successes.
def _split(entries: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    cancelled = [e for e in entries if (e.get("error") or {}).get("error_type") == STAGE_TEARDOWN_CANCELLED_ERROR_TYPE]
    successes = [e for e in entries if e.get("error") is None]
    return cancelled, successes


# Hard stop: 120 s server latency, 10 qps for 15 s (150 requests, well within
# 2 workers x 200 permits). No request reaches the server after the stage ends
# at T, every client connection is closed by T + 2 s, the process exits on its
# own, and the cancelled count equals the requests in flight at T (all of them),
# none of which enter latency stats.
@pytest.mark.asyncio
async def test_hard_stop_cancels_everything_in_flight_at_stage_end() -> None:
    rate, duration, latency = 10, 15, 120.0
    model_path = str(extract_tarball(TEST_MODEL_TARBALL))
    async with _server(model_path, latency_s=latency) as server:
        load = {
            "type": "constant",
            "stages": [{"rate": rate, "duration": duration}],
            "hard_stop": True,
            "worker_max_concurrency": 200,
            "worker_max_tcp_connections": 0,
        }
        result, entries, exited_at = await _run(_config(server, model_path, load))
        requests = list(server.requests)

    end = _stage_end(entries, 0)
    late = [r.arrival_s - end for r in requests if r.arrival_s > end + ARRIVAL_SLACK_S]
    assert late == [], f"{len(late)} arrivals after the stage ended"
    lingering = [_server_end(r) - end for r in requests if _server_end(r) > end + DISCONNECT_LIMIT_S]
    assert lingering == [], f"{len(lingering)} connections still open {DISCONNECT_LIMIT_S} s after the end"
    assert exited_at - end < 60, f"process exited {exited_at - end:.1f} s after the stage ended"
    cancelled, _ = _split(entries)
    assert _server_inflight_at(requests, end) == len(requests)
    assert len(cancelled) == len(entries)
    assert (mismatch := _cancelled_mismatch(cancelled, requests, end)) is None, mismatch
    summary = result.reports["summary_lifecycle_metrics.json"] if result.reports else {}
    assert summary["cancelled"]["count"] == len(cancelled)
    assert summary["successes"]["count"] == 0
    assert summary["successes"]["latency"]["request_latency"] is None


# Multi-stage: 20 qps then 40 qps, 5 s each with a 2 s interval, 3 s server
# latency. No stage-k request is sent or reaches the server after stage k ends,
# each stage sends rate x duration +/- 5% (allowing for ConstantLoadTimer's
# exponential tail clustering at the stage deadline), and stage 0's leftovers
# are cancelled before stage 1 starts.
@pytest.mark.asyncio
async def test_no_request_crosses_a_stage_boundary() -> None:
    rates, duration, latency = [20, 40], 5, 3.0
    model_path = str(extract_tarball(TEST_MODEL_TARBALL))
    async with _server(model_path, latency_s=latency) as server:
        load = {
            "type": "constant",
            "stages": [{"rate": r, "duration": duration} for r in rates],
            "interval": 2,
            "hard_stop": True,
            "worker_max_concurrency": 200,
            "worker_max_tcp_connections": 0,
        }
        _, entries, _ = await _run(_config(server, model_path, load))
        requests = list(server.requests)

    end0 = _stage_end(entries, 0)
    start1 = min(e["scheduled_time"] for e in entries if e["stage_id"] == 1)
    for stage_id, rate in enumerate(rates):
        stage_entries = [e for e in entries if e["stage_id"] == stage_id]
        end = _stage_end(entries, stage_id)
        assert abs(len(stage_entries) - rate * duration) <= 0.05 * rate * duration
        assert max(e["start_time"] for e in stage_entries) <= end + ARRIVAL_SLACK_S
    assert not [r for r in requests if end0 + ARRIVAL_SLACK_S < r.arrival_s < start1 - ARRIVAL_SLACK_S]
    stage0_requests = [r for r in requests if r.arrival_s <= end0 + ARRIVAL_SLACK_S]
    assert all(_server_end(r) <= end0 + DISCONNECT_LIMIT_S for r in stage0_requests)
    assert all(_server_end(r) < start1 for r in stage0_requests)
