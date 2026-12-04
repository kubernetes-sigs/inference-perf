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
"""End-to-end HTTP /metrics verification across distributed coordinator and worker scenarios."""

from __future__ import annotations

import asyncio
import json
import socket
import time
import urllib.request
from pathlib import Path
from typing import Optional

import pytest
from aiohttp import web
from prometheus_client.parser import text_string_to_metric_families
from tokenizers import Tokenizer, models, pre_tokenizers

from inference_perf.client.modelserver import openai_client as openai_client_mod
from inference_perf.config import (
    APIConfig,
    APIType,
    Config,
    CustomTokenizerConfig,
    DataConfig,
    DataGenType,
    DistributedConfig,
    DistributedRole,
    Distribution,
    DistributionType,
    LoadConfig,
    LoadType,
    ModelServerClientConfig,
    ModelServerType,
    ObservabilityConfig,
    ReportConfig,
    RequestLifecycleMetricsReportConfig,
    RuntimeMetricsConfig,
    SessionLifecycleReportConfig,
    StandardLoadStage,
    StorageConfig,
    StorageConfigBase,
    SyntheticAgenticConfig,
    TraceSessionReplayLoadStage,
    WaitFor,
)
from inference_perf.distributed.clock import ClockSkewExceededError
from inference_perf.distributed.coordinator import DistributedCoordinator, DistributedRunFailedError
from inference_perf.distributed.worker import DistributedWorker, WorkerAbortedError, WorkerLeaseExpiredError
from inference_perf.utils.custom_tokenizer import CustomTokenizer

ScrapedSamples = dict[tuple[str, tuple[tuple[str, str], ...]], float]


# Restores the real CustomTokenizer on openai_client in case an unrelated test replaced it at import time.
@pytest.fixture(autouse=True)
def _restore_real_custom_tokenizer(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(openai_client_mod, "CustomTokenizer", CustomTokenizer)


# Allocates an unused localhost TCP port for test HTTP servers.
def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


# Writes a tiny local HuggingFace tokenizer to disk so tests stay completely offline.
@pytest.fixture()
def fast_tokenizer_dir(tmp_path: Path) -> Path:
    tok_dir = tmp_path / "fast_tok"
    tok_dir.mkdir(parents=True, exist_ok=True)
    vocab = {"<unk>": 0, "hello": 1, "world": 2, "test": 3}
    for i in range(64):
        vocab[f"tok{i}"] = i + 4
    tok = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.save(str(tok_dir / "tokenizer.json"))
    (tok_dir / "tokenizer_config.json").write_text(
        json.dumps({"tokenizer_class": "PreTrainedTokenizerFast", "unk_token": "<unk>"}),
        encoding="utf-8",
    )
    return tok_dir


# Scrapes a live HTTP /metrics endpoint and parses all samples and family names from Prometheus text format.
def _scrape_http_metrics(port: int) -> tuple[ScrapedSamples, set[str]]:
    url = f"http://127.0.0.1:{port}/metrics"
    with urllib.request.urlopen(url, timeout=5.0) as resp:
        assert resp.status == 200
        body = resp.read().decode("utf-8")
    samples: ScrapedSamples = {}
    families: set[str] = set()
    for family in text_string_to_metric_families(body):
        families.add(family.name)
        for sample in family.samples:
            key = (sample.name, tuple(sorted((str(k), str(v)) for k, v in sample.labels.items())))
            samples[key] = float(sample.value)
    return samples, families


# Looks up one sample value from scraped metrics, returning None when absent.
def _get_sample(samples: ScrapedSamples, name: str, **labels: str) -> Optional[float]:
    return samples.get((name, tuple(sorted(labels.items()))))


# Sums one sample value across multiple worker scrapes (missing treated as 0.0).
def _sum_worker_sample(worker_scrapes: list[ScrapedSamples], name: str, **labels: str) -> float:
    return sum(_get_sample(s, name, **labels) or 0.0 for s in worker_scrapes)


# Controllable offline OpenAI SSE mock server supporting error injection and slow streams.
class _ScenarioOpenAIServer:
    def __init__(
        self,
        port: int,
        model: str,
        *,
        ttft_s: float = 0.01,
        itl_s: float = 0.002,
        output_tokens: int = 5,
        fail_every: int = 0,
        fail_status: int = 500,
    ) -> None:
        self.port = port
        self.model = model
        self.ttft_s = ttft_s
        self.itl_s = itl_s
        self.output_tokens = output_tokens
        self.fail_every = fail_every
        self.fail_status = fail_status
        self.request_count = 0
        self._runner: Optional[web.AppRunner] = None

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    async def __aenter__(self) -> "_ScenarioOpenAIServer":
        app = web.Application()
        app.router.add_get("/health", self._handle_health)
        app.router.add_get("/v1/models", self._handle_models)
        app.router.add_post("/v1/completions", self._handle_completions)
        app.router.add_post("/v1/chat/completions", self._handle_chat)
        self._runner = web.AppRunner(app, access_log=None)
        await self._runner.setup()
        site = web.TCPSite(self._runner, "127.0.0.1", self.port)
        await site.start()
        return self

    async def __aexit__(self, *_exc: object) -> None:
        if self._runner is not None:
            await self._runner.cleanup()

    async def _handle_health(self, _request: web.Request) -> web.Response:
        return web.Response(text="ok")

    async def _handle_models(self, _request: web.Request) -> web.Response:
        return web.json_response({"object": "list", "data": [{"id": self.model, "object": "model", "root": self.model}]})

    async def _handle_completions(self, request: web.Request) -> web.StreamResponse:
        return await self._respond(request, "/v1/completions")

    async def _handle_chat(self, request: web.Request) -> web.StreamResponse:
        return await self._respond(request, "/v1/chat/completions")

    async def _respond(self, request: web.Request, route: str) -> web.StreamResponse:
        raw_body = await request.json()
        body = raw_body if isinstance(raw_body, dict) else {}
        self.request_count += 1
        if self.fail_every > 0 and self.request_count % self.fail_every == 0:
            return web.Response(status=self.fail_status, text="injected failure")

        n_out = self.output_tokens
        words = [f" tok{i}" for i in range(n_out)]
        usage = {"prompt_tokens": 10, "completion_tokens": n_out, "total_tokens": 10 + n_out}
        if not body.get("stream", False):
            await asyncio.sleep(self.ttft_s)
            text = "".join(words)
            if route == "/v1/completions":
                choice: dict[str, object] = {"index": 0, "text": text, "finish_reason": "length"}
                kind = "text_completion"
            else:
                choice = {"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "length"}
                kind = "chat.completion"
            return web.json_response(
                {"id": "sc-0", "object": kind, "created": 0, "model": self.model, "choices": [choice], "usage": usage}
            )

        resp = web.StreamResponse(status=200, headers={"Content-Type": "text/event-stream", "Cache-Control": "no-cache"})
        await resp.prepare(request)
        kind = "text_completion" if route == "/v1/completions" else "chat.completion.chunk"
        await asyncio.sleep(self.ttft_s)
        for i, tok in enumerate(words):
            if i > 0:
                await asyncio.sleep(self.itl_s)
            finish = "length" if i == n_out - 1 else None
            if route == "/v1/completions":
                chunk_choice: dict[str, object] = {"index": 0, "text": tok, "finish_reason": finish}
            else:
                chunk_choice = {"index": 0, "delta": {"content": tok}, "finish_reason": finish}
            payload = {"id": "sc-0", "object": kind, "created": 0, "model": self.model, "choices": [chunk_choice]}
            await resp.write(f"data: {json.dumps(payload)}\n\n".encode("utf-8"))
        usage_payload = {"id": "sc-0", "object": kind, "created": 0, "model": self.model, "choices": [], "usage": usage}
        await resp.write(f"data: {json.dumps(usage_payload)}\n\n".encode("utf-8"))
        await resp.write(b"data: [DONE]\n\n")
        await resp.write_eof()
        return resp


# Builds a coordinator Config with runtime metrics enabled on an ephemeral port (linger=0).
def _metrics_coordinator_config(
    base_url: str,
    tokenizer_dir: Path,
    out_dir: Path,
    *,
    num_workers: int = 2,
    rate: float = 12.0,
    duration: int = 1,
    stop_condition: Optional[str] = None,
    streaming: bool = True,
    teardown_grace: float = 10.0,
    max_clock_skew_ms: float = 200.0,
    lease_ttl_sec: float = 5.0,
    heartbeat_interval_sec: float = 0.25,
) -> Config:
    stage = (
        StandardLoadStage(rate=rate, stop_condition=stop_condition)
        if stop_condition is not None
        else StandardLoadStage(rate=rate, duration=duration)
    )
    return Config(
        api=APIConfig(type=APIType.Completion, streaming=streaming),
        data=DataConfig(type=DataGenType.Mock),
        load=LoadConfig(
            type=LoadType.CONSTANT,
            stages=[stage],
            base_seed=4242,
            stage_teardown_grace_seconds=teardown_grace,
        ),
        server=ModelServerClientConfig(
            type=ModelServerType.VLLM,
            model_name="metrics-model",
            base_url=base_url,
            wait_for=WaitFor.READY,
        ),
        tokenizer=CustomTokenizerConfig(pretrained_model_name_or_path=str(tokenizer_dir)),
        report=ReportConfig(
            request_lifecycle=RequestLifecycleMetricsReportConfig(
                summary=True,
                per_stage=True,
                use_server_output_tokens=True,
            )
        ),
        storage=StorageConfig(local_storage=StorageConfigBase(path=str(out_dir))),
        observability=ObservabilityConfig(metrics=RuntimeMetricsConfig(port=0, linger_seconds=0.0)),
        distributed=DistributedConfig(
            role=DistributedRole.COORDINATOR,
            coordinator_address="127.0.0.1:0",
            num_workers=num_workers,
            start_lead_time_sec=0.3,
            heartbeat_interval_sec=heartbeat_interval_sec,
            lease_ttl_sec=lease_ttl_sec,
            max_clock_skew_ms=max_clock_skew_ms,
            telemetry_interval_sec=0.1,
            artifact_chunk_requests=4,
            artifact_chunk_interval_sec=5.0,
        ),
    )


# Scenario 1: Happy-path 2-worker streaming run over HTTP /metrics.
# Expects mid-stage live gauges (workers_alive=2, stage_running=1, positive worker lease), disjoint coordinator/worker
# metric families, exact post-run request/token/histogram reconciliation against the final report, and calibrated Unix timestamps.
async def test_e2e_metrics_happy_path_reconciles_coordinator_workers_and_report(
    tmp_path: Path, fast_tokenizer_dir: Path
) -> None:
    server = _ScenarioOpenAIServer(_free_port(), "metrics-model", ttft_s=0.05, itl_s=0.01, output_tokens=5)
    async with server:
        cfg = _metrics_coordinator_config(
            server.base_url, fast_tokenizer_dir, tmp_path / "out", num_workers=2, rate=12.0, duration=1
        )
        coord = DistributedCoordinator(cfg, auto_stop_metrics=False)
        workers: list[DistributedWorker] = []
        try:
            port = await coord.start()
            assert coord.metrics_bound_port is not None
            for idx in range(2):
                w_cfg = DistributedConfig(
                    role=DistributedRole.WORKER,
                    coordinator_address=f"127.0.0.1:{port}",
                    worker_id=f"metrics-w{idx}",
                )
                workers.append(DistributedWorker(w_cfg, auto_stop_metrics=False))

            worker_tasks = [asyncio.create_task(w.run()) for w in workers]
            coord_task = asyncio.create_task(coord.wait_and_run())

            # Scrape mid-stage to verify live fleet and worker lease gauges while stage 0 is active.
            deadline = time.monotonic() + 10.0
            while not coord._stage_running and time.monotonic() < deadline:
                await asyncio.sleep(0.02)
            assert coord._stage_running
            live_coord, _ = _scrape_http_metrics(coord.metrics_bound_port)
            assert _get_sample(live_coord, "inference_perf_workers_alive") == 2.0
            assert _get_sample(live_coord, "inference_perf_stage_running", stage="0") == 1.0
            for w in workers:
                assert w.metrics_bound_port is not None
                live_w, _ = _scrape_http_metrics(w.metrics_bound_port)
                assert (_get_sample(live_w, "inference_perf_worker_lease_remaining_seconds") or 0.0) > 0.0

            result = await coord_task
            await asyncio.gather(*worker_tasks)

            coord_samples, coord_families = _scrape_http_metrics(coord.metrics_bound_port)
            worker_scrapes: list[ScrapedSamples] = []
            worker_families: set[str] = set()
            for w in workers:
                assert w.metrics_bound_port is not None
                ws, wf = _scrape_http_metrics(w.metrics_bound_port)
                worker_scrapes.append(ws)
                worker_families |= wf

            # Coordinator and workers must export strictly disjoint metric families.
            assert coord_families & worker_families == set()

            # Coordinator post-run fleet & lifecycle invariants (clean shutdown disconnects workers with zero losses).
            assert _get_sample(coord_samples, "inference_perf_workers_expected") == 2.0
            assert _get_sample(coord_samples, "inference_perf_workers_registered") == 2.0
            assert _get_sample(coord_samples, "inference_perf_workers_alive") == 0.0
            assert not any(name == "inference_perf_workers_lost_total" for name, _ in coord_samples)
            assert _get_sample(coord_samples, "inference_perf_stages") == 1.0
            assert _get_sample(coord_samples, "inference_perf_stages_completed") == 1.0
            assert _get_sample(coord_samples, "inference_perf_stage_running", stage="0") == 0.0
            start_ts = _get_sample(coord_samples, "inference_perf_stage_start_timestamp_seconds", stage="0")
            end_ts = _get_sample(coord_samples, "inference_perf_stage_end_timestamp_seconds", stage="0")
            assert start_ts is not None and end_ts is not None and end_ts >= start_ts > 1_700_000_000.0
            assert _get_sample(coord_samples, "inference_perf_stage_requests_planned", stage="0") == 12.0
            assert _get_sample(coord_samples, "inference_perf_stage_requests_finished", stage="0") == 12.0
            assert _get_sample(coord_samples, "inference_perf_stage_requests_skipped", stage="0") == 0.0
            chunks_rx = _get_sample(coord_samples, "inference_perf_worker_chunks_received_total", stage="0")
            assert chunks_rx is not None and chunks_rx >= 2.0
            skew = _get_sample(coord_samples, "inference_perf_workers_clock_skew_seconds")
            assert skew is not None and 0.0 <= skew < 0.2
            assert not any(name == "inference_perf_run_failed" for name, _ in coord_samples)

            # Worker shard + request + token + histogram reconciliation with final summary report.
            summary = next(r.contents for r in result.reports if r.name == "summary_lifecycle_metrics")
            assert summary["load_summary"]["count"] == 12
            assert _sum_worker_sample(worker_scrapes, "inference_perf_worker_requests_planned", stage="0") == 12.0
            assert (
                _sum_worker_sample(worker_scrapes, "inference_perf_requests_total", stage="0", status="success", error_type="")
                == 12.0
            )
            assert _sum_worker_sample(worker_scrapes, "inference_perf_output_tokens_total", stage="0") == 60.0
            assert _sum_worker_sample(worker_scrapes, "inference_perf_request_latency_seconds_count", stage="0") == 12.0
            assert _sum_worker_sample(worker_scrapes, "inference_perf_time_to_first_token_seconds_count", stage="0") == 12.0
            assert _sum_worker_sample(worker_scrapes, "inference_perf_time_per_output_token_seconds_count", stage="0") == 12.0
            assert (
                _sum_worker_sample(worker_scrapes, "inference_perf_normalized_time_per_output_token_seconds_count", stage="0")
                == 12.0
            )
            assert _sum_worker_sample(worker_scrapes, "inference_perf_schedule_delay_seconds_count", stage="0") == 12.0

            now_wall = time.time()
            for ws in worker_scrapes:
                assert _get_sample(ws, "inference_perf_requests_in_flight", phase="waiting") == 0.0
                assert _get_sample(ws, "inference_perf_requests_in_flight", phase="streaming") == 0.0
                assert _get_sample(ws, "inference_perf_requests_queued") == 0.0
                assert _get_sample(ws, "inference_perf_worker_fenced") == 0.0
                assert _get_sample(ws, "inference_perf_worker_upload_queue_depth") == 0.0
                assert (_get_sample(ws, "inference_perf_worker_chunk_compress_seconds_count") or 0.0) >= 1.0
                assert (_get_sample(ws, "inference_perf_worker_chunk_upload_bytes_total", stage="0") or 0.0) > 0.0
                assert _get_sample(ws, "inference_perf_worker_chunk_upload_failures_total", stage="0") is None
                last_comp = _get_sample(ws, "inference_perf_last_completion_timestamp_seconds", stage="0")
                assert last_comp is not None and abs(now_wall - last_comp) < 60.0
        finally:
            coord.stop_metrics_server()
            for w in workers:
                w.stop_metrics_server()


# Scenario 2: Server HTTP 500 error injection on every 3rd request across 2 workers.
# Expects worker requests_total{status="failure", error_type="HTTP Error 500"} and successes to sum to exact counts,
# while schedule_delay counts all 12 attempts and request_latency counts only the 8 successes.
async def test_e2e_metrics_server_error_injection_counts_failures_by_error_type(
    tmp_path: Path, fast_tokenizer_dir: Path
) -> None:
    server = _ScenarioOpenAIServer(_free_port(), "metrics-model", fail_every=3, fail_status=500)
    async with server:
        cfg = _metrics_coordinator_config(
            server.base_url, fast_tokenizer_dir, tmp_path / "out", num_workers=2, rate=12.0, duration=1
        )
        coord = DistributedCoordinator(cfg, auto_stop_metrics=False)
        workers: list[DistributedWorker] = []
        try:
            port = await coord.start()
            for idx in range(2):
                workers.append(
                    DistributedWorker(
                        DistributedConfig(
                            role=DistributedRole.WORKER, coordinator_address=f"127.0.0.1:{port}", worker_id=f"err-w{idx}"
                        ),
                        auto_stop_metrics=False,
                    )
                )
            worker_tasks = [asyncio.create_task(w.run()) for w in workers]
            await coord.wait_and_run()
            await asyncio.gather(*worker_tasks)

            worker_scrapes = [
                _scrape_http_metrics(w.metrics_bound_port)[0] for w in workers if w.metrics_bound_port is not None
            ]
            assert len(worker_scrapes) == 2
            assert (
                _sum_worker_sample(worker_scrapes, "inference_perf_requests_total", stage="0", status="success", error_type="")
                == 8.0
            )
            assert (
                _sum_worker_sample(
                    worker_scrapes, "inference_perf_requests_total", stage="0", status="failure", error_type="HTTP Error 500"
                )
                == 4.0
            )
            assert _sum_worker_sample(worker_scrapes, "inference_perf_schedule_delay_seconds_count", stage="0") == 12.0
            assert _sum_worker_sample(worker_scrapes, "inference_perf_request_latency_seconds_count", stage="0") == 8.0
        finally:
            coord.stop_metrics_server()
            for w in workers:
                w.stop_metrics_server()


# Scenario 3: Early measured stop_condition triggers teardown with short grace while slow requests are in flight.
# Expects worker requests_total{status="cancelled"} to reconcile with cancelled_requests in run_manifest.json.
async def test_e2e_metrics_early_stop_teardown_cancellation_reconciles_manifest(
    tmp_path: Path, fast_tokenizer_dir: Path
) -> None:
    server = _ScenarioOpenAIServer(_free_port(), "metrics-model", ttft_s=2.0, itl_s=0.1, output_tokens=3)
    async with server:
        cfg = _metrics_coordinator_config(
            server.base_url,
            fast_tokenizer_dir,
            tmp_path / "out",
            num_workers=2,
            rate=6.0,
            stop_condition="(t >= 10) | (in_flight >= 2)",
            teardown_grace=0.1,
            heartbeat_interval_sec=0.1,
        )
        coord = DistributedCoordinator(cfg, auto_stop_metrics=False)
        workers: list[DistributedWorker] = []
        try:
            port = await coord.start()
            assert coord.metrics_bound_port is not None
            for idx in range(2):
                workers.append(
                    DistributedWorker(
                        DistributedConfig(
                            role=DistributedRole.WORKER, coordinator_address=f"127.0.0.1:{port}", worker_id=f"can-w{idx}"
                        ),
                        auto_stop_metrics=False,
                    )
                )
            worker_tasks = [asyncio.create_task(w.run()) for w in workers]
            result = await coord.wait_and_run()
            await asyncio.gather(*worker_tasks)

            manifest = json.loads(result.manifest_path.read_text(encoding="utf-8"))
            expected_cancelled = int(manifest["stage_accounting"]["0"]["cancelled_requests"])
            planned = int(manifest["stage_accounting"]["0"]["planned_requests"])
            assert expected_cancelled > 0

            coord_samples, _ = _scrape_http_metrics(coord.metrics_bound_port)
            worker_scrapes = [
                _scrape_http_metrics(w.metrics_bound_port)[0] for w in workers if w.metrics_bound_port is not None
            ]
            assert _get_sample(coord_samples, "inference_perf_stage_requests_finished", stage="0") == float(planned)
            assert _sum_worker_sample(
                worker_scrapes, "inference_perf_requests_total", stage="0", status="cancelled", error_type=""
            ) == float(expected_cancelled)
        finally:
            coord.stop_metrics_server()
            for w in workers:
                w.stop_metrics_server()


# Scenario 4: Mid-stage worker disconnect aborts the run and self-fences the surviving worker.
# Expects coordinator /metrics to report workers_alive < 2, workers_lost_total=1, run_failed{cause="WorkerLost"}=1, stage_running=0,
# and surviving worker /metrics to report worker_fenced=1, lease_remaining=0, and in_flight=0.
async def test_e2e_metrics_mid_stage_worker_loss_and_surviving_worker_fence(tmp_path: Path, fast_tokenizer_dir: Path) -> None:
    server = _ScenarioOpenAIServer(_free_port(), "metrics-model", ttft_s=0.4, itl_s=0.05, output_tokens=4)
    async with server:
        cfg = _metrics_coordinator_config(
            server.base_url,
            fast_tokenizer_dir,
            tmp_path / "out",
            num_workers=2,
            rate=4.0,
            duration=3,
            lease_ttl_sec=3.0,
            heartbeat_interval_sec=0.2,
        )
        coord = DistributedCoordinator(cfg, auto_stop_metrics=False)
        w0: Optional[DistributedWorker] = None
        w1: Optional[DistributedWorker] = None
        try:
            port = await coord.start()
            assert coord.metrics_bound_port is not None
            w0 = DistributedWorker(
                DistributedConfig(role=DistributedRole.WORKER, coordinator_address=f"127.0.0.1:{port}", worker_id="loss-w0"),
                auto_stop_metrics=False,
            )
            w1 = DistributedWorker(
                DistributedConfig(role=DistributedRole.WORKER, coordinator_address=f"127.0.0.1:{port}", worker_id="loss-w1"),
                auto_stop_metrics=False,
            )
            t0 = asyncio.create_task(w0.run())
            t1 = asyncio.create_task(w1.run())
            coord_task = asyncio.create_task(coord.wait_and_run())

            # Wait until stage 0 is actually running, then abruptly kill worker 1.
            deadline = time.monotonic() + 10.0
            while not coord._stage_running and time.monotonic() < deadline:
                await asyncio.sleep(0.05)
            assert coord._stage_running
            t1.cancel()

            with pytest.raises(DistributedRunFailedError):
                await coord_task
            with pytest.raises((WorkerAbortedError, WorkerLeaseExpiredError)):
                await t0
            with pytest.raises((asyncio.CancelledError, WorkerAbortedError, WorkerLeaseExpiredError)):
                await t1

            coord_samples, _ = _scrape_http_metrics(coord.metrics_bound_port)
            assert (_get_sample(coord_samples, "inference_perf_workers_alive") or 0.0) < 2.0
            assert _get_sample(coord_samples, "inference_perf_stage_running", stage="0") == 0.0
            assert _get_sample(coord_samples, "inference_perf_run_failed", cause="WorkerLost") == 1.0
            assert _get_sample(coord_samples, "inference_perf_workers_lost_total", stage="0", cause="WorkerLost") == 1.0

            assert w0.metrics_bound_port is not None
            w0_samples, _ = _scrape_http_metrics(w0.metrics_bound_port)
            assert _get_sample(w0_samples, "inference_perf_worker_fenced") == 1.0
            assert _get_sample(w0_samples, "inference_perf_worker_lease_remaining_seconds") == 0.0
            assert _get_sample(w0_samples, "inference_perf_requests_in_flight", phase="waiting") == 0.0
            assert _get_sample(w0_samples, "inference_perf_requests_in_flight", phase="streaming") == 0.0
        finally:
            coord.stop_metrics_server()
            if w0 is not None:
                w0.stop_metrics_server()
            if w1 is not None:
                w1.stop_metrics_server()


# Scenario 5: Startup clock-skew rejection before any stage runs.
# Expects coordinator /metrics to record run_failed{cause="ClockSkewExceededError"}=1, clock_skew_seconds > budget, and stages_completed=0.
async def test_e2e_metrics_startup_clock_skew_rejection(tmp_path: Path, fast_tokenizer_dir: Path) -> None:
    server = _ScenarioOpenAIServer(_free_port(), "metrics-model")
    async with server:
        cfg = _metrics_coordinator_config(
            server.base_url,
            fast_tokenizer_dir,
            tmp_path / "out",
            num_workers=1,
            max_clock_skew_ms=25.0,
        )
        coord = DistributedCoordinator(cfg, auto_stop_metrics=False)
        worker: Optional[DistributedWorker] = None
        try:
            port = await coord.start()
            assert coord.metrics_bound_port is not None
            # Shift worker wall clock by +250 ms (> 25 ms budget).
            worker = DistributedWorker(
                DistributedConfig(role=DistributedRole.WORKER, coordinator_address=f"127.0.0.1:{port}", worker_id="skew-w0"),
                wall_ns_fn=lambda: time.time_ns() + 250_000_000,
                auto_stop_metrics=False,
            )
            w_task = asyncio.create_task(worker.run())
            with pytest.raises(ClockSkewExceededError):
                await coord.wait_and_run()
            with pytest.raises((WorkerAbortedError, WorkerLeaseExpiredError)):
                await w_task

            coord_samples, _ = _scrape_http_metrics(coord.metrics_bound_port)
            assert _get_sample(coord_samples, "inference_perf_run_failed", cause="ClockSkewExceededError") == 1.0
            skew = _get_sample(coord_samples, "inference_perf_workers_clock_skew_seconds")
            assert skew is not None and skew > 0.1
            assert _get_sample(coord_samples, "inference_perf_stages_completed") == 0.0
        finally:
            coord.stop_metrics_server()
            if worker is not None:
                worker.stop_metrics_server()


# Scenario 6: 2-worker trace_session_replay stage using SyntheticAgentic sessions.
# Expects coordinator session progress gauges to equal planned sessions and worker request totals to reconcile with the final report.
async def test_e2e_metrics_session_replay_stage_reconciles_sessions_and_requests(
    tmp_path: Path, fast_tokenizer_dir: Path
) -> None:
    server = _ScenarioOpenAIServer(_free_port(), "metrics-model", output_tokens=4)
    async with server:
        cfg = Config(
            api=APIConfig(type=APIType.Chat, streaming=True),
            data=DataConfig(
                type=DataGenType.SyntheticAgentic,
                synthetic_agentic=SyntheticAgenticConfig(
                    num_sessions=4,
                    input_tokens_per_turn=Distribution(type=DistributionType.FIXED, mean=16),
                    output_tokens_per_turn=Distribution(type=DistributionType.FIXED, mean=4),
                    turns_per_session=Distribution(type=DistributionType.FIXED, mean=2),
                    shared_system_prompt_len=8,
                    tool_loop_depth=Distribution(type=DistributionType.FIXED, mean=0),
                    tool_call_latency_sec=Distribution(type=DistributionType.FIXED, mean=0.0),
                    user_think_time_sec=Distribution(type=DistributionType.FIXED, mean=0.0),
                ),
            ),
            load=LoadConfig(
                type=LoadType.TRACE_SESSION_REPLAY,
                stages=[TraceSessionReplayLoadStage(concurrent_sessions=4, num_sessions=4)],
                base_seed=99,
            ),
            server=ModelServerClientConfig(
                type=ModelServerType.VLLM,
                model_name="metrics-model",
                base_url=server.base_url,
                wait_for=WaitFor.READY,
            ),
            tokenizer=CustomTokenizerConfig(pretrained_model_name_or_path=str(fast_tokenizer_dir)),
            report=ReportConfig(
                request_lifecycle=RequestLifecycleMetricsReportConfig(summary=True, per_stage=True),
                session_lifecycle=SessionLifecycleReportConfig(summary=True, per_stage=True),
            ),
            storage=StorageConfig(local_storage=StorageConfigBase(path=str(tmp_path / "out"))),
            observability=ObservabilityConfig(metrics=RuntimeMetricsConfig(port=0, linger_seconds=0.0)),
            distributed=DistributedConfig(
                role=DistributedRole.COORDINATOR,
                coordinator_address="127.0.0.1:0",
                num_workers=2,
                start_lead_time_sec=0.3,
                heartbeat_interval_sec=0.25,
                lease_ttl_sec=5.0,
            ),
        )
        coord = DistributedCoordinator(cfg, auto_stop_metrics=False)
        workers: list[DistributedWorker] = []
        try:
            port = await coord.start()
            assert coord.metrics_bound_port is not None
            for idx in range(2):
                workers.append(
                    DistributedWorker(
                        DistributedConfig(
                            role=DistributedRole.WORKER, coordinator_address=f"127.0.0.1:{port}", worker_id=f"sess-w{idx}"
                        ),
                        auto_stop_metrics=False,
                    )
                )
            worker_tasks = [asyncio.create_task(w.run()) for w in workers]
            result = await coord.wait_and_run()
            await asyncio.gather(*worker_tasks)

            coord_samples, _ = _scrape_http_metrics(coord.metrics_bound_port)
            worker_scrapes = [
                _scrape_http_metrics(w.metrics_bound_port)[0] for w in workers if w.metrics_bound_port is not None
            ]
            assert len(worker_scrapes) == 2

            assert _get_sample(coord_samples, "inference_perf_stage_sessions_planned", stage="0") == 4.0
            assert _get_sample(coord_samples, "inference_perf_stage_sessions_finished", stage="0") == 4.0
            assert _get_sample(coord_samples, "inference_perf_stage_sessions_skipped", stage="0") == 0.0
            assert _get_sample(coord_samples, "inference_perf_stages_completed") == 1.0
            assert (_get_sample(coord_samples, "inference_perf_worker_chunks_received_total", stage="0") or 0.0) >= 1.0

            summary = next(r.contents for r in result.reports if r.name == "summary_lifecycle_metrics")
            expected_reqs = int(summary["load_summary"]["count"])
            assert expected_reqs == 8
            assert _sum_worker_sample(
                worker_scrapes, "inference_perf_requests_total", stage="0", status="success", error_type=""
            ) == float(expected_reqs)
            # Session stages have no fixed per-worker shard count, so worker_requests_planned is absent.
            for ws in worker_scrapes:
                assert _get_sample(ws, "inference_perf_worker_requests_planned", stage="0") is None
        finally:
            coord.stop_metrics_server()
            for w in workers:
                w.stop_metrics_server()
