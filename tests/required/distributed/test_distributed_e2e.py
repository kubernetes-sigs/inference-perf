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
"""End-to-end gRPC integration and fault-injection tests for distributed load generation."""

from __future__ import annotations

import asyncio
import json
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Callable, Optional

import pytest
from aiohttp import web
from tokenizers import Tokenizer, models, pre_tokenizers

from inference_perf.client.server_metrics.base import StageStatus
from inference_perf.config import (
    APIConfig,
    APIType,
    CircuitBreakerConfig,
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
    MetricsSpec,
    ModelServerClientConfig,
    ModelServerType,
    ReportConfig,
    RequestLifecycleMetricsReportConfig,
    SessionLifecycleReportConfig,
    SharedPrefix,
    StandardLoadStage,
    StorageConfig,
    StorageConfigBase,
    SyntheticAgenticConfig,
    TraceSessionReplayLoadStage,
    TriggerConsecutive,
    WaitFor,
)
from inference_perf.client.modelserver import openai_client as openai_client_mod
from inference_perf.distributed.clock import ClockSkewExceededError
from inference_perf.distributed.coordinator import (
    DistributedCoordinator,
    DistributedRunFailedError,
    DistributedRunResult,
)
from inference_perf.distributed.worker import DistributedWorker, WorkerAbortedError, WorkerLeaseExpiredError
from inference_perf.utils.custom_tokenizer import CustomTokenizer


# Restores the real CustomTokenizer on openai_client in case an unrelated test replaced it at import time.
@pytest.fixture(autouse=True)
def _restore_real_custom_tokenizer(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(openai_client_mod, "CustomTokenizer", CustomTokenizer)


# Lightweight streaming OpenAI-compatible HTTP server for offline distributed integration tests.
class _FakeOpenAIServer:
    def __init__(
        self,
        port: int,
        model: str,
        *,
        ttft_s: float = 0.015,
        itl_s: float = 0.002,
        default_output_tokens: int = 6,
    ) -> None:
        self.port = port
        self.model = model
        self.ttft_s = ttft_s
        self.itl_s = itl_s
        self.default_output_tokens = default_output_tokens
        self.requests: list[dict[str, object]] = []
        self._runner: Optional[web.AppRunner] = None

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    async def __aenter__(self) -> "_FakeOpenAIServer":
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
        self.requests.append({"route": route, "body": body})
        max_tok_raw = body.get("max_tokens", body.get("max_completion_tokens"))
        n_out = int(max_tok_raw) if isinstance(max_tok_raw, int) and max_tok_raw > 0 else self.default_output_tokens
        n_out = min(n_out, self.default_output_tokens)
        words = [f" tok{i}" for i in range(n_out)]
        usage = {"prompt_tokens": 12, "completion_tokens": n_out, "total_tokens": 12 + n_out}
        if not body.get("stream", False):
            await asyncio.sleep(self.ttft_s + self.itl_s * max(0, n_out - 1))
            text = "".join(words)
            if route == "/v1/completions":
                choice: dict[str, object] = {"index": 0, "text": text, "finish_reason": "length"}
                kind = "text_completion"
            else:
                choice = {"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "length"}
                kind = "chat.completion"
            return web.json_response(
                {"id": "fake-0", "object": kind, "created": 0, "model": self.model, "choices": [choice], "usage": usage}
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
            payload = {"id": "fake-0", "object": kind, "created": 0, "model": self.model, "choices": [chunk_choice]}
            await resp.write(f"data: {json.dumps(payload)}\n\n".encode("utf-8"))
        stream_opts = body.get("stream_options")
        if isinstance(stream_opts, dict) and stream_opts.get("include_usage"):
            usage_payload = {"id": "fake-0", "object": kind, "created": 0, "model": self.model, "choices": [], "usage": usage}
            await resp.write(f"data: {json.dumps(usage_payload)}\n\n".encode("utf-8"))
        await resp.write(b"data: [DONE]\n\n")
        await resp.write_eof()
        return resp


# Allocates an unused localhost TCP port for test servers.
def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


# Builds a tiny offline PreTrainedTokenizerFast directory once per module (~4ms load time per worker).
@pytest.fixture(scope="module")
def test_tokenizer_dir(tmp_path_factory: pytest.TempPathFactory) -> str:
    dest = tmp_path_factory.mktemp("fast_tokenizer")
    vocab = {"<unk>": 0, "<bos>": 1, "<eos>": 2, **{f"tok{i}": i + 3 for i in range(512)}}
    tok = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.save(str(dest / "tokenizer.json"))
    (dest / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "tokenizer_class": "PreTrainedTokenizerFast",
                "unk_token": "<unk>",
                "bos_token": "<bos>",
                "eos_token": "<eos>",
                "chat_template": "{% for m in messages %}{{ m.role }}: {{ m.content }}\n{% endfor %}",
            }
        ),
        encoding="utf-8",
    )
    return str(dest)


# Runs a coordinator with ``num_workers`` in-process DistributedWorker tasks over real localhost gRPC.
async def _run_cluster(
    config: Config,
    artifact_dir: Path,
    *,
    worker_clocks: Optional[dict[int, tuple[Callable[[], int], Callable[[], float]]]] = None,
) -> DistributedRunResult:
    assert config.distributed is not None
    coord = DistributedCoordinator(config, artifact_dir=artifact_dir)
    port = await coord.start()
    addr = f"127.0.0.1:{port}"
    num_workers = config.distributed.num_workers

    worker_tasks: list[asyncio.Task[None]] = []
    for idx in range(num_workers):
        wcfg = DistributedConfig(
            role=DistributedRole.WORKER,
            coordinator_address=addr,
            worker_id=f"test-worker-{idx}",
            heartbeat_interval_sec=config.distributed.heartbeat_interval_sec,
            lease_ttl_sec=config.distributed.lease_ttl_sec,
        )
        wall_fn, mono_fn = (worker_clocks or {}).get(idx, (time.time_ns, time.perf_counter))
        worker = DistributedWorker(wcfg, wall_ns_fn=wall_fn, mono_fn=mono_fn)
        worker_tasks.append(asyncio.create_task(worker.run()))

    try:
        result = await coord.wait_and_run()
        await asyncio.gather(*worker_tasks)
        return result
    except Exception:
        await asyncio.gather(*worker_tasks, return_exceptions=True)
        raise


# Compares a 1-worker vs 4-worker distributed run against a streaming AbsorberServer across #829 rate,
# #856 Exponential, and #856 Gamma stages; asserts exact request counts, zero duplicates, and matching latency/rates.
async def test_1_vs_4_worker_equivalence_expression_stages(tmp_path: Path, test_tokenizer_dir: str) -> None:
    port = _free_port()
    async with _FakeOpenAIServer(port=port, model="test-model", ttft_s=0.015, itl_s=0.002, default_output_tokens=6) as server:
        summaries: dict[int, dict[int, dict[str, object]]] = {}
        absorbed_counts: dict[int, int] = {}

        for num_workers in (1, 4):
            server.requests.clear()
            out_dir = tmp_path / f"reports_{num_workers}"
            cfg = Config(
                api=APIConfig(type=APIType.Completion, streaming=True),
                data=DataConfig(type=DataGenType.Mock),
                load=LoadConfig(
                    base_seed=4242,
                    interval=0.1,
                    stages=[
                        StandardLoadStage(rate="8 + 2*t", duration=2),
                        StandardLoadStage(request_interval="Exponential(12)", duration=2),
                        StandardLoadStage(request_interval="Gamma(0.5, 0.15)", duration=2),
                    ],
                ),
                tokenizer=CustomTokenizerConfig(pretrained_model_name_or_path=test_tokenizer_dir),
                server=ModelServerClientConfig(
                    type=ModelServerType.VLLM,
                    model_name="test-model",
                    base_url=server.base_url,
                    wait_for=WaitFor.READY,
                ),
                storage=StorageConfig(local_storage=StorageConfigBase(path=str(out_dir))),
                distributed=DistributedConfig(
                    role=DistributedRole.COORDINATOR,
                    coordinator_address="127.0.0.1:0",
                    num_workers=num_workers,
                    start_lead_time_sec=0.3,
                    heartbeat_interval_sec=0.2,
                    lease_ttl_sec=5.0,
                    artifact_chunk_requests=10,
                ),
            )
            result = await _run_cluster(cfg, tmp_path / f"artifacts_{num_workers}")
            manifest = json.loads(result.manifest_path.read_text(encoding="utf-8"))
            assert manifest["status"] == "COMPLETED"
            assert len(manifest["chunks"]) >= num_workers

            stage_map: dict[int, dict[str, object]] = {}
            for rpt in result.reports:
                if rpt.name.startswith("stage_") and rpt.name.endswith("_lifecycle_metrics"):
                    sid = int(rpt.name.split("_")[1])
                    assert isinstance(rpt.contents, dict)
                    stage_map[sid] = rpt.contents
            summaries[num_workers] = stage_map
            absorbed_counts[num_workers] = len(server.requests)

    assert absorbed_counts[1] == absorbed_counts[4]
    assert absorbed_counts[4] > 30
    for sid in (0, 1, 2):
        s1 = summaries[1][sid]
        s4 = summaries[4][sid]
        ls1, ls4 = s1["load_summary"], s4["load_summary"]
        succ1, succ4 = s1["successes"], s4["successes"]
        assert isinstance(ls1, dict) and isinstance(ls4, dict)
        assert isinstance(succ1, dict) and isinstance(succ4, dict)
        assert ls1["count"] == ls4["count"]
        assert succ1["count"] == succ4["count"]
        assert ls4["achieved_rate"] == pytest.approx(ls1["achieved_rate"], rel=0.25)
        lat1, lat4 = succ1["latency"], succ4["latency"]
        assert isinstance(lat1, dict) and isinstance(lat4, dict)
        ttft1, ttft4 = lat1["time_to_first_token"], lat4["time_to_first_token"]
        assert isinstance(ttft1, dict) and isinstance(ttft4, dict)
        assert ttft4["median"] == pytest.approx(ttft1["median"], abs=0.03)


# Compares 1-worker vs 4-worker SharedPrefix runs over gRPC and verifies identical exact prompt multisets.
# Proves distributed sharding preserves the exact KV-cache prefix working set without multiplying num_groups.
async def test_1_vs_4_worker_equivalence_shared_prefix_working_set(tmp_path: Path, test_tokenizer_dir: str) -> None:
    port = _free_port()
    async with _FakeOpenAIServer(port=port, model="test-model", ttft_s=0.005, itl_s=0.001, default_output_tokens=4) as server:
        prompts_by_workers: dict[int, list[str]] = {}
        for num_workers in (1, 4):
            server.requests.clear()
            cfg = Config(
                api=APIConfig(type=APIType.Completion, streaming=True),
                data=DataConfig(
                    type=DataGenType.SharedPrefix,
                    shared_prefix=SharedPrefix(
                        num_groups=3,
                        num_prompts_per_group=4,
                        system_prompt_len=8,
                        question_len=4,
                        output_len=4,
                        seed=2026,
                    ),
                ),
                load=LoadConfig(base_seed=303, stages=[StandardLoadStage(rate="10", duration=2)]),
                tokenizer=CustomTokenizerConfig(pretrained_model_name_or_path=test_tokenizer_dir),
                server=ModelServerClientConfig(
                    type=ModelServerType.VLLM,
                    model_name="test-model",
                    base_url=server.base_url,
                    wait_for=WaitFor.READY,
                ),
                storage=StorageConfig(local_storage=StorageConfigBase(path=str(tmp_path / f"sp_reports_{num_workers}"))),
                distributed=DistributedConfig(
                    role=DistributedRole.COORDINATOR,
                    coordinator_address="127.0.0.1:0",
                    num_workers=num_workers,
                    start_lead_time_sec=0.3,
                    heartbeat_interval_sec=0.2,
                    lease_ttl_sec=5.0,
                ),
            )
            await _run_cluster(cfg, tmp_path / f"sp_artifacts_{num_workers}")
            prompts: list[str] = []
            for req in server.requests:
                body = req.get("body")
                if isinstance(body, dict) and "prompt" in body:
                    prompts.append(str(body["prompt"]))
            prompts.sort()
            prompts_by_workers[num_workers] = prompts

        assert len(prompts_by_workers[1]) == 20
        assert prompts_by_workers[1] == prompts_by_workers[4]


# Injects +10,000s monotonic offset and +20ms wall skew (passes within 50ms budget and keeps benchmark_time_seconds accurate),
# then injects +150ms wall skew (exceeds 50ms budget: aborts before sending any request, writes FAILED manifest).
async def test_clock_skew_compensation_and_budget_rejection(tmp_path: Path, test_tokenizer_dir: str) -> None:
    port = _free_port()
    async with _FakeOpenAIServer(port=port, model="test-model", ttft_s=0.01, itl_s=0.001, default_output_tokens=4) as server:
        # Case 1: +10,000s monotonic uptime difference + 20ms wall offset (within 50ms budget).
        cfg_ok = Config(
            api=APIConfig(type=APIType.Completion, streaming=True),
            data=DataConfig(type=DataGenType.Mock),
            load=LoadConfig(base_seed=100, stages=[StandardLoadStage(rate="10", duration=1)]),
            tokenizer=CustomTokenizerConfig(pretrained_model_name_or_path=test_tokenizer_dir),
            server=ModelServerClientConfig(type=ModelServerType.VLLM, model_name="test-model", base_url=server.base_url),
            storage=StorageConfig(local_storage=StorageConfigBase(path=str(tmp_path / "ok_reports"))),
            distributed=DistributedConfig(
                role=DistributedRole.COORDINATOR,
                coordinator_address="127.0.0.1:0",
                num_workers=2,
                max_clock_skew_ms=50.0,
                start_lead_time_sec=0.3,
                heartbeat_interval_sec=0.2,
                lease_ttl_sec=5.0,
            ),
        )
        res_ok = await _run_cluster(
            cfg_ok,
            tmp_path / "ok_artifacts",
            worker_clocks={
                1: (
                    lambda: time.time_ns() + 20_000_000,  # +20ms wall skew
                    lambda: time.perf_counter() + 10_000.0,  # +10,000s unrelated monotonic origin
                )
            },
        )
        stage0 = next(r.contents for r in res_ok.reports if r.name == "stage_0_lifecycle_metrics")
        assert isinstance(stage0, dict)
        bench_time = stage0["benchmark_time_seconds"]
        assert isinstance(bench_time, float)
        # If monotonic clocks had been mixed raw, benchmark_time_seconds would be ~10,000s.
        assert 0.5 < bench_time < 5.0
        assert res_ok.max_clock_skew_ms <= 50.0

        # Case 2: +150ms wall skew exceeds 50ms budget -> fail fast with zero requests sent.
        server.requests.clear()
        bad_reports_dir = tmp_path / "bad_reports"
        bad_artifacts_dir = tmp_path / "bad_artifacts"
        cfg_bad = Config(
            api=APIConfig(type=APIType.Completion, streaming=True),
            data=DataConfig(type=DataGenType.Mock),
            load=LoadConfig(base_seed=100, stages=[StandardLoadStage(rate="10", duration=1)]),
            tokenizer=CustomTokenizerConfig(pretrained_model_name_or_path=test_tokenizer_dir),
            server=ModelServerClientConfig(type=ModelServerType.VLLM, model_name="test-model", base_url=server.base_url),
            storage=StorageConfig(local_storage=StorageConfigBase(path=str(bad_reports_dir))),
            distributed=DistributedConfig(
                role=DistributedRole.COORDINATOR,
                coordinator_address="127.0.0.1:0",
                num_workers=2,
                max_clock_skew_ms=50.0,
                start_lead_time_sec=0.3,
                heartbeat_interval_sec=0.2,
                lease_ttl_sec=5.0,
            ),
        )
        with pytest.raises(ClockSkewExceededError):
            await _run_cluster(
                cfg_bad,
                bad_artifacts_dir,
                worker_clocks={1: (lambda: time.time_ns() + 150_000_000, time.perf_counter)},
            )
        assert len(server.requests) == 0
        manifest = json.loads((bad_artifacts_dir / "run_manifest.json").read_text(encoding="utf-8"))
        assert manifest["status"] == "FAILED"
        assert not (bad_reports_dir / "summary_lifecycle_metrics.json").exists()


# Spawns 2 real worker OS subprocesses and sends SIGKILL to worker 1 mid-stage.
# Coordinator fails the entire run immediately, keeps closed forensic chunks with status FAILED, and emits no summary report.
async def test_mid_stage_worker_sigkill_fails_entire_run(tmp_path: Path, test_tokenizer_dir: str) -> None:
    port = _free_port()
    reports_dir = tmp_path / "sigkill_reports"
    artifact_dir = tmp_path / "sigkill_artifacts"

    async with _FakeOpenAIServer(port=port, model="test-model", ttft_s=0.02, itl_s=0.002, default_output_tokens=4) as server:
        cfg = Config(
            api=APIConfig(type=APIType.Completion, streaming=True),
            data=DataConfig(type=DataGenType.Mock),
            load=LoadConfig(base_seed=7, stages=[StandardLoadStage(rate="20", duration=10)]),
            tokenizer=CustomTokenizerConfig(pretrained_model_name_or_path=test_tokenizer_dir),
            server=ModelServerClientConfig(type=ModelServerType.VLLM, model_name="test-model", base_url=server.base_url),
            storage=StorageConfig(local_storage=StorageConfigBase(path=str(reports_dir))),
            distributed=DistributedConfig(
                role=DistributedRole.COORDINATOR,
                coordinator_address="127.0.0.1:0",
                num_workers=2,
                start_lead_time_sec=0.3,
                heartbeat_interval_sec=0.2,
                lease_ttl_sec=1.0,
                artifact_chunk_requests=2,
            ),
        )
        coord = DistributedCoordinator(cfg, artifact_dir=artifact_dir)
        coord_port = await coord.start()
        addr = f"127.0.0.1:{coord_port}"

        procs: list[subprocess.Popen[str]] = []
        for idx in range(2):
            procs.append(
                subprocess.Popen(
                    [
                        sys.executable,
                        "-m",
                        "inference_perf.main",
                        "--distributed.role",
                        "worker",
                        "--distributed.coordinator_address",
                        addr,
                        "--distributed.worker_id",
                        f"subproc-worker-{idx}",
                    ],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
            )

        coord_task = asyncio.create_task(coord.wait_and_run())
        try:
            # Wait until requests are actively flowing and at least one chunk has flushed. Two cold worker
            # subprocess starts dominate this wait, and they slow down under coverage tracing and a busy
            # machine, so the budget is wide. The loop exits as soon as requests flow.
            deadline = time.monotonic() + 60.0
            while len(server.requests) < 8 and time.monotonic() < deadline:
                await asyncio.sleep(0.05)
            worker_states = "; ".join(
                f"worker {idx} " + ("still running" if p.poll() is None else f"exited rc={p.returncode}")
                for idx, p in enumerate(procs)
            )
            assert len(server.requests) >= 8, f"Expected workers to send requests before SIGKILL ({worker_states})"

            # Kill worker 1 abruptly with SIGKILL.
            os.kill(procs[1].pid, signal.SIGKILL)

            with pytest.raises(DistributedRunFailedError):
                await asyncio.wait_for(coord_task, timeout=10.0)
        finally:
            for p in procs:
                if p.poll() is None:
                    try:
                        p.wait(timeout=5.0)
                    except subprocess.TimeoutExpired:
                        p.kill()
                        p.wait(timeout=5.0)

    # Surviving worker 0 must have been aborted and exited non-zero.
    assert procs[0].returncode != 0
    manifest = json.loads((artifact_dir / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "FAILED"
    assert manifest["failure_reason"]
    # Already-closed forensic chunks are preserved, while passing reports are never written.
    assert len(manifest["chunks"]) >= 1
    assert not (reports_dir / "summary_lifecycle_metrics.json").exists()
    assert not (reports_dir / "stage_0_lifecycle_metrics.json").exists()


# Simulates a coordinator-to-worker network partition (dropping HeartbeatAck) while AbsorberServer stays reachable.
# Partitioned worker self-fences within lease_ttl_sec so no zombie requests continue hitting the model server.
async def test_network_partition_worker_self_fences_within_lease_ttl(tmp_path: Path, test_tokenizer_dir: str) -> None:
    port = _free_port()
    reports_dir = tmp_path / "partition_reports"
    artifact_dir = tmp_path / "partition_artifacts"

    async with _FakeOpenAIServer(port=port, model="test-model", ttft_s=0.01, itl_s=0.001, default_output_tokens=2) as server:
        cfg = Config(
            api=APIConfig(type=APIType.Completion, streaming=True),
            data=DataConfig(type=DataGenType.Mock),
            load=LoadConfig(base_seed=11, stages=[StandardLoadStage(rate="20", duration=15)]),
            tokenizer=CustomTokenizerConfig(pretrained_model_name_or_path=test_tokenizer_dir),
            server=ModelServerClientConfig(type=ModelServerType.VLLM, model_name="test-model", base_url=server.base_url),
            storage=StorageConfig(local_storage=StorageConfigBase(path=str(reports_dir))),
            distributed=DistributedConfig(
                role=DistributedRole.COORDINATOR,
                coordinator_address="127.0.0.1:0",
                num_workers=2,
                start_lead_time_sec=0.3,
                heartbeat_interval_sec=0.15,
                lease_ttl_sec=0.6,
            ),
        )
        coord = DistributedCoordinator(cfg, artifact_dir=artifact_dir)
        coord_port = await coord.start()
        addr = f"127.0.0.1:{coord_port}"

        w0 = DistributedWorker(
            DistributedConfig(
                role=DistributedRole.WORKER,
                coordinator_address=addr,
                worker_id="w0",
                heartbeat_interval_sec=0.15,
                lease_ttl_sec=0.6,
            )
        )
        w1 = DistributedWorker(
            DistributedConfig(
                role=DistributedRole.WORKER,
                coordinator_address=addr,
                worker_id="w1",
                heartbeat_interval_sec=0.15,
                lease_ttl_sec=0.6,
            )
        )
        t0 = asyncio.create_task(w0.run())
        t1 = asyncio.create_task(w1.run())
        coord_task = asyncio.create_task(coord.wait_and_run())

        try:
            # Wait until load is running, then blackhole coordinator->w1 messages (simulating a silent partition).
            deadline = time.monotonic() + 10.0
            while len(server.requests) < 6 and time.monotonic() < deadline:
                await asyncio.sleep(0.05)
            assert len(server.requests) >= 6

            peer1 = next(p for p in coord._peers.values() if p.worker_id == "w1")
            # Drop all outbound messages to w1 so w1 never gets HeartbeatAck or AbortRun.
            peer1.drop_outbound = True
            partition_t = time.monotonic()

            with pytest.raises(WorkerLeaseExpiredError):
                await asyncio.wait_for(t1, timeout=3.0)
            fence_elapsed = time.monotonic() - partition_t
            assert fence_elapsed < 2.0

            # Coordinator must also fail the run cleanly and abort w0.
            with pytest.raises(DistributedRunFailedError):
                await asyncio.wait_for(coord_task, timeout=5.0)
            await asyncio.gather(t0, return_exceptions=True)

            # Confirm zero zombie requests arrive at the model server after the fence settles.
            count_after_fence = len(server.requests)
            await asyncio.sleep(0.5)
            assert len(server.requests) == count_after_fence
            assert not (reports_dir / "summary_lifecycle_metrics.json").exists()
        finally:
            for task in (t0, t1, coord_task):
                if not task.done():
                    task.cancel()
            await asyncio.gather(t0, t1, coord_task, return_exceptions=True)


# Exercises fleet-global #823 stop_condition ("completed >= 16") across 4 workers and verifies early stage stop.
async def test_fleet_global_stop_condition_ends_stage_early(tmp_path: Path, test_tokenizer_dir: str) -> None:
    port = _free_port()
    async with _FakeOpenAIServer(port=port, model="test-model", ttft_s=0.01, itl_s=0.001, default_output_tokens=3) as server:
        cfg = Config(
            api=APIConfig(type=APIType.Completion, streaming=True),
            data=DataConfig(type=DataGenType.Mock),
            load=LoadConfig(
                base_seed=55,
                stage_teardown_grace_seconds=2.0,
                stages=[StandardLoadStage(rate="20", stop_condition="(t >= 30) | (completed >= 16)")],
            ),
            tokenizer=CustomTokenizerConfig(pretrained_model_name_or_path=test_tokenizer_dir),
            server=ModelServerClientConfig(type=ModelServerType.VLLM, model_name="test-model", base_url=server.base_url),
            storage=StorageConfig(local_storage=StorageConfigBase(path=str(tmp_path / "stop_reports"))),
            distributed=DistributedConfig(
                role=DistributedRole.COORDINATOR,
                coordinator_address="127.0.0.1:0",
                num_workers=4,
                start_lead_time_sec=0.3,
                heartbeat_interval_sec=0.15,
                telemetry_interval_sec=0.1,
                lease_ttl_sec=5.0,
            ),
        )
        t_start = time.monotonic()
        result = await _run_cluster(cfg, tmp_path / "stop_artifacts")
        elapsed = time.monotonic() - t_start

        assert elapsed < 10.0
        sinfo = result.stage_runtime_info[0]
        assert sinfo.stop_condition_met_at is not None
        assert sinfo.stop_condition_met_at < 10.0
        assert sinfo.dropped_requests is not None and sinfo.dropped_requests > 0


# Exercises fleet-global SimpleCircuitBreaker (TriggerConsecutive=4) across 4 workers against an HTTP 503 server.
async def test_fleet_global_circuit_breaker_trips_across_workers(tmp_path: Path, test_tokenizer_dir: str) -> None:
    port = _free_port()

    async def handle_health(_req: web.Request) -> web.Response:
        return web.Response(text="ok")

    async def handle_models(_req: web.Request) -> web.Response:
        return web.json_response({"object": "list", "data": [{"id": "fail-model", "object": "model", "root": "fail-model"}]})

    async def handle_fail(_req: web.Request) -> web.Response:
        return web.json_response({"error": {"message": "overloaded"}}, status=503)

    app = web.Application()
    app.router.add_get("/health", handle_health)
    app.router.add_get("/v1/models", handle_models)
    app.router.add_post("/v1/completions", handle_fail)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", port)
    await site.start()
    try:
        cfg = Config(
            api=APIConfig(type=APIType.Completion, streaming=False),
            data=DataConfig(type=DataGenType.Mock),
            load=LoadConfig(
                base_seed=19,
                circuit_breakers=["fail_fast"],
                stage_teardown_grace_seconds=2.0,
                stages=[StandardLoadStage(rate="16", duration=15)],
            ),
            circuit_breakers=[
                CircuitBreakerConfig(
                    name="fail_fast",
                    metrics=MetricsSpec(matches=["error != null"], rules=["error != null"]),
                    triggers=[TriggerConsecutive(type="consecutive", threshold=4)],
                )
            ],
            tokenizer=CustomTokenizerConfig(pretrained_model_name_or_path=test_tokenizer_dir),
            server=ModelServerClientConfig(
                type=ModelServerType.VLLM,
                model_name="fail-model",
                base_url=f"http://127.0.0.1:{port}",
                wait_for=WaitFor.READY,
            ),
            storage=StorageConfig(local_storage=StorageConfigBase(path=str(tmp_path / "cb_reports"))),
            distributed=DistributedConfig(
                role=DistributedRole.COORDINATOR,
                coordinator_address="127.0.0.1:0",
                num_workers=4,
                start_lead_time_sec=0.3,
                heartbeat_interval_sec=0.15,
                telemetry_interval_sec=0.1,
                lease_ttl_sec=5.0,
            ),
        )
        t_start = time.monotonic()
        result = await _run_cluster(cfg, tmp_path / "cb_artifacts")
        elapsed = time.monotonic() - t_start
        assert elapsed < 8.0
        assert result.stage_runtime_info[0].status == StageStatus.FAILED
    finally:
        await runner.cleanup()


# Runs TRACE_SESSION_REPLAY (SyntheticAgentic, 6 sessions, concurrent_sessions=4) across 4 workers against AbsorberServer.
# Verifies all 6 sessions complete via LPT dynamic leasing and emit enriched session lifecycle reports.
async def test_session_replay_dynamic_lpt_pool_across_4_workers(tmp_path: Path, test_tokenizer_dir: str) -> None:
    port = _free_port()
    async with _FakeOpenAIServer(port=port, model="test-model", ttft_s=0.01, itl_s=0.001, default_output_tokens=6) as server:
        cfg = Config(
            api=APIConfig(type=APIType.Chat, streaming=True),
            data=DataConfig(
                type=DataGenType.SyntheticAgentic,
                synthetic_agentic=SyntheticAgenticConfig(
                    num_sessions=6,
                    input_tokens_per_turn=Distribution(type=DistributionType.FIXED, mean=16),
                    output_tokens_per_turn=Distribution(type=DistributionType.FIXED, mean=6),
                    turns_per_session=Distribution(type=DistributionType.FIXED, mean=2),
                    shared_system_prompt_len=8,
                    tool_loop_depth=Distribution(type=DistributionType.FIXED, mean=0),
                    tool_call_latency_sec=Distribution(type=DistributionType.FIXED, mean=0.0),
                    user_think_time_sec=Distribution(type=DistributionType.FIXED, mean=0.0),
                ),
            ),
            load=LoadConfig(
                type=LoadType.TRACE_SESSION_REPLAY,
                base_seed=77,
                stages=[TraceSessionReplayLoadStage(concurrent_sessions=4, num_sessions=6)],
            ),
            tokenizer=CustomTokenizerConfig(pretrained_model_name_or_path=test_tokenizer_dir),
            server=ModelServerClientConfig(
                type=ModelServerType.VLLM,
                model_name="test-model",
                base_url=server.base_url,
                wait_for=WaitFor.READY,
            ),
            report=ReportConfig(
                request_lifecycle=RequestLifecycleMetricsReportConfig(summary=True, per_stage=True, per_request=False),
                session_lifecycle=SessionLifecycleReportConfig(summary=True, per_stage=True, per_session=True),
            ),
            storage=StorageConfig(local_storage=StorageConfigBase(path=str(tmp_path / "sess_reports"))),
            distributed=DistributedConfig(
                role=DistributedRole.COORDINATOR,
                coordinator_address="127.0.0.1:0",
                num_workers=4,
                start_lead_time_sec=0.3,
                heartbeat_interval_sec=0.2,
                lease_ttl_sec=5.0,
            ),
        )
        result = await _run_cluster(cfg, tmp_path / "sess_artifacts")
        sess_summary = next((r.contents for r in result.reports if r.name == "summary_session_lifecycle_metrics"), None)
        assert isinstance(sess_summary, dict)
        assert sess_summary["num_sessions"] == 6
        assert sess_summary["num_sessions_succeeded"] == 6
        assert len(server.requests) >= 12


# Starts a worker targeting a port before the coordinator binds it (simulating Kubernetes pod startup race).
# Verifies the worker retries UNAVAILABLE until the coordinator starts, registers cleanly, and completes the run.
async def test_worker_retries_unavailable_until_coordinator_starts(tmp_path: Path, test_tokenizer_dir: str) -> None:
    server_port = _free_port()
    coord_port = _free_port()
    addr = f"127.0.0.1:{coord_port}"

    async with _FakeOpenAIServer(
        port=server_port, model="test-model", ttft_s=0.005, itl_s=0.001, default_output_tokens=2
    ) as server:
        cfg = Config(
            api=APIConfig(type=APIType.Completion, streaming=True),
            data=DataConfig(type=DataGenType.Mock),
            load=LoadConfig(base_seed=23, stages=[StandardLoadStage(rate="8", duration=1)]),
            tokenizer=CustomTokenizerConfig(pretrained_model_name_or_path=test_tokenizer_dir),
            server=ModelServerClientConfig(type=ModelServerType.VLLM, model_name="test-model", base_url=server.base_url),
            storage=StorageConfig(local_storage=StorageConfigBase(path=str(tmp_path / "retry_reports"))),
            distributed=DistributedConfig(
                role=DistributedRole.COORDINATOR,
                coordinator_address=addr,
                num_workers=1,
                start_lead_time_sec=0.25,
                startup_timeout_sec=10.0,
                heartbeat_interval_sec=0.2,
                lease_ttl_sec=2.0,
            ),
        )
        worker = DistributedWorker(
            DistributedConfig(
                role=DistributedRole.WORKER,
                coordinator_address=addr,
                worker_id="early-worker",
                startup_timeout_sec=10.0,
                heartbeat_interval_sec=0.2,
                lease_ttl_sec=2.0,
            )
        )
        # Launch worker before coordinator binds the gRPC socket.
        worker_task = asyncio.create_task(worker.run())
        await asyncio.sleep(0.5)
        assert not worker_task.done(), "Worker should keep retrying while coordinator has not bound yet"

        coord = DistributedCoordinator(cfg, artifact_dir=tmp_path / "retry_artifacts")
        result = await coord.run()
        await asyncio.wait_for(worker_task, timeout=5.0)
        summary = next(r.contents for r in result.reports if r.name == "summary_lifecycle_metrics")
        assert isinstance(summary, dict)
        assert summary["successes"]["count"] == 8


# Starts a worker targeting an unbound port with startup_timeout_sec=0.5.
# Verifies the pre-registration retry loop exits promptly with WorkerAbortedError once the timeout elapses.
async def test_worker_startup_retry_times_out_when_coordinator_unreachable() -> None:
    dead_port = _free_port()
    worker = DistributedWorker(
        DistributedConfig(
            role=DistributedRole.WORKER,
            coordinator_address=f"127.0.0.1:{dead_port}",
            worker_id="orphan-worker",
            startup_timeout_sec=0.5,
        )
    )
    t0 = time.monotonic()
    with pytest.raises(WorkerAbortedError):
        await asyncio.wait_for(worker.run(), timeout=5.0)
    elapsed = time.monotonic() - t0
    assert 0.4 <= elapsed < 3.0


# Runs a 10-session SyntheticAgentic replay across 2 workers with asymmetric latency (slow=180 ms vs. fast=5 ms per turn).
# Expects all 10 sessions (20 requests) to complete and dynamic least-loaded assignment to route strictly more work to the faster worker.
async def test_session_replay_dynamic_scheduling_absorbs_asymmetric_worker_speed(
    tmp_path: Path, test_tokenizer_dir: str
) -> None:
    cfg = Config(
        api=APIConfig(type=APIType.Chat, streaming=False),
        data=DataConfig(
            type=DataGenType.SyntheticAgentic,
            synthetic_agentic=SyntheticAgenticConfig(
                num_sessions=10,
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
            base_seed=109,
            stages=[TraceSessionReplayLoadStage(concurrent_sessions=4, num_sessions=10)],
        ),
        tokenizer=CustomTokenizerConfig(pretrained_model_name_or_path=test_tokenizer_dir),
        server=ModelServerClientConfig(type=ModelServerType.MOCK, base_url="http://mock"),
        report=ReportConfig(
            request_lifecycle=RequestLifecycleMetricsReportConfig(summary=True, per_stage=True),
            session_lifecycle=SessionLifecycleReportConfig(summary=True, per_stage=True),
        ),
        storage=StorageConfig(local_storage=StorageConfigBase(path=str(tmp_path / "asym_reports"))),
        distributed=DistributedConfig(
            role=DistributedRole.COORDINATOR,
            coordinator_address="127.0.0.1:0",
            num_workers=2,
            start_lead_time_sec=0.3,
            heartbeat_interval_sec=0.2,
            lease_ttl_sec=5.0,
        ),
    )

    coord = DistributedCoordinator(cfg, artifact_dir=tmp_path / "asym_artifacts")
    port = await coord.start()
    slow_worker = DistributedWorker(
        DistributedConfig(role=DistributedRole.WORKER, coordinator_address=f"127.0.0.1:{port}", worker_id="slow-worker"),
        mock_latency=0.18,
    )
    fast_worker = DistributedWorker(
        DistributedConfig(role=DistributedRole.WORKER, coordinator_address=f"127.0.0.1:{port}", worker_id="fast-worker"),
        mock_latency=0.005,
    )
    worker_tasks = [asyncio.create_task(slow_worker.run()), asyncio.create_task(fast_worker.run())]
    result = await coord.wait_and_run()
    await asyncio.gather(*worker_tasks)

    manifest = json.loads(result.manifest_path.read_text(encoding="utf-8"))
    assert manifest["status"] == "COMPLETED"
    assert manifest["stage_accounting"]["0"]["completed_sessions"] == 10

    rank_by_id = {str(w["worker_id"]): int(w["worker_rank"]) for w in manifest["workers"]}
    counts_by_rank: dict[int, int] = {0: 0, 1: 0}
    for chunk in manifest["chunks"]:
        counts_by_rank[int(chunk["worker_rank"])] += int(chunk["record_count"])

    slow_reqs = counts_by_rank[rank_by_id["slow-worker"]]
    fast_reqs = counts_by_rank[rank_by_id["fast-worker"]]
    assert slow_reqs + fast_reqs == 20
    assert slow_reqs >= 2
    assert fast_reqs > slow_reqs
