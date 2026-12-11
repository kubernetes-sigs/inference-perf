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
"""Multi-process peak-RPS linear-scaling benchmark for distributed loadgen under strict accuracy gates.

Spawns 1, 2, and 4 real worker OS processes (each with its own GIL and uvloop)
against an asynchronous streaming SSE server and checks that aggregate offered
RPS scales linearly with worker count while meeting schedule_delay and
achieved_rate accuracy bounds.
"""

from __future__ import annotations

import json
import socket
import subprocess
import sys
import tarfile
import time
from pathlib import Path

from inference_perf.config import (
    APIConfig,
    APIType,
    Config,
    CustomTokenizerConfig,
    DataConfig,
    DataGenType,
    DistributedConfig,
    DistributedRole,
    LoadConfig,
    ModelServerClientConfig,
    ModelServerType,
    StandardLoadStage,
    StorageConfig,
    StorageConfigBase,
    WaitFor,
)
from inference_perf.distributed.coordinator import DistributedCoordinator

_REPO_ROOT = Path(__file__).resolve().parents[2]
_TEST_TOKENIZER_TAR = _REPO_ROOT / "e2e" / "testdata" / "models" / "google_gemma-3-270m.tar.gz"


# Extracts the bundled offline test tokenizer tarball so scaling runs never hit HuggingFace over the network.
def _extract_test_tokenizer(tmp_path: Path) -> str:
    dest = tmp_path / "tokenizer"
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(_TEST_TOKENIZER_TAR, "r:gz") as tar:
        tar.extractall(dest, filter="data")
    return str(dest)


# Allocates an unused localhost TCP port.
def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


# Starts a minimal high-throughput streaming SSE OpenAI completions server in a separate process so
# the server does not share the coordinator's event loop or GIL during scaling measurements.
def _spawn_fast_sse_server(port: int, output_chunks: int = 8) -> subprocess.Popen[str]:
    script = f"""
import asyncio, json, time
from aiohttp import web

CHUNKS = [
    ("data: " + json.dumps({{
        "id": "fast-0", "object": "text_completion", "created": 0, "model": "fast-model",
        "choices": [{{"index": 0, "text": f" tok{{i}}", "finish_reason": "length" if i == {output_chunks - 1} else None}}]
    }}) + "\\n\\n").encode()
    for i in range({output_chunks})
]
USAGE = ("data: " + json.dumps({{
    "id": "fast-0", "object": "text_completion", "created": 0, "model": "fast-model",
    "choices": [], "usage": {{"prompt_tokens": 16, "completion_tokens": {output_chunks}, "total_tokens": {16 + output_chunks}}}
}}) + "\\n\\n").encode()
DONE = b"data: [DONE]\\n\\n"
PAYLOAD = b"".join(CHUNKS) + USAGE + DONE

async def health(_req):
    return web.Response(text="ok")

async def models(_req):
    return web.json_response({{"object": "list", "data": [{{"id": "fast-model", "object": "model", "root": "fast-model"}}]}})

async def completions(req):
    await req.read()
    resp = web.StreamResponse(status=200, headers={{"Content-Type": "text/event-stream"}})
    await resp.prepare(req)
    await resp.write(PAYLOAD)
    await resp.write_eof()
    return resp

async def main():
    app = web.Application()
    app.router.add_get("/health", health)
    app.router.add_get("/v1/models", models)
    app.router.add_post("/v1/completions", completions)
    runner = web.AppRunner(app, access_log=None)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", {port}, backlog=4096)
    await site.start()
    print("READY", flush=True)
    await asyncio.Future()

asyncio.run(main())
"""
    proc = subprocess.Popen(
        [sys.executable, "-c", script],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    assert proc.stdout is not None
    line = proc.stdout.readline().strip()
    if line != "READY":
        err = proc.stderr.read() if proc.stderr else ""
        proc.kill()
        raise RuntimeError(f"Fast SSE server failed to start: {line!r} stderr={err}")
    return proc


# Runs a distributed benchmark at target_rps across num_workers real OS worker processes and returns
# (achieved_rate, p99_schedule_delay_sec, completed_count, dropped_count).
async def _measure_distributed_rps(
    base_url: str,
    tokenizer_dir: str,
    num_workers: int,
    target_rps: int,
    duration_sec: int,
    tmp_path: Path,
) -> tuple[float, float, int, int]:
    out_dir = tmp_path / f"rps_w{num_workers}_r{target_rps}"
    artifact_dir = tmp_path / f"art_w{num_workers}_r{target_rps}"
    cfg = Config(
        api=APIConfig(type=APIType.Completion, streaming=True),
        data=DataConfig(type=DataGenType.Mock),
        load=LoadConfig(
            base_seed=1001,
            worker_max_concurrency=500,
            worker_max_tcp_connections=1000,
            stages=[StandardLoadStage(rate=str(target_rps), duration=duration_sec)],
        ),
        tokenizer=CustomTokenizerConfig(pretrained_model_name_or_path=tokenizer_dir),
        server=ModelServerClientConfig(
            type=ModelServerType.VLLM,
            model_name="fast-model",
            base_url=base_url,
            wait_for=WaitFor.READY,
        ),
        storage=StorageConfig(local_storage=StorageConfigBase(path=str(out_dir))),
        distributed=DistributedConfig(
            role=DistributedRole.COORDINATOR,
            coordinator_address="127.0.0.1:0",
            num_workers=num_workers,
            start_lead_time_sec=0.5,
            heartbeat_interval_sec=0.5,
            lease_ttl_sec=10.0,
            artifact_chunk_requests=5000,
        ),
    )
    coord = DistributedCoordinator(cfg, artifact_dir=artifact_dir)
    coord_port = await coord.start()
    addr = f"127.0.0.1:{coord_port}"

    procs = [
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
                f"bench-worker-{idx}",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for idx in range(num_workers)
    ]
    try:
        result = await coord.wait_and_run()
        for p in procs:
            p.wait(timeout=15.0)
            assert p.returncode == 0, f"Worker exited with {p.returncode}: {p.stderr.read() if p.stderr else ''}"
    finally:
        for p in procs:
            if p.poll() is None:
                p.kill()
                p.wait(timeout=5.0)

    stage0 = next(r.contents for r in result.reports if r.name == "stage_0_lifecycle_metrics")
    assert isinstance(stage0, dict)
    load_summary = stage0["load_summary"]
    assert isinstance(load_summary, dict)
    achieved_rate = float(load_summary["achieved_rate"])
    sched_delay = load_summary["schedule_delay"]
    assert isinstance(sched_delay, dict)
    p99_delay = float(sched_delay["p99"])
    completed = int(load_summary["count"])
    dropped = int(result.stage_runtime_info[0].dropped_requests or 0)
    manifest = json.loads(result.manifest_path.read_text(encoding="utf-8"))
    assert manifest["status"] == "COMPLETED"
    return achieved_rate, p99_delay, completed, dropped


# Measures 1, 2, and 4 real worker processes scaling from 250 -> 500 -> 1000 streaming SSE RPS
# with strict accuracy gates (achieved_rate within 5% of target, p99 schedule_delay < 100ms, 0 dropped).
async def test_distributed_linear_rps_scaling_with_accuracy_gates(tmp_path: Path) -> None:
    tokenizer_dir = _extract_test_tokenizer(tmp_path)
    port = _free_port()
    srv = _spawn_fast_sse_server(port, output_chunks=8)
    try:
        base_url = f"http://127.0.0.1:{port}"
        per_worker_rps = 250
        duration = 3
        results: dict[int, tuple[float, float, int, int]] = {}
        for workers in (1, 2, 4):
            target = per_worker_rps * workers
            t0 = time.monotonic()
            achieved, p99_delay, count, dropped = await _measure_distributed_rps(
                base_url, tokenizer_dir, workers, target, duration, tmp_path
            )
            elapsed = time.monotonic() - t0
            results[workers] = (achieved, p99_delay, count, dropped)
            print(
                f"[scaling] workers={workers} target={target} RPS -> achieved={achieved:.1f} RPS, "
                f"p99_schedule_delay={p99_delay * 1000:.2f}ms, count={count}, dropped={dropped}, wall={elapsed:.2f}s"
            )
            assert dropped == 0
            assert count == target * duration
            assert abs(achieved - target) / target <= 0.05
            assert p99_delay < 0.1

        # 4 workers achieve ~4x the single-worker throughput.
        scaling_ratio = results[4][0] / results[1][0]
        assert scaling_ratio >= 3.7
    finally:
        srv.terminate()
        srv.wait(timeout=5.0)
