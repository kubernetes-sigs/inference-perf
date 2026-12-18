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
"""End-to-end CLI tests for distributed load generation against real llm-d-inference-sim.

Spawns real coordinator and worker CLI subprocesses (`python -m inference_perf.main`)
against `llm-d-inference-sim` to verify:
1. Standalone vs 2-worker distributed parity on a streaming expression-rate chat workload
   and coordinator stdout report block formatting.
2. Kubernetes-style startup ordering where worker subprocesses start before the
   coordinator binds its gRPC control port.
3. Strict fail-the-entire-run behavior when a worker is SIGKILLed mid-stage.
"""

from __future__ import annotations

import asyncio
import json
import os
import signal
import sys
import time
from pathlib import Path

import pytest
import yaml

from utils.llm_d_inference_sim import LLMDInferenceSimRunner
from utils.net import get_free_port
from utils.testdata import TEST_E2E_TESTDATA, extract_tarball

TEST_MODEL_NAME = "google/gemma-3-270m"
TEST_MODEL_TARBALL = TEST_E2E_TESTDATA / "models" / "google_gemma-3-270m.tar.gz"

_SIM_SKIP = pytest.mark.skipif(
    not LLMDInferenceSimRunner.is_available(),
    reason="local environment missing llm-d-inference-sim",
)


# Extracts a JSON report block delimited by stdout markers matching main_cli output.
def _extract_block(text: str, start_marker: str, end_marker: str) -> dict[str, object]:
    lines = text.splitlines()
    start_idx = lines.index(start_marker)
    end_idx = lines.index(end_marker, start_idx + 1)
    parsed = json.loads("\n".join(lines[start_idx + 1 : end_idx]))
    assert isinstance(parsed, dict)
    return {str(k): v for k, v in parsed.items()}


# Writes an inference-perf YAML config targeting llm-d-inference-sim with a local tokenizer.
def _write_sim_config(
    config_path: Path,
    *,
    base_url: str,
    tokenizer_path: str,
    reports_dir: Path,
    rate_expr: str,
    duration: int,
) -> None:
    cfg = {
        "api": {"type": "chat", "streaming": True},
        "data": {
            "type": "shared_prefix",
            "shared_prefix": {
                "num_groups": 2,
                "num_prompts_per_group": 4,
                "system_prompt_len": 32,
                "question_len": 16,
                "output_len": 8,
            },
        },
        "load": {
            "base_seed": 42,
            "num_workers": 1,
            "stage_teardown_grace_seconds": 5.0,
            "stages": [{"rate": rate_expr, "duration": duration}],
        },
        "server": {
            "type": "vllm",
            "model_name": TEST_MODEL_NAME,
            "base_url": base_url,
            "ignore_eos": True,
        },
        "tokenizer": {"pretrained_model_name_or_path": tokenizer_path},
        "storage": {"local_storage": {"path": str(reports_dir)}},
        "report": {"request_lifecycle": {"summary": True, "per_stage": True, "per_request": False}},
    }
    config_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")


# Launches an inference-perf CLI subprocess with combined stdout/stderr capture.
async def _spawn_cli(*args: str) -> asyncio.subprocess.Process:
    return await asyncio.create_subprocess_exec(
        sys.executable,
        "-m",
        "inference_perf.main",
        *args,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
    )


# Waits for a subprocess to exit within timeout and returns (returncode, decoded_output).
async def _finish(proc: asyncio.subprocess.Process, timeout: float = 90.0) -> tuple[int, str]:
    out_bytes, _ = await asyncio.wait_for(proc.communicate(), timeout=timeout)
    rc = proc.returncode if proc.returncode is not None else -1
    return rc, out_bytes.decode("utf-8", errors="replace")


# Runs standalone and 2-worker distributed CLI against real llm-d-inference-sim with an expression rate.
# Expects both runs to finish cleanly with zero failures, matching request counts, and valid stdout + manifest artifacts.
@_SIM_SKIP
async def test_distributed_cli_parity_against_llm_d_inference_sim(tmp_path: Path) -> None:
    tokenizer_path = str(extract_tarball(TEST_MODEL_TARBALL))
    sim_port = get_free_port()
    base_url = f"http://127.0.0.1:{sim_port}"
    rate_expr = "Piecewise((4, t < 2), (10, True))"
    duration = 4

    async with LLMDInferenceSimRunner(
        TEST_MODEL_NAME,
        "--time-to-first-token",
        "10ms",
        "--inter-token-latency",
        "2ms",
        port=sim_port,
    ):
        # 1. Standalone baseline via real CLI.
        solo_reports = tmp_path / "solo_reports"
        solo_cfg = tmp_path / "solo.yml"
        _write_sim_config(
            solo_cfg,
            base_url=base_url,
            tokenizer_path=tokenizer_path,
            reports_dir=solo_reports,
            rate_expr=rate_expr,
            duration=duration,
        )
        solo_proc = await _spawn_cli("--config_file", str(solo_cfg))
        solo_rc, solo_out = await _finish(solo_proc)
        assert solo_rc == 0, f"standalone CLI failed:\n{solo_out[-3000:]}"
        solo_summary = _extract_block(solo_out, "=== START_SUMMARY ===", "=== END_SUMMARY ===")

        # 2. 2-worker distributed run via real CLI.
        dist_reports = tmp_path / "dist_reports"
        dist_cfg = tmp_path / "dist.yml"
        _write_sim_config(
            dist_cfg,
            base_url=base_url,
            tokenizer_path=tokenizer_path,
            reports_dir=dist_reports,
            rate_expr=rate_expr,
            duration=duration,
        )
        coord_port = get_free_port()
        coord_proc = await _spawn_cli(
            "--config_file",
            str(dist_cfg),
            "--distributed.role",
            "coordinator",
            "--distributed.coordinator_address",
            f"127.0.0.1:{coord_port}",
            "--distributed.num_workers",
            "2",
            "--distributed.start_lead_time_sec",
            "0.5",
        )
        worker_procs = [
            await _spawn_cli(
                "--config_file",
                str(dist_cfg),
                "--distributed.role",
                "worker",
                "--distributed.coordinator_address",
                f"127.0.0.1:{coord_port}",
                "--distributed.worker_id",
                f"sim-e2e-worker-{idx}",
            )
            for idx in range(2)
        ]

        coord_rc, coord_out = await _finish(coord_proc)
        worker_results = [await _finish(p) for p in worker_procs]
        assert coord_rc == 0, f"coordinator failed:\n{coord_out[-3000:]}"
        for idx, (w_rc, w_out) in enumerate(worker_results):
            assert w_rc == 0, f"worker {idx} failed (rc={w_rc}):\n{w_out[-2000:]}"

        dist_summary = _extract_block(coord_out, "=== START_SUMMARY ===", "=== END_SUMMARY ===")
        dist_stage0 = _extract_block(coord_out, "=== START_STAGE_0 ===", "=== END_STAGE_0 ===")

        solo_succ = solo_summary["successes"]
        dist_succ = dist_summary["successes"]
        dist_fail = dist_summary["failures"]
        assert isinstance(solo_succ, dict) and isinstance(dist_succ, dict) and isinstance(dist_fail, dict)
        assert dist_fail["count"] == 0
        assert dist_succ["count"] == solo_succ["count"]
        assert dist_succ["count"] == 28
        assert isinstance(dist_stage0["successes"], dict)
        assert dist_stage0["successes"]["count"] == 28

        # Confirm run_manifest.json was written as COMPLETED with recorded gzip chunks.
        manifests = list(dist_reports.glob("distributed-*/run_manifest.json"))
        assert len(manifests) == 1
        manifest = json.loads(manifests[0].read_text(encoding="utf-8"))
        assert manifest["status"] == "COMPLETED"
        assert manifest["num_workers"] == 2
        assert manifest["max_clock_skew_ms"] < 50.0
        assert len(manifest["chunks"]) >= 2


# Launches 2 worker CLI processes 1s BEFORE launching the coordinator CLI against real llm-d-inference-sim.
# Expects workers to retry UNAVAILABLE cleanly, register once coordinator binds, and finish with exit code 0.
@_SIM_SKIP
async def test_distributed_cli_workers_started_before_coordinator_recover_and_complete(tmp_path: Path) -> None:
    tokenizer_path = str(extract_tarball(TEST_MODEL_TARBALL))
    sim_port = get_free_port()
    coord_port = get_free_port()
    reports_dir = tmp_path / "race_reports"
    cfg_path = tmp_path / "race.yml"
    _write_sim_config(
        cfg_path,
        base_url=f"http://127.0.0.1:{sim_port}",
        tokenizer_path=tokenizer_path,
        reports_dir=reports_dir,
        rate_expr="6",
        duration=2,
    )

    async with LLMDInferenceSimRunner(
        TEST_MODEL_NAME,
        "--time-to-first-token",
        "10ms",
        "--inter-token-latency",
        "2ms",
        port=sim_port,
    ):
        worker_procs = [
            await _spawn_cli(
                "--config_file",
                str(cfg_path),
                "--distributed.role",
                "worker",
                "--distributed.coordinator_address",
                f"127.0.0.1:{coord_port}",
                "--distributed.worker_id",
                f"early-worker-{idx}",
                "--distributed.startup_timeout_sec",
                "30",
            )
            for idx in range(2)
        ]
        # Give workers time to hit initial UNAVAILABLE and enter backoff retry before coordinator starts.
        await asyncio.sleep(1.0)
        for idx, proc in enumerate(worker_procs):
            assert proc.returncode is None, f"worker {idx} exited prematurely before coordinator started"

        coord_proc = await _spawn_cli(
            "--config_file",
            str(cfg_path),
            "--distributed.role",
            "coordinator",
            "--distributed.coordinator_address",
            f"127.0.0.1:{coord_port}",
            "--distributed.num_workers",
            "2",
            "--distributed.start_lead_time_sec",
            "0.4",
            "--distributed.startup_timeout_sec",
            "30",
        )
        coord_rc, coord_out = await _finish(coord_proc)
        worker_results = [await _finish(p) for p in worker_procs]
        assert coord_rc == 0, f"coordinator failed:\n{coord_out[-3000:]}"
        for idx, (w_rc, w_out) in enumerate(worker_results):
            assert w_rc == 0, f"worker {idx} failed (rc={w_rc}):\n{w_out[-2000:]}"

        summary = _extract_block(coord_out, "=== START_SUMMARY ===", "=== END_SUMMARY ===")
        assert isinstance(summary["successes"], dict) and summary["successes"]["count"] == 12
        assert isinstance(summary["failures"], dict) and summary["failures"]["count"] == 0


# Kills 1 of 2 worker CLI processes with SIGKILL mid-stage against real llm-d-inference-sim.
# Expects coordinator and surviving worker to exit non-zero, manifest status FAILED, and no passing summary report.
@_SIM_SKIP
async def test_distributed_cli_worker_sigkill_fails_run_cleanly(tmp_path: Path) -> None:
    tokenizer_path = str(extract_tarball(TEST_MODEL_TARBALL))
    sim_port = get_free_port()
    coord_port = get_free_port()
    reports_dir = tmp_path / "kill_reports"
    cfg_path = tmp_path / "kill.yml"
    _write_sim_config(
        cfg_path,
        base_url=f"http://127.0.0.1:{sim_port}",
        tokenizer_path=tokenizer_path,
        reports_dir=reports_dir,
        rate_expr="8",
        duration=15,
    )

    async with LLMDInferenceSimRunner(
        TEST_MODEL_NAME,
        "--time-to-first-token",
        "10ms",
        "--inter-token-latency",
        "2ms",
        port=sim_port,
    ):
        coord_proc = await _spawn_cli(
            "--config_file",
            str(cfg_path),
            "--distributed.role",
            "coordinator",
            "--distributed.coordinator_address",
            f"127.0.0.1:{coord_port}",
            "--distributed.num_workers",
            "2",
            "--distributed.start_lead_time_sec",
            "0.4",
            "--distributed.heartbeat_interval_sec",
            "0.3",
            "--distributed.lease_ttl_sec",
            "1.5",
            "--distributed.artifact_chunk_requests",
            "4",
        )
        worker_procs = [
            await _spawn_cli(
                "--config_file",
                str(cfg_path),
                "--distributed.role",
                "worker",
                "--distributed.coordinator_address",
                f"127.0.0.1:{coord_port}",
                "--distributed.worker_id",
                f"kill-worker-{idx}",
            )
            for idx in range(2)
        ]

        # Wait until at least one forensic chunk has landed on disk (proving load is active), then SIGKILL worker 1.
        deadline = time.monotonic() + 20.0
        while time.monotonic() < deadline:
            if list(reports_dir.glob("distributed-*/chunks/worker_*/*.jsonl.gz")):
                break
            await asyncio.sleep(0.1)
        assert list(reports_dir.glob("distributed-*/chunks/worker_*/*.jsonl.gz")), "No chunks written before SIGKILL"

        assert worker_procs[1].pid is not None
        os.kill(worker_procs[1].pid, signal.SIGKILL)

        coord_rc, coord_out = await _finish(coord_proc, timeout=30.0)
        w0_rc, _ = await _finish(worker_procs[0], timeout=30.0)
        await _finish(worker_procs[1], timeout=10.0)

        assert coord_rc != 0
        assert w0_rc != 0
        assert "=== START_SUMMARY ===" not in coord_out
        assert not (reports_dir / "summary_lifecycle_metrics.json").exists()
        manifests = list(reports_dir.glob("distributed-*/run_manifest.json"))
        assert len(manifests) == 1
        manifest = json.loads(manifests[0].read_text(encoding="utf-8"))
        assert manifest["status"] == "FAILED"
        assert manifest["failure_reason"]
