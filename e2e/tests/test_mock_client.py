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
from pathlib import Path

import pytest

from utils.benchmark import run_benchmark_minimal

# Absolute, because run_benchmark_minimal starts the run from a temp directory.
_OTEL_TRACES = Path(__file__).resolve().parents[2] / "examples" / "otel" / "test_traces" / "simple"


@pytest.mark.asyncio
async def test_simple_mock_client_benchmark():
    result = await run_benchmark_minimal("e2e/configs/e2e_simple_mock_client.yaml", timeout_sec=None)
    assert result.success, "Benchmark failed"
    assert result.reports, "No reports generated from benchmark"
    assert result.reports["per_request_lifecycle_metrics.json"], "Missing requests report"
    assert result.reports["stage_0_lifecycle_metrics.json"], "Missing stage report"
    assert result.reports["summary_lifecycle_metrics.json"], "Missing summary report"

    requests_report = result.reports["per_request_lifecycle_metrics.json"]
    stage_report = result.reports["stage_0_lifecycle_metrics.json"]
    summary_report = result.reports["summary_lifecycle_metrics.json"]

    assert len(requests_report) == 10, "the number of requests should be 10"
    assert stage_report["load_summary"]["achieved_rate"] > 1 or stage_report["load_summary"]["achieved_rate"] == pytest.approx(
        1, abs=0.2
    ), "the achieved rate should be close to 1.0"
    assert summary_report["successes"]["count"] == 10


# OTel replay of the two sample chains (6 requests) against the mock server, with one span
# attribute the traces carry and one they lack mapped to labels. Every per-request entry
# records provider=openai and the missing attribute's fallback, tier=default.
@pytest.mark.asyncio
async def test_otel_replay_records_request_labels() -> None:
    config = {
        "data": {
            "type": "otel_trace_replay",
            "otel_trace_replay": {
                "trace_files": [
                    str(_OTEL_TRACES / "simple_chain.json"),
                    str(_OTEL_TRACES / "simple_chain_alt.json"),
                ],
                "use_static_model": True,
                "static_model_name": "mock_model",
                "attribute_to_label_map": {"gen_ai.provider.name": "provider", "no.such.attribute": "tier"},
            },
        },
        "load": {
            "type": "trace_session_replay",
            "stages": [{"concurrent_sessions": 2}],
            "num_workers": 2,
            "worker_max_concurrency": 4,
        },
        "api": {"type": "chat"},
        "server": {"type": "mock", "base_url": "http://0.0.0.0:8000"},
        "tokenizer": {"pretrained_model_name_or_path": "gpt2"},
        "report": {"request_lifecycle": {"summary": True, "per_stage": True, "per_request": True}},
    }

    result = await run_benchmark_minimal(config, timeout_sec=180)

    assert result.success, f"Benchmark failed (rc={result.return_code}, timed_out={result.timed_out}).\n{result.stdout}"
    entries = result.reports["per_request_lifecycle_metrics.json"]
    assert len(entries) == 6
    for entry in entries:
        assert entry["info"]["labels"] == {"provider": "openai", "tier": "default"}
