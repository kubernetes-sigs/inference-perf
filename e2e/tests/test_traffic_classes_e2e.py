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
"""End-to-end verification of load.traffic_classes with --analyze-group-by-labels.

Exercises weighted per-request header and label sampling over real aiohttp transport,
per-request SLO extraction via api.slo_request_latency_header, and label-sliced
analysis via analyze_label_slices (writing label_slices.json with per-tenant goodput).
"""

import asyncio
from dataclasses import dataclass, field
import json
from typing import Dict, List

from aiohttp import web
import pytest

from inference_perf.analysis.label_slices import LABEL_SLICES_FILENAME, analyze_label_slices
from utils.absorber import AbsorberServer
from utils.benchmark import run_benchmark_minimal
from utils.net import get_free_port
from utils.testdata import TEST_E2E_TESTDATA, extract_tarball

MODEL_NAME = "google/gemma-3-270m"


@dataclass
class HeaderRecordingGateway(AbsorberServer):
    """AbsorberServer that records incoming HTTP headers and adds a fixed latency."""

    response_delay_s: float = 0.15
    recorded_headers: List[Dict[str, str]] = field(default_factory=list)

    # Record request headers, sleep for response_delay_s, then delegate to AbsorberServer._respond.
    async def _respond(self, request: web.Request, route: str) -> web.StreamResponse:
        self.recorded_headers.append({k.lower(): v for k, v in request.headers.items()})
        if self.response_delay_s > 0:
            await asyncio.sleep(self.response_delay_s)
        return await super()._respond(request, route)


# Run 12 requests with two 50/50 traffic classes (urgent 0.02s SLO vs bulk 10s SLO) against a 0.15s server,
# then run analyze_label_slices(["tenant"]) and verify per-tenant goodput and header/label correlation.
async def test_traffic_classes_e2e_headers_and_label_slices() -> None:
    model_path = str(extract_tarball(TEST_E2E_TESTDATA / "models" / "google_gemma-3-270m.tar.gz"))
    async with HeaderRecordingGateway(port=get_free_port(), model=MODEL_NAME, response_delay_s=0.15) as gateway:
        result = await run_benchmark_minimal(
            {
                "api": {
                    "type": "completion",
                    "streaming": False,
                    "slo_unit": "s",
                    "slo_request_latency_header": "x-llm-d-request-timeout-seconds",
                    "headers": {
                        "x-static": "base",
                        "x-llm-d-tenant": "default",
                    },
                },
                "data": {"type": "mock"},
                "load": {
                    "type": "concurrent",
                    "stages": [{"num_requests": 12, "concurrency_level": 4}],
                    "num_workers": 2,
                    "base_seed": 12345,
                    "request_timeout": 5.0,
                    "traffic_classes": [
                        {
                            "weight": 0.5,
                            "headers": {
                                "x-llm-d-tenant": "urgent",
                                "x-llm-d-request-timeout-seconds": "0.02",
                            },
                            "labels": {"tenant": "urgent"},
                        },
                        {
                            "weight": 0.5,
                            "headers": {
                                "x-llm-d-tenant": "bulk",
                                "x-llm-d-request-timeout-seconds": "10",
                            },
                            "labels": {"tenant": "bulk"},
                        },
                    ],
                },
                "server": {
                    "type": "vllm",
                    "base_url": gateway.base_url,
                    "model_name": MODEL_NAME,
                    "wait_for": "none",
                },
                "tokenizer": {"pretrained_model_name_or_path": model_path},
                "report": {
                    "request_lifecycle": {
                        "summary": True,
                        "per_stage": False,
                        "per_request": True,
                        "per_request_fields": {
                            "computed_metrics": True,
                        },
                    },
                },
            },
            timeout_sec=60,
        )

    assert result.success, f"run failed (rc={result.return_code}):\n{result.stdout[-4000:]}"
    assert result.reports, "no report was written"
    assert len(gateway.recorded_headers) == 12

    urgent_sent = 0
    bulk_sent = 0
    for hdrs in gateway.recorded_headers:
        assert hdrs.get("x-static") == "base"
        tenant = hdrs.get("x-llm-d-tenant")
        if tenant == "urgent":
            assert hdrs.get("x-llm-d-request-timeout-seconds") == "0.02"
            urgent_sent += 1
        elif tenant == "bulk":
            assert hdrs.get("x-llm-d-request-timeout-seconds") == "10"
            bulk_sent += 1
        else:
            pytest.fail(f"unexpected x-llm-d-tenant header: {tenant!r}")

    assert urgent_sent > 0
    assert bulk_sent > 0
    assert urgent_sent + bulk_sent == 12

    per_request = result.reports["per_request_lifecycle_metrics.json"]
    assert len(per_request) == 12
    for entry in per_request:
        tenant = entry["info"]["labels"]["tenant"]
        slo = entry["computed_metrics"]["request_latency_slo_sec"]
        if tenant == "urgent":
            assert slo == pytest.approx(0.02)
        else:
            assert tenant == "bulk"
            assert slo == pytest.approx(10.0)

    # Verify --analyze-group-by-labels end-to-end on the real report directory.
    analyze_label_slices([str(result.work_dir)], ["tenant"])
    slices_path = result.work_dir / LABEL_SLICES_FILENAME
    assert slices_path.exists()
    slices = json.loads(slices_path.read_text(encoding="utf-8"))
    by_tenant = {entry["labels"]["tenant"]: entry for entry in slices}

    assert set(by_tenant.keys()) == {"urgent", "bulk"}
    assert by_tenant["urgent"]["load_summary"]["count"] == urgent_sent
    assert by_tenant["bulk"]["load_summary"]["count"] == bulk_sent

    urgent_goodput = by_tenant["urgent"]["successes"]["goodput_metrics"]
    bulk_goodput = by_tenant["bulk"]["successes"]["goodput_metrics"]
    assert urgent_goodput["goodput_percentage"] == pytest.approx(0.0)
    assert urgent_goodput["submitted_attainment_percentage"] == pytest.approx(0.0)
    assert bulk_goodput["goodput_percentage"] == pytest.approx(100.0)
    assert bulk_goodput["submitted_attainment_percentage"] == pytest.approx(100.0)


# Random data with 20 output tokens, and two 50/50 classes: "chat" uses that length, "document" sets 40. Each of the 12
# requests in the per-request report was sent with the max_tokens of its label's class.
async def test_traffic_classes_e2e_request_lengths() -> None:
    model_path = str(extract_tarball(TEST_E2E_TESTDATA / "models" / "google_gemma-3-270m.tar.gz"))
    async with AbsorberServer(port=get_free_port(), model=MODEL_NAME) as server:
        result = await run_benchmark_minimal(
            {
                "api": {"type": "completion"},
                "data": {"type": "random", "input_distribution": "200", "output_distribution": "20"},
                "load": {
                    "type": "concurrent",
                    "stages": [{"num_requests": 12, "concurrency_level": 4}],
                    "num_workers": 2,
                    "base_seed": 12345,
                    "traffic_classes": [
                        {"weight": 0.5, "labels": {"mode": "chat"}},
                        {
                            "weight": 0.5,
                            "labels": {"mode": "document"},
                            "data": {"output_distribution": "40"},
                        },
                    ],
                },
                "server": {"type": "vllm", "base_url": server.base_url, "model_name": MODEL_NAME, "wait_for": "none"},
                "tokenizer": {"pretrained_model_name_or_path": model_path},
                "report": {"request_lifecycle": {"per_request": True}},
            },
            timeout_sec=60,
        )

    assert result.success, f"run failed (rc={result.return_code}):\n{result.stdout[-4000:]}"
    assert result.reports, "no report was written"
    per_request = result.reports["per_request_lifecycle_metrics.json"]
    sent = [(entry["info"]["labels"]["mode"], json.loads(entry["request"])["max_tokens"]) for entry in per_request]
    assert len(sent) == 12
    assert set(sent) == {("chat", 20), ("document", 40)}
