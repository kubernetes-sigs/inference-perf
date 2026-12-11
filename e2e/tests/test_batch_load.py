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
"""`load.type: batch` from the command line to the Batch API and back (#1069).

The unit tests replace the batch job or run it on its own. This runs `inference-perf --config_file` the way a
user does, against an in-process stand-in for /v1/files and /v1/batches, so main.py's wiring, the stage loop
and a run that ends with no request metrics are covered together.
"""

import json
import re

import pytest

from utils.benchmark import run_benchmark_minimal
from utils.fake_batch_gateway import EXPIRING_WINDOW, FakeBatchGateway
from utils.testdata import TEST_E2E_TESTDATA, extract_tarball


# What a stage's or the run's batch report counts, without the times, which differ from run to run.
def _counts(report: dict[str, object]) -> dict[str, object]:
    return {key: report[key] for key in ("batches_by_status", "completion_windows", "lines", "tokens", "line_failures")}


# Stage 0 runs batches of 3 lines (30m window) and 2. Stage 1 runs one of 2, and one of 3 that expires after its first
# line. The gateway refuses custom_ids ending in "-1" and answers the other lines. The run exits 0, logs each batch and
# writes the batch reports but no request ones; its lines are completion requests, and stage 1 starts the data over.
@pytest.mark.asyncio
async def test_batch_load_runs_each_stage_through_the_batch_api() -> None:
    tokenizer = extract_tarball(TEST_E2E_TESTDATA / "models" / "google_gemma-3-270m.tar.gz")
    async with FakeBatchGateway() as gateway:
        result = await run_benchmark_minimal(
            {
                "api": {"type": "completion"},
                "data": {"type": "mock"},
                "load": {
                    "type": "batch",
                    "interval": 0,
                    "stages": [
                        {
                            "batches": [{"batch_size": 3, "completion_window": "30m"}, {"batch_size": 2}],
                            "poll_interval_sec": 0.1,
                        },
                        {
                            "batches": [{"batch_size": 2}, {"batch_size": 3, "completion_window": EXPIRING_WINDOW}],
                            "poll_interval_sec": 0.1,
                        },
                    ],
                },
                "server": {"type": "vllm", "base_url": gateway.base_url, "model_name": "m"},
                "tokenizer": {"pretrained_model_name_or_path": str(tokenizer)},
            },
            timeout_sec=300,
        )

    assert result.success, result.stdout
    for stage, job, status, outcome in [
        (0, 0, "completed", "2 of 3"),
        (0, 1, "completed", "1 of 2"),
        (1, 0, "completed", "1 of 2"),
        (1, 1, "expired", "1 of 3"),
    ]:
        assert re.search(
            rf"Stage {stage} batch {job} \(batch-\d\) is {status} after .*: {outcome} lines succeeded", result.stdout
        )
    # A batch report is not the request report a reader of these blocks expects.
    assert "=== START_STAGE_" not in result.stdout
    assert result.reports is not None and sorted(result.reports) == [
        "config.yaml",
        "per_batch_lifecycle_metrics.json",
        "stage_0_batch_lifecycle_metrics.json",
        "stage_1_batch_lifecycle_metrics.json",
        "summary_batch_lifecycle_metrics.json",
        "validation.json",
    ]

    refused, late = [{"message": "refused"}], [{"message": "too late"}]
    stage_0 = result.reports["stage_0_batch_lifecycle_metrics.json"]
    assert stage_0["stage_metadata"]["status"] == "COMPLETED"
    assert _counts(stage_0) == {
        "batches_by_status": {"completed": 2},
        "completion_windows": {"met": 2, "missed": 0, "unknown": 0},
        "lines": {"total": 5, "succeeded": 3, "failed": 2, "unanswered": 0},
        "tokens": {"input": 12, "output": 3, "lines_without_usage": 0},
        "line_failures": {"400 - other": {"count": 2, "messages": refused}},
    }
    stage_1 = result.reports["stage_1_batch_lifecycle_metrics.json"]
    assert stage_1["stage_metadata"]["status"] == "FAILED"
    assert _counts(stage_1) == {
        "batches_by_status": {"completed": 1, "expired": 1},
        "completion_windows": {"met": 1, "missed": 1, "unknown": 0},
        "lines": {"total": 5, "succeeded": 2, "failed": 3, "unanswered": 0},
        "tokens": {"input": 8, "output": 2, "lines_without_usage": 0},
        "line_failures": {"batch_expired": {"count": 2, "messages": late}, "400 - other": {"count": 1, "messages": refused}},
    }
    assert _counts(result.reports["summary_batch_lifecycle_metrics.json"]) == {
        "batches_by_status": {"completed": 3, "expired": 1},
        "completion_windows": {"met": 3, "missed": 1, "unknown": 0},
        "lines": {"total": 10, "succeeded": 5, "failed": 5, "unanswered": 0},
        "tokens": {"input": 20, "output": 5, "lines_without_usage": 0},
        "line_failures": {"400 - other": {"count": 3, "messages": refused}, "batch_expired": {"count": 2, "messages": late}},
    }
    for report in (stage_0, stage_1):
        assert report["benchmark_time_seconds"] == report["stage_metadata"]["actual_duration"] > 0
        assert report["makespan_sec"]["min"] >= 0 and report["end_to_end_sec"]["min"] > 0

    entries = result.reports["per_batch_lifecycle_metrics.json"]
    assert [(entry["stage_id"], entry["batch_index"], entry["status"]) for entry in entries] == [
        (0, 0, "completed"),
        (0, 1, "completed"),
        (1, 0, "completed"),
        (1, 1, "expired"),
    ]
    times = [(entry["makespan_sec"], entry["finalize_sec"], entry["end_to_end_sec"]) for entry in entries]
    assert all(makespan >= 0 and finalize >= 0 and end_to_end > 0 for makespan, finalize, end_to_end in times[:3])
    assert times[3] == (None, None, None)

    lines = [json.loads(line) for upload in gateway.uploads for line in upload.splitlines()]
    assert sorted(line["custom_id"] for line in lines) == [
        "s0-b0-0",
        "s0-b0-1",
        "s0-b0-2",
        "s0-b1-0",
        "s0-b1-1",
        "s1-b0-0",
        "s1-b0-1",
        "s1-b1-0",
        "s1-b1-1",
        "s1-b1-2",
    ]
    assert {(line["url"], line["body"]["model"], line["body"]["stream"]) for line in lines} == {
        ("/v1/completions", "m", False)
    }
    prompts = sorted(line["body"]["prompt"] for line in lines if line["custom_id"].startswith("s1-b0-"))
    assert prompts == ["1 2 3 1", "1 2 3 2"]
