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
"""Compare benchmark reports with a real Ollama server's /api/generate and /api/chat streams (#1000)."""

import json
import os

import pytest

from utils.accuracy import assert_successful_run, chunk_times, request_body, response_metrics, server_completion_tokens
from utils.benchmark import run_benchmark_minimal


# 2 streamed requests of 8 input and at most 16 output tokens on each route -> the request carries num_predict 16;
# the report's eval_count, chunk text and chunk times match the server's own NDJSON lines.
@pytest.mark.parametrize("api_type, route", [("ollama_generate", "/api/generate"), ("ollama_chat", "/api/chat")])
async def test_ollama_live(api_type: str, route: str) -> None:
    base_url = os.environ.get("E2E_OLLAMA_BASE_URL")
    if base_url is None:
        pytest.skip("E2E_OLLAMA_BASE_URL is not set; no live Ollama server was requested")
    model = os.environ["E2E_OLLAMA_MODEL"]
    tokenizer = os.environ["E2E_OLLAMA_TOKENIZER"]
    budget = 16

    result = await run_benchmark_minimal(
        {
            "data": {
                "type": "synthetic",
                "input_distribution": {"type": "fixed", "min": 8, "max": 8, "mean": 8, "total_count": 8},
                "output_distribution": {"type": "fixed", "min": budget, "max": budget, "mean": budget, "total_count": 8},
            },
            "load": {"type": "constant", "stages": [{"rate": 1, "duration": 2}], "num_workers": 0, "base_seed": 42},
            "api": {"type": api_type, "streaming": True},
            "server": {"type": "ollama", "model_name": model, "base_url": base_url},
            "tokenizer": {"pretrained_model_name_or_path": tokenizer},
            "report": {"request_lifecycle": {"per_request": True}},
        },
        timeout_sec=300,
    )
    assert result.success, result.stdout
    for entry in assert_successful_run(result, expected_requests=2):
        sent = request_body(entry)
        assert sent["stream"] is True
        assert sent["options"] == {"num_predict": budget}

        # Read the raw NDJSON body independently of inference-perf's stream parser.
        lines = [json.loads(line) for line in entry["response"].splitlines() if line.strip()]
        assert lines and lines[-1]["done"] is True, "missing Ollama done line"
        assert server_completion_tokens(entry) == lines[-1]["eval_count"]
        assert 0 < lines[-1]["eval_count"] <= budget

        key = "response" if route == "/api/generate" else "message"
        texts = [line[key] if key == "response" else line[key]["content"] for line in lines]
        chunks = response_metrics(entry)["response_chunks"]
        assert len(chunk_times(entry)) == len(chunks) == sum(1 for text in texts if text)
        parsed = [json.loads(chunk) for chunk in chunks]
        streamed = [chunk[key] if key == "response" else chunk[key]["content"] for chunk in parsed]
        assert "".join(streamed) == "".join(texts)
