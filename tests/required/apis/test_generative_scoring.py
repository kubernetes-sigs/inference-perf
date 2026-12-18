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
"""Unit tests for vLLM's /generative_scoring route: the request body, the response parse and latency-only reporting."""

from typing import Mapping
from unittest.mock import AsyncMock, MagicMock

import pytest

from inference_perf.apis import GenerativeScoringAPIData, RequestLifecycleMetric, UnaryResponseMetrics
from inference_perf.apis.response_errors import InBandError
from inference_perf.config import APIConfig, APIType, GenerativeScoringConfig
from inference_perf.reportgen.base import compute_request_latency_metrics

OPTIONS = GenerativeScoringConfig(item_count=3, label_token_ids=[9454, 2753])
CONFIG = APIConfig(type=APIType.GenerativeScoring, generative_scoring=OPTIONS)
ITEMS = ["Paris is in France.", "Paris is in Texas.", "Paris is a name."]

# vLLM's /generative_scoring body for ITEMS, as GenerativeScoringResponse serializes it
# (vllm/entrypoints/generate/generative_scoring/serving.py at vllm-project/vllm acc96673): one
# {index, object: "score", score} per item, and usage with one completion token per item, the decode
# step whose next-token probabilities give the scores.
SCORING_BODY = {
    "id": "generative-scoring-5b9e1c2d7f",
    "object": "list",
    "created": 1765200000,
    "model": "Qwen/Qwen3-0.6B",
    "data": [
        {"index": 0, "object": "score", "score": 0.91},
        {"index": 1, "object": "score", "score": 0.07},
        {"index": 2, "object": "score", "score": 0.32},
    ],
    "usage": {"prompt_tokens": 33, "total_tokens": 36, "completion_tokens": 3, "completion_tokens_details": None},
}


# A unary response whose JSON body is `body`.
def _unary(body: Mapping[str, object]) -> MagicMock:
    response = MagicMock()
    response.json = AsyncMock(return_value=body)
    return response


# Counts whitespace-separated words, plus one for the BOS when special tokens are added (the default).
def _tokenizer() -> MagicMock:
    tokenizer = MagicMock()
    tokenizer.count_tokens = lambda text, add_special_tokens=True: len(text.split()) + int(add_special_tokens)
    return tokenizer


# The type is generative_scoring and the route is vLLM's /generative_scoring.
def test_api_type_and_route() -> None:
    data = GenerativeScoringAPIData.from_query_and_items("Where is Paris?", ITEMS, OPTIONS)

    assert data.get_api_type() == APIType.GenerativeScoring
    assert data.get_route() == "/generative_scoring"


# The client's 16 max tokens, ignore_eos and streaming -> only model, query, items and the label token ids:
# the server runs one decode step per item whatever they are.
async def test_request_body() -> None:
    data = GenerativeScoringAPIData.from_query_and_items("Where is Paris?", ITEMS, OPTIONS)

    body = await data.to_request_body("my-model", 16, ignore_eos=True, streaming=True)

    assert body == {"model": "my-model", "query": "Where is Paris?", "items": ITEMS, "label_token_ids": [9454, 2753]}


# No items -> rejected before a request is built.
def test_a_request_needs_an_item() -> None:
    with pytest.raises(ValueError, match="at least one item"):
        GenerativeScoringAPIData.from_query_and_items("q", [], OPTIONS)


# No options (a config built without validation) -> rejected: the route needs the label token ids.
def test_a_request_needs_the_options() -> None:
    with pytest.raises(ValueError, match="label_token_ids is required"):
        GenerativeScoringAPIData.from_query_and_items("q", ITEMS, None)


# The body above -> 33 prompt tokens from usage, usage kept as sent, no client-side output tokens.
async def test_response() -> None:
    data = GenerativeScoringAPIData.from_query_and_items("Where is Paris?", ITEMS, OPTIONS)

    info = await data.process_response(_unary(SCORING_BODY), CONFIG, _tokenizer())

    assert isinstance(info.response_metrics, UnaryResponseMetrics)
    assert info.input_tokens == 33
    assert info.response_metrics.output_tokens == 0
    assert info.response_metrics.server_usage == SCORING_BODY["usage"]


# No usage -> prompt tokens counted client-side as vLLM builds them: the query "a b" with special tokens
# (3) once per item, plus each item without (1 and 2 words): 3 + 1 + 3 + 2 = 9.
async def test_response_without_usage_counts_the_prompts_client_side() -> None:
    data = GenerativeScoringAPIData.from_query_and_items("a b", ["x", "y z"], OPTIONS)
    body = {key: value for key, value in SCORING_BODY.items() if key != "usage"}

    info = await data.process_response(_unary(body), CONFIG, _tokenizer())

    assert info.input_tokens == 9
    assert isinstance(info.response_metrics, UnaryResponseMetrics)
    assert info.response_metrics.server_usage is None


# A 200 whose body is vLLM's error object (a label token id outside the vocabulary) -> InBandError.
async def test_error_payload_is_an_error() -> None:
    body = {"error": {"message": "label_token_id 999999 is out of vocabulary range", "type": "BadRequestError", "code": 400}}
    data = GenerativeScoringAPIData.from_query_and_items("q", ITEMS, OPTIONS)

    with pytest.raises(InBandError):
        await data.process_response(_unary(body), CONFIG, _tokenizer())


# A scoring request that took 0.25 s -> request latency 0.25 s; TTFT, TPOT, ITL and NTPOT unset.
async def test_reports_request_latency_only() -> None:
    data = GenerativeScoringAPIData.from_query_and_items("Where is Paris?", ITEMS, OPTIONS)
    info = await data.process_response(_unary(SCORING_BODY), CONFIG, _tokenizer())
    metric = RequestLifecycleMetric(
        request_data="{}", info=info, error=None, start_time=5.0, end_time=5.25, scheduled_time=5.0
    )

    latency = compute_request_latency_metrics(metric)

    assert latency["request_latency"] == pytest.approx(0.25)
    for key in ("time_to_first_token", "time_per_output_token", "inter_token_latency", "normalized_time_per_output_token"):
        assert latency[key] is None


# A request sent for LoRA adapter "a" -> the result names adapter "a".
async def test_lora_adapter_is_recorded() -> None:
    data = GenerativeScoringAPIData.from_query_and_items("q", ITEMS, OPTIONS)

    info = await data.process_response(_unary(SCORING_BODY), CONFIG, _tokenizer(), lora_adapter="a")

    assert info.lora_adapter == "a"
