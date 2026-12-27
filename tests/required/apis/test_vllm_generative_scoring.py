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

from inference_perf.apis import VLLMGenerativeScoringAPIData, RequestLifecycleMetric, UnaryResponseMetrics
from inference_perf.apis.response_errors import EmptyResponseError, InBandError
from inference_perf.config import APIConfig, APIType, VLLMGenerativeScoringConfig
from inference_perf.reportgen.base import compute_request_latency_metrics

OPTIONS = VLLMGenerativeScoringConfig(item_count=3, label_token_ids=[9454, 2753])
CONFIG = APIConfig(type=APIType.VLLMGenerativeScoring, vllm_generative_scoring=OPTIONS)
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
def _unary(body: object) -> MagicMock:
    response = MagicMock()
    response.json = AsyncMock(return_value=body)
    return response


# Counts whitespace-separated words, plus one for the BOS when special tokens are added (the default).
def _tokenizer() -> MagicMock:
    tokenizer = MagicMock()
    tokenizer.count_tokens = lambda text, add_special_tokens=True: len(text.split()) + int(add_special_tokens)
    return tokenizer


# The type is vllm_generative_scoring and the route is vLLM's /generative_scoring.
def test_api_type_and_route() -> None:
    data = VLLMGenerativeScoringAPIData.from_query_and_items("Where is Paris?", ITEMS, OPTIONS)

    assert data.get_api_type() == APIType.VLLMGenerativeScoring
    assert data.get_route() == "/generative_scoring"


# The client's 16 max tokens, ignore_eos and streaming -> only model, query, items and the label token ids:
# the server runs one decode step per item whatever they are.
async def test_request_body() -> None:
    data = VLLMGenerativeScoringAPIData.from_query_and_items("Where is Paris?", ITEMS, OPTIONS)

    body = await data.to_request_body("my-model", 16, ignore_eos=True, streaming=True)

    assert body == {"model": "my-model", "query": "Where is Paris?", "items": ITEMS, "label_token_ids": [9454, 2753]}


# No items -> rejected before a request is built.
def test_a_request_needs_an_item() -> None:
    with pytest.raises(ValueError, match="at least one item"):
        VLLMGenerativeScoringAPIData.from_query_and_items("q", [], OPTIONS)


# No options (a config built without validation) -> rejected: the route needs the label token ids.
def test_a_request_needs_the_options() -> None:
    with pytest.raises(ValueError, match="label_token_ids is required"):
        VLLMGenerativeScoringAPIData.from_query_and_items("q", ITEMS, None)


# The body above -> 33 prompt tokens from usage, usage kept as sent, no client-side output tokens.
async def test_response() -> None:
    data = VLLMGenerativeScoringAPIData.from_query_and_items("Where is Paris?", ITEMS, OPTIONS)

    info = await data.process_response(_unary(SCORING_BODY), CONFIG, _tokenizer())

    assert isinstance(info.response_metrics, UnaryResponseMetrics)
    assert info.input_tokens == 33
    assert info.response_metrics.output_tokens == 0
    assert info.response_metrics.server_usage == SCORING_BODY["usage"]


# No usage -> prompt tokens counted client-side as vLLM builds them: the query "a b" with special tokens
# (3) once per item, plus each item without (1 and 2 words): 3 + 1 + 3 + 2 = 9.
async def test_response_without_usage_counts_the_prompts_client_side() -> None:
    data = VLLMGenerativeScoringAPIData.from_query_and_items("a b", ["x", "y z"], OPTIONS)
    body = {key: value for key, value in SCORING_BODY.items() if key != "usage"}

    info = await data.process_response(_unary(body), CONFIG, _tokenizer())

    assert info.input_tokens == 9
    assert isinstance(info.response_metrics, UnaryResponseMetrics)
    assert info.response_metrics.server_usage is None


# Usage but no scores -> a response: usage alone is enough, and its prompt tokens are used.
async def test_response_with_usage_but_no_scores() -> None:
    data = VLLMGenerativeScoringAPIData.from_query_and_items("Where is Paris?", ITEMS, OPTIONS)
    body = {"usage": SCORING_BODY["usage"]}

    info = await data.process_response(_unary(body), CONFIG, _tokenizer())

    assert info.input_tokens == 33
    assert isinstance(info.response_metrics, UnaryResponseMetrics)
    assert info.response_metrics.server_usage == SCORING_BODY["usage"]


# A 200 whose body is vLLM's error object (a label token id outside the vocabulary) -> InBandError. vLLM itself
# sends this with HTTP 400, which takes the non-200 error path; a proxy can return it with a 200.
async def test_error_payload_is_an_error() -> None:
    body = {"error": {"message": "label_token_id 999999 is out of vocabulary range", "type": "BadRequestError", "code": 400}}
    data = VLLMGenerativeScoringAPIData.from_query_and_items("q", ITEMS, OPTIONS)

    with pytest.raises(InBandError):
        await data.process_response(_unary(body), CONFIG, _tokenizer())


# A scoring request that took 0.25 s -> request latency 0.25 s; TTFT, TPOT, ITL and NTPOT unset.
async def test_reports_request_latency_only() -> None:
    data = VLLMGenerativeScoringAPIData.from_query_and_items("Where is Paris?", ITEMS, OPTIONS)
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
    data = VLLMGenerativeScoringAPIData.from_query_and_items("q", ITEMS, OPTIONS)

    info = await data.process_response(_unary(SCORING_BODY), CONFIG, _tokenizer(), lora_adapter="a")

    assert info.lora_adapter == "a"


# The same 3-item response, 0.3 s, with report.request_lifecycle.use_server_output_tokens on -> the server's 3
# completion tokens (one per item) are the output, so NTPOT is 0.3 s / 3 items; off -> NTPOT unset.
async def test_ntpot_with_server_output_tokens_counts_scored_items() -> None:
    data = VLLMGenerativeScoringAPIData.from_query_and_items("Where is Paris?", ITEMS, OPTIONS)
    info = await data.process_response(_unary(SCORING_BODY), CONFIG, _tokenizer())
    metric = RequestLifecycleMetric(request_data="{}", info=info, error=None, start_time=5.0, end_time=5.3, scheduled_time=5.0)

    assert compute_request_latency_metrics(metric, use_server_output_tokens=True)[
        "normalized_time_per_output_token"
    ] == pytest.approx(0.1)
    assert compute_request_latency_metrics(metric, use_server_output_tokens=False)["normalized_time_per_output_token"] is None


# usage whose prompt_tokens is a boolean, None or missing -> the prompts counted client-side: query "a b" with
# special tokens (3) for each of the 2 items, plus each item without (1 and 2): 9.
@pytest.mark.parametrize(
    "usage",
    [{"prompt_tokens": True, "total_tokens": 36}, {"prompt_tokens": None, "total_tokens": 36}, {"total_tokens": 36}],
)
async def test_prompt_tokens_that_are_not_a_count_fall_back(usage: Mapping[str, object]) -> None:
    data = VLLMGenerativeScoringAPIData.from_query_and_items("a b", ["x", "y z"], OPTIONS)

    info = await data.process_response(_unary({**SCORING_BODY, "usage": usage}), CONFIG, _tokenizer())

    assert info.input_tokens == 9


# usage that is a string or a list -> recorded as no usage, the prompts counted client-side, and still a success.
@pytest.mark.parametrize("usage", ["x", [1]])
async def test_usage_that_is_not_an_object_is_dropped(usage: object) -> None:
    data = VLLMGenerativeScoringAPIData.from_query_and_items("a b", ["x", "y z"], OPTIONS)

    info = await data.process_response(_unary({**SCORING_BODY, "usage": usage}), CONFIG, _tokenizer())

    assert isinstance(info.response_metrics, UnaryResponseMetrics)
    assert info.response_metrics.server_usage is None
    assert info.input_tokens == 9


# A 200 whose JSON body is not an object ([] or null), or an object with neither data nor usage ({}) -> EmptyResponseError.
@pytest.mark.parametrize("body", [[], None, {}])
async def test_body_without_scores_or_usage_is_an_error(body: object) -> None:
    data = VLLMGenerativeScoringAPIData.from_query_and_items("q", ITEMS, OPTIONS)

    with pytest.raises(EmptyResponseError):
        await data.process_response(_unary(body), CONFIG, _tokenizer())
