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
"""Text classification inputs, per-input predictions and non-generative metrics."""

from unittest.mock import AsyncMock, MagicMock

import pytest
from pydantic import ValidationError

from inference_perf.apis import ClassifyAPIData, RequestLifecycleMetric, UnaryResponseMetrics
from inference_perf.apis.response_errors import InvalidResponseError
from inference_perf.config import APIConfig, APIType, PerRequestFieldsConfig
from inference_perf.reportgen.base import build_per_request_lifecycle_entry, summarize_requests

CONFIG = APIConfig(type=APIType.Classify)
RESULT = {"index": 0, "label": "positive", "probs": [0.1, 0.9], "num_classes": 2}


# A buffered HTTP 200 whose JSON parser returns the supplied body.
def _response(body: object) -> MagicMock:
    response = MagicMock()
    response.json = AsyncMock(return_value=body)
    return response


# One input yields a plain string. Generation options never enter the request body.
async def test_single_text_request() -> None:
    data = ClassifyAPIData.from_texts(["a good book"])

    assert data.get_api_type() == APIType.Classify
    assert data.get_route() == "/classify"
    body = await data.to_request_body("my-model", 16, ignore_eos=True, streaming=True)
    assert body == {"model": "my-model", "input": "a good book"}


# An empty batch cannot yield any predictions.
def test_empty_batch_rejected() -> None:
    with pytest.raises(ValidationError):
        ClassifyAPIData.from_texts([])


# The second input comes back first. Keep one label per input in order, including an unnamed
# class. Independent probabilities need not sum to one.
async def test_labels_by_input_index() -> None:
    data = ClassifyAPIData(input=["news", "local sports", "other"])
    body = {
        "data": [
            {**RESULT, "index": 1, "label": "local", "probs": [0.88, 0.76]},
            {**RESULT, "label": None},
            {"index": 2, "label": "other", "probs": [0.1, 0.2]},
        ],
        "usage": {"prompt_tokens": 12, "total_tokens": 12},
    }
    tokenizer = MagicMock()
    info = await data.process_response(_response(body), CONFIG, tokenizer, lora_adapter="adapter")

    tokenizer.count_tokens.assert_not_called()
    assert info.input_tokens == 12
    assert info.lora_adapter == "adapter"
    assert info.extra_info["classification_labels"] == [None, "local", "other"]
    assert info.labels == {}
    assert isinstance(info.response_metrics, UnaryResponseMetrics)
    assert info.response_metrics.server_usage == body["usage"]
    assert info.response_metrics.output_tokens == 0


# Missing or unusable prompt usage falls back to the two input texts (2 + 1), never their labels.
@pytest.mark.parametrize("usage", [None, {}, {"prompt_tokens": True}, {"prompt_tokens": -1}, {"prompt_tokens": "3"}])
async def test_counts_input_texts_without_prompt_tokens(usage: object) -> None:
    tokenizer = MagicMock()
    tokenizer.count_tokens.side_effect = [2, 1]
    data = ClassifyAPIData(input=["two words", "one"])
    body = {"data": [RESULT, {**RESULT, "index": 1}], "usage": usage}

    info = await data.process_response(_response(body), CONFIG, tokenizer)

    assert info.input_tokens == 3
    assert [call.args for call in tokenizer.count_tokens.call_args_list] == [("two words",), ("one",)]
    assert isinstance(info.response_metrics, UnaryResponseMetrics)
    assert "prompt_tokens" not in (info.response_metrics.server_usage or {})


# Two texts take 250 ms in one request. Prefer the first valid server count, including zero.
# Only a client count of 2 + 1 should add a fallback to the summary.
@pytest.mark.parametrize(
    ("usage", "prompt_tokens", "fallbacks"),
    [
        ({"input_tokens": 5}, 5, 0),
        ({"prompt_tokens": None, "input_tokens": 5}, 5, 0),
        ({"prompt_tokens": "3", "input_tokens": 5}, 5, 0),
        ({"prompt_tokens": 7, "input_tokens": 5}, 7, 0),
        ({"input_tokens": "5"}, 3, 1),
        ({"prompt_tokens": -1, "input_tokens": True}, 3, 1),
        ({"prompt_tokens": 0, "input_tokens": 5}, 0, 0),
        ({"prompt_tokens": False, "input_tokens": 0}, 0, 0),
        ({"prompt_tokens": 3.5, "input_tokens": -1}, 3, 1),
    ],
)
async def test_prompt_token_source(usage: dict[str, object], prompt_tokens: int, fallbacks: int) -> None:
    tokenizer = MagicMock()
    tokenizer.count_tokens.side_effect = [2, 1]
    original = usage.copy()
    body = {"data": [RESULT, {**RESULT, "index": 1}], "usage": usage}
    data = ClassifyAPIData(input=["two words", "one"])
    info = await data.process_response(_response(body), CONFIG, tokenizer)
    metric = RequestLifecycleMetric(
        request_data="{}", info=info, error=None, start_time=5.0, end_time=5.25, scheduled_time=5.0
    )
    successes = summarize_requests([metric], []).successes

    assert body["usage"] == original
    assert tokenizer.count_tokens.call_count == 2 * fallbacks
    assert successes["count"] == 1
    assert successes["prompt_tokens"]["total"] == prompt_tokens
    assert successes["client_fallback_requests"]["prompt"] == fallbacks
    assert successes["output_tokens"]["total"] == 0
    assert successes["latency"]["request_latency"]["mean"] == 0.25
    assert successes["latency"]["normalized_time_per_output_token"] is None


# A 250 ms request reports the label, zero output tokens and request latency only,
# including synthetic cases with a nonzero output count and server counts enabled.
@pytest.mark.parametrize("use_server", [False, True])
@pytest.mark.parametrize("counts", [{}, {"completion_tokens": 0}, {"completion_tokens": 1}, {"output_tokens": 1}])
async def test_latency_only(use_server: bool, counts: dict[str, int]) -> None:
    body = {"data": [RESULT], "usage": {"prompt_tokens": 0, **counts}}
    info = await ClassifyAPIData(input="good").process_response(_response(body), CONFIG, MagicMock())
    metric = RequestLifecycleMetric(
        request_data="{}", info=info, error=None, start_time=5.0, end_time=5.25, scheduled_time=5.0
    )
    entry = build_per_request_lifecycle_entry(
        metric, PerRequestFieldsConfig(response=False, computed_metrics=True), use_server_output_tokens=use_server
    )

    assert info.input_tokens == 0
    assert body["usage"] == {"prompt_tokens": 0, **counts}
    successes = summarize_requests([metric], []).successes
    assert successes["output_tokens"]["total"] == 0
    assert successes["client_fallback_requests"]["output"] == (0 if counts else 1)
    assert successes["latency"]["normalized_time_per_output_token"] is None
    assert entry["info"]["extra_info"]["classification_labels"] == ["positive"]
    latency = entry["computed_metrics"]
    assert latency["output_tokens"] == 0
    assert latency["request_latency"] == 0.25
    assert latency["normalized_time_per_output_token"] is None
    assert latency["time_to_first_token"] is None
    assert latency["time_to_first_output_token"] is None
    assert latency["time_per_output_token"] is None
    assert latency["inter_token_latency"] is None


# A missing prediction, list of labels, token-level result or malformed vector fails validation.
@pytest.mark.parametrize(
    "body",
    [
        None,
        {"usage": {"prompt_tokens": 2}},
        {"data": [{"index": 0, "probs": [0.9]}]},
        {"data": [{**RESULT, "label": ["local", "sports"]}]},
        {"data": [{**RESULT, "label": ["B", "I"], "probs": [[0.9, 0.1], [0.1, 0.9]]}]},
        {"data": [{**RESULT, "probs": [[0.9, 0.1]]}]},
        {"data": [{**RESULT, "index": False}]},
        {"data": [{**RESULT, "probs": []}]},
        {"data": [{**RESULT, "probs": ["bad", 0.2]}]},
    ],
)
async def test_malformed_body(body: object) -> None:
    with pytest.raises(ValidationError):
        await ClassifyAPIData(input="text").process_response(_response(body), CONFIG, MagicMock())


# Two inputs need exactly two results with distinct indices 0 and 1.
@pytest.mark.parametrize(
    "results",
    [
        [],
        [RESULT],
        [RESULT, RESULT],
        [RESULT, {**RESULT, "index": -1}],
        [RESULT, {**RESULT, "index": 2}],
        [RESULT, {**RESULT, "index": 1}, {**RESULT, "index": 2}],
    ],
)
async def test_inconsistent_batch(results: list[dict[str, object]]) -> None:
    data = ClassifyAPIData(input=["one", "two"])
    with pytest.raises(InvalidResponseError):
        await data.process_response(_response({"data": results}), CONFIG, MagicMock())
