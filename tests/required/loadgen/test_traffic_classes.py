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
from collections.abc import Generator
import json
from types import TracebackType
from typing import Dict, List, Optional, Tuple
from unittest.mock import AsyncMock, MagicMock

from pydantic import ValidationError
import pytest

from inference_perf.apis import (
    CompletionAPIData,
    InferenceAPIData,
    RequestLifecycleMetric,
)
from inference_perf.client.modelserver.mock_client import MockModelServerClient
from inference_perf.client.modelserver.openai_client import (
    openAIModelServerClientSession,
)
from inference_perf.config import (
    APIConfig,
    APIType,
    AsyncPollingConfig,
    DataConfig,
    LoadConfig,
    StandardLoadStage,
    TrafficClass,
)
from inference_perf.config.redaction import redact
from inference_perf.datagen.base import DataGenerator
from inference_perf.loadgen.load_generator import LoadGenerator, _apply_traffic_class
from inference_perf.metrics.request_collector import RequestMetricCollector


class _DummyDataGenerator(DataGenerator):
    """Minimal DataGenerator for LoadGenerator unit tests."""

    def __init__(self) -> None:
        super().__init__(api_config=APIConfig(type=APIType.Completion), config=DataConfig(), tokenizer=None)

    def get_supported_apis(self) -> List[APIType]:
        return [APIType.Completion]

    def get_data(self) -> Generator[InferenceAPIData, None, None]:
        while True:
            yield CompletionAPIData(prompt="hello")

    def is_io_distribution_supported(self) -> bool:
        return False

    def is_shared_prefix_supported(self) -> bool:
        return False


class _RecordingMetricsClient(RequestMetricCollector):
    """In-memory RequestMetricCollector that captures recorded RequestLifecycleMetric entries."""

    def __init__(self) -> None:
        self.metrics: List[RequestLifecycleMetric] = []

    def record_metric(self, metric: RequestLifecycleMetric) -> None:
        self.metrics.append(metric)

    def get_metrics(self) -> List[RequestLifecycleMetric]:
        return list(self.metrics)

    def clear(self) -> None:
        self.metrics.clear()


class _MockHttpContext:
    """Async context manager returning a mock aiohttp response."""

    def __init__(self, status: int, body: str) -> None:
        self.resp = MagicMock()
        self.resp.status = status
        self.resp.headers = {}
        self.resp.text = AsyncMock(return_value=body)
        self.resp.read = AsyncMock(return_value=body.encode("utf-8"))
        self.resp.json = AsyncMock(side_effect=lambda: json.loads(body))

    async def __aenter__(self) -> MagicMock:
        return self.resp

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        return None


def _make_mock_openai_client(api_config: APIConfig, metrics_client: _RecordingMetricsClient) -> MagicMock:
    client = MagicMock()
    client.uri = "http://gateway:8081"
    client.model_name = "test-model"
    client.max_completion_tokens = 32
    client.ignore_eos = True
    client.api_key = None
    client.api_config = api_config
    client.timeout = 10.0
    client.cert_path = None
    client.key_path = None
    client.request_retries = 0
    client.request_retry_backoff_sec = 0.01
    client.otel = MagicMock()
    client.otel.enabled = False
    client.otel.trace_llm_request.return_value.__enter__.return_value = None
    client.otel.trace_llm_request.return_value.__exit__.return_value = None
    client.tokenizer = MagicMock()
    client.tokenizer.count_tokens.return_value = 2
    client.metrics_collector = metrics_client
    return client


# Rejects a zero weight on TrafficClass.
def test_traffic_class_rejects_zero_weight() -> None:
    with pytest.raises(ValidationError):
        TrafficClass(weight=0.0, headers={"x-tenant": "a"})


# Rejects a negative weight on TrafficClass.
def test_traffic_class_rejects_negative_weight() -> None:
    with pytest.raises(ValidationError):
        TrafficClass(weight=-1.0, headers={"x-tenant": "a"})


# Rejects a non-finite infinite weight on TrafficClass.
def test_traffic_class_rejects_inf_weight() -> None:
    with pytest.raises(ValidationError):
        TrafficClass(weight=float("inf"), headers={"x-tenant": "a"})


# Rejects a NaN weight on TrafficClass.
def test_traffic_class_rejects_nan_weight() -> None:
    with pytest.raises(ValidationError):
        TrafficClass(weight=float("nan"), headers={"x-tenant": "a"})


# Rejects an empty traffic_classes list on LoadConfig.
def test_load_config_rejects_empty_traffic_classes() -> None:
    with pytest.raises(ValidationError, match="non-empty"):
        LoadConfig(
            stages=[StandardLoadStage(rate=1, duration=1)],
            traffic_classes=[],
        )


# Redacts sensitive headers inside load.traffic_classes[].headers via config redaction.
def test_traffic_class_headers_redacted_in_config_dump() -> None:
    raw: Dict[str, object] = {
        "stages": [{"rate": 1, "duration": 1}],
        "traffic_classes": [
            {
                "weight": 1.0,
                "headers": {
                    "Authorization": "Bearer super-secret-token",
                    "x-llm-d-tenant": "premium",
                },
                "labels": {"tenant": "premium"},
            }
        ],
    }
    redacted = redact(raw, LoadConfig)
    assert isinstance(redacted, dict)
    classes = redacted["traffic_classes"]
    assert isinstance(classes, list)
    first = classes[0]
    assert isinstance(first, dict)
    headers = first["headers"]
    assert isinstance(headers, dict)
    assert headers["Authorization"] == "[REDACTED]"
    assert headers["x-llm-d-tenant"] == "premium"


# Same base_seed produces the exact same sequence of sampled traffic classes across LoadGenerator instances.
def test_traffic_class_sampling_deterministic_with_base_seed() -> None:
    classes = [
        TrafficClass(weight=0.2, headers={"x-tenant": "premium"}, labels={"tenant": "premium"}),
        TrafficClass(weight=0.8, headers={"x-tenant": "batch"}, labels={"tenant": "batch"}),
    ]
    cfg_a = LoadConfig(
        stages=[StandardLoadStage(rate=1, duration=1)],
        base_seed=4242,
        traffic_classes=classes,
    )
    cfg_b = LoadConfig(
        stages=[StandardLoadStage(rate=1, duration=1)],
        base_seed=4242,
        traffic_classes=classes,
    )
    gen_a = LoadGenerator(_DummyDataGenerator(), cfg_a)
    gen_b = LoadGenerator(_DummyDataGenerator(), cfg_b)

    draws_a = [gen_a._get_traffic_class() for _ in range(50)]
    draws_b = [gen_b._get_traffic_class() for _ in range(50)]
    assert draws_a == draws_b
    assert all(draw is not None for draw in draws_a)


# Weighted sampling respects 20/80 relative weights and keeps headers and labels correlated on every draw.
def test_traffic_class_weighted_distribution_and_correlation() -> None:
    classes = [
        TrafficClass(
            weight=0.2,
            headers={"x-llm-d-tenant": "premium", "x-llm-d-request-timeout-seconds": "30"},
            labels={"tenant": "premium"},
        ),
        TrafficClass(
            weight=0.8,
            headers={"x-llm-d-tenant": "batch", "x-llm-d-request-timeout-seconds": "300"},
            labels={"tenant": "batch"},
        ),
    ]
    cfg = LoadConfig(
        stages=[StandardLoadStage(rate=1, duration=1)],
        base_seed=12345,
        traffic_classes=classes,
    )
    gen = LoadGenerator(_DummyDataGenerator(), cfg)
    draws = [gen._get_traffic_class() for _ in range(400)]

    premium = 0
    batch = 0
    for draw in draws:
        assert draw is not None
        if draw.labels["tenant"] == "premium":
            assert draw.headers["x-llm-d-tenant"] == "premium"
            assert draw.headers["x-llm-d-request-timeout-seconds"] == "30"
            premium += 1
        else:
            assert draw.labels["tenant"] == "batch"
            assert draw.headers["x-llm-d-tenant"] == "batch"
            assert draw.headers["x-llm-d-request-timeout-seconds"] == "300"
            batch += 1

    assert 50 <= premium <= 115
    assert premium + batch == 400


# Returns None when traffic_classes is unset on LoadConfig.
def test_get_traffic_class_returns_none_when_unset() -> None:
    cfg = LoadConfig(stages=[StandardLoadStage(rate=1, duration=1)], base_seed=1)
    gen = LoadGenerator(_DummyDataGenerator(), cfg)
    assert gen._get_traffic_class() is None


# Leaves request headers and labels unchanged when traffic_class is None.
def test_apply_traffic_class_none_is_noop() -> None:
    req = CompletionAPIData(prompt="hi", headers={"x-existing": "1"}, labels={"env": "dev"})
    out = _apply_traffic_class(req, None)
    assert out is req
    assert out.headers == {"x-existing": "1"}
    assert out.labels == {"env": "dev"}


# Applies traffic-class headers and labels while preserving per-request overrides case-insensitively and not mutating originals.
def test_apply_traffic_class_precedence_and_non_mutation() -> None:
    orig_headers = {"X-Tenant": "from-data", "x-only-data": "yes"}
    orig_labels = {"tenant": "from-data", "trace": "t1"}
    req = CompletionAPIData(prompt="hi", headers=orig_headers, labels=orig_labels)
    tc = TrafficClass(
        weight=1.0,
        headers={"x-tenant": "from-class", "x-timeout": "30"},
        labels={"tenant": "from-class", "tier": "gold"},
    )

    out = _apply_traffic_class(req, tc)
    assert out.headers == {"X-Tenant": "from-data", "x-timeout": "30", "x-only-data": "yes"}
    assert out.labels == {"tenant": "from-data", "tier": "gold", "trace": "t1"}
    # Original dicts passed into CompletionAPIData and TrafficClass were not mutated.
    assert orig_headers == {"X-Tenant": "from-data", "x-only-data": "yes"}
    assert orig_labels == {"tenant": "from-data", "trace": "t1"}
    assert tc.headers == {"x-tenant": "from-class", "x-timeout": "30"}
    assert tc.labels == {"tenant": "from-class", "tier": "gold"}


# Verifies static api.headers < traffic_class.headers < data.headers, label propagation, SLO extraction, and async polling forwarding.
@pytest.mark.asyncio
async def test_openai_client_applies_traffic_class_headers_labels_and_async_polling() -> None:
    metrics_client = _RecordingMetricsClient()
    api_config = APIConfig(
        type=APIType.Completion,
        streaming=False,
        headers={
            "x-static": "base",
            "x-llm-d-tenant": "default",
            "x-llm-d-async-mode": "enqueue",
        },
        slo_request_latency_header="x-llm-d-request-timeout-seconds",
        slo_unit="s",
        async_polling=AsyncPollingConfig(
            poll_interval_sec=0.001,
            poll_url_template="/v1/requests/{id}",
        ),
    )
    mock_client = _make_mock_openai_client(api_config, metrics_client)
    session = openAIModelServerClientSession(mock_client)
    await session.close()

    recorded: List[Tuple[str, str, Dict[str, str]]] = []

    def fake_post(url: str, *, headers: Optional[Dict[str, str]] = None, **_: object) -> _MockHttpContext:
        recorded.append(("POST", url, dict(headers or {})))
        return _MockHttpContext(202, json.dumps({"id": "req-1", "status": "pending"}))

    def fake_get(url: str, *, headers: Optional[Dict[str, str]] = None, **_: object) -> _MockHttpContext:
        recorded.append(("GET", url, dict(headers or {})))
        return _MockHttpContext(
            200,
            json.dumps(
                {
                    "choices": [{"text": "ok"}],
                    "usage": {"prompt_tokens": 2, "completion_tokens": 1},
                }
            ),
        )

    mock_http = MagicMock()
    mock_http.post.side_effect = fake_post
    mock_http.get.side_effect = fake_get
    session.session = mock_http

    tc = TrafficClass(
        weight=1.0,
        headers={
            "x-llm-d-tenant": "premium",
            "x-llm-d-request-timeout-seconds": "45",
        },
        labels={"tenant": "premium"},
    )
    req = _apply_traffic_class(CompletionAPIData(prompt="hello"), tc)
    await session.process_request(req, stage_id=0, scheduled_time=0.0)

    assert len(recorded) == 2
    post_method, post_url, post_headers = recorded[0]
    get_method, get_url, get_headers = recorded[1]
    assert post_method == "POST"
    assert post_url.endswith("/v1/completions")
    assert post_headers["x-static"] == "base"
    assert post_headers["x-llm-d-tenant"] == "premium"
    assert post_headers["x-llm-d-request-timeout-seconds"] == "45"
    assert get_method == "GET"
    assert get_url.endswith("/v1/requests/req-1")
    assert get_headers["x-llm-d-tenant"] == "premium"

    assert len(metrics_client.metrics) == 1
    metric = metrics_client.metrics[0]
    assert metric.info.labels == {"tenant": "premium"}
    assert metric.request_latency_slo_sec == 45.0


# Verifies MockModelServerClient records traffic-class labels on RequestLifecycleMetric.
@pytest.mark.asyncio
async def test_mock_client_records_traffic_class_labels() -> None:
    metrics_client = _RecordingMetricsClient()
    client = MockModelServerClient(
        metrics_collector=metrics_client,
        api_config=APIConfig(type=APIType.Completion),
        timeout=5.0,
        mock_latency=0.0,
    )
    tc = TrafficClass(weight=1.0, headers={"x-tenant": "batch"}, labels={"tenant": "batch"})
    req = _apply_traffic_class(CompletionAPIData(prompt="hello"), tc)
    await client.process_request(req, stage_id=0, scheduled_time=0.0)

    assert len(metrics_client.metrics) == 1
    assert metrics_client.metrics[0].info.labels == {"tenant": "batch"}
