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
"""Unit and dispatch-path tests for load.traffic_classes."""

import asyncio
from collections import Counter
from collections.abc import Generator
import json
import multiprocessing as mp
from pathlib import Path
from types import TracebackType
from typing import Dict, List, Optional, Tuple
from unittest.mock import AsyncMock, MagicMock, patch

from pydantic import ValidationError
import pytest
from tokenizers import Tokenizer, models, pre_tokenizers

from inference_perf.apis import (
    CompletionAPIData,
    InferenceAPIData,
    LazyLoadInferenceAPIData,
    RequestLifecycleMetric,
    SessionLifecycleMetric,
)
from inference_perf.client.modelserver import ModelServerClient
from inference_perf.client.modelserver.metrics import BaseMetrics
from inference_perf.client.modelserver.mock_client import MockModelServerClient
from inference_perf.client.modelserver.openai_client import (
    openAIModelServerClientSession,
)
from inference_perf.config import (
    APIConfig,
    APIType,
    AsyncPollingConfig,
    BatchJobConfig,
    BatchLoadStage,
    Config,
    CustomTokenizerConfig,
    DataConfig,
    DataGenType,
    LoadConfig,
    LoadType,
    StandardLoadStage,
    TraceSessionReplayLoadStage,
    TrafficClass,
)
from inference_perf.config.redaction import redact
from inference_perf.datagen import MockDataGenerator, RandomDataGenerator, SyntheticDataGenerator
from inference_perf.datagen.base import DataGenerator, SessionGenerator
from inference_perf.loadgen.load_generator import LoadGenerator, RequestQueueData, _apply_traffic_class
from inference_perf.metrics.request_collector import (
    MultiprocessRequestMetricCollector,
    RequestMetricCollector,
)
from inference_perf.main import traffic_class_datagens
from inference_perf.utils.custom_tokenizer import CustomTokenizer
from inference_perf.utils.request_queue import RequestQueue


class _DummyDataGenerator(DataGenerator):
    """Minimal DataGenerator for LoadGenerator unit tests."""

    def __init__(self) -> None:
        super().__init__(api_config=APIConfig(type=APIType.Completion), config=DataConfig(), tokenizer=None)

    def get_supported_apis(self) -> List[APIType]:
        return [APIType.Completion]

    def get_data(self) -> Generator[InferenceAPIData, None, None]:
        idx = 0
        while True:
            yield CompletionAPIData(prompt=f"hello-{idx}")
            idx += 1

    def is_io_distribution_supported(self) -> bool:
        return False

    def is_shared_prefix_supported(self) -> bool:
        return False


class _FakeSessionGenerator(SessionGenerator):
    """Minimal SessionGenerator for verifying run_session_stage traffic-class dispatch."""

    def __init__(self, num_sessions: int = 2, events_per_session: int = 3) -> None:
        super().__init__(api_config=APIConfig(type=APIType.Completion), config=DataConfig(), tokenizer=None)
        self._session_ids = [f"session-{i}" for i in range(num_sessions)]
        self._events_per_session = events_per_session
        self._live: set[str] = set()
        self._events: Dict[str, List[LazyLoadInferenceAPIData]] = {}

    def get_supported_apis(self) -> List[APIType]:
        return [APIType.Completion]

    def is_io_distribution_supported(self) -> bool:
        return False

    def is_shared_prefix_supported(self) -> bool:
        return False

    def get_num_sessions(self) -> int:
        return len(self._session_ids)

    def get_session_count(self) -> int:
        return len(self._session_ids)

    def get_session_info(self, session_index: int) -> Dict[str, object]:
        return {"session_id": self._session_ids[session_index]}

    def get_session_events(self, session_index: int) -> List[LazyLoadInferenceAPIData]:
        session_id = self._session_ids[session_index]
        events = [LazyLoadInferenceAPIData(data_index=session_index * 100 + i) for i in range(self._events_per_session)]
        self._events[session_id] = events
        return events

    def activate_session(self, session_id: str) -> None:
        self._live.add(session_id)

    def check_session_completed(self, session_id: str) -> bool:
        if session_id not in self._live:
            return False
        self._live.discard(session_id)
        return True

    def build_session_metric(
        self, session_id: str, stage_id: int, start_time: float, end_time: float
    ) -> SessionLifecycleMetric:
        num_events = len(self._events.get(session_id, []))
        return SessionLifecycleMetric(
            session_id=session_id,
            stage_id=stage_id,
            file_path=f"{session_id}.jsonl",
            start_time=start_time,
            end_time=end_time,
            duration_sec=end_time - start_time,
            num_events=num_events,
            num_events_completed=num_events,
        )

    def cleanup_session(self, session_id: str) -> None:
        self._live.discard(session_id)

    def get_session_state(self, session_id: str) -> object:
        del session_id
        return None


class _RecordingMetricsClient(RequestMetricCollector):
    """In-memory RequestMetricCollector that captures recorded RequestLifecycleMetric entries."""

    def __init__(self) -> None:
        self.metrics: List[RequestLifecycleMetric] = []

    def record_metric(self, metric: RequestLifecycleMetric) -> None:
        self.metrics.append(metric)

    def get_metrics(self) -> List[RequestLifecycleMetric]:
        return list(self.metrics)

    def snapshot(self) -> List[RequestLifecycleMetric]:
        return list(self.metrics)

    def clear(self) -> None:
        self.metrics.clear()


class _RecordingModelServerClient(ModelServerClient):
    """In-process ModelServerClient that records dispatched request headers and labels."""

    def __init__(self) -> None:
        super().__init__(api_config=APIConfig(type=APIType.Completion), timeout=5.0)
        self.dispatched: List[Tuple[int, Optional[Dict[str, str]], Dict[str, str]]] = []

    async def process_request(
        self,
        data: InferenceAPIData,
        stage_id: int,
        scheduled_time: float,
        lora_adapter: Optional[str] = None,
    ) -> None:
        del scheduled_time, lora_adapter
        self.dispatched.append(
            (
                stage_id,
                dict(data.headers) if data.headers is not None else None,
                dict(data.labels),
            )
        )

    def get_supported_apis(self) -> List[APIType]:
        return [APIType.Completion]

    def get_prometheus_metric_metadata(self) -> BaseMetrics:
        return BaseMetrics()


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


# Construct a mock OpenAI model server client with the given APIConfig and metrics collector.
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


# Rejects a boolean weight on TrafficClass.
def test_traffic_class_rejects_bool_weight() -> None:
    with pytest.raises(ValidationError, match="boolean"):
        TrafficClass.model_validate({"weight": True, "headers": {"x-tenant": "a"}})


# Rejects duplicate case-insensitive header keys on TrafficClass.
def test_traffic_class_rejects_duplicate_case_insensitive_headers() -> None:
    with pytest.raises(ValidationError, match="Duplicate header key"):
        TrafficClass(weight=1.0, headers={"X-Tenant": "a", "x-tenant": "b"})


# Rejects an empty traffic_classes list on LoadConfig.
def test_load_config_rejects_empty_traffic_classes() -> None:
    with pytest.raises(ValidationError, match="non-empty"):
        LoadConfig(
            stages=[StandardLoadStage(rate=1, duration=1)],
            traffic_classes=[],
        )


# Rejects traffic_classes whose weights sum to infinity on LoadConfig.
def test_load_config_rejects_overflowing_traffic_class_weights() -> None:
    with pytest.raises(ValidationError, match="finite"):
        LoadConfig(
            stages=[StandardLoadStage(rate=1, duration=1)],
            traffic_classes=[
                TrafficClass(weight=1e308, headers={"x-tenant": "a"}),
                TrafficClass(weight=1e308, headers={"x-tenant": "b"}),
            ],
        )


# Rejects load.traffic_classes when load.type is batch.
def test_load_config_rejects_traffic_classes_with_batch_load_type() -> None:
    with pytest.raises(ValidationError, match="BATCH"):
        LoadConfig(
            type=LoadType.BATCH,
            stages=[BatchLoadStage(batches=[BatchJobConfig(batch_size=1)])],
            traffic_classes=[TrafficClass(weight=1.0, headers={"x-tenant": "a"})],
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


# Same base_seed produces the exact same sequence across LoadGenerator instances, while a different base_seed diverges.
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
    cfg_other = LoadConfig(
        stages=[StandardLoadStage(rate=1, duration=1)],
        base_seed=9999,
        traffic_classes=classes,
    )
    gen_a = LoadGenerator(_DummyDataGenerator(), cfg_a)
    gen_b = LoadGenerator(_DummyDataGenerator(), cfg_b)
    gen_other = LoadGenerator(_DummyDataGenerator(), cfg_other)

    draws_a = [gen_a._get_traffic_class() for _ in range(50)]
    draws_b = [gen_b._get_traffic_class() for _ in range(50)]
    draws_other = [gen_other._get_traffic_class() for _ in range(50)]
    assert draws_a == draws_b
    assert draws_a != draws_other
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


# Applies headers-only TrafficClass without modifying request labels.
def test_apply_traffic_class_headers_only_preserves_labels() -> None:
    orig_labels = {"env": "prod"}
    req = CompletionAPIData(prompt="hi", headers=None, labels=orig_labels)
    tc = TrafficClass(weight=1.0, headers={"x-tenant": "premium"})
    out = _apply_traffic_class(req, tc)
    assert out.headers == {"x-tenant": "premium"}
    assert out.labels == {"env": "prod"}
    assert out.labels is req.labels


# Applies labels-only TrafficClass without turning None request headers into an empty dict.
def test_apply_traffic_class_labels_only_preserves_none_headers() -> None:
    req = CompletionAPIData(prompt="hi", headers=None, labels={})
    tc = TrafficClass(weight=1.0, labels={"tenant": "batch"})
    out = _apply_traffic_class(req, tc)
    assert out.headers is None
    assert out.labels == {"tenant": "batch"}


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


# Verifies all three precedence tiers (api.headers < traffic_class.headers < per-request headers), label precedence,
# SLO extraction, and async polling header forwarding through openAIModelServerClientSession.
async def test_openai_client_applies_traffic_class_headers_labels_and_async_polling() -> None:
    metrics_client = _RecordingMetricsClient()
    api_config = APIConfig(
        type=APIType.Completion,
        streaming=False,
        headers={
            "x-static": "base",
            "x-llm-d-tenant": "default",
            "x-override": "from-api",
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
            "x-override": "from-class",
            "x-llm-d-request-timeout-seconds": "45",
        },
        labels={"tenant": "premium", "tier": "gold"},
    )
    req = _apply_traffic_class(
        CompletionAPIData(
            prompt="hello",
            headers={"X-Override": "from-request"},
            labels={"tier": "from-request"},
        ),
        tc,
    )
    await session.process_request(req, stage_id=0, scheduled_time=0.0)

    assert len(recorded) == 2
    post_method, post_url, post_headers = recorded[0]
    get_method, get_url, get_headers = recorded[1]
    assert post_method == "POST"
    assert post_url.endswith("/v1/completions")
    assert post_headers["x-static"] == "base"
    assert post_headers["x-llm-d-tenant"] == "premium"
    assert post_headers["X-Override"] == "from-request"
    assert "x-override" not in post_headers
    assert post_headers["x-llm-d-request-timeout-seconds"] == "45"
    assert get_method == "GET"
    assert get_url.endswith("/v1/requests/req-1")
    assert get_headers["x-llm-d-tenant"] == "premium"

    assert len(metrics_client.metrics) == 1
    metric = metrics_client.metrics[0]
    assert metric.info.labels == {"tenant": "premium", "tier": "from-request"}
    assert metric.request_latency_slo_sec == 45.0


# Verifies MockModelServerClient records traffic-class labels on RequestLifecycleMetric.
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


# Verifies _run_in_process_stage (num_workers=0) applies traffic classes across multiple Poisson stages
# without consuming an extra RNG draw when PoissonLoadTimer yields past stage end.
async def test_in_process_poisson_stages_apply_traffic_classes_without_wasted_rng_draws() -> None:
    classes = [
        TrafficClass(weight=0.5, headers={"x-tenant": "urgent"}, labels={"tenant": "urgent"}),
        TrafficClass(weight=0.5, headers={"x-tenant": "bulk"}, labels={"tenant": "bulk"}),
    ]
    cfg = LoadConfig(
        type=LoadType.POISSON,
        interval=0.0,
        num_workers=0,
        base_seed=31415,
        stages=[
            StandardLoadStage(rate=20, duration=1),
            StandardLoadStage(rate=20, duration=1),
        ],
        traffic_classes=classes,
    )
    gen = LoadGenerator(_DummyDataGenerator(), cfg)
    client = _RecordingModelServerClient()

    # Patch _wait_until to return immediately so two 1s Poisson stages run in milliseconds.
    with patch("inference_perf.loadgen.load_generator._wait_until", new_callable=AsyncMock, return_value=True):
        await gen.run(client)

    assert len(client.dispatched) > 0
    stage_ids = {stage_id for stage_id, _, _ in client.dispatched}
    assert stage_ids == {0, 1}

    # Compare the exact dispatched sequence against a fresh generator with the same base_seed.
    ref_gen = LoadGenerator(_DummyDataGenerator(), cfg)
    expected = [ref_gen._get_traffic_class() for _ in range(len(client.dispatched))]
    for (_, headers, labels), exp in zip(client.dispatched, expected, strict=True):
        assert exp is not None
        assert headers == exp.headers
        assert labels == exp.labels


# Verifies run_session_stage enqueues deterministic traffic_class_idx values matching base_seed.
async def test_run_session_stage_dispatches_traffic_class_indices() -> None:
    classes = [
        TrafficClass(weight=0.3, headers={"x-tenant": "a"}, labels={"tenant": "a"}),
        TrafficClass(weight=0.7, headers={"x-tenant": "b"}, labels={"tenant": "b"}),
    ]
    stage = TraceSessionReplayLoadStage(concurrent_sessions=2, num_sessions=2)
    cfg = LoadConfig(
        type=LoadType.TRACE_SESSION_REPLAY,
        num_workers=2,
        base_seed=777,
        stages=[stage],
        traffic_classes=classes,
    )
    datagen = _FakeSessionGenerator(num_sessions=2, events_per_session=3)
    gen = LoadGenerator(datagen, cfg)

    queued: List[RequestQueueData] = []
    mock_queue = MagicMock(spec=RequestQueue)
    mock_queue.put.side_effect = lambda item, worker_id: queued.append(item)

    with patch("inference_perf.loadgen.load_generator.sleep", new_callable=AsyncMock):
        await gen.run_session_stage(
            0,
            stage,
            mock_queue,
            mp.Value("i", 0),
            mp.Event(),
            mp.Event(),
        )

    assert len(queued) == 6
    ref_gen = LoadGenerator(_FakeSessionGenerator(num_sessions=2, events_per_session=3), cfg)
    expected_indices = [ref_gen._get_traffic_class_idx() for _ in range(6)]
    assert [item.traffic_class_idx for item in queued] == expected_indices


# Verifies mp_run with num_workers=1 and num_workers=2 applies traffic classes inside real workers
# and yields identical class counts for the same base_seed.
async def test_mp_run_determinism_across_worker_counts() -> None:
    classes = [
        TrafficClass(weight=0.5, headers={"x-tenant": "urgent"}, labels={"tenant": "urgent"}),
        TrafficClass(weight=0.5, headers={"x-tenant": "bulk"}, labels={"tenant": "bulk"}),
    ]
    api_config = APIConfig(type=APIType.Completion, streaming=False)
    results_by_workers: Dict[int, Counter[str]] = {}

    for num_workers in (1, 2):
        datagen = MockDataGenerator(api_config, DataConfig(type=DataGenType.Mock), None)
        collector = MultiprocessRequestMetricCollector()
        client = MockModelServerClient(collector, api_config, mock_latency=0.0)
        load_config = LoadConfig(
            type=LoadType.CONSTANT,
            num_workers=num_workers,
            base_seed=2026,
            stages=[StandardLoadStage(rate=10, duration=1)],
            traffic_classes=classes,
        )
        load_gen = LoadGenerator(datagen, load_config)
        async with collector.start():
            await asyncio.wait_for(load_gen.mp_run(client), timeout=60)

        metrics = collector.get_metrics()
        assert len(metrics) == 10
        tenants = [m.info.labels["tenant"] for m in metrics]
        results_by_workers[num_workers] = Counter(tenants)

    ref_gen = LoadGenerator(
        _DummyDataGenerator(),
        LoadConfig(
            type=LoadType.CONSTANT,
            num_workers=1,
            base_seed=2026,
            stages=[StandardLoadStage(rate=10, duration=1)],
            traffic_classes=classes,
        ),
    )
    expected_counts = Counter(
        tc.labels["tenant"] for tc in (ref_gen._get_traffic_class() for _ in range(10)) if tc is not None
    )
    assert results_by_workers[1] == expected_counts
    assert results_by_workers[2] == expected_counts


# A tokenizer with one token per word (w0 to w599), saved where CustomTokenizer loads it from.
def _word_tokenizer(directory: Path) -> CustomTokenizer:
    tokenizer = Tokenizer(models.WordLevel({"<unk>": 0} | {f"w{i}": i + 1 for i in range(600)}, unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer.save(str(directory / "tokenizer.json"))
    (directory / "tokenizer_config.json").write_text(json.dumps({"tokenizer_class": "PreTrainedTokenizerFast"}))
    return CustomTokenizer(CustomTokenizerConfig(pretrained_model_name_or_path=str(directory)))


# A run of 40 requests with prompts of 40-49 tokens and 20-29 output tokens, and three classes in equal parts: "short" and
# "long" set lengths of their own, "run" sets none. Whatever builds the requests (2 workers or this process), each one has
# the lengths of its label's class. No two random prompts start with the same 3 words, as they would if two generators
# drew from equally seeded streams.
@pytest.mark.parametrize("data_type, num_workers", [("random", 2), ("synthetic", 2), ("random", 0)])
async def test_request_lengths_follow_the_sampled_class(tmp_path: Path, data_type: str, num_workers: int) -> None:
    ranges = {"run": ((40, 50), (20, 30)), "short": ((10, 20), (5, 10)), "long": ((100, 120), (50, 60))}
    lengths = {
        mode: {"input_distribution": f"floor(Uniform{prompt})", "output_distribution": f"floor(Uniform{output})"}
        for mode, (prompt, output) in ranges.items()
    }
    config = Config.model_validate(
        {
            "data": {"type": data_type, **lengths["run"]},
            "load": {
                "num_workers": num_workers,
                "base_seed": 7,
                "stages": [{"rate": 40, "duration": 1}],
                "traffic_classes": [
                    {"weight": 1, "labels": {"mode": "short"}, "data": lengths["short"]},
                    {"weight": 1, "labels": {"mode": "long"}, "data": lengths["long"]},
                    {"weight": 1, "labels": {"mode": "run"}},
                ],
            },
        }
    )
    tokenizer = _word_tokenizer(tmp_path)
    generator_type = RandomDataGenerator if data_type == "random" else SyntheticDataGenerator
    datagen = generator_type(config.api, config.data, tokenizer, seed=7, total_count=40)
    datagen.class_datagens = traffic_class_datagens(config, datagen, tokenizer, 40)
    collector = MultiprocessRequestMetricCollector()
    async with collector.start():
        await LoadGenerator(datagen, config.load).run(MockModelServerClient(collector, config.api, mock_latency=0))

    metrics = collector.get_metrics()
    assert len(metrics) == 40
    assert {metric.info.labels["mode"] for metric in metrics} == set(ranges)
    starts = set()
    for metric in metrics:
        body = json.loads(metric.request_data)
        words = body["prompt"].split()
        starts.add(tuple(words[:3]))
        prompt, output = ranges[metric.info.labels["mode"]]
        assert prompt[0] <= len(words) < prompt[1] and output[0] <= body["max_tokens"] < output[1], (
            metric.info.labels,
            len(words),
        )
    assert data_type != "random" or len(starts) == 40


# Per-class lengths are rejected, naming the class, where the run does not draw its lengths from input_distribution and
# output_distribution: another data type, a random run on a trace, and synthetic multimodal data.
@pytest.mark.parametrize(
    "data, message",
    [
        ({"type": "shared_prefix", "shared_prefix": {}}, "needs data.type 'random' or 'synthetic', not 'shared_prefix'"),
        ({"type": "random", "trace": {"file": "trace.csv"}}, "cannot be combined with data.trace or data.multimodal"),
        ({"type": "synthetic", "multimodal": {}}, "cannot be combined with data.trace or data.multimodal"),
    ],
)
def test_class_lengths_are_rejected_where_the_run_draws_none(data: Dict[str, object], message: str) -> None:
    classes = [{"weight": 1}, {"weight": 1, "data": {"input_distribution": "100"}}]
    with pytest.raises(ValidationError, match=rf"load.traffic_classes\[1\].data {message}"):
        Config.model_validate({"data": data, "load": {"traffic_classes": classes}})
