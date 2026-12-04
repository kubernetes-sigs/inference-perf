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
"""Shared component builders for distributed coordinator and worker processes.

Kept free of gRPC imports so callers can build tokenizers, clients, datagens,
and storage clients without touching gRPC C-core threads.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from typing import Callable, Optional

from prometheus_client import CollectorRegistry

from inference_perf.client.filestorage import (
    GoogleCloudStorageClient,
    LocalStorageClient,
    SimpleStorageServiceClient,
    StorageClient,
)
from inference_perf.client.modelserver import (
    MockModelServerClient,
    ModelServerClient,
    SGlangModelServerClient,
    vLLMModelServerClient,
)
from inference_perf.client.modelserver.ollama_client import OllamaModelServerClient
from inference_perf.client.modelserver.tgi_client import TGImodelServerClient
from inference_perf.client.server_metrics.base import ServerMetricsClient
from inference_perf.client.server_metrics.prometheus_client import (
    GoogleManagedPrometheusMetricsClient,
    PrometheusMetricsClient,
)
from inference_perf.config import (
    APIType,
    BatchLoadStage,
    ConcurrentLoadStage,
    Config,
    DataGenType,
    LoadType,
    MetricsClientType,
    ModelServerType,
    RuntimeMetricsConfig,
    StandardLoadStage,
    TraceSessionReplayLoadStage,
    WaitFor,
)
from inference_perf.datagen import (
    BillsumConversationsDataGenerator,
    CNNDailyMailDataGenerator,
    ConversationReplayDataGenerator,
    HFShareGPTDataGenerator,
    InfinityInstructDataGenerator,
    MockDataGenerator,
    MultimodalDataGenerator,
    OTelTraceReplayDataGenerator,
    RandomDataGenerator,
    SharedPrefixDataGenerator,
    SyntheticAgenticDataGenerator,
    SyntheticDataGenerator,
    TraceLabTraceReplayDataGenerator,
    VisionArenaDataGenerator,
    WekaTraceReplayDataGenerator,
)
from inference_perf.datagen.base import BaseGenerator
from inference_perf.metrics.request_collector import RequestMetricCollector
from inference_perf.observability.metrics.prometheus import PrometheusMetricsServer
from inference_perf.utils import CustomTokenizer

logger = logging.getLogger(__name__)


def start_runtime_metrics_server(
    registry: CollectorRegistry,
    metrics_config: Optional[RuntimeMetricsConfig],
    *,
    addr: str = "0.0.0.0",
) -> Optional[PrometheusMetricsServer]:
    """Start a Prometheus HTTP server when configured, logging bind errors without failing the run."""
    if metrics_config is None:
        return None
    server = PrometheusMetricsServer(registry, port=metrics_config.port, addr=addr)
    try:
        server.start()
        logger.info("Runtime metrics served at http://%s:%d/metrics", addr, server.bound_port)
        return server
    except OSError as exc:
        logger.error(
            "Could not start the runtime metrics endpoint on port %d: %s. The run continues without it. "
            "Set observability.metrics.port to choose another port.",
            metrics_config.port,
            exc,
        )
        return None


async def linger_runtime_metrics_async(
    server: Optional[PrometheusMetricsServer],
    linger_seconds: float,
    run_end_mono: float,
    *,
    mono_fn: Callable[[], float] = time.perf_counter,
) -> None:
    """Keep the runtime metrics endpoint up until ``linger_seconds`` after ``run_end_mono``, then stop it."""
    if server is None:
        return
    try:
        remaining = (run_end_mono + linger_seconds) - mono_fn()
        if remaining > 0:
            await asyncio.sleep(remaining)
    except asyncio.CancelledError:
        pass
    finally:
        server.stop()


def max_stage_requests(config: Config) -> int:
    """Maximum requests any single stage in ``config`` draws from the data generator."""
    max_requests = 0
    for stage in config.load.stages:
        if isinstance(stage, StandardLoadStage):
            max_requests = max(max_requests, stage.expected_requests)
        elif isinstance(stage, ConcurrentLoadStage):
            max_requests = max(max_requests, stage.num_requests)
        elif isinstance(stage, BatchLoadStage):
            max_requests = max(max_requests, sum(job.batch_size for job in stage.batches))
    return max_requests


def build_storage_clients(config: Config) -> list[StorageClient]:
    """Instantiate configured report storage backends."""
    clients: list[StorageClient] = []
    if config.storage is None:
        return clients
    if config.storage.local_storage:
        clients.append(LocalStorageClient(config=config.storage.local_storage))
    if config.storage.google_cloud_storage:
        clients.append(GoogleCloudStorageClient(config=config.storage.google_cloud_storage))
    if config.storage.simple_storage_service:
        clients.append(SimpleStorageServiceClient(config=config.storage.simple_storage_service))
    return clients


def build_server_metrics_client(config: Config) -> Optional[ServerMetricsClient]:
    """Instantiate the server-side Prometheus metrics client (coordinator only)."""
    if config.metrics is None:
        return None
    if config.metrics.type == MetricsClientType.PROMETHEUS and config.metrics.prometheus:
        if config.metrics.prometheus.google_managed:
            return GoogleManagedPrometheusMetricsClient(config.metrics.prometheus)
        return PrometheusMetricsClient(config=config.metrics.prometheus)
    return None


def build_tokenizer(config: Config) -> Optional[CustomTokenizer]:
    """Instantiate the tokenizer when explicitly configured."""
    if config.tokenizer and config.tokenizer.pretrained_model_name_or_path:
        return CustomTokenizer(config.tokenizer)
    return None


def build_model_server_client(
    config: Config,
    collector: RequestMetricCollector,
    *,
    api_key_override: Optional[str] = None,
    wait_for_override: Optional[WaitFor] = None,
    mock_latency: float = 0.0,
) -> tuple[ModelServerClient, Optional[CustomTokenizer]]:
    """Build the configured ``ModelServerClient`` and return any resolved tokenizer."""
    if config.server is None:
        raise ValueError("model server client config missing")

    tokenizer: Optional[CustomTokenizer] = None
    api_key = (
        api_key_override
        if api_key_override is not None
        else (config.server.api_key.get_secret_value() if config.server.api_key else None)
    )
    wait_for = wait_for_override if wait_for_override is not None else config.server.wait_for
    additional_filters = config.metrics.prometheus.filters if config.metrics and config.metrics.prometheus else []

    client: ModelServerClient
    if config.server.type == ModelServerType.VLLM:
        vllm_client = vLLMModelServerClient(
            collector,
            api_config=config.api,
            uri=config.server.base_url,
            model_name=config.server.model_name,
            tokenizer_config=config.tokenizer,
            ignore_eos=config.server.ignore_eos,
            max_tcp_connections=config.load.worker_max_tcp_connections,
            additional_filters=additional_filters,
            api_key=api_key,
            timeout=config.load.request_timeout,
            request_retries=config.load.request_retries,
            request_retry_backoff_sec=config.load.request_retry_backoff_sec,
            cert_path=config.server.cert_path,
            key_path=config.server.key_path,
            lora_config=config.load.lora_traffic_split,
            wait_for=wait_for,
            readiness_timeout_sec=config.server.wait_timeout,
        )
        tokenizer = vllm_client.tokenizer
        client = vllm_client
    elif config.server.type == ModelServerType.SGLANG:
        sglang_client = SGlangModelServerClient(
            collector,
            api_config=config.api,
            uri=config.server.base_url,
            model_name=config.server.model_name,
            tokenizer_config=config.tokenizer,
            ignore_eos=config.server.ignore_eos,
            max_tcp_connections=config.load.worker_max_tcp_connections,
            additional_filters=additional_filters,
            api_key=api_key,
            timeout=config.load.request_timeout,
            request_retries=config.load.request_retries,
            request_retry_backoff_sec=config.load.request_retry_backoff_sec,
            cert_path=config.server.cert_path,
            key_path=config.server.key_path,
            lora_config=config.load.lora_traffic_split,
            wait_for=wait_for,
            readiness_timeout_sec=config.server.wait_timeout,
        )
        tokenizer = sglang_client.tokenizer
        client = sglang_client
    elif config.server.type == ModelServerType.TGI:
        tgi_client = TGImodelServerClient(
            collector,
            api_config=config.api,
            uri=config.server.base_url,
            model_name=config.server.model_name,
            tokenizer_config=config.tokenizer,
            ignore_eos=config.server.ignore_eos,
            max_tcp_connections=config.load.worker_max_tcp_connections,
            additional_filters=additional_filters,
            api_key=api_key,
            timeout=config.load.request_timeout,
            request_retries=config.load.request_retries,
            request_retry_backoff_sec=config.load.request_retry_backoff_sec,
            cert_path=config.server.cert_path,
            key_path=config.server.key_path,
            lora_config=config.load.lora_traffic_split,
            wait_for=wait_for,
            readiness_timeout_sec=config.server.wait_timeout,
        )
        tokenizer = tgi_client.tokenizer
        client = tgi_client
    elif config.server.type == ModelServerType.OLLAMA:
        ollama_client = OllamaModelServerClient(
            collector,
            api_config=config.api,
            uri=config.server.base_url,
            model_name=config.server.model_name,
            tokenizer_config=config.tokenizer,
            ignore_eos=config.server.ignore_eos,
            max_tcp_connections=config.load.worker_max_tcp_connections,
            additional_filters=additional_filters,
            api_key=api_key,
            timeout=config.load.request_timeout,
            request_retries=config.load.request_retries,
            request_retry_backoff_sec=config.load.request_retry_backoff_sec,
            cert_path=config.server.cert_path,
            key_path=config.server.key_path,
            lora_config=config.load.lora_traffic_split,
            wait_for=wait_for,
            readiness_timeout_sec=config.server.wait_timeout,
        )
        tokenizer = ollama_client.tokenizer
        client = ollama_client
    elif config.server.type == ModelServerType.MOCK:
        tokenizer = build_tokenizer(config)
        mock_client = MockModelServerClient(
            collector,
            api_config=config.api,
            timeout=config.load.request_timeout,
            mock_latency=mock_latency,
            request_retries=config.load.request_retries,
            request_retry_backoff_sec=config.load.request_retry_backoff_sec,
        )
        if mock_client.tokenizer is not None:
            tokenizer = mock_client.tokenizer
        client = mock_client
    else:
        raise ValueError(f"Unsupported server type: {config.server.type}")

    return client, tokenizer


def build_datagen(config: Config, tokenizer: Optional[CustomTokenizer]) -> BaseGenerator:
    """Instantiate the configured data or session generator for in-process execution."""
    data = config.data
    requires_tokenizer = {
        DataGenType.ShareGPT,
        DataGenType.Synthetic,
        DataGenType.Random,
        DataGenType.CNNDailyMail,
        DataGenType.InfinityInstruct,
        DataGenType.BillsumConversations,
        DataGenType.OTelTraceReplay,
        DataGenType.WekaTraceReplay,
        DataGenType.TraceLabTraceReplay,
        DataGenType.SyntheticAgentic,
        DataGenType.ConversationReplay,
    }
    if data.type in requires_tokenizer and tokenizer is None:
        raise ValueError(
            f"{data.type.value} data generator requires a configured tokenizer. "
            "Set tokenizer.pretrained_model_name_or_path in the config."
        )

    sample_count: Optional[int] = None
    if data.type in (DataGenType.Synthetic, DataGenType.Random) and data.trace is None:
        if data.input_distribution is None:
            raise ValueError(f"{data.type.value} data generator requires 'input_distribution'")
        if data.output_distribution is None and config.api.type not in (APIType.Embeddings, APIType.Rerank):
            raise ValueError(f"{data.type.value} data generator requires 'output_distribution'")
        sample_count = max_stage_requests(config) + 1

    if data.type == DataGenType.ShareGPT:
        return HFShareGPTDataGenerator(config.api, data, tokenizer)
    if data.type == DataGenType.CNNDailyMail:
        return CNNDailyMailDataGenerator(config.api, data, tokenizer)
    if data.type == DataGenType.Synthetic:
        if data.multimodal:
            return MultimodalDataGenerator(config.api, data, tokenizer, seed=config.load.base_seed)
        return SyntheticDataGenerator(config.api, data, tokenizer, seed=config.load.base_seed, total_count=sample_count)
    if data.type == DataGenType.Random:
        return RandomDataGenerator(config.api, data, tokenizer, seed=config.load.base_seed, total_count=sample_count)
    if data.type == DataGenType.SharedPrefix:
        if data.shared_prefix is None:
            raise ValueError("shared_prefix data generator requires 'shared_prefix' config")
        return SharedPrefixDataGenerator(config.api, data, tokenizer)
    if data.type == DataGenType.ConversationReplay:
        if data.conversation_replay is None:
            raise ValueError("conversation_replay data generator requires 'conversation_replay' config")
        return ConversationReplayDataGenerator(config.api, data, tokenizer)
    if data.type == DataGenType.InfinityInstruct:
        return InfinityInstructDataGenerator(config.api, data, tokenizer)
    if data.type == DataGenType.BillsumConversations:
        return BillsumConversationsDataGenerator(config.api, data, tokenizer)
    if data.type == DataGenType.VisionArena:
        if data.visionarena is None:
            raise ValueError("visionarena data generator requires 'visionarena' config")
        return VisionArenaDataGenerator(config.api, data, tokenizer)
    if data.type == DataGenType.OTelTraceReplay:
        return OTelTraceReplayDataGenerator(config.api, data, tokenizer, None, config.load.base_seed, num_workers=1)
    if data.type == DataGenType.WekaTraceReplay:
        return WekaTraceReplayDataGenerator(config.api, data, tokenizer, None, config.load.base_seed, num_workers=1)
    if data.type == DataGenType.TraceLabTraceReplay:
        return TraceLabTraceReplayDataGenerator(config.api, data, tokenizer, None, config.load.base_seed, num_workers=1)
    if data.type == DataGenType.SyntheticAgentic:
        return SyntheticAgenticDataGenerator(config.api, data, tokenizer, None, config.load.base_seed, num_workers=1)
    return MockDataGenerator(config.api, data, tokenizer)


def is_session_replay_data(data_type: DataGenType) -> bool:
    """True when ``data_type`` produces a ``SessionGenerator``."""
    return data_type in (
        DataGenType.OTelTraceReplay,
        DataGenType.WekaTraceReplay,
        DataGenType.TraceLabTraceReplay,
        DataGenType.SyntheticAgentic,
    )


def serialize_resolved_config(config: Config) -> str:
    """Serialize a coordinator-resolved ``Config`` for workers without masked secret placeholders.

    ``SecretStr`` fields (``server.api_key``) are omitted here and sent in
    ``RegisterAck.api_key`` instead so Pydantic's placeholder-credential check
    never rejects the worker payload. Default ``load.type`` is omitted when any
    stage sets a rate expression or ``request_interval``.
    """
    dumped = config.model_dump(mode="json")
    server = dumped.get("server")
    if isinstance(server, dict):
        server.pop("api_key", None)
    load = dumped.get("load")
    if isinstance(load, dict):
        stages = load.get("stages") or []
        if any(
            isinstance(stage, dict) and (isinstance(stage.get("rate"), str) or stage.get("request_interval") is not None)
            for stage in stages
        ):
            load.pop("type", None)
    return json.dumps(dumped, sort_keys=True)


def deserialize_resolved_config(raw_json: str) -> Config:
    """Reconstruct ``Config`` on a worker from ``serialize_resolved_config`` output."""
    dumped = json.loads(raw_json)
    if not isinstance(dumped, dict):
        raise ValueError("Resolved config JSON must decode to a mapping.")
    load = dumped.get("load")
    if isinstance(load, dict) and isinstance(load.get("stages"), list):
        load_type = load.get("type")
        raw_stages = load["stages"]
        if load_type == LoadType.TRACE_SESSION_REPLAY.value:
            load["stages"] = [TraceSessionReplayLoadStage.model_validate(s) for s in raw_stages]
        elif load_type == LoadType.CONCURRENT.value:
            load["stages"] = [ConcurrentLoadStage.model_validate(s) for s in raw_stages]
        elif load_type == LoadType.BATCH.value:
            load["stages"] = [BatchLoadStage.model_validate(s) for s in raw_stages]
        else:
            load["stages"] = [StandardLoadStage.model_validate(s) for s in raw_stages]
    return Config.model_validate(dumped)
