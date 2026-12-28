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

from inference_perf.client.modelserver.openai_client import openAIModelServerClient, OpenAIMetrics
from inference_perf.metrics.request_collector import RequestMetricCollector
from inference_perf.config import APIConfig, APIType, CustomTokenizerConfig, MultiLoRAConfig, WaitFor
from .metrics import GaugeMetric, HistogramMetric, CounterMetric
from typing import List, Optional
import logging

logger = logging.getLogger(__name__)


class SGlangModelServerClient(openAIModelServerClient):
    # /ready answers 503 while loading. Keep the model list for reachability and older servers.
    readiness_route = "/ready"
    readiness_fallback_route = reachable_route = "/v1/models"

    def __init__(
        self,
        metrics_collector: RequestMetricCollector,
        api_config: APIConfig,
        uri: str,
        model_name: Optional[str],
        tokenizer_config: Optional[CustomTokenizerConfig],
        max_tcp_connections: int,
        additional_filters: List[str],
        ignore_eos: bool = True,
        api_key: Optional[str] = None,
        timeout: Optional[float] = None,
        request_retries: int = 0,
        request_retry_backoff_sec: float = 0.5,
        cert_path: Optional[str] = None,
        key_path: Optional[str] = None,
        lora_config: Optional[List[MultiLoRAConfig]] = None,
        wait_for: WaitFor = WaitFor.READY,
        readiness_timeout_sec: Optional[float] = None,
    ) -> None:
        super().__init__(
            metrics_collector,
            api_config,
            uri,
            model_name,
            tokenizer_config,
            max_tcp_connections,
            additional_filters,
            ignore_eos,
            api_key,
            timeout,
            cert_path,
            key_path,
            lora_config=lora_config,
            request_retries=request_retries,
            request_retry_backoff_sec=request_retry_backoff_sec,
            wait_for=wait_for,
            readiness_timeout_sec=readiness_timeout_sec,
        )
        self.metric_filters = [f"model_name='{self.model_name}'", *additional_filters]

    def get_supported_apis(self) -> List[APIType]:
        return [
            APIType.Completion,
            APIType.Chat,
            APIType.Embeddings,
            APIType.SGLangGenerate,
            APIType.AudioTranscription,
            APIType.AudioTranslation,
        ]

    def get_prometheus_metric_metadata(self) -> OpenAIMetrics:
        return OpenAIMetrics(
            filters=self.metric_filters,
            prompt_tokens=CounterMetric("sglang:prompt_tokens_total"),
            output_tokens=CounterMetric("sglang:generation_tokens_total"),
            requests=CounterMetric("sglang:e2e_request_latency_seconds_count"),
            request_latency=HistogramMetric("sglang:e2e_request_latency_seconds"),
            queue_length=GaugeMetric("sglang:num_queue_reqs"),
            time_per_output_token=HistogramMetric("sglang:time_per_output_token_seconds"),
            custom_metrics={
                "time_to_first_token": HistogramMetric("sglang:time_to_first_token_seconds"),
                "inter_token_latency": HistogramMetric("sglang:inter_token_latency_seconds"),
                "kv_cache_usage": GaugeMetric("sglang:token_usage"),
            },
        )
