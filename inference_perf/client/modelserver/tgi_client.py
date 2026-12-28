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


class TGImodelServerClient(openAIModelServerClient):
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
        self.metric_filters = additional_filters
        # server.ignore_eos defaults to true, and TGI's native routes have no such parameter.
        if ignore_eos and api_config.type == APIType.TGIGenerate:
            logger.warning(
                "server.ignore_eos is set, but TGI's /generate has no option to generate past the end-of-sequence token: "
                "a response can stop before its max tokens (parameters.max_new_tokens)"
            )
        if ignore_eos and api_config.type == APIType.KServeV2Infer:
            logger.warning(
                "server.ignore_eos is set, but KServe v2 /infer has no standard ignore_eos parameter: "
                "pass server-specific parameters under api.kserve_v2_infer.parameters if supported"
            )

    def get_supported_apis(self) -> List[APIType]:
        return [APIType.Completion, APIType.Chat, APIType.TGIGenerate, APIType.KServeV2Infer]

    def get_prometheus_metric_metadata(self) -> OpenAIMetrics:
        return OpenAIMetrics(
            filters=self.metric_filters,
            prompt_tokens=HistogramMetric("tgi_request_input_length"),
            output_tokens=HistogramMetric("tgi_request_generated_tokens"),
            requests=CounterMetric("tgi_request_success"),
            request_latency=HistogramMetric("tgi_request_duration"),
            queue_length=GaugeMetric("tgi_queue_size"),
            time_per_output_token=HistogramMetric("tgi_request_mean_time_per_token_duration"),
        )
