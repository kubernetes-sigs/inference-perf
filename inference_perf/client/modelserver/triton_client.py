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
from typing import List, Optional

from inference_perf.client.modelserver.metrics import BaseMetrics
from inference_perf.client.modelserver.openai_client import openAIModelServerClient
from inference_perf.config import APIConfig, APIType, CustomTokenizerConfig, MultiLoRAConfig, WaitFor
from inference_perf.metrics.request_collector import RequestMetricCollector


class TritonModelServerClient(openAIModelServerClient):
    """Triton Inference Server over its KServe v2 HTTP endpoints.

    Uses /v2/health/ready for readiness checks and requires server.model_name
    because KServe v2 routes embed the model name in the URL path and Triton does
    not expose /v1/models.
    """

    readiness_route: Optional[str] = "/v2/health/ready"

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
        cert_path: Optional[str] = None,
        key_path: Optional[str] = None,
        lora_config: Optional[List[MultiLoRAConfig]] = None,
        request_retries: int = 0,
        request_retry_backoff_sec: float = 0.5,
        wait_for: WaitFor = WaitFor.READY,
        readiness_timeout_sec: Optional[float] = None,
    ) -> None:
        if not model_name:
            raise ValueError(
                "server.model_name is required for server.type 'triton': KServe v2 routes put the model name in the URL path"
            )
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

    def get_supported_apis(self) -> List[APIType]:
        return [APIType.KServeV2Infer, APIType.KServeV2Generate]

    def get_prometheus_metric_metadata(self) -> BaseMetrics:
        return BaseMetrics()
