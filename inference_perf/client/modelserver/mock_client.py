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

from inference_perf.metrics.request_collector import RequestMetricCollector
from typing import List, Optional
from inference_perf.config import APIConfig, APIType
from inference_perf.apis import (
    InferenceAPIData,
    InferenceInfo,
    RequestLifecycleMetric,
    ErrorResponseInfo,
    UnaryResponseMetrics,
)
from inference_perf.payloads import RequestMetrics, Text
from .base import ModelServerClient
from .metrics import BaseMetrics
from inference_perf.apis.base import stage_teardown_cancelled_error
from inference_perf.apis.request_body import build_request_body
import asyncio
import json
import time
import logging

logger = logging.getLogger(__name__)


class MockModelServerClient(ModelServerClient):
    def __init__(
        self,
        metrics_collector: RequestMetricCollector,
        api_config: APIConfig,
        timeout: Optional[float] = None,
        mock_latency: float = 1,
        request_retries: int = 0,
        request_retry_backoff_sec: float = 0.5,
        response_metrics: Optional[UnaryResponseMetrics] = None,
    ) -> None:
        # Accepted for signature parity with the real clients; the mock never makes a
        # network call, so there is no transport fault to retry.
        super().__init__(
            api_config,
            timeout,
            request_retries=request_retries,
            request_retry_backoff_sec=request_retry_backoff_sec,
        )
        self.metrics_collector = metrics_collector
        self.mock_latency = mock_latency
        # What every successful request reports as its response. A test passes one
        # carrying media to drive the output media path with no real endpoint.
        self.response_metrics = response_metrics or UnaryResponseMetrics(output_tokens=0)
        self.tokenizer = None

    def _recorded_info(
        self,
        data: InferenceAPIData,
        lora_adapter: Optional[str],
        response_metrics: Optional[UnaryResponseMetrics] = None,
        info: Optional[InferenceInfo] = None,
    ) -> InferenceInfo:
        """The InferenceInfo a recorded metric carries.

        Carries the request's labels and graph event, as the real clients report them.
        Starts from ``info`` when the request's data returned one, as the real clients do.
        """
        if info is None:
            info = InferenceInfo(request_metrics=RequestMetrics(text=Text(input_tokens=0)))
        info.response_metrics = response_metrics
        info.lora_adapter = lora_adapter
        if data.labels:
            info.labels = data.labels
        if data.graph_event_id:
            info.graph_event_id = data.graph_event_id
        return info

    async def process_request(
        self, data: InferenceAPIData, stage_id: int, scheduled_time: float, lora_adapter: Optional[str] = None
    ) -> None:
        logger.debug("Processing mock request for stage %d", stage_id)
        effective_model_name = lora_adapter if lora_adapter else "mock_model"
        # Built before the simulated latency and outside the try block, as the real client
        # builds it before sending. Session data waits here for its session's turn and
        # holds it until on_completion or process_failure below, so a session's turns run
        # one at a time. A request cancelled while it waits is not recorded and holds no
        # turn; one cancelled later gives its turn back when the worker finishes its task
        # (on_request_finished). The clock starts once the body is built, so the wait for
        # a turn is not reported as latency.
        payload = await build_request_body(
            data,
            self.api_config,
            model_name=effective_model_name,
            max_tokens=3,
            ignore_eos=False,
            streaming=False,
        )
        request_data = json.dumps(payload)
        # Recorded on every outcome, so the reports can tie the request to its session.
        session_id = data.session_id if isinstance(data.session_id, str) else None
        request_session_id = data.request_session_id if isinstance(data.request_session_id, str) else None
        start = time.perf_counter()
        try:
            if self.timeout and self.timeout < self.mock_latency:
                await asyncio.sleep(self.timeout)
                raise asyncio.exceptions.TimeoutError()
            if self.mock_latency > 0:
                await asyncio.sleep(self.mock_latency)
            end_time = time.perf_counter()

            info = self._recorded_info(data, lora_adapter, self.response_metrics.model_copy(deep=True))
            data.on_completion(info)
            self.metrics_collector.record_metric(
                RequestLifecycleMetric(
                    stage_id=stage_id,
                    session_id=session_id,
                    request_session_id=request_session_id,
                    request_data=request_data,
                    info=info,
                    error=None,
                    start_time=start,
                    end_time=end_time,
                    scheduled_time=scheduled_time,
                )
            )
        except asyncio.CancelledError:
            # Cancelled at stage teardown while in flight: record it, as the real
            # client does, then let the cancellation through.
            self.metrics_collector.record_metric(
                RequestLifecycleMetric(
                    stage_id=stage_id,
                    session_id=session_id,
                    request_session_id=request_session_id,
                    request_data=request_data,
                    info=self._recorded_info(data, lora_adapter),
                    error=stage_teardown_cancelled_error(),
                    start_time=start,
                    end_time=time.perf_counter(),
                    scheduled_time=scheduled_time,
                )
            )
            raise
        except asyncio.exceptions.TimeoutError as e:
            end_time = time.perf_counter()
            logger.debug("Request timedout after %f seconds", self.timeout)
            # Tell the request it failed and record the info it returns, as the real
            # client does. Session data gives up its session's turn here.
            failure_info = await data.process_failure(
                response=None,
                config=self.api_config,
                tokenizer=self.tokenizer,
                exception=e,
                lora_adapter=lora_adapter,
            )
            self.metrics_collector.record_metric(
                RequestLifecycleMetric(
                    stage_id=stage_id,
                    session_id=session_id,
                    request_session_id=request_session_id,
                    request_data=request_data,
                    info=self._recorded_info(data, lora_adapter, UnaryResponseMetrics(output_tokens=0), failure_info),
                    error=ErrorResponseInfo(
                        error_msg=str(e),
                        error_type=type(e).__name__,
                    ),
                    start_time=start,
                    end_time=end_time,
                    scheduled_time=scheduled_time,
                )
            )

    def get_supported_apis(self) -> List[APIType]:
        return [
            APIType.Completion,
            APIType.Chat,
            APIType.AnthropicMessages,
            APIType.Responses,
            APIType.Embeddings,
            APIType.Rerank,
            APIType.SGLangGenerate,
            APIType.OllamaGenerate,
            APIType.OllamaChat,
            APIType.AudioTranscription,
            APIType.AudioTranslation,
            APIType.VLLMGenerate,
            APIType.VLLMGenerativeScoring,
            APIType.TGIGenerate,
            APIType.Pooling,
            APIType.KServeV2Infer,
            APIType.KServeV2Generate,
        ]

    def get_prometheus_metric_metadata(self) -> BaseMetrics:
        return BaseMetrics()
