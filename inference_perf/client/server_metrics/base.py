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
from abc import ABC, abstractmethod
from enum import Enum, auto
from typing import Optional
from pydantic import BaseModel, Field

from inference_perf.client.batch.models import BatchJobRecord
from inference_perf.client.modelserver.metrics import (
    BaseMetrics,
    HistogramResult,
    GaugeResult,
    CounterResult,
)


class StageStatus(Enum):
    COMPLETED = auto()
    FAILED = auto()
    TIMED_OUT = auto()
    INTERRUPTED = auto()
    RUNNING = auto()
    SKIPPED = auto()


class StageRuntimeInfo(BaseModel):
    stage_id: int
    rate: float
    # End of the load window. Stage teardown (draining or cancelling in-flight
    # requests) happens after end_time and is reported in teardown_duration,
    # so metrics windows derived from [start_time, end_time] exclude it.
    end_time: float
    start_time: float
    status: StageStatus
    # The peak level for a concurrency expression, which is also recorded.
    concurrency_level: Optional[int] = None
    concurrency_expression: Optional[str] = None

    # Configured wall-clock duration cap for the stage: run_stage's own `timeout` for
    # standard stages, or TraceSessionReplayLoadStage.max_stage_duration for session stages.
    max_stage_duration: Optional[float] = None

    teardown_duration: Optional[float] = None
    # Requests generated for the stage but never dispatched to the model
    # server because the stage ended first; > 0 marks a truncated stage.
    dropped_requests: Optional[int] = None
    # False when the queue could not count every dropped request, which makes dropped_requests a lower bound.
    dropped_requests_exact: Optional[bool] = None
    # Stage seconds at which a stop condition over measured terms held and ended
    # the stage before its deadline; None when the stage ran to the deadline.
    stop_condition_met_at: Optional[float] = None
    # The stop condition that held at stop_condition_met_at: a stop_conditions entry's
    # name, or "stop_condition" for a stage with a single one. None when none held.
    stop_condition_met_by: Optional[str] = None
    # The readings of the terms the stop condition read when it held, as logged; empty when none held.
    stop_condition_values_when_met: dict[str, float] = Field(default_factory=dict)
    # Why the stage ended, as inference_perf_stage_stops_total counts it: the stop condition that held,
    # "duration" for a time-bounded stage that ran to its deadline, or the lowercase status of a stage
    # that ended abnormally. None when nothing it was configured with ended it (a request, batch or
    # session count, a replayed trace, a corpus that ran out).
    stop_reason: Optional[str] = None
    # Session-replay stages only: sessions still active (dispatched but not finished) or
    # pending (never dispatched) when the stage ended.
    sessions_not_completed_active: int = 0
    sessions_not_completed_pending: int = 0
    # The `duration` configured for this stage, when it was bounded by time instead of by
    # session count. Compare against end_time - start_time to see whether the stage ran
    # the full window or stopped early because the corpus ran out.
    duration: Optional[float] = None
    # Batch stages only: the stage's batch jobs, in the order the stage lists them.
    batches: list[BatchJobRecord] = []
    # The stage was configured with warmup: true, so the reports leave its requests out.
    warmup: bool = False


class PerfRuntimeParameters:
    def __init__(
        self,
        start_time: float,
        duration: float,
        model_server_metrics: BaseMetrics,
        stages: dict[int, StageRuntimeInfo],
    ) -> None:
        self.start_time = start_time
        self.duration = duration
        self.stages = stages
        self.model_server_metrics = model_server_metrics


class ModelServerMetrics(BaseModel):
    # A field the server does not declare is never queried, so every default is missing
    # (None value fields) instead of a real-looking zero (#1086).

    # --- Common to every real model server; defaulted so a client that declares no metrics
    # (e.g. the mock client's empty BaseMetrics) still validates ---
    # prompt/output tokens are a counter on vllm/sglang but a histogram on tgi; only avg/per_second are read.
    # A failed Prometheus query is reported as missing inside the result (None
    # value fields) instead of a real-looking zero (#822).
    prompt_tokens: CounterResult | HistogramResult = Field(default_factory=CounterResult.missing)
    output_tokens: CounterResult | HistogramResult = Field(default_factory=CounterResult.missing)
    requests: CounterResult = Field(default_factory=CounterResult.missing)
    request_latency: HistogramResult = Field(default_factory=HistogramResult.missing)
    queue_length: GaugeResult = Field(default_factory=GaugeResult.missing)
    time_per_output_token: HistogramResult = Field(default_factory=HistogramResult.missing)

    # --- Server-specific: optional (only some model servers expose these) ---
    # Latency
    time_to_first_token: HistogramResult = Field(default_factory=HistogramResult.missing)
    inter_token_latency: HistogramResult = Field(default_factory=HistogramResult.missing)

    # Gauges
    num_requests_running: GaugeResult = Field(default_factory=GaugeResult.missing)
    kv_cache_usage: GaugeResult = Field(default_factory=GaugeResult.missing)

    # Tally counters: only the windowed total (.total) is read.
    num_requests_swapped: CounterResult = Field(default_factory=CounterResult.missing)
    num_preemptions_total: CounterResult = Field(default_factory=CounterResult.missing)
    prefix_cache_hits: CounterResult = Field(default_factory=CounterResult.missing)
    prefix_cache_queries: CounterResult = Field(default_factory=CounterResult.missing)
    request_success_count: CounterResult = Field(default_factory=CounterResult.missing)
    prompt_tokens_cached: CounterResult = Field(default_factory=CounterResult.missing)
    external_prefix_cache_hits: CounterResult = Field(default_factory=CounterResult.missing)
    external_prefix_cache_queries: CounterResult = Field(default_factory=CounterResult.missing)
    mm_cache_hits: CounterResult = Field(default_factory=CounterResult.missing)
    mm_cache_queries: CounterResult = Field(default_factory=CounterResult.missing)
    corrupted_requests: CounterResult = Field(default_factory=CounterResult.missing)

    # Request lifecycle histograms
    request_queue_time: HistogramResult = Field(default_factory=HistogramResult.missing)
    request_inference_time: HistogramResult = Field(default_factory=HistogramResult.missing)
    request_prefill_time: HistogramResult = Field(default_factory=HistogramResult.missing)
    request_decode_time: HistogramResult = Field(default_factory=HistogramResult.missing)
    request_prompt_tokens: HistogramResult = Field(default_factory=HistogramResult.missing)
    request_generation_tokens: HistogramResult = Field(default_factory=HistogramResult.missing)
    request_max_num_generation_tokens: HistogramResult = Field(default_factory=HistogramResult.missing)
    request_params_n: HistogramResult = Field(default_factory=HistogramResult.missing)
    request_params_max_tokens: HistogramResult = Field(default_factory=HistogramResult.missing)
    iteration_tokens: HistogramResult = Field(default_factory=HistogramResult.missing)

    # KV block stats
    request_prefill_kv_computed_tokens: HistogramResult = Field(default_factory=HistogramResult.missing)
    kv_block_idle_before_evict: HistogramResult = Field(default_factory=HistogramResult.missing)
    kv_block_lifetime: HistogramResult = Field(default_factory=HistogramResult.missing)
    kv_block_reuse_gap: HistogramResult = Field(default_factory=HistogramResult.missing)


class ServerMetricsClient(ABC):
    @abstractmethod
    def __init__(self) -> None:
        pass

    @abstractmethod
    def collect_metrics_summary(self, runtime_parameters: PerfRuntimeParameters) -> Optional[ModelServerMetrics]:
        raise NotImplementedError

    @abstractmethod
    def collect_metrics_for_stage(
        self, runtime_parameters: PerfRuntimeParameters, stage_id: int
    ) -> Optional[ModelServerMetrics]:
        raise NotImplementedError

    @abstractmethod
    def wait(self) -> None:
        raise NotImplementedError
