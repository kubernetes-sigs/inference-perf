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
import logging
from typing import Annotated, Dict, List, Optional

from inference_perf.config.common import StrictBaseModel
from pydantic import Field, StringConstraints, field_validator, model_validator

logger = logging.getLogger(__name__)


class PerRequestFieldsConfig(StrictBaseModel):
    request: bool = Field(default=True, description="Include the raw request payload in per-request report entries.")
    response: bool = Field(default=True, description="Include the raw response payload in per-request report entries.")
    info: bool = Field(default=True, description="Include response metadata in per-request report entries.")
    response_chunks: bool = Field(
        default=True,
        description="Include raw streamed chunks, including text, reasoning and tool arguments, in per-request metadata.",
    )
    computed_metrics: bool = Field(
        default=False, description="Include computed per-request latency and token metrics in report entries."
    )


class RequestLifecycleMetricsReportConfig(StrictBaseModel):
    summary: Optional[bool] = Field(default=True, description="Generate a summary report across the whole run.")
    per_stage: Optional[bool] = Field(default=True, description="Generate a report for each load stage.")
    per_request: Optional[bool] = Field(default=False, description="Generate a report with per-request details.")
    per_request_fields: PerRequestFieldsConfig = Field(
        default_factory=PerRequestFieldsConfig, description="Select raw and computed fields included in per-request entries."
    )
    per_adapter: Optional[bool] = Field(default=True, description="Generate a report for each LoRA adapter.")
    per_adapter_stage: Optional[bool] = Field(
        default=False, description="Generate a report for each LoRA adapter within each load stage."
    )
    percentiles: List[Annotated[float, Field(ge=0, le=100, allow_inf_nan=False)]] = Field(
        default=[0.1, 1, 5, 10, 25, 50, 75, 90, 95, 99, 99.9],
        description="Percentiles reported for each metric, each from 0 to 100.",
    )
    use_server_output_tokens: bool = Field(
        default=False,
        description="Use the server-reported output token counts in metrics instead of tokenizing the response text.",
    )
    max_error_messages: int = Field(
        default=100,
        description="Cap on the number of distinct example error messages retained per error label in the failure "
        "report, and per substitution entry.",
    )


class PrometheusMetricsReportConfig(StrictBaseModel):
    summary: Optional[bool] = Field(default=True, description="Generate a summary report across the whole run.")
    per_stage: Optional[bool] = Field(default=False, description="Generate a report for each load stage.")
    raw_time_series: bool = Field(default=False, description="Export timestamped Prometheus series for the run.")
    raw_time_series_interval: Optional[float] = Field(
        default=None, gt=0, allow_inf_nan=False, description="Range-query step in seconds; defaults to the scrape interval."
    )
    runtime_metric_filters: Optional[List[Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]]] = Field(
        default=None,
        min_length=1,
        description="PromQL label matchers identifying the runner's scrape target. Omit to export only model-server series.",
    )

    @model_validator(mode="after")
    def _warn_when_time_series_options_are_ignored(self) -> "PrometheusMetricsReportConfig":
        """Say so when the two sub-options cannot take effect, instead of dropping them silently.

        They stay valid while ``raw_time_series`` is off so a config file can
        carry them and a CLI flag such as ``--report.prometheus.raw_time_series
        false`` can turn the export off for one run.
        """
        _warn_ignored_time_series_options(self)
        return self


def _warn_ignored_time_series_options(config: PrometheusMetricsReportConfig) -> None:
    if config.raw_time_series:
        return
    ignored = []
    if config.raw_time_series_interval is not None:
        ignored.append("raw_time_series_interval")
    if config.runtime_metric_filters is not None:
        ignored.append("runtime_metric_filters")
    if ignored:
        logger.warning("report.prometheus.raw_time_series is off; ignoring %s", ", ".join(ignored))


class SessionLifecycleReportConfig(StrictBaseModel):
    summary: Optional[bool] = Field(default=True, description="Generate a summary report across the whole run.")
    per_stage: Optional[bool] = Field(default=True, description="Generate a report for each load stage.")
    per_session: Optional[bool] = Field(default=False, description="Generate a report with per-session details.")


class BatchLifecycleReportConfig(StrictBaseModel):
    summary: bool = Field(default=True, description="Generate a summary report across the whole run.")
    per_stage: bool = Field(default=True, description="Generate a report for each load stage.")
    per_batch: bool = Field(default=True, description="Generate a report with per-batch details.")


GOODPUT_CONSTRAINT_KEYS = ("ttft", "tpot", "itl", "ntpot", "request_latency")


class GoodputConfig(StrictBaseModel):
    constraints: Dict[str, Annotated[float, Field(gt=0, allow_inf_nan=False)]] = Field(
        default={},
        description="SLO thresholds in seconds that a request must meet to count as good."
        " Keys: 'ttft', 'tpot', 'itl', 'ntpot', 'request_latency'.",
    )

    @field_validator("constraints")
    @classmethod
    def _known_keys(cls, constraints: Dict[str, float]) -> Dict[str, float]:
        # An unknown key would match no request metric, so every request would count as good.
        unknown = sorted(set(constraints) - set(GOODPUT_CONSTRAINT_KEYS))
        if unknown:
            raise ValueError(
                f"unknown goodput constraint key(s) {unknown}; valid keys are {', '.join(GOODPUT_CONSTRAINT_KEYS)}"
            )
        return constraints


class ReportConfig(StrictBaseModel):
    request_lifecycle: RequestLifecycleMetricsReportConfig = Field(
        default=RequestLifecycleMetricsReportConfig(),
        description="Reports on client-observed request metrics (latency, throughput, tokens).",
    )
    prometheus: Optional[PrometheusMetricsReportConfig] = Field(
        default=PrometheusMetricsReportConfig(), description="Reports on server-side metrics collected via Prometheus."
    )
    session_lifecycle: SessionLifecycleReportConfig = Field(
        default=SessionLifecycleReportConfig(), description="Reports on session metrics for multi-turn benchmarks."
    )
    batch_lifecycle: BatchLifecycleReportConfig = Field(
        default=BatchLifecycleReportConfig(), description="Reports on the batches of a batch run (load.type batch)."
    )
    goodput: Optional[GoodputConfig] = Field(
        default=None, description="Goodput reporting: the share of requests meeting the configured SLOs."
    )
    stack_record: Optional["StackRecordReportConfig"] = Field(
        default=None,
        description="Optional StackRecord capture powered by llmd-benchmark-report.",
    )
    metric_time_series: Optional["MetricTimeSeriesReportConfig"] = Field(
        default=None,
        description="Optional MetricTimeSeries Parquet collection driven by StackRecord discovery.",
    )

    @model_validator(mode="after")
    def _validate_metric_time_series_requires_stack_record(self) -> "ReportConfig":
        if self.metric_time_series is not None and self.metric_time_series.enabled:
            if self.stack_record is None or not self.stack_record.enabled:
                raise ValueError("report.metric_time_series.enabled requires report.stack_record.enabled: true")
        return self


class StackRecordReportConfig(StrictBaseModel):
    enabled: bool = Field(
        default=False,
        description="Capture a privacy-scrubbed StackRecord (from llmd-benchmark-report) alongside benchmark reports.",
    )
    scrub: bool = Field(
        default=True,
        description="Apply the default privacy scrub policy before writing stack-record.json.",
    )


class MetricTimeSeriesReportConfig(StrictBaseModel):
    enabled: bool = Field(
        default=False,
        description="Scrape discovered /metrics endpoints and provider hardware telemetry into a MetricTimeSeries Parquet artifact.",
    )
    interval_seconds: float = Field(
        default=5.0,
        gt=0.0,
        description="Scrape interval in seconds for live /metrics polling (hardware providers may clamp to their native cadence).",
    )


ReportConfig.model_rebuild()
