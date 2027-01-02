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
import math
import re
import time
from typing import Any, Iterable, Literal, Optional
import requests
from pydantic import BaseModel, Field, FiniteFloat, ValidationError
from inference_perf.client.modelserver.metrics import BaseMetrics
from inference_perf.config import PrometheusClientConfig
from ..base import ServerMetricsClient, PerfRuntimeParameters, ModelServerMetrics

PROMETHEUS_SCRAPE_BUFFER_SEC = 2
# How long one query may wait for Prometheus to connect or to send data.
PROMETHEUS_QUERY_TIMEOUT_SEC = 30
# Match only PromQL metric selectors, leaving colons in label values untouched.
_PROMQL_METRIC_SELECTOR = re.compile(r"[A-Za-z_:][A-Za-z0-9_:]*(?=\{)")

logger = logging.getLogger(__name__)


def _prometheus_error_text(response: requests.Response) -> str:
    """Prometheus' own error message for a failed query, for an actionable log line."""
    try:
        body = response.json()
    except ValueError:
        return response.text[:500] or "(empty body)"
    if isinstance(body, dict) and body.get("error"):
        return str(body["error"])[:500]
    return str(body)[:500]


class PrometheusRangeSeries(BaseModel):
    metric: dict[str, str]
    values: list[tuple[FiniteFloat, str]]


class _RangeMatrix(BaseModel):
    resultType: Literal["matrix"]
    result: list[PrometheusRangeSeries]


class _RangeResponse(BaseModel):
    status: Literal["success"]
    data: _RangeMatrix
    warnings: list[str] = Field(default_factory=list)


class PrometheusMetricsClient(ServerMetricsClient):
    # Set by execute_query when a query times out, and cleared when a collection starts.
    _query_timed_out: bool = False

    def __init__(self, config: PrometheusClientConfig) -> None:
        if config:
            if not config.url:
                raise Exception("prometheus url missing")
            self.query_url = config.url.unicode_string().rstrip("/") + "/api/v1/query"
            self.range_query_url = self.query_url + "_range"
            logger.debug(f"Prometheus metrics client configured, querying metrics from '{self.query_url}'")
            self.scrape_interval = config.scrape_interval or 30
            self.bearer_token = config.bearer_token.get_secret_value() if config.bearer_token else None
            self.verify_ssl = config.verify_ssl
            if not self.verify_ssl:
                logger.warning("TLS certificate verification is disabled for Prometheus queries (verify_ssl=false).")
            self.extra_headers = dict(config.headers) if config.headers else {}
        else:
            raise Exception("prometheus config missing")

    def wait(self) -> None:
        """
        Waits for the Prometheus server to scrape the metrics.
        We have added a buffer (PROMETHEUS_SCRAPE_BUFFER_SEC) to the scrape interval to ensure that metrics for even the last request are collected.
        """
        wait_time = self.scrape_interval + PROMETHEUS_SCRAPE_BUFFER_SEC
        time.sleep(wait_time)

    def collect_metrics_summary(self, runtime_parameters: PerfRuntimeParameters) -> Optional[ModelServerMetrics]:
        """
        Collects the summary metrics for the given Perf Benchmark run.

        Args:
        runtime_parameters: The runtime parameters containing details about the Perf Benchmark like the duration and model server client

        Returns:
        A ModelServerMetrics object containing the summary metrics.
        """
        if runtime_parameters is None:
            logger.warning("Perf Runtime parameters are not set, skipping metrics collection")
            return None

        # Get the duration and model server client from the runtime parameters
        query_eval_time = time.time()
        query_duration = query_eval_time - runtime_parameters.start_time

        return self.get_model_server_metrics(runtime_parameters.model_server_metrics, query_duration, query_eval_time)

    def collect_metrics_for_stage(
        self, runtime_parameters: PerfRuntimeParameters, stage_id: int
    ) -> Optional[ModelServerMetrics]:
        """
        Collects the summary metrics for a specific stage.

        Args:
        runtime_parameters: The runtime parameters containing details about the Perf Benchmark like the duration and model server client
        stage_id: The ID of the stage for which to collect metrics

        Returns:
        A ModelServerMetrics object containing the summary metrics for the specified stage.
        """
        if runtime_parameters is None:
            logger.warning("Perf Runtime parameters are not set, skipping metrics collection")
            return None

        if runtime_parameters.stages is None or stage_id not in runtime_parameters.stages:
            logger.warning(
                f"Stage ID {stage_id} is not present in the runtime parameters, skipping metrics collection for this stage"
            )
            return None

        # Get the query evaluation time and duration for the stage
        # The query evaluation time is the end time of the stage plus the scrape interval and a buffer to ensure metrics are collected
        # Duration is calculated as the difference between the eval time and start time of the stage
        logger.debug(f"runtime parameters for stage {stage_id}: {runtime_parameters}")
        query_eval_time = runtime_parameters.stages[stage_id].end_time + self.scrape_interval + PROMETHEUS_SCRAPE_BUFFER_SEC
        query_duration = query_eval_time - runtime_parameters.stages[stage_id].start_time
        return self.get_model_server_metrics(runtime_parameters.model_server_metrics, query_duration, query_eval_time)

    def get_model_server_metrics(
        self,
        metrics_metadata: BaseMetrics,
        query_duration: float,
        query_eval_time: float,
    ) -> Optional[ModelServerMetrics]:
        """
        Collects the summary metrics for the given Model Server Client and query duration.

        Args:
        metrics_metadata: The model server metrics descriptors to query
        query_duration: The duration for which to collect metrics
        query_eval_time: The time at which the query is evaluated, used to ensure we are querying the correct time range

        Returns:
        A ModelServerMetrics object containing the summary metrics.
        """

        self._query_timed_out = False

        def execute(query: str) -> Optional[float]:
            # One collection sends up to a few hundred queries, one after the other. After a timeout
            # the rest are left out: waiting for each of them would hold the reports back for hours.
            if self._query_timed_out:
                return None
            eval_time = str(query_eval_time)
            result = self.execute_query(query, eval_time)
            if result is None and not self._query_timed_out:
                fallback_query = _PROMQL_METRIC_SELECTOR.sub(lambda match: match.group().replace(":", "_"), query)
                if fallback_query != query:
                    result = self.execute_query(fallback_query, eval_time)
            return result

        # Iterating the metadata yields (target_field, metric) pairs; each metric owns its
        # query+parse (collect), with the container's shared label filters applied. Building the
        # dict and validating it through Pydantic enforces the field's declared result type.
        filters = metrics_metadata.filters
        pairs = list(metrics_metadata)
        # Validation ignores extra keys, so a declaration targeting a nonexistent field would
        # run its queries and silently drop the results; fail before querying instead.
        unknown = sorted(field for field, _ in pairs if field not in ModelServerMetrics.model_fields)
        if unknown:
            raise ValueError(f"Metrics declared for unknown ModelServerMetrics field(s): {', '.join(unknown)}")
        collected = {field: metric.collect(execute, query_duration, filters) for field, metric in pairs}
        # A metric with no usable query result reports its values as missing
        # (None). "No result" covers both failed queries and successful queries
        # with no series (e.g. conditional metrics the server does not expose),
        # so the warning never claims a failure it cannot prove (#822).
        missing = sorted(field for field, result in collected.items() if result.is_missing())
        if missing and len(missing) == len(collected):
            logger.error(
                "all Prometheus queries returned no result (%d/%d metrics missing: %s); "
                "check the Prometheus url, bearer_token, and verify_ssl settings",
                len(missing),
                len(collected),
                ", ".join(missing),
            )
        elif missing:
            logger.warning(
                "some Prometheus queries returned no result (%d/%d metrics missing: %s)",
                len(missing),
                len(collected),
                ", ".join(missing),
            )
        return ModelServerMetrics.model_validate(collected)

    def execute_query(self, query: str, eval_time: str) -> Optional[float]:
        """
        Executes the given query on the Prometheus server and returns the result.

        Args:
        query: the PromQL query to execute
        eval_time: the time at which the query is evaluated, used to ensure we are querying the correct time range

        Returns:
        The first query result, or None when the query fails (HTTP error, connection
        error, timeout, non-success status, or unparseable value) or when a successful query
        returns no series. A failed query is reported as missing instead of a
        real-looking zero (#822).
        """
        try:
            logger.debug(f"making PromQL query: '{query}'")
            response = requests.get(
                self.query_url,
                headers=self.get_headers(),
                params={"query": query, "time": eval_time},
                verify=self.verify_ssl,
                timeout=PROMETHEUS_QUERY_TIMEOUT_SEC,
            )
            if response is None:
                logger.error("error executing query: %s" % (query))
                return None

            response.raise_for_status()
        except requests.exceptions.Timeout as e:
            self._query_timed_out = True
            logger.error("Prometheus query timed out, skipping the other queries of this collection: %s", e)
            return None
        except Exception as e:
            logger.error("error executing query: %s" % (e))
            return None

        # Check if the response is valid
        # Sample response:
        # {
        #     "status": "success",
        #     "data": {
        #         "resultType": "vector",
        #         "result": [
        #             {
        #                 "metric": {},
        #                 "value": [
        #                     1632741820.781,
        #                     "0.0000000000000000"
        #                 ]
        #             }
        #         ]
        #     }
        # }

        response_obj = response.json()
        logger.debug(f"got result for query '{query}': {response_obj}")
        if response_obj.get("status") != "success":
            logger.error("error executing query: %s" % (response_obj))
            return None

        data = response_obj.get("data", {})
        result = data.get("result", [])
        if not result:
            logger.debug(f"query '{query}' returned no series")
            return None
        if len(result) > 0 and "value" in result[0]:
            if isinstance(result[0]["value"], list) and len(result[0]["value"]) > 1:
                # Return the value of the first result
                # The value is in the second element of the list
                # e.g. [1632741820.781, "0.0000000000000000"]
                # We need to convert it to float
                # and return it
                # Convert the value to float
                try:
                    query_result = round(float(result[0]["value"][1]), 6)
                except (ValueError, TypeError):
                    logger.error("error converting value to float: %s" % (result[0]["value"][1]))
                    return None
                logger.debug(f"inferred result from query '{query}': {query_result}")
                return query_result
        logger.error("unexpected query result shape for query '%s': %s" % (query, response_obj))
        return None

    def execute_range_query(
        self, query: str, *, start: float, end: float, step: float
    ) -> Optional[list[PrometheusRangeSeries]]:
        """Read all matching labeled series over [start, end] at ``step``, values unrounded.

        Sent as an HTTP POST: a selector covering a whole metric set can exceed
        common proxy URL limits (414).
        Classic histograms are returned as their ``_bucket``/``_count``/``_sum``
        series; runner histograms and counters can also return ``_created``
        series. Native histograms are outside the scope of this export.
        """
        if not math.isfinite(start) or not math.isfinite(end) or end < start:
            raise ValueError("Prometheus range query requires finite, ordered timestamps")
        if not math.isfinite(step) or step <= 0:
            raise ValueError("Prometheus range query requires a finite, positive step")

        params: dict[str, str | float] = {"query": query, "start": start, "end": end, "step": step}
        try:
            response = requests.post(
                self.range_query_url,
                headers=self.get_headers(),
                data=params,
                verify=self.verify_ssl,
                timeout=PROMETHEUS_QUERY_TIMEOUT_SEC,
            )
        except Exception as exc:
            logger.error("Prometheus range query failed: %s: %s", type(exc).__name__, exc)
            return None
        if not response.ok:
            # The status separates a rejected size or step (400/422) from auth
            # (401/403) and a URL that is still too long (414); Prometheus' own
            # text says which. A larger step is what fixes the first case.
            logger.error(
                "Prometheus range query failed: HTTP %d %s: %s",
                response.status_code,
                response.reason,
                _prometheus_error_text(response),
            )
            return None
        try:
            result = _RangeResponse.model_validate_json(response.content, strict=True)
        except ValidationError:
            logger.error("Invalid Prometheus range response: expected a successful matrix")
            return None
        if result.warnings:
            logger.warning(
                "Prometheus range query returned %d warnings: %s", len(result.warnings), "; ".join(result.warnings[:3])[:500]
            )
        return result.data.result

    def collect_server_time_series(self, runtime: PerfRuntimeParameters, step: float) -> Optional[list[PrometheusRangeSeries]]:
        metadata = runtime.model_server_metrics
        names = {name for _, metric in metadata for group in metric.candidate_names() for name in group}
        # Include legacy underscore names without collapsing or duplicating labeled streams.
        names.update(name.replace(":", "_") for name in tuple(names))
        return self._collect_time_series(runtime, step, names, metadata.filters)

    def collect_runner_time_series(
        self, runtime: PerfRuntimeParameters, step: float, filters: list[str], metric_names: Iterable[str]
    ) -> Optional[list[PrometheusRangeSeries]]:
        """Collect the runner's own series over the run.

        ``metric_names`` are supplied by the caller: the runner's metric
        declarations live in ``observability``, which imports this client's
        callers, so naming them here would close an import cycle.
        """
        return self._collect_time_series(runtime, step, set(metric_names), ",".join(filters))

    def _collect_time_series(
        self, runtime: PerfRuntimeParameters, step: float, names: set[str], filters: str
    ) -> Optional[list[PrometheusRangeSeries]]:
        if not names:
            return []
        # GMP rejects regex label matchers on __name__. The exact names are disjoint,
        # so the union keeps every replica even when all their other labels match.
        query = " or on(__name__) ".join(f"{name}{{{filters}}}" for name in sorted(names))
        # Wait for the final scrape and include the extra time in the query window.
        # The fixed evaluation grid may still end short of this upper bound.
        end = runtime.start_time + runtime.duration + self.scrape_interval + PROMETHEUS_SCRAPE_BUFFER_SEC
        return self.execute_range_query(query, start=runtime.start_time, end=end, step=step)

    def get_headers(self) -> dict[str, Any]:
        headers: dict[str, Any] = dict(self.extra_headers)
        if self.bearer_token and "authorization" not in {str(k).lower() for k in headers}:
            headers["Authorization"] = f"Bearer {self.bearer_token}"
        return headers
