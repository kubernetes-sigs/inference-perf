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
"""Emit inference-perf's slice of a BR0.2 benchmark report.

Inference-perf only speaks to the sections of a BR0.2 report it can fill
truthfully from a run: the schema ``version``, ``producer`` (this tool's name
and package version), the ``run`` block (a generated ``uid``, an ``eid``
shared by every stage of the invocation, and the wall-clock ``time`` window
of the stage), ``scenario.load`` (the load the stage sent), and the
``results`` block built from the actual request metrics. Everything else
(the stack, observability beyond what we measure, user/cid/pid/description)
is left absent so a downstream composer can merge another producer's partial
on top with ``yq '. * load("other.yaml")'`` and have no inference-perf field
silently overwrite the composer's data. ``producer`` is the exception that
is filled in: ``validate()`` always requires a name and a version. The merge
is key by key, so a composer replaces this producer only by setting both
``producer.name`` and ``producer.version``.

Convention: emitted maps omit ``None`` values entirely (``exclude_none=True``)
so a deep-merge never overwrites a real value with ``null``. Datetimes are
serialized as ISO-8601 strings (``mode="json"``); the document is otherwise
plain YAML with no anchors, tags, or aliases.
"""

from __future__ import annotations

import datetime
import uuid
from typing import Any, Dict, List, Mapping

from inference_perf.apis import RequestLifecycleMetric, SessionLifecycleMetric
from inference_perf.client.server_metrics import ModelServerMetrics
from inference_perf.client.server_metrics.base import StageRuntimeInfo
from inference_perf.config import Config, LoadType
from inference_perf.utils.custom_tokenizer import CustomTokenizer

from .adapter import build_results
from .scenario import _tool_version, build_load
from .schema import VERSION, Run, RunTime, Scenario, TimeSeriesResourceMetrics


def generate_run_uid(stage_id: int) -> str:
    """Generate a run uid for a stage. Stable shape, unique per call."""
    return f"inference-perf-stage-{stage_id}-{uuid.uuid4().hex[:8]}"


def generate_experiment_eid() -> str:
    """Generate a run eid for one inference-perf invocation.

    BR0.2's ``run.eid`` is "common across benchmark reports from a particular
    experiment": generated once per invocation and stamped on every stage
    partial, it is what marks the per-stage files of a sweep as one
    experiment, machine-readably, rather than only by filename convention.
    """
    return f"inference-perf-experiment-{uuid.uuid4().hex[:8]}"


def build_partial_report(
    stage_metrics: List[RequestLifecycleMetric],
    tokenizer: CustomTokenizer | None,
    *,
    run_uid: str,
    run_eid: str | None = None,
    use_server_output_tokens: bool = False,
    stage_start: float | None = None,
    stage_end: float | None = None,
    session_metrics: List[SessionLifecycleMetric] | None = None,
    sessions_not_completed: int = 0,
    server_metrics: Mapping[str, ModelServerMetrics] | None = None,
    dropped_requests: int | None = None,
    config: Config | None = None,
    stage_info: StageRuntimeInfo | None = None,
    server_time_series: Mapping[str, TimeSeriesResourceMetrics] | None = None,
    server_raw_paths: Mapping[str, str] | None = None,
) -> Dict[str, Any]:
    """Build the inference-perf partial of a BR0.2 report for one stage.

    Returns a plain dict, ready to be serialized as YAML and dropped alongside
    the other report files. ``None``-valued fields are stripped so the file
    yq-merges cleanly with partials from other producers.

    ``run_eid`` is the invocation-wide experiment id: pass the same value for
    every stage of a run so a composer can group the per-stage partials as one
    experiment without parsing uids or filenames. When ``None`` the field is
    omitted, not emitted as null. Like ``run.uid``, a composer is free to
    overwrite it during merge.

    ``stage_start``/``stage_end`` are the stage's wall-clock (epoch) window
    from ``StageRuntimeInfo``. They are the only usable time source here: the
    request lifecycle timestamps are monotonic-clock values with an arbitrary
    origin, so deriving ``run.time`` from them lands in January 1970. When the
    window is not supplied, ``run.time`` is omitted rather than fabricated.

    Pass the same ``use_server_output_tokens`` as the native lifecycle
    reports so both reports of the run agree on token counts.

    ``session_metrics`` are this stage's session lifecycle metrics, already
    enriched with per-session token totals. They populate
    ``results.session_performance``; omitting them (every non-session workload)
    leaves that block out of the emitted partial entirely.

    ``sessions_not_completed`` is the stage's count of sessions that ended
    without a metric — still active or never dispatched when the stage was cut
    short. It is added to ``results.session_performance.sessions.total`` so a
    truncated stage does not look like a clean run.

    ``server_metrics`` maps a component label to the stage's Prometheus
    summary and fills ``results.observability.components``.

    ``server_time_series`` and ``server_raw_paths`` extend that component with
    the stage's Prometheus samples and the raw artifact path relative to the
    storage root. A component is emitted when its aggregate, time series, or
    raw artifact path is present.

    ``dropped_requests`` is the stage's exact count of requests never
    dispatched and fills ``results.observability.drop_rate``.

    ``config`` is the run's config and ``stage_info`` the stage's runtime
    info. Together they fill ``scenario.load``; without both the partial has
    no ``scenario``.

    ``producer`` is always set to inference-perf and this package's version.
    ``BenchmarkReportV02.validate()`` reports ``producer-missing`` when it is
    absent. A composer merged on top replaces it only by setting both
    ``name`` and ``version``.
    """
    run = Run(uid=run_uid, eid=run_eid, time=_build_run_time(stage_start, stage_end))
    # A constant or Poisson stage that sent nothing still has to pass validate().
    # Stranded-session stages keep request_performance absent: their session
    # block is what satisfies the results rule.
    zero_request_rate_stage = (
        not stage_metrics
        and not session_metrics
        and sessions_not_completed == 0
        and config is not None
        and stage_info is not None
        and config.load.type in (LoadType.CONSTANT, LoadType.POISSON)
        and stage_info.stage_id >= 0
        and stage_info.concurrency_level is None
    )
    results = build_results(
        stage_metrics,
        tokenizer,
        use_server_output_tokens,
        session_metrics=session_metrics,
        sessions_not_completed=sessions_not_completed,
        server_metrics=server_metrics,
        dropped_requests=dropped_requests,
        server_time_series=server_time_series,
        server_raw_paths=server_raw_paths,
        zero_request_rate_stage=zero_request_rate_stage,
    )
    load = build_load(config, stage_info, results) if config is not None and stage_info is not None else None
    scenario = (
        {"scenario": Scenario(load=load).model_dump(mode="json", by_alias=True, exclude_none=True)} if load is not None else {}
    )

    return {
        "version": VERSION,
        "producer": {"name": "inference-perf", "version": _tool_version()},
        "run": run.model_dump(mode="json", by_alias=True, exclude_none=True),
        **scenario,
        "results": results.model_dump(mode="json", by_alias=True, exclude_none=True),
    }


def without_inline_time_series(partial: dict[str, object]) -> dict[str, object]:
    """Drop component ``time_series`` fields for stdout without changing the saved report.

    Return the original object when there is nothing to drop.
    """
    results = partial.get("results")
    if not isinstance(results, dict):
        return partial
    observability = results.get("observability")
    if not isinstance(observability, dict):
        return partial
    components = observability.get("components")
    if not isinstance(components, list) or not any(isinstance(c, dict) and "time_series" in c for c in components):
        return partial
    logged_components = []
    for component in components:
        if isinstance(component, dict) and "time_series" in component:
            component = {key: value for key, value in component.items() if key != "time_series"}
            if set(component) == {"component_label"}:
                continue
        logged_components.append(component)
    logged_observability = {key: value for key, value in observability.items() if key != "components"}
    if logged_components:
        logged_observability["components"] = logged_components
    logged_results = {key: value for key, value in results.items() if key != "observability"}
    if logged_observability:
        logged_results["observability"] = logged_observability
    return {**partial, "results": logged_results}


def _build_run_time(stage_start: float | None, stage_end: float | None) -> RunTime | None:
    """Build ``run.time`` from the stage's epoch start/end.

    Returns ``None`` unless both bounds are known, so the field is dropped
    from the emitted partial rather than emitted as a null block.
    """
    if stage_start is None or stage_end is None:
        return None
    start = datetime.datetime.fromtimestamp(stage_start, tz=datetime.timezone.utc)
    end = datetime.datetime.fromtimestamp(stage_end, tz=datetime.timezone.utc)
    return RunTime(
        start=start,
        end=end,
        duration=_iso8601_duration(end - start),
    )


def _iso8601_duration(delta: datetime.timedelta) -> str:
    """Format a positive timedelta as an ISO-8601 duration (``PT<seconds>S``).

    Sub-second precision is preserved to milliseconds; longer durations are
    not broken into hours/minutes (a ``PT<n>S`` form is well-formed per the
    spec and trivially parseable by downstream consumers).
    """
    total_seconds = max(delta.total_seconds(), 0.0)
    return f"PT{total_seconds:.3f}S"
