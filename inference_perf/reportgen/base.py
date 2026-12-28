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
import asyncio
import heapq
import logging
import json
import math
import re
from collections import defaultdict
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Tuple, Union, TYPE_CHECKING
from inference_perf.apis.tool_output import tool_argument_deltas, tool_name_deltas
from inference_perf.utils.custom_tokenizer import CustomTokenizer

if TYPE_CHECKING:
    from inference_perf.datagen import DataGenerator, SessionGenerator
    from inference_perf.reportgen.br.v0_2.schema import TimeSeriesResourceMetrics


import numpy as np
from pydantic import BaseModel, ValidationError, model_serializer

from inference_perf.apis.base import is_stage_teardown_cancelled, parse_error_message
from inference_perf.apis import (
    RequestLifecycleMetric,
    ResponseMetrics,
    SessionLifecycleMetric,
    StreamedResponseMetrics,
    UnaryResponseMetrics,
)
from inference_perf.apis.anthropic_messages import anthropic_prompt_tokens
from inference_perf.apis.chat import reasoning_field
from inference_perf.apis.ollama import output_text as ollama_output_text, reasoning_text as ollama_reasoning_text
from inference_perf.apis.response_errors import InBandError
from inference_perf.payloads import Audios, Images, Videos
from inference_perf.utils.numeric.expression import SERIES
from inference_perf.client.server_metrics import ServerMetricsClient, PerfRuntimeParameters
from inference_perf.client.server_metrics.base import ModelServerMetrics, StageRuntimeInfo, StageStatus
from inference_perf.client.server_metrics.prometheus_client import PrometheusMetricsClient
from inference_perf.client.server_metrics.prometheus_client.base import PrometheusRangeSeries
from inference_perf.metrics.request_collector import RequestMetricCollector
from inference_perf.config import (
    RequestLifecycleMetricsReportConfig,
    Config,
    LoadType,
    PrometheusMetricsReportConfig,
    ReportConfig,
    SessionLifecycleReportConfig,
    GoodputConfig,
    PerRequestFieldsConfig,
)
from inference_perf.config.redaction import redact
from inference_perf.metrics import SessionMetricsCollector
from inference_perf.utils import ReportFile

TOOL_TOKEN_AGREEMENT_REL_TOL = 0.25
# Single-call Hermes template gaps measured at 13–14 tokens; see docs/metrics.md.
TOOL_TOKEN_AGREEMENT_ABS_TOL = 16

logger = logging.getLogger(__name__)

# Report label for each terminal StageStatus; anything not listed (FAILED, RUNNING,
# SKIPPED) reads as "FAILED" in the report.
_STAGE_STATUS_LABELS: Dict[StageStatus, str] = {
    StageStatus.COMPLETED: "COMPLETED",
    StageStatus.TIMED_OUT: "TIMED_OUT",
    StageStatus.INTERRUPTED: "INTERRUPTED",
}

# Labels derived purely from the HTTP status code. These are authoritative: the
# code comes from response.status, not from free-text, so a 400 can never be
# mislabeled as "Internal Server Error" because its message happens to contain
# "500". Code-specific semantics belong here, NOT in _HTTP_ERROR_LABELS.
_HTTP_CODE_LABELS: dict[str, str] = {
    "429": "Rate Limit",
    "500": "Internal Server Error",
    "502": "Bad Gateway",
    "503": "Service Unavailable",
    "504": "Gateway Timeout",
}

# Labels inferred from the error message body. Only include semantics that the
# status code alone does NOT determine.
_HTTP_ERROR_LABELS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"context.window|context length|maximum context|max.?tokens|token.?limit", re.I), "Context Window"),
    (
        re.compile(
            r"invalid.?json|json.?parse|malformed.?json|unexpected.?token|expecting value|unterminated string|expecting ',' delimiter",
            re.I,
        ),
        "Invalid JSON",
    ),
    (re.compile(r"timeout|timed.?out", re.I), "Timeout"),
    (re.compile(r"model.?not.?found|no such model", re.I), "Model Not Found"),
]

_NON_HTTP_ERROR_LABELS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"timeout|timed.?out", re.I), "Timeout"),
    (re.compile(r"connection.?refused|connect", re.I), "Connection Error"),
]


def make_concise_label(error_type: str, error_msg: str) -> str:
    """Produce a short human-readable label for an error entry.

    For HTTP errors (error_type == "HTTP Error <code>"), returns "<code> - <label>".
    The label is derived, in order, from: the status code itself
    (_HTTP_CODE_LABELS), then message-specific patterns (_HTTP_ERROR_LABELS),
    else "other".
    For non-HTTP errors, matches against _NON_HTTP_ERROR_LABELS, falling back to a
    lowercased error_type. An InBandError or a schema ValidationError skips the
    patterns: its label is its lowercased type.
    """
    if error_type.startswith("HTTP Error "):
        try:
            code = error_type.split()[-1]
        except IndexError:
            code = "?"
        code_label = _HTTP_CODE_LABELS.get(code)
        if code_label is not None:
            return f"{code} - {code_label}"
        for pattern, label in _HTTP_ERROR_LABELS:
            if pattern.search(error_msg):
                return f"{code} - {label}"
        return f"{code} - other"
    # An in-band error's message is the server's own text, and a schema failure's
    # message quotes the body. A "connect" or "timeout" in either must not file the
    # failure with the client's transport errors.
    if error_type in (InBandError.__name__, ValidationError.__name__):
        return error_type.lower()
    for pattern, label in _NON_HTTP_ERROR_LABELS:
        if pattern.search(error_msg):
            return label
    return error_type.lower().strip()


def use_error_type_as_label(error_type: str, error_msg: str) -> str:
    """Label function for errors whose ``error_type`` is already a stable code.

    Session replay failures are raised by our own code and arrive pre-classified,
    so the pattern matching in ``make_concise_label`` is the wrong instrument:
    those regexes exist to wring structure out of server error text we do not
    control, and applying them here would collapse distinct causes (any cause
    whose prose happens to contain "timeout" would land in the same bucket).
    """
    return error_type


def build_error_counts(
    metrics_errors: list[tuple[str, str, Optional[str]]],
    max_error_messages: int,
    label_fn: Callable[[str, str], str] = make_concise_label,
) -> dict[str, Any]:
    """Build a {<label>: {count, messages}} dict from (error_type, error_msg, id) triples.

    ``count`` reflects the true total number of errors for each label.
    Identical messages within a label are merged into a single entry of the form
    ``{"message": <text>, "session_ids": [...]}``; ``session_ids`` collects the ids
    of every occurrence (omitted when no ids are present). The number of distinct
    messages retained per label is capped at ``max_error_messages``.
    Entries are sorted by descending count.
    """
    label_counts: dict[str, int] = defaultdict(int)
    # Per label, merge by message text: message -> ordered list of session ids.
    label_messages: dict[str, dict[str, list[str]]] = defaultdict(dict)
    for error_type, error_msg, entity_id in metrics_errors:
        parsed_msg = parse_error_message(error_msg)
        label = label_fn(error_type, parsed_msg)
        label_counts[label] += 1
        merged = label_messages[label]
        if parsed_msg in merged:
            if entity_id is not None:
                merged[parsed_msg].append(entity_id)
        elif len(merged) < max_error_messages:
            merged[parsed_msg] = [entity_id] if entity_id is not None else []

    result: dict[str, Any] = {}
    for label in sorted(label_counts, key=lambda k: -label_counts[k]):
        messages: list[dict[str, Any]] = []
        for message, session_ids in label_messages[label].items():
            entry: dict[str, Any] = {"message": message}
            if session_ids:
                entry["session_ids"] = session_ids
            messages.append(entry)
        result[label] = {"count": label_counts[label], "messages": messages}
    return result


def safe_float(value: Any) -> float:
    """NOTE: Only for use in summarize_requests after validating safe access"""
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def summarize(items: List[float], percentiles: List[float]) -> Optional[dict[str, float]]:
    if len(items) == 0:
        return None
    result = {
        "mean": float(np.mean(items)),
        "min": float(np.min(items)),
        "max": float(np.max(items)),
    }
    for p in percentiles:
        key = "median" if p == 50 else f"p{p:g}"
        result[key] = float(np.percentile(items, p))
    return result


def summarize_latency(items: List[float], percentiles: List[float]) -> Optional[dict[str, float]]:
    """summarize() plus ``count``, the number of samples behind it.

    TTFT, TPOT and ITL each come from a different subset of the successes (streamed
    requests, requests with more than one output token, the gaps between tokens), so
    successes.count does not say how many samples a latency percentile rests on.
    """
    result = summarize(items, percentiles)
    if result is not None:
        result["count"] = len(items)
    return result


# Per-instance fields each modality's report block summarizes after its count.
MEDIA_FIELDS: dict[str, tuple[str, ...]] = {
    "image": ("pixels", "bytes", "aspect_ratio"),
    "video": ("frames", "pixels", "bytes", "aspect_ratio", "seconds"),
    "audio": ("seconds", "bytes"),
}


def summarize_media(
    payloads: List[Optional[Union[Images, Videos, Audios]]], modality: str, percentiles: List[float]
) -> dict[str, Optional[dict[str, float]]]:
    """One modality's report block: media per request, then each field over the instances that measured it."""
    instances = [instance for payload in payloads if payload is not None for instance in payload.instances]
    block: dict[str, Optional[dict[str, float]]] = {
        "count": summarize([float(payload.count) if payload is not None else 0.0 for payload in payloads], percentiles)
    }
    for field in MEDIA_FIELDS[modality]:
        # None means the client never saw the bytes, so it stays out rather than counting as 0.
        block[field] = summarize(
            [float(value) for instance in instances if (value := getattr(instance, field)) is not None], percentiles
        )
    return block


def media_rate(payloads: List[Optional[Union[Images, Videos, Audios]]], total_time: float) -> float:
    """Media instances per second over the run window."""
    return sum(payload.count for payload in payloads if payload is not None) / total_time if total_time > 0 else 0.0


def extract_cached_prompt_tokens(server_usage: Optional[dict[str, Any]]) -> Optional[tuple[int, int]]:
    """Cached and total prompt tokens from a server ``usage`` dict.

    Returns ``(cached_tokens, prompt_tokens)`` taken from the *same* source so a
    hit rate built from them never mixes a server numerator with a client-side
    denominator. Returns ``None`` — not ``(0, 0)`` — when the response carries no
    cache information at all, so "the server never told us" stays distinguishable
    from a genuine 0% hit rate.

    Supports the **nested** layout (OpenAI, vLLM) where ``prompt_tokens`` is the
    whole prompt and ``prompt_tokens_details.cached_tokens`` is a subset of it
    (the Responses API spells these ``input_tokens`` and
    ``input_tokens_details.cached_tokens``), and the **Anthropic** layout where
    ``cache_read_input_tokens`` is reported next to ``input_tokens``, which
    leaves it out.

    Returns ``None`` when the dict carries no cache field, so "the server never
    reported" stays distinguishable from a genuine 0% rate.

    Cached tokens are clamped to ``[0, prompt_tokens]``: a hit rate above 1.0 is
    never a real measurement, and reporting one would be worse than clamping.
    """
    if not server_usage:
        return None

    prompt_key, prompt_tokens_details = "prompt_tokens", server_usage.get("prompt_tokens_details")
    if not prompt_tokens_details:
        prompt_key, prompt_tokens_details = "input_tokens", server_usage.get("input_tokens_details")
    if prompt_tokens_details and prompt_tokens_details.get("cached_tokens") is not None:
        cached = int(safe_float(prompt_tokens_details.get("cached_tokens")))
        prompt = int(safe_float(server_usage.get(prompt_key)))
    elif server_usage.get("cache_read_input_tokens") is not None:
        cached = int(safe_float(server_usage.get("cache_read_input_tokens")))
        prompt = anthropic_prompt_tokens(server_usage) or 0
    else:
        return None

    if prompt <= 0:
        return None

    return min(max(cached, 0), prompt), prompt


# Which usage keys carry token counts depends on the API: OpenAI-compatible servers report
# prompt_tokens / completion_tokens, the Anthropic Messages API reports input_tokens /
# output_tokens.
SERVER_PROMPT_TOKEN_KEYS = ("prompt_tokens", "input_tokens")
SERVER_OUTPUT_TOKEN_KEYS = ("completion_tokens", "output_tokens")


def server_reported_tokens(server_usage: Optional[dict[str, Any]], keys: tuple[str, ...]) -> Optional[float]:
    """Token count the server reported under any of ``keys``, or None if it reported none.

    None is the provenance signal: the number the report carries for that request
    came from client-side tokenization rather than from the server.
    """
    if not server_usage:
        return None
    for key in keys:
        value = server_usage.get(key)
        if value is not None:
            return safe_float(value)
    return None


def count_client_fallbacks(metrics: List[RequestLifecycleMetric], keys: tuple[str, ...]) -> int:
    """How many of these requests carry a client-side token count rather than the server's.

    Reported next to token_count_mismatches rather than inside the token summaries,
    which stay a total plus a pure distribution. A nonzero count means that
    distribution mixes sources.
    """
    return sum(
        1
        for metric in metrics
        if server_reported_tokens(metric.info.response_metrics.server_usage if metric.info.response_metrics else None, keys)
        is None
    )


# Cache tiers whose share of the cached prompt tokens the report carries as prompt_tokens.cached_<tier>.
CACHED_TOKEN_TIERS = ("device", "host", "storage")


def summarize_prompt_token_usage(metrics: List[RequestLifecycleMetric], percentiles: List[float]) -> dict[str, float]:
    """Input tokens already resolved at request time (request_metrics.text.input_tokens).

    The per-request value is the server-reported usage.prompt_tokens when the server
    provided it, otherwise the client-side tokenization — resolved once by
    _resolve_prompt_tokens at response-processing time and stored in request_metrics.
    Also reports the cached/uncached split from usage.prompt_tokens_details (input_tokens_details
    on the Responses API), or from the Anthropic usage.cache_read_input_tokens, when present.
    How many of these requests fell back to the client-side count is counted separately,
    by count_client_fallbacks.
    The cached tokens of each tier in CACHED_TOKEN_TIERS (prompt_tokens_details.cached_tokens_details,
    from SGLang) are summed as cached_<tier>, only when every request with cached tokens reported
    the split; otherwise the tier totals would not add up to the cached total.
    """
    prompt_tokens_total = 0.0
    prompt_tokens_cached = 0.0
    per_request: List[float] = []
    cached_by_tier: dict[str, float] = {}
    split_complete = True

    for metric in metrics:
        response_metrics = metric.info.response_metrics
        server_usage = response_metrics.server_usage if response_metrics else None
        prompt_tokens_details = (
            (server_usage.get("prompt_tokens_details") or server_usage.get("input_tokens_details") or {})
            if server_usage
            else {}
        )
        cached_tokens = prompt_tokens_details.get("cached_tokens")
        if cached_tokens is None and server_usage:
            cached_tokens = server_usage.get("cache_read_input_tokens")

        prompt_tokens_value = safe_float(metric.info.request_metrics.text.input_tokens)
        prompt_tokens_total += prompt_tokens_value
        per_request.append(prompt_tokens_value)
        prompt_tokens_cached += safe_float(cached_tokens)
        tiers = prompt_tokens_details.get("cached_tokens_details")
        if isinstance(tiers, dict):
            for tier in CACHED_TOKEN_TIERS:
                if tier in tiers:
                    cached_by_tier[tier] = cached_by_tier.get(tier, 0.0) + safe_float(tiers[tier])
        elif safe_float(cached_tokens) > 0:
            split_complete = False

    result = {
        "total": prompt_tokens_total,
        "cached": prompt_tokens_cached,
        "uncached": max(prompt_tokens_total - prompt_tokens_cached, 0.0),
    }
    if split_complete:
        result.update({f"cached_{tier}": cached_by_tier[tier] for tier in CACHED_TOKEN_TIERS if tier in cached_by_tier})
    if distribution := summarize(per_request, percentiles):
        result.update(distribution)
    return result


def reported_output_tokens(response_metrics: Optional[ResponseMetrics]) -> Optional[int]:
    """Output token count the report carries for one request.

    The server's usage count when it reported one (`completion_tokens`, or the
    Anthropic `output_tokens`), the client-side re-tokenization otherwise. Resolved
    once here so the per-request entry and the summary aggregate cannot disagree
    (#1105). None only when the request carries no response metrics at all.
    """
    if response_metrics is None:
        return None
    server_tokens = server_reported_tokens(response_metrics.server_usage, SERVER_OUTPUT_TOKEN_KEYS)
    if server_tokens is not None:
        return int(server_tokens)
    return response_metrics.output_tokens


def summarize_output_token_usage(metrics: List[RequestLifecycleMetric], percentiles: List[float]) -> dict[str, float]:
    """Output tokens as reported by the server (usage.completion_tokens).

    The server-side count is exact (a count of decode steps), unlike a
    client-side re-tokenization of the streamed text. Reports the aggregate
    total alongside the per-request distribution (min/mean/max/percentiles).
    Falls back to the client-side output_tokens for any request whose usage does
    not report an output count; count_client_fallbacks counts those requests.
    Mirrors summarize_prompt_token_usage on the input side.
    """
    output_tokens_total = 0.0
    per_request: List[float] = []

    for metric in metrics:
        reported_tokens = reported_output_tokens(metric.info.response_metrics)
        completion_tokens = float(reported_tokens) if reported_tokens is not None else 0.0
        output_tokens_total += completion_tokens
        per_request.append(completion_tokens)

    result = {"total": output_tokens_total}
    if distribution := summarize(per_request, percentiles):
        result.update(distribution)
    return result


def effective_output_tokens(response_metrics: Optional[ResponseMetrics], use_server_output_tokens: bool) -> int:
    """Output token count used to normalize per-token latency metrics (TPOT, NTPOT).

    Defaults to the client-side re-tokenized count (`output_tokens`). When
    `use_server_output_tokens` is set and the server reported a count under any of
    SERVER_OUTPUT_TOKEN_KEYS, that count is used instead. Reads the same keys as
    summarize_output_token_usage so "the server's output count" means one thing:
    against a server reporting the Anthropic spelling, resolving only
    `completion_tokens` here left the flag a silent no-op while the report field
    said the count was server-sourced.
    """
    if response_metrics is None:
        return 0
    if use_server_output_tokens:
        # `is not None`, not truthiness: a server that reports 0 output tokens has
        # counted the request, and the report's own summary already records that 0.
        server_tokens = server_reported_tokens(response_metrics.server_usage, SERVER_OUTPUT_TOKEN_KEYS)
        if server_tokens is not None:
            return int(server_tokens)
    return response_metrics.output_tokens


def summarize_retries(metrics: List[RequestLifecycleMetric], percentiles: List[float]) -> Optional[dict[str, Any]]:
    """Roll up retry activity across a window of requests.

    Returns None when nothing retried, so a report from a run with
    ``request_retries: 0`` carries no retry section at all rather than a block
    of zeros. ``requests_retried`` counts requests, ``attempts`` counts the
    extra POSTs those requests cost; the two differ when one request retried
    more than once. ``recovered``/``failed_after_retry`` partition ``requests_retried``.
    A request lands in ``failed_after_retry`` either because it ran out of attempts or
    because a retry reached the endpoint and came back with a non-retryable failure,
    which stops the loop with attempts still in the budget; the key counts both.

    Every latency in the report counts retry time -- ``start_time`` stays at dispatch --
    so the cost is reported here as waste rather than by splitting the latency
    definition. ``wasted_sec_total`` is the wall time this window lost to attempts that
    failed and the backoff between them; ``wasted_sec`` distributes it per retried
    request. Both include requests that never succeeded, whose every attempt was wasted.
    """
    retried = [m for m in metrics if m.info.retries_attempted > 0]
    if not retried:
        return None
    recovered = [m for m in retried if m.info.retries_recovered]
    wasted = [m.info.retry_wasted_sec for m in retried if m.info.retry_wasted_sec is not None]
    summary: dict[str, Any] = {
        "requests_retried": len(retried),
        "attempts": sum(m.info.retries_attempted for m in retried),
        "recovered": len(recovered),
        "failed_after_retry": len(retried) - len(recovered),
        "wasted_sec_total": float(sum(wasted)),
    }
    if distribution := summarize(wasted, percentiles):
        summary["wasted_sec"] = distribution
    return summary


def summarize_cancelled(metrics: List[RequestLifecycleMetric], percentiles: List[float]) -> Optional[dict[str, Any]]:
    """Roll up the requests the load generator cancelled at stage teardown.

    Returns None when nothing was cancelled, so a stage that drained cleanly carries
    no block at all. ``in_flight_sec`` is how long each request had been waiting when
    it was cancelled: a lower bound on its latency, not a latency, which is why it is
    not called one and why these requests stay out of every latency distribution.
    """
    if not metrics:
        return None
    return {
        "count": len(metrics),
        "in_flight_sec": summarize([m.end_time - m.start_time for m in metrics], percentiles),
        "prompt_tokens": summarize_prompt_token_usage(metrics, percentiles),
    }


class ResponsesSummary(BaseModel):
    benchmark_time_seconds: float
    load_summary: dict[str, Any]
    successes: dict[str, Any]
    failures: dict[str, Any]
    # Retry activity for the window, or None when request_retries is 0 and no
    # request ever retried. A sibling of successes/failures rather than a key
    # inside either, because retried requests land on both sides.
    retries: Optional[dict[str, Any]] = None
    # Requests cancelled in flight at stage teardown, or None when there were none.
    # A third outcome beside successes and failures: the server neither answered
    # nor refused these, so counting them as failures would report a stage that
    # ended on schedule as if the server had broken.
    cancelled: Optional[dict[str, Any]] = None

    @model_serializer(mode="wrap")
    def _omit_absent_blocks(self, handler: Any) -> dict[str, Any]:
        """Drop `retries` and `cancelled` entirely when they are None.

        A run that never retried or cancelled must serialize byte-identically to one
        built before those blocks existed, so the default config's report gains no key
        at all -- not a `"retries": null`. Enforced on the model rather than at the ~6
        model_dump() call sites so a new caller cannot reintroduce the key by omission.
        """
        return _drop_absent_blocks(handler(self))


# Outside the decorated serializer so tests are checked against the loop itself.
def _drop_absent_blocks(dumped: dict[str, Any]) -> dict[str, Any]:
    for key in ("retries", "cancelled"):
        if dumped.get(key) is None:
            dumped.pop(key, None)
    return dumped


def _numeric_slo(metric: RequestLifecycleMetric, attr: str) -> Optional[float]:
    val: object = getattr(metric, attr, None)
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return float(val)
    return None


def calculate_goodput_metrics(
    metrics: List[RequestLifecycleMetric],
    goodput_config: Optional[GoodputConfig],
    ttft_values: List[Optional[float]],
    tpot_values: List[Optional[float]],
    ntpot_values: List[Optional[float]],
    request_latency_values: List[float],
    itl_values: List[Optional[float]],
    use_server_output_tokens: bool = False,
    failed_metrics: Optional[List[RequestLifecycleMetric]] = None,
    cancelled_metrics: Optional[List[RequestLifecycleMetric]] = None,
    benchmark_time_seconds: Optional[float] = None,
) -> Optional[dict[str, Any]]:
    has_constraints = bool(goodput_config and goodput_config.constraints)
    failed_list = list(failed_metrics or [])
    cancelled_list = list(cancelled_metrics or [])
    all_records = list(metrics) + failed_list + cancelled_list

    has_per_request_slo = any(
        _numeric_slo(m, "ttft_slo_sec") is not None
        or _numeric_slo(m, "tpot_slo_sec") is not None
        or _numeric_slo(m, "request_latency_slo_sec") is not None
        for m in all_records
    )
    if not has_constraints and not has_per_request_slo:
        return None

    total = len(metrics)
    submitted_total = len(all_records)
    if submitted_total == 0:
        return None

    if benchmark_time_seconds is not None:
        total_benchmark_time = benchmark_time_seconds
    else:
        answered = (list(metrics) + failed_list) or all_records
        total_benchmark_time = max(m.end_time for m in answered) - min(m.start_time for m in answered)

    good_requests_count = 0
    good_total_tokens = 0
    good_output_tokens = 0

    attainment_counts: defaultdict[str, int] = defaultdict(int)
    total_applicable_counts: defaultdict[str, int] = defaultdict(int)

    for i, m in enumerate(metrics):
        is_good = True

        ttft_slo = _numeric_slo(m, "ttft_slo_sec")
        effective_ttft_slo = (
            ttft_slo if ttft_slo is not None else (goodput_config.constraints.get("ttft") if goodput_config else None)
        )
        tpot_slo = _numeric_slo(m, "tpot_slo_sec")
        effective_tpot_slo = (
            tpot_slo if tpot_slo is not None else (goodput_config.constraints.get("tpot") if goodput_config else None)
        )
        req_lat_slo = _numeric_slo(m, "request_latency_slo_sec")
        effective_latency_slo = (
            req_lat_slo
            if req_lat_slo is not None
            else (goodput_config.constraints.get("request_latency") if goodput_config else None)
        )

        effective_itl_slo = goodput_config.constraints.get("itl") if goodput_config else None
        effective_ntpot_slo = goodput_config.constraints.get("ntpot") if goodput_config else None

        if effective_ttft_slo is not None:
            total_applicable_counts["ttft"] += 1
            val = ttft_values[i]
            if val is not None and val <= effective_ttft_slo:
                attainment_counts["ttft"] += 1
            else:
                is_good = False

        if effective_tpot_slo is not None:
            total_applicable_counts["tpot"] += 1
            val = tpot_values[i]
            if val is not None and val <= effective_tpot_slo:
                attainment_counts["tpot"] += 1
            else:
                is_good = False

        if effective_itl_slo is not None:
            total_applicable_counts["itl"] += 1
            val = itl_values[i]
            if val is not None and val <= effective_itl_slo:
                attainment_counts["itl"] += 1
            else:
                is_good = False

        if effective_ntpot_slo is not None:
            total_applicable_counts["ntpot"] += 1
            val = ntpot_values[i]
            if val is not None and val <= effective_ntpot_slo:
                attainment_counts["ntpot"] += 1
            else:
                is_good = False

        if effective_latency_slo is not None:
            total_applicable_counts["request_latency"] += 1
            val = request_latency_values[i]
            if val is not None and val <= effective_latency_slo:
                attainment_counts["request_latency"] += 1
            else:
                is_good = False

        if is_good:
            good_requests_count += 1
            in_tokens = m.info.request_metrics.text.input_tokens
            out_tokens = effective_output_tokens(m.info.response_metrics, use_server_output_tokens)
            good_output_tokens += out_tokens
            good_total_tokens += in_tokens + out_tokens

    goodput_percentage = (good_requests_count / total * 100) if total > 0 else 0.0
    submitted_attainment_percentage = (good_requests_count / submitted_total * 100) if submitted_total > 0 else 0.0
    request_goodput = good_requests_count / total_benchmark_time if total_benchmark_time > 0 else 0.0
    token_goodput = good_total_tokens / total_benchmark_time if total_benchmark_time > 0 else 0.0
    output_token_goodput = good_output_tokens / total_benchmark_time if total_benchmark_time > 0 else 0.0

    result = {
        "goodput_percentage": goodput_percentage,
        "submitted_attainment_percentage": submitted_attainment_percentage,
        "request_goodput": request_goodput,
        "token_goodput": token_goodput,
        "output_token_goodput": output_token_goodput,
        "good_requests": good_requests_count,
        "good_output_tokens": good_output_tokens,
        "total_requests": total,
        "submitted_requests": submitted_total,
    }

    for k in total_applicable_counts:
        if total_applicable_counts[k] > 0:
            result[f"{k}_attainment_percentage"] = attainment_counts[k] / total_applicable_counts[k] * 100

    return result


def _ratio(num: Optional[float], den: Optional[float]) -> Optional[float]:
    if num is None or den is None or den <= 0:
        return None
    return (num / den) * 100.0


def summarize_prometheus_metrics(metrics: ModelServerMetrics) -> ResponsesSummary:
    return ResponsesSummary(
        benchmark_time_seconds=0.0,
        load_summary={},  # model server doesn't report failed requests
        failures={},
        successes={
            "count": metrics.requests.total,
            "rate": metrics.requests.per_second,
            "prompt_len": {"mean": metrics.prompt_tokens.avg, "rate": metrics.prompt_tokens.per_second},
            "output_len": {"mean": metrics.output_tokens.avg, "rate": metrics.output_tokens.per_second},
            "queue_len": {"mean": metrics.queue_length.avg},
            "request_latency": metrics.request_latency.as_summary(),
            "time_to_first_token": metrics.time_to_first_token.as_summary(),
            "time_per_output_token": metrics.time_per_output_token.as_summary(),
            "kv_cache_usage_percentage": metrics.kv_cache_usage.as_summary(),
            "num_requests_swapped": {"mean": metrics.num_requests_swapped.total},
            "num_preemptions_total": {"mean": metrics.num_preemptions_total.total},
            "prefix_cache_hit_percent": {"mean": _ratio(metrics.prefix_cache_hits.total, metrics.prefix_cache_queries.total)},
            "inter_token_latency": metrics.inter_token_latency.as_summary(),
            "num_requests_running": {"mean": metrics.num_requests_running.avg},
            "request_queue_time": metrics.request_queue_time.as_summary(),
            "request_inference_time": metrics.request_inference_time.as_summary(),
            "request_prefill_time": metrics.request_prefill_time.as_summary(),
            "request_decode_time": metrics.request_decode_time.as_summary(),
            "request_prompt_tokens": metrics.request_prompt_tokens.as_summary(),
            "request_generation_tokens": metrics.request_generation_tokens.as_summary(),
            "request_max_num_generation_tokens": metrics.request_max_num_generation_tokens.as_summary(),
            "request_params_n": metrics.request_params_n.as_summary(),
            "request_params_max_tokens": metrics.request_params_max_tokens.as_summary(),
            "request_success_count": metrics.request_success_count.total,
            "iteration_tokens": metrics.iteration_tokens.as_summary(),
            "prompt_tokens_cached": metrics.prompt_tokens_cached.total,
            "external_prefix_cache_hit_percent": {
                "mean": _ratio(metrics.external_prefix_cache_hits.total, metrics.external_prefix_cache_queries.total)
            },
            "mm_cache_hit_percent": {"mean": _ratio(metrics.mm_cache_hits.total, metrics.mm_cache_queries.total)},
            "corrupted_requests": metrics.corrupted_requests.total,
            "request_prefill_kv_computed_tokens": metrics.request_prefill_kv_computed_tokens.as_summary(),
            "kv_block_idle_before_evict": metrics.kv_block_idle_before_evict.as_summary(),
            "kv_block_lifetime": metrics.kv_block_lifetime.as_summary(),
            "kv_block_reuse_gap": metrics.kv_block_reuse_gap.as_summary(),
        },
    )


def _chunk_content(data: Any) -> Optional[str]:
    """Content text from a parsed stream chunk.

    Chat/completions choices, a Responses text delta, an Anthropic text delta, a bare text chunk or an Ollama line.
    """
    if choices := data.get("choices"):
        delta = choices[0]
        text = delta.get("text") or delta.get("delta", {}).get("content")
        if text:
            return str(text)
    elif data.get("type") == "response.output_text.delta":
        # The Responses event's delta is the new text itself, not an object.
        if isinstance(text := data.get("delta"), str) and text:
            return text
    elif delta := data.get("delta"):
        if isinstance(delta, dict) and (text := delta.get("text")):
            return str(text)
    elif data.get("type") == "content_block_start":
        block = data.get("content_block") or {}
        if isinstance(block, dict) and block.get("type") == "text" and block.get("text"):
            return str(block["text"])
    elif isinstance(text := data.get("text"), str) and text:
        # A chunk that is only its new text, as sglang_generate records its chunks.
        return text
    elif text := ollama_output_text(data):
        return text
    return None


def _extract_chunk_text(chunk_str: str) -> Optional[str]:
    """Extract text content from an SSE streaming response JSON chunk."""
    try:
        return _chunk_content(json.loads(chunk_str))
    except (json.JSONDecodeError, IndexError, TypeError, AttributeError):
        return None


def _extract_chunk_reasoning(data: dict[str, Any]) -> Optional[str]:
    """Reasoning text from a parsed stream chunk.

    OpenAI-style delta fields, a Responses reasoning delta, an Anthropic thinking event or an Ollama line.
    """
    if choices := data.get("choices"):
        delta = choices[0].get("delta") or {}
        return reasoning_field(delta) if isinstance(delta, dict) else None
    event_type = data.get("type")
    if event_type == "response.reasoning_text.delta":
        reasoning = data.get("delta")
        return reasoning if isinstance(reasoning, str) and reasoning else None
    if event_type == "content_block_delta":
        delta = data.get("delta") or {}
        if isinstance(delta, dict) and delta.get("type") == "thinking_delta" and (thinking := delta.get("thinking")):
            return str(thinking)
    elif event_type == "content_block_start":
        block = data.get("content_block") or {}
        if isinstance(block, dict) and block.get("type") == "thinking" and (thinking := block.get("thinking")):
            return str(thinking)
    elif event_type is None:
        return ollama_reasoning_text(data)
    return None


def _extract_chunk_generated_texts(chunk_str: str) -> list[str]:
    """Generated text in an SSE chunk, one entry per channel: reasoning, then content (#559).

    Kept apart because the server generated them as separate tokens. Joined, the
    last reasoning word and the first content word can tokenize as one.
    """
    try:
        data = json.loads(chunk_str)
        texts = [_extract_chunk_reasoning(data), _chunk_content(data)]
        texts.extend(fragment for _, fragment in [*tool_name_deltas(data), *tool_argument_deltas(data)])
    except (json.JSONDecodeError, IndexError, TypeError, AttributeError):
        return []
    return [text for text in texts if text]


def correct_streamed_response_metrics(m: RequestLifecycleMetric, tokenizer: Optional[CustomTokenizer]) -> bool:
    """Re-derive output_token_times for a streamed response from its raw chunks.

    Mutates m.info.response_metrics in place so that the summary, per-stage, and
    per-request reports all see the same tokenizer-corrected token timings.
    Returns True if the tokenizer-derived token count doesn't match the
    server-reported output count (completion_tokens / output_tokens).

    A response that returned token ids already has one arrival time per id. It
    is left as is and compared with the server count exactly, tool turns too.
    """
    if isinstance(m.info.response_metrics, StreamedResponseMetrics) and m.info.response_metrics.token_ids_returned:
        server_tokens = server_reported_tokens(m.info.response_metrics.server_usage, SERVER_OUTPUT_TOKEN_KEYS)
        return server_tokens is not None and len(m.info.response_metrics.output_token_times) != server_tokens

    if not (
        isinstance(m.info.response_metrics, StreamedResponseMetrics)
        and (
            m.info.response_metrics.response_chunks
            or m.info.response_metrics.reasoning_chunks
            or m.info.response_metrics.tool_chunks
            or m.info.response_metrics.has_tool_calls
        )
        and tokenizer
    ):
        return False

    expected_output_tokens = server_reported_tokens(m.info.response_metrics.server_usage, SERVER_OUTPUT_TOKEN_KEYS)
    output_token_times = retokenize_output_token_times(m.info.response_metrics, tokenizer)
    m.info.response_metrics.output_token_times = output_token_times
    # Do not overwrite output_tokens with the per-chunk sum. Keep the API layer's whole-message
    # count_tokens value, and surface the exact server count as `output_tokens`. See #564.

    if expected_output_tokens is None:
        return False
    if m.info.response_metrics.has_tool_calls:
        return abs(len(output_token_times) - expected_output_tokens) > max(
            TOOL_TOKEN_AGREEMENT_ABS_TOL,
            TOOL_TOKEN_AGREEMENT_REL_TOL * max(len(output_token_times), expected_output_tokens),
        )
    return len(output_token_times) != expected_output_tokens


def retokenize_output_token_times(response_metrics: StreamedResponseMetrics, tokenizer: CustomTokenizer) -> list[float]:
    """One timestamp per generated token, from re-tokenizing the raw text, reasoning and tool argument chunks."""
    output_token_times: list[float] = []
    token_cache = getattr(tokenizer, "_count_tokens_cache", None)
    if not isinstance(token_cache, dict):
        token_cache = {}
        try:
            tokenizer._count_tokens_cache = token_cache  # type: ignore[attr-defined]
        except Exception:
            token_cache = None

    # Content and reasoning-only chunks, in arrival order. The server counts
    # reasoning tokens in completion_tokens, so they belong on the timeline
    # and in the mismatch accounting alike (#559).
    chunks = heapq.merge(
        zip(response_metrics.chunk_times, response_metrics.response_chunks, strict=True),
        zip(response_metrics.reasoning_chunk_times, response_metrics.reasoning_chunks, strict=True),
        zip(response_metrics.tool_chunk_times, response_metrics.tool_chunks, strict=True),
        key=lambda pair: pair[0],
    )
    for chunk_time, chunk_str in chunks:
        tokens_in_chunk = 0
        for text in _extract_chunk_generated_texts(chunk_str):
            # Count each chunk as a sequence fragment (add_special_tokens=False): re-tokenizing a
            # chunk with special tokens prepends a BOS per chunk, which inflates the count (~2x at
            # one token per chunk) and, since these timestamps are the basis for ITL, deflates ITL
            # by the same factor. See #564.
            if token_cache is not None and text in token_cache:
                tokens_in_text = token_cache[text]
            else:
                tokens_in_text = tokenizer.count_tokens(text, add_special_tokens=False)
                if token_cache is not None and len(token_cache) < 8192:
                    token_cache[text] = tokens_in_text
            tokens_in_chunk += tokens_in_text

        if tokens_in_chunk > 0:
            # Assign every token in a chunk the chunk's arrival time to match user-perceived
            # latency: intra-chunk ITL is 0, inter-chunk ITL absorbs the full gap. TPOT still
            # reports the smoothed average.
            output_token_times.extend([chunk_time] * tokens_in_chunk)

    return output_token_times


def first_content_token_time(response_metrics: StreamedResponseMetrics) -> Optional[float]:
    """Arrival time of the first content chunk, skipping reasoning.

    chunk_times is the content channel alone. A record with no chunk_times
    and no reasoning or tool calls predates the split, so its output_token_times is content.
    """
    if response_metrics.chunk_times:
        # Tokenizer correction drops chunks that re-tokenize to nothing from the
        # timeline. Skipping them here too keeps TTFO from landing before TTFT.
        token_times = set(response_metrics.output_token_times)
        return next((t for t in response_metrics.chunk_times if t in token_times), None)
    if response_metrics.output_token_times and not (
        response_metrics.reasoning_chunk_times or response_metrics.tool_chunk_times or response_metrics.has_tool_calls
    ):
        return response_metrics.output_token_times[0]
    return None


def first_output_token_time(response_metrics: StreamedResponseMetrics) -> Optional[float]:
    """First non-reasoning output: answer text, tool name, or tool arguments."""
    candidates = list(response_metrics.tool_chunk_times)
    if (content_time := first_content_token_time(response_metrics)) is not None:
        candidates.append(content_time)
    # Mixed reasoning/tool chunks are stored in the reasoning channel once.
    for timestamp, chunk in zip(response_metrics.reasoning_chunk_times, response_metrics.reasoning_chunks, strict=False):
        try:
            data = json.loads(chunk)
            if any(fragment for _, fragment in [*tool_name_deltas(data), *tool_argument_deltas(data)]):
                candidates.append(timestamp)
        except (json.JSONDecodeError, TypeError, AttributeError):
            continue
    token_times = set(response_metrics.output_token_times)
    return min((t for t in candidates if t in token_times), default=None)


def compute_request_latency_metrics(m: RequestLifecycleMetric, use_server_output_tokens: bool = False) -> dict[str, Any]:
    """Compute per-request latency metrics for a single successful request.

    Uses the same formulas as the aggregation loop in summarize_requests() so
    per-request values stay consistent with the summary/per-stage reports.
    The report applies correct_streamed_response_metrics() first. The runtime
    metrics call this during the run on the raw chunk times: TTFT, TPOT and
    NTPOT come out the same either way, ITL does not.
    """
    request_latency = m.end_time - m.start_time
    response_metrics = m.info.response_metrics

    # NTPOT: (End - Start) / Output Tokens. Not measurable without output tokens
    # (e.g. embeddings), so None rather than a fabricated 0.0, matching the
    # llm-d benchmark report (reportgen/br/v0_2/adapter.py).
    tpot_output_tokens = effective_output_tokens(response_metrics, use_server_output_tokens)
    ntpot: Optional[float] = request_latency / tpot_output_tokens if tpot_output_tokens > 0 else None

    ttft: Optional[float] = None
    ttfo: Optional[float] = None
    tpot: Optional[float] = None
    itl: Optional[float] = None
    itl_deltas: List[float] = []

    # output_token_times holds every generated token, reasoning included
    # (#559): the server generates and counts reasoning tokens like any other,
    # so TTFT, TPOT and ITL do too. Decode intervals need distinct arrival times.
    if isinstance(response_metrics, StreamedResponseMetrics) and response_metrics.output_token_times:
        # TTFT: First Token Time - Start Time
        ttft = response_metrics.output_token_times[0] - m.start_time

        # Time to first output token includes answer text and tool output,
        # but excludes reasoning. A reasoning-only turn has no TTFO.
        if (first_content := first_output_token_time(response_metrics)) is not None:
            ttfo = first_content - m.start_time

        if any(t != response_metrics.output_token_times[0] for t in response_metrics.output_token_times):
            # TPOT: (Last Token Time - First Token Time) / (Num Output Tokens - 1)
            duration = response_metrics.output_token_times[-1] - response_metrics.output_token_times[0]
            if tpot_output_tokens > 1:
                tpot = duration / (tpot_output_tokens - 1)

            itl_deltas = [
                t2 - t1
                for t1, t2 in zip(response_metrics.output_token_times, response_metrics.output_token_times[1:], strict=False)
            ]
            if itl_deltas:
                itl = sum(itl_deltas) / len(itl_deltas)
    return {
        "request_latency": request_latency,
        "normalized_time_per_output_token": ntpot,
        "time_to_first_token": ttft,
        "time_to_first_output_token": ttfo,
        "time_per_output_token": tpot,
        "tpot_output_tokens": tpot_output_tokens if response_metrics is not None else None,
        "inter_token_latency": itl,
        "inter_token_latency_deltas": itl_deltas,
    }


def series_values(m: RequestLifecycleMetric, use_server_output_tokens: bool = False) -> dict[str, float]:
    """One finished request's value for each expression series it has one for, by the report's formulas.

    The runtime metrics read the run's results through this, so they carry the
    numbers the report will. ``schedule_delay`` is there for every request, the
    other series for successful ones. ``error`` is not: it is ``m.error``.
    ``output_tokens`` is the count ``effective_output_tokens`` gives.
    """
    values = {"schedule_delay": m.start_time - m.scheduled_time}
    if m.error is not None:
        return values
    values["prompt_tokens"] = float(m.info.request_metrics.text.input_tokens)
    values["output_tokens"] = float(effective_output_tokens(m.info.response_metrics, use_server_output_tokens))
    latency = compute_request_latency_metrics(m, use_server_output_tokens)
    for name, series in SERIES.items():
        value = latency.get(series.report_field) if series.report_field else None
        if value is not None:
            values[name] = float(value)
    return values


def summarize_requests(
    metrics: List[RequestLifecycleMetric],
    percentiles: List[float],
    stage_rate: Optional[float] = None,
    stage_concurrency: Optional[int] = None,
    goodput_config: Optional[GoodputConfig] = None,
    tokenizer: Optional[CustomTokenizer] = None,
    use_server_output_tokens: bool = False,
    max_error_messages: int = 100,
    stage_concurrency_expression: Optional[str] = None,
) -> ResponsesSummary:
    all_successful: List[RequestLifecycleMetric] = [x for x in metrics if x.error is None]
    all_cancelled: List[RequestLifecycleMetric] = [x for x in metrics if is_stage_teardown_cancelled(x.error)]
    all_failed: List[RequestLifecycleMetric] = [
        x for x in metrics if x.error is not None and not is_stage_teardown_cancelled(x.error)
    ]

    # The throughput window spans the requests that got an answer. A cancelled request's end_time is when the load
    # generator cancelled it, up to stage_teardown_grace_seconds after the stage ended, so counting it would stretch
    # benchmark_time_seconds and lower every *_per_sec figure compared with the same run had those requests finished
    # before the stage did. Only when every request was cancelled does the window fall back to all of them.
    answered = (all_successful + all_failed) or metrics
    # A stage that sent nothing (a zero rate) has no window: both spans are 0.
    total_time = max(x.end_time for x in answered) - min(x.start_time for x in answered) if answered else 0.0

    schedule_deltas = [x.start_time - x.scheduled_time for x in metrics]
    send_duration = max(x.start_time for x in metrics) - min(x.start_time for x in metrics) if metrics else 0.0

    load_summary: dict[Any, Any] = {
        "count": len(metrics),
        "schedule_delay": summarize(schedule_deltas, percentiles),
    }

    if stage_rate is not None:
        # n sends span n - 1 gaps, so the sustained rate is (n - 1) / send_duration (#821).
        # Guard against zero send_duration to avoid ZeroDivisionError when all
        # requests have identical start times or there is only a single request.
        # The same guard reports 0.0 for a stage that sent nothing.
        achieved_rate = (len(metrics) - 1) / send_duration if send_duration > 0 else 0.0
        load_summary = {
            "count": len(metrics),
            "schedule_delay": summarize(schedule_deltas, percentiles),
            "send_duration": send_duration,
            "requested_rate": stage_rate,
            "achieved_rate": achieved_rate,
        }
        if stage_concurrency_expression is not None:
            # A varying level has no single fixed concurrency; record its peak
            # and expression separately so fixed-concurrency consumers do not
            # misread the peak as a steady-state level.
            load_summary["concurrency_expression"] = stage_concurrency_expression
            if stage_concurrency is not None:
                load_summary["peak_concurrency"] = stage_concurrency
        elif stage_concurrency is not None:
            load_summary["concurrency"] = stage_concurrency

    # --- Pre-calculate Metrics for all successful requests ---
    # We maintain 1:1 mapping with 'all_successful' to pass to SLO calculator

    ntpot_values: List[Optional[float]] = []  # Optional: None without output tokens
    tpot_values: List[Optional[float]] = []  # Optional: None if not streamable
    ttft_values: List[Optional[float]] = []  # Optional: None if not streamable
    ttfo_values: List[Optional[float]] = []  # Optional: None if not streamable or no content
    request_latency_values: List[float] = []
    itl_values: List[Optional[float]] = []
    inter_token_latencies: List[float] = []

    mismatched_requests = 0
    tool_mismatched_requests = 0
    # Why the server said it stopped, and how often it delivered fewer tokens
    # than max_tokens asked for (#655). Both stay observations over successes
    # rather than reclassifying HTTP 200 responses as failures; requests that
    # fell short with ignore_eos set in their wire body are also counted in
    # ignore_eos_shortfalls so report validation can warn on them.
    finish_reason_counts: dict[str, int] = defaultdict(int)
    output_shortfalls = 0
    ignore_eos_shortfalls = 0
    for m in all_successful:
        if correct_streamed_response_metrics(m, tokenizer):
            if isinstance(m.info.response_metrics, StreamedResponseMetrics) and m.info.response_metrics.has_tool_calls:
                tool_mismatched_requests += 1
            else:
                mismatched_requests += 1

        if (response_metrics := m.info.response_metrics) is not None and isinstance(response_metrics.finish_reason, str):
            finish_reason_counts[response_metrics.finish_reason] += 1
        delivered = reported_output_tokens(m.info.response_metrics)
        if isinstance(m.max_tokens, int) and delivered is not None and delivered < m.max_tokens:
            output_shortfalls += 1
            if m.ignore_eos is True:
                ignore_eos_shortfalls += 1

        latency = compute_request_latency_metrics(m, use_server_output_tokens)
        request_latency_values.append(latency["request_latency"])
        ntpot_values.append(latency["normalized_time_per_output_token"])
        ttft_values.append(latency["time_to_first_token"])
        ttfo_values.append(latency["time_to_first_output_token"])
        tpot_values.append(latency["time_per_output_token"])
        itl_values.append(latency["inter_token_latency"])
        inter_token_latencies.extend(latency["inter_token_latency_deltas"])

    # --- Calculate Goodput Metrics ---
    goodput_metrics = calculate_goodput_metrics(
        all_successful,
        goodput_config,
        ttft_values,
        tpot_values,
        ntpot_values,
        request_latency_values,
        itl_values,
        use_server_output_tokens=use_server_output_tokens,
        failed_metrics=all_failed,
        cancelled_metrics=all_cancelled,
        benchmark_time_seconds=total_time,
    )

    # --- Filter lists for summarization (remove Nones) ---
    valid_tpot = [v for v in tpot_values if v is not None]
    valid_ntpot = [v for v in ntpot_values if v is not None]
    valid_ttft = [v for v in ttft_values if v is not None]
    valid_ttfo = [v for v in ttfo_values if v is not None]

    request_sizes = [len(x.request_data.encode("utf-8")) for x in all_successful]
    request_media = {
        modality: [getattr(s.info.request_metrics, modality) for s in all_successful] for modality in MEDIA_FIELDS
    }
    response_media = {
        modality: [getattr(s.info.response_metrics, modality, None) for s in all_successful] for modality in MEDIA_FIELDS
    }

    successes_dict: dict[str, Any] = {
        "count": len(all_successful),
        "latency": {
            "request_latency": summarize_latency(request_latency_values, percentiles),
            "normalized_time_per_output_token": summarize_latency(valid_ntpot, percentiles),
            "time_per_output_token": summarize_latency(valid_tpot, percentiles),
            "time_to_first_token": summarize_latency(valid_ttft, percentiles),
            "time_to_first_output_token": summarize_latency(valid_ttfo, percentiles),
            "inter_token_latency": summarize_latency(inter_token_latencies, percentiles),
        },
        "throughput": {
            "input_tokens_per_sec": (
                sum(safe_float(x.info.request_metrics.text.input_tokens) for x in all_successful) / total_time
                if total_time > 0
                else 0.0
            ),
            "output_tokens_per_sec": (
                sum(effective_output_tokens(x.info.response_metrics, use_server_output_tokens) for x in all_successful)
                / total_time
                if total_time > 0
                else 0.0
            ),
            "total_tokens_per_sec": (
                sum(
                    safe_float(x.info.request_metrics.text.input_tokens)
                    + effective_output_tokens(x.info.response_metrics, use_server_output_tokens)
                    for x in all_successful
                )
                / total_time
                if total_time > 0
                else 0.0
            ),
            "requests_per_sec": (len(all_successful) / total_time if total_time > 0 else 0.0),
            "images_per_sec": media_rate(request_media["image"], total_time),
            "videos_per_sec": media_rate(request_media["video"], total_time),
            "audios_per_sec": media_rate(request_media["audio"], total_time),
        },
        "request_size_bytes": summarize([float(x) for x in request_sizes], percentiles),
        "image": summarize_media(request_media["image"], "image", percentiles),
        "video": summarize_media(request_media["video"], "video", percentiles),
        "audio": summarize_media(request_media["audio"], "audio", percentiles),
        "prompt_tokens": summarize_prompt_token_usage(all_successful, percentiles),
        "output_len": summarize(
            [
                float(v)
                for success in all_successful
                if success.info.response_metrics and (v := success.info.response_metrics.output_tokens) is not None
            ],
            percentiles,
        ),
        "output_tokens": summarize_output_token_usage(all_successful, percentiles),
        "token_count_mismatches": mismatched_requests,
        "tool_token_count_mismatches": tool_mismatched_requests,
        # How many of the requests behind the two counters above were checked
        # against returned token ids, so a zero there says which check passed.
        "requests_with_token_ids": sum(
            1
            for success in all_successful
            if isinstance(success.info.response_metrics, StreamedResponseMetrics)
            and success.info.response_metrics.token_ids_returned
        ),
        # Keyed by side, not by the sibling field names: the values count requests,
        # and a prompt_tokens/output_tokens key here would read as a token count.
        "client_fallback_requests": {
            "prompt": count_client_fallbacks(all_successful, SERVER_PROMPT_TOKEN_KEYS),
            "output": count_client_fallbacks(all_successful, SERVER_OUTPUT_TOKEN_KEYS),
        },
        "finish_reasons": dict(sorted(finish_reason_counts.items(), key=lambda kv: (-kv[1], kv[0]))),
        "output_shortfalls": output_shortfalls,
        "ignore_eos_shortfalls": ignore_eos_shortfalls,
    }
    if goodput_metrics:
        successes_dict["goodput_metrics"] = goodput_metrics
    # Response media is reported only when some response returned it, so a text
    # run's report keeps its shape.
    for modality, payloads in response_media.items():
        if any(payload is not None for payload in payloads):
            successes_dict[f"output_{modality}"] = summarize_media(payloads, modality, percentiles)
            successes_dict["throughput"][f"output_{modality}s_per_sec"] = media_rate(payloads, total_time)

    return ResponsesSummary(
        # A cancelled request fits neither recovered nor failed_after_retry, so it
        # is left out rather than break that partition.
        retries=summarize_retries(all_successful + all_failed, percentiles),
        cancelled=summarize_cancelled(all_cancelled, percentiles),
        benchmark_time_seconds=total_time,
        load_summary=load_summary,
        successes=successes_dict,
        failures={
            "count": len(all_failed),
            "request_latency": summarize([(failed.end_time - failed.start_time) for failed in all_failed], percentiles),
            "prompt_tokens": summarize_prompt_token_usage(all_failed, percentiles),
            "by_label": build_error_counts(
                [(m.error.error_type, m.error.error_msg, m.session_id) for m in all_failed if m.error is not None],
                max_error_messages,
            ),
        },
    )


_SLO_FIELDS = ("ttft_slo_sec", "tpot_slo_sec", "request_latency_slo_sec")


def build_per_request_lifecycle_entry(
    metric: RequestLifecycleMetric,
    fields: PerRequestFieldsConfig,
    tokenizer: Optional[CustomTokenizer] = None,
    use_server_output_tokens: bool = False,
) -> dict[str, Any]:
    if fields.computed_metrics and metric.error is None:
        # Correct output_token_times from raw chunks before the info dump and computed_metrics
        # below, so both reflect the same tokenizer-corrected timings that summary/per-stage
        # reports use. Skipped when computed_metrics is off so the raw per-request output is
        # untouched.
        correct_streamed_response_metrics(metric, tokenizer)

    entry: dict[str, Any] = {
        "start_time": metric.start_time,
        "end_time": metric.end_time,
        "scheduled_time": metric.scheduled_time,
    }
    if metric.stage_id is not None:
        entry["stage_id"] = metric.stage_id
    if metric.session_id is not None:
        entry["session_id"] = metric.session_id
    if metric.request_session_id is not None:
        entry["request_session_id"] = metric.request_session_id
    # Per-request SLOs, whatever per_request_fields is and on failed and cancelled requests
    # too, so goodput can be rebuilt from this file. A set of requests has goodput metrics
    # when any of them carries an SLO, a failed or cancelled one included.
    for slo_field in _SLO_FIELDS:
        slo = _numeric_slo(metric, slo_field)
        if slo is not None:
            entry[slo_field] = slo

    if fields.request:
        entry["request"] = metric.request_data

    if fields.response:
        entry["response"] = metric.response_data

    if isinstance(metric.max_tokens, int):
        entry["max_tokens"] = metric.max_tokens
    if isinstance(metric.ignore_eos, bool):
        entry["ignore_eos"] = metric.ignore_eos

    if fields.info:
        info = metric.info.model_dump() if metric.info else None
        if info and not fields.response_chunks:
            response_metrics = info.get("response_metrics")
            if isinstance(response_metrics, dict):
                # Reasoning chunks are raw stream JSON too, and most of a reasoning model's stream.
                response_metrics.pop("response_chunks", None)
                response_metrics.pop("reasoning_chunks", None)
                response_metrics.pop("tool_chunks", None)
        entry["info"] = info

    if fields.computed_metrics and metric.error is None:
        latency = compute_request_latency_metrics(metric, use_server_output_tokens)
        response_metrics = metric.info.response_metrics
        entry["computed_metrics"] = {
            "request_latency": latency["request_latency"],
            "normalized_time_per_output_token": latency["normalized_time_per_output_token"],
            "time_to_first_token": latency["time_to_first_token"],
            "time_to_first_output_token": latency["time_to_first_output_token"],
            "time_per_output_token": latency["time_per_output_token"],
            "inter_token_latency": latency["inter_token_latency"],
            "inter_token_latencies": latency["inter_token_latency_deltas"],
            "input_tokens": metric.info.request_metrics.text.input_tokens,
            # output_tokens means the same thing here as in the summary aggregates: the
            # server's count, with the client count as the fallback. output_len is the
            # client-side count alone. tpot_output_tokens is the selected count N:
            # TPOT divides by N - 1 and NTPOT by N, following use_server_output_tokens (#1105).
            "output_tokens": reported_output_tokens(response_metrics),
            "output_len": response_metrics.output_tokens if response_metrics is not None else None,
            "tpot_output_tokens": latency["tpot_output_tokens"],
            "ttft_slo_sec": metric.ttft_slo_sec,
            "tpot_slo_sec": metric.tpot_slo_sec,
        }
        req_lat_slo = _numeric_slo(metric, "request_latency_slo_sec")
        if req_lat_slo is not None:
            entry["computed_metrics"]["request_latency_slo_sec"] = req_lat_slo

    entry["error"] = metric.error.model_dump() if metric.error else None

    return entry


def metric_from_per_request_entry(entry: Mapping[str, object]) -> RequestLifecycleMetric:
    """The inverse of build_per_request_lifecycle_entry: the metric an entry was written from.

    Needs the entry's `info`. Without per_request_fields.request the request data is empty.

    Raises:
        ValidationError: If the entry lacks a field the metric needs.
    """
    computed = entry.get("computed_metrics")
    fields: dict[str, object] = {
        # Older entries have SLOs only under computed_metrics, and no scheduled_time.
        **({field: computed.get(field) for field in _SLO_FIELDS} if isinstance(computed, dict) else {}),
        "scheduled_time": entry.get("start_time"),
        **entry,
        "request_data": entry.get("request") or "",
        "response_data": entry.get("response"),
    }
    info = fields.get("info")
    response = info.get("response_metrics") if isinstance(info, dict) else None
    if isinstance(info, dict) and isinstance(response, dict):
        # The dump has no type tag, and validated as the base type a streamed response would
        # lose its token times. Only a streamed response has chunk_times.
        response_type = StreamedResponseMetrics if "chunk_times" in response else UnaryResponseMetrics
        fields["info"] = {**info, "response_metrics": response_type.model_validate(response)}
    return RequestLifecycleMetric.model_validate(fields)


def _values_when_met(stage_info: StageRuntimeInfo) -> dict[str, Optional[float]]:
    """The readings of the stop condition that held, as a report writes them.

    A term with no reading yet, such as avg_over_last before its window fills, reads NaN. JSON has no
    NaN, so such a reading is written as null and the file stays valid JSON.
    """
    return {term: value if math.isfinite(value) else None for term, value in stage_info.stop_condition_values_when_met.items()}


def _with_stage_stop(contents: object, stage_info: Optional[StageRuntimeInfo]) -> object:
    """A stage's request report with why the stage ended in front of it.

    ``stop_reason`` is what ended the stage, as ``inference_perf_stage_stops_total`` counts it; it is
    left out when nothing the stage was configured with ended it. ``met_at`` and ``values_when_met``
    are added only when a stop condition held.
    """
    if stage_info is None or not isinstance(contents, dict):
        return contents
    stop: dict[str, object] = {}
    if stage_info.stop_reason is not None:
        stop["stop_reason"] = stage_info.stop_reason
    if stage_info.stop_condition_met_at is not None:
        stop["met_at"] = stage_info.stop_condition_met_at
        stop["values_when_met"] = _values_when_met(stage_info)
    return {**stop, **contents}


def _copy_for_stage_report(metric: RequestLifecycleMetric) -> RequestLifecycleMetric:
    """Copy a metric deep enough that correcting its token timings leaves the original as it was."""
    response_metrics = metric.info.response_metrics
    info = metric.info.model_copy(update={"response_metrics": response_metrics.model_copy() if response_metrics else None})
    return metric.model_copy(update={"info": info})


def _corrected_before_br_partial(
    metric: RequestLifecycleMetric, lifecycle_config: RequestLifecycleMetricsReportConfig
) -> bool:
    """Whether the end-of-run pass has corrected this metric's token timings by the time it builds the BR partial.

    generate_reports corrects in place, in every lifecycle report that summarizes or computes
    latencies for a successful request, before it builds the BR partials (and enriches sessions).
    The stage-end pass applies the same corrections, so its partials match.
    """
    if metric.error is not None:
        return False
    if lifecycle_config.summary or lifecycle_config.per_stage:
        return True
    if lifecycle_config.per_request and lifecycle_config.per_request_fields.computed_metrics:
        return True
    return metric.info.lora_adapter is not None and bool(lifecycle_config.per_adapter or lifecycle_config.per_adapter_stage)


class ReportGenerator:
    def __init__(
        self,
        metrics_client: Optional[ServerMetricsClient],
        metrics_collector: RequestMetricCollector,
        config: "Config",
        datagen: Optional[Union["DataGenerator", "SessionGenerator"]] = None,
    ) -> None:
        self.metrics_collector = metrics_collector
        self.metrics_client = metrics_client
        self.config = config
        self.datagen = datagen
        self.session_metrics_collector: Optional[SessionMetricsCollector] = None
        self._tokenizer: Optional[CustomTokenizer] = None
        # One eid for the whole invocation, and one uid per stage, so the BR
        # partials written at stage end and at the end of the run are the same.
        self._br_run_eid: Optional[str] = None
        self._br_run_uids: dict[int, str] = {}

    def get_metrics_collector(self) -> RequestMetricCollector:
        """
        Returns the metrics collector.
        """
        return self.metrics_collector

    def _build_tokenizer(self) -> Optional[CustomTokenizer]:
        """Build the tokenizer the report counts tokens with, if the run has one.

        The run config carries the tokenizer main.py resolved -- the configured path, a
        detected model name, or the model entry's root -- so the report corrects
        streamed token timings the same way the client counted them. A run that resolves
        no tokenizer (the mock server type among them) reports without the correction
        rather than failing.
        """
        if self.config.tokenizer is None or not self.config.tokenizer.pretrained_model_name_or_path:
            return None
        # Imported here, not at module scope: the tests that substitute a tokenizer patch
        # inference_perf.utils.custom_tokenizer.CustomTokenizer, and a module-level binding
        # would resolve before that patch is applied.
        from inference_perf.utils.custom_tokenizer import CustomTokenizer

        return CustomTokenizer(self.config.tokenizer)

    def _rate_stage_ids(self, runtime_parameters: PerfRuntimeParameters) -> List[int]:
        """Stages that report even when they sent nothing, in stage order.

        A stage that sent zero requests is still a stage: its rate was zero,
        or too low to reach one request, or it ended before its first send.
        Only CONSTANT and POISSON runs have rate stages; batch, concurrent,
        trace-replay and session stages are excluded, as is stage -1 (the
        sweep's probe).
        """
        return [
            stage_id for stage_id, info in sorted(runtime_parameters.stages.items()) if self._is_rate_stage(stage_id, info)
        ]

    def _is_rate_stage(self, stage_id: int, info: StageRuntimeInfo) -> bool:
        return (
            self.config.load.type in (LoadType.CONSTANT, LoadType.POISSON) and stage_id >= 0 and info.concurrency_level is None
        )

    def generate_config_report(self) -> ReportFile:
        """
        Generates a report file containing the config.

        Credentials are masked: the report bundle is uploaded to object storage and
        passed around, so it carries the shape of the run and not the keys it used.
        """
        contents = redact(self.config.model_dump(mode="json", by_alias=True), Config)
        return ReportFile(name="config", file_type="yaml", contents=contents)

    async def generate_reports(
        self, report_config: ReportConfig, runtime_parameters: PerfRuntimeParameters
    ) -> List[ReportFile]:
        logger.info("Generating Reports...")
        lifecycle_reports = []
        percentiles = report_config.request_lifecycle.percentiles
        use_server_output_tokens = report_config.request_lifecycle.use_server_output_tokens
        max_error_messages = report_config.request_lifecycle.max_error_messages

        tokenizer = self._get_tokenizer()

        # The reports describe the run without its warmup stages, as they do without the sweep's probe (stage -1).
        # Only summary_prometheus_metrics and the raw time series span the whole run.
        warmup_stage_ids = {stage_id for stage_id, info in runtime_parameters.stages.items() if info.warmup}
        if warmup_stage_ids:
            logger.info(f"Leaving warmup stage(s) {sorted(warmup_stage_ids)} out of the reports")
            runtime_parameters = PerfRuntimeParameters(
                start_time=runtime_parameters.start_time,
                duration=runtime_parameters.duration,
                model_server_metrics=runtime_parameters.model_server_metrics,
                stages={k: v for k, v in runtime_parameters.stages.items() if k not in warmup_stage_ids},
            )

        # Filter out the preprocessing stage -1 and the warmup stages
        request_metrics = [
            metric
            for metric in self.metrics_collector.get_metrics()
            if metric.stage_id is not None and metric.stage_id >= 0 and metric.stage_id not in warmup_stage_ids
        ]

        if report_config.request_lifecycle.summary:
            if len(request_metrics) != 0:
                report_file = ReportFile(
                    name="summary_lifecycle_metrics",
                    contents=summarize_requests(
                        request_metrics,
                        percentiles,
                        goodput_config=report_config.goodput,
                        tokenizer=tokenizer,
                        use_server_output_tokens=use_server_output_tokens,
                        max_error_messages=max_error_messages,
                    ).model_dump(),
                )
                lifecycle_reports.append(report_file)

        if report_config.request_lifecycle.per_stage:
            stage_buckets: dict[int, List[RequestLifecycleMetric]] = defaultdict(list)
            for metric in request_metrics:
                if metric.stage_id is not None:
                    stage_buckets[metric.stage_id].append(metric)
            # No metric names a stage that sent nothing. It still gets a
            # report, with a count of 0.
            for stage_id in self._rate_stage_ids(runtime_parameters):
                stage_buckets.setdefault(stage_id, [])
            for stage_id, metrics in stage_buckets.items():
                lifecycle_reports.append(
                    self._stage_lifecycle_report(
                        stage_id, metrics, runtime_parameters.stages[stage_id], report_config, tokenizer
                    )
                )

        if report_config.request_lifecycle.per_request:
            fields = report_config.request_lifecycle.per_request_fields
            report_file = ReportFile(
                name="per_request_lifecycle_metrics",
                contents=[
                    build_per_request_lifecycle_entry(metric, fields, tokenizer, use_server_output_tokens)
                    for metric in request_metrics
                ],
            )
            lifecycle_reports.append(report_file)

        if report_config.request_lifecycle.per_adapter:
            adapter_buckets: dict[Optional[str], List[RequestLifecycleMetric]] = defaultdict(list)
            for metric in request_metrics:
                if metric.info.lora_adapter is not None:
                    adapter_buckets[metric.info.lora_adapter].append(metric)
            for adapter, metrics in adapter_buckets.items():
                report_file = ReportFile(
                    name=f"adapter_{adapter}_lifecycle_metrics",
                    contents=summarize_requests(
                        metrics,
                        percentiles,
                        goodput_config=report_config.goodput,
                        tokenizer=tokenizer,
                        use_server_output_tokens=use_server_output_tokens,
                        max_error_messages=max_error_messages,
                    ).model_dump(),
                )
                lifecycle_reports.append(report_file)

        if report_config.request_lifecycle.per_adapter_stage:
            # Group by (adapter, stage_id) tuple
            adapter_stage_buckets: dict[tuple[Optional[str], int], List[RequestLifecycleMetric]] = defaultdict(list)
            for metric in request_metrics:
                if metric.stage_id is not None and metric.info.lora_adapter is not None:
                    adapter_stage_buckets[(metric.info.lora_adapter, metric.stage_id)].append(metric)
            for (adapter, stage_id), metrics in adapter_stage_buckets.items():
                lifecycle_reports.append(
                    self._adapter_stage_lifecycle_report(
                        adapter, stage_id, metrics, runtime_parameters.stages[stage_id], report_config, tokenizer
                    )
                )

        # Per-stage Prometheus summaries for the BR0.2 partials, kept only if the whole
        # section succeeds: no partial carries metrics the native report dropped.
        stage_server_metrics: Dict[int, ModelServerMetrics] = {}
        raw_server_series: list[PrometheusRangeSeries] | None = None
        if report_config.prometheus:
            # This runs after the load has already been sent; a failure here must cost the
            # Prometheus section, not the lifecycle reports the run already produced.
            try:
                collected: Dict[int, ModelServerMetrics] = {}
                lifecycle_reports.extend(
                    self.generate_prometheus_metrics_report(runtime_parameters, report_config.prometheus, collected)
                )
                stage_server_metrics = collected
            except Exception:
                logger.exception("Prometheus metrics report generation failed; continuing without it")
            if report_config.prometheus.raw_time_series:
                try:
                    time_series_reports, collected_series = self.generate_prometheus_time_series(
                        runtime_parameters, report_config.prometheus
                    )
                    lifecycle_reports.extend(time_series_reports)
                    # Assigned only once the files are queued: a partial that
                    # links to the raw artifact must never outlive a failed export.
                    raw_server_series = collected_series
                except Exception:
                    logger.exception("Prometheus time-series export failed; continuing with the other reports")

        # Session metrics are enriched once, ahead of the partial-report loop:
        # the BR0.2 partial carries the same per-session token totals the native
        # session reports render, and _enrich_sessions is what derives them from
        # the request metrics. Bucketing by stage_id mirrors br_stage_buckets
        # below so each stage's partial gets exactly its own sessions.
        session_metrics: List[SessionLifecycleMetric] = []
        session_metrics_by_stage: dict[int, List[SessionLifecycleMetric]] = defaultdict(list)
        # Stages whose session counts the partial has to report. A stage cut
        # short by max_stage_duration whose sessions all stranded leaves no
        # request metric either, so it would be missing from br_stage_buckets
        # below; generate_session_reports emits a per-stage file for it, and the
        # partial has to match.
        session_stage_ids: set[int] = set()
        if self.session_metrics_collector and report_config.session_lifecycle:
            session_metrics = [m for m in self.session_metrics_collector.get_metrics() if m.stage_id not in warmup_stage_ids]
            self._enrich_sessions(session_metrics, request_metrics, use_server_output_tokens)
            for session_metric in session_metrics:
                session_metrics_by_stage[session_metric.stage_id].append(session_metric)
                session_stage_ids.add(session_metric.stage_id)
            for stage_id, stage_runtime_info in runtime_parameters.stages.items():
                if stage_runtime_info.sessions_not_completed_active or stage_runtime_info.sessions_not_completed_pending:
                    session_stage_ids.add(stage_id)

        # a rate stage that sent nothing gets a partial too: its window, and no results
        rate_stage_ids = set(self._rate_stage_ids(runtime_parameters))
        if request_metrics or session_stage_ids or rate_stage_ids:
            # Always emit the inference-perf slice of a BR0.2 report per stage,
            # alongside the native inference-perf reports. Downstream composers
            # (llm-d-benchmark CLI, wrappers, ad-hoc yq merges) layer their
            # own partials on top to produce a full BR0.2 document.
            # Imported here rather than at module top: the br.v0_2 adapter
            # imports effective_output_tokens from this module.
            from inference_perf.reportgen.br.v0_2.adapter import build_resource_time_series

            br_stage_buckets: dict[int, List[RequestLifecycleMetric]] = defaultdict(list)
            for metric in request_metrics:
                if metric.stage_id is not None:
                    br_stage_buckets[metric.stage_id].append(metric)
            raw_path = self._server_time_series_path() if raw_server_series is not None else None
            for br_stage_id in sorted(set(br_stage_buckets) | session_stage_ids | rate_stage_ids):
                stage_info = runtime_parameters.stages.get(br_stage_id)
                time_series = (
                    build_resource_time_series(
                        raw_server_series, runtime_parameters.model_server_metrics, stage_info.start_time, stage_info.end_time
                    )
                    if raw_server_series and stage_info is not None
                    else None
                )
                lifecycle_reports.append(
                    self._br_partial_report(
                        br_stage_id,
                        br_stage_buckets.get(br_stage_id, []),
                        stage_info,
                        tokenizer,
                        use_server_output_tokens,
                        session_metrics_by_stage.get(br_stage_id, []),
                        stage_server_metrics.get(br_stage_id),
                        time_series,
                        raw_path,
                    )
                )

        # Session-level reports (OTel agentic workloads only)
        if self.session_metrics_collector and report_config.session_lifecycle:
            session_reports = self.generate_session_reports(
                session_metrics,
                report_config.session_lifecycle,
                percentiles,
                runtime_parameters,
                max_error_messages,
            )
            lifecycle_reports.extend(session_reports)

        # Batch reports (load.type batch only). Imported here rather than at module top: that module imports
        # summarize from this one.
        from inference_perf.reportgen.batch.lifecycle import batch_lifecycle_reports

        lifecycle_reports.extend(
            batch_lifecycle_reports(runtime_parameters.stages, report_config.batch_lifecycle, percentiles, max_error_messages)
        )

        lifecycle_reports.append(self.generate_config_report())

        # Validate the assembled report set and emit the findings as their own
        # validation.json report. Validation never takes down report emission
        # and never fails the run: errors mean the report set is internally
        # inconsistent (a bug in inference-perf), and they surface in the logs
        # and in validation.json for test tiers to assert on.
        try:
            from inference_perf.reportgen.validation import validate_reports

            lifecycle_reports.append(validate_reports(lifecycle_reports))
        except Exception:
            logger.exception("Report validation failed; continuing without validation report")

        return lifecycle_reports

    async def generate_stage_reports(self, report_config: ReportConfig, stage_info: StageRuntimeInfo) -> List[ReportFile]:
        """Build the reports of one finished stage, ahead of the end-of-run pass.

        Returns only the files the end-of-run pass writes for this stage, with the
        same contents: object storage keeps the first upload of a name, so these
        are the copies that stay there. Returns none for a warmup stage, or if some of the
        stage's metrics have not reached the collector. Run-wide files (summaries, per-request and
        per-session lists, Prometheus, validation) are left to the end of the run;
        so are the stage's Prometheus metrics, which are queried after the scrape
        that covers the end of the stage, and, when those are on, its BR0.2
        partial, which carries them.
        """
        # The end-of-run pass leaves a warmup stage out, so a file written for it here would stay.
        if stage_info.warmup:
            return []
        # Workers have handed over this stage's metrics, but they can still be on
        # their way to this process.
        stage_id = stage_info.stage_id
        if not await self.metrics_collector.wait_for_recorded(stage_id):
            # Object storage keeps the first copy of a file, so a stage whose
            # missing metrics may still turn up is only written at the end.
            logger.warning("Stage %d: its reports will be written at the end of the run", stage_id)
            return []
        request_metrics = [m for m in self.metrics_collector.snapshot() if m.stage_id == stage_id]
        session_metrics = []
        if self.session_metrics_collector:
            session_metrics = [m for m in self.session_metrics_collector.get_metrics() if m.stage_id == stage_id]
        return await asyncio.to_thread(self._build_stage_reports, report_config, stage_info, request_metrics, session_metrics)

    def _build_stage_reports(
        self,
        report_config: ReportConfig,
        stage_info: StageRuntimeInfo,
        request_metrics: List[RequestLifecycleMetric],
        session_metrics: List[SessionLifecycleMetric],
    ) -> List[ReportFile]:
        stage_id = stage_info.stage_id
        lifecycle_config = report_config.request_lifecycle
        tokenizer = self._get_tokenizer()
        # Build on copies: these reports correct token timings and enrich sessions
        # in place, and the end-of-run pass must find the metrics as it would have
        # without this one.
        request_metrics = [_copy_for_stage_report(m) for m in request_metrics]
        session_metrics = [m.model_copy() for m in session_metrics]
        for m in request_metrics:
            if _corrected_before_br_partial(m, lifecycle_config):
                correct_streamed_response_metrics(m, tokenizer)

        # A rate stage that sent nothing still gets its stage report and BR
        # partial, as in the end-of-run pass.
        rate_stage = self._is_rate_stage(stage_id, stage_info)
        reports: List[ReportFile] = []
        if lifecycle_config.per_stage and (request_metrics or rate_stage):
            reports.append(self._stage_lifecycle_report(stage_id, request_metrics, stage_info, report_config, tokenizer))
        if lifecycle_config.per_adapter_stage:
            adapter_buckets: dict[Optional[str], List[RequestLifecycleMetric]] = defaultdict(list)
            for m in request_metrics:
                if m.info.lora_adapter is not None:
                    adapter_buckets[m.info.lora_adapter].append(m)
            for adapter, metrics in adapter_buckets.items():
                reports.append(
                    self._adapter_stage_lifecycle_report(adapter, stage_id, metrics, stage_info, report_config, tokenizer)
                )

        # Sessions are enriched before the BR partial, as in the end-of-run pass:
        # the partial carries the same per-session totals as the session reports.
        session_config = report_config.session_lifecycle
        stranded_sessions = stage_info.sessions_not_completed_active or stage_info.sessions_not_completed_pending
        session_stage = False
        if self.session_metrics_collector and session_config:
            self._enrich_sessions(session_metrics, request_metrics, lifecycle_config.use_server_output_tokens)
            session_stage = bool(session_metrics or stranded_sessions)
        else:
            session_metrics = []

        # With per-stage Prometheus reports or the time-series export on, the
        # end-of-run partial carries the stage's server metrics, which are only
        # queried then. Object storage keeps the first copy of a file, so the
        # partial is left to the end of the run.
        prometheus = report_config.prometheus
        partial_needs_prometheus = bool(prometheus and (prometheus.per_stage or prometheus.raw_time_series))
        if (request_metrics or session_stage or rate_stage) and not partial_needs_prometheus:
            reports.append(
                self._br_partial_report(
                    stage_id,
                    request_metrics,
                    stage_info,
                    tokenizer,
                    lifecycle_config.use_server_output_tokens,
                    session_metrics,
                    None,
                )
            )

        if session_stage and session_config and session_config.per_stage:
            reports.append(
                self._stage_session_report(
                    stage_id,
                    session_metrics,
                    stage_info,
                    lifecycle_config.percentiles,
                    lifecycle_config.max_error_messages,
                )
            )
        return reports

    def _get_tokenizer(self) -> Optional[CustomTokenizer]:
        # Built once, on first use, and shared by the stage-end and end-of-run
        # passes: loading it is slow, and both passes must count tokens alike.
        if self._tokenizer is None:
            self._tokenizer = self._build_tokenizer()
        return self._tokenizer

    def _stage_lifecycle_report(
        self,
        stage_id: int,
        metrics: List[RequestLifecycleMetric],
        stage_info: StageRuntimeInfo,
        report_config: ReportConfig,
        tokenizer: Optional[CustomTokenizer],
    ) -> ReportFile:
        lifecycle_config = report_config.request_lifecycle
        return ReportFile(
            name=f"stage_{stage_id}_lifecycle_metrics",
            contents=_with_stage_stop(
                summarize_requests(
                    metrics,
                    lifecycle_config.percentiles,
                    stage_info.rate,
                    stage_info.concurrency_level,
                    goodput_config=report_config.goodput,
                    tokenizer=tokenizer,
                    use_server_output_tokens=lifecycle_config.use_server_output_tokens,
                    max_error_messages=lifecycle_config.max_error_messages,
                    stage_concurrency_expression=stage_info.concurrency_expression,
                ).model_dump(),
                stage_info,
            ),
        )

    def _adapter_stage_lifecycle_report(
        self,
        adapter: Optional[str],
        stage_id: int,
        metrics: List[RequestLifecycleMetric],
        stage_info: StageRuntimeInfo,
        report_config: ReportConfig,
        tokenizer: Optional[CustomTokenizer],
    ) -> ReportFile:
        lifecycle_config = report_config.request_lifecycle
        return ReportFile(
            name=f"adapter_{adapter}_stage_{stage_id}_lifecycle_metrics",
            contents=summarize_requests(
                metrics,
                lifecycle_config.percentiles,
                stage_info.rate,
                goodput_config=report_config.goodput,
                tokenizer=tokenizer,
                use_server_output_tokens=lifecycle_config.use_server_output_tokens,
                max_error_messages=lifecycle_config.max_error_messages,
            ).model_dump(),
        )

    def _br_partial_report(
        self,
        stage_id: int,
        metrics: List[RequestLifecycleMetric],
        stage_info: Optional[StageRuntimeInfo],
        tokenizer: Optional[CustomTokenizer],
        use_server_output_tokens: bool,
        session_metrics: List[SessionLifecycleMetric],
        server_metrics: Optional[ModelServerMetrics],
        server_time_series: Optional["TimeSeriesResourceMetrics"] = None,
        server_raw_path: Optional[str] = None,
    ) -> ReportFile:
        # Imported here rather than at module top: the br.v0_2 adapter
        # imports effective_output_tokens from this module.
        from inference_perf.reportgen.br.v0_2 import build_partial_report, generate_experiment_eid, generate_run_uid

        # One eid for the whole invocation: run.eid is what lets a
        # composer group the per-stage partials as a single experiment.
        if self._br_run_eid is None:
            self._br_run_eid = generate_experiment_eid()
        if stage_id not in self._br_run_uids:
            self._br_run_uids[stage_id] = generate_run_uid(stage_id)

        # Resolve the server label only when the partial has server data.
        # The component is labelled with the server type (#799).
        server_label = (
            self._server_component_label()
            if server_metrics is not None or server_time_series is not None or server_raw_path is not None
            else None
        )

        # run.time needs the stage's wall-clock window: the request
        # timestamps are monotonic and can't be mapped to epoch here.
        partial = build_partial_report(
            metrics,
            tokenizer,
            run_uid=self._br_run_uids[stage_id],
            run_eid=self._br_run_eid,
            use_server_output_tokens=use_server_output_tokens,
            stage_start=stage_info.start_time if stage_info else None,
            stage_end=stage_info.end_time if stage_info else None,
            session_metrics=session_metrics,
            sessions_not_completed=(
                stage_info.sessions_not_completed_active + stage_info.sessions_not_completed_pending if stage_info else 0
            ),
            server_metrics={server_label: server_metrics} if server_label is not None and server_metrics is not None else None,
            server_time_series=(
                {server_label: server_time_series} if server_label is not None and server_time_series is not None else None
            ),
            server_raw_paths={server_label: server_raw_path}
            if server_label is not None and server_raw_path is not None
            else None,
            # A lower bound would read as the stage's drop rate, so only an exact count is used.
            dropped_requests=stage_info.dropped_requests if stage_info and stage_info.dropped_requests_exact else None,
            config=self.config,
            stage_info=stage_info,
        )
        return ReportFile(name=f"inference-perf.partial.stage_{stage_id}", file_type="yaml", contents=partial)

    def summarize_sessions(
        self,
        metrics: List[SessionLifecycleMetric],
        stage_infos: Iterable[StageRuntimeInfo],
        percentiles: List[float],
        max_error_messages: int = 100,
    ) -> Dict[str, Any]:
        """Compute aggregated stats across a list of session lifecycle metrics."""
        num_sessions_recorded = len(metrics)
        num_succeeded = sum(1 for m in metrics if m.success is True)
        num_failed = sum(1 for m in metrics if m.success is False)
        # Sessions cut short at the stage boundary. Their success is left None by
        # _enrich_sessions so they fall out of both counts above, and their duration is
        # censored (we know the session ran at least that long, not how long it takes)
        # so it is excluded from the percentiles below. Event and token aggregates stay
        # inclusive: those events really did complete.
        completed_metrics = [m for m in metrics if not m.truncated]
        num_sessions_completed = len(completed_metrics)
        # A stranded active session reaches us two ways, and they overlap rather than add.
        # A stage that stopped at its duration records each straggler as a truncated row and
        # counts it; a stage killed by max_stage_duration cancels its stragglers and can only
        # count them, because there is no row to record. So take whichever view is larger:
        # summing would count every truncated row twice, and using the counter alone would
        # lose rows if a caller reports none.
        sessions_not_completed_active = max(
            sum(s.sessions_not_completed_active for s in stage_infos),
            num_sessions_recorded - num_sessions_completed,
        )
        sessions_not_completed_pending = sum(s.sessions_not_completed_pending for s in stage_infos)
        sessions_not_completed = sessions_not_completed_active + sessions_not_completed_pending
        total_events = sum(m.num_events for m in metrics)
        total_events_completed = sum(m.num_events_completed for m in metrics)
        total_events_cancelled = sum(m.num_events_cancelled for m in metrics if m.num_events_cancelled is not None)
        # Bad tool-call handling: sum across sessions where the worker
        # exercised the substitution path. Sessions with handling=none
        # contribute None and are skipped, so a default-config run
        # surfaces 0 sessions and a `null` total in the report.
        # Sessions that hit at least one retryable transport fault, and the totals
        # behind them. Omitted entirely when nothing retried, so a run with
        # request_retries at its default serializes byte-identically to one built
        # before retries existed; both readers in cli_summary default to 0.
        retry_summary: dict[str, Any] = {}
        if any(m.retries_attempted for m in metrics):
            retry_summary = {
                "sessions_with_retries": sum(1 for m in metrics if m.retries_attempted > 0),
                "total_retry_attempts": sum(m.retries_attempted for m in metrics),
                "total_retries_recovered": sum(m.retries_recovered for m in metrics),
            }

        sessions_with_recorded_substitution = sum(
            1 for m in metrics if m.n_recorded_substitutions is not None and m.n_recorded_substitutions > 0
        )
        sessions_with_substitutions = [
            m for m in metrics if m.n_recorded_substitutions is not None and m.n_recorded_substitutions > 0
        ]
        # total_recorded_substitutions carries the aggregate count plus a capped
        # sample of per-session example messages
        total_recorded_substitutions = {
            "count": sum(
                m.n_recorded_substitutions for m in sessions_with_substitutions if m.n_recorded_substitutions is not None
            ),
            "messages": [
                {
                    "message": f"substitutions={m.n_recorded_substitutions} event_ids={m.recorded_substitution_event_ids}",
                    "session_ids": [m.session_id],
                }
                for m in sessions_with_substitutions[:max_error_messages]
            ],
        }

        sessions_per_second = 0.0
        if num_sessions_recorded > 0:
            total_span = max(m.end_time for m in metrics) - min(m.start_time for m in metrics)
            if total_span > 0:
                # A completion rate, like requests_per_sec: a truncated session never
                # finished, so it widens the span it ran in but is not counted. Sessions
                # started, truncated or not, are reported as num_sessions.
                sessions_per_second = num_sessions_completed / total_span

        # Bucketed on the stable cause code carried as error_type, mirroring the
        # request-side shape from #601. Sessions counted as failed but carrying
        # no error are surfaced under an explicit label rather than dropped, so
        # the by_label counts always reconcile with `num_sessions_failed`.
        failed_sessions = [m for m in metrics if m.success is False]
        session_failures = build_error_counts(
            [
                (
                    m.error.error_type if m.error is not None else "unreported",
                    m.error.error_msg if m.error is not None else "session failed with no error recorded",
                    m.session_id,
                )
                for m in failed_sessions
            ],
            max_error_messages,
            label_fn=use_error_type_as_label,
        )

        # Per-session KV/prefix cache hit rate = cached / total server-reported
        # prompt tokens. Both sides come from the same server usage dicts (see
        # extract_cached_prompt_tokens) rather than pairing the server numerator
        # with the client-side total_input_tokens. Only sessions that reported
        # cache info with a positive prompt-token count contribute; the rest are
        # skipped so a missing/None field never becomes a misleading 0.0.
        kv_cache_hit_per_session_percent = [
            100.0 * m.total_cached_tokens / m.total_cacheable_input_tokens
            for m in metrics
            if m.total_cached_tokens is not None and m.total_cacheable_input_tokens
        ]
        cached_total = sum(m.total_cached_tokens for m in metrics if m.total_cached_tokens is not None)
        prompt_total = sum(m.total_cacheable_input_tokens for m in metrics if m.total_cacheable_input_tokens is not None)
        kv_cache_hit_percent = (100.0 * cached_total / prompt_total) if prompt_total else None

        # TFUT summary
        tfut_values = [m.tfut_sec for m in metrics if m.tfut_sec is not None]
        sessions_with_tfut = len(tfut_values)
        tfut_none_reasons: dict[str, int] = defaultdict(int)
        for m in metrics:
            if m.tfut_none_reason:
                tfut_none_reasons[m.tfut_none_reason] += 1
        num_uf_events_values = [float(len(m.user_facing_event_ids)) for m in metrics if m.user_facing_event_ids is not None]
        structured_output_excluded_values = [
            float(m.num_structured_output_excluded) for m in metrics if m.num_structured_output_excluded is not None
        ]

        return {
            "num_sessions": num_sessions_completed + sessions_not_completed,
            "num_sessions_completed": num_sessions_completed,
            "num_sessions_succeeded": num_succeeded,
            "num_sessions_failed": num_failed,
            "num_sessions_not_completed": sessions_not_completed,
            "num_sessions_not_completed_active": sessions_not_completed_active,
            "num_sessions_not_completed_pending": sessions_not_completed_pending,
            "failures": {
                "count": num_failed,
                "by_label": session_failures,
            },
            "total_events": total_events,
            "total_events_completed": total_events_completed,
            "total_events_cancelled": total_events_cancelled,
            "sessions_with_recorded_substitution": sessions_with_recorded_substitution,
            "total_recorded_substitutions": total_recorded_substitutions,
            **retry_summary,
            "sessions_per_second": sessions_per_second,
            "session_duration_sec": summarize([m.duration_sec for m in completed_metrics], percentiles),
            "num_events": summarize([float(m.num_events) for m in metrics], percentiles),
            "num_events_cancelled": summarize(
                [float(m.num_events_cancelled) for m in metrics if m.num_events_cancelled is not None], percentiles
            ),
            "total_input_tokens": summarize(
                [float(m.total_input_tokens) for m in metrics if m.total_input_tokens is not None], percentiles
            ),
            "total_output_tokens": summarize(
                [float(m.total_output_tokens) for m in metrics if m.total_output_tokens is not None], percentiles
            ),
            "total_cached_tokens": summarize(
                [float(m.total_cached_tokens) for m in metrics if m.total_cached_tokens is not None], percentiles
            ),
            "total_cacheable_input_tokens": summarize(
                [float(m.total_cacheable_input_tokens) for m in metrics if m.total_cacheable_input_tokens is not None],
                percentiles,
            ),
            "sessions_with_cache_info": sum(
                1 for m in metrics if m.total_cached_tokens is not None and m.total_cacheable_input_tokens
            ),
            "kv_cache_hit_percent": kv_cache_hit_percent,
            "kv_cache_hit_per_session_percent": summarize(kv_cache_hit_per_session_percent, percentiles),
            "tfut_sec": summarize(tfut_values, percentiles),
            "sessions_with_tfut": sessions_with_tfut,
            "tfut_none_reasons": dict(tfut_none_reasons) if tfut_none_reasons else None,
            "num_user_facing_events": summarize(num_uf_events_values, percentiles),
            "num_structured_output_excluded": summarize(structured_output_excluded_values, percentiles),
        }

    def _enrich_sessions(
        self,
        session_metrics: List[SessionLifecycleMetric],
        request_metrics: List[RequestLifecycleMetric],
        use_server_output_tokens: bool = False,
    ) -> None:
        """Aggregate per-request token totals, error status, and TFUT onto each session.

        Mutates each ``SessionLifecycleMetric`` in ``session_metrics`` in place,
        setting ``total_input_tokens``, ``total_output_tokens``,
        ``total_cached_tokens``, ``error``, ``success``, and TFUT fields from the matching
        request-level metrics.
        """
        token_by_session: dict[str, tuple[int, int]] = defaultdict(lambda: (0, 0))
        error_by_session: dict[str, Any] = {}
        # session_id -> (extra attempts spent, requests that recovered via retry)
        retry_by_session: dict[str, tuple[int, int]] = defaultdict(lambda: (0, 0))
        # session_id -> (summed cached prompt tokens, summed server prompt tokens),
        # or absent when no request in the session reported cache info. Absence is
        # preserved as None on the session (not coerced to 0) so a session with no
        # cache info is distinguishable from one that had usage but zero cached
        # tokens. Numerator and denominator accumulate over exactly the same
        # requests so the ratio never mixes sources.
        cache_by_session: dict[str, tuple[int, int]] = {}
        # Index requests by (session_id, event_id) for TFUT lookup
        requests_by_session_event: dict[str, dict[str, RequestLifecycleMetric]] = defaultdict(dict)

        for m in request_metrics:
            if m.session_id:
                inp, out = token_by_session[m.session_id]
                token_by_session[m.session_id] = (
                    inp + m.info.request_metrics.text.input_tokens,
                    out + effective_output_tokens(m.info.response_metrics, use_server_output_tokens),
                )
                # A cancellation is the stage's doing, not a server fault, so it
                # never makes the session a failure.
                if m.session_id not in error_by_session and m.error is not None and not is_stage_teardown_cancelled(m.error):
                    error_by_session[m.session_id] = m.error
                if m.info.retries_attempted:
                    prev_attempted, prev_recovered = retry_by_session[m.session_id]
                    retry_by_session[m.session_id] = (
                        prev_attempted + m.info.retries_attempted,
                        prev_recovered + (1 if m.info.retries_recovered else 0),
                    )
                event_id = m.info.graph_event_id
                if event_id:
                    requests_by_session_event[m.session_id][event_id] = m

                if m.error is None:
                    response_metrics = m.info.response_metrics
                    server_usage = response_metrics.server_usage if response_metrics else None
                    cache_usage = extract_cached_prompt_tokens(server_usage)
                    if cache_usage is not None:
                        cached, prompt = cache_usage
                        prev_cached, prev_prompt = cache_by_session.get(m.session_id, (0, 0))
                        cache_by_session[m.session_id] = (prev_cached + cached, prev_prompt + prompt)

        for sm in session_metrics:
            inp, out = token_by_session.get(sm.session_id, (0, 0))
            sm.total_input_tokens = inp
            sm.total_output_tokens = out
            cache_usage = cache_by_session.get(sm.session_id)
            sm.total_cached_tokens = cache_usage[0] if cache_usage else None
            sm.total_cacheable_input_tokens = cache_usage[1] if cache_usage else None
            sm.retries_attempted, sm.retries_recovered = retry_by_session.get(sm.session_id, (0, 0))
            request_error = error_by_session.get(sm.session_id)
            # The session's own replay error is the more specific diagnosis and
            # takes precedence; a request-level error only fills the gap when
            # the session recorded no cause of its own.
            if request_error is not None and sm.error is None:
                sm.error = request_error
            # A session cut short at the stage boundary has incomplete events by
            # construction, so the rule below would mark it failed for something the
            # server did not do. None keeps it out of both num_sessions_succeeded and
            # num_sessions_failed, which test `is True` / `is False`; it is reported
            # under num_sessions_not_completed_active instead.
            sm.success = None if sm.truncated else ((sm.num_events_completed == sm.num_events) and (sm.error is None))

            # Compute TFUT
            ReportGenerator._compute_tfut(sm, requests_by_session_event.get(sm.session_id, {}))

    @staticmethod
    def _compute_tfut(
        sm: SessionLifecycleMetric,
        event_requests: dict[str, "RequestLifecycleMetric"],
    ) -> None:
        """Compute Time to First User Token for a single session.
        TFUT = time from session dispatch to the first output token on the
        earliest user-facing event (measured on the same monotonic clock).
        """
        uf_event_ids = sm.user_facing_event_ids
        if not uf_event_ids:
            sm.tfut_none_reason = "no_user_facing"
            return

        # dispatch_perf_counter is the monotonic anchor for all TFUT math
        if sm.dispatch_perf_counter is None:
            sm.tfut_none_reason = "no_dispatch_anchor"
            return

        candidates: List[float] = []
        has_non_streaming = False
        has_no_output_tokens = False

        # Collect TFUT from each user-facing event that has token timestamps
        for eid in uf_event_ids:
            req = event_requests.get(eid)
            if req is None:
                continue
            response_metrics = req.info.response_metrics
            if not isinstance(response_metrics, StreamedResponseMetrics):
                has_non_streaming = True
                continue
            # User-visible means content: reasoning tokens are in
            # output_token_times but never reach the user (#559).
            first_content = first_content_token_time(response_metrics)
            if first_content is None:
                has_no_output_tokens = True
                continue
            tfut = first_content - sm.dispatch_perf_counter
            candidates.append(tfut)

        # TFUT is the minimum across user-facing events (earliest user-visible output)
        if candidates:
            sm.tfut_sec = min(candidates)
        elif has_non_streaming:
            sm.tfut_none_reason = "non_streaming"
        elif has_no_output_tokens:
            sm.tfut_none_reason = "no_output_tokens"
        else:
            sm.tfut_none_reason = "no_user_facing"

    def generate_session_reports(
        self,
        session_metrics: List[SessionLifecycleMetric],
        report_config: SessionLifecycleReportConfig,
        percentiles: List[float],
        runtime_parameters: PerfRuntimeParameters,
        max_error_messages: int,
    ) -> List[ReportFile]:
        """Generate session-level lifecycle reports."""
        reports: List[ReportFile] = []

        any_stranded_sessions = any(
            s.sessions_not_completed_active or s.sessions_not_completed_pending for s in runtime_parameters.stages.values()
        )
        if not session_metrics and not any_stranded_sessions:
            return reports

        if report_config.summary:
            stage_infos = runtime_parameters.stages.values()
            summary = self.summarize_sessions(
                metrics=session_metrics,
                stage_infos=stage_infos,
                percentiles=percentiles,
                max_error_messages=max_error_messages,
            )

            reports.append(
                ReportFile(
                    name="summary_session_lifecycle_metrics",
                    contents=summary,
                )
            )

        if report_config.per_stage:
            stage_buckets: dict[int, List[SessionLifecycleMetric]] = defaultdict(list)
            for m in session_metrics:
                stage_buckets[m.stage_id].append(m)
            # A stage that was entirely stranded (max_stage_duration fired before any
            # session finished) has no bucket from session_metrics; add it so its
            # sessions_not_completed counts are still reported.
            for stage_id, stage_runtime_info in runtime_parameters.stages.items():
                if stage_id not in stage_buckets and (
                    stage_runtime_info.sessions_not_completed_active or stage_runtime_info.sessions_not_completed_pending
                ):
                    stage_buckets[stage_id] = []
            for stage_id, stage_metrics in stage_buckets.items():
                reports.append(
                    self._stage_session_report(
                        stage_id,
                        stage_metrics,
                        runtime_parameters.stages.get(stage_id),
                        percentiles,
                        max_error_messages,
                    )
                )

        if report_config.per_session:
            reports.append(
                ReportFile(
                    name="per_session_lifecycle_metrics",
                    contents=[m.model_dump() for m in session_metrics],
                )
            )

        return reports

    def _server_component_label(self) -> Optional[str]:
        """The BR0.2 observability component label: the configured server type (#799)."""
        server = self.config.server
        return server.type.value if server is not None else None

    def _server_time_series_path(self) -> Optional[str]:
        storage = self.config.storage
        if storage is None:
            return None
        prefixes = {
            target.report_file_prefix or ""
            for target in (storage.local_storage, storage.google_cloud_storage, storage.simple_storage_service)
            if target is not None
        }
        # A single partial is copied to every backend; no one path fits different prefixes.
        return f"{next(iter(prefixes))}server_prometheus_time_series.json" if len(prefixes) == 1 else None

    def generate_prometheus_time_series(
        self, runtime: PerfRuntimeParameters, config: PrometheusMetricsReportConfig
    ) -> Tuple[List[ReportFile], list[PrometheusRangeSeries] | None]:
        """Export raw server and runner samples independently of the aggregate reports.

        Returns the files to write and their server series. A query failure
        returned by the client skips only that source; if report construction
        raises, the caller has neither queued these files nor used their series.
        """
        client = self.metrics_client
        if not isinstance(client, PrometheusMetricsClient):
            logger.warning("Prometheus time-series export requires a configured Prometheus metrics client")
            return [], None
        step = config.raw_time_series_interval or client.scrape_interval
        reports: List[ReportFile] = []
        server = client.collect_server_time_series(runtime, step)
        if server is not None:
            reports.append(
                ReportFile(
                    name="server_prometheus_time_series",
                    contents=[s.model_dump(mode="json") for s in server],
                )
            )
        if config.runtime_metric_filters is not None:
            # Function-local: observability.metrics.registry imports this module.
            from inference_perf.observability.metrics.registry import exposition_sample_names
            from inference_perf.observability.metrics.sets import ALL_SPECS

            runner_names = {name for spec in ALL_SPECS for name in exposition_sample_names(spec)}
            runner = client.collect_runner_time_series(runtime, step, config.runtime_metric_filters, runner_names)
            if runner is not None:
                reports.append(
                    ReportFile(
                        name="runner_prometheus_time_series",
                        contents=[s.model_dump(mode="json") for s in runner],
                    )
                )
        return reports, server

    def _stage_session_report(
        self,
        stage_id: int,
        stage_metrics: List[SessionLifecycleMetric],
        stage_info: Optional[StageRuntimeInfo],
        percentiles: List[float],
        max_error_messages: int,
    ) -> ReportFile:
        stage_summary = self.summarize_sessions(
            metrics=stage_metrics,
            stage_infos=[stage_info] if stage_info else [],
            percentiles=percentiles,
            max_error_messages=max_error_messages,
        )

        if stage_info:
            # The status is recorded at the point the stage actually terminated
            # (see load_generator.py), not inferred here from durations.
            status_str = _STAGE_STATUS_LABELS.get(stage_info.status, "FAILED")

            # Build stage metadata
            stage_metadata = {
                "stage_id": stage_id,
                "status": status_str,
                "max_stage_duration_configured": stage_info.max_stage_duration,
                "duration_configured": stage_info.duration,
                "actual_duration": stage_info.end_time - stage_info.start_time,
                "teardown_duration": stage_info.teardown_duration,
                "dropped_requests": stage_info.dropped_requests,
                "dropped_requests_exact": stage_info.dropped_requests_exact,
                "concurrent_sessions": stage_info.concurrency_level,
                "session_rate": stage_info.rate if stage_info.rate > 0 else None,
            }

            # Only a stage that a stop condition, its duration or an abnormal end ended has one.
            if stage_info.stop_reason is not None:
                stage_metadata["stop_reason"] = stage_info.stop_reason
            if stage_info.stop_condition_met_at is not None:
                stage_metadata["met_at"] = stage_info.stop_condition_met_at
                stage_metadata["values_when_met"] = _values_when_met(stage_info)

            # Insert stage_metadata as first key
            stage_summary = {"stage_metadata": stage_metadata, **stage_summary}

        return ReportFile(name=f"stage_{stage_id}_session_lifecycle_metrics", contents=stage_summary)

    def generate_prometheus_metrics_report(
        self,
        runtime_parameters: PerfRuntimeParameters,
        report_config: PrometheusMetricsReportConfig,
        stage_metrics: Optional[Dict[int, ModelServerMetrics]] = None,
    ) -> List[ReportFile]:
        """
        Report summary of the metrics collected by the metrics client during the run.
        Args:
            runtime_parameters (PerfRuntimeParameters): The runtime parameters containing the model server client, query eval time in the metrics db, duration.
            stage_metrics: if given, filled with each stage's collected metrics.
        """
        prometheus_metrics_reports: List[ReportFile] = []

        if self.metrics_client is None or not isinstance(self.metrics_client, PrometheusMetricsClient):
            logger.warning("Prometheus Metrics Client is not configured or not of type PrometheusMetricsClient")
            return prometheus_metrics_reports

        # Wait for Prometheus to collect metrics for the last stage
        self.metrics_client.wait()

        if report_config.summary:
            collected_metrics = self.metrics_client.collect_metrics_summary(runtime_parameters)
            if collected_metrics is not None:
                report_file = ReportFile(
                    name="summary_prometheus_metrics",
                    contents=summarize_prometheus_metrics(collected_metrics).model_dump(),
                )
                prometheus_metrics_reports.append(report_file)
            else:
                logger.warning("Report generation failed - no metrics collected by metrics client")

        if report_config.per_stage:
            for stage_id in runtime_parameters.stages:
                collected_metrics = self.metrics_client.collect_metrics_for_stage(runtime_parameters, stage_id)
                if collected_metrics is not None:
                    if stage_metrics is not None:
                        stage_metrics[stage_id] = collected_metrics
                    report_file = ReportFile(
                        name=f"stage_{stage_id}_prometheus_metrics",
                        contents=summarize_prometheus_metrics(collected_metrics).model_dump(),
                    )
                    prometheus_metrics_reports.append(report_file)
                else:
                    logger.warning("No metrics collected for Stage %d", stage_id)

        return prometheus_metrics_reports
