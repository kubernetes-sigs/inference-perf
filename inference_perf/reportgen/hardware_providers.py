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

"""Pluggable provider-specific hardware telemetry collectors for MetricTimeSeries.

The core interface is provider-agnostic so additional backends (generic Prometheus
on EKS/AKS/on-prem, direct DCGM scraping, or local Docker) can be registered without
changing the scraper loop or Parquet writer. Today this module ships the GKE Google
Managed Prometheus (GMP) provider for GPU and TPU nodes.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
import datetime
import importlib
import json
import logging
import re
from typing import Literal, Optional, Protocol
import urllib.error
import urllib.parse
import urllib.request

logger = logging.getLogger(__name__)

_UTC = datetime.timezone.utc

# GKE GPU metrics exposed through GMP-scraped dcgm-exporter.
_GKE_DCGM_GPU_METRICS: tuple[tuple[str, str], ...] = (
    ("DCGM_FI_DEV_GPU_UTIL", "gauge"),
    ("DCGM_FI_DEV_FB_USED", "gauge"),
    ("DCGM_FI_DEV_FB_FREE", "gauge"),
    ("DCGM_FI_DEV_POWER_USAGE", "gauge"),
    ("DCGM_FI_PROF_DRAM_ACTIVE", "gauge"),
)

# GKE Cloud Monitoring container accelerator metrics (shared across GPU and TPU).
_GKE_CONTAINER_ACCEL_BASE_METRICS: tuple[tuple[str, str], ...] = (
    ("kubernetes_io:container_accelerator_duty_cycle", "gauge"),
    ("kubernetes_io:container_accelerator_memory_used", "gauge"),
    ("kubernetes_io:container_accelerator_memory_total", "gauge"),
)

# Additional GKE Cloud Monitoring TPU-specific container accelerator metrics.
_GKE_CONTAINER_TPU_EXTRA_METRICS: tuple[tuple[str, str], ...] = (
    ("kubernetes_io:container_accelerator_memory_bandwidth_utilization", "gauge"),
    ("kubernetes_io:container_accelerator_tensorcore_utilization", "gauge"),
)

GmpMetricScope = Literal["dcgm", "cm_pod", "cm_node", "node_exporter"]


@dataclass(frozen=True)
class GmpPrefixRule:
    """Maps a discovered GMP metric-name prefix to its PromQL filter scope and step."""

    prefix: str
    scope: GmpMetricScope
    accel_kinds: Optional[frozenset[str]] = None


# Prefix rules used for two-step GMP discovery (`/api/v1/label/__name__/values?match[]=...`).
# GMP rejects regex matchers on `__name__` inside `query_range`, so discovering active names
# once per run by prefix avoids chasing individual metric names as DCGM, GKE, or exporters add them.
_DEFAULT_GMP_PREFIX_RULES: tuple[GmpPrefixRule, ...] = (
    GmpPrefixRule("DCGM_FI_DEV_", "dcgm", frozenset({"gpu", "mixed", "unknown"})),
    GmpPrefixRule("DCGM_FI_PROF_", "dcgm", frozenset({"gpu", "mixed", "unknown"})),
    GmpPrefixRule("kubernetes_io:container_accelerator_", "cm_pod"),
    GmpPrefixRule("kubernetes_io:container_cpu_", "cm_pod"),
    GmpPrefixRule("kubernetes_io:container_memory_", "cm_pod"),
    GmpPrefixRule("kubernetes_io:container_ephemeral_storage_", "cm_pod"),
    GmpPrefixRule("kubernetes_io:pod_network_", "cm_pod"),
    GmpPrefixRule("kubernetes_io:pod_volume_", "cm_pod"),
    GmpPrefixRule("kubernetes_io:node_cpu_", "cm_node"),
    GmpPrefixRule("kubernetes_io:node_memory_", "cm_node"),
    GmpPrefixRule("kubernetes_io:node_network_", "cm_node"),
    GmpPrefixRule("kubernetes_io:node_ephemeral_storage_", "cm_node"),
    GmpPrefixRule("node_cpu_", "node_exporter"),
    GmpPrefixRule("node_memory_", "node_exporter"),
    GmpPrefixRule("node_disk_", "node_exporter"),
    GmpPrefixRule("node_nvme_", "node_exporter"),
    GmpPrefixRule("node_network_", "node_exporter"),
    GmpPrefixRule("node_infiniband_", "node_exporter"),
)

_VALID_PROM_METRIC_NAME = re.compile(r"^[A-Za-z_:][A-Za-z0-9_:]*$")
_SKIPPED_DISCOVERED_SUFFIXES = ("_bucket", "_created")
_COUNTER_METRIC_SUFFIXES = ("_total", "_count", "_sum", "_usage_time")


class _ResolvedNodeTarget(Protocol):
    @property
    def target_id(self) -> str: ...

    @property
    def object_ref(self) -> dict[str, object]: ...

    def to_scrape_target(
        self,
        *,
        active_from: Optional[datetime.datetime] = None,
        default_interval_seconds: Optional[float] = None,
    ) -> object: ...


class _HardwareHint(Protocol):
    @property
    def provider(self) -> str: ...

    @property
    def accelerator_kind(self) -> str: ...

    @property
    def project_id(self) -> Optional[str]: ...

    @property
    def nodes(self) -> Sequence[Mapping[str, object]]: ...

    @property
    def pods(self) -> Sequence[Mapping[str, object]]: ...

    @property
    def node_targets(self) -> Sequence[_ResolvedNodeTarget]: ...


class _MTSWriter(Protocol):
    def register_target(self, target: object) -> None: ...

    def add_backend(self, backend: object) -> None: ...

    def add_skipped_plane(self, skipped: object) -> None: ...

    def record_scrape_result(
        self,
        target_id: str,
        *,
        succeeded: bool,
        error: object = None,
    ) -> None: ...

    def record_samples(
        self,
        *,
        timestamp: datetime.datetime,
        samples: Sequence[object],
        target_id: Optional[str] = None,
    ) -> object: ...


class _MTSModule(Protocol):
    BackendInfo: Callable[..., object]
    MetricSample: Callable[..., object]
    ScrapeError: Callable[..., object]
    SkippedPlane: Callable[..., object]


TokenProvider = Callable[[], tuple[str, Optional[str]]]
HttpPostFn = Callable[[str, Mapping[str, str], Mapping[str, str], float], tuple[int, str]]
HttpGetHeadersFn = Callable[[str, Mapping[str, str], float], tuple[int, str]]


class HardwareMetricsProvider(Protocol):
    """Extensible post-run hardware telemetry source backed by StackRecord hints."""

    name: str

    def matches(self, hints: Sequence[_HardwareHint]) -> bool: ...

    def collect_post_run(
        self,
        *,
        hints: Sequence[_HardwareHint],
        window_start: datetime.datetime,
        window_end: datetime.datetime,
        interval_seconds: float,
        writer: _MTSWriter,
        mts_mod: _MTSModule,
    ) -> None: ...


def _default_gcp_token_provider() -> tuple[str, Optional[str]]:
    """Obtain an OAuth2 bearer token and default project_id via GCP ADC."""
    google_auth = importlib.import_module("google.auth")
    google_req = importlib.import_module("google.auth.transport.requests")
    creds, project_id = google_auth.default(scopes=["https://www.googleapis.com/auth/monitoring.read"])
    creds.refresh(google_req.Request())
    token = getattr(creds, "token", None)
    if not isinstance(token, str) or not token:
        raise RuntimeError("GCP ADC returned an empty access token")
    resolved_project = str(project_id) if isinstance(project_id, str) and project_id else None
    return token, resolved_project


def _default_http_post(
    url: str,
    form_data: Mapping[str, str],
    headers: Mapping[str, str],
    timeout_sec: float,
) -> tuple[int, str]:
    encoded = urllib.parse.urlencode(form_data).encode("utf-8")
    req_headers = {"Content-Type": "application/x-www-form-urlencoded", **dict(headers)}
    req = urllib.request.Request(url, data=encoded, headers=req_headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            status_code = int(getattr(resp, "status", 200))
            body = resp.read().decode("utf-8", errors="replace")
            return status_code, body
    except urllib.error.HTTPError as err:
        body = err.read().decode("utf-8", errors="replace") if err.fp is not None else ""
        return int(err.code), body


_PROMQL_REGEX_META = re.compile(r"([.^$*+?()\[\]{}|\\])")


def _promql_regex_union(values: Sequence[str]) -> str:
    """Build a PromQL double-quoted regex union without escaping '-' (invalid in PromQL strings)."""

    def _escape_one(val: str) -> str:
        re2_escaped = _PROMQL_REGEX_META.sub(r"\\\1", val)
        return re2_escaped.replace("\\", "\\\\").replace('"', '\\"')

    escaped = sorted({_escape_one(v) for v in values if v})
    return "|".join(escaped)


def _default_http_get(
    url: str,
    headers: Mapping[str, str],
    timeout_sec: float,
) -> tuple[int, str]:
    req = urllib.request.Request(url, headers=dict(headers), method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            status_code = int(getattr(resp, "status", 200))
            body = resp.read().decode("utf-8", errors="replace")
            return status_code, body
    except urllib.error.HTTPError as err:
        body = err.read().decode("utf-8", errors="replace") if err.fp is not None else ""
        return int(err.code), body


def _parse_prom_label_values(raw_body: str) -> Optional[list[str]]:
    try:
        decoded = json.loads(raw_body)
    except ValueError:
        return None
    if not isinstance(decoded, dict) or decoded.get("status") != "success":
        return None
    data = decoded.get("data")
    if not isinstance(data, list):
        return None
    return [str(item) for item in data if isinstance(item, str)]


def _infer_metric_type(metric_name: str) -> str:
    return "counter" if metric_name.endswith(_COUNTER_METRIC_SUFFIXES) else "gauge"


def _bounded_selector(selector: str, lookback_sec: float) -> str:
    """Wrap a selector so a series ends within ``lookback_sec`` of its last sample.

    A bare selector in a range query repeats a series' last value for the full PromQL
    lookback (5 minutes) after the series stops. On a stack that scales, that keeps a
    deleted Pod's GPU series alive long after the Pod is gone and attributes one GPU to
    two Pods at once.
    """
    return f"last_over_time({selector}[{lookback_sec:g}s])"


class GkeGmpHardwareProvider:
    """Collect GKE GPU and TPU hardware time series via Google Managed Prometheus.

    Uses StackRecord's discovered GKE Nodes (including `providerID` project extraction)
    and serving Pod names/namespaces to query GMP `/api/v1/query_range` via HTTP POST,
    degrading cleanly to `SkippedPlane(plane="node-hardware", ...)` on missing IAM or ADC.
    """

    name = "gke-gmp"

    def __init__(
        self,
        *,
        token_provider: Optional[TokenProvider] = None,
        http_post: Optional[HttpPostFn] = None,
        http_get: Optional[HttpGetHeadersFn] = None,
        timeout_sec: float = 30.0,
        dcgm_min_step_sec: float = 15.0,
        cloud_monitoring_min_step_sec: float = 60.0,
        dcgm_lookback_sec: float = 60.0,
        cloud_monitoring_lookback_sec: float = 120.0,
        discover_metrics: bool = True,
        prefix_rules: Sequence[GmpPrefixRule] = _DEFAULT_GMP_PREFIX_RULES,
        max_discovered_metrics: int = 200,
        max_workers: int = 8,
    ) -> None:
        self._token_provider = token_provider or _default_gcp_token_provider
        self._http_post = http_post or _default_http_post
        # When a caller injects a fake `http_post` without `http_get` (for offline tests),
        # avoid issuing live GETs to GMP and fall back to the baseline metric list.
        if http_get is not None:
            self._http_get: Optional[HttpGetHeadersFn] = http_get
        elif http_post is None:
            self._http_get = _default_http_get
        else:
            self._http_get = None
        self._timeout_sec = timeout_sec
        self._dcgm_min_step_sec = dcgm_min_step_sec
        self._cloud_monitoring_min_step_sec = cloud_monitoring_min_step_sec
        # Twice the native sample interval (30 s for GKE managed DCGM, 60 s for Cloud
        # Monitoring accelerator metrics): tolerates one missed sample without a gap.
        self._dcgm_lookback_sec = dcgm_lookback_sec
        self._cloud_monitoring_lookback_sec = cloud_monitoring_lookback_sec
        self._discover_metrics = discover_metrics
        self._prefix_rules = tuple(prefix_rules)
        self._max_discovered_metrics = max(0, max_discovered_metrics)
        self._max_workers = max(1, max_workers)

    def matches(self, hints: Sequence[_HardwareHint]) -> bool:
        return any(h.provider == "gke-gmp" and bool(h.node_targets) for h in hints)

    def collect_post_run(
        self,
        *,
        hints: Sequence[_HardwareHint],
        window_start: datetime.datetime,
        window_end: datetime.datetime,
        interval_seconds: float,
        writer: _MTSWriter,
        mts_mod: _MTSModule,
    ) -> None:
        gke_hints = [h for h in hints if h.provider == "gke-gmp" and h.node_targets]
        if not gke_hints:
            return

        try:
            token, adc_project = self._token_provider()
        except Exception as exc:
            logger.warning("Skipping GKE GMP hardware metrics (credentials unavailable): %s", exc)
            writer.add_skipped_plane(
                mts_mod.SkippedPlane(
                    plane="node-hardware",
                    reason="NoCredentials",
                    fallback="skipped",
                )
            )
            return

        for hint in gke_hints:
            project_id = hint.project_id or adc_project
            if not project_id:
                writer.add_skipped_plane(
                    mts_mod.SkippedPlane(
                        plane="node-hardware",
                        reason="NoProjectId",
                        fallback="skipped",
                    )
                )
                continue

            base_endpoint = f"https://monitoring.googleapis.com/v1/projects/{project_id}/location/global/prometheus"
            query_url = f"{base_endpoint}/api/v1/query_range"

            node_target_by_name: dict[str, _ResolvedNodeTarget] = {}
            for nt in hint.node_targets:
                node_name = str(nt.object_ref.get("name") or "")
                if node_name:
                    node_target_by_name[node_name] = nt

            pod_names = [str(p.get("name") or "") for p in hint.pods if p.get("name")]
            pod_namespaces = [str(p.get("namespace") or "") for p in hint.pods if p.get("namespace")]
            node_names = sorted(node_target_by_name.keys())
            if not node_names:
                continue

            headers = {"Authorization": f"Bearer {token}"}
            accel_kind = hint.accelerator_kind
            cm_step = max(interval_seconds, self._cloud_monitoring_min_step_sec)
            dcgm_step = max(interval_seconds, self._dcgm_min_step_sec)
            effective_step = cm_step if accel_kind == "tpu" else dcgm_step

            discovered: list[tuple[str, GmpMetricScope]] = []
            if self._discover_metrics and self._http_get is not None and self._max_discovered_metrics > 0:
                disc_result, disc_forbidden = self._discover_metric_names(
                    base_endpoint=base_endpoint,
                    accel_kind=accel_kind,
                    headers=headers,
                )
                if disc_forbidden:
                    logger.warning("GKE GMP metric discovery returned HTTP 401/403; skipping node-hardware plane")
                    writer.add_skipped_plane(
                        mts_mod.SkippedPlane(
                            plane="node-hardware",
                            reason="Forbidden",
                            fallback="skipped",
                        )
                    )
                    return
                if disc_result is not None:
                    discovered = disc_result

            queries = self._build_queries(
                accel_kind=accel_kind,
                pod_namespaces=pod_namespaces,
                pod_names=pod_names,
                node_names=node_names,
                dcgm_step=dcgm_step,
                cm_step=cm_step,
                discovered=discovered,
            )

            default_node_name = node_names[0]
            default_target = node_target_by_name[default_node_name]
            registered_targets = False
            access_denied = False

            start_ts = f"{window_start.astimezone(_UTC).timestamp():.3f}"
            end_ts = f"{window_end.astimezone(_UTC).timestamp():.3f}"

            with ThreadPoolExecutor(max_workers=min(self._max_workers, max(1, len(queries)))) as pool:
                futures: list[Future[tuple[int, str]]] = [
                    pool.submit(
                        self._http_post,
                        query_url,
                        {"query": promql, "start": start_ts, "end": end_ts, "step": f"{step_sec:g}s"},
                        headers,
                        self._timeout_sec,
                    )
                    for _mn, _mt, promql, step_sec in queries
                ]
                for (metric_name, metric_type, _promql, _step_sec), fut in zip(queries, futures, strict=True):
                    try:
                        status_code, raw_body = fut.result()
                    except Exception as exc:
                        for pending in futures:
                            pending.cancel()
                        logger.warning("GKE GMP query failed for %s: %s", metric_name, exc)
                        writer.add_skipped_plane(
                            mts_mod.SkippedPlane(
                                plane="node-hardware",
                                reason="Unreachable",
                                fallback="skipped",
                            )
                        )
                        return

                    if status_code in (401, 403):
                        for pending in futures:
                            pending.cancel()
                        logger.warning("GKE GMP returned HTTP %d; skipping node-hardware plane", status_code)
                        writer.add_skipped_plane(
                            mts_mod.SkippedPlane(
                                plane="node-hardware",
                                reason="Forbidden",
                                fallback="skipped",
                            )
                        )
                        access_denied = True
                        break

                    if not registered_targets:
                        writer.add_backend(
                            mts_mod.BackendInfo(
                                collector="google-managed-prometheus",
                                dialect="gmp",
                                interval_seconds=effective_step,
                                endpoint=base_endpoint,
                            )
                        )
                        for nt in hint.node_targets:
                            writer.register_target(
                                nt.to_scrape_target(
                                    active_from=window_start,
                                    default_interval_seconds=effective_step,
                                )
                            )
                        registered_targets = True

                    if status_code != 200:
                        err = mts_mod.ScrapeError(
                            ts=datetime.datetime.now(_UTC),
                            code=status_code,
                            reason=f"HTTP{status_code}",
                        )
                        writer.record_scrape_result(default_target.target_id, succeeded=False, error=err)
                        continue

                    parsed = _parse_prom_query_range(raw_body)
                    if parsed is None:
                        err = mts_mod.ScrapeError(
                            ts=datetime.datetime.now(_UTC),
                            code=status_code,
                            reason="InvalidJson",
                        )
                        writer.record_scrape_result(default_target.target_id, succeeded=False, error=err)
                        continue

                    self._write_series_to_writer(
                        series_list=parsed,
                        default_metric_name=metric_name,
                        metric_type=metric_type,
                        node_target_by_name=node_target_by_name,
                        allowed_pods=frozenset(pod_names),
                        allowed_namespaces=frozenset(pod_namespaces),
                        default_target=default_target,
                        default_node_name=default_node_name,
                        window_start=window_start,
                        window_end=window_end,
                        writer=writer,
                        mts_mod=mts_mod,
                    )
                    for nt in hint.node_targets:
                        writer.record_scrape_result(nt.target_id, succeeded=True)

            if access_denied:
                return

    def _discover_metric_names(
        self,
        *,
        base_endpoint: str,
        accel_kind: str,
        headers: Mapping[str, str],
    ) -> tuple[Optional[list[tuple[str, GmpMetricScope]]], bool]:
        """Discover active GMP metric names matching configured prefixes.

        Returns ``(matches, forbidden)``. ``matches`` is ``None`` on transient failure so
        the caller falls back to the baseline metric list without failing the run.
        """
        if self._http_get is None:
            return None, False
        active_rules = [r for r in self._prefix_rules if r.accel_kinds is None or accel_kind in r.accel_kinds]
        if not active_rules:
            return [], False
        # Longest prefix first so a more specific rule wins when prefixes overlap.
        ordered_rules = sorted(active_rules, key=lambda r: len(r.prefix), reverse=True)
        regex = "(?:" + "|".join(re.escape(r.prefix) for r in active_rules) + ").*"
        query = urllib.parse.urlencode({"match[]": f'{{__name__=~"{regex}"}}'})
        url = f"{base_endpoint}/api/v1/label/__name__/values?{query}"
        try:
            status_code, raw_body = self._http_get(url, headers, self._timeout_sec)
        except Exception as exc:
            logger.warning("GKE GMP metric discovery failed; falling back to baseline metrics: %s", exc)
            return None, False
        if status_code in (401, 403):
            return None, True
        if status_code != 200:
            logger.warning("GKE GMP metric discovery returned HTTP %d; falling back to baseline metrics", status_code)
            return None, False
        names = _parse_prom_label_values(raw_body)
        if names is None:
            logger.warning("GKE GMP metric discovery returned invalid JSON; falling back to baseline metrics")
            return None, False

        matched: list[tuple[str, GmpMetricScope]] = []
        for name in sorted(set(names)):
            if not _VALID_PROM_METRIC_NAME.match(name) or name.endswith(_SKIPPED_DISCOVERED_SUFFIXES):
                continue
            for rule in ordered_rules:
                if name.startswith(rule.prefix):
                    matched.append((name, rule.scope))
                    break
        return matched, False

    def _build_queries(
        self,
        *,
        accel_kind: str,
        pod_namespaces: Sequence[str],
        pod_names: Sequence[str],
        node_names: Sequence[str],
        dcgm_step: float,
        cm_step: float,
        discovered: Sequence[tuple[str, GmpMetricScope]],
    ) -> list[tuple[str, str, str, float]]:
        """Build exact, lookback-bounded query_range specs from baseline + discovered metrics."""
        ns_re = _promql_regex_union(pod_namespaces)
        pod_re = _promql_regex_union(pod_names)
        node_re = _promql_regex_union(node_names)

        dcgm_filter = f'Hostname=~"{node_re}"' if node_re else ""
        cm_pod_parts: list[str] = []
        if ns_re:
            cm_pod_parts.append(f'namespace_name=~"{ns_re}"')
        if pod_re:
            cm_pod_parts.append(f'pod_name=~"{pod_re}"')
        cm_pod_filter = ",".join(cm_pod_parts)
        cm_node_filter = f'node_name=~"{node_re}"' if node_re else ""
        node_exp_filter = f'node=~"{node_re}"' if node_re else ""

        dcgm_lookback = max(self._dcgm_lookback_sec, dcgm_step)
        cm_lookback = max(self._cloud_monitoring_lookback_sec, cm_step)

        scope_cfg: dict[GmpMetricScope, tuple[str, float, float]] = {
            "dcgm": (dcgm_filter, dcgm_lookback, dcgm_step),
            "cm_pod": (cm_pod_filter, cm_lookback, cm_step),
            "cm_node": (cm_node_filter, cm_lookback, cm_step),
            "node_exporter": (node_exp_filter, dcgm_lookback, dcgm_step),
        }

        queries: list[tuple[str, str, str, float]] = []
        seen: set[str] = set()

        def _append(mname: str, mtype: str, scope: GmpMetricScope) -> bool:
            if mname in seen:
                return False
            label_filter, lookback, step = scope_cfg[scope]
            if not label_filter:
                return False
            seen.add(mname)
            queries.append((mname, mtype, _bounded_selector(f"{mname}{{{label_filter}}}", lookback), step))
            return True

        # Baseline GPU and accelerator metrics are always queued first so discovery caps or
        # transient discovery failures never drop core metrics.
        if accel_kind in ("gpu", "mixed", "unknown"):
            for mname, mtype in _GKE_DCGM_GPU_METRICS:
                _append(mname, mtype, "dcgm")
        for mname, mtype in _GKE_CONTAINER_ACCEL_BASE_METRICS:
            _append(mname, mtype, "cm_pod")
        if accel_kind in ("tpu", "mixed"):
            for mname, mtype in _GKE_CONTAINER_TPU_EXTRA_METRICS:
                _append(mname, mtype, "cm_pod")

        extra_added = 0
        for mname, scope in discovered:
            if mname in seen:
                continue
            if extra_added >= self._max_discovered_metrics:
                logger.warning(
                    "GKE GMP discovered metrics capped at %d extra metrics; omitting remaining names",
                    self._max_discovered_metrics,
                )
                break
            if _append(mname, _infer_metric_type(mname), scope):
                extra_added += 1
        return queries

    def _write_series_to_writer(
        self,
        *,
        series_list: Sequence[Mapping[str, object]],
        default_metric_name: str,
        metric_type: str,
        node_target_by_name: Mapping[str, _ResolvedNodeTarget],
        allowed_pods: frozenset[str],
        allowed_namespaces: frozenset[str],
        default_target: _ResolvedNodeTarget,
        default_node_name: str,
        window_start: datetime.datetime,
        window_end: datetime.datetime,
        writer: _MTSWriter,
        mts_mod: _MTSModule,
    ) -> None:
        # Group rows by (target_id, timestamp) to keep write calls compact.
        grouped: dict[tuple[str, datetime.datetime], list[object]] = {}
        for series in series_list:
            raw_metric = series.get("metric")
            metric_labels: dict[str, str] = {}
            if isinstance(raw_metric, Mapping):
                for k, v in raw_metric.items():
                    if k != "__name__" and v is not None:
                        metric_labels[str(k)] = str(v)
            # If the series carries pod/namespace attribution (either GKE managed DCGM's
            # `pod`/`namespace` or OSS Prometheus's `exported_pod`/`exported_namespace`),
            # restrict to discovered serving pods so uninvolved GPUs on shared nodes are excluded.
            series_pod = metric_labels.get("pod") or metric_labels.get("exported_pod") or metric_labels.get("pod_name")
            if allowed_pods and series_pod and series_pod not in allowed_pods:
                continue
            series_ns = (
                metric_labels.get("namespace")
                or metric_labels.get("exported_namespace")
                or metric_labels.get("namespace_name")
            )
            if allowed_namespaces and series_ns and series_ns not in allowed_namespaces:
                continue
            mname = (
                str(raw_metric.get("__name__"))
                if isinstance(raw_metric, Mapping) and raw_metric.get("__name__")
                else default_metric_name
            )

            # Resolve the owning Node target from Prometheus labels (or fall back to default node).
            matched_node: Optional[str] = None
            for nkey in ("Hostname", "node", "node_name", "hostname"):
                candidate = metric_labels.get(nkey)
                if candidate and candidate in node_target_by_name:
                    matched_node = candidate
                    break
            target = node_target_by_name[matched_node] if matched_node else default_target
            if matched_node is None and not any(k in metric_labels for k in ("Hostname", "node", "node_name", "hostname")):
                metric_labels["node"] = default_node_name

            raw_values = series.get("values")
            if not isinstance(raw_values, list):
                continue
            for pair in raw_values:
                if not isinstance(pair, list) or len(pair) != 2:
                    continue
                try:
                    ts_epoch = float(pair[0])
                    val = float(pair[1])
                except (TypeError, ValueError):
                    continue
                ts = datetime.datetime.fromtimestamp(ts_epoch, tz=_UTC)
                if ts < window_start or ts > window_end:
                    continue
                grouped.setdefault((target.target_id, ts), []).append(
                    mts_mod.MetricSample(
                        metric_name=mname,
                        value=val,
                        labels=dict(metric_labels),
                        metric_type=metric_type,
                    )
                )

        for (tid, ts), samples in sorted(grouped.items(), key=lambda item: (item[0][1], item[0][0])):
            writer.record_samples(target_id=tid, timestamp=ts, samples=samples)


def _parse_prom_query_range(raw_body: str) -> Optional[list[Mapping[str, object]]]:
    try:
        decoded = json.loads(raw_body)
    except ValueError:
        return None
    if not isinstance(decoded, dict) or decoded.get("status") != "success":
        return None
    data = decoded.get("data")
    if not isinstance(data, dict):
        return None
    result = data.get("result")
    if not isinstance(result, list):
        return None
    return [item for item in result if isinstance(item, Mapping)]


def default_hardware_providers() -> list[HardwareMetricsProvider]:
    """Return the default ordered list of hardware telemetry providers."""
    return [GkeGmpHardwareProvider()]
