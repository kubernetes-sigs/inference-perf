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

"""Live Prometheus /metrics scraper and MetricTimeSeries Parquet collector.

Driven by StackRecord's live ``on_snapshot`` discovery hook so newly scaled pods are
scraped immediately, terminating/deleted pods are marked stale, inference-perf's own
runtime metrics registry is captured in-process, provider hardware collectors (such as
GKE GMP) run post-run, and both ``stack-record.json`` and ``metric-time-series.json`` /
``metrics.parquet`` are co-scrubbed under one shared ephemeral HMAC salt.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
import datetime
import importlib
import logging
from pathlib import Path
import threading
from types import ModuleType
from typing import Optional, Protocol
import urllib.error
import urllib.request
import uuid

from prometheus_client.parser import text_string_to_metric_families

from inference_perf.client.server_metrics.base import StageRuntimeInfo
from inference_perf.config import Config
from inference_perf.config.reportgen.config import MetricTimeSeriesReportConfig
from inference_perf.reportgen.hardware_providers import (
    HardwareMetricsProvider,
    _HardwareHint,
    _MTSModule,
    _MTSWriter,
    default_hardware_providers,
)
from inference_perf.reportgen.stack_record import _StackRecord

logger = logging.getLogger(__name__)

_UTC = datetime.timezone.utc
_RUNNER_TARGET_ID = "load-generator"


HttpGetFn = Callable[[str, float], tuple[int, str]]


class _ResolvedDirectTarget(Protocol):
    @property
    def target_id(self) -> str: ...

    @property
    def object_key(self) -> str: ...

    @property
    def endpoint(self) -> Optional[str]: ...

    @property
    def default_labels(self) -> Mapping[str, str]: ...

    def to_scrape_target(
        self,
        *,
        active_from: Optional[datetime.datetime] = None,
        default_interval_seconds: Optional[float] = None,
    ) -> object: ...


class _StaleTarget(Protocol):
    @property
    def object_key(self) -> str: ...

    @property
    def reason(self) -> str: ...

    @property
    def target_ids(self) -> Sequence[str]: ...


class _DiscoveryPlan(Protocol):
    @property
    def direct_targets(self) -> Sequence[_ResolvedDirectTarget]: ...

    @property
    def stale_targets(self) -> Sequence[_StaleTarget]: ...

    @property
    def hardware_hints(self) -> Sequence[_HardwareHint]: ...


class _ParquetWriterHandle(_MTSWriter, Protocol):
    @property
    def salt(self) -> str: ...

    def set_run_identity(
        self,
        *,
        cid: Optional[str] = None,
        eid: Optional[str] = None,
        uid: Optional[str] = None,
        pid: Optional[str] = None,
    ) -> None: ...

    def set_stages(self, stages: Sequence[object]) -> None: ...

    def mark_target_stale(
        self,
        target_id: str,
        *,
        stale_at: datetime.datetime,
        reason: str,
    ) -> None: ...

    def anonymize_stack_record(self, raw_stack_record: _StackRecord) -> _StackRecord: ...

    def close(self, *, compact: bool = True) -> object: ...


class _RegistrySample(Protocol):
    @property
    def name(self) -> str: ...

    @property
    def value(self) -> float: ...

    @property
    def labels(self) -> Mapping[str, str]: ...


class _RegistryFamily(Protocol):
    @property
    def type(self) -> str: ...

    @property
    def unit(self) -> str: ...

    @property
    def samples(self) -> Sequence[_RegistrySample]: ...


class _MetricRegistry(Protocol):
    def collect(self) -> Iterable[_RegistryFamily]: ...


def _load_mts_module() -> ModuleType:
    try:
        return importlib.import_module("llmd_benchmark_report.artifacts.metric_time_series")
    except ImportError as exc:
        raise RuntimeError(
            "report.metric_time_series requires llmd-benchmark-report>=0.2.3 with metric_time_series support"
        ) from exc


def _load_artifacts_module() -> ModuleType:
    try:
        return importlib.import_module("llmd_benchmark_report.artifacts")
    except ImportError as exc:
        raise RuntimeError("report.metric_time_series requires llmd-benchmark-report>=0.2.3 with artifact support") from exc


_INCLUSTER_SA_TOKEN_PATH = Path("/var/run/secrets/kubernetes.io/serviceaccount/token")


def _read_incluster_sa_token() -> Optional[str]:
    try:
        token = _INCLUSTER_SA_TOKEN_PATH.read_text(encoding="utf-8").strip()
        return token or None
    except OSError:
        return None


def _default_http_get(url: str, timeout_sec: float) -> tuple[int, str]:
    headers = {"Accept": "text/plain; version=0.0.4, */*;q=0.1"}
    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            status_code = int(getattr(resp, "status", 200))
            body = resp.read().decode("utf-8", errors="replace")
            return status_code, body
    except urllib.error.HTTPError as err:
        if int(err.code) == 401:
            sa_token = _read_incluster_sa_token()
            if sa_token is not None:
                auth_req = urllib.request.Request(url, headers={**headers, "Authorization": f"Bearer {sa_token}"})
                try:
                    with urllib.request.urlopen(auth_req, timeout=timeout_sec) as resp:
                        return int(getattr(resp, "status", 200)), resp.read().decode("utf-8", errors="replace")
                except urllib.error.HTTPError as auth_err:
                    auth_body = auth_err.read().decode("utf-8", errors="replace") if auth_err.fp is not None else ""
                    return int(auth_err.code), auth_body
        body = err.read().decode("utf-8", errors="replace") if err.fp is not None else ""
        return int(err.code), body


def parse_prometheus_exposition(
    text: str,
    *,
    sample_factory: Callable[..., object],
    default_labels: Optional[Mapping[str, str]] = None,
) -> list[object]:
    """Parse Prometheus/OpenMetrics text exposition into MetricSample instances.

    Preserves ``# TYPE`` and ``# UNIT`` metadata and merges ``default_labels`` (such as
    pod/namespace/node from StackRecord) without overwriting labels already emitted by
    the scraped endpoint.
    """
    samples: list[object] = []
    base_labels = dict(default_labels) if default_labels else {}
    for family in text_string_to_metric_families(text):
        mtype = str(family.type) if getattr(family, "type", None) else None
        munit = str(family.unit) if getattr(family, "unit", None) else None
        for sample in family.samples:
            merged_labels = dict(base_labels)
            for k, v in sample.labels.items():
                merged_labels[str(k)] = str(v)
            samples.append(
                sample_factory(
                    metric_name=str(sample.name),
                    value=float(sample.value),
                    labels=merged_labels,
                    metric_type=mtype,
                    unit=munit,
                )
            )
    return samples


def collect_registry_samples(
    registry: _MetricRegistry,
    *,
    sample_factory: Callable[..., object],
) -> list[object]:
    """Sample an in-process Prometheus CollectorRegistry into MetricSample instances."""
    samples: list[object] = []
    for family in registry.collect():
        mtype = str(family.type) if family.type else None
        munit = str(family.unit) if family.unit else None
        for sample in family.samples:
            slabels = {str(k): str(v) for k, v in sample.labels.items()}
            samples.append(
                sample_factory(
                    metric_name=str(sample.name),
                    value=float(sample.value),
                    labels=slabels,
                    metric_type=mtype,
                    unit=munit,
                )
            )
    return samples


class MetricTimeSeriesCollector:
    """Lifecycle manager bridging StackRecord discovery, live /metrics scraping, and Parquet output."""

    def __init__(
        self,
        config: Optional[MetricTimeSeriesReportConfig],
        *,
        base_dir: Path | str,
        scrub: bool = True,
        metrics_registry: Optional[_MetricRegistry] = None,
        hardware_providers: Optional[Sequence[HardwareMetricsProvider]] = None,
        http_get: Optional[HttpGetFn] = None,
        scrape_timeout_sec: float = 5.0,
        producer_version: str = "0.0.0",
    ) -> None:
        self._config = config
        self._base_dir = Path(base_dir)
        self._scrub = scrub
        self._metrics_registry = metrics_registry
        self._hardware_providers: list[HardwareMetricsProvider] = (
            list(hardware_providers) if hardware_providers is not None else default_hardware_providers()
        )
        self._http_get = http_get or _default_http_get
        self._scrape_timeout_sec = scrape_timeout_sec
        self._producer_version = producer_version

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

        self._mts_mod: Optional[ModuleType] = None
        self._writer: Optional[_ParquetWriterHandle] = None
        self._window_start: Optional[datetime.datetime] = None

        self._active_targets: dict[str, _ResolvedDirectTarget] = {}
        self._target_ids_by_object_key: dict[str, set[str]] = {}
        self._hardware_hints_by_provider: dict[str, _HardwareHint] = {}
        self._cluster_uid: Optional[str] = None
        self._final_artifact: Optional[object] = None

    @classmethod
    def from_config(
        cls,
        config: Config,
        *,
        base_dir: Path | str,
        metrics_registry: Optional[_MetricRegistry] = None,
        hardware_providers: Optional[Sequence[HardwareMetricsProvider]] = None,
        http_get: Optional[HttpGetFn] = None,
    ) -> "MetricTimeSeriesCollector":
        mts_cfg = config.report.metric_time_series if config.report else None
        sr_cfg = config.report.stack_record if config.report else None
        scrub = sr_cfg.scrub if sr_cfg is not None else True
        return cls(
            mts_cfg,
            base_dir=base_dir,
            scrub=scrub,
            metrics_registry=metrics_registry,
            hardware_providers=hardware_providers,
            http_get=http_get,
        )

    @property
    def enabled(self) -> bool:
        return self._config is not None and self._config.enabled

    @property
    def active(self) -> bool:
        """True once the Parquet writer initialized cleanly and the collector is running."""
        return self._writer is not None

    @property
    def artifact(self) -> Optional[object]:
        return self._final_artifact

    def start(self) -> None:
        """Initialize the crash-safe Parquet writer and start the background scrape loop."""
        if not self.enabled or self._config is None:
            return
        try:
            mts_mod = _load_mts_module()
            art_mod = _load_artifacts_module()
            now = datetime.datetime.now(_UTC)
            self._window_start = now
            self._base_dir.mkdir(parents=True, exist_ok=True)

            header = mts_mod.MetricTimeSeries(
                kind="metric-time-series",
                version=art_mod.ARTIFACT_SCHEMA_VERSION,
                run=art_mod.Run(uid=str(uuid.uuid4())),
                producer=art_mod.Producer(name="inference-perf", version=self._producer_version),
                window=mts_mod.TimeWindow(start=now, end=now, clipped=False),
            )
            policy = art_mod.ScrubPolicy.for_profile("public")
            writer: _ParquetWriterHandle = mts_mod.MetricTimeSeriesParquetWriter(
                header,
                self._base_dir,
                anonymize=self._scrub,
                scrub_policy=policy,
            )
            writer.add_backend(
                mts_mod.BackendInfo(
                    collector="direct-scrape",
                    dialect="openmetrics",
                    interval_seconds=self._config.interval_seconds,
                )
            )
            if self._metrics_registry is not None:
                writer.register_target(
                    mts_mod.ScrapeTarget(
                        id=_RUNNER_TARGET_ID,
                        source="load-generator",
                        collector="in-process",
                        interval_seconds=self._config.interval_seconds,
                        active_from=now,
                    )
                )
            self._mts_mod = mts_mod
            self._writer = writer
        except Exception:
            self._mts_mod = None
            self._writer = None
            logger.warning(
                "MetricTimeSeries collector failed to start; continuing without metrics.parquet",
                exc_info=True,
            )
            return

        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._scrape_loop,
            name="inference-perf-mts-scraper",
            daemon=True,
        )
        self._thread.start()

    def on_snapshot(self, update: object) -> None:
        """Handle live StackRecord SnapshotUpdate callbacks from the watch/checkpoint thread."""
        if self._writer is None or self._mts_mod is None or self._config is None:
            return
        try:
            now = datetime.datetime.now(_UTC)
            plan: _DiscoveryPlan = self._mts_mod.resolve_targets_from_snapshot(
                update,
                salt=self._writer.salt,
            )
            snap = getattr(update, "snapshot", None)
            cluster_uid = getattr(snap, "cluster_id", None)

            with self._lock:
                if isinstance(cluster_uid, str) and cluster_uid:
                    self._cluster_uid = cluster_uid
                    self._writer.set_run_identity(cid=cluster_uid)

                for stale in plan.stale_targets:
                    stale_ids = set(stale.target_ids) | set(self._target_ids_by_object_key.pop(stale.object_key, set()))
                    for tid in stale_ids:
                        self._active_targets.pop(tid, None)
                        self._writer.mark_target_stale(tid, stale_at=now, reason=stale.reason)

                for tgt in plan.direct_targets:
                    self._active_targets[tgt.target_id] = tgt
                    self._target_ids_by_object_key.setdefault(tgt.object_key, set()).add(tgt.target_id)
                    self._writer.register_target(
                        tgt.to_scrape_target(
                            active_from=now,
                            default_interval_seconds=self._config.interval_seconds,
                        )
                    )

                for hint in plan.hardware_hints:
                    existing = self._hardware_hints_by_provider.get(hint.provider)
                    if existing is None:
                        self._hardware_hints_by_provider[hint.provider] = hint
                    else:
                        self._hardware_hints_by_provider[hint.provider] = self._merge_hardware_hints(existing, hint)
        except Exception:
            logger.warning("MetricTimeSeries failed to process StackRecord snapshot update", exc_info=True)

    def _merge_hardware_hints(self, prev: _HardwareHint, curr: _HardwareHint) -> _HardwareHint:
        """Union hosting nodes, pods, and node targets across snapshots so churned pods stay queried."""
        assert self._mts_mod is not None
        nodes_by_name: dict[str, Mapping[str, object]] = {str(n.get("name") or ""): n for n in prev.nodes if n.get("name")}
        for n in curr.nodes:
            if n.get("name"):
                nodes_by_name[str(n["name"])] = n

        pods_by_key: dict[tuple[str, str], Mapping[str, object]] = {
            (str(p.get("namespace") or ""), str(p.get("name") or "")): p for p in prev.pods if p.get("name")
        }
        for p in curr.pods:
            if p.get("name"):
                pods_by_key[(str(p.get("namespace") or ""), str(p.get("name") or ""))] = p

        nt_by_id = {nt.target_id: nt for nt in prev.node_targets}
        for nt in curr.node_targets:
            nt_by_id[nt.target_id] = nt

        prev_models = tuple(getattr(prev, "accelerator_models", ()))
        curr_models = tuple(getattr(curr, "accelerator_models", ()))
        merged_models = tuple(sorted(set(prev_models) | set(curr_models)))

        accel_kind = prev.accelerator_kind
        if curr.accelerator_kind != prev.accelerator_kind:
            if prev.accelerator_kind == "unknown":
                accel_kind = curr.accelerator_kind
            elif curr.accelerator_kind != "unknown":
                accel_kind = "mixed"

        merged: _HardwareHint = self._mts_mod.HardwareProviderHint(
            provider=curr.provider,
            accelerator_kind=accel_kind,
            accelerator_models=merged_models,
            project_id=curr.project_id or prev.project_id,
            location=getattr(curr, "location", None) or getattr(prev, "location", None),
            nodes=tuple(nodes_by_name[k] for k in sorted(nodes_by_name)),
            pods=tuple(pods_by_key[k] for k in sorted(pods_by_key)),
            node_targets=tuple(nt_by_id[k] for k in sorted(nt_by_id)),
        )
        return merged

    def scrape_once(self) -> None:
        """Run one scrape pass across all active direct targets and the local runner registry."""
        if self._writer is None or self._mts_mod is None:
            return
        with self._lock:
            targets = list(self._active_targets.values())
            writer = self._writer
            mts_mod = self._mts_mod

        now = datetime.datetime.now(_UTC)
        if self._metrics_registry is not None:
            try:
                runner_samples = collect_registry_samples(
                    self._metrics_registry,
                    sample_factory=mts_mod.MetricSample,
                )
                with self._lock:
                    if runner_samples:
                        writer.record_samples(target_id=_RUNNER_TARGET_ID, timestamp=now, samples=runner_samples)
                    writer.record_scrape_result(_RUNNER_TARGET_ID, succeeded=True)
            except Exception as exc:
                logger.warning("Failed to sample runner metrics registry: %s", exc)
                with self._lock:
                    writer.record_scrape_result(
                        _RUNNER_TARGET_ID,
                        succeeded=False,
                        error=mts_mod.ScrapeError(ts=now, reason=type(exc).__name__),
                    )

        if not targets:
            return

        def _scrape_one(tgt: _ResolvedDirectTarget) -> tuple[str, datetime.datetime, Optional[list[object]], Optional[object]]:
            ts = datetime.datetime.now(_UTC)
            if not tgt.endpoint:
                return tgt.target_id, ts, None, mts_mod.ScrapeError(ts=ts, reason="NoEndpoint")
            try:
                status_code, body = self._http_get(tgt.endpoint, self._scrape_timeout_sec)
            except TimeoutError:
                return tgt.target_id, ts, None, mts_mod.ScrapeError(ts=ts, reason="Timeout")
            except urllib.error.URLError as err:
                reason = type(err.reason).__name__ if getattr(err, "reason", None) is not None else "URLError"
                return tgt.target_id, ts, None, mts_mod.ScrapeError(ts=ts, reason=reason)
            except Exception as exc:
                return tgt.target_id, ts, None, mts_mod.ScrapeError(ts=ts, reason=type(exc).__name__)

            if status_code != 200:
                return (
                    tgt.target_id,
                    ts,
                    None,
                    mts_mod.ScrapeError(ts=ts, code=status_code, reason=f"HTTP{status_code}"),
                )
            try:
                parsed = parse_prometheus_exposition(
                    body,
                    sample_factory=mts_mod.MetricSample,
                    default_labels=tgt.default_labels,
                )
            except Exception as exc:
                return tgt.target_id, ts, None, mts_mod.ScrapeError(ts=ts, code=status_code, reason=type(exc).__name__)
            return tgt.target_id, ts, parsed, None

        max_workers = min(8, len(targets))
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            results = list(pool.map(_scrape_one, targets))

        with self._lock:
            for tid, ts, samples, err in results:
                if err is not None:
                    writer.record_scrape_result(tid, succeeded=False, error=err)
                    continue
                if samples:
                    writer.record_samples(target_id=tid, timestamp=ts, samples=samples)
                writer.record_scrape_result(tid, succeeded=True)

    def _scrape_loop(self) -> None:
        assert self._config is not None
        interval = self._config.interval_seconds
        while not self._stop_event.is_set():
            try:
                self.scrape_once()
            except Exception:
                logger.warning("MetricTimeSeries scrape tick failed", exc_info=True)
            self._stop_event.wait(interval)

    def finish(
        self,
        *,
        stages: Optional[Mapping[int, StageRuntimeInfo]] = None,
        raw_stack_record: Optional[_StackRecord] = None,
    ) -> tuple[Optional[object], Optional[_StackRecord]]:
        """Stop scraping, run post-run hardware providers, compact Parquet, and co-scrub StackRecord."""
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=max(2.0, self._scrape_timeout_sec + 1.0))
            self._thread = None

        if self._writer is None or self._mts_mod is None or self._config is None:
            return None, raw_stack_record

        try:
            # Final scrape pass ensures short runs always capture end-of-run counter totals.
            self.scrape_once()

            window_start = self._window_start or datetime.datetime.now(_UTC)
            window_end = datetime.datetime.now(_UTC)

            if raw_stack_record is not None:
                sr_run = getattr(raw_stack_record, "run", None)
                if sr_run is not None:
                    self._writer.set_run_identity(
                        cid=getattr(sr_run, "cid", None),
                        eid=getattr(sr_run, "eid", None),
                        uid=getattr(sr_run, "uid", None),
                        pid=getattr(sr_run, "pid", None),
                    )

            if stages:
                stage_windows: list[object] = []
                for stage_id, info in sorted(stages.items()):
                    if stage_id < 0:
                        continue
                    s_start = datetime.datetime.fromtimestamp(info.start_time, tz=_UTC)
                    s_end = datetime.datetime.fromtimestamp(max(info.end_time, info.start_time), tz=_UTC)
                    if s_start < window_start:
                        window_start = s_start
                    if s_end > window_end:
                        window_end = s_end
                    label = (
                        f"concurrency-{info.concurrency_level}"
                        if info.concurrency_level is not None
                        else f"rate-{info.rate:g}qps"
                    )
                    stage_windows.append(
                        self._mts_mod.StageWindow(
                            stage_id=stage_id,
                            start=s_start,
                            end=s_end,
                            label=label,
                        )
                    )
                self._writer.set_stages(stage_windows)

            with self._lock:
                hw_hints = list(self._hardware_hints_by_provider.values())
            mts_proto: _MTSModule = self._mts_mod
            for provider in self._hardware_providers:
                if provider.matches(hw_hints):
                    provider.collect_post_run(
                        hints=hw_hints,
                        window_start=window_start,
                        window_end=window_end,
                        interval_seconds=self._config.interval_seconds,
                        writer=self._writer,
                        mts_mod=mts_proto,
                    )

            final_mts = self._writer.close(compact=True)
            self._final_artifact = final_mts

            final_sr = raw_stack_record
            if raw_stack_record is not None and self._scrub:
                final_sr = self._writer.anonymize_stack_record(raw_stack_record)
            return final_mts, final_sr
        except Exception:
            logger.warning("MetricTimeSeries finalization failed; continuing without metrics.parquet", exc_info=True)
            if raw_stack_record is not None and self._scrub:
                anonymize_fn = getattr(raw_stack_record, "anonymize", None)
                if callable(anonymize_fn):
                    try:
                        scrubbed_fallback: _StackRecord = anonymize_fn()
                        return None, scrubbed_fallback
                    except Exception:
                        logger.warning("Fallback StackRecord anonymization failed; omitting stack-record.json", exc_info=True)
                        return None, None
                return None, None
            return None, raw_stack_record
        finally:
            self._writer = None
