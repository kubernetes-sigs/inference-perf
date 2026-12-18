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

"""Unit and end-to-end reconciliation tests for MetricTimeSeries scraping and GKE GMP hardware collection."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib
import json
from pathlib import Path
import threading
import time
from types import ModuleType
from typing import Optional
import urllib.parse

from pydantic import ValidationError
import pytest

from inference_perf.client.server_metrics.base import StageRuntimeInfo, StageStatus
from inference_perf.config import (
    Config,
    MetricTimeSeriesReportConfig,
    ModelServerClientConfig,
    ReportConfig,
    StackRecordReportConfig,
)
from inference_perf.observability.metrics import build_metrics
from inference_perf.reportgen.hardware_providers import GkeGmpHardwareProvider
from inference_perf.reportgen.metric_time_series import (
    MetricTimeSeriesCollector,
    collect_registry_samples,
    parse_prometheus_exposition,
)
from inference_perf.reportgen.stack_record import StackRecordCaptureAdapter

_UTC = datetime.timezone.utc


# Simple local HTTP server serving Prometheus /metrics text for end-to-end scrape tests.
class _FakeMetricsHttpServer:
    def __init__(self, body: str, *, status: int = 200) -> None:
        self.body = body
        self.status = status
        self.request_count = 0
        owner = self

        class _Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                owner.request_count += 1
                payload = owner.body.encode("utf-8")
                self.send_response(owner.status)
                self.send_header("Content-Type", "text/plain; version=0.0.4")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, format: str, *args: object) -> None:
                return

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.port = int(self._server.server_address[1])
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    def __enter__(self) -> "_FakeMetricsHttpServer":
        self._thread.start()
        return self

    def __exit__(self, _exc_type: object, _exc: object, _tb: object) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=2.0)


# Scripted K8sReader returning a sequence of RawClusterSnapshots across checkpoints for StackRecord capture.
class _ScriptedK8sReader:
    def __init__(self, snapshots: Sequence[object]) -> None:
        self._snapshots = list(snapshots)
        self._idx = 0

    def snapshot(
        self,
        *,
        namespaces: Sequence[str],
        label_selector: Optional[str] = None,
    ) -> object:
        del namespaces, label_selector
        snap = self._snapshots[min(self._idx, len(self._snapshots) - 1)]
        self._idx += 1
        return snap


# Build a minimal K8s Pod dict representing a serving vLLM instance listening on 127.0.0.1:<port>.
def _serving_pod(
    name: str,
    namespace: str,
    *,
    uid: str,
    port: int,
    node_name: str,
    deletion_timestamp: Optional[str] = None,
    accel_resource: str = "nvidia.com/gpu",
) -> dict[str, object]:
    meta: dict[str, object] = {
        "name": name,
        "namespace": namespace,
        "uid": uid,
        "labels": {"app.kubernetes.io/name": "vllm-demo"},
    }
    if deletion_timestamp is not None:
        meta["deletionTimestamp"] = deletion_timestamp
    return {
        "apiVersion": "v1",
        "kind": "Pod",
        "metadata": meta,
        "spec": {
            "nodeName": node_name,
            "containers": [
                {
                    "name": "vllm",
                    "image": "docker.io/vllm/vllm-openai:v0.11.0",
                    "ports": [{"name": "metrics", "containerPort": port, "protocol": "TCP"}],
                    "resources": {"limits": {accel_resource: "4"}},
                }
            ],
        },
        "status": {"phase": "Running", "podIP": "127.0.0.1"},
    }


# Build a K8s Service selecting the demo vLLM pods so StackRecord target_url anchors cleanly.
def _serving_service(namespace: str, port: int) -> dict[str, object]:
    return {
        "apiVersion": "v1",
        "kind": "Service",
        "metadata": {"name": "vllm-demo-svc", "namespace": namespace, "uid": "uid-svc-1"},
        "spec": {
            "selector": {"app.kubernetes.io/name": "vllm-demo"},
            "ports": [{"name": "http", "port": port, "targetPort": port}],
        },
    }


# Build a GKE Node dict carrying providerID and GPU or TPU accelerator labels.
def _gke_node(
    name: str,
    *,
    uid: str = "uid-node-1",
    project: str = "proj-demo-gke",
    zone: str = "us-central1-a",
    is_tpu: bool = False,
) -> dict[str, object]:
    if is_tpu:
        labels = {
            "topology.kubernetes.io/zone": zone,
            "cloud.google.com/gke-tpu-accelerator": "tpu-v5p-slice",
            "cloud.google.com/gke-tpu-topology": "2x2x1",
        }
        capacity = {"google.com/tpu": "4"}
    else:
        labels = {
            "topology.kubernetes.io/zone": zone,
            "cloud.google.com/gke-accelerator": "nvidia-h100-80gb",
        }
        capacity = {"nvidia.com/gpu": "8"}
    return {
        "apiVersion": "v1",
        "kind": "Node",
        "metadata": {"name": name, "uid": uid, "labels": labels},
        "spec": {"providerID": f"gce://{project}/{zone}/{name}"},
        "status": {
            "capacity": capacity,
            "nodeInfo": {"kubeletVersion": "v1.32.2-gke.1297000"},
        },
    }


# Helper to skip cross-repo Parquet tests when llmd-benchmark-report<0.2.3 or pyarrow is absent.
def _import_mts_and_stack_modules() -> tuple[ModuleType, ModuleType, ModuleType]:
    pytest.importorskip("pyarrow")
    try:
        mts_mod = importlib.import_module("llmd_benchmark_report.artifacts.metric_time_series")
        sr_mod = importlib.import_module("llmd_benchmark_report.artifacts.stack_record")
        k8s_mod = importlib.import_module("llmd_benchmark_report.artifacts.stack_record.collector.k8s_client")
    except ImportError:
        pytest.skip("requires llmd-benchmark-report>=0.2.3 with stack_record and metric_time_series")
    if not hasattr(mts_mod, "reconcile_stack_and_metrics") or not hasattr(mts_mod, "resolve_targets_from_snapshot"):
        pytest.skip("requires llmd-benchmark-report with discovery and reconciliation helpers")
    return mts_mod, sr_mod, k8s_mod


# ReportConfig enforces minimal MTS config: disabled by default, positive interval, no second scrub flag,
# and requires report.stack_record.enabled=true when report.metric_time_series.enabled=true.
# Inputs: default ReportConfig, interval<=0, MTS enabled without stack_record, MTS enabled with stack_record.
# Expected: defaults cleanly; ValidationError on invalid interval or missing stack_record; valid when paired.
def test_metric_time_series_config_validation() -> None:
    default_report = ReportConfig()
    assert default_report.metric_time_series is None
    assert "scrub" not in MetricTimeSeriesReportConfig.model_fields

    with pytest.raises(ValidationError):
        MetricTimeSeriesReportConfig(enabled=True, interval_seconds=0.0)

    with pytest.raises(ValidationError, match="requires report.stack_record.enabled: true"):
        ReportConfig(metric_time_series=MetricTimeSeriesReportConfig(enabled=True))

    with pytest.raises(ValidationError, match="requires report.stack_record.enabled: true"):
        ReportConfig(
            stack_record=StackRecordReportConfig(enabled=False),
            metric_time_series=MetricTimeSeriesReportConfig(enabled=True),
        )

    valid = ReportConfig(
        stack_record=StackRecordReportConfig(enabled=True, scrub=True),
        metric_time_series=MetricTimeSeriesReportConfig(enabled=True, interval_seconds=2.5),
    )
    assert valid.metric_time_series is not None
    assert valid.metric_time_series.interval_seconds == 2.5


# parse_prometheus_exposition and collect_registry_samples preserve metric types, labels, and default_labels
# without clobbering labels already emitted by the endpoint.
# Inputs: Prometheus text with gauge/histogram and default_labels; real build_metrics(Config()).registry.
# Expected: parsed samples keep endpoint labels over defaults, and registry samples include runner metrics.
def test_prometheus_exposition_and_registry_sampling() -> None:
    def _sample(**kwargs: object) -> dict[str, object]:
        return dict(kwargs)

    exposition = (
        "# HELP vllm:kv_cache_usage_perc KV cache usage.\n"
        "# TYPE vllm:kv_cache_usage_perc gauge\n"
        'vllm:kv_cache_usage_perc{model_name="Qwen/Qwen3-32B"} 0.45\n'
        "# TYPE vllm:e2e_request_latency_seconds histogram\n"
        'vllm:e2e_request_latency_seconds_bucket{le="0.5",pod="explicit-pod"} 10\n'
    )
    parsed = parse_prometheus_exposition(
        exposition,
        sample_factory=_sample,
        default_labels={"pod": "default-pod", "namespace": "bench-ns", "node": "node-1"},
    )
    assert len(parsed) == 2
    first = parsed[0]
    assert isinstance(first, dict)
    assert first["metric_name"] == "vllm:kv_cache_usage_perc"
    assert first["metric_type"] == "gauge"
    assert first["value"] == 0.45
    assert first["labels"] == {
        "pod": "default-pod",
        "namespace": "bench-ns",
        "node": "node-1",
        "model_name": "Qwen/Qwen3-32B",
    }
    second = parsed[1]
    assert isinstance(second, dict)
    labels2 = second["labels"]
    assert isinstance(labels2, dict)
    assert labels2["pod"] == "explicit-pod"
    assert labels2["le"] == "0.5"

    hub = build_metrics(Config())
    reg_samples = collect_registry_samples(hub.registry, sample_factory=_sample)
    assert len(reg_samples) > 0


# Full end-to-end prototype flow on a GKE GPU cluster: live HTTP /metrics scrape of a discovered vLLM pod,
# in-process runner registry capture, post-run GKE GMP DCGM collection, StageWindow wiring, co-scrubbing,
# zero raw identity leaks, and zero reconciliation issues from reconcile_stack_and_metrics.
# Inputs: local HTTP /metrics server, scripted GKE GPU K8sReader, fake GMP POST endpoint, scrub=True.
# Expected: stack-record.json, metric-time-series.json, metrics.parquet all validate and reconcile cleanly.
def test_end_to_end_gke_gpu_live_scrape_and_co_scrubbed_reconciliation(tmp_path: Path) -> None:
    mts_mod, sr_mod, k8s_mod = _import_mts_and_stack_modules()
    vllm_metrics = (
        "# TYPE vllm:num_requests_running gauge\n"
        'vllm:num_requests_running{model_name="Qwen/Qwen3-32B"} 7\n'
        "# TYPE vllm:kv_cache_usage_perc gauge\n"
        'vllm:kv_cache_usage_perc{model_name="Qwen/Qwen3-32B"} 0.62\n'
    )
    with _FakeMetricsHttpServer(vllm_metrics) as srv:
        ns = "bench-gpu-ns"
        pod = _serving_pod("vllm-gpu-0", ns, uid="uid-pod-gpu-0", port=srv.port, node_name="gke-h100-node-01")
        svc = _serving_service(ns, srv.port)
        node = _gke_node("gke-h100-node-01", project="proj-secret-gke", is_tpu=False)
        snap = k8s_mod.RawClusterSnapshot(
            cluster_id="cluster-secret-uid-1",
            objects=[pod, svc],
            nodes=[node],
        )
        reader = _ScriptedK8sReader([snap, snap])

        gmp_queries: list[dict[str, str]] = []

        def _fake_gmp_post(
            url: str,
            form: Mapping[str, str],
            headers: Mapping[str, str],
            timeout_sec: float,
        ) -> tuple[int, str]:
            del timeout_sec
            assert (
                url
                == "https://monitoring.googleapis.com/v1/projects/proj-secret-gke/location/global/prometheus/api/v1/query_range"
            )
            assert headers.get("Authorization") == "Bearer fake-token"
            gmp_queries.append(dict(form))
            ts_mid = (float(form["start"]) + float(form["end"])) / 2.0
            if form["query"].startswith("last_over_time(DCGM_FI_DEV_GPU_UTIL{"):
                body = json.dumps(
                    {
                        "status": "success",
                        "data": {
                            "resultType": "matrix",
                            "result": [
                                {
                                    "metric": {
                                        "__name__": "DCGM_FI_DEV_GPU_UTIL",
                                        "Hostname": "gke-h100-node-01",
                                        "exported_pod": "vllm-gpu-0",
                                        "exported_namespace": ns,
                                        "gpu": "0",
                                        "UUID": "GPU-secret-uuid-999",
                                    },
                                    "values": [[ts_mid, "93.5"]],
                                }
                            ],
                        },
                    }
                )
            else:
                body = json.dumps({"status": "success", "data": {"resultType": "matrix", "result": []}})
            return 200, body

        cfg = Config(
            report=ReportConfig(
                stack_record=StackRecordReportConfig(enabled=True, scrub=True),
                metric_time_series=MetricTimeSeriesReportConfig(enabled=True, interval_seconds=0.1),
            ),
            server=ModelServerClientConfig(
                base_url=f"http://vllm-demo-svc.{ns}.svc.cluster.local:{srv.port}",
                model_name="Qwen/Qwen3-32B",
            ),
        )
        hub = build_metrics(cfg)
        provider = GkeGmpHardwareProvider(
            token_provider=lambda: ("fake-token", None),
            http_post=_fake_gmp_post,
        )
        collector = MetricTimeSeriesCollector.from_config(
            cfg,
            base_dir=tmp_path,
            metrics_registry=hub.registry,
            hardware_providers=[provider],
        )
        collector.start()
        assert collector.active

        adapter = StackRecordCaptureAdapter.from_config(cfg, reader=reader, defer_scrub=True)
        adapter.start(on_snapshot=collector.on_snapshot)
        stage_start = time.time()
        time.sleep(0.25)
        stage_end = time.time()

        assert adapter.finish() == []
        stages = {
            0: StageRuntimeInfo(
                stage_id=0,
                rate=10.0,
                start_time=stage_start,
                end_time=stage_end,
                status=StageStatus.COMPLETED,
            )
        }
        final_mts, final_sr = collector.finish(stages=stages, raw_stack_record=adapter.raw_record)

    assert final_mts is not None
    assert final_sr is not None
    assert srv.request_count >= 1
    # Verify DCGM query step was clamped to >=15s and Cloud Monitoring query step clamped to >=60s.
    dcgm_queries = [q for q in gmp_queries if q["query"].startswith("last_over_time(DCGM_FI_")]
    cm_queries = [q for q in gmp_queries if q["query"].startswith("last_over_time(kubernetes_io:")]
    assert len(dcgm_queries) + len(cm_queries) == len(gmp_queries)
    assert {q["step"] for q in dcgm_queries} == {"15s"}
    assert {q["step"] for q in cm_queries} == {"60s"}
    # Every hardware query bounds its lookback, so a series ends soon after its last sample
    # instead of repeating the last value for PromQL's default 5 minutes.
    assert all(q["query"].endswith("}[60s])") for q in dcgm_queries)
    assert all(q["query"].endswith("}[120s])") for q in cm_queries)

    # Validate both artifacts independently and cross-reconcile including Parquet rows + coverage!
    sr_obj = sr_mod.StackRecord.model_validate(final_sr.model_dump(mode="json", exclude_none=True))
    mts_raw_text = (tmp_path / "metric-time-series.json").read_text(encoding="utf-8")
    mts_obj = mts_mod.MetricTimeSeries.from_json(mts_raw_text)

    assert sr_obj.validate() == []
    assert mts_obj.validate(base_dir=tmp_path) == []
    assert mts_mod.reconcile_stack_and_metrics(sr_obj, mts_obj, base_dir=tmp_path, check_coverage=True) == []
    assert len(mts_obj.window.stages) == 1
    assert mts_obj.window.stages[0].label == "rate-10qps"

    # Zero raw cluster identifiers in saved JSON or Parquet labels.
    table = mts_mod.read_metric_time_series_rows(mts_obj, tmp_path)
    metric_names = set(table.column("metric_name").to_pylist())
    assert "vllm:num_requests_running" in metric_names
    assert "vllm:kv_cache_usage_perc" in metric_names
    assert "DCGM_FI_DEV_GPU_UTIL" in metric_names
    assert any(m.startswith("inference_perf_") for m in metric_names)

    all_text = mts_raw_text + " " + " ".join(table.column("labels_json").to_pylist())
    for secret in ("vllm-gpu-0", "bench-gpu-ns", "gke-h100-node-01", "proj-secret-gke", "GPU-secret-uuid-999"):
        assert secret not in all_text


# GKE TPU cluster end-to-end test: detects TPU accelerator kind, queries TPU Cloud Monitoring metrics at 60s
# step, skips DCGM queries, and reconciles co-scrubbed StackRecord and MetricTimeSeries cleanly.
# Inputs: GKE TPU node + serving pod + fake GMP returning TPU duty_cycle and tensorcore_utilization.
# Expected: no DCGM queries sent, TPU rows written and reconciled with zero issues.
def test_gke_tpu_hardware_collection_and_reconciliation(tmp_path: Path) -> None:
    mts_mod, sr_mod, k8s_mod = _import_mts_and_stack_modules()
    with _FakeMetricsHttpServer("vllm:num_requests_running 2\n") as srv:
        ns = "bench-tpu-ns"
        pod = _serving_pod(
            "vllm-tpu-0",
            ns,
            uid="uid-pod-tpu-0",
            port=srv.port,
            node_name="gke-tpu-v5p-node-01",
            accel_resource="google.com/tpu",
        )
        svc = _serving_service(ns, srv.port)
        node = _gke_node("gke-tpu-v5p-node-01", project="proj-tpu-demo", is_tpu=True)
        snap = k8s_mod.RawClusterSnapshot(cluster_id="cluster-tpu-1", objects=[pod, svc], nodes=[node])
        reader = _ScriptedK8sReader([snap, snap])

        seen_queries: list[str] = []

        def _fake_tpu_gmp(
            url: str,
            form: Mapping[str, str],
            headers: Mapping[str, str],
            timeout_sec: float,
        ) -> tuple[int, str]:
            del url, headers, timeout_sec
            seen_queries.append(form["query"])
            assert form["step"] == "60s"
            ts_mid = (float(form["start"]) + float(form["end"])) / 2.0
            if "tensorcore_utilization" in form["query"]:
                body = json.dumps(
                    {
                        "status": "success",
                        "data": {
                            "resultType": "matrix",
                            "result": [
                                {
                                    "metric": {
                                        "__name__": "kubernetes_io:container_accelerator_tensorcore_utilization",
                                        "pod_name": "vllm-tpu-0",
                                        "namespace_name": ns,
                                        "node_name": "gke-tpu-v5p-node-01",
                                        "chip_id": "0",
                                    },
                                    "values": [[ts_mid, "78.4"]],
                                }
                            ],
                        },
                    }
                )
            else:
                body = json.dumps({"status": "success", "data": {"resultType": "matrix", "result": []}})
            return 200, body

        cfg = Config(
            report=ReportConfig(
                stack_record=StackRecordReportConfig(enabled=True, scrub=True),
                metric_time_series=MetricTimeSeriesReportConfig(enabled=True, interval_seconds=0.1),
            ),
            server=ModelServerClientConfig(
                base_url=f"http://vllm-demo-svc.{ns}.svc.cluster.local:{srv.port}",
                model_name="Qwen/Qwen3-32B",
            ),
        )
        collector = MetricTimeSeriesCollector.from_config(
            cfg,
            base_dir=tmp_path,
            hardware_providers=[GkeGmpHardwareProvider(token_provider=lambda: ("tok", None), http_post=_fake_tpu_gmp)],
        )
        collector.start()
        adapter = StackRecordCaptureAdapter.from_config(cfg, reader=reader, defer_scrub=True)
        adapter.start(on_snapshot=collector.on_snapshot)
        time.sleep(0.15)
        adapter.finish()
        final_mts, final_sr = collector.finish(raw_stack_record=adapter.raw_record)

    assert final_mts is not None and final_sr is not None
    assert not any("DCGM_" in q for q in seen_queries)
    assert all(q.startswith("last_over_time(kubernetes_io:") and q.endswith("}[120s])") for q in seen_queries)
    assert any("tensorcore_utilization" in q for q in seen_queries)
    assert any("memory_bandwidth_utilization" in q for q in seen_queries)

    sr_obj = sr_mod.StackRecord.model_validate(final_sr.model_dump(mode="json", exclude_none=True))
    mts_obj = mts_mod.MetricTimeSeries.from_json((tmp_path / "metric-time-series.json").read_text(encoding="utf-8"))
    assert mts_mod.reconcile_stack_and_metrics(sr_obj, mts_obj, base_dir=tmp_path, check_coverage=True) == []
    tbl = mts_mod.read_metric_time_series_rows(mts_obj, tmp_path)
    assert "kubernetes_io:container_accelerator_tensorcore_utilization" in set(tbl.column("metric_name").to_pylist())


# Mid-run pod churn (Pod A terminates, Pod B joins) plus degraded scrape & GMP 403/missing-ADC fallbacks:
# ensures terminated pods are marked stale, new pods get scraped, failed scrapes record ScrapeError without
# aborting, missing GMP IAM records SkippedPlane(node-hardware), and full reconciliation still passes.
# Inputs: 2-checkpoint scripted K8sReader with pod churn, HTTP 500 server for Pod A, HTTP 200 for Pod B, GMP 403.
# Expected: Pod A stale_reason=terminating with failed scrape_stats; Pod B succeeded; SkippedPlane recorded; reconcile==[].
def test_mid_run_pod_churn_scrape_errors_and_gmp_forbidden_degrade_cleanly(tmp_path: Path) -> None:
    mts_mod, sr_mod, k8s_mod = _import_mts_and_stack_modules()
    with (
        _FakeMetricsHttpServer("error", status=500) as srv_a,
        _FakeMetricsHttpServer("vllm:num_requests_running 5\n", status=200) as srv_b,
    ):
        ns = "bench-churn-ns"
        node = _gke_node("gke-churn-node-01", project="proj-churn")
        svc = _serving_service(ns, srv_a.port)
        pod_a_live = _serving_pod("vllm-a", ns, uid="uid-pod-a", port=srv_a.port, node_name="gke-churn-node-01")
        pod_a_term = _serving_pod(
            "vllm-a",
            ns,
            uid="uid-pod-a",
            port=srv_a.port,
            node_name="gke-churn-node-01",
            deletion_timestamp="2026-12-11T10:20:00Z",
        )
        pod_b_live = _serving_pod("vllm-b", ns, uid="uid-pod-b", port=srv_b.port, node_name="gke-churn-node-01")

        snap0 = k8s_mod.RawClusterSnapshot(cluster_id="cluster-churn", objects=[pod_a_live, svc], nodes=[node])
        snap1 = k8s_mod.RawClusterSnapshot(
            cluster_id="cluster-churn",
            objects=[pod_a_term, pod_b_live, svc],
            nodes=[node],
        )
        reader = _ScriptedK8sReader([snap0, snap1, snap1])

        cfg = Config(
            report=ReportConfig(
                stack_record=StackRecordReportConfig(enabled=True, scrub=True),
                metric_time_series=MetricTimeSeriesReportConfig(enabled=True, interval_seconds=0.1),
            ),
            server=ModelServerClientConfig(
                base_url=f"http://vllm-demo-svc.{ns}.svc.cluster.local:{srv_a.port}",
                model_name="Qwen/Qwen3-32B",
            ),
        )
        # GMP returns 403 Forbidden -> must record SkippedPlane(node-hardware, Forbidden).
        gmp_403 = GkeGmpHardwareProvider(
            token_provider=lambda: ("tok", None),
            http_post=lambda _u, _f, _h, _t: (403, "permission denied"),
        )
        collector = MetricTimeSeriesCollector.from_config(cfg, base_dir=tmp_path, hardware_providers=[gmp_403])
        collector.start()
        adapter = StackRecordCaptureAdapter.from_config(cfg, reader=reader, defer_scrub=True)
        adapter.start(on_snapshot=collector.on_snapshot)
        time.sleep(0.15)
        adapter.checkpoint()
        time.sleep(0.2)
        adapter.finish()
        final_mts, final_sr = collector.finish(raw_stack_record=adapter.raw_record)

    assert final_mts is not None and final_sr is not None
    sr_obj = sr_mod.StackRecord.model_validate(final_sr.model_dump(mode="json", exclude_none=True))
    mts_obj = mts_mod.MetricTimeSeries.from_json((tmp_path / "metric-time-series.json").read_text(encoding="utf-8"))

    # Pod A recorded HTTP500 failures and became stale; Pod B recorded successes.
    stale_targets = [t for t in mts_obj.targets if t.stale_reason == "terminating"]
    active_pod_targets = [t for t in mts_obj.targets if t.stale_reason is None and t.collector == "direct-scrape"]
    assert len(stale_targets) == 1
    assert stale_targets[0].scrape_stats.failed >= 1
    assert len(active_pod_targets) == 1
    assert active_pod_targets[0].scrape_stats.succeeded >= 1

    # SkippedPlane recorded for node-hardware so strict coverage reconciliation passes!
    assert mts_obj.provenance.skipped is not None
    assert any(s.plane == "node-hardware" and s.reason == "Forbidden" for s in mts_obj.provenance.skipped)
    assert mts_mod.reconcile_stack_and_metrics(sr_obj, mts_obj, base_dir=tmp_path, check_coverage=True) == []


# Unscrubbed mode (stack_record.scrub=False) and missing GCP ADC credentials:
# ensures MTS inherits scrub=False, keeps raw names intact across both artifacts, records NoCredentials skip,
# and reconciles cleanly without scrubbing mismatch.
# Inputs: scrub=False config, failing token_provider, local HTTP /metrics server.
# Expected: both artifacts anonymized=False with raw pod/node names, NoCredentials skip, reconcile==[].
def test_unscrubbed_mode_and_missing_gcp_adc_reconcile(tmp_path: Path) -> None:
    mts_mod, sr_mod, k8s_mod = _import_mts_and_stack_modules()
    with _FakeMetricsHttpServer("vllm:num_requests_running 3\n") as srv:
        ns = "raw-bench-ns"
        pod = _serving_pod("vllm-raw-0", ns, uid="uid-raw-0", port=srv.port, node_name="gke-raw-node-01")
        svc = _serving_service(ns, srv.port)
        node = _gke_node("gke-raw-node-01", project="proj-raw")
        snap = k8s_mod.RawClusterSnapshot(cluster_id="cluster-raw-1", objects=[pod, svc], nodes=[node])
        reader = _ScriptedK8sReader([snap, snap])

        cfg = Config(
            report=ReportConfig(
                stack_record=StackRecordReportConfig(enabled=True, scrub=False),
                metric_time_series=MetricTimeSeriesReportConfig(enabled=True, interval_seconds=0.1),
            ),
            server=ModelServerClientConfig(
                base_url=f"http://vllm-demo-svc.{ns}.svc.cluster.local:{srv.port}",
                model_name="Qwen/Qwen3-32B",
            ),
        )

        def _missing_adc() -> tuple[str, Optional[str]]:
            raise RuntimeError("ADC not configured")

        collector = MetricTimeSeriesCollector.from_config(
            cfg,
            base_dir=tmp_path,
            hardware_providers=[GkeGmpHardwareProvider(token_provider=_missing_adc)],
        )
        collector.start()
        adapter = StackRecordCaptureAdapter.from_config(cfg, reader=reader, defer_scrub=True)
        adapter.start(on_snapshot=collector.on_snapshot)
        time.sleep(0.15)
        adapter.finish()
        final_mts, final_sr = collector.finish(raw_stack_record=adapter.raw_record)

    assert final_mts is not None and final_sr is not None
    sr_obj = sr_mod.StackRecord.model_validate(final_sr.model_dump(mode="json", exclude_none=True))
    mts_obj = mts_mod.MetricTimeSeries.from_json((tmp_path / "metric-time-series.json").read_text(encoding="utf-8"))
    assert sr_obj.anonymized is False
    assert mts_obj.anonymized is False
    assert mts_obj.provenance.skipped is not None
    assert any(s.plane == "node-hardware" and s.reason == "NoCredentials" for s in mts_obj.provenance.skipped)
    assert mts_mod.reconcile_stack_and_metrics(sr_obj, mts_obj, base_dir=tmp_path, check_coverage=True) == []


# Verifies PromQL regex escaping does not escape '-' (rejected by GMP as U+002D) and that DCGM
# pod attribution filtering supports both GKE managed (`pod`/`namespace`) and OSS Prometheus
# (`exported_pod`/`exported_namespace`) while excluding unrelated pods on shared GPU nodes.
def test_gke_gmp_promql_regex_and_pod_attribution_filtering(tmp_path: Path) -> None:
    from inference_perf.reportgen.hardware_providers import _promql_regex_union

    regex = _promql_regex_union(["gke-cluster-pool-1-ab12", "node.with.dots"])
    assert r"\-" not in regex
    assert "gke-cluster-pool-1-ab12" in regex
    assert r"node\\.with\\.dots" in regex

    mts_mod, sr_mod, k8s_mod = _import_mts_and_stack_modules()
    seen_queries: list[str] = []

    def _fake_token() -> tuple[str, Optional[str]]:
        return ("tok-test", "proj-hyphen-1")

    def _fake_post(
        url: str,
        form: Mapping[str, str],
        headers: Mapping[str, str],
        timeout: float,
    ) -> tuple[int, str]:
        del url, headers, timeout
        q = form["query"]
        seen_queries.append(q)
        assert r"\-" not in q
        ts = (float(form["start"]) + float(form["end"])) / 2.0
        if q.startswith("last_over_time(DCGM_FI_DEV_GPU_UTIL{"):
            return (
                200,
                json.dumps(
                    {
                        "status": "success",
                        "data": {
                            "resultType": "matrix",
                            "result": [
                                # GKE managed DCGM style (`pod` / `namespace`) -> kept
                                {
                                    "metric": {
                                        "__name__": "DCGM_FI_DEV_GPU_UTIL",
                                        "Hostname": "gke-demo-gpu-01",
                                        "namespace": "bench-ns",
                                        "pod": "vllm-prefill-0",
                                        "gpu": "0",
                                    },
                                    "values": [[ts, "88"]],
                                },
                                # OSS Prometheus style (`exported_pod` / `exported_namespace`) -> kept
                                {
                                    "metric": {
                                        "__name__": "DCGM_FI_DEV_GPU_UTIL",
                                        "Hostname": "gke-demo-gpu-01",
                                        "exported_namespace": "bench-ns",
                                        "exported_pod": "vllm-prefill-0",
                                        "gpu": "1",
                                    },
                                    "values": [[ts, "77"]],
                                },
                                # Unrelated pod on the same GPU node -> filtered out
                                {
                                    "metric": {
                                        "__name__": "DCGM_FI_DEV_GPU_UTIL",
                                        "Hostname": "gke-demo-gpu-01",
                                        "namespace": "other-ns",
                                        "pod": "unrelated-train-0",
                                        "gpu": "2",
                                    },
                                    "values": [[ts, "99"]],
                                },
                            ],
                        },
                    }
                ),
            )
        return (200, json.dumps({"status": "success", "data": {"resultType": "matrix", "result": []}}))

    with _FakeMetricsHttpServer("vllm:num_requests_running 1\n") as srv:
        ns = "bench-ns"
        pod = _serving_pod("vllm-prefill-0", ns, uid="uid-prefill-0", port=srv.port, node_name="gke-demo-gpu-01")
        svc = _serving_service(ns, srv.port)
        node = _gke_node("gke-demo-gpu-01", project="proj-hyphen-1")
        snap = k8s_mod.RawClusterSnapshot(cluster_id="cluster-hyphen-1", objects=[pod, svc], nodes=[node])
        reader = _ScriptedK8sReader([snap, snap])

        cfg = Config(
            report=ReportConfig(
                stack_record=StackRecordReportConfig(enabled=True, scrub=False),
                metric_time_series=MetricTimeSeriesReportConfig(enabled=True, interval_seconds=0.1),
            ),
            server=ModelServerClientConfig(
                base_url=f"http://vllm-demo-svc.{ns}.svc.cluster.local:{srv.port}",
                model_name="Qwen/Qwen3-32B",
            ),
        )
        collector = MetricTimeSeriesCollector.from_config(
            cfg,
            base_dir=tmp_path,
            hardware_providers=[GkeGmpHardwareProvider(token_provider=_fake_token, http_post=_fake_post)],
        )
        collector.start()
        adapter = StackRecordCaptureAdapter.from_config(cfg, reader=reader, defer_scrub=True)
        adapter.start(on_snapshot=collector.on_snapshot)
        time.sleep(0.15)
        adapter.finish()
        final_mts, final_sr = collector.finish(raw_stack_record=adapter.raw_record)

    assert final_mts is not None and final_sr is not None
    assert any(
        q.startswith('last_over_time(DCGM_FI_DEV_GPU_UTIL{Hostname="')
        or q.startswith('last_over_time(DCGM_FI_DEV_GPU_UTIL{Hostname=~"')
        for q in seen_queries
    )
    sr_obj = sr_mod.StackRecord.model_validate(final_sr.model_dump(mode="json", exclude_none=True))
    mts_obj = mts_mod.MetricTimeSeries.from_json((tmp_path / "metric-time-series.json").read_text(encoding="utf-8"))
    rows = mts_mod.read_metric_time_series_rows(mts_obj, tmp_path).to_pylist()
    dcgm_vals = sorted(float(r["value"]) for r in rows if r["metric_name"] == "DCGM_FI_DEV_GPU_UTIL")
    assert dcgm_vals == [77.0, 88.0]
    assert mts_mod.reconcile_stack_and_metrics(sr_obj, mts_obj, base_dir=tmp_path, check_coverage=True) == []


# Two-step GMP prefix discovery queries `/api/v1/label/__name__/values?match[]=...`, deduplicates against baseline
# metrics, skips `_bucket`/`_created` and unrelated/malformed names, and routes each scope to its expected selector and step.
# Inputs: GPU node, fake `http_get` returning DCGM prof, CM pod/node, node-exporter, bucket/created, and unrelated names.
# Expected: exact bounded `query_range` calls with right labels/steps, inferred counter/gauge types, and zero reconcile issues.
def test_gke_gmp_prefix_discovery_selects_and_queries_matching_metrics(tmp_path: Path) -> None:
    mts_mod, sr_mod, k8s_mod = _import_mts_and_stack_modules()
    seen_get_urls: list[str] = []
    seen_posts: list[dict[str, str]] = []
    post_lock = threading.Lock()

    # Return a curated mix of matching, duplicate baseline, skipped-suffix, unrelated, and invalid metric names.
    def _fake_get(url: str, headers: Mapping[str, str], timeout_sec: float) -> tuple[int, str]:
        del timeout_sec
        assert headers.get("Authorization") == "Bearer tok-disc"
        seen_get_urls.append(url)
        return (
            200,
            json.dumps(
                {
                    "status": "success",
                    "data": [
                        "DCGM_FI_DEV_GPU_UTIL",
                        "DCGM_FI_PROF_SM_ACTIVE",
                        "kubernetes_io:container_memory_used_bytes",
                        "kubernetes_io:pod_network_received_bytes_count",
                        "kubernetes_io:node_cpu_core_usage_time",
                        "node_nvme_io_time_seconds_total",
                        "node_disk_read_time_seconds_bucket",
                        "node_disk_read_time_seconds_created",
                        "unrelated_app_requests_total",
                        "bad-metric{name}",
                    ],
                }
            ),
        )

    # Record every query_range POST and echo one sample for each newly discovered metric.
    def _fake_post(url: str, form: Mapping[str, str], headers: Mapping[str, str], timeout_sec: float) -> tuple[int, str]:
        del headers, timeout_sec
        assert url.endswith("/api/v1/query_range")
        with post_lock:
            seen_posts.append(dict(form))
        q = form["query"]
        ts = (float(form["start"]) + float(form["end"])) / 2.0
        for name, labels, val in (
            ("DCGM_FI_PROF_SM_ACTIVE", {"Hostname": "gke-gpu-1", "gpu": "0"}, "0.82"),
            (
                "kubernetes_io:container_memory_used_bytes",
                {"namespace_name": "ns-disc", "pod_name": "vllm-0", "node": "gke-gpu-1"},
                "1024",
            ),
            (
                "kubernetes_io:pod_network_received_bytes_count",
                {"namespace_name": "ns-disc", "pod_name": "vllm-0", "node": "gke-gpu-1"},
                "2048",
            ),
            ("kubernetes_io:node_cpu_core_usage_time", {"node_name": "gke-gpu-1"}, "55.5"),
            ("node_nvme_io_time_seconds_total", {"node": "gke-gpu-1", "device": "nvme0n1"}, "12.0"),
        ):
            if q.startswith(f"last_over_time({name}{{"):
                return (
                    200,
                    json.dumps(
                        {
                            "status": "success",
                            "data": {
                                "resultType": "matrix",
                                "result": [{"metric": {"__name__": name, **labels}, "values": [[ts, val]]}],
                            },
                        }
                    ),
                )
        return (200, json.dumps({"status": "success", "data": {"resultType": "matrix", "result": []}}))

    with _FakeMetricsHttpServer("vllm:num_requests_running 2\n") as srv:
        pod = _serving_pod("vllm-0", "ns-disc", uid="uid-vllm-0", port=srv.port, node_name="gke-gpu-1")
        svc = _serving_service("ns-disc", srv.port)
        node = _gke_node("gke-gpu-1", project="proj-disc")
        snap = k8s_mod.RawClusterSnapshot(cluster_id="cid-disc", objects=[pod, svc], nodes=[node])
        cfg = Config(
            report=ReportConfig(
                stack_record=StackRecordReportConfig(enabled=True, scrub=True),
                metric_time_series=MetricTimeSeriesReportConfig(enabled=True, interval_seconds=0.1),
            ),
            server=ModelServerClientConfig(
                base_url=f"http://vllm-demo-svc.ns-disc.svc.cluster.local:{srv.port}", model_name="m"
            ),
        )
        provider = GkeGmpHardwareProvider(
            token_provider=lambda: ("tok-disc", None),
            http_post=_fake_post,
            http_get=_fake_get,
        )
        collector = MetricTimeSeriesCollector.from_config(cfg, base_dir=tmp_path, hardware_providers=[provider])
        collector.start()
        adapter = StackRecordCaptureAdapter.from_config(cfg, reader=_ScriptedK8sReader([snap, snap]), defer_scrub=True)
        adapter.start(on_snapshot=collector.on_snapshot)
        time.sleep(0.15)
        adapter.finish()
        final_mts, final_sr = collector.finish(raw_stack_record=adapter.raw_record)

    assert final_mts is not None and final_sr is not None
    assert len(seen_get_urls) == 1
    parsed_url = urllib.parse.urlparse(seen_get_urls[0])
    assert parsed_url.path == "/v1/projects/proj-disc/location/global/prometheus/api/v1/label/__name__/values"
    match_param = urllib.parse.parse_qs(parsed_url.query)["match[]"][0]
    assert "DCGM_FI_DEV_" in match_param and "node_nvme_" in match_param and "kubernetes_io:pod_network_" in match_param

    queries_by_text = [p["query"] for p in seen_posts]
    # Duplicate baseline metric is queried only once.
    assert sum(1 for q in queries_by_text if q.startswith("last_over_time(DCGM_FI_DEV_GPU_UTIL{")) == 1
    assert any(
        p["query"].startswith('last_over_time(DCGM_FI_PROF_SM_ACTIVE{Hostname=~"gke-gpu-1"}[60s])') and p["step"] == "15s"
        for p in seen_posts
    )
    assert any(
        p["query"].startswith('last_over_time(kubernetes_io:node_cpu_core_usage_time{node_name=~"gke-gpu-1"}[120s])')
        and p["step"] == "60s"
        for p in seen_posts
    )
    assert any(
        p["query"].startswith('last_over_time(node_nvme_io_time_seconds_total{node=~"gke-gpu-1"}[60s])') and p["step"] == "15s"
        for p in seen_posts
    )
    for skipped in ("_bucket", "_created", "unrelated_app_requests_total", "bad-metric"):
        assert not any(skipped in q for q in queries_by_text)

    mts_obj = mts_mod.MetricTimeSeries.from_json((tmp_path / "metric-time-series.json").read_text(encoding="utf-8"))
    sr_obj = sr_mod.StackRecord.model_validate(final_sr.model_dump(mode="json", exclude_none=True))
    assert mts_obj.metrics["DCGM_FI_PROF_SM_ACTIVE"].type == "gauge"
    assert mts_obj.metrics["kubernetes_io:container_memory_used_bytes"].type == "gauge"
    assert mts_obj.metrics["kubernetes_io:pod_network_received_bytes_count"].type == "counter"
    assert mts_obj.metrics["kubernetes_io:node_cpu_core_usage_time"].type == "counter"
    assert mts_obj.metrics["node_nvme_io_time_seconds_total"].type == "counter"
    assert mts_mod.reconcile_stack_and_metrics(sr_obj, mts_obj, base_dir=tmp_path, check_coverage=True) == []


# Prefix discovery on TPU omits DCGM prefixes, keeps all TPU baseline metrics, and respects `max_discovered_metrics`.
# Inputs: TPU node, `max_discovered_metrics=2`, fake `http_get` returning 4 extra matching metrics plus a DCGM metric.
# Expected: no `DCGM_FI_` in discovery selector or POSTs, all 5 TPU baseline queries sent, and only 2 extra queries appended.
def test_gke_gmp_prefix_discovery_tpu_excludes_dcgm_and_respects_cap(tmp_path: Path) -> None:
    mts_mod, sr_mod, k8s_mod = _import_mts_and_stack_modules()
    seen_get_urls: list[str] = []
    seen_queries: list[str] = []
    post_lock = threading.Lock()

    # Return four eligible non-baseline metrics plus one DCGM metric that must be ignored on TPU.
    def _fake_get(url: str, headers: Mapping[str, str], timeout_sec: float) -> tuple[int, str]:
        del headers, timeout_sec
        seen_get_urls.append(url)
        return (
            200,
            json.dumps(
                {
                    "status": "success",
                    "data": [
                        "DCGM_FI_DEV_GPU_UTIL",
                        "kubernetes_io:container_accelerator_new_metric",
                        "kubernetes_io:container_cpu_core_usage_time",
                        "node_memory_MemAvailable_bytes",
                        "node_nvme_read_bytes_total",
                    ],
                }
            ),
        )

    # Record posted PromQL strings and return empty matrices.
    def _fake_post(url: str, form: Mapping[str, str], headers: Mapping[str, str], timeout_sec: float) -> tuple[int, str]:
        del url, headers, timeout_sec
        with post_lock:
            seen_queries.append(form["query"])
        return (200, json.dumps({"status": "success", "data": {"resultType": "matrix", "result": []}}))

    with _FakeMetricsHttpServer("vllm:num_requests_running 1\n") as srv:
        pod = _serving_pod(
            "vllm-tpu-0",
            "ns-tpu",
            uid="uid-tpu-0",
            port=srv.port,
            node_name="gke-tpu-1",
            accel_resource="google.com/tpu",
        )
        svc = _serving_service("ns-tpu", srv.port)
        node = _gke_node("gke-tpu-1", project="proj-tpu", is_tpu=True)
        snap = k8s_mod.RawClusterSnapshot(cluster_id="cid-tpu", objects=[pod, svc], nodes=[node])
        cfg = Config(
            report=ReportConfig(
                stack_record=StackRecordReportConfig(enabled=True, scrub=True),
                metric_time_series=MetricTimeSeriesReportConfig(enabled=True, interval_seconds=0.1),
            ),
            server=ModelServerClientConfig(
                base_url=f"http://vllm-demo-svc.ns-tpu.svc.cluster.local:{srv.port}", model_name="m"
            ),
        )
        provider = GkeGmpHardwareProvider(
            token_provider=lambda: ("tok-tpu", None),
            http_post=_fake_post,
            http_get=_fake_get,
            max_discovered_metrics=2,
        )
        collector = MetricTimeSeriesCollector.from_config(cfg, base_dir=tmp_path, hardware_providers=[provider])
        collector.start()
        adapter = StackRecordCaptureAdapter.from_config(cfg, reader=_ScriptedK8sReader([snap, snap]), defer_scrub=True)
        adapter.start(on_snapshot=collector.on_snapshot)
        time.sleep(0.15)
        adapter.finish()
        final_mts, final_sr = collector.finish(raw_stack_record=adapter.raw_record)

    assert final_mts is not None and final_sr is not None
    assert "DCGM_FI_" not in urllib.parse.unquote(seen_get_urls[0])
    assert not any("DCGM_" in q for q in seen_queries)
    # 5 TPU baseline metrics + 2 capped extra metrics (sorted alphabetically).
    assert len(seen_queries) == 7
    assert any("kubernetes_io:container_accelerator_new_metric" in q for q in seen_queries)
    assert any("kubernetes_io:container_cpu_core_usage_time" in q for q in seen_queries)
    assert not any("node_memory_MemAvailable_bytes" in q for q in seen_queries)
    assert not any("node_nvme_read_bytes_total" in q for q in seen_queries)
    sr_obj = sr_mod.StackRecord.model_validate(final_sr.model_dump(mode="json", exclude_none=True))
    mts_obj = mts_mod.MetricTimeSeries.from_json((tmp_path / "metric-time-series.json").read_text(encoding="utf-8"))
    assert mts_mod.reconcile_stack_and_metrics(sr_obj, mts_obj, base_dir=tmp_path, check_coverage=True) == []


# Helper running one GKE GPU collection pass with a given discovery GET behavior and returning call counts and skipped plane reasons.
# Inputs: temp dir, fake `http_get`, and `discover_metrics` toggle.
# Expected: returns `(get_calls, post_calls, skipped_reasons)` for assertion in fallback/skip tests.
def _run_gmp_discovery_case(
    tmp_path: Path,
    *,
    mode: str,
    discover_metrics: bool = True,
) -> tuple[int, int, list[tuple[str, str]]]:
    mts_mod, _sr_mod, k8s_mod = _import_mts_and_stack_modules()
    counts = {"get": 0, "post": 0}
    lock = threading.Lock()

    # Simulate HTTP 500, HTTP 403, invalid JSON, timeout, or empty success from the discovery endpoint.
    def _fake_get(url: str, headers: Mapping[str, str], timeout_sec: float) -> tuple[int, str]:
        del url, headers, timeout_sec
        with lock:
            counts["get"] += 1
        if mode == "timeout":
            raise TimeoutError("timed out")
        if mode == "forbidden":
            return 403, "denied"
        if mode == "http500":
            return 500, "boom"
        if mode == "badjson":
            return 200, "not-json"
        return 200, json.dumps({"status": "success", "data": []})

    # Count query_range POST calls and return empty matrices.
    def _fake_post(url: str, form: Mapping[str, str], headers: Mapping[str, str], timeout_sec: float) -> tuple[int, str]:
        del url, form, headers, timeout_sec
        with lock:
            counts["post"] += 1
        return 200, json.dumps({"status": "success", "data": {"resultType": "matrix", "result": []}})

    with _FakeMetricsHttpServer("vllm:num_requests_running 1\n") as srv:
        pod = _serving_pod("vllm-0", "ns-fb", uid="uid-fb-0", port=srv.port, node_name="gke-fb-1")
        svc = _serving_service("ns-fb", srv.port)
        node = _gke_node("gke-fb-1", project="proj-fb")
        snap = k8s_mod.RawClusterSnapshot(cluster_id="cid-fb", objects=[pod, svc], nodes=[node])
        cfg = Config(
            report=ReportConfig(
                stack_record=StackRecordReportConfig(enabled=True, scrub=True),
                metric_time_series=MetricTimeSeriesReportConfig(enabled=True, interval_seconds=0.1),
            ),
            server=ModelServerClientConfig(
                base_url=f"http://vllm-demo-svc.ns-fb.svc.cluster.local:{srv.port}", model_name="m"
            ),
        )
        provider = GkeGmpHardwareProvider(
            token_provider=lambda: ("tok", None),
            http_post=_fake_post,
            http_get=_fake_get,
            discover_metrics=discover_metrics,
        )
        collector = MetricTimeSeriesCollector.from_config(cfg, base_dir=tmp_path, hardware_providers=[provider])
        collector.start()
        adapter = StackRecordCaptureAdapter.from_config(cfg, reader=_ScriptedK8sReader([snap, snap]), defer_scrub=True)
        adapter.start(on_snapshot=collector.on_snapshot)
        time.sleep(0.1)
        adapter.finish()
        collector.finish(raw_stack_record=adapter.raw_record)

    mts_obj = mts_mod.MetricTimeSeries.from_json((tmp_path / "metric-time-series.json").read_text(encoding="utf-8"))
    skipped = [(s.plane, s.reason) for s in (mts_obj.provenance.skipped or [])]
    return counts["get"], counts["post"], skipped


# GMP discovery handles transient errors, invalid JSON, 403 Forbidden, and `discover_metrics=False` cleanly.
# Inputs: five isolated runs covering `http500`, `timeout`, `badjson`, `forbidden`, and `discover_metrics=False`.
# Expected: transient errors fall back to 8 baseline GPU queries; 403 emits zero POSTs + Forbidden skip; disabled skips GET.
@pytest.mark.parametrize(
    ("mode", "discover", "want_get", "want_post", "want_forbidden"),
    [
        ("http500", True, 1, 8, False),
        ("timeout", True, 1, 8, False),
        ("badjson", True, 1, 8, False),
        ("forbidden", True, 1, 0, True),
        ("http500", False, 0, 8, False),
    ],
)
def test_gke_gmp_prefix_discovery_fallback_on_error_and_skip_on_forbidden(
    tmp_path: Path,
    mode: str,
    discover: bool,
    want_get: int,
    want_post: int,
    want_forbidden: bool,
) -> None:
    got_get, got_post, skipped = _run_gmp_discovery_case(tmp_path, mode=mode, discover_metrics=discover)
    assert got_get == want_get
    assert got_post == want_post
    assert (("node-hardware", "Forbidden") in skipped) is want_forbidden
