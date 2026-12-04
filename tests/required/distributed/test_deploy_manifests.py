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
"""Tests for opt-in Kubernetes distributed manifests, Helm templates, and Dockerfiles."""

from __future__ import annotations

import shutil
import subprocess
from argparse import ArgumentParser
from pathlib import Path
from typing import Optional

import pytest
import yaml

from inference_perf.config import Config, DistributedRole, read_config
from inference_perf.utils import add_global_args, add_pydantic_args, unflatten_dict

REPO_ROOT = Path(__file__).resolve().parents[3]
CHART_DIR = REPO_ROOT / "deploy" / "inference-perf"
DISTRIBUTED_MANIFEST = REPO_ROOT / "deploy" / "manifests-distributed.yaml"

_HELM_SKIP = pytest.mark.skipif(shutil.which("helm") is None, reason="helm is not installed")


# Narrows a YAML object into a string-keyed mapping for strict mypy without using Any.
def _as_map(value: object, context: str = "value") -> dict[str, object]:
    assert isinstance(value, dict), f"Expected dict for {context}, got {type(value).__name__}"
    return {str(k): v for k, v in value.items()}


# Narrows a YAML object into a list for strict mypy without using Any.
def _as_list(value: object, context: str = "value") -> list[object]:
    assert isinstance(value, list), f"Expected list for {context}, got {type(value).__name__}"
    return list(value)


# Narrows a YAML list of strings (such as container args) into list[str].
def _as_str_list(value: object, context: str = "value") -> list[str]:
    return [str(item) for item in _as_list(value, context)]


# Runs `helm template` with the given release name and `--set` overrides.
def _helm_template(release: str, *overrides: str) -> subprocess.CompletedProcess[str]:
    cmd = ["helm", "template", release, str(CHART_DIR)]
    for override in overrides:
        cmd.extend(["--set", override])
    return subprocess.run(cmd, capture_output=True, text=True, timeout=60, check=False)


# Renders the chart and returns all non-empty YAML documents.
def _render_docs(*overrides: str, release: str = "t") -> list[dict[str, object]]:
    result = _helm_template(release, *overrides)
    assert result.returncode == 0, result.stderr
    return [_as_map(doc, "k8s document") for doc in yaml.safe_load_all(result.stdout) if doc is not None]


# Renders the chart expecting Helm to reject invalid values and returns stderr.
def _render_error(*overrides: str, release: str = "t") -> str:
    result = _helm_template(release, *overrides)
    assert result.returncode != 0, f"Expected helm template to fail, stdout:\n{result.stdout}"
    return result.stderr


# Finds a single rendered document matching kind and optional name suffix.
def _find_doc(docs: list[dict[str, object]], kind: str, name_suffix: Optional[str] = None) -> dict[str, object]:
    matches = []
    for doc in docs:
        if doc.get("kind") != kind:
            continue
        name = str(_as_map(doc.get("metadata"), "metadata").get("name", ""))
        if name_suffix is None or name.endswith(name_suffix):
            matches.append(doc)
    assert len(matches) == 1, f"Expected 1 {kind} (suffix={name_suffix}), found {len(matches)}"
    return matches[0]


# Returns the value immediately following a flag in a container args list.
def _arg_value(args: list[str], flag: str) -> str:
    idx = args.index(flag)
    return args[idx + 1]


# Parses rendered container CLI args against a config file using the real main_cli parser.
def _parse_cli_args(raw_args: list[str], config_path: Path, pod_name: str = "worker-pod-0") -> Config:
    rewritten: list[str] = []
    i = 0
    while i < len(raw_args):
        token = raw_args[i].replace("$(POD_NAME)", pod_name)
        if token == "--config_file":
            rewritten.extend(["--config_file", str(config_path)])
            i += 2
            continue
        rewritten.append(token)
        i += 1
    parser = ArgumentParser()
    base_args = add_global_args(parser)
    add_pydantic_args(parser, Config)
    parsed = parser.parse_args(rewritten)
    overrides = unflatten_dict({k: v for k, v in vars(parsed).items() if k not in base_args})
    return read_config(parsed.config_file, overrides)


# Input: Dockerfile and Dockerfile.e2e-test at repo root.
# Expects both Dockerfiles to install the optional `[distributed]` extra so the published image supports opt-in distributed roles.
def test_dockerfiles_include_distributed_extra() -> None:
    prod_df = (REPO_ROOT / "Dockerfile").read_text(encoding="utf-8")
    e2e_df = (REPO_ROOT / "Dockerfile.e2e-test").read_text(encoding="utf-8")
    assert "-G distributed" in prod_df
    assert "-G distributed" in e2e_df


# Input: deploy/manifests-distributed.yaml (plain Service, coordinator Job, worker IndexedJob).
# Expects matching Service selectors and ports, backoffLimit=0 on both Jobs, Indexed workers matching num_workers, and valid CLI args.
def test_plain_distributed_manifest_structure_and_cli_parsing(tmp_path: Path) -> None:
    docs = [
        _as_map(doc, "manifest doc") for doc in yaml.safe_load_all(DISTRIBUTED_MANIFEST.read_text(encoding="utf-8")) if doc
    ]
    assert len(docs) == 3

    svc = _find_doc(docs, "Service")
    coord_job = _find_doc(docs, "Job", "-coordinator")
    worker_job = _find_doc(docs, "Job", "-workers")

    svc_name = str(_as_map(svc["metadata"], "svc.metadata")["name"])
    svc_spec = _as_map(svc["spec"], "svc.spec")
    svc_selector = _as_map(svc_spec["selector"], "svc.selector")
    svc_port = _as_map(_as_list(svc_spec["ports"], "svc.ports")[0], "svc.port")
    assert svc_spec["type"] == "ClusterIP"
    assert svc_port["name"] == "grpc"
    assert svc_port["port"] == 50051
    assert svc_port["targetPort"] == "grpc"

    coord_spec = _as_map(coord_job["spec"], "coord.spec")
    assert coord_spec["backoffLimit"] == 0
    coord_tpl = _as_map(coord_spec["template"], "coord.template")
    coord_meta = _as_map(coord_tpl["metadata"], "coord.tpl.meta")
    coord_labels = _as_map(coord_meta["labels"], "coord.labels")
    assert {k: coord_labels.get(k) for k in svc_selector} == svc_selector
    coord_ann = _as_map(coord_meta["annotations"], "coord.annotations")
    assert coord_ann["prometheus.io/scrape"] == "true"
    assert coord_ann["prometheus.io/port"] == "9464"
    assert coord_ann["prometheus.io/path"] == "/metrics"
    coord_pod = _as_map(coord_tpl["spec"], "coord.pod")
    assert coord_pod["restartPolicy"] == "Never"
    coord_anti = _as_map(_as_map(coord_pod["affinity"], "coord.affinity")["podAntiAffinity"], "coord.anti")
    coord_anti_term = _as_map(
        _as_map(_as_list(coord_anti["preferredDuringSchedulingIgnoredDuringExecution"], "coord.pref")[0], "pref0")[
            "podAffinityTerm"
        ],
        "coord.term",
    )
    coord_anti_sel = _as_map(_as_map(coord_anti_term["labelSelector"], "coord.ls")["matchLabels"], "coord.ml")
    coord_container = _as_map(_as_list(coord_pod["containers"], "coord.containers")[0], "coord.container")
    coord_args = _as_str_list(coord_container["args"], "coord.args")
    assert _arg_value(coord_args, "--observability.metrics.port") == "9464"
    assert _arg_value(coord_args, "--distributed.role") == "coordinator"
    assert _arg_value(coord_args, "--distributed.coordinator_address") == "0.0.0.0:50051"
    num_workers = int(_arg_value(coord_args, "--distributed.num_workers"))
    assert num_workers >= 1
    coord_ports = {
        str(_as_map(p, "cp")["name"]): _as_map(p, "cp")["containerPort"] for p in _as_list(coord_container["ports"], "cp")
    }
    assert coord_ports == {"grpc": 50051, "metrics": 9464}
    readiness = _as_map(coord_container["readinessProbe"], "coord.readinessProbe")
    assert _as_map(readiness["tcpSocket"], "tcpSocket")["port"] == "grpc"

    worker_spec = _as_map(worker_job["spec"], "worker.spec")
    assert worker_spec["completionMode"] == "Indexed"
    assert worker_spec["completions"] == num_workers
    assert worker_spec["parallelism"] == num_workers
    assert worker_spec["backoffLimit"] == 0
    worker_tpl = _as_map(worker_spec["template"], "worker.tpl")
    worker_meta = _as_map(worker_tpl["metadata"], "worker.tpl.meta")
    worker_labels = _as_map(worker_meta["labels"], "worker.labels")
    worker_ann = _as_map(worker_meta["annotations"], "worker.annotations")
    assert worker_ann["prometheus.io/scrape"] == "true"
    assert worker_ann["prometheus.io/port"] == "9464"
    assert worker_ann["prometheus.io/path"] == "/metrics"
    worker_pod = _as_map(worker_tpl["spec"], "worker.pod")
    assert worker_pod["restartPolicy"] == "Never"
    spread_list = _as_list(worker_pod["topologySpreadConstraints"], "worker.spread")
    assert len(spread_list) == 1
    spread0 = _as_map(spread_list[0], "worker.spread[0]")
    assert spread0["maxSkew"] == 1
    assert spread0["topologyKey"] == "kubernetes.io/hostname"
    assert spread0["whenUnsatisfiable"] == "ScheduleAnyway"
    spread_sel = _as_map(_as_map(spread0["labelSelector"], "spread.ls")["matchLabels"], "spread.ml")
    # Both coordinator anti-affinity and worker topology spread selectors must match rendered worker pod labels.
    assert {k: worker_labels.get(k) for k in coord_anti_sel} == coord_anti_sel
    assert {k: coord_labels.get(k) for k in coord_anti_sel} != coord_anti_sel
    assert {k: worker_labels.get(k) for k in spread_sel} == spread_sel
    assert {k: coord_labels.get(k) for k in spread_sel} != spread_sel
    worker_container = _as_map(_as_list(worker_pod["containers"], "worker.containers")[0], "worker.container")
    worker_args = _as_str_list(worker_container["args"], "worker.args")
    assert _arg_value(worker_args, "--observability.metrics.port") == "9464"
    assert _arg_value(worker_args, "--distributed.role") == "worker"
    assert _arg_value(worker_args, "--distributed.coordinator_address") == f"{svc_name}:50051"
    assert _arg_value(worker_args, "--distributed.worker_id") == "$(POD_NAME)"
    worker_ports = {
        str(_as_map(p, "wp")["name"]): _as_map(p, "wp")["containerPort"] for p in _as_list(worker_container["ports"], "wp")
    }
    assert worker_ports == {"metrics": 9464}

    # Parse both container arg lists with the real CLI parser against the repo default config.yml.
    cfg_path = tmp_path / "config.yml"
    cfg_path.write_text((REPO_ROOT / "config.yml").read_text(encoding="utf-8"), encoding="utf-8")
    coord_cfg = _parse_cli_args(coord_args, cfg_path)
    worker_cfg = _parse_cli_args(worker_args, cfg_path, pod_name="inference-perf-workers-0-abcd")
    assert coord_cfg.distributed is not None
    assert coord_cfg.distributed.role == DistributedRole.COORDINATOR
    assert coord_cfg.distributed.num_workers == num_workers
    assert worker_cfg.distributed is not None
    assert worker_cfg.distributed.role == DistributedRole.WORKER
    assert worker_cfg.distributed.coordinator_address == f"{svc_name}:50051"
    assert worker_cfg.distributed.worker_id == "inference-perf-workers-0-abcd"


# Input: default chart values (distributed.enabled=false) and `--set distributed=null`.
# Expects standalone rendering only (ConfigMap + single -job Job, zero Service or distributed Jobs).
@_HELM_SKIP
def test_helm_default_and_null_distributed_render_standalone_only() -> None:
    for overrides in ((), ("distributed=null",)):
        docs = _render_docs(*overrides)
        kinds = [str(d["kind"]) for d in docs]
        assert kinds.count("ConfigMap") == 1
        assert kinds.count("Job") == 1
        assert "Service" not in kinds
        job = _find_doc(docs, "Job")
        assert str(_as_map(job["metadata"], "job.meta")["name"]).endswith("-job")


# Input: distributed.enabled=true with 4 workers, custom port 50060, and both monitors enabled in values.
# Expects Service + coordinator Job + Indexed worker Job + PodMonitor + PodMonitoring selecting both pods, metrics ports declared, annotations suppressed while monitors are enabled, and topologySpreadConstraints on workers.
@_HELM_SKIP
def test_helm_distributed_renders_coordinator_service_and_indexed_workers(tmp_path: Path) -> None:
    docs = _render_docs(
        "distributed.enabled=true",
        "distributed.numWorkers=4",
        "distributed.port=50060",
        "metrics.podMonitor.enabled=true",
        "metrics.podMonitoring.enabled=true",
    )
    kinds = [str(d["kind"]) for d in docs]
    assert kinds.count("ConfigMap") == 1
    assert kinds.count("Service") == 1
    assert kinds.count("Job") == 2
    assert kinds.count("PodMonitor") == 1
    assert kinds.count("PodMonitoring") == 1

    cm = _find_doc(docs, "ConfigMap")
    svc = _find_doc(docs, "Service")
    coord_job = _find_doc(docs, "Job", "-coordinator")
    worker_job = _find_doc(docs, "Job", "-workers")
    pod_monitor = _find_doc(docs, "PodMonitor")
    pod_monitoring = _find_doc(docs, "PodMonitoring")

    svc_name = str(_as_map(svc["metadata"], "svc.meta")["name"])
    svc_spec = _as_map(svc["spec"], "svc.spec")
    svc_selector = _as_map(svc_spec["selector"], "svc.selector")
    svc_port = _as_map(_as_list(svc_spec["ports"], "svc.ports")[0], "svc.port")
    assert svc_port["port"] == 50060
    assert svc_port["targetPort"] == "grpc"

    coord_spec = _as_map(coord_job["spec"], "coord.spec")
    assert coord_spec["backoffLimit"] == 0
    coord_tpl = _as_map(coord_spec["template"], "coord.tpl")
    coord_tpl_meta = _as_map(coord_tpl["metadata"], "coord.tpl.meta")
    assert coord_tpl_meta.get("annotations") is None
    coord_labels = _as_map(coord_tpl_meta["labels"], "coord.labels")
    assert {k: coord_labels.get(k) for k in svc_selector} == svc_selector
    coord_pod = _as_map(coord_tpl["spec"], "coord.pod")
    coord_anti = _as_map(_as_map(coord_pod["affinity"], "coord.affinity")["podAntiAffinity"], "coord.anti")
    coord_anti_term = _as_map(
        _as_map(_as_list(coord_anti["preferredDuringSchedulingIgnoredDuringExecution"], "coord.pref")[0], "pref0")[
            "podAffinityTerm"
        ],
        "coord.term",
    )
    coord_anti_sel = _as_map(_as_map(coord_anti_term["labelSelector"], "coord.ls")["matchLabels"], "coord.ml")
    coord_container = _as_map(_as_list(coord_pod["containers"], "c")[0], "c0")
    coord_args = _as_str_list(coord_container["args"], "coord.args")
    assert _arg_value(coord_args, "--distributed.role") == "coordinator"
    assert _arg_value(coord_args, "--distributed.coordinator_address") == "0.0.0.0:50060"
    assert _arg_value(coord_args, "--distributed.num_workers") == "4"
    coord_ports = {
        str(_as_map(p, "cp")["name"]): _as_map(p, "cp")["containerPort"]
        for p in _as_list(coord_container["ports"], "coord.ports")
    }
    assert coord_ports == {"grpc": 50060, "metrics": 9464}

    worker_spec = _as_map(worker_job["spec"], "worker.spec")
    assert worker_spec["completionMode"] == "Indexed"
    assert worker_spec["completions"] == 4
    assert worker_spec["parallelism"] == 4
    assert worker_spec["backoffLimit"] == 0
    worker_tpl = _as_map(worker_spec["template"], "worker.tpl")
    worker_tpl_meta = _as_map(worker_tpl["metadata"], "worker.tpl.meta")
    assert worker_tpl_meta.get("annotations") is None
    worker_labels = _as_map(worker_tpl_meta["labels"], "worker.labels")
    worker_pod = _as_map(worker_tpl["spec"], "worker.pod")
    spread_list = _as_list(worker_pod["topologySpreadConstraints"], "worker.spread")
    assert len(spread_list) == 1
    spread0 = _as_map(spread_list[0], "worker.spread[0]")
    assert spread0["maxSkew"] == 1
    assert spread0["whenUnsatisfiable"] == "ScheduleAnyway"
    spread_sel = _as_map(_as_map(spread0["labelSelector"], "spread.ls")["matchLabels"], "spread.ml")
    # Default scheduling selectors must match the rendered worker pods and not accidentally match the coordinator.
    assert {k: worker_labels.get(k) for k in coord_anti_sel} == coord_anti_sel
    assert {k: coord_labels.get(k) for k in coord_anti_sel} != coord_anti_sel
    assert {k: worker_labels.get(k) for k in spread_sel} == spread_sel
    assert {k: coord_labels.get(k) for k in spread_sel} != spread_sel
    worker_container = _as_map(_as_list(worker_pod["containers"], "wc")[0], "wc0")
    worker_ports = {
        str(_as_map(p, "wp")["name"]): _as_map(p, "wp")["containerPort"] for p in _as_list(worker_container["ports"], "wp")
    }
    assert worker_ports == {"metrics": 9464}
    worker_args = _as_str_list(worker_container["args"], "worker.args")
    assert _arg_value(worker_args, "--distributed.role") == "worker"
    assert _arg_value(worker_args, "--distributed.coordinator_address") == f"{svc_name}:50060"
    assert _arg_value(worker_args, "--distributed.worker_id") == "$(POD_NAME)"

    # Both monitors select both coordinator and worker pods by release selectorLabels.
    for monitor in (pod_monitor, pod_monitoring):
        sel = _as_map(_as_map(_as_map(monitor["spec"], "ms")["selector"], "msel")["matchLabels"], "ml")
        assert {k: coord_labels.get(k) for k in sel} == sel
        assert {k: worker_labels.get(k) for k in sel} == sel

    # Verify rendered ConfigMap YAML + rendered coordinator/worker CLI args parse cleanly through main_cli.
    cfg_path = tmp_path / "rendered-config.yml"
    cfg_path.write_text(str(_as_map(cm["data"], "cm.data")["config.yml"]), encoding="utf-8")
    coord_cfg = _parse_cli_args(coord_args, cfg_path)
    worker_cfg = _parse_cli_args(worker_args, cfg_path, pod_name="t-inference-perf-workers-2-xyz")
    assert coord_cfg.distributed is not None
    assert coord_cfg.distributed.role == DistributedRole.COORDINATOR
    assert coord_cfg.distributed.coordinator_address == "0.0.0.0:50060"
    assert coord_cfg.distributed.num_workers == 4
    assert worker_cfg.distributed is not None
    assert worker_cfg.distributed.role == DistributedRole.WORKER
    assert worker_cfg.distributed.coordinator_address == f"{svc_name}:50060"
    assert worker_cfg.distributed.worker_id == "t-inference-perf-workers-2-xyz"


# Input: distributed.enabled=true with PVC, timing overrides, GCS+S3 initContainers, per-role resources, and spreadAcrossNodes=false.
# Expects all optional flags/mounts/initContainers wired consistently and worker anti-affinity omitted.
@_HELM_SKIP
def test_helm_distributed_optional_knobs_pvc_and_expression_load(tmp_path: Path) -> None:
    docs = _render_docs(
        "distributed.enabled=true",
        "distributed.numWorkers=3",
        "distributed.startupTimeoutSec=180",
        "distributed.maxClockSkewMs=25",
        "distributed.heartbeatIntervalSec=1.5",
        "distributed.leaseTtlSec=8",
        "distributed.sharedArtifactPvc=shared-bench-pvc",
        "distributed.sharedArtifactMountPath=/mnt/bench",
        "distributed.worker.spreadAcrossNodes=false",
        "distributed.coordinator.resources.requests.cpu=2",
        "distributed.worker.resources.requests.cpu=4",
        "gcsPath=my-bucket/data.json",
        "s3Path=my-s3-bucket/data.json",
        "config.load.type=null",
        "config.load.stages[0].rate=10 + 5*sin(t)",
        "config.load.stages[0].duration=10",
    )
    cm = _find_doc(docs, "ConfigMap")
    coord_job = _find_doc(docs, "Job", "-coordinator")
    worker_job = _find_doc(docs, "Job", "-workers")

    coord_pod = _as_map(_as_map(_as_map(coord_job["spec"], "cs")["template"], "ct")["spec"], "cp")
    worker_pod = _as_map(_as_map(_as_map(worker_job["spec"], "ws")["template"], "wt")["spec"], "wp")

    # Both GCS and S3 initContainers live in a single valid list on both roles.
    assert len(_as_list(coord_pod["initContainers"], "coord.init")) == 2
    assert len(_as_list(worker_pod["initContainers"], "worker.init")) == 2
    assert "affinity" not in worker_pod
    assert "topologySpreadConstraints" not in worker_pod

    coord_c = _as_map(_as_list(coord_pod["containers"], "cc")[0], "cc0")
    worker_c = _as_map(_as_list(worker_pod["containers"], "wc")[0], "wc0")
    coord_args = _as_str_list(coord_c["args"], "ca")
    worker_args = _as_str_list(worker_c["args"], "wa")

    assert _arg_value(coord_args, "--distributed.startup_timeout_sec") == "180"
    assert _arg_value(coord_args, "--distributed.max_clock_skew_ms") == "25"
    assert _arg_value(coord_args, "--distributed.heartbeat_interval_sec") == "1.5"
    assert _arg_value(coord_args, "--distributed.lease_ttl_sec") == "8"
    assert _arg_value(coord_args, "--distributed.shared_artifact_dir") == "/mnt/bench"
    assert _arg_value(worker_args, "--distributed.startup_timeout_sec") == "180"
    assert _arg_value(worker_args, "--distributed.shared_artifact_dir") == "/mnt/bench"

    assert _as_map(_as_map(coord_c["resources"], "cr")["requests"], "crq")["cpu"] == 2
    assert _as_map(_as_map(worker_c["resources"], "wr")["requests"], "wrq")["cpu"] == 4

    # Both pods mount the shared PVC.
    for pod in (coord_pod, worker_pod):
        vols = {_as_map(v, "v")["name"]: _as_map(v, "v") for v in _as_list(pod["volumes"], "vols")}
        assert _as_map(vols["shared-artifacts"]["persistentVolumeClaim"], "pvc")["claimName"] == "shared-bench-pvc"

    # Expression stage with omitted load.type parses cleanly via main_cli.
    cfg_path = tmp_path / "expr-config.yml"
    cfg_path.write_text(str(_as_map(cm["data"], "cm.data")["config.yml"]), encoding="utf-8")
    coord_cfg = _parse_cli_args(coord_args, cfg_path)
    assert coord_cfg.distributed is not None
    assert coord_cfg.distributed.max_clock_skew_ms == 25.0
    assert coord_cfg.distributed.shared_artifact_dir == "/mnt/bench"


# Input: max-length Helm release name (53 chars) with distributed.enabled=true.
# Expects all resource names <= 63 chars and worker coordinator_address matching the truncated Service name.
@_HELM_SKIP
def test_helm_distributed_long_release_name_stays_within_dns_limit() -> None:
    long_release = "a" * 53
    docs = _render_docs("distributed.enabled=true", release=long_release)
    svc = _find_doc(docs, "Service")
    coord_job = _find_doc(docs, "Job", "-coordinator")
    worker_job = _find_doc(docs, "Job", "-workers")

    svc_name = str(_as_map(svc["metadata"], "svc.meta")["name"])
    coord_name = str(_as_map(coord_job["metadata"], "coord.meta")["name"])
    worker_name = str(_as_map(worker_job["metadata"], "worker.meta")["name"])
    assert len(svc_name) <= 63
    assert len(coord_name) <= 63
    assert len(worker_name) <= 63
    assert svc_name == coord_name

    worker_c = _as_map(
        _as_list(_as_map(_as_map(_as_map(worker_job["spec"], "ws")["template"], "wt")["spec"], "wp")["containers"], "wc")[0],
        "wc0",
    )
    worker_args = _as_str_list(worker_c["args"], "wa")
    assert _arg_value(worker_args, "--distributed.coordinator_address") == f"{svc_name}:50051"


# Input: distributed.enabled=true with custom metrics port 9500 (annotations enabled) and then config.observability.metrics=null (monitors enabled).
# Expects both coordinator and worker pods to carry prometheus.io/port=9500 + metrics container port in the first render, and neither metrics port, annotations, nor monitors when metrics is nulled.
@_HELM_SKIP
def test_helm_distributed_metrics_annotations_and_null_gate() -> None:
    docs = _render_docs("distributed.enabled=true", "config.observability.metrics.port=9500")
    kinds = [str(d["kind"]) for d in docs]
    assert "PodMonitor" not in kinds
    assert "PodMonitoring" not in kinds
    for suffix in ("-coordinator", "-workers"):
        job = _find_doc(docs, "Job", suffix)
        tpl = _as_map(_as_map(job["spec"], "spec")["template"], "tpl")
        ann = _as_map(_as_map(tpl["metadata"], "meta")["annotations"], "ann")
        assert ann["prometheus.io/scrape"] == "true"
        assert ann["prometheus.io/port"] == "9500"
        assert ann["prometheus.io/path"] == "/metrics"
        container = _as_map(_as_list(_as_map(tpl["spec"], "ps")["containers"], "cs")[0], "c0")
        ports = {str(_as_map(p, "p")["name"]): _as_map(p, "p")["containerPort"] for p in _as_list(container["ports"], "ports")}
        assert ports["metrics"] == 9500

    off_docs = _render_docs(
        "distributed.enabled=true",
        "config.observability.metrics=null",
        "metrics.podMonitor.enabled=true",
        "metrics.podMonitoring.enabled=true",
    )
    off_kinds = [str(d["kind"]) for d in off_docs]
    assert "PodMonitor" not in off_kinds
    assert "PodMonitoring" not in off_kinds
    for suffix in ("-coordinator", "-workers"):
        job = _find_doc(off_docs, "Job", suffix)
        tpl = _as_map(_as_map(job["spec"], "spec")["template"], "tpl")
        assert _as_map(tpl["metadata"], "meta").get("annotations") is None
        container = _as_map(_as_list(_as_map(tpl["spec"], "ps")["containers"], "cs")[0], "c0")
        port_names = [str(_as_map(p, "p")["name"]) for p in _as_list(container.get("ports") or [], "ports")]
        assert "metrics" not in port_names


# Input: Helm scheduling overrides across two renders:
#   1) coordinator inherits job.nodeSelector while worker overrides it, worker custom affinity coexists with default spreadAcrossNodes, and per-role tolerations;
#   2) worker inherits job.nodeSelector while coordinator overrides it, custom coordinator.affinity replaces default anti-affinity, and custom worker.topologySpreadConstraints overrides default hostname spread.
# Expects rendered coordinator and worker pod specs to preserve each inheritance and override rule cleanly.
@_HELM_SKIP
def test_helm_distributed_scheduling_overrides_and_inheritance() -> None:
    docs_a = _render_docs(
        "distributed.enabled=true",
        "job.nodeSelector.pool=default-cpu",
        "distributed.worker.nodeSelector.pool=worker-cpu",
        "distributed.worker.affinity.nodeAffinity.requiredDuringSchedulingIgnoredDuringExecution.nodeSelectorTerms[0].matchExpressions[0].key=arch",
        "distributed.worker.affinity.nodeAffinity.requiredDuringSchedulingIgnoredDuringExecution.nodeSelectorTerms[0].matchExpressions[0].operator=In",
        "distributed.worker.affinity.nodeAffinity.requiredDuringSchedulingIgnoredDuringExecution.nodeSelectorTerms[0].matchExpressions[0].values[0]=amd64",
        "distributed.coordinator.tolerations[0].key=loadgen",
        "distributed.coordinator.tolerations[0].operator=Equal",
        "distributed.coordinator.tolerations[0].value=coord",
        "distributed.coordinator.tolerations[0].effect=NoSchedule",
        "distributed.worker.tolerations[0].key=loadgen",
        "distributed.worker.tolerations[0].operator=Equal",
        "distributed.worker.tolerations[0].value=worker",
        "distributed.worker.tolerations[0].effect=NoSchedule",
    )
    coord_a = _as_map(_as_map(_as_map(_find_doc(docs_a, "Job", "-coordinator")["spec"], "cs")["template"], "ct")["spec"], "cp")
    worker_a = _as_map(_as_map(_as_map(_find_doc(docs_a, "Job", "-workers")["spec"], "ws")["template"], "wt")["spec"], "wp")

    assert _as_map(coord_a["nodeSelector"], "coord.ns") == {"pool": "default-cpu"}
    assert _as_map(worker_a["nodeSelector"], "worker.ns") == {"pool": "worker-cpu"}
    # Custom worker affinity coexists with default hostname topologySpreadConstraints when spreadAcrossNodes=true.
    assert "nodeAffinity" in _as_map(worker_a["affinity"], "worker.aff")
    spread_a = _as_list(worker_a["topologySpreadConstraints"], "worker.spread")
    assert len(spread_a) == 1
    assert _as_map(spread_a[0], "spread[0]")["topologyKey"] == "kubernetes.io/hostname"
    assert _as_map(_as_list(coord_a["tolerations"], "coord.tol")[0], "ct0")["value"] == "coord"
    assert _as_map(_as_list(worker_a["tolerations"], "worker.tol")[0], "wt0")["value"] == "worker"

    docs_b = _render_docs(
        "distributed.enabled=true",
        "job.nodeSelector.pool=default-cpu",
        "distributed.coordinator.nodeSelector.pool=coord-cpu",
        "distributed.coordinator.affinity.nodeAffinity.requiredDuringSchedulingIgnoredDuringExecution.nodeSelectorTerms[0].matchExpressions[0].key=role",
        "distributed.coordinator.affinity.nodeAffinity.requiredDuringSchedulingIgnoredDuringExecution.nodeSelectorTerms[0].matchExpressions[0].operator=In",
        "distributed.coordinator.affinity.nodeAffinity.requiredDuringSchedulingIgnoredDuringExecution.nodeSelectorTerms[0].matchExpressions[0].values[0]=coord",
        "distributed.worker.topologySpreadConstraints[0].maxSkew=2",
        "distributed.worker.topologySpreadConstraints[0].topologyKey=topology.kubernetes.io/zone",
        "distributed.worker.topologySpreadConstraints[0].whenUnsatisfiable=DoNotSchedule",
        "distributed.worker.topologySpreadConstraints[0].labelSelector.matchLabels.app=custom-worker",
    )
    coord_b = _as_map(_as_map(_as_map(_find_doc(docs_b, "Job", "-coordinator")["spec"], "cs")["template"], "ct")["spec"], "cp")
    worker_b = _as_map(_as_map(_as_map(_find_doc(docs_b, "Job", "-workers")["spec"], "ws")["template"], "wt")["spec"], "wp")

    assert _as_map(coord_b["nodeSelector"], "coord_b.ns") == {"pool": "coord-cpu"}
    assert _as_map(worker_b["nodeSelector"], "worker_b.ns") == {"pool": "default-cpu"}
    coord_b_aff = _as_map(coord_b["affinity"], "coord_b.aff")
    assert "nodeAffinity" in coord_b_aff
    assert "podAntiAffinity" not in coord_b_aff
    spread_b = _as_list(worker_b["topologySpreadConstraints"], "worker_b.spread")
    assert len(spread_b) == 1
    spread_b0 = _as_map(spread_b[0], "spread_b[0]")
    assert spread_b0["maxSkew"] == 2
    assert spread_b0["topologyKey"] == "topology.kubernetes.io/zone"
    assert spread_b0["whenUnsatisfiable"] == "DoNotSchedule"


# Input: invalid distributed Helm overrides (numWorkers, port, unsupported v0 load modes, bad lease timing).
# Expects `helm template` to fail fast with an error naming the rejected field or value.
@_HELM_SKIP
@pytest.mark.parametrize(
    ("overrides", "expected_substr"),
    [
        (("distributed.enabled=true", "distributed.numWorkers=0"), "distributed.numWorkers must be >= 1"),
        (("distributed.enabled=true", "distributed.numWorkers=abc"), "distributed.numWorkers must be a positive integer"),
        (("distributed.enabled=true", "distributed.port=0"), "distributed.port must be between 1 and 65535"),
        (("distributed.enabled=true", "distributed.port=70000"), "distributed.port must be between 1 and 65535"),
        (("distributed.enabled=true", "distributed.port=grpc"), "distributed.port must be a port number"),
        (("distributed.enabled=true", "config.load.type=concurrent"), "does not support config.load.type"),
        (("distributed.enabled=true", "config.load.type=batch"), "does not support config.load.type"),
        (("distributed.enabled=true", "config.load.type=trace_replay"), "does not support config.load.type"),
        (("distributed.enabled=true", "config.load.sweep.type=linear"), "does not support config.load.sweep"),
        (
            ("distributed.enabled=true", "distributed.heartbeatIntervalSec=5", "distributed.leaseTtlSec=5"),
            "distributed.leaseTtlSec",
        ),
        (("distributed.enabled=true", "distributed.leaseTtlSec=abc"), "distributed.leaseTtlSec must be a positive number"),
    ],
)
def test_helm_distributed_validation_rejects_invalid_values(overrides: tuple[str, ...], expected_substr: str) -> None:
    stderr = _render_error(*overrides)
    assert expected_substr in stderr
