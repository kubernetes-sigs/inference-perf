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

"""Tier 1 hermetic E2E discovery pinning tests against a real `kind` Kubernetes cluster
and local Docker Engine.

Opt-in so regular unit `pytest -q` stays fast (~20s):
    STACK_RECORD_RUN_E2E=1 pytest -v -s tests/e2e/test_tier1_kind_and_docker_e2e.py

Set STACK_RECORD_KEEP_KIND=1 to preserve the ephemeral `kind` cluster after the run for debugging.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Iterator

import pytest
import yaml

from stack_record import (
    ApiServerReader,
    KubectlReader,
    PolicyScrubber,
    PublicationPolicy,
    capture_docker_once,
    capture_once,
    cli,
    evaluate_publication,
)
from stack_record.scrub import is_withheld_token

E2E_DIR = Path(__file__).parent
CRDS_PATH = E2E_DIR / "crds.yaml"
WORKLOADS_PATH = E2E_DIR / "workloads.yaml"
RL_POLICY_PATH = E2E_DIR.parents[1] / "stack_record" / "policies" / "rl_publication_policy.yaml"
CLUSTER_NAME = "stack-record-e2e"
KIND_IMAGE = os.environ.get("STACK_RECORD_KIND_IMAGE", "kindest/node:v1.29.2")
WORKLOAD_IMAGE = os.environ.get("STACK_RECORD_E2E_IMAGE", "alpine:latest")

pytestmark = [
    pytest.mark.e2e,
    pytest.mark.skipif(
        os.environ.get("STACK_RECORD_RUN_E2E") != "1",
        reason="Tier 1 live kind + Docker e2e tests require STACK_RECORD_RUN_E2E=1",
    ),
]


def _run(
    cmd: list[str], *, env: dict[str, str] | None = None, check: bool = True, timeout: int = 180
) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=timeout, check=False)
    if check and proc.returncode != 0:
        raise RuntimeError(
            f"Command failed ({proc.returncode}): {' '.join(cmd)}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return proc


def _objects_of(rec: Any, kind: str) -> list[dict[str, Any]]:
    return [o for o in rec.objects_at(0) if o.get("kind") == kind]


def _build_sa_kubeconfig(admin_kubeconfig: Path, token: str, out_path: Path) -> None:
    raw = yaml.safe_load(admin_kubeconfig.read_text(encoding="utf-8"))
    cluster = raw["clusters"][0]
    sa_cfg = {
        "apiVersion": "v1",
        "kind": "Config",
        "clusters": [cluster],
        "users": [{"name": "stack-record-reader", "user": {"token": token}}],
        "contexts": [
            {
                "name": "stack-record-e2e-sa",
                "context": {"cluster": cluster["name"], "user": "stack-record-reader"},
            }
        ],
        "current-context": "stack-record-e2e-sa",
    }
    out_path.write_text(yaml.safe_dump(sa_cfg), encoding="utf-8")


@pytest.fixture(scope="module")
def kind_env() -> Iterator[dict[str, Any]]:
    """Create an ephemeral kind cluster with real CRDs, fake GPU capacity, 3 topologies,
    and a least-privilege ServiceAccount kubeconfig (NO Secret, NO NetworkPolicy access).
    """
    for tool in ("kind", "kubectl", "docker"):
        if shutil.which(tool) is None:
            pytest.skip(f"{tool} not found on PATH")

    tmpdir = Path(tempfile.mkdtemp(prefix="sr-tier1-e2e-"))
    admin_kc = tmpdir / "admin.kubeconfig"
    sa_kc = tmpdir / "sa.kubeconfig"

    existing = _run(["kind", "get", "clusters"]).stdout.splitlines()
    if CLUSTER_NAME in existing:
        _run(["kind", "delete", "cluster", "--name", CLUSTER_NAME])

    try:
        _run(
            [
                "kind",
                "create",
                "cluster",
                "--name",
                CLUSTER_NAME,
                "--image",
                KIND_IMAGE,
                "--kubeconfig",
                str(admin_kc),
                "--wait",
                "90s",
            ],
            timeout=240,
        )
        admin_env = {**os.environ, "KUBECONFIG": str(admin_kc)}

        # Load cached alpine image so Pods start offline with zero network pull latency.
        _run(["kind", "load", "docker-image", WORKLOAD_IMAGE, "--name", CLUSTER_NAME], timeout=120)

        # Label Node with public H100 accelerator and patch fake nvidia.com/gpu capacity so GPU Pods schedule.
        node_name = _run(["kubectl", "get", "nodes", "-o", "jsonpath={.items[0].metadata.name}"], env=admin_env).stdout.strip()
        _run(
            [
                "kubectl",
                "label",
                "node",
                node_name,
                "cloud.google.com/gke-accelerator=nvidia-h100-80gb",
                "--overwrite",
            ],
            env=admin_env,
        )
        _run(
            [
                "kubectl",
                "patch",
                "node",
                node_name,
                "--subresource=status",
                "--type=merge",
                "-p",
                json.dumps(
                    {
                        "status": {
                            "capacity": {"nvidia.com/gpu": "16"},
                            "allocatable": {"nvidia.com/gpu": "16"},
                        }
                    }
                ),
            ],
            env=admin_env,
        )

        # Install CRDs and wait for Established.
        _run(["kubectl", "apply", "-f", str(CRDS_PATH)], env=admin_env)
        _run(
            [
                "kubectl",
                "wait",
                "--for=condition=Established",
                "--timeout=60s",
                "crd/gateways.gateway.networking.k8s.io",
                "crd/gatewayclasses.gateway.networking.k8s.io",
                "crd/httproutes.gateway.networking.k8s.io",
                "crd/inferencepools.inference.networking.k8s.io",
                "crd/jobsets.jobset.x-k8s.io",
                "crd/rayjobs.ray.io",
                "crd/sandboxwarmpools.extensions.agents.x-k8s.io",
                "crd/sandboxtemplates.extensions.agents.x-k8s.io",
                "crd/dynamographdeployments.nvidia.com",
            ],
            env=admin_env,
        )

        # Apply all 3 workload topologies + least-privilege RBAC.
        _run(["kubectl", "apply", "-f", str(WORKLOADS_PATH)], env=admin_env)

        # Wait for Deployments across all 3 namespaces to become Available.
        for ns, dep in (
            ("llmd-pd-e2e", "qwen3-epp"),
            ("llmd-pd-e2e", "qwen3-decode"),
            ("llmd-pd-e2e", "qwen3-prefill"),
            ("llmd-pd-e2e", "noisy-neighbor"),
            ("rl-grpo-e2e", "rl-vllm-rollout"),
            ("dynamo-e2e", "dynamo-worker"),
        ):
            _run(
                [
                    "kubectl",
                    "wait",
                    "-n",
                    ns,
                    f"deployment/{dep}",
                    "--for=condition=Available",
                    "--timeout=90s",
                ],
                env=admin_env,
            )

        # Mint short-lived least-privilege ServiceAccount token and kubeconfig.
        token = _run(
            ["kubectl", "create", "token", "stack-record-reader", "-n", "llmd-pd-e2e", "--duration=20m"],
            env=admin_env,
        ).stdout.strip()
        _build_sa_kubeconfig(admin_kc, token, sa_kc)

        # Confirm RBAC actually denies secrets and networkpolicies (real 403 test!).
        sec_probe = _run(
            ["kubectl", "get", "secrets", "-n", "llmd-pd-e2e"], env={**os.environ, "KUBECONFIG": str(sa_kc)}, check=False
        )
        assert sec_probe.returncode != 0 and "Forbidden" in sec_probe.stderr, sec_probe.stderr
        np_probe = _run(
            ["kubectl", "get", "networkpolicies", "-n", "llmd-pd-e2e"],
            env={**os.environ, "KUBECONFIG": str(sa_kc)},
            check=False,
        )
        assert np_probe.returncode != 0 and "Forbidden" in np_probe.stderr, np_probe.stderr

        yield {
            "admin_kubeconfig": admin_kc,
            "sa_kubeconfig": sa_kc,
            "node_name": node_name,
            "tmpdir": tmpdir,
        }
    finally:
        if os.environ.get("STACK_RECORD_KEEP_KIND") != "1":
            _run(["kind", "delete", "cluster", "--name", CLUSTER_NAME], check=False)
            shutil.rmtree(tmpdir, ignore_errors=True)


@pytest.mark.parametrize("reader_kind", ["apiserver", "kubectl"])
def test_tier1_kind_llmd_pd_discovery_rbac_and_zero_leaks(
    kind_env: dict[str, Any], monkeypatch: pytest.MonkeyPatch, reader_kind: str
) -> None:
    """Pins target-rooted llm-d P/D + EPP discovery, real least-privilege RBAC 403 logging,
    unrelated neighbor exclusion, shell $VAR env retention, and zero canary leaks on real kind.
    """
    monkeypatch.setenv("KUBECONFIG", str(kind_env["sa_kubeconfig"]))
    reader = ApiServerReader() if reader_kind == "apiserver" else KubectlReader()

    rec = capture_once(
        namespaces=["llmd-pd-e2e"],
        target_ref="InferencePool/llmd-pd-e2e/qwen3-pool",
        reader=reader,
        scrub=True,
    )

    # 1. Structural + privacy validation must be 100% clean.
    assert rec.validate() == [], rec.validate()

    # 2. Record all publication issues for inspection (checked explicitly after verifying graph + zero leaks).
    pub_issues = evaluate_publication(rec)
    non_read_pub_issues = [i for i in pub_issues if i.rule != "publication-read-failed"]
    assert non_read_pub_issues == [], f"Unexpected non-read publication issues ({reader_kind}): {non_read_pub_issues}"
    read_failed_msgs = [i.message for i in pub_issues if i.rule == "publication-read-failed"]
    print(f"\n[{reader_kind}] publication-read-failed ({len(read_failed_msgs)}): {read_failed_msgs}")

    # 3. Verify real 403 Forbidden reads were faithfully logged and zero Secret objects were read.
    reads = rec.kubernetes.observations[0].reads
    forbidden_resources = {
        r.resourceAttributes.get("resource")
        for r in reads
        if r.resourceAttributes and (r.status or {}).get("reason") == "Forbidden"
    }
    assert "namespaces" in forbidden_resources, f"expected 403 on kube-system namespace; got {forbidden_resources}"
    if reader_kind == "apiserver":
        assert "networkpolicies" in forbidden_resources, f"expected 403 on networkpolicies; got {forbidden_resources}"
    assert "secrets" not in {r.resourceAttributes.get("resource") for r in reads if r.resourceAttributes}, (
        "reader must never attempt to read Secrets"
    )
    assert _objects_of(rec, "Secret") == []

    # 4. Target-rooted graph captured Gateway, HTTPRoute, InferencePool, EPP, Decode, Prefill, ConfigMaps, Node
    #    and EXCLUDED the unrelated noisy-neighbor Deployment/Pod and unreferenced ConfigMap!
    kinds = {o["kind"] for o in rec.objects_at(0)}
    assert {"Gateway", "HTTPRoute", "InferencePool", "Service", "Deployment", "Pod", "ConfigMap", "Node"} <= kinds
    pods = _objects_of(rec, "Pod")
    assert len(pods) == 3, (
        f"expected exactly 3 Pods (epp, decode, prefill), got {len(pods)}: {[p['metadata']['labels'] for p in pods]}"
    )

    decode = next(p for p in pods if (p["metadata"].get("labels") or {}).get("llm-d.ai/role") == "decode")
    prefill = next(p for p in pods if (p["metadata"].get("labels") or {}).get("llm-d.ai/role") == "prefill")
    epp = next(p for p in pods if (p["metadata"].get("labels") or {}).get("llm-d.ai/component") == "epp")

    # Distinct args, shell-referenced $VAR env vars, and resolved containerd imageIDs survive.
    decode_env = {e["name"]: e["value"] for e in decode["spec"]["containers"][0]["env"] if "value" in e}
    assert decode_env["MODEL"] == "Qwen/Qwen3-32B"
    assert decode_env["TP"] == "8"
    assert decode_env["MAX_MODEL_LEN"] == "32768"
    assert decode_env["GPU_MEM_UTIL"] == "0.92"
    assert decode_env["VLLM_USE_V1"] == "1"
    assert decode_env["TORCH_COMPILE_DISABLE"] == "0"
    assert decode_env["FLASHINFER_WORKSPACE_SIZE"] == "4294967296"
    for blocked in ("TPU_NAME", "VLLM_HOST_IP", "DYN_NAMESPACE", "CACHE_DIR"):
        assert is_withheld_token(decode_env[blocked]), f"{blocked} leaked: {decode_env[blocked]}"
    assert decode_env["CUSTOM_API_KEY"] == "<REDACTED_ENV>" or is_withheld_token(decode_env["CUSTOM_API_KEY"])
    assert decode_env["DYN_NATS_SERVER"].startswith("nats://service-")
    assert decode_env["DYN_NATS_SERVER"].endswith(".svc.cluster.local:4222")

    assert "--tensor-parallel-size=4" in prefill["spec"]["containers"][0]["args"][0]
    assert "--kv-cache-dtype=auto" in prefill["spec"]["containers"][0]["args"][0]
    assert decode["status"]["containerStatuses"][0]["imageID"]
    assert prefill["status"]["containerStatuses"][0]["imageID"]
    assert epp["status"]["containerStatuses"][0]["imageID"]

    # Mounted EndpointPickerConfig + --config engine.yaml survive as readable text.
    cms = _objects_of(rec, "ConfigMap")
    cm_texts = [str(v) for cm in cms for v in (cm.get("data") or {}).values()]
    assert any("EndpointPickerConfig" in t and "prefix-cache-scorer" in t for t in cm_texts)
    assert any("enable_prefix_caching: true" in t for t in cm_texts)

    # 5. Zero canary leaks anywhere in serialized JSON (including noisy neighbor and real namespace name).
    dumped = rec.model_dump_json()
    for canary in (
        "hf_CANARYSECRETTOKEN999999999",
        "CANARY_SECRET_DB_PASSWORD",
        "CANARY_UNREFERENCED_CM_SHOULD_NOT_BE_PUBLISHED",
        "CANARY_TPU_SLICE_SECRET",
        "CANARY_DYN_NS_SECRET",
        "10.222.1.50",
        "/mnt/canary-private-cache",
        "sk-canary-decode-key999999",
        "CANARY_NOISY_NEIGHBOR_ARG",
        "noisy-neighbor",
        "llmd-pd-e2e",
        kind_env["node_name"],
    ):
        assert canary not in dumped, f"CANARY LEAKED ({reader_kind}): {canary!r}"

    # 6. Determinism: a second capture produces the exact same stack_hash.
    rec2 = capture_once(
        namespaces=["llmd-pd-e2e"],
        target_ref="InferencePool/llmd-pd-e2e/qwen3-pool",
        reader=reader,
        scrub=True,
    )
    assert rec2.stack_hash == rec.stack_hash


def test_tier1_kind_rl_and_dynamo_namespaces(kind_env: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    """Pins dedicated-namespace RL capture (JobSet, RayJob, SandboxWarmPool, SandboxTemplate)
    and cross-stack NVIDIA Dynamo CRD capture on a real kind API server.
    """
    monkeypatch.setenv("KUBECONFIG", str(kind_env["sa_kubeconfig"]))
    reader = ApiServerReader()

    # 1. RL namespace with out_of_band Ray job config + rl_publication_policy.yaml
    rl_rec = capture_once(
        namespaces=["rl-grpo-e2e"],
        reader=reader,
        out_of_band=[
            {
                "request": {"method": "GET", "path": "/api/jobs/raysubmit_e2e"},
                "response": {
                    "algorithm": "grpo",
                    "group_size": 8,
                    "checkpoint_uri": "gs://canary-secret-rl-bucket/ckpt",
                    "wandb_api_key": "wandb_canary_secret_99999",
                },
            }
        ],
        scrub=True,
    )
    assert rl_rec.validate() == [], rl_rec.validate()
    rl_kinds = {o["kind"] for o in rl_rec.objects_at(0)}
    assert {"JobSet", "RayJob", "SandboxWarmPool", "SandboxTemplate", "Deployment", "Pod", "Node"} <= rl_kinds
    rl_dumped = rl_rec.model_dump_json()
    for canary in ("canary-secret-rl-bucket", "sk-canary-rayjob-secret999", "wandb_canary_secret_99999", "rl-grpo-e2e"):
        assert canary not in rl_dumped, f"RL canary leaked: {canary!r}"
    assert "algorithm.adv_estimator=grpo" in rl_dumped
    assert "--enable-sleep-mode" in rl_dumped

    rl_policy = PublicationPolicy.load(RL_POLICY_PATH)
    rl_pub_issues = [i for i in evaluate_publication(rl_rec, pub_policy=rl_policy) if i.rule != "publication-read-failed"]
    assert rl_pub_issues == [], rl_pub_issues

    # 2. Cross-stack NVIDIA Dynamo namespace
    dyn_rec = capture_once(namespaces=["dynamo-e2e"], reader=reader, scrub=True)
    assert dyn_rec.validate() == [], dyn_rec.validate()
    dyn_kinds = {o["kind"] for o in dyn_rec.objects_at(0)}
    assert {"DynamoGraphDeployment", "Deployment", "Pod", "Node"} <= dyn_kinds
    assert "dynamo-e2e" not in dyn_rec.model_dump_json()
    assert "--tensor-parallel-size=4" in dyn_rec.model_dump_json()


def test_tier1_docker_ephemeral_container_e2e(tmp_path: Path) -> None:
    """Spins up a real ephemeral Docker container + custom bridge network + bind mount + canaries,
    captures via capture_docker_once AND CLI `capture-docker`, asserts zero leaks and determinism.
    """
    if shutil.which("docker") is None:
        pytest.skip("docker not found on PATH")

    net_name = f"sr-e2e-canary-net-{int(time.time())}"
    ctr_name = f"sr-e2e-vllm-canary-{int(time.time())}"
    host_dir = tmp_path / "canary-host-models"
    host_dir.mkdir()

    try:
        _run(["docker", "network", "create", net_name])
        _run(
            [
                "docker",
                "run",
                "-d",
                "--name",
                ctr_name,
                "--network",
                net_name,
                "-v",
                f"{host_dir}:/models:ro",
                "--shm-size",
                "64m",
                "-e",
                "MODEL=Qwen/Qwen3-32B",
                "-e",
                "TP=8",
                "-e",
                "VLLM_USE_V1=1",
                "-e",
                "TORCH_COMPILE_DISABLE=0",
                "-e",
                "HF_TOKEN=hf_DOCKERCANARYSECRET999999",
                "-e",
                "VLLM_HOST_IP=10.99.99.99",
                "-e",
                "CUSTOM_OWNER=CANARY_DOCKER_OWNER",
                "--label",
                "org.opencontainers.image.version=0.11.0-e2e",
                "--label",
                "internal.team/secret-tag=CANARY_DOCKER_LABEL",
                WORKLOAD_IMAGE,
                "/bin/sh",
                "-c",
                "sleep 300 # vllm serve $MODEL --tensor-parallel-size $TP --api-key=sk-docker-canary999999",
            ]
        )

        rec = capture_docker_once(target_containers=[ctr_name], scrub=True)
        assert rec.validate() == [], rec.validate()
        assert evaluate_publication(rec) == [], evaluate_publication(rec)
        assert rec.docker is not None
        assert len(rec.docker.observations[0].containers) == 1

        dumped = rec.model_dump_json()
        for canary in (
            ctr_name,
            net_name,
            str(host_dir),
            "hf_DOCKERCANARYSECRET999999",
            "sk-docker-canary999999",
            "10.99.99.99",
            "CANARY_DOCKER_OWNER",
            "CANARY_DOCKER_LABEL",
        ):
            assert canary not in dumped, f"Docker canary leaked: {canary!r}"

        ctr = rec.docker.observations[0].containers[0]
        env_map = dict(item.split("=", 1) for item in ctr["Config"]["Env"] if "=" in item)
        assert env_map["MODEL"] == "Qwen/Qwen3-32B"
        assert env_map["TP"] == "8"
        assert env_map["VLLM_USE_V1"] == "1"
        assert env_map["TORCH_COMPILE_DISABLE"] == "0"
        assert env_map["HF_TOKEN"] == "<REDACTED_SECRET>"
        assert env_map["VLLM_HOST_IP"].startswith("env:VLLM_HOST_IP-")
        assert env_map["CUSTOM_OWNER"].startswith("env:CUSTOM_OWNER-")
        assert ctr["Mounts"][0]["Destination"] == "/models"
        assert ctr["Mounts"][0]["Source"].startswith("mount_source-")

        # CLI round-trip + stack_hash determinism.
        out_json = tmp_path / "docker_cli_out.json"
        assert cli.main(["capture-docker", "-c", ctr_name, "-o", str(out_json)]) == 0
        assert cli.main(["validate", "--publication-gate", str(out_json)]) == 0
        cli_data = json.loads(out_json.read_text(encoding="utf-8"))
        assert cli_data["stack_hash"] == rec.stack_hash
        assert PolicyScrubber().audit_serialized_json(out_json.read_text(encoding="utf-8"), allow_emails=False) == []
    finally:
        _run(["docker", "rm", "-f", ctr_name], check=False)
        _run(["docker", "network", "rm", net_name], check=False)
