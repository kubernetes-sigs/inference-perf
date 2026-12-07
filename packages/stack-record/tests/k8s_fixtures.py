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

"""Shared Kubernetes fixtures for the stack record tests.

Objects are written the way `kubectl get -o json` returns them: each one carries
`apiVersion`, `kind`, and `metadata`.
"""

from __future__ import annotations

import copy
import datetime
import json
import urllib.parse
from typing import Any

from stack_record.k8s_client import KubectlReader, RawClusterSnapshot


def h100_node(name: str = "gke-prod-h100-pool-01") -> dict[str, Any]:
    return {
        "apiVersion": "v1",
        "kind": "Node",
        "metadata": {
            "name": name,
            "uid": f"uid-{name}",
            "creationTimestamp": "2026-11-20T08:00:00Z",
            "labels": {
                "kubernetes.io/arch": "amd64",
                "kubernetes.io/hostname": name,
                "topology.kubernetes.io/zone": "us-central1-a",
                "cloud.google.com/gke-nodepool": "h100-pool",
                "kubernetes.io/os": "linux",
                "node.kubernetes.io/instance-type": "a3-highgpu-8g",
                "cloud.google.com/gke-accelerator": "nvidia-h100-80gb",
            },
        },
        "status": {
            "capacity": {"nvidia.com/gpu": "8"},
            "nodeInfo": {
                "architecture": "amd64",
                "containerRuntimeVersion": "containerd://1.7.22",
                "kernelVersion": "6.1.100+",
                "kubeletVersion": "v1.32.2-gke.1297000",
                "operatingSystem": "linux",
                "osImage": "Container-Optimized OS from Google",
            },
        },
    }


def llmd_pd_objects() -> list[dict[str, Any]]:
    """Realistic llm-d P/D cluster with Gateway -> HTTPRoute -> InferencePool + EPP + sibling Prefill
    + mounted --config ConfigMap + EndpointPickerConfig + HPA + unrelated neighbor noise + cyclic ownerRef trap.
    """
    gw = {
        "apiVersion": "gateway.networking.k8s.io/v1",
        "kind": "Gateway",
        "metadata": {"name": "llm-d-gw", "namespace": "gateway-system", "uid": "uid-gw-1"},
        "spec": {
            "gatewayClassName": "gke-l7-rilb",
            "listeners": [{"name": "http", "hostname": "qwen3.bench.internal", "port": 80}],
        },
    }
    route = {
        "apiVersion": "gateway.networking.k8s.io/v1",
        "kind": "HTTPRoute",
        "metadata": {"name": "qwen3-route", "namespace": "llm-d-prod", "uid": "uid-route-1", "generation": 1},
        "spec": {
            "parentRefs": [{"name": "llm-d-gw", "namespace": "gateway-system"}],
            "hostnames": ["qwen3.bench.internal"],
            "rules": [
                {
                    "backendRefs": [
                        {
                            "group": "inference.networking.k8s.io",
                            "kind": "InferencePool",
                            "name": "qwen3-pool",
                            "namespace": "llm-d-prod",
                        }
                    ]
                }
            ],
        },
    }
    pool = {
        "apiVersion": "inference.networking.k8s.io/v1",
        "kind": "InferencePool",
        "metadata": {"name": "qwen3-pool", "namespace": "llm-d-prod", "uid": "uid-pool-1", "generation": 1},
        "spec": {
            "selector": {"llm-d.ai/model": "qwen3-32b", "llm-d.ai/role": "decode"},
            "endpointPickerRef": {"name": "qwen3-epp-svc", "port": {"number": 9002}},
        },
    }
    epp_svc = {
        "apiVersion": "v1",
        "kind": "Service",
        "metadata": {"name": "qwen3-epp-svc", "namespace": "llm-d-prod", "uid": "uid-eppsvc-1"},
        "spec": {"selector": {"app.kubernetes.io/component": "epp"}},
    }
    epp_cm = {
        "apiVersion": "v1",
        "kind": "ConfigMap",
        "metadata": {
            "name": "qwen3-epp-cfg",
            "namespace": "llm-d-prod",
            "uid": "uid-eppcm-1",
            "resourceVersion": "101",
        },
        "data": {
            "epp-config.yaml": (
                "# internal comment by alice@example.com\n"
                "apiVersion: inference.networking.x-k8s.io/v1alpha1\n"
                "kind: EndpointPickerConfig\n"
                "plugins:\n"
                "  - type: prefix-cache-scorer\n"
                "    parameters:\n"
                "      blockSize: 64\n"
                "      maxPrefixBlocksToMatch: 256\n"
                "schedulingProfiles:\n"
                "  - name: default\n"
                "    plugins:\n"
                "      - pluginRef: prefix-cache-scorer\n"
                "        weight: 2\n"
            )
        },
    }
    epp_pod = {
        "apiVersion": "v1",
        "kind": "Pod",
        "metadata": {
            "name": "qwen3-epp-0",
            "namespace": "llm-d-prod",
            "uid": "uid-epp-pod-1",
            "labels": {"app.kubernetes.io/component": "epp"},
            "resourceVersion": "201",
        },
        "spec": {
            "nodeName": "gke-prod-h100-pool-01",
            "containers": [
                {
                    "name": "epp",
                    "image": "ghcr.io/llm-d/llm-d-inference-scheduler:v0.5.0",
                    "args": [
                        "--pool-name=qwen3-pool",
                        "--pool-namespace=llm-d-prod",
                        "--config-file=/etc/epp/epp-config.yaml",
                    ],
                    "volumeMounts": [{"name": "epp-cfg", "mountPath": "/etc/epp"}],
                }
            ],
            "volumes": [{"name": "epp-cfg", "configMap": {"name": "qwen3-epp-cfg"}}],
        },
        "status": {
            "phase": "Running",
            "conditions": [{"type": "Ready", "status": "True", "lastTransitionTime": "2026-12-04T09:00:00Z"}],
            "containerStatuses": [
                {
                    "name": "epp",
                    "restartCount": 0,
                    "imageID": "ghcr.io/llm-d/llm-d-inference-scheduler@sha256:" + "e" * 64,
                }
            ],
        },
    }
    # Root DisaggregatedSet owning BOTH Decode and Prefill pods (with a cyclic ownerRef trap!).
    dset = {
        "apiVersion": "disaggregatedset.x-k8s.io/v1",
        "kind": "DisaggregatedSet",
        "metadata": {
            "name": "qwen3-pd-stack",
            "namespace": "llm-d-prod",
            "uid": "uid-dset-1",
            "generation": 2,
            # Cyclic ownerRef pointing to itself (Argo CD #26783 regression trap).
            "ownerReferences": [{"kind": "DisaggregatedSet", "name": "qwen3-pd-stack", "uid": "uid-dset-1"}],
        },
        "spec": {"roles": [{"name": "prefill", "replicas": 1}, {"name": "decode", "replicas": 1}]},
    }
    vllm_cm = {
        "apiVersion": "v1",
        "kind": "ConfigMap",
        "metadata": {
            "name": "vllm-serve-cfg",
            "namespace": "llm-d-prod",
            "uid": "uid-vllmcm-1",
            "resourceVersion": "102",
        },
        "data": {
            "serve.yaml": (
                "# internal launch note for alice@example.com\n"
                "gpu-memory-utilization: 0.92\n"
                "block-size: 64\n"
                "enable-prefix-caching: true\n"
                "max-num-batched-tokens: 8192\n"
                "api_key: super-secret-key-should-be-scrubbed\n"
            ),
            "apply_patch.sh": "#!/bin/bash\necho internal patch by alice@example.com\n",
        },
    }
    decode_pod = {
        "apiVersion": "v1",
        "kind": "Pod",
        "metadata": {
            "name": "qwen3-decode-0",
            "namespace": "llm-d-prod",
            "uid": "uid-decode-pod-1",
            "labels": {"llm-d.ai/model": "qwen3-32b", "llm-d.ai/role": "decode"},
            "ownerReferences": [
                {
                    "apiVersion": "disaggregatedset.x-k8s.io/v1",
                    "kind": "DisaggregatedSet",
                    "name": "qwen3-pd-stack",
                    "uid": "uid-dset-1",
                    "controller": True,
                }
            ],
            "resourceVersion": "202",
        },
        "spec": {
            "nodeName": "gke-prod-h100-pool-01",
            "initContainers": [
                {
                    "name": "sysctl-tuning",
                    "image": "busybox:1.36",
                    "command": ["sh", "-c", "sysctl -w vm.max_map_count=262144"],
                },
                {
                    "name": "disruptor-exec",
                    "image": "busybox:1.36",
                    "command": ["true"],
                },
            ],
            "containers": [
                {
                    "name": "vllm",
                    "image": "vllm/vllm-openai:v0.26.0",
                    "command": ["vllm", "serve", "Qwen/Qwen3-32B"],
                    "args": [
                        "--config=/etc/vllm/serve.yaml",
                        "--tensor-parallel-size=4",
                        "--revision=4a9f0c1234567890abcdef1234567890abcdef12",
                        "--tokenizer-revision=4a9f0c1234567890abcdef1234567890abcdef12",
                        "--generation-config=vllm",
                    ],
                    "env": [
                        {"name": "VLLM_USE_V1", "value": "1"},
                        {"name": "VLLM_KV_CACHE_DTYPE", "value": "fp8"},
                        {"name": "VLLM_API_KEY", "value": "sk-live-secret-token-99999"},
                        {"name": "INTERNAL_BENCH_TAG", "value": "secret-project-123"},
                    ],
                    "resources": {"limits": {"nvidia.com/gpu": "4"}},
                    "volumeMounts": [{"name": "vllm-cfg", "mountPath": "/etc/vllm"}],
                }
            ],
            "volumes": [{"name": "vllm-cfg", "configMap": {"name": "vllm-serve-cfg"}}],
        },
        "status": {
            "phase": "Running",
            "conditions": [{"type": "Ready", "status": "True", "lastTransitionTime": "2026-12-04T09:00:00Z"}],
            "initContainerStatuses": [
                {
                    "name": "sysctl-tuning",
                    "restartCount": 0,
                    "imageID": "docker.io/library/busybox@sha256:" + "1" * 64,
                },
                {
                    "name": "disruptor-exec",
                    "restartCount": 0,
                    "imageID": "docker.io/library/busybox@sha256:" + "1" * 64,
                },
            ],
            "containerStatuses": [
                {
                    "name": "vllm",
                    "restartCount": 0,
                    "imageID": "docker.io/vllm/vllm-openai@sha256:" + "a" * 64,
                }
            ],
        },
    }
    # Sibling Prefill pod owned by DisaggregatedSet, NOT directly matched by InferencePool's decode selector!
    prefill_pod = {
        "apiVersion": "v1",
        "kind": "Pod",
        "metadata": {
            "name": "qwen3-prefill-0",
            "namespace": "llm-d-prod",
            "uid": "uid-prefill-pod-1",
            "labels": {"llm-d.ai/model": "qwen3-32b", "llm-d.ai/role": "prefill"},
            "ownerReferences": [
                {
                    "apiVersion": "disaggregatedset.x-k8s.io/v1",
                    "kind": "DisaggregatedSet",
                    "name": "qwen3-pd-stack",
                    "uid": "uid-dset-1",
                    "controller": True,
                }
            ],
            "resourceVersion": "203",
        },
        "spec": {
            "nodeName": "gke-prod-h100-pool-01",
            "containers": [
                {
                    "name": "vllm",
                    "image": "vllm/vllm-openai:v0.26.0",
                    "command": ["vllm", "serve", "Qwen/Qwen3-32B"],
                    "args": ["--tensor-parallel-size=4", '--kv-transfer-config={"kv_role":"kv_producer"}'],
                    "resources": {"limits": {"nvidia.com/gpu": "4"}},
                }
            ],
        },
        "status": {
            "phase": "Running",
            "conditions": [{"type": "Ready", "status": "True", "lastTransitionTime": "2026-12-04T09:00:00Z"}],
            "containerStatuses": [
                {
                    "name": "vllm",
                    "restartCount": 0,
                    "imageID": "docker.io/vllm/vllm-openai@sha256:" + "a" * 64,
                }
            ],
        },
    }
    hpa = {
        "apiVersion": "autoscaling/v2",
        "kind": "HorizontalPodAutoscaler",
        "metadata": {"name": "qwen3-hpa", "namespace": "llm-d-prod", "uid": "uid-hpa-1"},
        "spec": {
            "scaleTargetRef": {
                "apiVersion": "disaggregatedset.x-k8s.io/v1",
                "kind": "DisaggregatedSet",
                "name": "qwen3-pd-stack",
            },
            "minReplicas": 1,
            "maxReplicas": 4,
        },
    }
    # Unrelated neighbor workload + harness ConfigMap in the SAME namespace (must be excluded by anchor!).
    unrelated_pod = {
        "apiVersion": "v1",
        "kind": "Pod",
        "metadata": {"name": "unrelated-jupyter-0", "namespace": "llm-d-prod", "uid": "uid-unrelated-1"},
        "spec": {"containers": [{"name": "jupyter", "image": "jupyter/minimal-notebook:latest"}]},
        "status": {"phase": "Running"},
    }
    unrelated_cm = {
        "apiVersion": "v1",
        "kind": "ConfigMap",
        "metadata": {"name": "unrelated-harness-script", "namespace": "llm-d-prod", "uid": "uid-unrelated-cm"},
        "data": {"agentx_micro.py": "print('unrelated script owned by bench-user')"},
    }

    return [
        gw,
        route,
        pool,
        epp_svc,
        epp_cm,
        epp_pod,
        dset,
        vllm_cm,
        decode_pod,
        prefill_pod,
        hpa,
        unrelated_pod,
        unrelated_cm,
    ]


def infra_baseline() -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Return (nodes, objects, cluster_infra) for a GKE H100 llm-d P/D cluster with its
    cluster-scoped classes and system-namespace controller workloads."""
    node_a = h100_node("gke-prod-h100-pool-01")
    node_a["metadata"]["labels"]["cloud.google.com/gke-dpv2-enabled"] = "true"
    node_a["metadata"]["labels"]["cloud.google.com/gke-gvnic"] = "true"
    node_a["metadata"]["labels"]["cloud.google.com/gke-boot-disk"] = "hyperdisk-balanced"

    objs = llmd_pd_objects()
    for o in objs:
        if o.get("kind") == "Pod" and o["metadata"]["name"] == "qwen3-decode-0":
            o["metadata"].setdefault("annotations", {})["gke-gcsfuse/memory-limit"] = "4Gi"
            o["metadata"]["annotations"]["cloud.google.com/custom-mtu"] = "1460"
            o["spec"]["containers"][0]["env"].append({"name": "CUSTOM_SCHED_WINDOW", "value": "50"})

    def _workload(
        kind: str, name: str, namespace: str, container: str, image: str, args: list[str] | None = None
    ) -> dict[str, Any]:
        c: dict[str, Any] = {"name": container, "image": image}
        if args:
            c["args"] = args
        return {
            "apiVersion": "apps/v1",
            "kind": kind,
            "metadata": {"name": name, "namespace": namespace, "uid": f"uid-sys-{name}"},
            "spec": {"template": {"spec": {"containers": [c]}}},
        }

    cluster_infra = [
        {
            "apiVersion": "gateway.networking.k8s.io/v1",
            "kind": "GatewayClass",
            "metadata": {"name": "gke-l7-rilb", "uid": "uid-gwc-1"},
            "spec": {"controllerName": "networking.gke.io/gateway"},
        },
        {
            "apiVersion": "storage.k8s.io/v1",
            "kind": "StorageClass",
            "metadata": {
                "name": "standard-rwo",
                "uid": "uid-sc-1",
                "annotations": {"storageclass.kubernetes.io/is-default-class": "true"},
            },
            "provisioner": "pd.csi.storage.gke.io",
            "parameters": {
                "type": "pd-balanced",
                "disk-encryption-kms-key": "projects/corp-kms-proj/locations/us/keyRings/r/cryptoKeys/k",
            },
            "volumeBindingMode": "WaitForFirstConsumer",
        },
        {
            "apiVersion": "node.k8s.io/v1",
            "kind": "RuntimeClass",
            "metadata": {"name": "default-runc", "uid": "uid-rc-1"},
            "handler": "runc",
        },
        _workload(
            "Deployment",
            "lws-controller-manager",
            "lws-system",
            "manager",
            "registry.k8s.io/lws/lws:v0.6.0",
            ["--leader-elect"],
        ),
        _workload(
            "DaemonSet",
            "gke-gcsfuse-csi-driver",
            "kube-system",
            "gcs-fuse-csi-driver",
            "gke.gcr.io/gcs-fuse-csi-driver:v1.8.0",
        ),
        _workload("DaemonSet", "anetd", "kube-system", "cilium-agent", "gke.gcr.io/anetd:v1.32.2"),
    ]
    return [node_a], objs, cluster_infra


def tpu_v6e_snapshot() -> RawClusterSnapshot:
    """GKE TPU v6e snapshot (two hosts, 4 chips each) seeded with identifying values that
    must never reach a published record."""
    node = {
        "apiVersion": "v1",
        "kind": "Node",
        "metadata": {
            "name": "gke-staging-proj-env-automated-pool-1-aabbcc",
            "uid": "node-uid-tpu-1",
            "labels": {
                "kubernetes.io/arch": "amd64",
                "kubernetes.io/os": "linux",
                "node.kubernetes.io/instance-type": "ct6e-standard-4t",
                "cloud.google.com/gke-tpu-accelerator": "tpu-v6e-slice",
                "cloud.google.com/gke-tpu-topology": "2x2x2",
                "cloud.google.com/reservation-name": "internal-secret-res-991",
                "cloud.google.com/placement-policy-name": "internal-placement-7",
                "kueue.x-k8s.io/queue-name": "corp-high-priority-queue",
                "gcluster.google.com/cluster-id": "corp-gcluster-42",
                "internal.example.com/owner": "alice@example.com",
            },
            "annotations": {
                "csi.volume.kubernetes.io/nodeid": "gke-internal-node-id",
                "internal/debug-screenshot": "https://screenshot.corp.example.com/991234",
            },
        },
        "spec": {
            "providerID": "gce://proj-shared-ai-dev/us-east5-a/gke-tpu-node-1",
            "taints": [{"key": "google.com/tpu", "value": "present", "effect": "NoSchedule"}],
        },
        "status": {
            "capacity": {"google.com/tpu": "4", "cpu": "192"},
            "allocatable": {"google.com/tpu": "4", "cpu": "190"},
            "addresses": [{"type": "InternalIP", "address": "10.128.44.99"}],
            "images": [
                {"names": ["us-docker.pkg.dev/internal-corp-proj/secret-internal-img:latest"]},
                {"names": ["r1a-pod1-ctlrack1-mach1:5000/inference/vllm-tpu:nightly"]},
            ],
            "conditions": [
                {
                    "type": "Ready",
                    "status": "True",
                    "reason": "KubeletReady",
                    "message": "kubelet is posting ready status on gke-staging-proj-env-automated-pool-1-aabbcc",
                    "lastTransitionTime": "2026-12-01T00:00:00Z",
                    "lastHeartbeatTime": "2026-12-04T09:29:00Z",
                }
            ],
            "nodeInfo": {
                "architecture": "amd64",
                "containerRuntimeVersion": "containerd://1.7.20",
                "kernelVersion": "6.6.44+",
                "kubeletVersion": "v1.34.1-gke.100",
                "operatingSystem": "linux",
                "osImage": "Container-Optimized OS from Google",
                "machineID": "secret-machine-id-xyz",
            },
        },
    }
    node_b = copy.deepcopy(node)
    node_b["metadata"]["name"] = "gke-staging-proj-env-automated-pool-1-ddeeff"
    node_b["metadata"]["uid"] = "node-uid-tpu-2"

    pod = {
        "apiVersion": "v1",
        "kind": "Pod",
        "metadata": {
            "name": "vllm-tpu-decode-0",
            "namespace": "tpu-bench-ns",
            "uid": "pod-tpu-uid-1",
            "labels": {
                "llm-d.ai/role": "decode",
                "cloud.google.com/reservation-name": "internal-secret-res-991",
            },
            "annotations": {
                "gke-gcsfuse/volumes": "true",
                "corp/owner": "alice@example.com",
            },
        },
        "spec": {
            "nodeName": "gke-staging-proj-env-automated-pool-1-aabbcc",
            "serviceAccountName": "12345-compute@developer.gserviceaccount.com",
            "nodeSelector": {
                "cloud.google.com/gke-tpu-accelerator": "tpu-v6e-slice",
                "cloud.google.com/gke-tpu-topology": "2x2x2",
            },
            "containers": [
                {
                    "name": "vllm-tpu",
                    "image": "r1a-pod1-ctlrack1-mach1:5000/inference/vllm-tpu:v0.11@sha256:" + "a" * 64,
                    "args": [
                        "vllm",
                        "serve",
                        "Qwen/Qwen3-Coder-480B-A35B-Instruct",
                        "--tensor-parallel-size=16",
                        "--download-dir=/export/ironfist0/models/qwen3",
                        "--confidential_tuning_flag=7",
                    ],
                    "env": [
                        {"name": "HF_TOKEN", "value": "hf_SuperSecretToken1234567890"},
                        {
                            "name": "LIBTPU_INIT_ARGS",
                            "value": "--confidential_tuning_flag=7 --xla_enable_async_all_gather=true",
                        },
                        {"name": "MODEL_IMPL_TYPE", "value": "vllm"},
                        {"name": "MAX_TOKENS", "value": "8192"},
                        {"name": "PRIVATE_BUCKET", "value": "gs://bench-logs/private-run-99"},
                    ],
                    "resources": {"limits": {"google.com/tpu": "4"}},
                }
            ],
        },
        "status": {
            "phase": "Running",
            "podIP": "10.128.44.105",
            "containerStatuses": [
                {
                    "name": "vllm-tpu",
                    "imageID": "r1a-pod1-ctlrack1-mach1:5000/inference/vllm-tpu@sha256:" + "a" * 64,
                }
            ],
        },
    }
    pod_b = copy.deepcopy(pod)
    pod_b["metadata"]["name"] = "vllm-tpu-decode-1"
    pod_b["metadata"]["uid"] = "pod-tpu-uid-2"
    pod_b["spec"]["nodeName"] = "gke-staging-proj-env-automated-pool-1-ddeeff"

    secret = {
        "apiVersion": "v1",
        "kind": "Secret",
        "metadata": {"name": "hf-secret", "namespace": "tpu-bench-ns", "uid": "sec-uid-1"},
        "data": {"HF_TOKEN": "hf_SuperSecretToken1234567890"},
    }

    return RawClusterSnapshot(
        cluster_id="kube-sys-uid-tpu-v6e-slice-99",
        server_version={"major": "1", "minor": "34", "gitVersion": "v1.34.1-gke.100", "platform": "linux/amd64"},
        nodes=[node, node_b],
        objects=[pod, pod_b, secret],
    )


class SequenceReader:
    """K8sReader returning a fixed sequence of snapshots (the last one repeats)."""

    def __init__(self, snapshots: list[RawClusterSnapshot]):
        self._snaps = list(snapshots)
        self.calls = 0

    def snapshot(self, *, namespaces: list[str], label_selector: str | None = None) -> RawClusterSnapshot:
        snap = self._snaps[min(self.calls, len(self._snaps) - 1)]
        self.calls += 1
        out = copy.deepcopy(snap)
        out.observed_at = datetime.datetime.now(datetime.timezone.utc)
        return out


# kubectl resource name -> (kind, API group, apiVersion printed by `kubectl api-resources`, namespaced).
FAKE_API_RESOURCES: dict[str, tuple[str, str, str, bool]] = {
    "nodes": ("Node", "", "v1", False),
    "pods": ("Pod", "", "v1", True),
    "services": ("Service", "", "v1", True),
    "configmaps": ("ConfigMap", "", "v1", True),
    "persistentvolumeclaims": ("PersistentVolumeClaim", "", "v1", True),
    "events": ("Event", "", "v1", True),
    "replicasets.apps": ("ReplicaSet", "apps", "apps/v1", True),
    "deployments.apps": ("Deployment", "apps", "apps/v1", True),
    "statefulsets.apps": ("StatefulSet", "apps", "apps/v1", True),
    "daemonsets.apps": ("DaemonSet", "apps", "apps/v1", True),
    "jobs.batch": ("Job", "batch", "batch/v1", True),
    "endpointslices.discovery.k8s.io": ("EndpointSlice", "discovery.k8s.io", "discovery.k8s.io/v1", True),
    "horizontalpodautoscalers.autoscaling": ("HorizontalPodAutoscaler", "autoscaling", "autoscaling/v2", True),
    "events.events.k8s.io": ("Event", "events.k8s.io", "events.k8s.io/v1", True),
    "gateways.gateway.networking.k8s.io": ("Gateway", "gateway.networking.k8s.io", "gateway.networking.k8s.io/v1", True),
    "httproutes.gateway.networking.k8s.io": ("HTTPRoute", "gateway.networking.k8s.io", "gateway.networking.k8s.io/v1", True),
    "inferencepools.inference.networking.k8s.io": (
        "InferencePool",
        "inference.networking.k8s.io",
        "inference.networking.k8s.io/v1",
        True,
    ),
    "disaggregatedsets.disaggregatedset.x-k8s.io": (
        "DisaggregatedSet",
        "disaggregatedset.x-k8s.io",
        "disaggregatedset.x-k8s.io/v1",
        True,
    ),
    "leaderworkersets.leaderworkerset.x-k8s.io": (
        "LeaderWorkerSet",
        "leaderworkerset.x-k8s.io",
        "leaderworkerset.x-k8s.io/v1",
        True,
    ),
    "gatewayclasses.gateway.networking.k8s.io": (
        "GatewayClass",
        "gateway.networking.k8s.io",
        "gateway.networking.k8s.io/v1",
        False,
    ),
    "storageclasses.storage.k8s.io": ("StorageClass", "storage.k8s.io", "storage.k8s.io/v1", False),
    "runtimeclasses.node.k8s.io": ("RuntimeClass", "node.k8s.io", "node.k8s.io/v1", False),
}


class FakeKubectlReader(KubectlReader):
    """Runs the real KubectlReader against an in-memory cluster by answering its kubectl calls.

    Tests mutate `objects`, `forbidden`, `timeouts`, and `unreachable` between reads to
    simulate what happens to a cluster during a benchmark.
    """

    def __init__(
        self,
        objects: list[dict[str, Any]],
        *,
        server_version: dict[str, Any] | None = None,
        kube_system_uid: str = "kube-system-uid-fake",
        **kwargs: Any,
    ):
        super().__init__(**kwargs)
        self.objects = objects
        self.server_version = server_version or {
            "major": "1",
            "minor": "32",
            "gitVersion": "v1.32.2-gke.1297000",
            "gitCommit": "0000000000000000000000000000000000000000",
            "buildDate": "2026-10-01T00:00:00Z",
            "goVersion": "go1.23.4",
            "compiler": "gc",
            "platform": "linux/amd64",
        }
        self.kube_system_uid = kube_system_uid
        # Entries are "resource" (cluster-wide or any namespace) or "namespace/resource".
        self.forbidden: set[str] = set()
        self.timeouts: set[str] = set()
        self.unreachable = False
        self.calls: list[list[str]] = []

    def _run(self, args: list[str]) -> tuple[int, str, str]:
        self.calls.append(list(args))
        if self.unreachable:
            return 1, "", "The connection to the server 10.0.0.1 was refused - did you specify the right host or port?"
        if args[:1] == ["version"]:
            return 0, json.dumps({"clientVersion": {"gitVersion": "v1.32.0"}, "serverVersion": self.server_version}), ""
        if args[:3] == ["get", "namespace", "kube-system"]:
            return (
                0,
                json.dumps(
                    {"apiVersion": "v1", "kind": "Namespace", "metadata": {"name": "kube-system", "uid": self.kube_system_uid}}
                ),
                "",
            )
        if args[:1] == ["api-resources"]:
            lines = [
                f"{res.split('.', 1)[0]}   {api_version}   {'true' if namespaced else 'false'}   {kind}   get,list,watch"
                for res, (kind, _group, api_version, namespaced) in FAKE_API_RESOURCES.items()
            ]
            return 0, "\n".join(lines) + "\n", ""
        if args[:1] == ["get"]:
            resource = args[1]
            namespace = args[args.index("-n") + 1] if "-n" in args else None
            selector = args[args.index("-l") + 1] if "-l" in args else None
            scoped = f"{namespace}/{resource}" if namespace else resource
            if resource in self.timeouts or scoped in self.timeouts:
                return (
                    1,
                    "",
                    "Unable to connect to the server: net/http: request canceled (Client.Timeout exceeded while awaiting headers)",
                )
            if resource in self.forbidden or scoped in self.forbidden:
                short = resource.split(".", 1)[0]
                return (
                    1,
                    "",
                    f'Error from server (Forbidden): {short} is forbidden: User "bench-runner" cannot list resource "{short}"',
                )
            if resource not in FAKE_API_RESOURCES:
                return 1, "", f'error: the server doesn\'t have a resource type "{resource.split(".", 1)[0]}"'
            kind, group, _api_version, _namespaced = FAKE_API_RESOURCES[resource]
            wanted = dict(pair.split("=", 1) for pair in selector.split(",")) if selector else {}
            items = []
            for obj in self.objects:
                if obj.get("kind") != kind or str(obj.get("apiVersion") or "").rpartition("/")[0] != group:
                    continue
                meta = obj.get("metadata") or {}
                if namespace and meta.get("namespace") != namespace:
                    continue
                labels = meta.get("labels") or {}
                if any(labels.get(k) != v for k, v in wanted.items()):
                    continue
                items.append(copy.deepcopy(obj))
            return 0, json.dumps({"apiVersion": "v1", "kind": "List", "items": items}), ""
        return 1, "", f"error: unknown command {args!r}"


# Resource types the fake API server serves besides FAKE_API_RESOURCES: types no fixed list
# in the reader names. Values are (kind, group, version, namespaced, verbs).
_RW = ("create", "delete", "get", "list", "patch", "update", "watch")
EXTRA_FAKE_API_TYPES: dict[str, tuple[str, str, str, bool, tuple[str, ...]]] = {
    "secrets": ("Secret", "", "v1", True, _RW),
    "serviceaccounts": ("ServiceAccount", "", "v1", True, _RW),
    "resourcequotas": ("ResourceQuota", "", "v1", True, _RW),
    "namespaces": ("Namespace", "", "v1", False, _RW),
    "leases.coordination.k8s.io": ("Lease", "coordination.k8s.io", "v1", True, _RW),
    "rolebindings.rbac.authorization.k8s.io": ("RoleBinding", "rbac.authorization.k8s.io", "v1", True, _RW),
    "networkpolicies.networking.k8s.io": ("NetworkPolicy", "networking.k8s.io", "v1", True, _RW),
    "poddisruptionbudgets.policy": ("PodDisruptionBudget", "policy", "v1", True, _RW),
    "controllerrevisions.apps": ("ControllerRevision", "apps", "v1", True, _RW),
    "pods.metrics.k8s.io": ("PodMetrics", "metrics.k8s.io", "v1beta1", True, ("get", "list")),
    "grpcroutes.gateway.networking.k8s.io": ("GRPCRoute", "gateway.networking.k8s.io", "v1", True, _RW),
}


class FakeApiServer:
    """In-memory Kubernetes API server behind the reader's `ApiTransport` interface.

    Answers `/version`, API discovery (aggregated, or one document per group version when
    `aggregated` is False), the kube-system Namespace, and list requests over `objects`.
    Like a real API server, list responses omit `apiVersion` and `kind` on each item and
    honour `limit` / `continue`. Tests mutate `objects`, `forbidden`, and `unreachable`
    between reads, and inspect `requests` to see exactly what the reader asked for.
    """

    def __init__(
        self,
        objects: list[dict[str, Any]],
        *,
        extra_types: dict[str, tuple[str, str, str, bool, tuple[str, ...]]] | None = None,
        aggregated: bool = True,
        server_version: dict[str, Any] | None = None,
        kube_system_uid: str = "kube-system-uid-fake",
    ):
        self.objects = objects
        self.types: dict[str, tuple[str, str, str, bool, tuple[str, ...]]] = {
            name: (kind, group, api_version.rpartition("/")[2], namespaced, _RW)
            for name, (kind, group, api_version, namespaced) in FAKE_API_RESOURCES.items()
        }
        self.types.update(EXTRA_FAKE_API_TYPES)
        self.types.update(extra_types or {})
        self.aggregated = aggregated
        self.server_version = server_version or {
            "major": "1",
            "minor": "34",
            "gitVersion": "v1.34.1-gke.1000000",
            "gitCommit": "0000000000000000000000000000000000000000",
            "buildDate": "2026-10-01T00:00:00Z",
            "goVersion": "go1.24.6",
            "compiler": "gc",
            "platform": "linux/amd64",
        }
        self.kube_system_uid = kube_system_uid
        # Entries are "<resource name>" (anywhere) or "<namespace>/<resource name>".
        self.forbidden: set[str] = set()
        self.unreachable = False
        self.requests: list[str] = []
        self.opened = 0
        self.closed = 0

    # The reader calls the factory once per snapshot and closes what it returns.
    def __call__(self) -> "FakeApiServer":
        self.opened += 1
        return self

    def close(self) -> None:
        self.closed += 1

    def _by_group_version(self) -> dict[tuple[str, str], list[str]]:
        out: dict[tuple[str, str], list[str]] = {}
        for name, (_kind, group, version, _ns, _verbs) in self.types.items():
            out.setdefault((group, version), []).append(name)
        return out

    def _discovery(self, root: str, accept: str) -> dict[str, Any]:
        by_gv = self._by_group_version()
        if self.aggregated and "apidiscovery.k8s.io" in accept:
            items = []
            groups = sorted({g for g, _v in by_gv if (g == "") == (root == "/api")})
            for group in groups:
                versions = []
                for (g, version), names in sorted(by_gv.items()):
                    if g != group:
                        continue
                    versions.append(
                        {
                            "version": version,
                            "freshness": "Current",
                            "resources": [
                                {
                                    "resource": name.split(".", 1)[0],
                                    "responseKind": {"group": group, "version": version, "kind": self.types[name][0]},
                                    "scope": "Namespaced" if self.types[name][3] else "Cluster",
                                    "verbs": list(self.types[name][4]),
                                    "subresources": [{"subresource": "status", "verbs": ["get", "patch", "update"]}],
                                }
                                for name in sorted(names)
                            ],
                        }
                    )
                items.append({"metadata": {"name": group}, "versions": versions})
            return {"kind": "APIGroupDiscoveryList", "apiVersion": "apidiscovery.k8s.io/v2", "items": items}
        if root == "/api":
            return {"kind": "APIVersions", "versions": ["v1"]}
        groups = sorted({g for g, _v in by_gv if g})
        return {
            "kind": "APIGroupList",
            "apiVersion": "v1",
            "groups": [
                {
                    "name": group,
                    "versions": [{"groupVersion": f"{group}/{v}", "version": v} for g, v in sorted(by_gv) if g == group],
                    "preferredVersion": next(
                        {"groupVersion": f"{group}/{v}", "version": v} for g, v in sorted(by_gv) if g == group
                    ),
                }
                for group in groups
            ],
        }

    def _resource_list(self, group: str, version: str) -> dict[str, Any]:
        resources = []
        for name in sorted(self._by_group_version().get((group, version), [])):
            kind, _g, _v, namespaced, verbs = self.types[name]
            plural = name.split(".", 1)[0]
            resources.append({"name": plural, "namespaced": namespaced, "kind": kind, "verbs": list(verbs)})
            resources.append({"name": f"{plural}/status", "namespaced": namespaced, "kind": kind, "verbs": ["get"]})
        return {"kind": "APIResourceList", "groupVersion": f"{group}/{version}" if group else version, "resources": resources}

    def get(self, path: str, *, accept: str = "application/json") -> tuple[int, bytes]:
        self.requests.append(path)
        if self.unreachable:
            return 0, b""
        url = urllib.parse.urlsplit(path)
        query = dict(urllib.parse.parse_qsl(url.query))
        parts = [seg for seg in url.path.split("/") if seg]
        if url.path == "/version":
            return 200, json.dumps(self.server_version).encode()
        if url.path in ("/api", "/apis"):
            return 200, json.dumps(self._discovery(url.path, accept)).encode()
        if url.path == "/api/v1/namespaces/kube-system":
            ns = {"apiVersion": "v1", "kind": "Namespace", "metadata": {"name": "kube-system", "uid": self.kube_system_uid}}
            return 200, json.dumps(ns).encode()
        if parts[:1] == ["api"]:
            group, rest = "", parts[1:]
        elif parts[:1] == ["apis"] and len(parts) >= 3:
            group, rest = parts[1], parts[2:]
        else:
            return 404, json.dumps(
                {"kind": "Status", "apiVersion": "v1", "status": "Failure", "reason": "NotFound", "code": 404}
            ).encode()
        version, rest = rest[0], rest[1:]
        if not rest:
            return 200, json.dumps(self._resource_list(group, version)).encode()
        namespace = None
        if rest[0] == "namespaces" and len(rest) == 3:
            namespace, plural = rest[1], rest[2]
        else:
            plural = rest[0]
        name = f"{plural}.{group}" if group else plural
        if name not in self.types or self.types[name][2] != version:
            return 404, json.dumps(
                {"kind": "Status", "apiVersion": "v1", "status": "Failure", "reason": "NotFound", "code": 404}
            ).encode()
        scoped = f"{namespace}/{name}" if namespace else name
        if name in self.forbidden or scoped in self.forbidden:
            status = {
                "kind": "Status",
                "apiVersion": "v1",
                "metadata": {},
                "status": "Failure",
                "message": f'{plural} is forbidden: User "bench-runner@corp.example" cannot list resource "{plural}" in API group "{group}"',
                "reason": "Forbidden",
                "details": {"group": group, "kind": plural},
                "code": 403,
            }
            return 403, json.dumps(status).encode()
        kind = self.types[name][0]
        wanted = dict(pair.split("=", 1) for pair in query["labelSelector"].split(",")) if query.get("labelSelector") else {}
        matched = []
        for obj in self.objects:
            api_version = str(obj.get("apiVersion") or "")
            obj_group = api_version.rpartition("/")[0]
            if obj.get("kind") != kind or obj_group != group:
                continue
            meta = obj.get("metadata") or {}
            if namespace and meta.get("namespace") != namespace:
                continue
            labels = meta.get("labels") or {}
            if any(labels.get(k) != v for k, v in wanted.items()):
                continue
            item = copy.deepcopy(obj)
            item.pop("apiVersion", None)
            item.pop("kind", None)
            matched.append(item)
        offset = int(query.get("continue") or 0)
        limit = int(query.get("limit") or 0) or len(matched) or 1
        page = matched[offset : offset + limit]
        list_meta: dict[str, Any] = {"resourceVersion": "1000"}
        if offset + limit < len(matched):
            list_meta["continue"] = str(offset + limit)
        doc = {
            "kind": f"{kind}List",
            "apiVersion": f"{group}/{version}" if group else version,
            "metadata": list_meta,
            "items": page,
        }
        return 200, json.dumps(doc).encode()


def all_keys(node: Any) -> set[str]:
    """Every object key that appears anywhere in a JSON value."""
    out: set[str] = set()
    if isinstance(node, dict):
        for k, v in node.items():
            out.add(str(k))
            out |= all_keys(v)
    elif isinstance(node, list):
        for item in node:
            out |= all_keys(item)
    return out


def string_pointers(node: Any, wanted: str, prefix: str = "") -> list[str]:
    """JSON Pointers (RFC 6901) of every string leaf equal to `wanted`."""
    out: list[str] = []
    if isinstance(node, dict):
        for k, v in node.items():
            out.extend(string_pointers(v, wanted, f"{prefix}/{str(k).replace('~', '~0').replace('/', '~1')}"))
    elif isinstance(node, list):
        for i, item in enumerate(node):
            out.extend(string_pointers(item, wanted, f"{prefix}/{i}"))
    elif isinstance(node, str) and node == wanted:
        out.append(prefix)
    return out


def all_strings(node: Any) -> list[str]:
    """Every string leaf and every object key in a JSON value."""
    out: list[str] = []
    if isinstance(node, dict):
        for k, v in node.items():
            out.append(str(k))
            out.extend(all_strings(v))
    elif isinstance(node, list):
        for item in node:
            out.extend(all_strings(item))
    elif isinstance(node, str):
        out.append(node)
    return out


def objects_of(record: Any, kind: str, index: int = -1) -> list[dict[str, Any]]:
    """Objects of one kind present after `observations[index]`."""
    return [o for o in record.objects_at(index) if o.get("kind") == kind]
