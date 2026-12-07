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

"""Kubernetes, CRD, and runtime snapshot fixture factories across the target serving stacks.

These builders predate the native-object record. They are kept because the adversarial
near-twin corpus is defined in terms of them. `ClusterSnapshotInput` is plain test data:
`tests/test_twins_and_upstream_corpus.py` converts it into reader snapshots.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any


class ClusterRole:
    """Fixture-only labels for the clusters of a multi-cluster deployment."""

    STANDALONE = "standalone"
    CONTROL_PLANE = "control_plane"
    EXECUTION = "execution"


@dataclass
class ClusterSnapshotInput:
    """One cluster around a benchmark run, as the twin fixtures describe it."""

    cluster_id: str
    cluster_name: str | None = None
    api_server_url: str | None = None
    role: str = ClusterRole.STANDALONE
    traffic_weight_pct: float | None = None
    nodes: list[dict[str, Any]] | None = None  # None: the Node list could not be read
    pre_apply_manifests: list[dict[str, Any]] = field(default_factory=list)
    live_objects_start: list[dict[str, Any]] = field(default_factory=list)
    live_objects_end: list[dict[str, Any]] | None = None
    openai_models_probe: dict[str, Any] | None = None
    ray_dashboard_snapshot: dict[str, Any] | None = None
    host_runtime_probe: dict[str, Any] | None = None
    reachable: bool = True


BASE_MODEL = "meta-llama/Llama-3.3-70B-Instruct"
BASE_REV = "a1b2c3d4e5f6"
IMG_VLLM_A = "docker.io/vllm/vllm-openai:latest@sha256:1111aaaa1111aaaa1111aaaa1111aaaa"
IMG_VLLM_B = "docker.io/vllm/vllm-openai:latest@sha256:2222bbbb2222bbbb2222bbbb2222bbbb"
IMG_DYNAMO = "nvcr.io/nvidia/ai-dynamo/vllm-runtime:0.5.0@sha256:3333cccc3333cccc3333cccc3333cccc"
IMG_RAY = "docker.io/rayproject/ray-llm:2.46.0@sha256:4444dddd4444dddd4444dddd4444dddd"
IMG_EPP = "ghcr.io/llm-d/llm-d-inference-scheduler:0.3.0@sha256:5555eeee5555eeee5555eeee5555eeee"


def make_node(name: str, sku: str = "nvidia-h100-80gb", acc_count: int = 8, is_tpu: bool = False) -> dict[str, Any]:
    labels = {
        "kubernetes.io/hostname": name,
        "cloud.google.com/gke-tpu-accelerator" if is_tpu else "cloud.google.com/gke-accelerator": sku,
    }
    if is_tpu:
        labels["cloud.google.com/gke-tpu-topology"] = "2x4"
    else:
        labels["nvidia.com/nvlink"] = "true"
    cap_key = "google.com/tpu" if is_tpu else "nvidia.com/gpu"
    return {
        "apiVersion": "v1",
        "kind": "Node",
        "metadata": {"name": name, "uid": f"node-uid-{name}", "labels": labels},
        "status": {"capacity": {cap_key: str(acc_count)}},
    }


def make_pod(
    name: str,
    uid: str,
    namespace: str,
    image: str,
    *,
    owner: tuple[str, str, str] | None = None,
    labels: dict[str, str] | None = None,
    args: list[str] | None = None,
    env: list[dict[str, str]] | None = None,
    gpu_count: int = 8,
    tpu_count: int = 0,
    extra_containers: list[dict[str, Any]] | None = None,
    managed_fields: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    res_limits = {"google.com/tpu": str(tpu_count)} if tpu_count else ({"nvidia.com/gpu": str(gpu_count)} if gpu_count else {})
    main_c = {
        "name": "server",
        "image": image.split("@")[0],
        "args": args or [],
        "env": env or [],
        "resources": {"limits": res_limits, "requests": res_limits},
    }
    containers = [main_c] + (extra_containers or [])
    statuses = [{"name": "server", "imageID": image}]
    for ec in extra_containers or []:
        statuses.append({"name": ec["name"], "imageID": ec["image"]})

    meta: dict[str, Any] = {
        "name": name,
        "namespace": namespace,
        "uid": uid,
        "resourceVersion": "1001",
        "creationTimestamp": "2026-11-30T10:00:00Z",
        "labels": labels or {},
    }
    if owner:
        meta["ownerReferences"] = [{"apiVersion": owner[0], "kind": owner[1], "name": "parent", "uid": owner[2]}]
    if managed_fields:
        meta["managedFields"] = managed_fields
    return {
        "apiVersion": "v1",
        "kind": "Pod",
        "metadata": meta,
        "spec": {"nodeName": "gke-pool-node-01", "containers": containers},
        "status": {"podIP": "10.128.0.15", "containerStatuses": statuses},
    }


def build_single_node(
    *,
    cluster_id: str = "uid-cluster-a",
    namespace: str = "bench-ns",
    release: str = "vllm-run",
    image: str = IMG_VLLM_A,
    model_rev: str = BASE_REV,
    sku: str = "nvidia-h100-80gb",
    is_tpu: bool = False,
    webhook_env: list[dict[str, str]] | None = None,
    host_probe: dict[str, Any] | None = None,
    rbac_denied_nodes: bool = False,
    extra_labels: dict[str, str] | None = None,
) -> list[ClusterSnapshotInput]:
    dep_uid = f"dep-{release}"
    rs_uid = f"rs-{release}"
    pod_uid = f"pod-{release}"
    base_args = [f"--model={BASE_MODEL}", f"--revision={model_rev}", "--tensor-parallel-size=8", "--max-model-len=8192"]
    lbls = {"app.kubernetes.io/name": "vllm"}
    if extra_labels:
        lbls.update(extra_labels)

    pre_pod = make_pod(
        f"{release}-pod-0",
        pod_uid,
        namespace,
        image,
        owner=("apps/v1", "ReplicaSet", rs_uid),
        labels=lbls,
        args=base_args,
        env=[],
        gpu_count=0 if is_tpu else 8,
        tpu_count=8 if is_tpu else 0,
    )
    live_pod = copy.deepcopy(pre_pod)
    if webhook_env:
        live_pod["spec"]["containers"][0]["env"] = webhook_env
        live_pod["metadata"]["managedFields"] = [
            {
                "manager": "kubectl-client-side-apply",
                "fieldsV1": {"f:spec": {"f:containers": {'k:{"name":"server"}': {"f:env": {}}}}},
            }
        ]

    dep = {
        "apiVersion": "apps/v1",
        "kind": "Deployment",
        "metadata": {"name": release, "namespace": namespace, "uid": dep_uid, "labels": lbls},
        "spec": {"replicas": 1},
    }
    rs = {
        "apiVersion": "apps/v1",
        "kind": "ReplicaSet",
        "metadata": {
            "name": f"{release}-rs",
            "namespace": namespace,
            "uid": rs_uid,
            "ownerReferences": [{"apiVersion": "apps/v1", "kind": "Deployment", "name": release, "uid": dep_uid}],
        },
        "spec": {"replicas": 1},
    }
    nodes = None if rbac_denied_nodes else [make_node(f"{cluster_id}-n0", sku=sku, acc_count=8, is_tpu=is_tpu)]
    return [
        ClusterSnapshotInput(
            cluster_id=cluster_id,
            cluster_name=f"gke-{cluster_id}",
            api_server_url=f"https://34.10.20.30/{cluster_id}",
            nodes=nodes,
            pre_apply_manifests=[pre_pod],
            live_objects_start=[dep, rs, live_pod],
            host_runtime_probe=host_probe,
        )
    ]


def build_llmd(
    *,
    cluster_id: str = "uid-cluster-llmd",
    namespace: str = "llmd-ns",
    release: str = "llmd-pd",
    image: str = IMG_VLLM_A,
    dry_run_keda: bool = False,
    epp_scorer_weight: str = "prefix-cache:2.0",
    decode_start: int = 4,
    decode_end: int = 4,
    prefill_count: int = 2,
    extra_labels: dict[str, str] | None = None,
) -> list[ClusterSnapshotInput]:
    lws_p_uid = f"lws-p-{release}"
    lws_d_uid = f"lws-d-{release}"
    epp_dep_uid = f"dep-epp-{release}"

    def _build_objs(d_count: int, scaled: bool = False) -> list[dict[str, Any]]:
        objs: list[dict[str, Any]] = [
            {
                "apiVersion": "gateway.networking.k8s.io/v1",
                "kind": "Gateway",
                "metadata": {"name": f"{release}-gw", "namespace": namespace, "uid": f"gw-{release}"},
                "spec": {"gatewayClassName": "gke-l7-rilb"},
            },
            {
                "apiVersion": "inference.networking.x-k8s.io/v1alpha2",
                "kind": "InferencePool",
                "metadata": {"name": f"{release}-pool", "namespace": namespace, "uid": f"pool-{release}"},
                "spec": {"targetPortNumber": 8000},
            },
            {
                "apiVersion": "keda.sh/v1alpha1",
                "kind": "ScaledObject",
                "metadata": {"name": f"{release}-keda", "namespace": namespace, "uid": f"keda-{release}"},
                "spec": {"dryRun": dry_run_keda, "minReplicaCount": 2, "maxReplicaCount": 8},
            },
            {
                "apiVersion": "v1",
                "kind": "ConfigMap",
                "metadata": {"name": f"{release}-epp-config", "namespace": namespace, "uid": f"cm-{release}"},
                "data": {"epp_scorer_weights": epp_scorer_weight},
            },
            {
                "apiVersion": "leaderworkerset.x-k8s.io/v1",
                "kind": "LeaderWorkerSet",
                "metadata": {
                    "name": f"{release}-prefill",
                    "namespace": namespace,
                    "uid": lws_p_uid,
                    "labels": {"llm-d.ai/role": "prefill", **(extra_labels or {})},
                },
                "spec": {"replicas": prefill_count},
            },
            {
                "apiVersion": "leaderworkerset.x-k8s.io/v1",
                "kind": "LeaderWorkerSet",
                "metadata": {
                    "name": f"{release}-decode",
                    "namespace": namespace,
                    "uid": lws_d_uid,
                    "labels": {"llm-d.ai/role": "decode", **(extra_labels or {})},
                    "managedFields": (
                        [{"manager": "keda-operator", "subresource": "scale", "fieldsV1": {"f:spec": {"f:replicas": {}}}}]
                        if scaled
                        else []
                    ),
                },
                "spec": {"replicas": d_count},
            },
            {
                "apiVersion": "apps/v1",
                "kind": "Deployment",
                "metadata": {
                    "name": f"{release}-epp",
                    "namespace": namespace,
                    "uid": epp_dep_uid,
                    "labels": {"llm-d.ai/role": "epp"},
                },
                "spec": {"replicas": 1},
            },
            make_pod(
                f"{release}-epp-0",
                f"pod-epp-{release}",
                namespace,
                IMG_EPP,
                owner=("apps/v1", "Deployment", epp_dep_uid),
                labels={"llm-d.ai/role": "epp"},
                gpu_count=0,
            ),
        ]
        for i in range(prefill_count):
            objs.append(
                make_pod(
                    f"{release}-prefill-{i}",
                    f"pod-p-{release}-{i}",
                    namespace,
                    image,
                    owner=("leaderworkerset.x-k8s.io/v1", "LeaderWorkerSet", lws_p_uid),
                    labels={"llm-d.ai/role": "prefill", **(extra_labels or {})},
                    args=[f"--model={BASE_MODEL}", f"--revision={BASE_REV}", "--tensor-parallel-size=4"],
                    gpu_count=4,
                )
            )
        for i in range(d_count):
            objs.append(
                make_pod(
                    f"{release}-decode-{i}",
                    f"pod-d-{release}-{i}",
                    namespace,
                    image,
                    owner=("leaderworkerset.x-k8s.io/v1", "LeaderWorkerSet", lws_d_uid),
                    labels={"llm-d.ai/role": "decode", **(extra_labels or {})},
                    args=[f"--model={BASE_MODEL}", f"--revision={BASE_REV}", "--tensor-parallel-size=2"],
                    gpu_count=2,
                )
            )
        return objs

    return [
        ClusterSnapshotInput(
            cluster_id=cluster_id,
            nodes=[make_node(f"{cluster_id}-n0", acc_count=8), make_node(f"{cluster_id}-n1", acc_count=8)],
            live_objects_start=_build_objs(decode_start, scaled=False),
            live_objects_end=_build_objs(decode_end, scaled=(decode_end != decode_start)),
        )
    ]


def build_dynamo(
    *,
    cluster_id: str = "uid-cluster-dyn",
    namespace: str = "dynamo-ns",
    release: str = "dyn-llama",
    workload_provider: str = "component",  # component | grove | disaggregatedset
    prefill_start: int = 2,
    decode_start: int = 4,
    prefill_end: int = 2,
    decode_end: int = 4,
    lora_name: str | None = None,
    extra_labels: dict[str, str] | None = None,
) -> list[ClusterSnapshotInput]:
    dgd_uid = f"dgd-{release}"

    def _build_objs(p_rep: int, d_rep: int, mutated: bool = False) -> list[dict[str, Any]]:
        dgd = {
            "apiVersion": "nvidia.com/v1beta1",
            "kind": "DynamoGraphDeployment",
            "metadata": {
                "name": release,
                "namespace": namespace,
                "uid": dgd_uid,
                "annotations": {"nvidia.com/workload-provider": workload_provider},
                "labels": extra_labels or {},
                "managedFields": (
                    [
                        {
                            "manager": "dynamo-dgdsa-controller",
                            "subresource": "scale",
                            "fieldsV1": {"f:spec": {"f:components": {}}},
                        }
                    ]
                    if mutated
                    else []
                ),
            },
            "spec": {
                "discoveryBackend": "nats-etcd",
                "natsUrl": "nats://internal-nats.dynamo-sys.svc:4222",
                "dra": {"gpusPerEngine": 2, "gpuPowerLimitWatts": 700},
                "components": {
                    "prefill": {"replicas": p_rep},
                    "decode": {"replicas": d_rep},
                },
            },
        }
        dgdsa = {
            "apiVersion": "nvidia.com/v1beta1",
            "kind": "DynamoGraphDeploymentScalingAdapter",
            "metadata": {"name": f"{release}-dgdsa", "namespace": namespace, "uid": f"dgdsa-{release}"},
            "spec": {"targetRef": {"name": release}},
        }

        objs: list[dict[str, Any]] = [dgd, dgdsa]

        if lora_name:
            objs.append(
                {
                    "apiVersion": "nvidia.com/v1beta1",
                    "kind": "DynamoModel",
                    "metadata": {"name": f"{release}-lora", "namespace": namespace, "uid": f"dm-{release}"},
                    "spec": {"modelType": "lora", "baseModelName": BASE_MODEL, "loraAdapterName": lora_name},
                }
            )

        # Build the exact workload-provider intermediate chain to test bottom-up ownerReferences walking!
        if workload_provider == "component":
            p_mid_uid, d_mid_uid = f"dcd-p-{release}", f"dcd-d-{release}"
            objs.extend(
                [
                    {
                        "apiVersion": "nvidia.com/v1beta1",
                        "kind": "DynamoComponentDeployment",
                        "metadata": {
                            "name": f"{release}-prefill",
                            "namespace": namespace,
                            "uid": p_mid_uid,
                            "ownerReferences": [
                                {
                                    "apiVersion": "nvidia.com/v1beta1",
                                    "kind": "DynamoGraphDeployment",
                                    "name": release,
                                    "uid": dgd_uid,
                                }
                            ],
                        },
                    },
                    {
                        "apiVersion": "nvidia.com/v1beta1",
                        "kind": "DynamoComponentDeployment",
                        "metadata": {
                            "name": f"{release}-decode",
                            "namespace": namespace,
                            "uid": d_mid_uid,
                            "ownerReferences": [
                                {
                                    "apiVersion": "nvidia.com/v1beta1",
                                    "kind": "DynamoGraphDeployment",
                                    "name": release,
                                    "uid": dgd_uid,
                                }
                            ],
                        },
                    },
                ]
            )
            p_owner = ("nvidia.com/v1beta1", "DynamoComponentDeployment", p_mid_uid)
            d_owner = ("nvidia.com/v1beta1", "DynamoComponentDeployment", d_mid_uid)
        elif workload_provider == "grove":
            pcs_uid, pc_p_uid, pc_d_uid = f"pcs-{release}", f"pc-p-{release}", f"pc-d-{release}"
            objs.extend(
                [
                    {
                        "apiVersion": "grove.io/v1alpha1",
                        "kind": "PodCliqueSet",
                        "metadata": {
                            "name": f"{release}-pcs",
                            "namespace": namespace,
                            "uid": pcs_uid,
                            "ownerReferences": [
                                {
                                    "apiVersion": "nvidia.com/v1beta1",
                                    "kind": "DynamoGraphDeployment",
                                    "name": release,
                                    "uid": dgd_uid,
                                }
                            ],
                        },
                    },
                    {
                        "apiVersion": "grove.io/v1alpha1",
                        "kind": "PodClique",
                        "metadata": {
                            "name": f"{release}-pc-prefill",
                            "namespace": namespace,
                            "uid": pc_p_uid,
                            "ownerReferences": [
                                {
                                    "apiVersion": "grove.io/v1alpha1",
                                    "kind": "PodCliqueSet",
                                    "name": f"{release}-pcs",
                                    "uid": pcs_uid,
                                }
                            ],
                        },
                    },
                    {
                        "apiVersion": "grove.io/v1alpha1",
                        "kind": "PodClique",
                        "metadata": {
                            "name": f"{release}-pc-decode",
                            "namespace": namespace,
                            "uid": pc_d_uid,
                            "ownerReferences": [
                                {
                                    "apiVersion": "grove.io/v1alpha1",
                                    "kind": "PodCliqueSet",
                                    "name": f"{release}-pcs",
                                    "uid": pcs_uid,
                                }
                            ],
                        },
                    },
                ]
            )
            p_owner = ("grove.io/v1alpha1", "PodClique", pc_p_uid)
            d_owner = ("grove.io/v1alpha1", "PodClique", pc_d_uid)
        else:
            ds_uid = f"ds-{release}"
            objs.append(
                {
                    "apiVersion": "nvidia.com/v1beta1",
                    "kind": "DisaggregatedSet",
                    "metadata": {
                        "name": f"{release}-disagg",
                        "namespace": namespace,
                        "uid": ds_uid,
                        "ownerReferences": [
                            {
                                "apiVersion": "nvidia.com/v1beta1",
                                "kind": "DynamoGraphDeployment",
                                "name": release,
                                "uid": dgd_uid,
                            }
                        ],
                    },
                }
            )
            p_owner = ("nvidia.com/v1beta1", "DisaggregatedSet", ds_uid)
            d_owner = ("nvidia.com/v1beta1", "DisaggregatedSet", ds_uid)

        for i in range(p_rep):
            objs.append(
                make_pod(
                    f"{release}-prefill-{i}",
                    f"pod-p-{release}-{i}",
                    namespace,
                    IMG_DYNAMO,
                    owner=p_owner,
                    labels={"nvidia.com/dynamo-component-type": "prefill", **(extra_labels or {})},
                    args=[f"--model={BASE_MODEL}", f"--revision={BASE_REV}", "--tensor-parallel-size=2"],
                    gpu_count=2,
                )
            )
        for i in range(d_rep):
            objs.append(
                make_pod(
                    f"{release}-decode-{i}",
                    f"pod-d-{release}-{i}",
                    namespace,
                    IMG_DYNAMO,
                    owner=d_owner,
                    labels={"nvidia.com/dynamo-component-type": "decode", **(extra_labels or {})},
                    args=[f"--model={BASE_MODEL}", f"--revision={BASE_REV}", "--tensor-parallel-size=2"],
                    gpu_count=2,
                )
            )
        return objs

    return [
        ClusterSnapshotInput(
            cluster_id=cluster_id,
            nodes=[make_node(f"{cluster_id}-n0", acc_count=8), make_node(f"{cluster_id}-n1", acc_count=8)],
            live_objects_start=_build_objs(prefill_start, decode_start, mutated=False),
            live_objects_end=_build_objs(
                prefill_end, decode_end, mutated=(prefill_end != prefill_start or decode_end != decode_start)
            ),
        )
    ]


def build_ray_serve(
    *,
    cluster_id: str = "uid-cluster-ray",
    namespace: str = "ray-ns",
    release: str = "ray-llm",
    bare_ray_cluster: bool = False,
    dashboard_reachable: bool = True,
    out_of_band_max_ongoing: int | None = None,
    runtime_env_pip: list[str] | None = None,
    extra_labels: dict[str, str] | None = None,
) -> list[ClusterSnapshotInput]:
    rs_uid = f"rs-{release}"
    rc_uid = f"rc-{release}"

    serve_cfg_yaml = f"""
applications:
  - name: llm_app
    import_path: ray.serve.llm:build_openai_app
    args:
      llm_configs:
        - model_loading_config:
            model_id: {BASE_MODEL}
          engine_kwargs:
            tensor_parallel_size: 4
    deployments:
      - name: LLMServer
        num_replicas: 2
        max_ongoing_requests: 64
"""
    objs: list[dict[str, Any]] = []
    rc_owner = None
    if not bare_ray_cluster:
        objs.append(
            {
                "apiVersion": "ray.io/v1",
                "kind": "RayService",
                "metadata": {"name": release, "namespace": namespace, "uid": rs_uid, "labels": extra_labels or {}},
                "spec": {"serveConfigV2": serve_cfg_yaml},
            }
        )
        rc_owner = [{"apiVersion": "ray.io/v1", "kind": "RayService", "name": release, "uid": rs_uid}]

    rc_meta: dict[str, Any] = {"name": f"{release}-rc", "namespace": namespace, "uid": rc_uid, "labels": extra_labels or {}}
    if rc_owner:
        rc_meta["ownerReferences"] = rc_owner
    objs.append(
        {"apiVersion": "ray.io/v1", "kind": "RayCluster", "metadata": rc_meta, "spec": {"workerGroupSpecs": [{"replicas": 2}]}}
    )

    # Raw Pods owned directly by RayCluster (NO Deployment/ReplicaSet!).
    objs.append(
        make_pod(
            f"{release}-head-0",
            f"pod-head-{release}",
            namespace,
            IMG_RAY,
            owner=("ray.io/v1", "RayCluster", rc_uid),
            labels={"ray.io/node-type": "head", **(extra_labels or {})},
            gpu_count=0,
        )
    )
    for i in range(2):
        objs.append(
            make_pod(
                f"{release}-worker-{i}",
                f"pod-w-{release}-{i}",
                namespace,
                IMG_RAY,
                owner=("ray.io/v1", "RayCluster", rc_uid),
                labels={"ray.io/node-type": "worker", **(extra_labels or {})},
                gpu_count=4,
            )
        )

    dashboard = None
    if dashboard_reachable:
        live_max = out_of_band_max_ongoing if out_of_band_max_ongoing is not None else 64
        app_entry: dict[str, Any] = {
            "model_id": BASE_MODEL,
            "tensor_parallel_size": 4,
            "deployments": {"LLMServer": {"num_replicas": 2, "max_ongoing_requests": live_max}},
        }
        if runtime_env_pip:
            app_entry["runtime_env"] = {"pip": runtime_env_pip}
        dashboard = {
            "dashboard_url": "http://10.128.9.9:8265",
            "applications": {"llm_app": app_entry},
        }

    return [
        ClusterSnapshotInput(
            cluster_id=cluster_id,
            nodes=[make_node(f"{cluster_id}-n0", acc_count=8)],
            live_objects_start=objs,
            openai_models_probe={"data": [{"id": BASE_MODEL, "revision": BASE_REV}]},
            ray_dashboard_snapshot=dashboard,
        )
    ]


def build_multi_cluster_llmd(
    *,
    hub_id: str = "uid-hub",
    worker1_id: str = "uid-w1",
    worker2_id: str = "uid-w2",
    worker2_reachable: bool = True,
    karmada_override_image: str = IMG_VLLM_B,
) -> list[ClusterSnapshotInput]:
    hub_override = {
        "apiVersion": "policy.karmada.io/v1alpha1",
        "kind": "OverridePolicy",
        "metadata": {"name": "override-w2", "namespace": "mc-ns", "uid": "op-1"},
        "spec": {
            "overrideRules": [
                {"overriders": {"imageOverrider": [{"predicate": "worker2", "newImage": karmada_override_image}]}}
            ]
        },
    }
    w1 = build_llmd(cluster_id=worker1_id, namespace="mc-ns", release="mc-llmd", image=IMG_VLLM_A)[0]
    w1.role = ClusterRole.EXECUTION
    w1.traffic_weight_pct = 50.0
    w2 = build_llmd(cluster_id=worker2_id, namespace="mc-ns", release="mc-llmd", image=karmada_override_image)[0]
    w2.role = ClusterRole.EXECUTION
    w2.traffic_weight_pct = 50.0
    w2.reachable = worker2_reachable

    hub = ClusterSnapshotInput(
        cluster_id=hub_id,
        role=ClusterRole.CONTROL_PLANE,
        nodes=[],
        live_objects_start=[hub_override],
    )
    return [hub, w1, w2]


def build_kserve(
    *,
    cluster_id: str = "uid-cluster-kserve",
    namespace: str = "kserve-ns",
    release: str = "kserve-llama",
    extra_labels: dict[str, str] | None = None,
) -> list[ClusterSnapshotInput]:
    isvc_uid = f"isvc-{release}"
    pod = make_pod(
        f"{release}-decode-0",
        f"pod-{release}",
        namespace,
        IMG_VLLM_A,
        owner=("serving.kserve.io/v1alpha1", "LLMInferenceService", isvc_uid),
        labels={"serving.kserve.io/inferenceservice": release, **(extra_labels or {})},
        args=[f"--model={BASE_MODEL}", f"--revision={BASE_REV}", "--tensor-parallel-size=8"],
        gpu_count=8,
    )
    isvc = {
        "apiVersion": "serving.kserve.io/v1alpha1",
        "kind": "LLMInferenceService",
        "metadata": {"name": release, "namespace": namespace, "uid": isvc_uid},
        "spec": {"model": {"uri": f"hf://{BASE_MODEL}"}},
    }
    return [ClusterSnapshotInput(cluster_id=cluster_id, nodes=[make_node(f"{cluster_id}-n0")], live_objects_start=[isvc, pod])]


def build_aibrix(
    *,
    cluster_id: str = "uid-cluster-aibrix",
    namespace: str = "aibrix-ns",
    release: str = "aibrix-llama",
) -> list[ClusterSnapshotInput]:
    ss_uid = f"ss-{release}"
    rs_uid = f"roleset-{release}"
    pod = make_pod(
        f"{release}-decode-0",
        f"pod-{release}",
        namespace,
        IMG_VLLM_A,
        owner=("orchestration.aibrix.ai/v1alpha1", "RoleSet", rs_uid),
        labels={"model.aibrix.ai/name": BASE_MODEL},
        args=[f"--model={BASE_MODEL}", f"--revision={BASE_REV}", "--tensor-parallel-size=8"],
        gpu_count=8,
    )
    roleset = {
        "apiVersion": "orchestration.aibrix.ai/v1alpha1",
        "kind": "RoleSet",
        "metadata": {
            "name": f"{release}-rs",
            "namespace": namespace,
            "uid": rs_uid,
            "ownerReferences": [
                {"apiVersion": "orchestration.aibrix.ai/v1alpha1", "kind": "StormService", "name": release, "uid": ss_uid}
            ],
        },
    }
    storm = {
        "apiVersion": "orchestration.aibrix.ai/v1alpha1",
        "kind": "StormService",
        "metadata": {"name": release, "namespace": namespace, "uid": ss_uid},
    }
    return [
        ClusterSnapshotInput(
            cluster_id=cluster_id, nodes=[make_node(f"{cluster_id}-n0")], live_objects_start=[storm, roleset, pod]
        )
    ]


def build_unknown_future_stack(
    *,
    cluster_id: str = "uid-cluster-future",
    namespace: str = "future-ns",
    release: str = "future-stack-x",
    extra_labels: dict[str, str] | None = None,
) -> list[ClusterSnapshotInput]:
    """Brand-new CRD with ZERO Tier 1 YAML and ZERO Tier 2 plugin: tests Tier 0 generic fallback!"""
    root_uid = f"future-{release}"
    pod = make_pod(
        f"{release}-pod-0",
        f"pod-{release}",
        namespace,
        IMG_VLLM_A,
        owner=("future.ai/v1alpha1", "FutureServingCluster", root_uid),
        labels=extra_labels or {},
        args=["--tensor-parallel-size=8"],
        gpu_count=8,
    )
    crd = {
        "apiVersion": "future.ai/v1alpha1",
        "kind": "FutureServingCluster",
        "metadata": {"name": release, "namespace": namespace, "uid": root_uid},
        "spec": {"customField": "enabled"},
    }
    return [
        ClusterSnapshotInput(
            cluster_id=cluster_id,
            nodes=[make_node(f"{cluster_id}-n0")],
            live_objects_start=[crd, pod],
            openai_models_probe={"data": [{"id": BASE_MODEL, "revision": BASE_REV}]},
        )
    ]


def clone_into_different_cluster(
    inputs: list[ClusterSnapshotInput],
    suffix: str = "clone-cluster-z",
    private_registry_prefix: str = "us-docker.pkg.dev/gcp-proj-999111/",
) -> list[ClusterSnapshotInput]:
    """Clone any stack into a totally different cluster UID, namespace, names, UIDs, IPs, and private registry!"""
    cloned: list[ClusterSnapshotInput] = []

    def _rewrite_objs(objs: list[dict[str, Any]], ns_suffix: str) -> list[dict[str, Any]]:
        out = copy.deepcopy(objs)
        for o in out:
            m = o.get("metadata") or {}
            if "namespace" in m and m["namespace"]:
                m["namespace"] = f"{m['namespace']}-{ns_suffix}"
            if "name" in m:
                m["name"] = f"{m['name']}-{ns_suffix}"
            if "uid" in m:
                m["uid"] = f"{m['uid']}-{ns_suffix}"
            for oref in m.get("ownerReferences") or []:
                if "uid" in oref:
                    oref["uid"] = f"{oref['uid']}-{ns_suffix}"
            # Add benign org-specific noise labels that MUST NOT break comparability!
            lbls = m.setdefault("labels", {})
            lbls["internal.corp/cost-center"] = f"cc-{ns_suffix}"
            lbls["internal.corp/owner"] = "team-other"
            # Rewrite registry prefix while keeping identical @sha256 digest!
            for st in (o.get("status") or {}).get("containerStatuses") or []:
                img_id = str(st.get("imageID", ""))
                if "@sha256:" in img_id:
                    digest = img_id.split("@sha256:", 1)[1]
                    st["imageID"] = f"{private_registry_prefix}mirror-img@sha256:{digest}"
        return out

    for idx, cin in enumerate(inputs):
        c2 = copy.deepcopy(cin)
        c2.cluster_id = f"{cin.cluster_id}-{suffix}-{idx}"
        c2.cluster_name = f"prod-other-{suffix}-{idx}"
        c2.api_server_url = f"https://10.200.{idx}.1:443"
        c2.pre_apply_manifests = _rewrite_objs(cin.pre_apply_manifests, suffix)
        c2.live_objects_start = _rewrite_objs(cin.live_objects_start, suffix)
        if cin.live_objects_end is not None:
            c2.live_objects_end = _rewrite_objs(cin.live_objects_end, suffix)
        if c2.nodes:
            for n in c2.nodes:
                n["metadata"]["name"] = f"{n['metadata']['name']}-{suffix}"
                n["metadata"]["labels"]["kubernetes.io/hostname"] = n["metadata"]["name"]
        cloned.append(c2)
    return cloned
