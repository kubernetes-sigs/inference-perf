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

"""Turn verbatim upstream manifests into the live objects a cluster would hold.

Upstream repository YAML is authoring-time desired state. `simulate_reconciler()` stamps
the child Pods (with ownerReferences) that each controller would create from the CR's own
pod template, without editing the YAML files on disk. See upstream_manifests/CITATIONS.md.
"""

from __future__ import annotations

import copy
import hashlib
from pathlib import Path
from typing import Any

import yaml

from tests.fixtures import ClusterSnapshotInput, make_node

UPSTREAM_DIR = Path(__file__).parent / "upstream_manifests"


def load_docs(filename: str) -> list[dict[str, Any]]:
    raw = (UPSTREAM_DIR / filename).read_text()
    return [d for d in yaml.safe_load_all(raw) if isinstance(d, dict)]


def _stamp_pod(
    name: str,
    uid: str,
    namespace: str,
    owner: dict[str, Any],
    pod_spec: dict[str, Any],
    labels: dict[str, str] | None = None,
    annotations: dict[str, str] | None = None,
) -> dict[str, Any]:
    spec = copy.deepcopy(pod_spec)
    containers = spec.get("containers") or []
    statuses = []
    for c in containers:
        img = str(c.get("image") or "unknown:latest")
        # Simulate containerd resolving immutable imageID digest from the container image ref.
        fake_sha = hashlib.sha256(img.encode("utf-8")).hexdigest()
        statuses.append({"name": c.get("name", "main"), "imageID": f"{img}@sha256:{fake_sha}"})
    return {
        "apiVersion": "v1",
        "kind": "Pod",
        "metadata": {
            "name": name,
            "namespace": namespace,
            "uid": uid,
            "labels": copy.deepcopy(labels or {}),
            "annotations": copy.deepcopy(annotations or {}),
            "ownerReferences": [
                {
                    "apiVersion": owner.get("apiVersion", "v1"),
                    "kind": owner.get("kind", "Unknown"),
                    "name": owner.get("metadata", {}).get("name", "parent"),
                    "uid": owner["metadata"]["uid"],
                }
            ],
        },
        "spec": spec,
        "status": {"containerStatuses": statuses},
    }


def simulate_reconciler(
    filename: str,
    *,
    cluster_id: str,
    extra_docs: list[dict[str, Any]] | None = None,
    ray_dashboard: dict[str, Any] | None = None,
    openai_probe: dict[str, Any] | None = None,
    sku: str = "nvidia-h100-80gb",
) -> list[ClusterSnapshotInput]:
    """Load verbatim upstream YAML and stamp realistic Pods + ownerReferences from its templates."""
    docs = load_docs(filename) + copy.deepcopy(extra_docs or [])
    namespace = "upstream-ns"
    live: list[dict[str, Any]] = []

    for idx, doc in enumerate(docs):
        d = copy.deepcopy(doc)
        meta = d.setdefault("metadata", {})
        ns = meta.get("namespace") or namespace
        meta["namespace"] = ns
        meta.setdefault("uid", f"uid-{filename}-{idx}")
        live.append(d)

        kind = d.get("kind")
        spec = d.get("spec") or {}

        # 1. DynamoGraphDeployment (real v1beta1 spec.components list!)
        if kind == "DynamoGraphDeployment":
            comps = spec.get("components")
            if isinstance(comps, list):
                for c_idx, comp in enumerate(comps):
                    cname = str(comp.get("name", f"comp-{c_idx}"))
                    ctype = str(comp.get("type", cname)).lower()
                    replicas = int(comp.get("replicas", 1))
                    pt = (comp.get("podTemplate") or {}).get("spec") or {}
                    for r in range(replicas):
                        live.append(
                            _stamp_pod(
                                f"{meta['name']}-{cname.lower()}-{r}",
                                f"pod-{filename}-{c_idx}-{r}",
                                ns,
                                d,
                                pt,
                                labels={"nvidia.com/dynamo-component-type": ctype},
                            )
                        )

        # 2. Grove PodCliqueSet (real Dynamo grove operator output!)
        elif kind == "PodCliqueSet":
            cliques = (spec.get("template") or {}).get("cliques") or []
            for c_idx, clq in enumerate(cliques):
                cname = str(clq.get("name", f"clique-{c_idx}"))
                ps = (clq.get("spec") or {}).get("podSpec") or {}
                live.append(
                    _stamp_pod(
                        f"{meta['name']}-{cname}-0",
                        f"pod-{filename}-clq-{c_idx}",
                        ns,
                        d,
                        ps,
                        labels=clq.get("labels") or {},
                        annotations=clq.get("annotations") or {},
                    )
                )

        # 3. RayService (real KubeRay rayClusterConfig!)
        elif kind == "RayService":
            rc_cfg = spec.get("rayClusterConfig") or {}
            rc_uid = f"rc-{filename}-{idx}"
            rc_obj = {
                "apiVersion": "ray.io/v1",
                "kind": "RayCluster",
                "metadata": {
                    "name": f"{meta['name']}-rc",
                    "namespace": ns,
                    "uid": rc_uid,
                    "ownerReferences": [
                        {"apiVersion": d["apiVersion"], "kind": "RayService", "name": meta["name"], "uid": meta["uid"]}
                    ],
                },
                "spec": rc_cfg,
            }
            live.append(rc_obj)
            head_tpl = (rc_cfg.get("headGroupSpec") or {}).get("template") or {}
            live.append(
                _stamp_pod(
                    f"{meta['name']}-head-0",
                    f"pod-{filename}-head",
                    ns,
                    rc_obj,
                    head_tpl.get("spec") or {},
                    labels={"ray.io/node-type": "head"},
                )
            )
            for wg_idx, wg in enumerate(rc_cfg.get("workerGroupSpecs") or []):
                w_reps = int(wg.get("replicas", 1))
                w_tpl = wg.get("template") or {}
                for r in range(w_reps):
                    live.append(
                        _stamp_pod(
                            f"{meta['name']}-worker-{wg_idx}-{r}",
                            f"pod-{filename}-w-{wg_idx}-{r}",
                            ns,
                            rc_obj,
                            w_tpl.get("spec") or {},
                            labels={"ray.io/node-type": "worker"},
                        )
                    )

        # 4. AIBrix StormService (real spec.template.spec.roles[])
        elif kind == "StormService":
            roles = ((spec.get("template") or {}).get("spec") or {}).get("roles") or []
            for r_idx, role in enumerate(roles):
                rname = str(role.get("name", f"role-{r_idx}"))
                reps = int(role.get("replicas", 1))
                tpl = role.get("template") or {}
                tmeta = tpl.get("metadata") or {}
                for i in range(reps):
                    live.append(
                        _stamp_pod(
                            f"{meta['name']}-{rname}-{i}",
                            f"pod-{filename}-{r_idx}-{i}",
                            ns,
                            d,
                            tpl.get("spec") or {},
                            labels=tmeta.get("labels") or {},
                            annotations=tmeta.get("annotations") or {},
                        )
                    )

        # 5. Deployment (real llm-d rendered prefill/decode Deployments!)
        elif kind == "Deployment":
            reps = int(spec.get("replicas", 1))
            tpl = spec.get("template") or {}
            tmeta = tpl.get("metadata") or {}
            for i in range(reps):
                live.append(
                    _stamp_pod(
                        f"{meta['name']}-pod-{i}",
                        f"pod-{filename}-{idx}-{i}",
                        ns,
                        d,
                        tpl.get("spec") or {},
                        labels=tmeta.get("labels") or meta.get("labels") or {},
                        annotations=tmeta.get("annotations") or {},
                    )
                )

        # 6. KServe LLMInferenceService (real v1alpha2 spec.template + spec.prefill)
        elif kind == "LLMInferenceService":
            d_reps = int(spec.get("replicas", 1))
            for i in range(d_reps):
                live.append(
                    _stamp_pod(
                        f"{meta['name']}-decode-{i}",
                        f"pod-{filename}-d-{i}",
                        ns,
                        d,
                        spec.get("template") or {},
                        labels={"serving.kserve.io/inferenceservice": meta["name"]},
                    )
                )
            if "prefill" in spec:
                p_reps = int(spec["prefill"].get("replicas", 1))
                for i in range(p_reps):
                    live.append(
                        _stamp_pod(
                            f"{meta['name']}-prefill-{i}",
                            f"pod-{filename}-p-{i}",
                            ns,
                            d,
                            spec["prefill"].get("template") or {},
                            labels={"serving.kserve.io/inferenceservice": meta["name"]},
                        )
                    )

        # 7. OME InferenceService (ome.io/v1beta1)
        elif kind == "InferenceService" and str(d.get("apiVersion", "")).startswith("ome.io/"):
            e_reps = int((spec.get("engine") or {}).get("minReplicas", 1))
            for i in range(e_reps):
                live.append(
                    _stamp_pod(
                        f"{meta['name']}-engine-{i}",
                        f"pod-{filename}-eng-{i}",
                        ns,
                        d,
                        {
                            "containers": [
                                {
                                    "name": "ome-container",
                                    "image": "lmsysorg/sglang:v0.4.6",
                                    "resources": {"limits": {"nvidia.com/gpu": "8"}},
                                }
                            ]
                        },
                        labels={"ome.io/inferenceservice": meta["name"]},
                    )
                )

        # 8. Kubernetes SIGs DisaggregatedSet (disaggregatedset.x-k8s.io/v1)
        elif kind == "DisaggregatedSet":
            for r_idx, role in enumerate(spec.get("roles") or []):
                rname = str(role.get("name", f"role-{r_idx}"))
                wt = ((role.get("spec") or {}).get("leaderWorkerTemplate") or {}).get("workerTemplate") or {}
                live.append(
                    _stamp_pod(
                        f"{meta['name']}-{rname}-0",
                        f"pod-{filename}-{r_idx}",
                        ns,
                        d,
                        wt.get("spec") or {},
                        labels=(wt.get("metadata") or {}).get("labels") or {},
                    )
                )

        # 9. Kubernetes SIGs LeaderWorkerSet (leaderworkerset.x-k8s.io/v1)
        elif kind == "LeaderWorkerSet":
            lwt = spec.get("leaderWorkerTemplate") or {}
            lt = lwt.get("leaderTemplate") or {}
            wt = lwt.get("workerTemplate") or {}
            if lt:
                live.append(
                    _stamp_pod(
                        f"{meta['name']}-leader-0",
                        f"pod-{filename}-leader",
                        ns,
                        d,
                        lt.get("spec") or {},
                        labels=(lt.get("metadata") or {}).get("labels") or {},
                    )
                )
            if wt:
                live.append(
                    _stamp_pod(
                        f"{meta['name']}-worker-0",
                        f"pod-{filename}-worker",
                        ns,
                        d,
                        wt.get("spec") or {},
                        labels=(wt.get("metadata") or {}).get("labels") or {},
                    )
                )

    return [
        ClusterSnapshotInput(
            cluster_id=cluster_id,
            nodes=[make_node(f"{cluster_id}-n0", sku=sku, acc_count=8)],
            live_objects_start=live,
            ray_dashboard_snapshot=ray_dashboard,
            openai_models_probe=openai_probe,
        )
    ]
