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

"""Anchored graph discovery, changes during a run as native WatchEvents, the Pod watch
trigger, mounted --config capture, and the consumer publication gate.
"""

from __future__ import annotations

import copy
import threading
import time
from typing import Any, Iterator

import pytest
import yaml

from stack_record import (
    PublicationPolicy,
    RawClusterSnapshot,
    TargetUnresolvedError,
    build_k8s_stack_record,
    capture,
    capture_once,
    discover_anchored_graph,
    evaluate_publication,
    object_reference,
)
from stack_record.scrub import is_withheld_token
from stack_record.watch import PodWatchController, WatchForbiddenError, WatchFrame
from tests.k8s_fixtures import (
    FakeKubectlReader,
    SequenceReader,
    all_keys,
    h100_node,
    infra_baseline,
    llmd_pd_objects,
    objects_of,
)

SERVER_VERSION = {"major": "1", "minor": "32", "gitVersion": "v1.32.2-gke.1297000", "platform": "linux/amd64"}
TARGET = "InferencePool/llm-d-prod/qwen3-pool"


def _snap(objects: list[dict[str, Any]], **kwargs: Any) -> RawClusterSnapshot:
    return RawClusterSnapshot(
        cluster_id=kwargs.pop("cluster_id", "cid-h100-prod"),
        server_version=SERVER_VERSION,
        nodes=kwargs.pop("nodes", [h100_node()]),
        objects=objects,
        **kwargs,
    )


def _rules(issues: list[Any]) -> list[str]:
    return [i.rule for i in issues]


def _by_name(objs: list[dict[str, Any]], name: str) -> dict[str, Any]:
    return next(o for o in objs if o["metadata"]["name"] == name)


def test_anchored_graph_walk_gateway_inferencepool_pd_siblings_and_endpointslice():
    """The walk resolves URL -> HTTPRoute -> InferencePool -> Decode + EPP + sibling Prefill
    + mounted ConfigMaps + HPA, handles cyclic ownerReferences, excludes unrelated Pods and
    ConfigMaps, and resolves selectorless Services via EndpointSlice.
    """
    objs = llmd_pd_objects()
    res = discover_anchored_graph(objs, target_url="https://qwen3.bench.internal/v1/chat/completions")
    assert res.anchor_resolved is True
    assert res.owner_cycles_detected >= 1

    names = {(o["kind"], o["metadata"]["name"]) for o in res.objects}
    assert ("Gateway", "llm-d-gw") in names
    assert ("HTTPRoute", "qwen3-route") in names
    assert ("InferencePool", "qwen3-pool") in names
    assert ("Pod", "qwen3-decode-0") in names
    assert ("Pod", "qwen3-prefill-0") in names  # sibling found UP to the DisaggregatedSet and DOWN again
    assert ("Pod", "qwen3-epp-0") in names
    assert ("ConfigMap", "vllm-serve-cfg") in names
    assert ("ConfigMap", "qwen3-epp-cfg") in names
    assert ("HorizontalPodAutoscaler", "qwen3-hpa") in names
    assert ("Pod", "unrelated-jupyter-0") not in names
    assert ("ConfigMap", "unrelated-harness-script") not in names
    # The URL host matches both the Gateway listener and the HTTPRoute hostname.
    assert sorted((a["kind"], a["metadata"]["name"]) for a in res.anchors) == [
        ("Gateway", "llm-d-gw"),
        ("HTTPRoute", "qwen3-route"),
    ]

    # Selectorless Service resolved via EndpointSlice (kubernetes.io/service-name label).
    selectorless_objs = [
        {
            "apiVersion": "v1",
            "kind": "Service",
            "metadata": {"name": "ext-vllm-svc", "namespace": "serving", "uid": "uid-s-1"},
            "spec": {"ports": [{"port": 8000}]},  # No spec.selector
        },
        {
            "apiVersion": "discovery.k8s.io/v1",
            "kind": "EndpointSlice",
            "metadata": {
                "name": "ext-vllm-svc-abc",
                "namespace": "serving",
                "uid": "uid-es-1",
                "labels": {"kubernetes.io/service-name": "ext-vllm-svc"},
            },
            "endpoints": [{"targetRef": {"kind": "Pod", "name": "vllm-manual-0", "namespace": "serving"}}],
        },
        {
            "apiVersion": "v1",
            "kind": "Pod",
            "metadata": {"name": "vllm-manual-0", "namespace": "serving", "uid": "uid-mpod-1"},
            "spec": {"containers": [{"name": "vllm", "image": "vllm/vllm-openai:v0.26.0"}]},
            "status": {"phase": "Running"},
        },
    ]
    es_res = discover_anchored_graph(selectorless_objs, target_url="http://ext-vllm-svc.serving.svc.cluster.local:8000")
    assert es_res.anchor_resolved is True
    es_names = {(o["kind"], o["metadata"]["name"]) for o in es_res.objects}
    assert ("EndpointSlice", "ext-vllm-svc-abc") in es_names
    assert ("Pod", "vllm-manual-0") in es_names

    # A target that matches nothing raises before a record exists. A record of unrelated
    # objects would look like a description of the benchmarked stack.
    with pytest.raises(TargetUnresolvedError):
        build_k8s_stack_record(_snap(objs), target_url="http://localhost:8000/v1/completions", scrub=True)
    with pytest.raises(TargetUnresolvedError):
        with capture(
            namespaces=["llm-d-prod"], target_ref="Service/llm-d-prod/does-not-exist", reader=SequenceReader([_snap(objs)])
        ):
            raise AssertionError("the benchmark body must not run when the target cannot be resolved")
    with pytest.raises(ValueError):
        discover_anchored_graph(objs)


def test_graph_follows_native_references_to_storage_claims_and_controller_generated_objects():
    """Edges are native reference fields, not a list of known kinds: a Pod's
    PersistentVolumeClaim and DRA ResourceClaim are included, and so is a data-plane
    Deployment that a Gateway controller generated and owns.
    """
    objs = llmd_pd_objects()
    decode = _by_name(objs, "qwen3-decode-0")
    decode["spec"]["volumes"].append({"name": "cache", "persistentVolumeClaim": {"claimName": "model-cache"}})
    decode["spec"]["resourceClaims"] = [{"name": "gpus", "resourceClaimTemplateName": "four-gpus"}]
    decode["status"]["resourceClaimStatuses"] = [{"name": "gpus", "resourceClaimName": "qwen3-decode-0-gpus-x7k2p"}]
    objs.extend(
        [
            {
                "apiVersion": "v1",
                "kind": "PersistentVolumeClaim",
                "metadata": {"name": "model-cache", "namespace": "llm-d-prod", "uid": "uid-pvc-1"},
                "spec": {
                    "storageClassName": "hyperdisk-ml",
                    "accessModes": ["ReadOnlyMany"],
                    "volumeName": "pvc-0f3a",
                    "resources": {"requests": {"storage": "500Gi"}},
                },
                "status": {"phase": "Bound", "capacity": {"storage": "500Gi"}},
            },
            {
                "apiVersion": "v1",
                "kind": "PersistentVolumeClaim",
                "metadata": {"name": "someone-elses-claim", "namespace": "llm-d-prod", "uid": "uid-pvc-2"},
                "spec": {"storageClassName": "standard-rwo"},
            },
            {
                "apiVersion": "resource.k8s.io/v1",
                "kind": "ResourceClaimTemplate",
                "metadata": {"name": "four-gpus", "namespace": "llm-d-prod", "uid": "uid-rct-1"},
                "spec": {
                    "spec": {
                        "devices": {
                            "requests": [{"name": "gpu", "exactly": {"deviceClassName": "gpu.nvidia.com", "count": 4}}]
                        }
                    }
                },
            },
            {
                "apiVersion": "resource.k8s.io/v1",
                "kind": "ResourceClaim",
                "metadata": {
                    "name": "qwen3-decode-0-gpus-x7k2p",
                    "namespace": "llm-d-prod",
                    "uid": "uid-rc-1",
                    "ownerReferences": [
                        {
                            "apiVersion": "v1",
                            "kind": "Pod",
                            "name": "qwen3-decode-0",
                            "uid": "uid-decode-pod-1",
                            "controller": True,
                        }
                    ],
                },
                "spec": {
                    "devices": {"requests": [{"name": "gpu", "exactly": {"deviceClassName": "gpu.nvidia.com", "count": 4}}]}
                },
            },
            # Data plane generated by a Gateway controller, owned by the Gateway. Its kind
            # appears nowhere in the walker.
            {
                "apiVersion": "apps/v1",
                "kind": "Deployment",
                "metadata": {
                    "name": "llm-d-gw-proxy",
                    "namespace": "gateway-system",
                    "uid": "uid-gw-dep",
                    "ownerReferences": [
                        {
                            "apiVersion": "gateway.networking.k8s.io/v1",
                            "kind": "Gateway",
                            "name": "llm-d-gw",
                            "uid": "uid-gw-1",
                            "controller": True,
                        }
                    ],
                },
                "spec": {
                    "replicas": 2,
                    "template": {"spec": {"containers": [{"name": "envoy", "image": "docker.io/envoyproxy/envoy:v1.34.1"}]}},
                },
            },
        ]
    )
    res = discover_anchored_graph(objs, target_ref=TARGET)
    names = {(o["kind"], o["metadata"]["name"]) for o in res.objects}
    assert ("PersistentVolumeClaim", "model-cache") in names
    assert ("PersistentVolumeClaim", "someone-elses-claim") not in names
    assert ("ResourceClaimTemplate", "four-gpus") in names
    assert ("ResourceClaim", "qwen3-decode-0-gpus-x7k2p") in names
    assert ("Deployment", "llm-d-gw-proxy") in names

    rec = build_k8s_stack_record(_snap(objs), target_ref=TARGET, scrub=True)
    assert rec.validate() == []
    pvc = objects_of(rec, "PersistentVolumeClaim")[0]
    pod = next(p for p in objects_of(rec, "Pod") if any(v.get("persistentVolumeClaim") for v in p["spec"].get("volumes", [])))
    # The claim is published natively and the Pod's reference to it uses the same pseudonym.
    assert pvc["spec"]["storageClassName"] == "hyperdisk-ml"
    assert pvc["spec"]["resources"] == {"requests": {"storage": "500Gi"}}
    assert pvc["status"] == {"phase": "Bound", "capacity": {"storage": "500Gi"}}
    assert pvc["spec"]["volumeName"].startswith("persistentvolume-")
    claim_volume = next(v for v in pod["spec"]["volumes"] if v.get("persistentVolumeClaim"))
    assert claim_volume["persistentVolumeClaim"]["claimName"] == pvc["metadata"]["name"]
    resource_claim = objects_of(rec, "ResourceClaim")[0]
    assert pod["status"]["resourceClaimStatuses"] == [
        {"name": "gpus", "resourceClaimName": resource_claim["metadata"]["name"]}
    ]
    assert (
        pod["spec"]["resourceClaims"][0]["resourceClaimTemplateName"]
        == objects_of(rec, "ResourceClaimTemplate")[0]["metadata"]["name"]
    )
    proxy = next(d for d in objects_of(rec, "Deployment"))
    assert proxy["spec"]["template"]["spec"]["containers"][0]["image"] == "docker.io/envoyproxy/envoy:v1.34.1"
    for raw_name in ("model-cache", "pvc-0f3a", "four-gpus", "llm-d-gw-proxy"):
        assert raw_name not in rec.model_dump_json()


def test_config_flag_configmap_prefix_envs_init_containers_and_publication_gate():
    """A mounted --config YAML is published as scrubbed text, VLLM_* prefix env vars are
    published while VLLM_API_KEY is redacted, initContainerStatuses are kept, and the
    consumer gate requires image digests and inspectable private images.
    """
    snap = _snap(llmd_pd_objects())
    rec = build_k8s_stack_record(snap, target_ref=TARGET, run_eid="blis-validation-qwen3-pd", scrub=True)

    assert rec.validate() == []
    assert evaluate_publication(rec) == []
    assert rec.validate_for_publication() == []
    assert len(rec.kubernetes.observations) == 1
    assert {ev["type"] for ev in rec.kubernetes.observations[0].events} == {"ADDED"}
    assert rec.kubernetes.observations[0].server_version == SERVER_VERSION
    assert [t["kind"] for t in rec.kubernetes.targets] == ["InferencePool"]
    assert rec.kubernetes.targets[0]["uid"] == objects_of(rec, "InferencePool")[0]["metadata"]["uid"]

    # Pod-to-Node placement stays readable through one consistent Node pseudonym.
    node_pseudonym = objects_of(rec, "Node")[0]["metadata"]["name"]
    assert node_pseudonym.startswith("node-")
    assert "gke-prod-h100-pool-01" not in rec.model_dump_json()
    pods = objects_of(rec, "Pod")
    assert len(pods) == 3
    for pod in pods:
        assert pod["spec"]["nodeName"] == node_pseudonym

    # Custom resources are identified by their own native apiVersion and kind, and versions
    # by the image the Pod resolved. Nothing is restated in a summary.
    assert objects_of(rec, "InferencePool")[0]["apiVersion"] == "inference.networking.k8s.io/v1"
    assert objects_of(rec, "DisaggregatedSet")[0]["apiVersion"] == "disaggregatedset.x-k8s.io/v1"
    epp_pod = next(p for p in pods if p["metadata"]["labels"].get("app.kubernetes.io/component") == "epp")
    assert epp_pod["status"]["containerStatuses"][0]["imageID"] == "ghcr.io/llm-d/llm-d-inference-scheduler@sha256:" + "e" * 64
    assert not (all_keys(rec.model_dump(mode="json")) & {"summary", "tool", "tool_version", "planes"})

    # Unrelated objects excluded; the --config file kept as text; a script withheld.
    cms = objects_of(rec, "ConfigMap")
    assert len(cms) == 2
    vllm_cm = next(c for c in cms if "serve.yaml" in (c.get("data") or {}))
    assert isinstance(vllm_cm["data"]["serve.yaml"], str)
    serve_cfg = yaml.safe_load(vllm_cm["data"]["serve.yaml"])
    assert serve_cfg == {
        "gpu-memory-utilization": 0.92,
        "block-size": 64,
        "enable-prefix-caching": True,
        "max-num-batched-tokens": 8192,
        "api_key": "<REDACTED_SECRET>",
    }
    assert is_withheld_token(vllm_cm["data"]["apply_patch.sh"])

    decode_pod = next(p for p in pods if p["metadata"]["labels"].get("llm-d.ai/role") == "decode")
    decode_container = decode_pod["spec"]["containers"][0]
    assert decode_container["command"] == ["vllm", "serve", "Qwen/Qwen3-32B"]
    assert decode_container["args"] == [
        "--config=/etc/vllm/serve.yaml",
        "--tensor-parallel-size=4",
        "--revision=4a9f0c1234567890abcdef1234567890abcdef12",
        "--tokenizer-revision=4a9f0c1234567890abcdef1234567890abcdef12",
        "--generation-config=vllm",
    ]
    env_map = {e["name"]: e["value"] for e in decode_container["env"]}
    assert env_map["VLLM_USE_V1"] == "1"
    assert env_map["VLLM_KV_CACHE_DTYPE"] == "fp8"
    assert env_map["VLLM_API_KEY"] == "<REDACTED_ENV>"
    assert is_withheld_token(env_map["INTERNAL_BENCH_TAG"])
    init_statuses = decode_pod["status"]["initContainerStatuses"]
    assert any(s["name"] == "sysctl-tuning" and "@sha256:" in s["imageID"] for s in init_statuses)
    assert decode_pod["spec"]["initContainers"][0]["command"] == ["sh", "-c", "sysctl -w vm.max_map_count=262144"]

    dumped = rec.model_dump_json()
    for leaked in (
        "alice@example.com",
        "sk-live-secret-token",
        "super-secret-key",
        "bench-user",
        "qwen3.bench.internal",
        "qwen3-pd-stack",
        "secret-project-123",
    ):
        assert leaked not in dumped
    # Gateway and HTTPRoute share one pseudonymized hostname, and the HPA still points at the DisaggregatedSet.
    gw_obj = objects_of(rec, "Gateway")[0]
    rt_obj = objects_of(rec, "HTTPRoute")[0]
    assert gw_obj["spec"]["listeners"][0]["hostname"] == rt_obj["spec"]["hostnames"][0]
    assert gw_obj["spec"]["gatewayClassName"] == "gke-l7-rilb"
    dset_obj = objects_of(rec, "DisaggregatedSet")[0]
    hpa_obj = objects_of(rec, "HorizontalPodAutoscaler")[0]
    assert hpa_obj["spec"]["scaleTargetRef"]["name"] == dset_obj["metadata"]["name"]
    # The Pod's owner reference names the same object, and says it is the controller.
    assert decode_pod["metadata"]["ownerReferences"] == [
        {
            "apiVersion": "disaggregatedset.x-k8s.io/v1",
            "kind": "DisaggregatedSet",
            "name": dset_obj["metadata"]["name"],
            "uid": dset_obj["metadata"]["uid"],
            "controller": True,
        }
    ]

    # The gate blocks a private registry image unless the engine's own report is attached.
    priv_objs = llmd_pd_objects()
    priv_decode = _by_name(priv_objs, "qwen3-decode-0")
    priv_decode["spec"]["containers"][0]["image"] = "us-central1-docker.pkg.dev/my-secret-proj/vllm/server:v1"
    priv_decode["status"]["containerStatuses"][0]["imageID"] = (
        "us-central1-docker.pkg.dev/my-secret-proj/vllm/server@sha256:" + "d" * 64
    )
    priv_snap = _snap(priv_objs, cluster_id="cid-2")
    priv_rec = build_k8s_stack_record(priv_snap, target_ref=TARGET, scrub=True)
    assert "my-secret-proj" not in priv_rec.model_dump_json()
    assert "publication-private-image-without-runtime-config" in _rules(evaluate_publication(priv_rec))

    # A verbatim engine info response addressed to that Pod satisfies the check.
    priv_rec_with_info = build_k8s_stack_record(
        priv_snap,
        target_ref=TARGET,
        out_of_band=[
            {
                "target": object_reference(priv_decode),
                "request": {"method": "GET", "path": "/get_server_info"},
                "response": {"tp_size": 4, "chunked_prefill_size": 8192, "max_total_tokens": 131072},
            }
        ],
        scrub=True,
    )
    assert evaluate_publication(priv_rec_with_info) == []
    info = priv_rec_with_info.out_of_band[0]
    assert info.response == {"tp_size": 4, "chunked_prefill_size": 8192, "max_total_tokens": 131072}
    assert (
        info.target["uid"]
        == next(p for p in objects_of(priv_rec_with_info, "Pod") if p["metadata"]["labels"].get("llm-d.ai/role") == "decode")[
            "metadata"
        ]["uid"]
    )

    # A --config flag whose ConfigMap was not captured fails producer validation.
    dangling_objs = [o for o in llmd_pd_objects() if o["metadata"]["name"] != "vllm-serve-cfg"]
    dangling_rec = build_k8s_stack_record(_snap(dangling_objs, cluster_id="cid-3"), target_ref=TARGET, scrub=True)
    assert "dangling-config-file" in _rules(dangling_rec.validate())


def _event(name: str, reason: str, regarding: dict[str, Any], **fields: Any) -> dict[str, Any]:
    return {
        "apiVersion": "events.k8s.io/v1",
        "kind": "Event",
        "metadata": {
            "name": name,
            "namespace": "llm-d-prod",
            "uid": f"uid-ev-{name}",
            "resourceVersion": fields.pop("rv", "900"),
        },
        "reason": reason,
        "regarding": regarding,
        **fields,
    }


def test_run_changes_are_native_watch_events_and_verdicts_belong_to_the_consumer():
    """An OOMKill restart, a Pod replaced while the old one terminates, a readiness transition
    that already recovered, a reverted edit, a ConfigMap write, and Kubernetes Events all
    reach the record as changed native objects. The record carries no verdict about them.
    The consumer gate reads the same objects and decides.
    """
    start_objs = llmd_pd_objects()
    start_objs.append(
        {
            "apiVersion": "batch/v1",
            "kind": "Job",
            "metadata": {"name": "bench-runner", "namespace": "llm-d-prod", "uid": "uid-job-1", "generation": 1},
            # A Job carries a Pod template, so it is a workload of its own and not part of
            # the stack behind the target.
            "spec": {
                "suspend": False,
                "template": {
                    "spec": {"restartPolicy": "Never", "containers": [{"name": "runner", "image": "bench-runner:1"}]}
                },
            },
            "status": {"active": 1},
        }
    )
    pre_run_event = _event(
        "decode-pulled",
        "Pulled",
        {"kind": "Pod", "namespace": "llm-d-prod", "name": "qwen3-decode-0", "uid": "uid-decode-pod-1"},
        note="Successfully pulled image vllm/vllm-openai:v0.26.0 in 41s on gke-prod-h100-pool-01",
        eventTime="2026-12-04T08:59:10Z",
        type="Normal",
    )

    stage1_objs = copy.deepcopy(start_objs)
    for o in stage1_objs:
        name = o["metadata"]["name"]
        if o["kind"] == "Pod" and name == "qwen3-decode-0":
            # OOMKill that already restarted (visible as restartCount and lastState.terminated).
            o["metadata"]["resourceVersion"] = "302"
            o["status"]["containerStatuses"][0]["restartCount"] = 1
            o["status"]["containerStatuses"][0]["lastState"] = {
                "terminated": {"reason": "OOMKilled", "exitCode": 137, "finishedAt": "2026-12-04T09:12:34Z"}
            }
            # A harness helper initContainer that restarts by design.
            o["status"]["initContainerStatuses"][1]["restartCount"] = 2
        elif o["kind"] == "Pod" and name == "qwen3-epp-0":
            # Readiness was lost and regained between two reads (restartCount still 0).
            o["metadata"]["resourceVersion"] = "301"
            o["status"]["conditions"][0]["lastTransitionTime"] = "2026-12-04T09:14:00Z"
        elif o["kind"] == "DisaggregatedSet" and name == "qwen3-pd-stack":
            # Edited and reverted before the next read: spec identical, generation 2 -> 4.
            o["metadata"]["generation"] = 4
        elif o["kind"] == "ConfigMap" and name == "vllm-serve-cfg":
            o["metadata"]["resourceVersion"] = "199"
        elif o["kind"] == "Pod" and name == "qwen3-prefill-0":
            # The original Pod is terminating while its replacement already exists.
            o["metadata"]["resourceVersion"] = "303"
            o["metadata"]["deletionTimestamp"] = "2026-12-04T09:13:00Z"
            o["status"]["reason"] = "Evicted"
        elif o["kind"] == "Job" and name == "bench-runner":
            o["metadata"]["generation"] = 2
            o["spec"]["suspend"] = True
            o["status"]["conditions"] = [
                {"type": "Suspended", "status": "True", "reason": "KueueEvicted", "lastTransitionTime": "2026-12-04T09:15:00Z"}
            ]

    repl_prefill = copy.deepcopy(_by_name(start_objs, "qwen3-prefill-0"))
    repl_prefill["metadata"]["name"] = "qwen3-prefill-1"
    repl_prefill["metadata"]["uid"] = "uid-prefill-pod-2"
    stage1_objs.append(repl_prefill)

    oom_event = _event(
        "decode-oom",
        "OOMKilling",
        {"kind": "Pod", "namespace": "llm-d-prod", "name": "qwen3-decode-0", "uid": "uid-decode-pod-1"},
        note="Memory cgroup out of memory on node gke-prod-h100-pool-01 IP 10.128.0.42 owner alice@example.com",
        series={"count": 3, "lastObservedTime": "2026-12-04T09:12:35Z"},
        type="Warning",
        rv="910",
    )
    oom_event_later = copy.deepcopy(oom_event)
    oom_event_later["metadata"]["resourceVersion"] = "955"
    oom_event_later["series"] = {"count": 5, "lastObservedTime": "2026-12-04T09:12:40Z"}
    custom_event = _event(
        "decode-custom",
        "ContosoRebalanced",
        {"kind": "Pod", "namespace": "llm-d-prod", "name": "qwen3-decode-0", "uid": "uid-decode-pod-1"},
        note="rebalanced by contoso-internal-controller",
        type="Normal",
    )
    unrelated_event = _event(
        "jupyter-evicted",
        "Evicted",
        {"kind": "Pod", "namespace": "llm-d-prod", "name": "unrelated-jupyter-0", "uid": "uid-unrelated-1"},
        note="unrelated pod evicted",
    )

    reader = SequenceReader(
        [
            _snap(start_objs, events=[pre_run_event]),
            _snap(stage1_objs, events=[pre_run_event, oom_event, custom_event, unrelated_event]),
            _snap(stage1_objs, events=[pre_run_event, oom_event_later, custom_event, unrelated_event]),
        ]
    )
    with capture(
        namespaces=["llm-d-prod", "gateway-system"], target_ref=TARGET, reader=reader, run_eid="disrupted-run-demo"
    ) as session:
        session.checkpoint()

    rec = session.record
    assert rec is not None
    assert rec.validate() == []
    assert len(rec.kubernetes.observations) == 3
    assert (
        rec.run.time.start == rec.kubernetes.observations[0].time and rec.run.time.end == rec.kubernetes.observations[2].time
    )

    # The Event that predates the run is part of the first observation, not of the run.
    assert [
        (ev["type"], ev["object"]["reason"]) for ev in rec.kubernetes.observations[0].events if ev["object"]["kind"] == "Event"
    ] == [("ADDED", "Pulled")]

    changes = rec.kubernetes.observations[1].events
    by_kind_type = sorted((ev["object"]["kind"], ev["type"]) for ev in changes)
    assert by_kind_type == [
        ("ConfigMap", "MODIFIED"),
        ("DisaggregatedSet", "MODIFIED"),
        ("Event", "ADDED"),
        ("Event", "ADDED"),
        ("Pod", "ADDED"),
        ("Pod", "MODIFIED"),
        ("Pod", "MODIFIED"),
        ("Pod", "MODIFIED"),
    ]
    modified_pods = {
        p["object"]["metadata"]["labels"].get("llm-d.ai/role")
        or p["object"]["metadata"]["labels"].get("app.kubernetes.io/component"): p["object"]
        for p in changes
        if p["object"]["kind"] == "Pod" and p["type"] == "MODIFIED"
    }
    # Native status carries the restart and its cause.
    decode_status = modified_pods["decode"]["status"]["containerStatuses"][0]
    assert decode_status["restartCount"] == 1
    assert decode_status["lastState"] == {
        "terminated": {"reason": "OOMKilled", "exitCode": 137, "finishedAt": "2026-12-04T09:12:34Z"}
    }
    assert modified_pods["epp"]["status"]["conditions"][0] == {
        "type": "Ready",
        "status": "True",
        "lastTransitionTime": "2026-12-04T09:14:00Z",
    }
    assert modified_pods["prefill"]["metadata"]["deletionTimestamp"] == "2026-12-04T09:13:00Z"
    assert modified_pods["prefill"]["status"]["reason"] == "Evicted"
    dset_after = next(ev["object"] for ev in changes if ev["object"]["kind"] == "DisaggregatedSet")
    assert dset_after["metadata"]["generation"] == 4
    assert dset_after["spec"] == objects_of(rec, "DisaggregatedSet", 0)[0]["spec"]
    cm_before = next(c for c in objects_of(rec, "ConfigMap", 0) if "serve.yaml" in c["data"])
    cm_after = next(ev["object"] for ev in changes if ev["object"]["kind"] == "ConfigMap")
    assert cm_after["data"] == cm_before["data"]
    assert cm_after["metadata"]["resourceVersion"] != cm_before["metadata"]["resourceVersion"]

    # Kubernetes Events arrive as native Event objects: reason, regarding, counts and times,
    # never the free-text note. One whose reason is not on the publish list keeps its slot.
    k8s_events = [ev["object"] for ev in changes if ev["object"]["kind"] == "Event"]
    oom = next(e for e in k8s_events if e["reason"] == "OOMKilling")
    assert oom["apiVersion"] == "events.k8s.io/v1"
    assert oom["series"] == {"count": 3, "lastObservedTime": "2026-12-04T09:12:35Z"}
    assert oom["regarding"]["uid"] == modified_pods["decode"]["metadata"]["uid"]
    assert "note" not in oom and "message" not in oom
    withheld = next(e for e in k8s_events if e is not oom)
    assert is_withheld_token(withheld["reason"]) and withheld["regarding"] == oom["regarding"]
    # The Event about a Pod outside the graph is not part of the record.
    assert len([o for o in rec.objects_at(-1) if o["kind"] == "Event"]) == 3

    # The same Event object updated later is one MODIFIED event with the new count.
    assert [(ev["type"], ev["object"]["kind"]) for ev in rec.kubernetes.observations[2].events] == [("MODIFIED", "Event")]
    assert rec.kubernetes.observations[2].events[0]["object"]["series"]["count"] == 5

    dumped = rec.model_dump_json()
    for leaked in (
        "10.128.0.42",
        "Memory cgroup",
        "alice@example.com",
        "ContosoRebalanced",
        "contoso-internal",
        "Successfully pulled",
    ):
        assert leaked not in dumped
    # No verdict vocabulary anywhere in the record.
    assert not (
        all_keys(rec.model_dump(mode="json"))
        & {"severity", "taints", "run_health", "lifecycle_observations", "runtime_stability", "observation_mode"}
    )

    # The consumer gate, strict by default, names each fact it objects to.
    issues = evaluate_publication(rec)
    rules = set(_rules(issues))
    assert rules == {
        "publication-container-restarted",
        "publication-readiness-transition",
        "publication-pod-deleted",
        "publication-pod-added",
        "publication-config-edited",
        "publication-disqualifying-event",
        "publication-withheld-event-reason",
    }
    restarted = [i.message for i in issues if i.rule == "publication-container-restarted"]
    assert any("'vllm'" in m and "OOMKilled" in m for m in restarted)
    assert any("'disruptor-exec'" in m for m in restarted)
    assert len([i for i in issues if i.rule == "publication-config-edited"]) == 2  # DisaggregatedSet and ConfigMap

    # A consumer that knows its harness restarts a helper container says so in its policy.
    lenient = PublicationPolicy.load().with_overrides(
        ignored_container_names={"disruptor-exec"},
        allow_readiness_transitions=True,
        allow_withheld_event_reasons=True,
    )
    lenient_issues = evaluate_publication(rec, pub_policy=lenient)
    assert not any("'disruptor-exec'" in i.message for i in lenient_issues)
    assert set(_rules(lenient_issues)) == {
        "publication-container-restarted",
        "publication-pod-deleted",
        "publication-pod-added",
        "publication-config-edited",
        "publication-disqualifying-event",
    }

    # Without a target every object in the namespaces is recorded, including the harness Job
    # that Kueue suspended.
    whole_ns = build_k8s_stack_record(
        [_snap(start_objs, cluster_id="cid-k"), _snap(stage1_objs, cluster_id="cid-k")], scrub=True
    )
    job_after = next(ev["object"] for ev in whole_ns.kubernetes.observations[1].events if ev["object"]["kind"] == "Job")
    assert job_after["spec"]["suspend"] is True
    assert job_after["status"]["conditions"] == [
        {"type": "Suspended", "status": "True", "reason": "KueueEvicted", "lastTransitionTime": "2026-12-04T09:15:00Z"}
    ]
    job_issues = [i for i in evaluate_publication(whole_ns) if i.rule == "publication-job-suspended-or-failed"]
    assert len(job_issues) == 1 and "KueueEvicted" in job_issues[0].message


def test_failed_read_during_a_run_is_logged_and_never_reported_as_deletions():
    """When a list times out mid-run, the objects it used to return are unknown, not gone.
    The record keeps them unchanged, shows the failed read, and reports a deletion only
    once a successful read no longer returns the object.
    """
    nodes, objs, infra = infra_baseline()
    reader = FakeKubectlReader(nodes + objs + infra)
    with capture(namespaces=["llm-d-prod", "gateway-system"], target_ref=TARGET, reader=reader, scrub=False) as session:
        # 1. The Pod list in the serving namespace times out once.
        reader.timeouts.add("llm-d-prod/pods")
        session.checkpoint()
        reader.timeouts.clear()
        # 2. Then a Pod really is deleted.
        reader.objects[:] = [o for o in reader.objects if o["metadata"]["name"] != "qwen3-prefill-0"]
        session.checkpoint()

    rec = session.record
    assert rec is not None and rec.validate() == []
    assert len(rec.kubernetes.observations) == 4
    pod_names_start = sorted(o["metadata"]["name"] for o in objects_of(rec, "Pod", 0))
    assert pod_names_start == ["qwen3-decode-0", "qwen3-epp-0", "qwen3-prefill-0"]

    # Observation 1: no events at all, and a read with no Status.
    assert rec.kubernetes.observations[1].events == []
    failed = [r for r in rec.kubernetes.observations[1].reads if r.status is None]
    assert [r.resourceAttributes for r in failed] == [
        {"verb": "list", "group": "", "resource": "pods", "namespace": "llm-d-prod"}
    ]
    assert sorted(o["metadata"]["name"] for o in objects_of(rec, "Pod", 1)) == pod_names_start

    # Observation 2: exactly one deletion, carrying the last state seen.
    assert [
        (ev["type"], ev["object"]["kind"], ev["object"]["metadata"]["name"]) for ev in rec.kubernetes.observations[2].events
    ] == [("DELETED", "Pod", "qwen3-prefill-0")]
    assert rec.kubernetes.observations[3].events == []

    issues = evaluate_publication(rec.anonymize())
    assert {"publication-read-failed", "publication-pod-deleted"} <= set(_rules(issues))
    read_failed = next(i for i in issues if i.rule == "publication-read-failed")
    assert read_failed.path.startswith("kubernetes.observations[1].reads[")


def test_kubectl_reader_end_to_end_read_log_system_workloads_and_events():
    """The real KubectlReader code path against an in-memory cluster: the read log lists
    every request, system-namespace workloads are all kept (none filtered by name), and
    version.Info is stored as returned.
    """
    nodes, objs, infra = infra_baseline()
    extra_system = {
        "apiVersion": "apps/v1",
        "kind": "Deployment",
        "metadata": {"name": "metrics-server-v1.32.2", "namespace": "kube-system", "uid": "uid-sys-metrics"},
        "spec": {
            "template": {
                "spec": {
                    "containers": [
                        {
                            "name": "metrics-server",
                            "image": "gke.gcr.io/metrics-server:v0.7.2",
                            "args": ["--kubelet-insecure-tls"],
                        }
                    ]
                }
            }
        },
    }
    oom = _event(
        "decode-oom",
        "OOMKilling",
        {"kind": "Pod", "namespace": "llm-d-prod", "name": "qwen3-decode-0", "uid": "uid-decode-pod-1"},
        note="Memory cgroup out of memory",
    )
    reader = FakeKubectlReader(nodes + objs + infra + [extra_system, oom])
    rec = capture_once(namespaces=["llm-d-prod", "gateway-system"], target_ref=TARGET, reader=reader, scrub=True)
    assert rec.validate() == []
    assert evaluate_publication(rec) == []

    obs = rec.kubernetes.observations[0]
    assert obs.server_version == reader.server_version
    assert rec.run.cid is not None and rec.run.cid.startswith("cid-")

    # Every read is logged with the Status the server returned.
    assert obs.reads[0].nonResourceAttributes == {"path": "/version", "verb": "get"}
    assert all(r.status == {"kind": "Status", "apiVersion": "v1", "status": "Success"} for r in obs.reads)
    listed = {
        (r.resourceAttributes.get("group"), r.resourceAttributes["resource"], r.resourceAttributes.get("namespace"))
        for r in obs.reads
        if r.resourceAttributes and r.resourceAttributes["verb"] == "list"
    }
    assert ("", "nodes", None) in listed
    assert ("storage.k8s.io", "storageclasses", None) in listed
    assert ("apps", "daemonsets", "kube-system") in listed
    assert ("apps", "deployments", "lws-system") in listed
    assert ("events.k8s.io", "events", next(ns for g, res, ns in listed if res == "pods")) in listed
    # A type the cluster does not serve was never requested, so it has no entry.
    assert not any(res == "rayservices" for _, res, _ in listed)
    # Workload namespaces are pseudonymized in the read log; public system namespaces are not.
    namespaces_read = {ns for _, _, ns in listed if ns}
    assert "llm-d-prod" not in namespaces_read and "kube-system" in namespaces_read

    # System workloads: all four are there, with name, namespace and image readable and flags withheld.
    system = {
        o["metadata"]["name"]: o
        for o in rec.objects_at(0)
        if o["kind"] in ("Deployment", "DaemonSet") and o["metadata"].get("namespace") in ("kube-system", "lws-system")
    }
    assert set(system) == {"lws-controller-manager", "gke-gcsfuse-csi-driver", "anetd", "metrics-server-v1.32.2"}
    lws = system["lws-controller-manager"]
    assert lws["metadata"]["namespace"] == "lws-system"
    lws_container = lws["spec"]["template"]["spec"]["containers"][0]
    assert lws_container["name"] == "manager" and lws_container["image"] == "registry.k8s.io/lws/lws:v0.6.0"
    assert len(lws_container["args"]) == 1 and is_withheld_token(lws_container["args"][0])

    # Cluster classes keep their native top-level fields; the KMS key path is withheld.
    storage_class = objects_of(rec, "StorageClass")[0]
    assert storage_class["provisioner"] == "pd.csi.storage.gke.io"
    assert storage_class["parameters"]["type"] == "pd-balanced"
    assert is_withheld_token(storage_class["parameters"]["disk-encryption-kms-key"])
    assert storage_class["metadata"]["annotations"] == {"storageclass.kubernetes.io/is-default-class": "true"}
    assert objects_of(rec, "RuntimeClass")[0]["handler"] == "runc"
    assert objects_of(rec, "GatewayClass")[0]["spec"] == {"controllerName": "networking.gke.io/gateway"}
    assert "corp-kms-proj" not in rec.model_dump_json()

    # The Kubernetes Event that regards a recorded Pod is part of the first observation.
    events = objects_of(rec, "Event")
    assert [e["reason"] for e in events] == ["OOMKilling"]
    assert "note" not in events[0]


def test_stateless_single_flight_pod_watch_coalescing_410_resync_and_403_logged_as_a_read():
    """The Pod watch ignores routine noise and bookmarks, collapses bursts with single-flight
    coalescing and no timer, recovers from 410 Gone, and when RBAC forbids it the record
    logs a `watch` read with the Forbidden Status instead of a mode label.
    """
    base_pod = _by_name(llmd_pd_objects(), "qwen3-decode-0")

    first_started = threading.Event()
    release_first = threading.Event()
    burst_sent = threading.Event()
    reasons_seen: list[str] = []

    def _on_dirty(reason: str) -> str:
        reasons_seen.append(reason)
        if len(reasons_seen) == 1:
            first_started.set()
            release_first.wait(timeout=2.0)
        return f"rv-{len(reasons_seen) + 500}"

    class _MockWatchStream:
        def __init__(self):
            self.opens = 0
            self.closed = threading.Event()

        def iter_frames(self, *, namespace: str, resource_version: str | None = None) -> Iterator[WatchFrame]:
            self.opens += 1
            if self.opens == 1:
                # 1. BOOKMARK frame (updates the resourceVersion, triggers nothing).
                yield WatchFrame(event_type="BOOKMARK", obj={}, resource_version="300")
                # 2. Routine MODIFIED on an existing Pod with no structural change (triggers nothing).
                yield WatchFrame(event_type="MODIFIED", obj=copy.deepcopy(base_pod), resource_version="301")
                # 3. First Pod added (starts a read).
                p1 = copy.deepcopy(base_pod)
                p1["metadata"]["uid"] = "uid-burst-0"
                yield WatchFrame(event_type="ADDED", obj=p1, resource_version="302")
                first_started.wait(timeout=2.0)
                # 4. Ten Pod ADDED frames while that read is in flight: they must coalesce.
                for idx in range(1, 11):
                    pb = copy.deepcopy(base_pod)
                    pb["metadata"]["uid"] = f"uid-burst-{idx}"
                    yield WatchFrame(event_type="ADDED", obj=pb, resource_version=str(302 + idx))
                burst_sent.set()
                release_first.set()
                time.sleep(0.05)
                yield WatchFrame(event_type="ERROR", obj={"code": 410, "reason": "Expired"}, status_code=410)
            else:
                # Reopened after 410 Gone with a cleared resourceVersion.
                self.closed.wait(timeout=2.0)

        def close(self) -> None:
            self.closed.set()

    stream = _MockWatchStream()
    ctrl = PodWatchController(
        stream=stream,
        namespace="llm-d-prod",
        initial_pods=[base_pod],
        on_dirty=_on_dirty,
        initial_resource_version="202",
    )
    ctrl.start()
    assert burst_sent.wait(timeout=2.0)
    deadline = time.time() + 2.0
    while stream.opens < 2 and time.time() < deadline:
        time.sleep(0.01)
    ctrl.stop()

    assert stream.opens >= 2
    assert ctrl.resync_count >= 1
    assert ctrl.coalesced_count >= 8
    assert ctrl.trigger_count <= 4
    assert "watch_410_gone" in reasons_seen

    class _ForbiddenWatchStream:
        def iter_frames(self, *, namespace: str, resource_version: str | None = None) -> Iterator[WatchFrame]:
            raise WatchForbiddenError("pods is forbidden: User cannot watch resource 'pods'")

        def close(self) -> None:
            pass

    class _StaticReader:
        def snapshot(self, *, namespaces: list[str], label_selector: str | None = None) -> RawClusterSnapshot:
            return _snap(llmd_pd_objects(), cluster_id="cid-rbac-watch")

    with capture(
        namespaces=["llm-d-prod", "gateway-system"],
        target_ref=TARGET,
        enable_watch=True,
        watch_stream=_ForbiddenWatchStream(),
        reader=_StaticReader(),
    ) as sess:
        time.sleep(0.05)

    rec = sess.record
    assert rec is not None
    assert len(rec.kubernetes.observations) == 2 and rec.kubernetes.observations[1].events == []
    watch_reads = [
        r for r in rec.kubernetes.observations[-1].reads if r.resourceAttributes and r.resourceAttributes["verb"] == "watch"
    ]
    assert len(watch_reads) == 1
    assert watch_reads[0].resourceAttributes["resource"] == "pods"
    assert watch_reads[0].resourceAttributes["namespace"] == objects_of(rec, "InferencePool")[0]["metadata"]["namespace"]
    assert watch_reads[0].status == {"kind": "Status", "apiVersion": "v1", "status": "Failure", "reason": "Forbidden"}
    assert "observation_mode" not in all_keys(rec.model_dump(mode="json"))
    # The default consumer policy tolerates a failed watch: the full reads still bound the run.
    assert evaluate_publication(rec) == []
    strict = PublicationPolicy.load().with_overrides(tolerated_read_failures=())
    assert _rules(evaluate_publication(rec, pub_policy=strict)) == ["publication-read-failed"]

    # A watch that worked is logged the same way, with a Success Status.
    class _QuietWatchStream:
        def __init__(self):
            self.closed = threading.Event()

        def iter_frames(self, *, namespace: str, resource_version: str | None = None) -> Iterator[WatchFrame]:
            self.closed.wait(timeout=2.0)
            return
            yield  # pragma: no cover

        def close(self) -> None:
            self.closed.set()

    with capture(
        namespaces=["llm-d-prod", "gateway-system"],
        target_ref=TARGET,
        enable_watch=True,
        watch_stream=_QuietWatchStream(),
        reader=_StaticReader(),
    ) as sess_ok:
        time.sleep(0.05)
    ok_watch = [
        r
        for r in sess_ok.record.kubernetes.observations[-1].reads
        if r.resourceAttributes and r.resourceAttributes["verb"] == "watch"
    ]
    assert [r.status["status"] for r in ok_watch] == ["Success"]


def test_broken_watch_stops_after_one_retry_and_is_logged_without_a_status():
    """A watch connection that fails before delivering any frame is retried once and then
    given up, so a broken watch cannot become a loop of full cluster reads during a
    benchmark. The record logs the watch as a read that got no Status.
    """

    class _BrokenWatchStream:
        def __init__(self):
            self.opens = 0

        def iter_frames(self, *, namespace: str, resource_version: str | None = None) -> Iterator[WatchFrame]:
            self.opens += 1
            raise ConnectionResetError("connection reset by peer")
            yield  # pragma: no cover

        def close(self) -> None:
            pass

    reads = {"count": 0}

    class _CountingReader:
        def snapshot(self, *, namespaces: list[str], label_selector: str | None = None) -> RawClusterSnapshot:
            reads["count"] += 1
            return _snap(llmd_pd_objects(), cluster_id="cid-broken-watch")

    stream = _BrokenWatchStream()
    with capture(
        namespaces=["llm-d-prod", "gateway-system"],
        target_ref=TARGET,
        enable_watch=True,
        watch_stream=stream,
        reader=_CountingReader(),
    ) as sess:
        deadline = time.time() + 2.0
        while stream.opens < 2 and time.time() < deadline:
            time.sleep(0.01)
        time.sleep(0.1)

    assert stream.opens == 2, "an empty connection is retried exactly once"
    # First and last read, plus at most one coalesced read per failed connection.
    assert 2 <= reads["count"] <= 4
    rec = sess.record
    assert rec is not None and rec.validate() == []
    watch_reads = [
        r for r in rec.kubernetes.observations[-1].reads if r.resourceAttributes and r.resourceAttributes["verb"] == "watch"
    ]
    assert len(watch_reads) == 1 and watch_reads[0].status is None
    assert all(obs.events == [] for obs in rec.kubernetes.observations[1:])
