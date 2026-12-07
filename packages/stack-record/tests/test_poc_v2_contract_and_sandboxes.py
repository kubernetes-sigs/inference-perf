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

"""Contract tests: thin StackRecordBase, native object projection with seeded identifying
values, per-read outcome logging, the context-manager API, Agent Substrate, and Agent Sandbox.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import jsonschema
import pydantic
import pytest
import yaml

from stack_record import (
    DockerObservation,
    DockerSection,
    K8sStackRecord,
    PublicationPolicy,
    RawClusterSnapshot,
    Run,
    ScrubPolicy,
    ScrubPolicyRef,
    StackRecord,
    StackRecordBase,
    anonymize_run_bundle,
    build_k8s_stack_record,
    capture,
    capture_once,
    compute_stack_hash,
    evaluate_publication,
    load_artifact,
    non_resource_read,
    resource_read,
    status_failure,
)
from stack_record.scrub import is_withheld_token
from tests.k8s_fixtures import SequenceReader, all_keys, objects_of, tpu_v6e_snapshot

UPSTREAM_DIR = Path(__file__).parent / "upstream_manifests"


def _load_yaml_docs(filename: str, subs: dict[str, str] | None = None) -> list[dict[str, Any]]:
    text = (UPSTREAM_DIR / filename).read_text(encoding="utf-8")
    for k, v in (subs or {}).items():
        text = text.replace(k, v)
    docs = [d for d in yaml.safe_load_all(text) if isinstance(d, dict)]
    for i, doc in enumerate(docs):
        # Authoring-time manifests have no UID. The API server assigns one on create.
        doc.setdefault("metadata", {}).setdefault("uid", f"uid-{filename}-{i}")
    return docs


def _rules(issues: list[Any]) -> set[str]:
    return {i.rule for i in issues}


def test_tpu_v6e_native_node_projection_and_seeded_identifiers_do_not_leak():
    """The published Node keeps its native shape and hardware labels. The record states what
    the API states (TPU resources requested, Node capacity, the tensor-parallel flag) and
    derives no chip count from them. None of the seeded identifying values is published.
    """
    snap = tpu_v6e_snapshot()
    rec = build_k8s_stack_record(snap, run_eid="exp-tpu-v6e-slice-1", scrub=True)

    nodes = objects_of(rec, "Node")
    assert len(nodes) == 2
    n0 = nodes[0]
    assert n0["apiVersion"] == "v1" and n0["kind"] == "Node"
    labels = n0["metadata"]["labels"]
    assert labels["cloud.google.com/gke-tpu-accelerator"] == "tpu-v6e-slice"
    assert labels["cloud.google.com/gke-tpu-topology"] == "2x2x2"
    # The five labels the policy does not publish keep a slot each, with key and value withheld.
    for private_key in (
        "cloud.google.com/reservation-name",
        "cloud.google.com/placement-policy-name",
        "kueue.x-k8s.io/queue-name",
        "gcluster.google.com/cluster-id",
        "internal.example.com/owner",
    ):
        assert private_key not in labels
    assert sum(1 for k in labels if is_withheld_token(k)) == 5
    assert n0["metadata"]["name"].startswith("node-")
    assert "annotations" not in n0["metadata"]
    # spec keeps taints (key readable, value withheld) and nothing else.
    assert set(n0["spec"]) == {"taints"}
    assert n0["spec"]["taints"][0]["key"] == "google.com/tpu"
    assert n0["spec"]["taints"][0]["effect"] == "NoSchedule"
    assert is_withheld_token(n0["spec"]["taints"][0]["value"])
    assert set(n0["status"]) == {"capacity", "allocatable", "nodeInfo", "conditions"}
    assert "machineID" not in n0["status"]["nodeInfo"]
    assert n0["status"]["conditions"] == [
        {"type": "Ready", "status": "True", "reason": "KubeletReady", "lastTransitionTime": "2026-12-01T00:00:00Z"}
    ]

    # Native facts, stated once each where the API states them. Nothing is computed from them.
    pod = objects_of(rec, "Pod")[0]
    container = pod["spec"]["containers"][0]
    assert "--tensor-parallel-size=16" in container["args"]
    assert container["resources"] == {"limits": {"google.com/tpu": "4"}}
    assert n0["status"]["capacity"]["google.com/tpu"] == "4"
    assert pod["spec"]["nodeName"] == n0["metadata"]["name"]
    assert not (all_keys(rec.model_dump(mode="json")) & {"physical_chips", "tpu_topologies", "summary", "count"})

    # Secret object dropped completely; confidential XLA flag stripped while the public one stays.
    assert all(ev["object"]["kind"] != "Secret" for ev in rec.kubernetes.observations[0].events)
    serialized = rec.model_dump_json()
    assert "--xla_enable_async_all_gather=true" in serialized
    assert "MAX_TOKENS" in serialized and "8192" in serialized

    for leaked in (
        "confidential_tuning_flag",
        "hf_SuperSecretToken1234567890",
        "r1a-pod1-ctlrack1-mach1:5000",
        "/export/ironfist0",
        "screenshot.corp.example.com",
        "12345-compute@developer.gserviceaccount.com",
        "proj-shared-ai-dev",
        "staging-proj-env-automated",
        "internal-secret-res-991",
        "internal-placement-7",
        "corp-high-priority-queue",
        "corp-gcluster-42",
        "secret-internal-img",
        "alice@example.com",
        "10.128.44.99",
        "10.128.44.105",
        "gs://bench-logs",
        "kubelet is posting ready status",
        "secret-machine-id-xyz",
    ):
        assert leaked not in serialized, f"Seeded identifier leaked into the published record: {leaked}"

    assert rec.validate() == []
    reloaded = load_artifact(rec.model_dump(mode="json"))
    assert isinstance(reloaded, K8sStackRecord)
    assert reloaded.stack_hash == rec.stack_hash
    assert reloaded.model_dump(mode="json") == rec.model_dump(mode="json")


def test_base_json_schema_validates_k8s_and_bare_vm_records_and_unreleased_hardware_is_blocked():
    """StackRecordBase exports an open base JSON Schema (additionalProperties: true) for other
    consumers, while concrete kinds reject unknown fields. A Node label naming unreleased
    hardware fails both the producer audit and the consumer gate.
    """
    base_schema = StackRecordBase.base_json_schema()
    assert base_schema["additionalProperties"] is True

    k8s_rec = build_k8s_stack_record(tpu_v6e_snapshot(), scrub=True)
    jsonschema.validate(instance=k8s_rec.model_dump(mode="json"), schema=base_schema)

    with pytest.raises(pydantic.ValidationError):
        K8sStackRecord.model_validate({**k8s_rec.model_dump(mode="json"), "surprise_field": 123})

    # A Docker-only record (verbatim Docker Engine API payloads, no Kubernetes) uses the same StackRecord envelope.
    pol = ScrubPolicy.load()
    docker_obs = DockerObservation(
        time="2026-12-07T00:00:00Z",
        info={"ServerVersion": "27.3.1", "KernelVersion": "6.1.0-27-cloud-amd64", "NCPU": 96},
        containers=[
            {
                "Id": "f" * 64,
                "Name": "/vllm-server",
                "Image": "sha256:" + "c" * 64,
                "Args": ["serve", "Qwen/Qwen3-32B", "--tensor-parallel-size=8"],
                "Config": {"Image": "vllm/vllm-tpu:v0.11", "Env": ["MODEL_IMPL_TYPE=vllm", "HF_TOKEN=hf_secret1234567890"]},
            }
        ],
    )
    docker_rec = StackRecord(
        kind="stack-record",
        version=StackRecord.VERSIONS[-1],
        run=Run(uid="sr-docker-1", eid="exp-1"),
        stack_hash=compute_stack_hash([], policy=pol, docker_observation=docker_obs),
        scrub_policy=ScrubPolicyRef(version=pol.policy_version, digest=pol.digest),
        docker=DockerSection(observations=[docker_obs]),
    )
    jsonschema.validate(instance=docker_rec.model_dump(mode="json"), schema=base_schema)
    assert docker_rec.validate() == []
    scrubbed_docker = docker_rec.anonymize(policy=pol)
    assert scrubbed_docker.validate() == []
    assert "hf_secret1234567890" not in scrubbed_docker.model_dump_json()
    assert "--tensor-parallel-size=8" in scrubbed_docker.model_dump_json()

    # Unreleased hardware named in a native Node label.
    unreleased = tpu_v6e_snapshot()
    for node in unreleased.nodes or []:
        node["metadata"]["labels"]["cloud.google.com/gke-tpu-accelerator"] = "example-unreleased-sku"
    for obj in unreleased.objects:
        if obj["kind"] == "Pod":
            obj["spec"]["nodeSelector"]["cloud.google.com/gke-tpu-accelerator"] = "example-unreleased-sku"
    rec_unreleased = build_k8s_stack_record(unreleased, scrub=True)
    assert "privacy-audit-unreleased_hardware_blocked" in _rules(rec_unreleased.validate())
    assert "publication-unlisted-hardware" in _rules(evaluate_publication(rec_unreleased))


def test_per_run_random_salt_and_coordinated_run_bundle_scrubbing():
    """Default anonymize() uses a per-run random salt; anonymize_run_bundle() keeps run.cid and
    run.pid aligned between a benchmark report and its stack record, while preserving
    allowlisted submitter attribution emails.
    """
    raw = build_k8s_stack_record(tpu_v6e_snapshot(), run_eid="exp-42", run_user="alice@example.com", scrub=False)
    s1 = raw.anonymize()
    s2 = raw.anonymize()
    assert s1.run.cid != s2.run.cid, "Pseudonyms must not use a fixed guessable salt"
    assert s1.stack_hash == s2.stack_hash == raw.stack_hash
    assert s1.scrub_policy is not None and s1.scrub_policy.digest == ScrubPolicy.load().digest
    assert "alice@example.com" not in s1.model_dump_json()

    report = {
        "kind": "benchmark-report",
        "version": "0.2.2",
        "run": {
            "uid": "br-1",
            "eid": "exp-42",
            "cid": raw.run.cid,
            "pid": "harness-pod-7",
            "user": "alice@example.com",
            "submitter": {"name": "Jane Doe", "email": "jane.doe@acme.example"},
        },
        "results": {"input_tokens": 1024, "max_tokens": 8192},
        "notes": "contact private-leak@corp.example",
    }
    raw_with_pid = raw.model_copy(deep=True)
    raw_with_pid.run.pid = "harness-pod-7"

    scrubbed_report, scrubbed_rec = anonymize_run_bundle(report, raw_with_pid)
    assert scrubbed_report["run"]["cid"] == scrubbed_rec.run.cid
    assert scrubbed_report["run"]["pid"] == scrubbed_rec.run.pid
    assert scrubbed_report["run"]["submitter"]["email"] == "jane.doe@acme.example"
    assert "private-leak@corp.example" not in json.dumps(scrubbed_report)
    assert scrubbed_report["results"]["input_tokens"] == 1024
    assert scrubbed_report["results"]["max_tokens"] == 8192


def test_forbidden_node_read_is_logged_as_a_fact_and_capture_records_scaling_as_watch_events():
    """A 403 on Nodes never crashes and is never summarized as a completeness level. The read
    log states the read and the Status the API server returned; a consumer decides what that
    means. `with capture(...)` records what changed between the first and last read.
    """
    forbidden_nodes = resource_read("list", "nodes", status=status_failure("Forbidden"))
    snap_t0 = tpu_v6e_snapshot()
    snap_t0.nodes = None
    snap_t0.reads = [forbidden_nodes]
    dep_t0 = {
        "apiVersion": "apps/v1",
        "kind": "Deployment",
        "metadata": {"name": "vllm-decode", "namespace": "tpu-bench-ns", "uid": "dep-1", "generation": 1},
        "spec": {"replicas": 2},
    }
    snap_t0.objects.append(dep_t0)

    snap_t1 = copy.deepcopy(snap_t0)
    pod3 = copy.deepcopy(snap_t1.objects[0])
    pod3["metadata"]["name"] = "vllm-tpu-decode-2"
    pod3["metadata"]["uid"] = "pod-tpu-uid-3"
    snap_t1.objects.append(pod3)
    for obj in snap_t1.objects:
        if obj["kind"] == "Deployment":
            obj["spec"]["replicas"] = 3
            obj["metadata"]["generation"] = 2

    reader = SequenceReader([snap_t0, snap_t1])
    with capture(namespaces=["tpu-bench-ns"], reader=reader, run_eid="exp-rbac") as session:
        pass  # Simulated benchmark body

    rec = session.record
    assert rec is not None
    assert rec.validate() == []
    assert objects_of(rec, "Node", 0) == []
    first_read = rec.kubernetes.observations[0].reads[0]
    assert first_read.resourceAttributes == {"verb": "list", "group": "", "resource": "nodes"}
    assert first_read.status == {"kind": "Status", "apiVersion": "v1", "status": "Failure", "reason": "Forbidden"}
    assert not (all_keys(rec.model_dump(mode="json")) & {"capture_completeness", "skipped_scopes", "runtime_stability"})
    # Hardware is still stated natively by the Pod's own node selector.
    pod = objects_of(rec, "Pod", 0)[0]
    assert pod["spec"]["nodeSelector"]["cloud.google.com/gke-tpu-accelerator"] == "tpu-v6e-slice"

    # What changed during the run, as meta/v1 WatchEvents.
    changes = [(ev["type"], ev["object"]["kind"]) for ev in rec.kubernetes.observations[1].events]
    assert sorted(changes) == [("ADDED", "Pod"), ("MODIFIED", "Deployment")]
    dep_after = next(ev["object"] for ev in rec.kubernetes.observations[1].events if ev["object"]["kind"] == "Deployment")
    assert dep_after["spec"]["replicas"] == 3

    rules = _rules(evaluate_publication(rec))
    assert {
        "publication-read-failed",
        "publication-missing-node",
        "publication-pod-added",
        "publication-replicas-changed",
    } <= rules
    # A consumer that accepts autoscaling runs still refuses a record whose Nodes could not be read.
    autoscaling = PublicationPolicy.load().with_overrides(allow_pod_added=True, allow_replicas_changed=True)
    rules_autoscaling = _rules(evaluate_publication(rec, pub_policy=autoscaling))
    assert "publication-pod-added" not in rules_autoscaling and "publication-replicas-changed" not in rules_autoscaling
    assert {"publication-read-failed", "publication-missing-node"} <= rules_autoscaling

    # Unreachable cluster: the only fact is a read that got no Status back.
    unreachable = RawClusterSnapshot(reads=[non_resource_read("get", "/version", status=None)])
    rec_unreachable = capture_once(namespaces=["tpu-bench-ns"], reader=SequenceReader([unreachable]))
    assert rec_unreachable.validate() == []
    assert rec_unreachable.kubernetes.observations[0].events == []
    assert rec_unreachable.kubernetes.observations[0].server_version is None
    assert rec_unreachable.kubernetes.observations[0].reads[0].nonResourceAttributes == {"path": "/version", "verb": "get"}
    assert rec_unreachable.kubernetes.observations[0].reads[0].status is None
    assert {"publication-read-failed", "publication-no-pods"} <= _rules(evaluate_publication(rec_unreachable))


def test_llmd_plus_agent_substrate_real_upstream_manifests_with_verbatim_ateapi_payload():
    """Verbatim llm-d P/D serving plus verbatim Agent Substrate WorkerPool, ActorTemplate (with a
    real API key field), EgressPolicy, and atelet DaemonSet. Kubernetes objects are recorded
    natively; the ateapi response is recorded verbatim under `out_of_band`.
    """
    llmd_docs = _load_yaml_docs("llmd_qwen3_pd.yaml")
    wp_docs = _load_yaml_docs(
        "llmd_substrate_hermes_workerpool.yaml.tmpl",
        subs={
            "${ATESPACE}": "agent-hermes",
            "${HERMES_WORKER_REPLICAS}": "1080",
            "${SUBSTRATE_WORKER_IMAGE}": "us-docker.pkg.dev/internal-corp-proj/ateworker-gvisor:v1.0.0@sha256:" + "d" * 64,
        },
    )
    tpl_docs = _load_yaml_docs(
        "llmd_substrate_hermes_template.yaml.tmpl",
        subs={
            "${ATESPACE}": "agent-hermes",
            "${HERMES_IMAGE}": "us-docker.pkg.dev/internal-corp-proj/hermes-agent:v1@sha256:" + "e" * 64,
            "${HERMES_API_KEY}": "sk-HermesLiveSecretKey999999999",
            "${LLMD_BASE_URL}": "http://llm-d-router.internal-bench.svc.cluster.local:80",
            "${MODEL_NAME}": "Qwen/Qwen3-30B-A3B-FP8",
        },
    )
    egress_docs = _load_yaml_docs(
        "llmd_substrate_hermes_egress_policy.yaml.tmpl",
        subs={"${LLMD_HOST}": "llm-d-router.internal-bench.svc.cluster.local"},
    )
    atelet_docs = _load_yaml_docs("substrate_atelet.yaml")

    serving_pod = {
        "apiVersion": "v1",
        "kind": "Pod",
        "metadata": {
            "name": "vllm-decode-0",
            "namespace": "llm-d-serving",
            "uid": "p-dec-1",
            "labels": {"llm-d.ai/role": "decode"},
        },
        "spec": {
            "nodeName": "gke-h100-node-1",
            "containers": [
                {
                    "name": "vllm",
                    "image": "vllm/vllm-openai:v0.9.1@sha256:" + "1" * 64,
                    "args": ["vllm", "serve", "Qwen/Qwen3-30B-A3B-FP8", "--tensor-parallel-size=4"],
                    "resources": {"limits": {"nvidia.com/gpu": "4"}},
                }
            ],
        },
        "status": {
            "phase": "Running",
            "containerStatuses": [{"name": "vllm", "imageID": "docker.io/vllm/vllm-openai@sha256:" + "1" * 64}],
        },
    }
    inf_pool = {
        "apiVersion": "inference.networking.x-k8s.io/v1alpha2",
        "kind": "InferencePool",
        "metadata": {"name": "qwen3-pool", "namespace": "llm-d-serving", "uid": "ip-1"},
        "spec": {},
    }
    gpu_node = {
        "apiVersion": "v1",
        "kind": "Node",
        "metadata": {
            "name": "gke-h100-node-1",
            "uid": "node-h100-1",
            "labels": {"cloud.google.com/gke-accelerator": "nvidia-h100-80gb"},
        },
        "status": {"capacity": {"nvidia.com/gpu": "8"}, "nodeInfo": {"architecture": "amd64"}},
    }

    all_objs = [serving_pod, inf_pool] + wp_docs + atelet_docs + [d for d in llmd_docs if d.get("kind") != "Pod"]
    snap = RawClusterSnapshot(cluster_id="cid-multi-plane", nodes=[gpu_node], objects=all_objs)

    # 1. Without an ateapi payload the Kubernetes objects of both systems are recorded natively.
    rec_k8s_only = build_k8s_stack_record(snap, scrub=True)
    kinds = {(o["apiVersion"], o["kind"]) for o in rec_k8s_only.objects_at(0)}
    assert ("v1", "Pod") in kinds
    assert ("inference.networking.x-k8s.io/v1alpha2", "InferencePool") in kinds
    assert any(kind == "WorkerPool" and api.startswith("ate.dev/") for api, kind in kinds)
    assert rec_k8s_only.out_of_band == []
    assert rec_k8s_only.validate() == []
    assert not (all_keys(rec_k8s_only.model_dump(mode="json")) & {"planes", "unverified_planes", "capture_completeness"})
    # The record does not claim that an ateapi exists. A consumer that knows Agent Substrate
    # keeps part of its configuration outside Kubernetes requires the payload by policy.
    assert "publication-missing-out-of-band" in _rules(evaluate_publication(rec_k8s_only))

    # 2. With the ateapi payload, recorded verbatim. The preferred and the observed snapshot
    #    fidelity are both there as the API returned them. The record does not compare them.
    ateapi_response = {
        "atespace": "agent-hermes",
        "actor_templates": tpl_docs,
        "egress_policies": egress_docs,
        "access_policies": {"bindings": [{"member": "user:alice@example.com", "role": "viewer"}]},
        "ingress_allowed_spiffe_ids": ["spiffe://internal-cluster.svc.id.goog/ns/bench/sa/driver"],
        "snapshot_location": "gs://internal-substrate-snapshots/hermes",
        "tool_execution_mode": "live",
        "observed_restore_fidelity": "SNAPSHOT_FIDELITY_ROOTFS",
    }
    out_of_band = [
        {
            # Fixture request line. The real ateapi method names are not known to this prototype.
            "request": {"method": "POST", "path": "/ateapi.fixture/ExportAtespace"},
            "response": ateapi_response,
        }
    ]
    rec_full = build_k8s_stack_record(snap, out_of_band=out_of_band, scrub=True)
    assert rec_full.validate() == []
    assert "publication-missing-out-of-band" not in _rules(evaluate_publication(rec_full))
    response = rec_full.out_of_band[0].response
    assert response["observed_restore_fidelity"] == "SNAPSHOT_FIDELITY_ROOTFS"
    assert response["actor_templates"][0]["snapshotConfig"]["preferredFidelity"] != "SNAPSHOT_FIDELITY_ROOTFS"
    assert response["tool_execution_mode"] == "live"
    # Access policies keep their shape with every string redacted.
    assert response["access_policies"] == {
        "bindings": [{"member": "<REDACTED_ACCESS_POLICY>", "role": "<REDACTED_ACCESS_POLICY>"}]
    }

    dumped = rec_full.model_dump_json()
    for secret in (
        "sk-HermesLiveSecretKey999999999",
        "alice@example.com",
        "spiffe://internal-cluster.svc.id.goog",
        "gs://internal-substrate-snapshots",
        "llm-d-router.internal-bench.svc.cluster.local",
        "us-docker.pkg.dev/internal-corp-proj/",
    ):
        assert secret not in dumped, f"Agent Substrate secret or identifier leaked: {secret}"
    assert "65536" in dumped  # A public template setting survives.

    # 3. Switching sandboxClass gvisor -> microvm changes the stack hash.
    snap_microvm = copy.deepcopy(snap)
    for o in snap_microvm.objects:
        if o.get("kind") == "WorkerPool":
            o["spec"]["sandboxClasses"] = [{"name": "microvm"}]
    rec_microvm = build_k8s_stack_record(snap_microvm, out_of_band=out_of_band, scrub=True)
    assert rec_microvm.stack_hash != rec_full.stack_hash
    # The out-of-band payload is part of the stack: a different observed fidelity is a different hash.
    other_oob = copy.deepcopy(out_of_band)
    other_oob[0]["response"]["observed_restore_fidelity"] = "SNAPSHOT_FIDELITY_MEMORY"
    assert build_k8s_stack_record(snap, out_of_band=other_oob, scrub=True).stack_hash != rec_full.stack_hash


def test_agent_sandbox_real_upstream_manifests_standalone_and_warmpool_exhaustion():
    """kubernetes-sigs/agent-sandbox (SandboxTemplate, SandboxWarmPool, SandboxClaim) works as a
    record without any inference Pod, scrubs a private repo URL, and shows warm-pool
    exhaustion as a MODIFIED event carrying the new native status.
    """
    tpl = _load_yaml_docs("agent_sandbox_template.yaml")[0]
    tpl["spec"]["podTemplate"]["spec"]["runtimeClassName"] = "gvisor"
    tpl["spec"]["podTemplate"]["spec"]["initContainers"][0]["env"][0]["value"] = "https://corp-git.internal/secret/repo.git"
    wp_t0 = _load_yaml_docs("agent_sandbox_warmpool.yaml")[0]
    wp_t0["status"] = {"readyReplicas": 1}
    claim = _load_yaml_docs("agent_sandbox_claim.yaml")[0]

    wp_t1 = copy.deepcopy(wp_t0)
    wp_t1["status"] = {"readyReplicas": 0}

    cpu_node = {
        "apiVersion": "v1",
        "kind": "Node",
        "metadata": {
            "name": "gke-cpu-node-1",
            "uid": "node-cpu-1",
            "labels": {"kubernetes.io/arch": "amd64", "node.kubernetes.io/instance-type": "c4d-standard-16"},
        },
        "status": {"capacity": {"cpu": "16"}, "nodeInfo": {"architecture": "amd64"}},
    }
    reader = SequenceReader(
        [
            RawClusterSnapshot(cluster_id="cid-sb", nodes=[cpu_node], objects=[tpl, wp_t0, claim]),
            RawClusterSnapshot(cluster_id="cid-sb", nodes=[cpu_node], objects=[tpl, wp_t1, claim]),
        ]
    )

    with capture(namespaces=["default"], reader=reader) as session:
        pass

    rec = session.record
    assert rec is not None
    assert rec.validate() == []
    assert sorted(o["kind"] for o in rec.objects_at(0)) == ["SandboxClaim", "SandboxTemplate", "SandboxWarmPool"]
    # No Pod is bound to the Node, so the Node is not part of this record.
    assert objects_of(rec, "Node") == []

    assert len(rec.kubernetes.observations) == 2
    assert [(ev["type"], ev["object"]["kind"]) for ev in rec.kubernetes.observations[1].events] == [
        ("MODIFIED", "SandboxWarmPool")
    ]
    assert rec.kubernetes.observations[1].events[0]["object"]["status"] == {"readyReplicas": 0}
    assert objects_of(rec, "SandboxWarmPool", 0)[0]["status"] == {"readyReplicas": 1}

    template = objects_of(rec, "SandboxTemplate")[0]
    assert template["spec"]["podTemplate"]["spec"]["runtimeClassName"] == "gvisor"
    assert "corp-git.internal" not in rec.model_dump_json()
    assert not (all_keys(rec.model_dump(mode="json")) & {"planes", "mutations", "runtime_stability"})


def test_live_cluster_regressions_pending_pods_node_scoping_and_service_account():
    """Regressions from a live GKE B200 capture:
    1. A Pending Pod is recorded as what it is (its native phase), not counted as a replica.
    2. Cluster Nodes that host none of the recorded Pods are not part of the record.
    3. Pod.spec.serviceAccount / serviceAccountName and Service.spec.clusterIP(s) are redacted
       in place, keeping their JSON types.
    4. The auto-injected kube-root-ca.crt ConfigMap is not published.
    """
    b200_node = {
        "apiVersion": "v1",
        "kind": "Node",
        "metadata": {"name": "node-b200-1", "uid": "n-b200", "labels": {"cloud.google.com/gke-accelerator": "nvidia-b200"}},
        "status": {"capacity": {"nvidia.com/gpu": "8"}, "nodeInfo": {"architecture": "amd64"}},
    }
    unrelated_cpu_node = {
        "apiVersion": "v1",
        "kind": "Node",
        "metadata": {
            "name": "node-cpu-unrelated",
            "uid": "n-cpu",
            "labels": {"node.kubernetes.io/instance-type": "e2-standard-16"},
        },
        "status": {"capacity": {"cpu": "16"}, "nodeInfo": {"architecture": "amd64"}},
    }
    running_pod = {
        "apiVersion": "v1",
        "kind": "Pod",
        "metadata": {"name": "vllm-0", "namespace": "bench", "uid": "u-run"},
        "spec": {
            "nodeName": "node-b200-1",
            "serviceAccount": "internal-sa-name",
            "serviceAccountName": "internal-sa-name",
            "containers": [
                {
                    "name": "vllm",
                    "image": "vllm/vllm-openai@sha256:" + "f" * 64,
                    "args": ["vllm", "serve", "Qwen/Qwen2.5-Coder-7B-Instruct", "--tensor-parallel-size=4"],
                    "resources": {"limits": {"nvidia.com/gpu": "4"}},
                }
            ],
        },
        "status": {"phase": "Running"},
    }
    pending_pod = copy.deepcopy(running_pod)
    pending_pod["metadata"]["name"] = "vllm-1"
    pending_pod["metadata"]["uid"] = "u-pend"
    pending_pod["spec"].pop("nodeName", None)
    pending_pod["status"] = {"phase": "Pending"}

    svc = {
        "apiVersion": "v1",
        "kind": "Service",
        "metadata": {"name": "vllm-svc", "namespace": "bench", "uid": "svc-1"},
        "spec": {"clusterIP": "10.96.0.42", "clusterIPs": ["10.96.0.42"]},
    }
    root_ca = {
        "apiVersion": "v1",
        "kind": "ConfigMap",
        "metadata": {"name": "kube-root-ca.crt", "namespace": "bench", "uid": "cm-ca"},
        "data": {"ca.crt": "-----BEGIN CERTIFICATE-----\nMII...\n-----END CERTIFICATE-----"},
    }

    snap = RawClusterSnapshot(
        cluster_id="cid-b200",
        nodes=[b200_node, unrelated_cpu_node],
        objects=[running_pod, pending_pod, svc, root_ca],
    )
    rec = build_k8s_stack_record(snap, scrub=True)

    pods = objects_of(rec, "Pod")
    assert sorted(p["status"]["phase"] for p in pods) == ["Pending", "Running"]
    assert "nodeName" not in next(p for p in pods if p["status"]["phase"] == "Pending")["spec"]
    nodes = objects_of(rec, "Node")
    assert len(nodes) == 1
    assert nodes[0]["metadata"]["labels"]["cloud.google.com/gke-accelerator"] == "nvidia-b200"
    assert objects_of(rec, "ConfigMap") == []
    service = objects_of(rec, "Service")[0]
    # The address is withheld. Both fields hold the same address, so they carry the same alias.
    assert set(service["spec"]) == {"clusterIP", "clusterIPs"}
    assert service["spec"]["clusterIP"].startswith("<REDACTED_IDENTITY:")
    assert service["spec"]["clusterIPs"] == [service["spec"]["clusterIP"]]
    running = next(p for p in pods if p["status"]["phase"] == "Running")
    # A ServiceAccount name is an object name, so it gets that object's pseudonym.
    assert running["spec"]["serviceAccountName"].startswith("serviceaccount-")
    dumped = rec.model_dump_json()
    assert "internal-sa-name" not in dumped
    assert "10.96.0.42" not in dumped
    assert rec.validate() == []


def test_hardening_configmaps_identity_map_selectors_and_affinity():
    """Privacy and identity hardening from multi-cluster live captures:
    1. ConfigMaps no workload uses are not published; mounted ones keep every key, with a
       withheld value unless the content is an allowlisted structured config, which is
       parsed, scrubbed, and re-serialized as text.
    2. nodeSelector, node affinity, and label selectors never lose a term: a term the policy
       does not publish keeps its slot with a withheld value (and key, unless the key is
       public vocabulary), so a selector never looks broader than it is.
    3. Nested template metadata and selectors follow the same rule.
    4. One identity map keeps --pool-namespace, --pool-name, volumes[].configMap.name, and
       endpointPickerRef.name consistent with the pseudonymized object names.
    5. Auto-injected kube-api-access-* volumes and volumeMounts are omitted.
    """
    node = {
        "apiVersion": "v1",
        "kind": "Node",
        "metadata": {
            "name": "gke-lpg-louhi-cluster-h100-pool-7d198094-vebt",
            "uid": "n-louhi",
            "labels": {
                "cloud.google.com/gke-accelerator": "nvidia-h100-80gb",
                "cloud.google.com/gke-nodepool": "h100-pool",
                "kubernetes.io/hostname": "gke-lpg-louhi-cluster-h100-pool-7d198094-vebt",
            },
        },
        "status": {"capacity": {"nvidia.com/gpu": "8"}, "nodeInfo": {"architecture": "amd64"}},
    }
    epp_pod = {
        "apiVersion": "v1",
        "kind": "Pod",
        "metadata": {
            "name": "epp-pod-0",
            "namespace": "benchmark-bench-user",
            "uid": "uid-epp",
            "labels": {"app.kubernetes.io/component": "epp", "apo.gke.io/stack": "lane-1"},
        },
        "spec": {
            "nodeName": "gke-lpg-louhi-cluster-h100-pool-7d198094-vebt",
            "nodeSelector": {
                "cloud.google.com/gke-accelerator": "nvidia-h100-80gb",
                "cloud.google.com/gke-nodepool": "h100-pool",
                "kubernetes.io/hostname": "gke-lpg-louhi-cluster-h100-pool-7d198094-vebt",
            },
            "affinity": {
                "nodeAffinity": {
                    "requiredDuringSchedulingIgnoredDuringExecution": {
                        "nodeSelectorTerms": [
                            {
                                "matchExpressions": [
                                    {
                                        "key": "kubernetes.io/hostname",
                                        "operator": "NotIn",
                                        "values": ["gke-lpg-louhi-cluster-h100-pool-7d198094-ds2u"],
                                    },
                                    {
                                        "key": "cloud.google.com/gke-nodepool",
                                        "operator": "In",
                                        "values": ["h100-pool"],
                                    },
                                ]
                            }
                        ]
                    }
                },
                "podAntiAffinity": {
                    "requiredDuringSchedulingIgnoredDuringExecution": [
                        {
                            "labelSelector": {
                                "matchExpressions": [
                                    {"key": "llm-d.ai/role", "operator": "In", "values": ["decode"]},
                                    {"key": "apo.gke.io/stack", "operator": "NotIn", "values": ["lane-1"]},
                                ]
                            },
                            "topologyKey": "kubernetes.io/hostname",
                        }
                    ]
                },
            },
            "volumes": [
                {"name": "epp-cfg", "configMap": {"name": "epp-config"}},
                {"name": "patches", "configMap": {"name": "vllm-patches"}},
                {"name": "bundle", "configMap": {"name": "sim-bundle"}},
                {"name": "kube-api-access-fcztb", "projected": {"sources": []}},
            ],
            "containers": [
                {
                    "name": "epp",
                    "image": "ghcr.io/llm-d/llm-d-router-endpoint-picker:main",
                    "args": [
                        "--pool-name",
                        "agentic-serving",
                        "--pool-namespace",
                        "benchmark-bench-user",
                        "--config-file=/etc/epp/endpoint-picker-config.yaml",
                    ],
                    "volumeMounts": [
                        {"name": "epp-cfg", "mountPath": "/etc/epp"},
                        {"name": "kube-api-access-fcztb", "mountPath": "/var/run/secrets/kubernetes.io/serviceaccount"},
                    ],
                }
            ],
        },
        "status": {"phase": "Running"},
    }
    dep = {
        "apiVersion": "apps/v1",
        "kind": "Deployment",
        "metadata": {"name": "epp-dep", "namespace": "benchmark-bench-user", "uid": "uid-dep"},
        "spec": {
            "selector": {
                "matchLabels": {
                    "llm-d.ai/role": "decode",
                    "nvidia.com/selector": "benchmark-bench-user-secret-sel",
                }
            },
            "template": {
                "metadata": {
                    "annotations": {
                        "kubectl.kubernetes.io/restartedAt": "2026-10-06T23:12:31Z",
                        "internal.corp/owner": "bench-user@example.com",
                    },
                    "labels": {
                        "llm-d.ai/role": "decode",
                        "nvidia.com/dynamo-namespace": "benchmark-bench-user-router",
                        "nvidia.com/selector": "benchmark-bench-user-secret-sel",
                        "apo.gke.io/stack": "lane-1",
                    },
                },
                "spec": {
                    "nodeSelector": {
                        "cloud.google.com/gke-nodepool": "big-cpu-pool",
                        "kubernetes.io/hostname": "gke-lpg-louhi-cluster-h100-pool-7d198094-vebt",
                    },
                    "containers": [],
                },
            },
        },
    }
    svc = {
        "apiVersion": "v1",
        "kind": "Service",
        "metadata": {"name": "epp-svc", "namespace": "benchmark-bench-user", "uid": "uid-svc"},
        "spec": {
            "selector": {
                "llm-d.ai/guide": "precise-prefix-cache-routing",
                "nvidia.com/dynamo-namespace": "benchmark-bench-user-router",
            }
        },
    }
    inf_pool = {
        "apiVersion": "inference.networking.k8s.io/v1",
        "kind": "InferencePool",
        "metadata": {"name": "agentic-serving", "namespace": "benchmark-bench-user", "uid": "uid-ip"},
        "spec": {
            "endpointPickerRef": {"group": "", "kind": "Service", "name": "epp-svc", "port": {"number": 9002}},
            "selector": {
                "matchLabels": {
                    "llm-d.ai/guide": "precise-prefix-cache-routing",
                    "leaderworkerset.sigs.k8s.io/worker-index": "0",
                    "internal.corp/private": "secret-val",
                }
            },
        },
    }
    mounted_epp_cm = {
        "apiVersion": "v1",
        "kind": "ConfigMap",
        "metadata": {"name": "epp-config", "namespace": "benchmark-bench-user", "uid": "uid-cm1"},
        "data": {
            "endpoint-picker-config.yaml": (
                "# INTERNAL COMMENT mentioning bench-user and http://internal.corp\n"
                "apiVersion: config.llm-d.io/v1alpha1\n"
                "kind: EndpointPickerConfig\n"
                "metadata:\n"
                "  name: epp-config\n"
                "  namespace: benchmark-bench-user\n"
                "scheduling:\n"
                "  filters:\n"
                "  - name: prefix-cache-affinity-filter\n"
                "    parameters:\n"
                "      affinityThreshold: 0.8\n"
            ),
            "envoy.yaml": "# secret envoy comment by bench-user\nstatic_resources: {}\n",
        },
    }
    mounted_patch_cm = {
        "apiVersion": "v1",
        "kind": "ConfigMap",
        "metadata": {"name": "vllm-patches", "namespace": "benchmark-bench-user", "uid": "uid-cm2"},
        "data": {"apply_vllm_patch.sh": "#!/bin/bash\n# authored by bench-user\necho hi\n"},
    }
    mounted_bin_cm = {
        "apiVersion": "v1",
        "kind": "ConfigMap",
        "metadata": {"name": "sim-bundle", "namespace": "benchmark-bench-user", "uid": "uid-cm3"},
        "binaryData": {"sim.tar.gz": "H4sIAAAAAAAAA0tMTEwFAA=="},
    }
    unmounted_harness_cm = {
        "apiVersion": "v1",
        "kind": "ConfigMap",
        "metadata": {"name": "agentx-harness-cfg", "namespace": "benchmark-bench-user", "uid": "uid-cm4"},
        "data": {
            "agentx_micro.py": "print('namespace=benchmark-bench-user')\n",
            "config.yml": "namespace: benchmark-bench-user\n",
        },
    }

    snap = RawClusterSnapshot(
        cluster_id="cid-louhi",
        nodes=[node],
        objects=[epp_pod, dep, svc, inf_pool, mounted_epp_cm, mounted_patch_cm, mounted_bin_cm, unmounted_harness_cm],
    )
    raw = build_k8s_stack_record(snap, scrub=False)
    rec = raw.anonymize()
    dumped = rec.model_dump_json()

    # No cluster, nodepool, hostname, username, namespace, private label key, script, or comment.
    for leaked in (
        "bench-user",
        "lpg-louhi-cluster",
        "h100-pool",
        "big-cpu-pool",
        "7d198094",
        "INTERNAL COMMENT",
        "static_resources",
        "#!/bin/bash",
        "authored by",
        "echo hi",
        "agentx_micro",
        "kube-api-access",
        "apo.gke.io/stack",
        "lane-1",
        "restartedAt",
        "internal.corp",
        "secret-val",
        "secret-sel",
    ):
        assert leaked not in dumped, f"Leaked identifier found: {leaked}"

    # The unscrubbed record keeps all four ConfigMaps; the published one omits the unused one.
    assert len(objects_of(raw, "ConfigMap")) == 4
    cms = objects_of(rec, "ConfigMap")
    assert len(cms) == 3

    # EndpointPickerConfig: still a string, comments gone, settings kept, namespace pseudonymized.
    epp_cm = next(c for c in cms if "endpoint-picker-config.yaml" in (c.get("data") or {}))
    assert isinstance(epp_cm["data"]["endpoint-picker-config.yaml"], str)
    parsed_epp = yaml.safe_load(epp_cm["data"]["endpoint-picker-config.yaml"])
    assert parsed_epp["kind"] == "EndpointPickerConfig"
    assert parsed_epp["scheduling"]["filters"][0]["name"] == "prefix-cache-affinity-filter"
    assert parsed_epp["scheduling"]["filters"][0]["parameters"]["affinityThreshold"] == 0.8
    assert parsed_epp["metadata"]["namespace"] == epp_cm["metadata"]["namespace"]

    # Every other mounted key keeps its key with a withheld value.
    assert is_withheld_token(epp_cm["data"]["envoy.yaml"])
    patch_cm = next(c for c in cms if "apply_vllm_patch.sh" in (c.get("data") or {}))
    assert is_withheld_token(patch_cm["data"]["apply_vllm_patch.sh"])
    bin_cm = next(c for c in cms if "binaryData" in c)
    assert is_withheld_token(bin_cm["binaryData"]["sim.tar.gz"])

    # Cross-reference integrity across pseudonymized objects.
    pod_out = objects_of(rec, "Pod")[0]
    ip_out = objects_of(rec, "InferencePool")[0]
    svc_out = objects_of(rec, "Service")[0]
    dep_out = objects_of(rec, "Deployment")[0]
    node_out = objects_of(rec, "Node")[0]
    pod_args = pod_out["spec"]["containers"][0]["args"]
    assert pod_args[pod_args.index("--pool-name") + 1] == ip_out["metadata"]["name"]
    assert pod_args[pod_args.index("--pool-namespace") + 1] == ip_out["metadata"]["namespace"]
    assert pod_args[-1] == "--config-file=/etc/epp/endpoint-picker-config.yaml"
    assert pod_out["spec"]["volumes"][0]["configMap"]["name"] == epp_cm["metadata"]["name"]
    assert ip_out["spec"]["endpointPickerRef"]["name"] == svc_out["metadata"]["name"]

    # nodeSelector keeps all three terms. The two identifying values are withheld, and each
    # withheld value is the same marker as on the Node label it selects.
    node_selector = pod_out["spec"]["nodeSelector"]
    assert set(node_selector) == {
        "cloud.google.com/gke-accelerator",
        "cloud.google.com/gke-nodepool",
        "kubernetes.io/hostname",
    }
    assert node_selector["cloud.google.com/gke-accelerator"] == "nvidia-h100-80gb"
    assert is_withheld_token(node_selector["cloud.google.com/gke-nodepool"])
    assert node_selector["cloud.google.com/gke-nodepool"] == node_out["metadata"]["labels"]["cloud.google.com/gke-nodepool"]
    assert node_selector["kubernetes.io/hostname"] == node_out["metadata"]["labels"]["kubernetes.io/hostname"]

    # Node affinity keeps both requirements, with operators verbatim and values withheld.
    na_exprs = pod_out["spec"]["affinity"]["nodeAffinity"]["requiredDuringSchedulingIgnoredDuringExecution"][
        "nodeSelectorTerms"
    ][0]["matchExpressions"]
    assert [(e["key"], e["operator"], len(e["values"])) for e in na_exprs] == [
        ("kubernetes.io/hostname", "NotIn", 1),
        ("cloud.google.com/gke-nodepool", "In", 1),
    ]
    assert na_exprs[0]["values"][0].startswith("node-")  # a hostname label names a Node
    assert is_withheld_token(na_exprs[1]["values"][0])
    assert na_exprs[1]["values"][0] == node_selector["cloud.google.com/gke-nodepool"]
    assert na_exprs[0]["values"][0] != node_selector["kubernetes.io/hostname"]  # it names a different host

    # Pod anti-affinity keeps both requirements. The private one has key and value withheld,
    # and matches the withheld label on the Pod itself.
    paa = pod_out["spec"]["affinity"]["podAntiAffinity"]["requiredDuringSchedulingIgnoredDuringExecution"][0]
    assert paa["topologyKey"] == "kubernetes.io/hostname"
    paa_exprs = paa["labelSelector"]["matchExpressions"]
    assert paa_exprs[0] == {"key": "llm-d.ai/role", "operator": "In", "values": ["decode"]}
    assert is_withheld_token(paa_exprs[1]["key"]) and paa_exprs[1]["operator"] == "NotIn"
    assert pod_out["metadata"]["labels"][paa_exprs[1]["key"]] == paa_exprs[1]["values"][0]

    # A Deployment selector and its template labels still match on the withheld term.
    match_labels = dep_out["spec"]["selector"]["matchLabels"]
    template_labels = dep_out["spec"]["template"]["metadata"]["labels"]
    assert set(match_labels) == {"llm-d.ai/role", "nvidia.com/selector"}
    assert is_withheld_token(match_labels["nvidia.com/selector"])
    assert template_labels["nvidia.com/selector"] == match_labels["nvidia.com/selector"]
    assert is_withheld_token(template_labels["nvidia.com/dynamo-namespace"])
    assert len(template_labels) == 4
    # Template annotations: the rollout bookkeeping key is omitted, the private one is withheld.
    template_annotations = dep_out["spec"]["template"]["metadata"]["annotations"]
    assert len(template_annotations) == 1 and all(is_withheld_token(k) for k in template_annotations)
    # The InferencePool selector keeps all three terms.
    pool_labels = ip_out["spec"]["selector"]["matchLabels"]
    assert pool_labels["llm-d.ai/guide"] == "precise-prefix-cache-routing"
    assert pool_labels["leaderworkerset.sigs.k8s.io/worker-index"] == "0"
    assert len(pool_labels) == 3

    assert all(not v["name"].startswith("kube-api-access-") for v in pod_out["spec"]["volumes"])
    assert all(not vm["name"].startswith("kube-api-access-") for vm in pod_out["spec"]["containers"][0]["volumeMounts"])

    assert rec.validate() == []


def test_dynamo_frontend_and_worker_pods_are_recorded_natively_without_classification():
    """A Dynamo frontend Pod and a worker Pod run the same image. The record does not decide
    which one is "the engine": both Pods are there with their own command, args, labels, and
    phase, and a consumer reads whichever it cares about.
    """
    node = {
        "apiVersion": "v1",
        "kind": "Node",
        "metadata": {"name": "node-1", "uid": "n-1", "labels": {"cloud.google.com/gke-accelerator": "nvidia-h100-80gb"}},
        "status": {"capacity": {"nvidia.com/gpu": "8"}, "nodeInfo": {"architecture": "amd64"}},
    }
    frontend_pod = {
        "apiVersion": "v1",
        "kind": "Pod",
        "metadata": {
            "name": "qwen3-32b-agg-router-frontend-abc",
            "namespace": "dynamo-gpu",
            "uid": "u-fe",
            "labels": {"nvidia.com/dynamo-component-type": "frontend"},
        },
        "spec": {
            "nodeName": "node-1",
            "containers": [
                {
                    "name": "main",
                    "image": "nvcr.io/nvidia/ai-dynamo/vllm-runtime:1.5.1@sha256:" + "a" * 64,
                    "command": ["python3"],
                    "args": ["-m", "dynamo.frontend"],
                }
            ],
        },
        "status": {"phase": "Running"},
    }
    worker_pending = {
        "apiVersion": "v1",
        "kind": "Pod",
        "metadata": {
            "name": "qwen3-32b-agg-router-worker-0",
            "namespace": "dynamo-gpu",
            "uid": "u-w0",
            "labels": {"nvidia.com/dynamo-component-type": "worker"},
        },
        "spec": {
            "containers": [
                {
                    "name": "main",
                    "image": "nvcr.io/nvidia/ai-dynamo/vllm-runtime:1.5.1@sha256:" + "a" * 64,
                    "command": ["/bin/sh", "-c", 'exec python3 -m dynamo.vllm "$@"', "--"],
                    "args": ["--model", "Qwen/Qwen3-32B", "--tensor-parallel-size", "2", "--enable-prefix-caching"],
                    "resources": {"limits": {"nvidia.com/gpu": "2"}},
                }
            ]
        },
        "status": {"phase": "Pending"},
    }
    dgd = {
        "apiVersion": "nvidia.com/v1beta1",
        "kind": "DynamoGraphDeployment",
        "metadata": {"name": "qwen3-32b-agg-router", "namespace": "dynamo-gpu", "uid": "u-dgd"},
        "spec": {},
    }

    def _by_type(rec: K8sStackRecord) -> dict[str, dict[str, Any]]:
        return {p["metadata"]["labels"]["nvidia.com/dynamo-component-type"]: p for p in objects_of(rec, "Pod")}

    rec_pending = build_k8s_stack_record(
        RawClusterSnapshot(cluster_id="cid-dyn", nodes=[node], objects=[frontend_pod, worker_pending, dgd]),
        scrub=True,
        salt="same-salt",
    )
    pods = _by_type(rec_pending)
    assert pods["frontend"]["status"]["phase"] == "Running"
    assert pods["frontend"]["spec"]["containers"][0]["command"] == ["python3"]
    assert pods["frontend"]["spec"]["containers"][0]["args"] == ["-m", "dynamo.frontend"]
    assert pods["worker"]["status"]["phase"] == "Pending"
    assert pods["worker"]["spec"]["containers"][0]["command"] == ["/bin/sh", "-c", 'exec python3 -m dynamo.vllm "$@"', "--"]
    assert pods["worker"]["spec"]["containers"][0]["args"] == [
        "--model",
        "Qwen/Qwen3-32B",
        "--tensor-parallel-size",
        "2",
        "--enable-prefix-caching",
    ]
    assert objects_of(rec_pending, "DynamoGraphDeployment")[0]["apiVersion"] == "nvidia.com/v1beta1"
    assert not (all_keys(rec_pending.model_dump(mode="json")) & {"summary", "tool", "role", "replicas_counted"})
    assert rec_pending.validate() == []

    # When the worker starts running, the only thing that differs is that Pod's native phase.
    worker_running = copy.deepcopy(worker_pending)
    worker_running["status"]["phase"] = "Running"
    rec_running = build_k8s_stack_record(
        RawClusterSnapshot(cluster_id="cid-dyn", nodes=[node], objects=[frontend_pod, worker_running, dgd]),
        scrub=True,
        salt="same-salt",
    )
    before = {o["metadata"]["uid"]: o for o in rec_pending.objects_at(0)}
    after = {o["metadata"]["uid"]: o for o in rec_running.objects_at(0)}
    differing = [uid for uid in before if before[uid] != after[uid]]
    assert differing == [_by_type(rec_pending)["worker"]["metadata"]["uid"]]
    assert _by_type(rec_running)["worker"]["status"] == {"phase": "Running"}


def test_stack_hash_sensitive_to_engine_flags_and_mounted_configs_but_salt_and_comment_invariant():
    """stack_hash changes when engine flags or mounted structured configs change, and is stable
    across per-run salts, YAML comments, namespace renames, and ConfigMaps nothing uses.
    """
    node = {
        "apiVersion": "v1",
        "kind": "Node",
        "metadata": {"name": "node-1", "uid": "n-1", "labels": {"cloud.google.com/gke-accelerator": "nvidia-b200"}},
        "status": {"capacity": {"nvidia.com/gpu": "8"}, "nodeInfo": {"architecture": "amd64"}},
    }

    def _make_snap(
        *,
        ns: str = "ns-alpha",
        extra_args: list[str] | None = None,
        epp_comment: str = "# comment A",
        affinity_threshold: float = 0.8,
        unmounted_val: str = "harness-v1",
    ) -> RawClusterSnapshot:
        pod = {
            "apiVersion": "v1",
            "kind": "Pod",
            "metadata": {"name": "vllm-0", "namespace": ns, "uid": "u-p"},
            "spec": {
                "nodeName": "node-1",
                "volumes": [{"name": "epp", "configMap": {"name": "epp-cfg"}}],
                "containers": [
                    {
                        "name": "vllm",
                        "image": "vllm/vllm-openai@sha256:" + "1" * 64,
                        "args": [
                            "vllm",
                            "serve",
                            "Qwen/Qwen3-32B",
                            "--tensor-parallel-size=4",
                            "--max-model-len=32768",
                            "--gpu-memory-utilization=0.90",
                            *(extra_args or ["--enable-prefix-caching"]),
                        ],
                        "resources": {"limits": {"nvidia.com/gpu": "4"}},
                    }
                ],
            },
            "status": {"phase": "Running"},
        }
        mounted_cm = {
            "apiVersion": "v1",
            "kind": "ConfigMap",
            "metadata": {"name": "epp-cfg", "namespace": ns, "uid": "u-cm1"},
            "data": {
                "epp.yaml": (
                    f"{epp_comment}\n"
                    "apiVersion: config.llm-d.io/v1alpha1\n"
                    "kind: EndpointPickerConfig\n"
                    f"metadata:\n  name: epp-cfg\n  namespace: {ns}\n"
                    f"scheduling:\n  threshold: {affinity_threshold}\n"
                )
            },
        }
        unmounted_cm = {
            "apiVersion": "v1",
            "kind": "ConfigMap",
            "metadata": {"name": "unused-harness", "namespace": ns, "uid": "u-cm2"},
            "data": {"harness.py": unmounted_val},
        }
        return RawClusterSnapshot(cluster_id=f"cid-{ns}", nodes=[node], objects=[pod, mounted_cm, unmounted_cm])

    r_base_1 = build_k8s_stack_record(_make_snap(), scrub=True)
    r_base_2 = build_k8s_stack_record(
        _make_snap(ns="ns-beta", epp_comment="# different comment", unmounted_val="harness-v999"),
        scrub=True,
    )
    assert r_base_1.stack_hash == r_base_2.stack_hash

    r_no_pc = build_k8s_stack_record(_make_snap(extra_args=["--no-enable-prefix-caching"]), scrub=True)
    assert r_no_pc.stack_hash != r_base_1.stack_hash

    r_fp8 = build_k8s_stack_record(_make_snap(extra_args=["--enable-prefix-caching", "--quantization=fp8"]), scrub=True)
    assert r_fp8.stack_hash != r_base_1.stack_hash

    r_epp_changed = build_k8s_stack_record(_make_snap(affinity_threshold=0.5), scrub=True)
    assert r_epp_changed.stack_hash != r_base_1.stack_hash


def test_audit_serialized_json_ignores_json_escape_artifacts_and_catches_real_urls():
    """audit_serialized_json must inspect unescaped JSON string leaves so escaped quotes
    like `\\"http://\\"` do not false-positive while real URLs still fail validation.
    """
    from stack_record.scrub import PolicyScrubber

    scrubber = PolicyScrubber()
    benign_payload = json.dumps({"note": 'prefix "http://" suffix'})
    assert scrubber.audit_serialized_json(benign_payload) == []

    real_url_payload = json.dumps({"note": 'leaked "http://internal.corp:8080/api" url'})
    assert "sensitive_pattern_detected:http_url" in scrubber.audit_serialized_json(real_url_payload)


def test_kubectl_reader_reads_in_parallel_and_logs_each_read_with_the_status_the_server_returned():
    """KubectlReader runs per-resource reads concurrently, keeps deterministic ordering, and
    records one read entry per request. A 403 on one resource type is logged for that type
    only and does not stop the others.
    """
    import threading
    import time

    from stack_record.k8s_client import KubectlReader

    active = 0
    max_concurrent = 0
    lock = threading.Lock()

    class _MockParallelReader(KubectlReader):
        def _run(self, args: list[str]) -> tuple[int, str, str]:
            nonlocal active, max_concurrent
            with lock:
                active += 1
                max_concurrent = max(max_concurrent, active)
            try:
                time.sleep(0.03)
                if args[:1] == ["version"]:
                    return 0, json.dumps({"serverVersion": {"major": "1", "minor": "34", "gitVersion": "v1.34.1"}}), ""
                if args[:2] == ["api-resources", "--no-headers"]:
                    return 0, "inferencepools   inference.networking.k8s.io/v1   true   InferencePool\n", ""
                if args[:3] == ["get", "namespace", "kube-system"]:
                    return 0, json.dumps({"metadata": {"uid": "kube-uid-par"}}), ""
                if args[:2] == ["get", "nodes"]:
                    return (
                        0,
                        json.dumps(
                            {
                                "kind": "NodeList",
                                "items": [{"apiVersion": "v1", "kind": "Node", "metadata": {"name": "n1", "uid": "n1"}}],
                            }
                        ),
                        "",
                    )
                if args[:2] == ["get", "inferencepools.inference.networking.k8s.io"]:
                    return 1, "", "Error from server (Forbidden): inferencepools is forbidden: cannot list resource"
                if args[:2] == ["get", "pods"]:
                    return (
                        0,
                        json.dumps(
                            {
                                "kind": "PodList",
                                "items": [
                                    {
                                        "apiVersion": "v1",
                                        "kind": "Pod",
                                        "metadata": {"name": "p1", "namespace": "bench", "uid": "p1"},
                                    }
                                ],
                            }
                        ),
                        "",
                    )
                return 0, json.dumps({"kind": "List", "items": []}), ""
            finally:
                with lock:
                    active -= 1

    reader = _MockParallelReader(context="mock-ctx", max_workers=6)
    snap = reader.snapshot(namespaces=["bench"])
    # version.Info is stored exactly as the API server returned it.
    assert snap.server_version == {"major": "1", "minor": "34", "gitVersion": "v1.34.1"}
    assert snap.cluster_id == "kube-uid-par"
    assert snap.nodes and len(snap.nodes) == 1
    assert len(snap.objects) == 1 and snap.objects[0]["kind"] == "Pod"
    assert max_concurrent >= 2, f"Expected concurrent kubectl reads, got max_concurrent={max_concurrent}"

    assert snap.reads[0] == {
        "nonResourceAttributes": {"path": "/version", "verb": "get"},
        "status": {"kind": "Status", "apiVersion": "v1", "status": "Success"},
    }
    forbidden = [r for r in snap.reads if (r.get("status") or {}).get("status") == "Failure"]
    assert forbidden == [
        {
            "resourceAttributes": {
                "verb": "list",
                "group": "inference.networking.k8s.io",
                "resource": "inferencepools",
                "namespace": "bench",
            },
            "status": {"kind": "Status", "apiVersion": "v1", "status": "Failure", "reason": "Forbidden"},
        }
    ]
    # Every other list is logged as a success, in a stable order.
    listed = [
        r["resourceAttributes"]["resource"]
        for r in snap.reads
        if "resourceAttributes" in r and r["resourceAttributes"].get("namespace") == "bench"
    ]
    assert listed[:3] == ["pods", "replicasets", "deployments"]
    assert "persistentvolumeclaims" in listed and "events" in listed
    assert snap.returned_by[
        json.dumps(
            {"group": "", "namespace": "bench", "resource": "pods", "verb": "list"}, sort_keys=True, separators=(",", ":")
        )
    ] == ["uid:p1"]
