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

"""Enforcement suite for the Stack Record design constraints:

1. No vocabulary of its own: no domain enums, no placeholder versions, no derived summary.
2. Every replica is recorded natively. Nothing is sampled from `pods[0]`.
3. Differential diagnosis: single-knob twins across cluster networking, storage,
   RuntimeClass, system controller versions, and Pod-to-Node placement produce distinct
   stack hashes and a readable difference in the native objects.
4. No silent stripping: a value the policy does not publish keeps its slot, and cannot be
   confirmed by guessing.
5. Facts in the record, verdicts in a consumer policy.
6. The capture horizon is the read log: what was read and what the API server answered.
"""

from __future__ import annotations

import ast
import copy
import hashlib
from pathlib import Path
from typing import Any

import stack_record
from stack_record import PublicationPolicy, RawClusterSnapshot, build_k8s_stack_record, capture_once, evaluate_publication
from stack_record.scrub import is_withheld_token
from tests.k8s_fixtures import FakeKubectlReader, all_keys, all_strings, infra_baseline, objects_of

PKG_DIR = Path(stack_record.__file__).parent
SERVER_VERSION = {"major": "1", "minor": "32", "gitVersion": "v1.32.2-gke.1297000", "platform": "linux/amd64"}
TARGET = "InferencePool/llm-d-prod/qwen3-pool"


def _snap(
    nodes: list[dict[str, Any]],
    objs: list[dict[str, Any]],
    infra: list[dict[str, Any]] | None = None,
    cluster_id: str = "cid-prod",
) -> RawClusterSnapshot:
    return RawClusterSnapshot(
        cluster_id=cluster_id,
        server_version=SERVER_VERSION,
        nodes=nodes,
        objects=objs,
        cluster_infra=infra or [],
    )


def _by_name(objs: list[dict[str, Any]], name: str) -> dict[str, Any]:
    return next(o for o in objs if o["metadata"]["name"] == name)


def test_constraint1_package_has_no_domain_enums_placeholder_versions_or_derivation_modules():
    """CI guard against the record growing its own vocabulary again."""
    modules = {p.name for p in PKG_DIR.glob("*.py")}
    # Modules that derived summaries, taints, or adapter classifications are gone for good.
    assert modules == {
        "__init__.py",
        "__main__.py",
        "api.py",
        "cli.py",
        "contract.py",
        "docker.py",
        "graph.py",
        "k8s_client.py",
        "publication.py",
        "scrub.py",
        "watch.py",
    }
    banned_keywords = {"tool", "tool_version", "role", "summary", "planes", "substrate", "severity"}
    for path in sorted(PKG_DIR.glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                bases = {b.id if isinstance(b, ast.Name) else getattr(b, "attr", "") for b in node.bases}
                assert not bases & {"Enum", "StrEnum", "IntEnum"}, f"enum class {node.name} in {path.name}"
            if isinstance(node, ast.keyword) and node.arg in banned_keywords:
                raise AssertionError(f"{path.name}:{node.value.lineno} passes derived field {node.arg!r}")
    # The record builder contains no engine, accelerator, or framework names at all.
    api_source = (PKG_DIR / "api.py").read_text(encoding="utf-8").lower()
    for word in ("vllm", "sglang", "nvidia", "tpu", "tensor", "dynamo", "ray", "llm-d", "h100"):
        assert word not in api_source, f"api.py mentions {word!r}"


def test_constraint2_heterogeneous_replicas_are_all_recorded_natively():
    """Three baseline decode Pods, a canary on another image digest and flag, and a Pod with
    a role label outside any fixed role list are each in the record as themselves."""
    nodes, objs, infra = infra_baseline()
    decode_base = _by_name(objs, "qwen3-decode-0")

    for i in (1, 2):
        clone = copy.deepcopy(decode_base)
        clone["metadata"]["name"] = f"qwen3-decode-{i}"
        clone["metadata"]["uid"] = f"uid-decode-pod-{i + 1}"
        objs.append(clone)

    canary = copy.deepcopy(decode_base)
    canary["metadata"]["name"] = "qwen3-decode-canary"
    canary["metadata"]["uid"] = "uid-decode-canary"
    canary["spec"]["containers"][0]["image"] = "vllm/vllm-openai:v0.27.0-rc1"
    canary["status"]["containerStatuses"][0]["imageID"] = "docker.io/vllm/vllm-openai@sha256:" + "b" * 64
    canary["spec"]["containers"][0]["env"] = [{"name": "VLLM_KV_CACHE_DTYPE", "value": "bf16"}]
    objs.append(canary)

    enc = copy.deepcopy(decode_base)
    enc["metadata"]["name"] = "qwen3-encode-0"
    enc["metadata"]["uid"] = "uid-encode-0"
    enc["metadata"]["labels"]["llm-d.ai/role"] = "encode"
    objs.append(enc)

    rec = build_k8s_stack_record(_snap(nodes, objs, infra, cluster_id="cid-canary"), scrub=True)
    assert rec.validate() == []

    pods = [p for p in objects_of(rec, "Pod") if "llm-d.ai/role" in p["metadata"].get("labels", {})]
    by_role_and_digest: dict[tuple[str, str], int] = {}
    for pod in pods:
        role = pod["metadata"]["labels"]["llm-d.ai/role"]
        digest = pod["status"]["containerStatuses"][0]["imageID"].rsplit("@", 1)[1]
        by_role_and_digest[(role, digest)] = by_role_and_digest.get((role, digest), 0) + 1
    assert by_role_and_digest == {
        ("decode", "sha256:" + "a" * 64): 3,
        ("decode", "sha256:" + "b" * 64): 1,
        ("encode", "sha256:" + "a" * 64): 1,
        ("prefill", "sha256:" + "a" * 64): 1,
    }
    canary_pod = next(p for p in pods if p["status"]["containerStatuses"][0]["imageID"].endswith("b" * 64))
    assert canary_pod["spec"]["containers"][0]["image"] == "vllm/vllm-openai:v0.27.0-rc1"
    assert canary_pod["spec"]["containers"][0]["env"] == [{"name": "VLLM_KV_CACHE_DTYPE", "value": "bf16"}]
    # The same stack without the canary is a different stack.
    without_canary = [o for o in objs if o["metadata"]["name"] != "qwen3-decode-canary"]
    assert build_k8s_stack_record(_snap(nodes, without_canary, infra), scrub=True).stack_hash != rec.stack_hash


def test_constraint3_infra_and_network_differential_diagnosis_twins():
    """Nine single-knob infrastructure, networking, and placement twins, each scrubbed with its
    own random salt, produce nine distinct stack hashes, pass the consumer gate, and show the
    difference in a native field. A clone that differs only in names, namespaces, hostnames,
    secrets, comments, and rollout timestamps hashes the same as the baseline.
    """
    base_nodes, base_objs, base_infra = infra_baseline()

    def _build(nodes: list[dict[str, Any]], objs: list[dict[str, Any]], infra: list[dict[str, Any]], **kwargs: Any) -> Any:
        return build_k8s_stack_record(_snap(nodes, objs, infra), target_ref=TARGET, **{"scrub": True, **kwargs})

    def _fresh() -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
        return copy.deepcopy(base_nodes), copy.deepcopy(base_objs), copy.deepcopy(base_infra)

    twins: dict[str, Any] = {}
    twins["01_baseline"] = _build(*_fresh())

    n, o, i = _fresh()  # Dataplane V2 disabled on the Node.
    n[0]["metadata"]["labels"]["cloud.google.com/gke-dpv2-enabled"] = "false"
    twins["02_network_no_dpv2"] = _build(n, o, i)

    n, o, i = _fresh()  # gVNIC disabled on the Node.
    n[0]["metadata"]["labels"]["cloud.google.com/gke-gvnic"] = "false"
    twins["03_network_no_gvnic"] = _build(n, o, i)

    n, o, i = _fresh()  # A second network interface attached to the decode Pod.
    _by_name(o, "qwen3-decode-0")["metadata"]["annotations"]["networking.gke.io/interfaces"] = (
        '[{"interfaceName":"eth1","network":"rdma-net"}]'
    )
    twins["04_network_multus_rdma"] = _build(n, o, i)

    n, o, i = _fresh()  # Prefill and decode on different Nodes instead of the same one.
    node_b = copy.deepcopy(n[0])
    node_b["metadata"]["name"] = "gke-prod-h100-pool-02"
    node_b["metadata"]["uid"] = "uid-gke-prod-h100-pool-02"
    node_b["metadata"]["labels"]["kubernetes.io/hostname"] = "gke-prod-h100-pool-02"
    n.append(node_b)
    _by_name(o, "qwen3-prefill-0")["spec"]["nodeName"] = "gke-prod-h100-pool-02"
    twins["05_placement_split_node_pd"] = _build(n, o, i)

    n, o, i = _fresh()  # LWS controller upgraded v0.6.0 -> v0.7.0.
    _by_name(i, "lws-controller-manager")["spec"]["template"]["spec"]["containers"][0]["image"] = (
        "registry.k8s.io/lws/lws:v0.7.0"
    )
    twins["06_controller_lws_v07"] = _build(n, o, i)

    n, o, i = _fresh()  # StorageClass disk type changed.
    _by_name(i, "standard-rwo")["parameters"]["type"] = "hyperdisk-balanced"
    twins["07_storage_class_hyperdisk"] = _build(n, o, i)

    n, o, i = _fresh()  # GCSFuse CSI driver upgraded.
    _by_name(i, "gke-gcsfuse-csi-driver")["spec"]["template"]["spec"]["containers"][0]["image"] = (
        "gke.gcr.io/gcs-fuse-csi-driver:v1.9.0"
    )
    twins["08_csi_gcsfuse_v19"] = _build(n, o, i)

    n, o, i = _fresh()  # RuntimeClass handler runc -> runsc (gVisor).
    _by_name(i, "default-runc")["handler"] = "runsc"
    twins["09_runtime_class_gvisor"] = _build(n, o, i)

    hashes: dict[str, list[str]] = {}
    for name, rec in twins.items():
        issues = evaluate_publication(rec)
        assert issues == [], f"{name} failed the publication gate: {issues}"
        hashes.setdefault(rec.stack_hash, []).append(name)
    collisions = {h: grp for h, grp in hashes.items() if len(grp) > 1}
    assert not collisions, f"Infrastructure twins collided: {collisions}"
    assert len(hashes) == 9

    # Each difference is readable in the native field where it lives.
    def _node_label(rec: Any, key: str) -> str:
        return objects_of(rec, "Node")[0]["metadata"]["labels"][key]

    assert _node_label(twins["01_baseline"], "cloud.google.com/gke-dpv2-enabled") == "true"
    assert _node_label(twins["02_network_no_dpv2"], "cloud.google.com/gke-dpv2-enabled") == "false"
    assert _node_label(twins["03_network_no_gvnic"], "cloud.google.com/gke-gvnic") == "false"
    multus_pod = next(
        p
        for p in objects_of(twins["04_network_multus_rdma"], "Pod")
        if p["metadata"]["labels"].get("llm-d.ai/role") == "decode"
    )
    assert (
        multus_pod["metadata"]["annotations"]["networking.gke.io/interfaces"]
        == '[{"interfaceName":"eth1","network":"rdma-net"}]'
    )

    def _node_of(rec: Any, role: str) -> str:
        return next(p for p in objects_of(rec, "Pod") if p["metadata"]["labels"].get("llm-d.ai/role") == role)["spec"][
            "nodeName"
        ]

    assert _node_of(twins["01_baseline"], "decode") == _node_of(twins["01_baseline"], "prefill")
    assert _node_of(twins["05_placement_split_node_pd"], "decode") != _node_of(twins["05_placement_split_node_pd"], "prefill")
    assert len(objects_of(twins["05_placement_split_node_pd"], "Node")) == 2

    def _system_image(rec: Any, name: str) -> str:
        workload = next(o for o in rec.objects_at(0) if o["metadata"].get("name") == name)
        return workload["spec"]["template"]["spec"]["containers"][0]["image"]

    assert _system_image(twins["01_baseline"], "lws-controller-manager") == "registry.k8s.io/lws/lws:v0.6.0"
    assert _system_image(twins["06_controller_lws_v07"], "lws-controller-manager") == "registry.k8s.io/lws/lws:v0.7.0"
    assert _system_image(twins["08_csi_gcsfuse_v19"], "gke-gcsfuse-csi-driver") == "gke.gcr.io/gcs-fuse-csi-driver:v1.9.0"
    assert objects_of(twins["07_storage_class_hyperdisk"], "StorageClass")[0]["parameters"]["type"] == "hyperdisk-balanced"
    assert objects_of(twins["09_runtime_class_gvisor"], "RuntimeClass")[0]["handler"] == "runsc"

    # A clone that differs only in identity, secrets, comments, and rollout bookkeeping.
    clone_nodes, clone_objs, clone_infra = _fresh()
    clone_nodes[0]["metadata"]["name"] = "gke-other-cluster-h100-99"
    clone_nodes[0]["metadata"]["uid"] = "uid-other-node"
    clone_nodes[0]["metadata"]["labels"]["kubernetes.io/hostname"] = "gke-other-cluster-h100-99"
    clone_nodes[0]["metadata"]["labels"]["topology.kubernetes.io/zone"] = "europe-west4-b"
    for obj in clone_objs:
        if obj.get("metadata", {}).get("namespace") == "llm-d-prod":
            obj["metadata"]["namespace"] = "bench-clone-ns"
        obj["metadata"].setdefault("labels", {})["internal.corp/cost-center"] = "cc-9917"
        if obj.get("kind") == "HTTPRoute":
            obj["spec"]["rules"][0]["backendRefs"][0]["namespace"] = "bench-clone-ns"
            obj["spec"]["hostnames"] = ["clone.other.internal"]
        elif obj.get("kind") == "Gateway":
            obj["spec"]["listeners"][0]["hostname"] = "clone.other.internal"
        elif obj.get("kind") == "Pod":
            if obj["spec"].get("nodeName"):
                obj["spec"]["nodeName"] = "gke-other-cluster-h100-99"
            obj["metadata"].setdefault("annotations", {})["kubectl.kubernetes.io/restartedAt"] = "2026-12-04T15:00:00Z"
            if obj["metadata"]["name"] == "qwen3-decode-0":
                for env in obj["spec"]["containers"][0]["env"]:
                    if env["name"] == "VLLM_API_KEY":
                        env["value"] = "sk-completely-different-secret-xyz"
                # The same image content pulled through a private registry mirror.
                obj["status"]["containerStatuses"][0]["imageID"] = (
                    "us-docker.pkg.dev/gcp-proj-999111/mirror/vllm-openai@sha256:" + "a" * 64
                )
            if obj["metadata"]["name"] == "qwen3-epp-0":
                obj["spec"]["containers"][0]["args"][1] = "--pool-namespace=bench-clone-ns"
        elif obj.get("kind") == "ConfigMap" and obj["metadata"]["name"] == "vllm-serve-cfg":
            obj["data"]["serve.yaml"] = obj["data"]["serve.yaml"].replace("alice@example.com", "bob@example.com")
    clone_rec = build_k8s_stack_record(
        _snap(clone_nodes, clone_objs, clone_infra, cluster_id="cid-completely-different"),
        target_ref="InferencePool/bench-clone-ns/qwen3-pool",
        scrub=True,
    )
    assert clone_rec.stack_hash == twins["01_baseline"].stack_hash
    assert "gcp-proj-999111" not in clone_rec.model_dump_json()


def test_constraint4_withheld_values_keep_their_slot_and_are_visible_only_in_the_raw_record():
    """An annotation and an env var outside the publish lists: the published record shows that
    each exists (key readable, value withheld), gives no way to confirm a guessed value, and
    the stack hash does not move with them. The unscrubbed record carries the exact values.
    """
    nodes, objs, infra = infra_baseline()

    def _records(mtu: str, window: str) -> tuple[Any, Any]:
        twin_objs = copy.deepcopy(objs)
        decode = _by_name(twin_objs, "qwen3-decode-0")
        decode["metadata"]["annotations"]["cloud.google.com/custom-mtu"] = mtu
        for env in decode["spec"]["containers"][0]["env"]:
            if env["name"] == "CUSTOM_SCHED_WINDOW":
                env["value"] = window
        raw = build_k8s_stack_record(
            _snap(copy.deepcopy(nodes), twin_objs, copy.deepcopy(infra)), target_ref=TARGET, scrub=False
        )
        return raw, raw.anonymize()

    def _decode(rec: Any) -> dict[str, Any]:
        return next(p for p in objects_of(rec, "Pod") if p["metadata"]["labels"].get("llm-d.ai/role") == "decode")

    raw_a, pub_a = _records("1460", "50")
    raw_b, pub_b = _records("8896", "100")

    # Published: slot kept, value withheld, allowlisted neighbour still readable.
    annotations = _decode(pub_a)["metadata"]["annotations"]
    assert annotations["gke-gcsfuse/memory-limit"] == "4Gi"
    assert is_withheld_token(annotations["cloud.google.com/custom-mtu"])
    env = {e["name"]: e["value"] for e in _decode(pub_a)["spec"]["containers"][0]["env"]}
    assert is_withheld_token(env["CUSTOM_SCHED_WINDOW"])

    # Not confirmable: neither the value nor an unsalted digest of it appears, and the hash is unchanged.
    for pub in (pub_a, pub_b):
        strings = all_strings(pub.model_dump(mode="json"))
        for guess in ("1460", "8896"):
            assert guess not in strings
            assert not any(hashlib.sha256(guess.encode()).hexdigest()[:12] in s for s in strings)
    assert pub_a.stack_hash == pub_b.stack_hash == raw_a.stack_hash == raw_b.stack_hash
    assert evaluate_publication(pub_a) == [] and evaluate_publication(pub_b) == []

    # The unscrubbed record states the difference exactly, at the native field.
    assert _decode(raw_a)["metadata"]["annotations"]["cloud.google.com/custom-mtu"] == "1460"
    assert _decode(raw_b)["metadata"]["annotations"]["cloud.google.com/custom-mtu"] == "8896"
    raw_env_b = {e["name"]: e["value"] for e in _decode(raw_b)["spec"]["containers"][0]["env"]}
    assert raw_env_b["CUSTOM_SCHED_WINDOW"] == "100"


def test_constraint5_consumer_policy_decides_what_the_same_facts_mean():
    """The record of a run where a Pod was added is the same record for every consumer. A
    static-benchmark policy refuses it, an autoscaling policy accepts it, and both refuse
    the run in which a container was OOM-killed.
    """
    nodes, start_objs, infra = infra_baseline()
    scaled_objs = copy.deepcopy(start_objs)
    new_decode = copy.deepcopy(_by_name(start_objs, "qwen3-decode-0"))
    new_decode["metadata"]["name"] = "qwen3-decode-1"
    new_decode["metadata"]["uid"] = "uid-decode-pod-2"
    scaled_objs.append(new_decode)
    for obj in scaled_objs:
        if obj["kind"] == "DisaggregatedSet":
            obj["spec"]["roles"][1]["replicas"] = 2
            obj["metadata"]["generation"] = 3

    rec_scaled = build_k8s_stack_record(
        [_snap(nodes, start_objs, infra, cluster_id="c1"), _snap(nodes, scaled_objs, infra, cluster_id="c1")],
        target_ref=TARGET,
        scrub=True,
    )
    assert not (all_keys(rec_scaled.model_dump(mode="json")) & {"runtime_stability", "lifecycle_observations", "severity"})

    static_policy = PublicationPolicy.load()
    autoscaling_policy = static_policy.with_overrides(
        allow_pod_added=True, allow_pod_deleted=True, allow_replicas_changed=True
    )
    assert {i.rule for i in evaluate_publication(rec_scaled, pub_policy=static_policy)} == {
        "publication-pod-added",
        "publication-replicas-changed",
    }
    assert evaluate_publication(rec_scaled, pub_policy=autoscaling_policy) == []
    # A misspelled rule name is an error, not a silently ignored setting.
    try:
        static_policy.with_overrides(allow_scalling=True)
    except ValueError as exc:
        assert "allow_scalling" in str(exc)
    else:
        raise AssertionError("unknown policy key was accepted")

    oom_objs = copy.deepcopy(scaled_objs)
    decode = _by_name(oom_objs, "qwen3-decode-0")
    decode["status"]["containerStatuses"][0]["restartCount"] = 1
    decode["status"]["containerStatuses"][0]["lastState"] = {
        "terminated": {"reason": "OOMKilled", "exitCode": 137, "finishedAt": "2026-12-04T15:10:00Z"}
    }
    rec_scaled_oom = build_k8s_stack_record(
        [_snap(nodes, start_objs, infra, cluster_id="c1"), _snap(nodes, oom_objs, infra, cluster_id="c1")],
        target_ref=TARGET,
        scrub=True,
    )
    for policy in (static_policy, autoscaling_policy):
        assert "publication-container-restarted" in {i.rule for i in evaluate_publication(rec_scaled_oom, pub_policy=policy)}
    # The two runs started from the same stack.
    assert rec_scaled.stack_hash == rec_scaled_oom.stack_hash


def test_constraint6_capture_horizon_is_the_read_log_not_a_vocabulary_of_scopes():
    """What the collector could not see is stated as the reads it attempted and the Status the
    API server returned. A layer the collector never reads (host GPU driver, NCCL, clocks)
    has no entry: the record makes no claim about it in either direction.
    """
    nodes, objs, infra = infra_baseline()
    require_controllers = PublicationPolicy.load().with_overrides(require_system_controllers=True)

    # 1. The collector's identity may not list workloads in system namespaces.
    reader = FakeKubectlReader(nodes + objs + infra)
    reader.forbidden.update({"kube-system/deployments.apps", "kube-system/daemonsets.apps", "kube-system/statefulsets.apps"})
    rec = capture_once(namespaces=["llm-d-prod", "gateway-system"], target_ref=TARGET, reader=reader, scrub=True)
    assert rec.validate() == []
    forbidden = [r for r in rec.kubernetes.observations[0].reads if (r.status or {}).get("status") == "Failure"]
    assert sorted(r.resourceAttributes["resource"] for r in forbidden) == ["daemonsets", "deployments", "statefulsets"]
    assert all(r.resourceAttributes["namespace"] == "kube-system" and r.status["reason"] == "Forbidden" for r in forbidden)
    # kube-system workloads are absent, lws-system ones are present, and the read log says why.
    system_names = {
        o["metadata"]["name"]
        for o in rec.objects_at(0)
        if o["kind"] in ("Deployment", "DaemonSet") and o["metadata"].get("namespace") in ("kube-system", "lws-system")
    }
    assert system_names == {"lws-controller-manager"}
    # The default policy tolerates unreadable system namespaces. A stricter consumer does not.
    assert evaluate_publication(rec) == []
    assert {i.rule for i in evaluate_publication(rec, pub_policy=require_controllers)} == {"publication-read-failed"}

    # 2. A hand-fed snapshot with no system workloads at all.
    bare = build_k8s_stack_record(_snap(nodes, objs, cluster_id="c1"), target_ref=TARGET, scrub=True)
    assert evaluate_publication(bare) == []
    assert "publication-missing-system-controllers" in {
        i.rule for i in evaluate_publication(bare, pub_policy=require_controllers)
    }
    full = build_k8s_stack_record(_snap(nodes, objs, infra, cluster_id="c1"), target_ref=TARGET, scrub=True)
    assert evaluate_publication(full, pub_policy=require_controllers) == []

    # 3. No invented scope vocabulary, and no claim about layers that were never read.
    for record in (rec, bare, full):
        dumped = record.model_dump(mode="json")
        assert not (all_keys(dumped) & {"unobserved_scopes", "skipped_scopes", "capture_completeness"})
        assert not any("not_probed" in s or "not_collected" in s or "host_gpu_driver" in s for s in all_strings(dumped))
