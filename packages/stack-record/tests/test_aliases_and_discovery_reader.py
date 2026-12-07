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

"""Aliases for withheld values, and discovery-driven reading.

Two questions these tests answer:

1. When the scrub policy withholds a value, can a reader of the published record still see
   where the same value occurs again, without being able to learn the value?
2. Does the record still depend on a list of resource types written into the collector?
"""

from __future__ import annotations

import copy
import re
from typing import Any

import pytest

import stack_record.k8s_client as k8s_client
import stack_record.scrub as scrub_module
from stack_record import (
    ApiServerReader,
    RawClusterSnapshot,
    build_k8s_stack_record,
    capture_once,
    discover_anchored_graph,
    discover_workload_graph,
    is_withheld_token,
)
from stack_record.k8s_client import TransportUnavailableError
from tests.k8s_fixtures import (
    FakeApiServer,
    FakeKubectlReader,
    all_strings,
    h100_node,
    llmd_pd_objects,
    objects_of,
)

NS = "team-blue-prod"
TARGET = "InferencePool/llm-d-prod/qwen3-pool"

# Kubernetes label grammar (apimachinery validation): a value, and a qualified key.
_LABEL_VALUE_RE = re.compile(r"(([A-Za-z0-9][-A-Za-z0-9_.]*)?[A-Za-z0-9])?")
_DNS_SUBDOMAIN = r"[a-z0-9]([-a-z0-9]*[a-z0-9])?(\.[a-z0-9]([-a-z0-9]*[a-z0-9])?)*"
_LABEL_KEY_RE = re.compile(rf"({_DNS_SUBDOMAIN}/)?([A-Za-z0-9][-A-Za-z0-9_.]*)?[A-Za-z0-9]")


def _node(name: str, *, zone: str, tenant: str) -> dict[str, Any]:
    return {
        "apiVersion": "v1",
        "kind": "Node",
        "metadata": {
            "name": name,
            "uid": f"uid-{name}",
            "labels": {
                "kubernetes.io/hostname": name,
                "kubernetes.io/arch": "amd64",
                "topology.kubernetes.io/zone": zone,
                # Readable key whose value everyone knows is "true".
                "cloud.google.com/gke-spot": "true",
                "acme-internal.example/tenant": tenant,
                "acme-internal.example/dedicated": "true",
            },
        },
        "spec": {"taints": [{"key": "acme-internal.example/tenant", "value": tenant, "effect": "NoSchedule"}]},
        "status": {"capacity": {"cpu": "8"}, "allocatable": {"cpu": "8"}},
    }


def _pod(
    name: str, node: str, *, tenant: str = "blue-team", zone: str = "us-central1-a", args: list[str] | None = None
) -> dict[str, Any]:
    return {
        "apiVersion": "v1",
        "kind": "Pod",
        "metadata": {
            "name": name,
            "namespace": NS,
            "uid": f"uid-{name}",
            "labels": {
                "team": "blue",
                "tier": "true",
                "api-token": "tok-abc123",
                "app.kubernetes.io/name": "vllm",
                "statefulset.kubernetes.io/pod-name": name,
                "batch.kubernetes.io/job-name": "warmup",
                "batch.kubernetes.io/controller-uid": "uid-job-warmup",
            },
            "annotations": {"acme-internal.example/tenant": tenant},
        },
        "spec": {
            "nodeName": node,
            "serviceAccountName": "model-runner",
            "priorityClassName": "bench-high",
            "priority": 100000,
            "schedulerName": "internal-sched",
            "nodeSelector": {"acme-internal.example/tenant": tenant, "topology.kubernetes.io/zone": zone},
            "tolerations": [
                {"key": "acme-internal.example/tenant", "operator": "Equal", "value": tenant, "effect": "NoSchedule"},
                {"operator": "Exists", "effect": "NoExecute", "tolerationSeconds": 300},
            ],
            "topologySpreadConstraints": [
                {
                    "maxSkew": 1,
                    "topologyKey": "acme-internal.example/tenant",
                    "whenUnsatisfiable": "DoNotSchedule",
                    "labelSelector": {"matchLabels": {"team": "blue"}},
                    "matchLabelKeys": ["acme-internal.example/rev", "pod-template-hash"],
                }
            ],
            "affinity": {
                "nodeAffinity": {
                    "requiredDuringSchedulingIgnoredDuringExecution": {
                        "nodeSelectorTerms": [
                            {
                                "matchExpressions": [
                                    {"key": "acme-internal.example/tenant", "operator": "In", "values": [tenant]}
                                ],
                                "matchFields": [{"key": "metadata.name", "operator": "In", "values": [node]}],
                            }
                        ]
                    }
                },
                "podAntiAffinity": {
                    "requiredDuringSchedulingIgnoredDuringExecution": [
                        {"topologyKey": "kubernetes.io/hostname", "labelSelector": {"matchLabels": {"team": "blue"}}}
                    ]
                },
            },
            "containers": [
                {
                    "name": "vllm",
                    "image": "vllm/vllm-openai:v0.11.0",
                    "command": ["vllm", "serve"],
                    "args": args if args is not None else ["Qwen/Qwen3-32B", "--tensor-parallel-size=4"],
                    "env": [
                        {"name": "ACME_REGION_HINT", "value": "true"},
                        {"name": "ACME_FEATURE_X", "value": "true"},
                        {"name": "HF_TOKEN", "value": "hf_SuperSecretToken1234567890"},
                    ],
                }
            ],
        },
        "status": {"phase": "Running"},
    }


def _alias_stack() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    nodes = [
        _node("gke-acme-pool-a-1", zone="us-central1-a", tenant="blue-team"),
        _node("gke-acme-pool-a-2", zone="us-central1-a", tenant="blue-team"),
        _node("gke-acme-pool-b-1", zone="us-central1-b", tenant="green-team"),
    ]
    service = {
        "apiVersion": "v1",
        "kind": "Service",
        "metadata": {"name": "qwen3", "namespace": NS, "uid": "uid-svc-qwen3"},
        "spec": {"selector": {"team": "blue"}, "clusterIP": "10.96.0.42", "clusterIPs": ["10.96.0.42"]},
    }
    endpoint_slice = {
        "apiVersion": "discovery.k8s.io/v1",
        "kind": "EndpointSlice",
        "metadata": {
            "name": "qwen3-abcde",
            "namespace": NS,
            "uid": "uid-es-qwen3",
            "labels": {"kubernetes.io/service-name": "qwen3"},
            "ownerReferences": [
                {"apiVersion": "v1", "kind": "Service", "name": "qwen3", "uid": "uid-svc-qwen3", "controller": True}
            ],
        },
        "addressType": "IPv4",
        "endpoints": [],
    }
    job = {
        "apiVersion": "batch/v1",
        "kind": "Job",
        "metadata": {"name": "warmup", "namespace": NS, "uid": "uid-job-warmup"},
        "spec": {
            "template": {"spec": {"restartPolicy": "Never", "containers": [{"name": "warm", "image": "curlimages/curl:8"}]}}
        },
    }
    service_account = {
        "apiVersion": "v1",
        "kind": "ServiceAccount",
        "metadata": {"name": "model-runner", "namespace": NS, "uid": "uid-sa-model-runner"},
    }
    objects = [
        _pod("qwen3-0", "gke-acme-pool-a-1"),
        _pod("qwen3-1", "gke-acme-pool-a-2"),
        _pod("qwen3-2", "gke-acme-pool-b-1", tenant="green-team", zone="us-central1-b"),
        service,
        endpoint_slice,
        job,
        service_account,
    ]
    return objects, nodes


def _published(objects: list[dict[str, Any]], nodes: list[dict[str, Any]], **kwargs: Any):
    snap = RawClusterSnapshot(cluster_id="cid-acme", nodes=nodes, objects=objects)
    raw = build_k8s_stack_record(snap, scrub=False)
    return raw, raw.anonymize(**kwargs)


def test_alias_tracks_a_withheld_value_under_its_key_and_says_nothing_across_keys():
    """Per-key aliases: equal key and value give equal aliases everywhere in the record, the
    same value under another key gives an unrelated alias, and an alias never leaves its record.
    """
    objects, nodes = _alias_stack()
    raw, pub = _published(objects, nodes)
    assert pub.validate() == []
    dumped = pub.model_dump_json()
    for private in (
        "blue-team",
        "green-team",
        "acme-internal.example",
        "us-central1-a",
        "us-central1-b",
        "gke-acme-pool",
        "tok-abc123",
    ):
        assert private not in dumped, f"{private} leaked"

    pods = objects_of(pub, "Pod")
    nodes_out = objects_of(pub, "Node")
    assert len(pods) == 3 and len(nodes_out) == 3
    node_by_name = {n["metadata"]["name"]: n for n in nodes_out}

    # 1. Same key, same value: one alias, on every object that carries it. `team` has no
    #    prefix, so its key is aliased too. The Service selector shows which alias it is.
    service = objects_of(pub, "Service")[0]
    ((selector_key, selector_value),) = service["spec"]["selector"].items()
    assert selector_key.startswith("REDACTED_KEY.") and selector_value.startswith("REDACTED_VALUE.")
    assert all(p["metadata"]["labels"][selector_key] == selector_value for p in pods)
    assert all("team" not in p["metadata"]["labels"] for p in pods)
    spread = pods[0]["spec"]["topologySpreadConstraints"][0]
    assert spread["labelSelector"]["matchLabels"] == {selector_key: selector_value}

    # 2. The zone label has a readable key and a withheld value. Nodes in one zone share an
    #    alias, the other zone has another, and a Pod's nodeSelector carries its Node's alias.
    zone = "topology.kubernetes.io/zone"
    zone_aliases = [n["metadata"]["labels"][zone] for n in nodes_out]
    assert all(is_withheld_token(z) for z in zone_aliases) and len(set(zone_aliases)) == 2
    for pod in pods:
        assert pod["spec"]["nodeSelector"][zone] == node_by_name[pod["spec"]["nodeName"]]["metadata"]["labels"][zone]

    # 3. Same value under different keys: unrelated aliases. "true" appears under a readable
    #    Node label key (whose value is public knowledge), a withheld Node label key, a
    #    withheld Pod label key, and two environment variables. Knowing what one of the five
    #    aliases stands for reveals none of the others.
    tenant_alias = nodes_out[0]["spec"]["taints"][0]["value"]
    a_node = nodes_out[0]["metadata"]["labels"]
    spot_alias = a_node["cloud.google.com/gke-spot"]
    (dedicated_alias,) = [v for k, v in a_node.items() if is_withheld_token(k) and v != tenant_alias]
    (tier_alias,) = [
        v
        for k, v in pods[0]["metadata"]["labels"].items()
        if is_withheld_token(k) and k != selector_key and v != "REDACTED_SECRET"
    ]
    env = {e["name"]: e["value"] for e in pods[0]["spec"]["containers"][0]["env"]}
    true_aliases = [spot_alias, dedicated_alias, tier_alias, env["ACME_REGION_HINT"], env["ACME_FEATURE_X"]]
    assert all(is_withheld_token(a) for a in true_aliases)
    assert len(set(true_aliases)) == 5
    # Within one key the alias is shared: every Node carries the same alias for gke-spot.
    assert {n["metadata"]["labels"]["cloud.google.com/gke-spot"] for n in nodes_out} == {spot_alias}

    # 4. A key and a value that are the same string never share an alias, and keys have
    #    their own marker.
    tenant_key_aliases = {t["key"] for n in nodes_out for t in n["spec"]["taints"]}
    assert len(tenant_key_aliases) == 1
    tenant_key = tenant_key_aliases.pop()
    assert tenant_key.startswith("REDACTED_KEY.")
    assert selector_key.startswith("REDACTED_KEY.") and selector_value.startswith("REDACTED_VALUE.")

    # 5. A toleration matches the taint it tolerates, and a nodeSelector or affinity term
    #    matches the Node label it selects: same key alias, same value alias.
    for pod in pods:
        node = node_by_name[pod["spec"]["nodeName"]]
        taint = node["spec"]["taints"][0]
        toleration = pod["spec"]["tolerations"][0]
        assert (toleration["key"], toleration["value"]) == (taint["key"], taint["value"])
        assert toleration["operator"] == "Equal" and toleration["effect"] == "NoSchedule"
        assert pod["spec"]["tolerations"][1] == {"operator": "Exists", "effect": "NoExecute", "tolerationSeconds": 300}
        assert pod["spec"]["nodeSelector"][tenant_key] == node["metadata"]["labels"][tenant_key] == taint["value"]
        term = pod["spec"]["affinity"]["nodeAffinity"]["requiredDuringSchedulingIgnoredDuringExecution"]["nodeSelectorTerms"][
            0
        ]
        assert term["matchExpressions"] == [{"key": tenant_key, "operator": "In", "values": [taint["value"]]}]
        # The annotation with the same key and value carries the same alias too.
        assert pod["metadata"]["annotations"][tenant_key] == taint["value"]
        # topologyKey and matchLabelKeys hold label keys: same rule, same alias.
        constraint = pod["spec"]["topologySpreadConstraints"][0]
        assert constraint["topologyKey"] == tenant_key
        assert constraint["matchLabelKeys"][0].startswith("REDACTED_KEY.") and constraint["matchLabelKeys"][1].startswith(
            "REDACTED_KEY."
        )
        assert (
            pod["spec"]["affinity"]["podAntiAffinity"]["requiredDuringSchedulingIgnoredDuringExecution"][0]["topologyKey"]
            == "kubernetes.io/hostname"
        )
    # Two tenants, two aliases.
    assert len({n["spec"]["taints"][0]["value"] for n in nodes_out}) == 2

    # 6. A label whose value names another object carries that object's pseudonym.
    for pod in pods:
        node = node_by_name[pod["spec"]["nodeName"]]
        labels = pod["metadata"]["labels"]
        assert node["metadata"]["labels"]["kubernetes.io/hostname"] == node["metadata"]["name"] == pod["spec"]["nodeName"]
        term = pod["spec"]["affinity"]["nodeAffinity"]["requiredDuringSchedulingIgnoredDuringExecution"]["nodeSelectorTerms"][
            0
        ]
        assert term["matchFields"] == [{"key": "metadata.name", "operator": "In", "values": [node["metadata"]["name"]]}]
        assert labels["statefulset.kubernetes.io/pod-name"] == pod["metadata"]["name"]
    job = objects_of(pub, "Job")[0]
    assert {p["metadata"]["labels"]["batch.kubernetes.io/job-name"] for p in pods} == {job["metadata"]["name"]}
    assert {p["metadata"]["labels"]["batch.kubernetes.io/controller-uid"] for p in pods} == {job["metadata"]["uid"]}
    endpoint_slice = objects_of(pub, "EndpointSlice")[0]
    assert endpoint_slice["metadata"]["labels"]["kubernetes.io/service-name"] == service["metadata"]["name"]
    service_account = objects_of(pub, "ServiceAccount")[0]
    assert {p["spec"]["serviceAccountName"] for p in pods} == {service_account["metadata"]["name"]}

    # 7. Names a cluster administrator chose are pseudonymized. Names Kubernetes defines stay.
    assert all(p["spec"]["priorityClassName"].startswith("priorityclass-") for p in pods)
    assert all(p["spec"]["priority"] == 100000 for p in pods)
    assert len({p["spec"]["schedulerName"] for p in pods}) == 1 and is_withheld_token(pods[0]["spec"]["schedulerName"])

    # 8. A secret gets no alias at all: a constant marker, on the label and on the env var.
    assert [v for p in pods for v in p["metadata"]["labels"].values() if v == "REDACTED_SECRET"] == ["REDACTED_SECRET"] * 3
    assert env["HF_TOKEN"] == "<REDACTED_ENV>"

    # 9. Every label key and value in the published record is valid under the Kubernetes
    #    label grammar, so standard selector libraries accept a scrubbed record.
    def _check_map(mapping: dict[str, Any], where: str) -> None:
        for key, value in mapping.items():
            assert _LABEL_KEY_RE.fullmatch(key) and len(key.rpartition("/")[2]) <= 63, f"{where}: invalid key {key!r}"
            assert _LABEL_VALUE_RE.fullmatch(value) and len(value) <= 63, f"{where}: invalid value {value!r}"

    for obj in pub.objects_at(-1):
        _check_map((obj.get("metadata") or {}).get("labels") or {}, f"{obj['kind']} labels")
    for pod in pods:
        _check_map(pod["spec"]["nodeSelector"], "nodeSelector")
        for tol in pod["spec"]["tolerations"]:
            if "key" in tol:
                _check_map({tol["key"]: tol.get("value", "")}, "toleration")
    for node in nodes_out:
        for taint in node["spec"]["taints"]:
            _check_map({taint["key"]: taint["value"]}, "taint")

    # 10. An alias means nothing outside its record. A second scrub of the same capture uses
    #     a new key: no alias and no pseudonym is shared, while the stack hash is the same.
    again = raw.anonymize()
    assert again.stack_hash == pub.stack_hash == raw.stack_hash
    alias_re = re.compile(r"(?:REDACTED_(?:VALUE|KEY)\.|<REDACTED_[A-Z_]+:|[a-z]+-)[0-9a-f]{12}\b")
    first = {m.group(0) for s in all_strings(pub.model_dump(mode="json")) for m in alias_re.finditer(s)}
    second = {m.group(0) for s in all_strings(again.model_dump(mode="json")) for m in alias_re.finditer(s)}
    # `run.uid` is the join key with the benchmark report. It is not an alias and stays the same.
    assert first & second == {pub.run.uid}
    assert len(first) > 30


def test_identifiers_share_one_alias_wherever_they_appear_and_secrets_get_none():
    """An address, path, or bucket URI gets the same alias in a typed field, in a flag value,
    and inside free text. A secret value never produces an alias.
    """
    objects, nodes = _alias_stack()
    objects[0]["spec"]["containers"][0]["args"] = [
        "Qwen/Qwen3-32B",
        "--download-dir=/mnt/acme/cache",
        "--api-key=sk-live-0123456789abcdef",
        "--advertise=10.96.0.42",
        "--weights",
        "gs://acme-weights/qwen3/v1",
    ]
    objects[1]["spec"]["containers"][0]["args"] = [
        "Qwen/Qwen3-32B",
        "--download-dir",
        "/mnt/acme/cache",
        "--api-key",
        "sk-live-fedcba9876543210",
        "--weights=gs://acme-weights/qwen3/v1",
    ]
    objects[2]["spec"]["containers"][0]["args"] = [
        "Qwen/Qwen3-32B",
        "--download-dir=/mnt/acme/other",
        "--weights=gs://acme-weights/qwen3/v2",
    ]
    _raw, pub = _published(objects, nodes)
    assert pub.validate() == []
    dumped = pub.model_dump_json()
    for private in ("/mnt/acme", "sk-live", "10.96.0.42", "acme-weights"):
        assert private not in dumped

    argvs = [p["spec"]["containers"][0]["args"] for p in objects_of(pub, "Pod")]
    argv_eq = next(a for a in argvs if any(x.startswith("--advertise=") for x in a))
    argv_sp = next(a for a in argvs if "--download-dir" in a)
    argv_other = next(a for a in argvs if len(a) == 3)
    marker = re.compile(r"<REDACTED_[A-Z_]+:([0-9a-f]{12})>")

    def alias_of(text: str) -> str:
        match = marker.search(text)
        assert match, text
        return match.group(1)

    # The same path, written as `--flag=value` in one Pod and as two argv elements in another.
    assert argv_eq[1] == f"--download-dir=<REDACTED_ARG:{alias_of(argv_eq[1])}>"
    assert argv_sp[1:3] == ["--download-dir", f"<REDACTED_ARG:{alias_of(argv_sp[2])}>"]
    assert alias_of(argv_eq[1]) == alias_of(argv_sp[2]) != alias_of(argv_other[1])
    # A secret flag: the constant marker in both forms, although the two keys differ.
    assert argv_eq[2] == "--api-key=<REDACTED_ARG>" and argv_sp[3:5] == ["--api-key", "<REDACTED_ARG>"]
    # The same bucket URI in two Pods' args, a different one in the third.
    assert argv_eq[4:6] == ["--weights", f"<REDACTED_BUCKET_URI:{alias_of(argv_eq[5])}>"]
    assert argv_sp[5] == f"--weights=<REDACTED_BUCKET_URI:{alias_of(argv_sp[5])}>"
    assert alias_of(argv_eq[5]) == alias_of(argv_sp[5]) != alias_of(argv_other[2])
    # The Service address in its typed field, and the same address inside a flag value.
    service = objects_of(pub, "Service")[0]
    assert argv_eq[3] == f"--advertise=<REDACTED_PRIVATE_IP:{alias_of(argv_eq[3])}>"
    assert service["spec"]["clusterIP"] == f"<REDACTED_IDENTITY:{alias_of(argv_eq[3])}>"
    assert service["spec"]["clusterIPs"] == [service["spec"]["clusterIP"]]


def test_namespace_and_object_names_are_rewritten_by_field_not_by_text_replacement():
    """A namespace called `vllm` must not turn the image `vllm/vllm-openai` into
    `ns-1a2b/ns-1a2b-openai`: that corrupts the value and tells the reader the namespace name.
    Names are rewritten where a field or a Kubernetes DNS name says they are names.
    """
    pod = _pod(
        "qwen3-0",
        "gke-acme-pool-a-1",
        args=[
            "Qwen/Qwen3-32B",
            "--endpoint=qwen3.vllm.svc.cluster.local:9002",
            "--peer=qwen3-0.qwen3.vllm.svc:8000",
            "--remote=router.shared-infra.svc.k8s.acme.corp:443",
            "--dns=kube-dns.kube-system.svc.cluster.local",
            "--namespace",
            "vllm",
            "--served-model-name=vllm",
        ],
    )
    pod["metadata"]["namespace"] = "vllm"
    service = {
        "apiVersion": "v1",
        "kind": "Service",
        "metadata": {"name": "qwen3", "namespace": "vllm", "uid": "uid-svc"},
        "spec": {"selector": {"app.kubernetes.io/name": "vllm"}},
    }
    grant = {
        "apiVersion": "gateway.networking.k8s.io/v1beta1",
        "kind": "ReferenceGrant",
        "metadata": {"name": "allow-routes", "namespace": "vllm", "uid": "uid-grant"},
        "spec": {
            "from": [{"group": "gateway.networking.k8s.io", "kind": "HTTPRoute", "namespace": "shared-infra"}],
            "to": [{"group": "", "kind": "Service", "name": "qwen3"}],
        },
    }
    _raw, pub = _published([pod, service, grant], [_node("gke-acme-pool-a-1", zone="us-central1-a", tenant="blue-team")])
    assert pub.validate() == []
    pod_out = objects_of(pub, "Pod")[0]
    svc_out = objects_of(pub, "Service")[0]
    container = pod_out["spec"]["containers"][0]
    ns = pod_out["metadata"]["namespace"]
    assert ns.startswith("ns-") and svc_out["metadata"]["namespace"] == ns

    # Public strings that happen to contain the namespace name are untouched.
    assert container["image"] == "vllm/vllm-openai:v0.11.0"
    assert container["command"] == ["vllm", "serve"]
    assert container["name"] == "vllm"
    assert container["args"][7] == "--served-model-name=vllm"
    assert pod_out["metadata"]["labels"]["app.kubernetes.io/name"] == "vllm"

    # A Kubernetes DNS name is rewritten label by label, with the pseudonyms the objects carry.
    svc_name = svc_out["metadata"]["name"]
    assert container["args"][1] == f"--endpoint={svc_name}.{ns}.svc.cluster.local:9002"
    assert container["args"][2] == f"--peer={pod_out['metadata']['name']}.{svc_name}.{ns}.svc:8000"
    # A Service in a namespace that was not captured, behind a site-specific cluster domain.
    remote = container["args"][3]
    assert re.fullmatch(r"--remote=service-[0-9a-f]{12}\.ns-[0-9a-f]{12}\.svc\.domain-[0-9a-f]{12}:443", remote)
    assert "acme" not in remote and "shared-infra" not in remote
    # A platform namespace is public vocabulary, so its service names stay readable.
    assert container["args"][4] == "--dns=kube-dns.kube-system.svc.cluster.local"
    # The namespace flag and the `namespace` field of a reference carry the same pseudonym.
    assert container["args"][5:7] == ["--namespace", ns]
    grant_out = objects_of(pub, "ReferenceGrant")[0]
    assert grant_out["spec"]["to"][0]["name"] == svc_name
    assert grant_out["spec"]["from"][0]["namespace"].startswith("ns-") and grant_out["spec"]["from"][0]["namespace"] != ns
    assert "shared-infra" not in pub.model_dump_json()


def test_two_values_never_share_an_alias_even_when_the_digest_is_cut_to_one_character(monkeypatch):
    """A truncated digest can collide. A collision would state that two different values are
    equal, so the scrubber lengthens the later alias instead of publishing the collision.
    """
    monkeypatch.setattr(scrub_module, "ALIAS_HEX_CHARS", 1)
    nodes = [_node("gke-acme-pool-a-1", zone="us-central1-a", tenant="blue-team")]
    pods = []
    for i in range(40):
        pod = _pod(f"qwen3-{i}", "gke-acme-pool-a-1")
        pod["metadata"]["labels"] = {"team": f"team-{i}"}
        pods.append(pod)
    _raw, pub = _published(pods, nodes)
    out = objects_of(pub, "Pod")
    assert len(out) == 40
    names = [p["metadata"]["name"] for p in out]
    teams = [next(iter(p["metadata"]["labels"].values())) for p in out]
    assert len(set(names)) == 40, "two Pods share a name pseudonym"
    assert len(set(teams)) == 40, "two different label values share an alias"
    assert all(is_withheld_token(t) for t in teams)
    assert max(len(t.rpartition(".")[2]) for t in teams) > 1  # some aliases had to grow


# ---------------------------------------------------------------------------------------
# Discovery-driven reading
# ---------------------------------------------------------------------------------------


def _policy(kind: str, name: str, target_kind: str, target_name: str, *, group: str = "networking.gke.io") -> dict[str, Any]:
    return {
        "apiVersion": f"{group}/v1",
        "kind": kind,
        "metadata": {"name": name, "namespace": "llm-d-prod", "uid": f"uid-{name}"},
        "spec": {
            "default": {"timeoutSec": 300},
            "targetRef": {
                "group": "inference.networking.k8s.io" if target_kind == "InferencePool" else "",
                "kind": target_kind,
                "name": target_name,
            },
        },
    }


def _network_policy(name: str, pod_selector: dict[str, Any]) -> dict[str, Any]:
    return {
        "apiVersion": "networking.k8s.io/v1",
        "kind": "NetworkPolicy",
        "metadata": {"name": name, "namespace": "llm-d-prod", "uid": f"uid-{name}"},
        "spec": {"podSelector": pod_selector, "policyTypes": ["Ingress"]},
    }


def _cluster_with_types_no_list_names() -> FakeApiServer:
    """The llm-d fixture stack, plus objects of types that no list in the collector names."""
    objects = llmd_pd_objects()
    for obj in objects:
        if obj["kind"] == "Pod" and obj["metadata"]["name"] == "unrelated-jupyter-0":
            obj["metadata"]["labels"] = {"app": "jupyter"}
    objects += [
        # Gateway API policy attachment of kinds the collector has never heard of.
        _policy("GCPBackendPolicy", "qwen3-backend-policy", "InferencePool", "qwen3-pool"),
        _policy("HealthCheckPolicy", "qwen3-health", "Service", "qwen3-epp-svc"),
        # The same kind attached to another team's Service.
        _policy("GCPBackendPolicy", "jupyter-backend-policy", "Service", "jupyter"),
        {
            "apiVersion": "v1",
            "kind": "Service",
            "metadata": {"name": "jupyter", "namespace": "llm-d-prod", "uid": "uid-svc-jupyter"},
            "spec": {"selector": {"app": "jupyter"}},
        },
        _network_policy("decode-ingress", {"matchLabels": {"llm-d.ai/role": "decode"}}),
        _network_policy("default-deny", {}),
        _network_policy("jupyter-only", {"matchLabels": {"app": "jupyter"}}),
        {
            "apiVersion": "policy/v1",
            "kind": "PodDisruptionBudget",
            "metadata": {"name": "decode-pdb", "namespace": "llm-d-prod", "uid": "uid-pdb"},
            "spec": {"minAvailable": 1, "selector": {"matchLabels": {"llm-d.ai/role": "decode"}}},
        },
        {
            "apiVersion": "gateway.networking.k8s.io/v1",
            "kind": "GRPCRoute",
            "metadata": {"name": "qwen3-grpc", "namespace": "llm-d-prod", "uid": "uid-grpcroute"},
            "spec": {
                "parentRefs": [{"name": "llm-d-gw", "namespace": "gateway-system"}],
                "rules": [
                    {"backendRefs": [{"group": "inference.networking.k8s.io", "kind": "InferencePool", "name": "qwen3-pool"}]}
                ],
            },
        },
        # Configuration Kubernetes cannot tie to a workload by reference.
        {
            "apiVersion": "v1",
            "kind": "ResourceQuota",
            "metadata": {"name": "gpu-quota", "namespace": "llm-d-prod", "uid": "uid-quota"},
            "spec": {"hard": {"requests.nvidia.com/gpu": "16"}},
        },
        {
            "apiVersion": "acme.example/v1",
            "kind": "LoraAdapter",
            "metadata": {"name": "sql-adapter", "namespace": "llm-d-prod", "uid": "uid-lora"},
            "spec": {"baseModelName": "qwen3-32b", "rank": 16},
        },
        # Objects that must never be read, or that nothing uses.
        {
            "apiVersion": "v1",
            "kind": "Secret",
            "metadata": {"name": "hf-token", "namespace": "llm-d-prod", "uid": "uid-secret"},
            "data": {"token": "aGZfU3VwZXJTZWNyZXQ="},
        },
        {
            "apiVersion": "coordination.k8s.io/v1",
            "kind": "Lease",
            "metadata": {"name": "epp-leader", "namespace": "llm-d-prod", "uid": "uid-lease"},
            "spec": {"holderIdentity": "qwen3-epp-0_8f3e", "renewTime": "2026-12-04T09:00:01.000000Z"},
        },
        {
            "apiVersion": "rbac.authorization.k8s.io/v1",
            "kind": "RoleBinding",
            "metadata": {"name": "bench-admins", "namespace": "llm-d-prod", "uid": "uid-rb"},
            "subjects": [{"kind": "User", "name": "someone@corp.example"}],
            "roleRef": {"apiGroup": "rbac.authorization.k8s.io", "kind": "Role", "name": "admin"},
        },
        {
            "apiVersion": "metrics.k8s.io/v1beta1",
            "kind": "PodMetrics",
            "metadata": {"name": "qwen3-decode-0", "namespace": "llm-d-prod"},
            "timestamp": "2026-12-04T09:00:00Z",
            "window": "30s",
            "containers": [{"name": "vllm", "usage": {"cpu": "7", "memory": "60Gi"}}],
        },
        h100_node(),
    ]
    return FakeApiServer(
        objects,
        extra_types={
            "gcpbackendpolicies.networking.gke.io": (
                "GCPBackendPolicy",
                "networking.gke.io",
                "v1",
                True,
                ("get", "list", "watch"),
            ),
            "healthcheckpolicies.networking.gke.io": (
                "HealthCheckPolicy",
                "networking.gke.io",
                "v1",
                True,
                ("get", "list", "watch"),
            ),
            "loraadapters.acme.example": ("LoraAdapter", "acme.example", "v1", True, ("get", "list", "watch")),
            "referencegrants.gateway.networking.k8s.io": (
                "ReferenceGrant",
                "gateway.networking.k8s.io",
                "v1beta1",
                True,
                ("get", "list", "watch"),
            ),
            # Cluster-scoped and not referenced by anything: never listed.
            "clusterthings.acme.example": ("ClusterThing", "acme.example", "v1", False, ("get", "list", "watch")),
            # Served, but not listable.
            "tokenreviews.acme.example": ("TokenReviewish", "acme.example", "v1", True, ("create",)),
        },
    )


def test_reader_lists_what_discovery_reports_and_the_record_holds_kinds_no_list_names():
    """The reader asks the API server what it serves and lists that. An object of a kind the
    collector has never heard of is recorded when it points at the stack, and left out when
    it points at another one. Secrets and Leases are never requested.
    """
    server = _cluster_with_types_no_list_names()
    reader = ApiServerReader(transport_factory=server)
    raw = capture_once(namespaces=["llm-d-prod", "gateway-system"], target_ref=TARGET, reader=reader, scrub=False)
    assert server.opened == 1 and server.closed == 1

    # What was asked for: discovery, then one list per listable namespaced type per namespace.
    listable = sorted(
        name
        for name, (_k, _g, _v, namespaced, verbs) in server.types.items()
        if namespaced
        and "list" in verbs
        and name not in ("secrets", "leases.coordination.k8s.io", "events", "events.events.k8s.io")
    )
    lists = [
        r.resourceAttributes
        for r in raw.kubernetes.observations[0].reads
        if r.resourceAttributes and r.resourceAttributes["verb"] == "list"
    ]
    for ns in ("llm-d-prod", "gateway-system"):
        listed_here = sorted(
            f"{a['resource']}.{a['group']}" if a["group"] else a["resource"]
            for a in lists
            if a.get("namespace") == ns and a["resource"] != "events"
        )
        assert listed_here == listable, ns
    assert not [path for path in server.requests if "/secrets" in path or "/leases" in path]
    assert not [path for path in server.requests if "clusterthings" in path or "tokenreviews" in path]
    assert [r.nonResourceAttributes["path"] for r in raw.kubernetes.observations[0].reads if r.nonResourceAttributes] == [
        "/version",
        "/api",
        "/apis",
    ]
    assert len(server.requests) == len(raw.kubernetes.observations[0].reads)  # every request is in the read log

    names = {(o["kind"], o["metadata"]["name"]) for o in raw.objects_at(-1)}
    # Kinds no list names, attached by a `{kind, name}` reference or by a Pod selector.
    for expected in (
        ("GCPBackendPolicy", "qwen3-backend-policy"),
        ("HealthCheckPolicy", "qwen3-health"),
        ("NetworkPolicy", "decode-ingress"),
        ("NetworkPolicy", "default-deny"),
        ("PodDisruptionBudget", "decode-pdb"),
        ("GRPCRoute", "qwen3-grpc"),
        ("HorizontalPodAutoscaler", "qwen3-hpa"),
        # Configuration nothing refers to.
        ("ResourceQuota", "gpu-quota"),
        ("LoraAdapter", "sql-adapter"),
    ):
        assert expected in names, f"{expected} missing"
    # Another team's objects in the same namespace, and objects nothing uses.
    for unexpected in (
        ("GCPBackendPolicy", "jupyter-backend-policy"),
        ("Service", "jupyter"),
        ("NetworkPolicy", "jupyter-only"),
        ("Pod", "unrelated-jupyter-0"),
        ("RoleBinding", "bench-admins"),
        ("PodMetrics", "qwen3-decode-0"),
        ("Lease", "epp-leader"),
        ("Secret", "hf-token"),
    ):
        assert unexpected not in names, f"{unexpected} recorded"
    # `default-deny` selects every Pod in the namespace, including the unrelated one. It is
    # recorded because it applies to the stack, and it is not followed to the other Pod.
    assert ("Pod", "unrelated-jupyter-0") not in names

    # A list response carries no type on its items. The reader stamps the type discovery reported.
    policy = next(o for o in raw.objects_at(-1) if o["kind"] == "GCPBackendPolicy")
    assert policy["apiVersion"] == "networking.gke.io/v1"
    assert policy["spec"]["targetRef"] == {
        "group": "inference.networking.k8s.io",
        "kind": "InferencePool",
        "name": "qwen3-pool",
    }

    # Published: the reference still resolves, under pseudonyms, and the record validates.
    pub = raw.anonymize()
    assert pub.validate() == []
    pool = objects_of(pub, "InferencePool")[0]
    policy_out = objects_of(pub, "GCPBackendPolicy")[0]
    assert policy_out["spec"]["targetRef"]["name"] == pool["metadata"]["name"]
    assert policy_out["spec"]["default"] == {"timeoutSec": 300}
    assert pub.stack_hash == raw.stack_hash


def test_reader_records_the_servers_own_status_follows_pages_and_supports_unaggregated_discovery(monkeypatch):
    monkeypatch.setattr(k8s_client, "LIST_PAGE_SIZE", 2)
    server = _cluster_with_types_no_list_names()
    server.forbidden = {"llm-d-prod/networkpolicies.networking.k8s.io", "nodes"}
    raw = capture_once(
        namespaces=["llm-d-prod", "gateway-system"],
        target_ref=TARGET,
        reader=ApiServerReader(transport_factory=server),
        scrub=False,
    )

    # Three stack Pods plus one unrelated: two pages of two.
    pod_pages = [p for p in server.requests if p.startswith("/api/v1/namespaces/llm-d-prod/pods?")]
    assert len(pod_pages) == 2 and "continue=2" in pod_pages[1]
    assert len(objects_of(raw, "Pod")) == 3

    # A refused read is logged with the Status object the API server returned, verbatim.
    reads = raw.kubernetes.observations[0].reads
    refused = [r for r in reads if r.status and r.status.get("status") == "Failure"]
    assert sorted(r.resourceAttributes["resource"] for r in refused) == ["networkpolicies", "nodes"]
    np_read = next(r for r in refused if r.resourceAttributes["resource"] == "networkpolicies")
    assert np_read.status["reason"] == "Forbidden" and np_read.status["code"] == 403
    assert "bench-runner@corp.example" in np_read.status["message"]
    assert objects_of(raw, "NetworkPolicy") == [] and objects_of(raw, "Node") == []
    # Published: the outcome stays, the text that names the caller does not.
    pub = raw.anonymize()
    np_pub = next(
        r
        for r in pub.kubernetes.observations[0].reads
        if r.resourceAttributes and r.resourceAttributes["resource"] == "networkpolicies"
    )
    assert np_pub.status == {"kind": "Status", "apiVersion": "v1", "status": "Failure", "reason": "Forbidden", "code": 403}
    assert "bench-runner" not in pub.model_dump_json()

    # An API server without aggregated discovery: one request per group version, same objects.
    legacy = _cluster_with_types_no_list_names()
    legacy.aggregated = False
    raw_legacy = capture_once(
        namespaces=["llm-d-prod", "gateway-system"],
        target_ref=TARGET,
        reader=ApiServerReader(transport_factory=legacy),
        scrub=False,
    )
    modern = _cluster_with_types_no_list_names()
    raw_modern = capture_once(
        namespaces=["llm-d-prod", "gateway-system"],
        target_ref=TARGET,
        reader=ApiServerReader(transport_factory=modern),
        scrub=False,
    )
    key = lambda rec: sorted((o["apiVersion"], o["kind"], o["metadata"]["name"]) for o in rec.objects_at(-1))  # noqa: E731
    assert key(raw_legacy) == key(raw_modern)
    assert raw_legacy.stack_hash == raw_modern.stack_hash
    discovery_paths = [
        r.nonResourceAttributes["path"] for r in raw_legacy.kubernetes.observations[0].reads if r.nonResourceAttributes
    ]
    assert "/apis/networking.gke.io/v1" in discovery_paths and "/api/v1" in discovery_paths

    # An unreachable API server: one read, no Status, no objects, and no invented outcome.
    down = _cluster_with_types_no_list_names()
    down.unreachable = True
    snap = ApiServerReader(transport_factory=down).snapshot(namespaces=["llm-d-prod"])
    assert [(r["nonResourceAttributes"]["path"], r["status"]) for r in snap.reads] == [("/version", None)]
    assert snap.objects == [] and snap.nodes is None


def test_reader_falls_back_to_the_fixed_lists_when_the_connection_cannot_be_opened():
    """Where `kubectl proxy` cannot open a unix socket, the reader that runs one kubectl per
    type from fixed lists is used. The read log shows which reader produced the record.
    """

    def _unavailable() -> Any:
        raise TransportUnavailableError("unix sockets are not available on this platform")

    fallback = FakeKubectlReader(llmd_pd_objects() + [h100_node()])
    reader = ApiServerReader(transport_factory=_unavailable, fallback=fallback)
    raw = capture_once(namespaces=["llm-d-prod", "gateway-system"], target_ref=TARGET, reader=reader, scrub=False)
    assert objects_of(raw, "InferencePool") and len(objects_of(raw, "Pod")) == 3
    listed = {
        r.resourceAttributes["resource"]
        for r in raw.kubernetes.observations[0].reads
        if r.resourceAttributes and r.resourceAttributes["verb"] == "list"
    }
    assert "networkpolicies" not in listed and "pods" in listed  # the fixed lists, visible in the read log
    with pytest.raises(TransportUnavailableError):
        ApiServerReader(transport_factory=_unavailable).snapshot(namespaces=["llm-d-prod"])


def test_attached_objects_are_not_followed_and_a_stack_scaled_to_zero_keeps_its_service():
    objects = llmd_pd_objects()
    shared_cfg = next(o for o in objects if o["kind"] == "ConfigMap" and o["metadata"]["name"] == "vllm-serve-cfg")
    jupyter = next(o for o in objects if o["metadata"]["name"] == "unrelated-jupyter-0")
    jupyter["metadata"]["labels"] = {"app": "jupyter"}
    # The unrelated Pod mounts the same ConfigMap as the stack and is selected by the same policy.
    jupyter.setdefault("spec", {}).setdefault("volumes", []).append(
        {"name": "cfg", "configMap": {"name": shared_cfg["metadata"]["name"]}}
    )
    objects.append(_network_policy("default-deny", {}))
    # A policy that points at the stack and also at another team's Service.
    multi = _policy("BackendTrafficPolicy", "shared-policy", "InferencePool", "qwen3-pool", group="gateway.envoyproxy.io")
    multi["spec"]["extraTargets"] = [{"kind": "Service", "name": "jupyter"}]
    objects += [
        multi,
        {
            "apiVersion": "v1",
            "kind": "Service",
            "metadata": {"name": "jupyter", "namespace": "llm-d-prod", "uid": "uid-svc-jupyter"},
            "spec": {"selector": {"app": "jupyter"}},
        },
    ]
    anchored = discover_anchored_graph(objects, target_ref=TARGET)
    names = {(o["kind"], o["metadata"]["name"]) for o in anchored.objects}
    assert ("NetworkPolicy", "default-deny") in names and ("BackendTrafficPolicy", "shared-policy") in names
    assert anchored.edges["uid:uid-default-deny"] == "selects_stack_pods"
    assert anchored.edges["uid:uid-shared-policy"] == "reference_to_stack"
    # Neither the shared ConfigMap, nor the shared policy, nor the namespace-wide policy
    # pulls the other team's Pod or Service into the record.
    assert ("Pod", "unrelated-jupyter-0") not in names and ("Service", "jupyter") not in names

    # A stack whose only route is a GRPCRoute. Routes are recognised by `spec.parentRefs`,
    # not by kind, in both directions and when a URL is resolved.
    grpc_route = {
        "apiVersion": "gateway.networking.k8s.io/v1",
        "kind": "GRPCRoute",
        "metadata": {"name": "qwen3-grpc", "namespace": "llm-d-prod", "uid": "uid-grpcroute"},
        "spec": {
            "hostnames": ["grpc.bench.example"],
            "parentRefs": [{"name": "llm-d-gw", "namespace": "gateway-system"}],
            "rules": [
                {"backendRefs": [{"group": "inference.networking.k8s.io", "kind": "InferencePool", "name": "qwen3-pool"}]}
            ],
        },
    }
    grpc_stack = [o for o in llmd_pd_objects() if o["kind"] != "HTTPRoute"] + [grpc_route]
    for target in (
        {"target_ref": "Gateway/gateway-system/llm-d-gw"},
        {"target_ref": TARGET},
        {"target_url": "https://grpc.bench.example"},
    ):
        found = {(o["kind"], o["metadata"]["name"]) for o in discover_anchored_graph(grpc_stack, **target).objects}
        assert {
            ("Gateway", "llm-d-gw"),
            ("GRPCRoute", "qwen3-grpc"),
            ("InferencePool", "qwen3-pool"),
            ("Pod", "qwen3-decode-0"),
        } <= found, target

    # Two claims made from one shared template. The template is a dependency of the first
    # claim. The second claim also references it, and that does not make it part of the stack.
    template = {
        "apiVersion": "extensions.agents.x-k8s.io/v1alpha1",
        "kind": "SandboxTemplate",
        "metadata": {"name": "python-runtime", "namespace": "agents", "uid": "uid-tpl"},
        "spec": {"podTemplate": {"spec": {"containers": [{"name": "runtime", "image": "python:3.12"}]}}},
    }

    def _claim(name: str) -> dict[str, Any]:
        return {
            "apiVersion": "extensions.agents.x-k8s.io/v1alpha1",
            "kind": "SandboxClaim",
            "metadata": {"name": name, "namespace": "agents", "uid": f"uid-claim-{name}"},
            "spec": {"sandboxTemplateRef": {"name": "python-runtime"}},
        }

    claims = discover_anchored_graph([template, _claim("mine"), _claim("theirs")], target_ref="SandboxClaim/agents/mine")
    assert {(o["kind"], o["metadata"]["name"]) for o in claims.objects} == {
        ("SandboxClaim", "mine"),
        ("SandboxTemplate", "python-runtime"),
    }
    assert claims.edges["uid:uid-tpl"] == "named_ref"

    # Without a target, every workload in the namespace is collected, so both stacks are.
    whole = {(o["kind"], o["metadata"]["name"]) for o in discover_workload_graph(objects).objects}
    assert {
        ("Pod", "unrelated-jupyter-0"),
        ("Service", "jupyter"),
        ("Pod", "qwen3-decode-0"),
        ("HTTPRoute", "qwen3-route"),
        ("Gateway", "llm-d-gw"),
    } <= whole

    # Scaled to zero: no Pod exists, the Service selector matches the Pod template instead.
    deployment = {
        "apiVersion": "apps/v1",
        "kind": "Deployment",
        "metadata": {"name": "idle-model", "namespace": "serving", "uid": "uid-idle"},
        "spec": {
            "replicas": 0,
            "selector": {"matchLabels": {"app": "idle-model"}},
            "template": {
                "metadata": {"labels": {"app": "idle-model"}},
                "spec": {"containers": [{"name": "vllm", "image": "vllm/vllm-openai:v0.11.0"}]},
            },
        },
    }
    idle_service = {
        "apiVersion": "v1",
        "kind": "Service",
        "metadata": {"name": "idle-model", "namespace": "serving", "uid": "uid-idle-svc"},
        "spec": {"selector": {"app": "idle-model"}},
    }
    scaled_object = {
        "apiVersion": "keda.sh/v1alpha1",
        "kind": "ScaledObject",
        "metadata": {"name": "idle-model", "namespace": "serving", "uid": "uid-idle-keda"},
        # KEDA's scaleTargetRef states no kind: the API defines Deployment as the default.
        "spec": {"scaleTargetRef": {"name": "idle-model"}, "minReplicaCount": 0, "maxReplicaCount": 4},
    }
    idle = discover_anchored_graph([deployment, idle_service, scaled_object], target_ref="Deployment/serving/idle-model")
    assert {(o["kind"], o["metadata"]["name"]) for o in idle.objects} == {
        ("Deployment", "idle-model"),
        ("Service", "idle-model"),
        ("ScaledObject", "idle-model"),
    }
    assert idle.edges["uid:uid-idle-keda"] == "reference_to_stack"

    # The same stack reached from the front door while it is scaled to zero (a cold-start
    # benchmark reads the cluster before any Pod exists). The Service selects no Pod, so it is
    # matched against the Pod template, and what the Deployment owns comes with it.
    monitor = {
        "apiVersion": "monitoring.googleapis.com/v1",
        "kind": "PodMonitoring",
        "metadata": {
            "name": "idle-model",
            "namespace": "serving",
            "uid": "uid-idle-monitor",
            "ownerReferences": [{"apiVersion": "apps/v1", "kind": "Deployment", "name": "idle-model", "uid": "uid-idle"}],
        },
        "spec": {"selector": {"matchLabels": {"app": "idle-model"}}, "endpoints": [{"port": "metrics", "interval": "15s"}]},
    }
    other = copy.deepcopy(deployment)
    other["metadata"].update({"name": "other-model", "uid": "uid-other"})
    other["spec"]["selector"] = {"matchLabels": {"app": "other-model"}}
    other["spec"]["template"]["metadata"]["labels"] = {"app": "other-model"}
    cold = discover_anchored_graph(
        [deployment, idle_service, scaled_object, monitor, other], target_ref="Service/serving/idle-model"
    )
    assert {(o["kind"], o["metadata"]["name"]) for o in cold.objects} == {
        ("Service", "idle-model"),
        ("Deployment", "idle-model"),
        ("ScaledObject", "idle-model"),
        ("PodMonitoring", "idle-model"),
    }
    assert cold.edges["uid:uid-idle"] == "service_pod_template"


# --- Found by checking published records of live clusters for raw identifiers -------------


def _system_daemonset(name: str, image: str) -> dict[str, Any]:
    return {
        "apiVersion": "apps/v1",
        "kind": "DaemonSet",
        "metadata": {"name": name, "namespace": "kube-system", "uid": f"uid-sys-{name}"},
        "spec": {"template": {"spec": {"containers": [{"name": name, "image": image}]}}},
    }


def test_registry_hosts_stay_whole_and_a_mirror_location_does_not_reach_the_stack_hash():
    """A registry rule must match a host from its first character.

    Found on a live GKE cluster: `gcr.io/gke-release/` was matched inside the host
    `<location>-artifactregistry.gcr.io`. That left half a host name in the record, published
    the cluster's region beside a Node whose region label was withheld, hid a public
    repository path, and made the stack hash of the system layer depend on the region.
    """
    digest = "sha256:" + "ab" * 32

    def _record(location: str, *, netd_tag: str = "v1.2.3"):
        zone = f"{location}-b"
        node = _node("gke-acme-pool-a-1", zone=zone, tenant="blue-team")
        node["metadata"]["labels"]["topology.kubernetes.io/region"] = location
        pod = _pod("qwen3-0", "gke-acme-pool-a-1", zone=zone)
        pod["spec"]["initContainers"] = [
            {"name": "regional-gcr", "image": "us.gcr.io/acme-internal-proj/tools/fetch:1"},
            {"name": "plain-gcr", "image": "gcr.io/acme-internal-proj/fetch:1"},
            {"name": "artifact-registry", "image": "us-docker.pkg.dev/acme-internal-proj/repo/fetch:1"},
            {"name": "gke-addon", "image": "gke.gcr.io/addon/sidecar:1"},
            {"name": "upstream", "image": "registry.k8s.io/pause:3.10"},
        ]
        netd = _system_daemonset(
            "netd", f"{location}-artifactregistry.gcr.io/gke-release/gke-release/netd:{netd_tag}@{digest}"
        )
        snap = RawClusterSnapshot(cluster_id=f"cid-{location}", nodes=[node], objects=[pod], cluster_infra=[netd])
        raw = build_k8s_stack_record(snap, scrub=False)
        return raw, raw.anonymize()

    raw_us, pub_us = _record("us-east1")
    raw_eu, pub_eu = _record("europe-west4")
    for pub in (pub_us, pub_eu):
        assert pub.validate() == []
        dumped = pub.model_dump_json()
        for private in ("us-east1", "europe-west4", "acme-internal-proj"):
            assert private not in dumped, private

    # The mirror keeps its host and its public repository path. Only the location is withheld.
    netd_image = objects_of(pub_us, "DaemonSet")[0]["spec"]["template"]["spec"]["containers"][0]["image"]
    assert re.fullmatch(
        rf"<REDACTED_LOCATION:[0-9a-f]{{12}}>-artifactregistry\.gcr\.io/gke-release/gke-release/netd:v1\.2\.3@{digest}",
        netd_image,
    ), netd_image

    images = {c["name"]: c["image"] for c in objects_of(pub_us, "Pod")[0]["spec"]["initContainers"]}
    # A host that names the owning project loses host and project together, never half a host.
    assert re.fullmatch(r"<REDACTED_REGISTRY:[0-9a-f]{12}>/tools/fetch:1", images["regional-gcr"]), images
    assert re.fullmatch(r"<REDACTED_REGISTRY:[0-9a-f]{12}>/fetch:1", images["plain-gcr"]), images
    assert re.fullmatch(r"<REDACTED_REGISTRY:[0-9a-f]{12}>/repo/fetch:1", images["artifact-registry"]), images
    # `gcr.io/` inside another host name is not a registry-and-project prefix.
    assert images["gke-addon"] == "gke.gcr.io/addon/sidecar:1"
    assert images["upstream"] == "registry.k8s.io/pause:3.10"
    # Three different private prefixes stay three different aliases.
    assert len({images[k].split("/")[0] for k in ("regional-gcr", "plain-gcr", "artifact-registry")}) == 3

    # The same stack in two regions has one stack hash. A different system image still changes it.
    assert raw_us.stack_hash == pub_us.stack_hash == raw_eu.stack_hash == pub_eu.stack_hash
    raw_newer, _pub_newer = _record("us-east1", netd_tag="v1.2.4")
    assert raw_newer.stack_hash != raw_us.stack_hash


def test_gke_labels_that_name_an_object_carry_that_objects_alias():
    """The GKE Gateway controller labels the objects it generates with the name of the
    InferencePool and of the Services they belong to. Those keys sit under a published prefix
    (`networking.gke.io/`), so on a live cluster their values put object names into a record
    that pseudonymizes object names. Such a value is written as the alias its object carries.
    """
    pool = {
        "apiVersion": "inference.networking.k8s.io/v1",
        "kind": "InferencePool",
        "metadata": {"name": "acme-chat-pool", "namespace": NS, "uid": "uid-pool"},
        "spec": {
            "selector": {"matchLabels": {"team": "blue"}},
            "targetPorts": [{"number": 8000}],
            "endpointPickerRef": {"name": "acme-chat-pool-epp", "port": {"number": 9002}},
        },
    }
    epp_service = {
        "apiVersion": "v1",
        "kind": "Service",
        "metadata": {"name": "acme-chat-pool-epp", "namespace": NS, "uid": "uid-epp-svc"},
        "spec": {"selector": {"app": "epp"}, "ports": [{"port": 9002}]},
    }
    generated_service = {
        "apiVersion": "v1",
        "kind": "Service",
        "metadata": {
            "name": "gke-acme-chat-pool-1a2b3c",
            "namespace": NS,
            "uid": "uid-gen-svc",
            "labels": {"networking.gke.io/inference-pool-name": "acme-chat-pool"},
            "annotations": {"networking.gke.io/inference-extension-ref-name": "acme-chat-pool-epp"},
            "ownerReferences": [
                {
                    "apiVersion": "inference.networking.k8s.io/v1",
                    "kind": "InferencePool",
                    "name": "acme-chat-pool",
                    "uid": "uid-pool",
                    "controller": True,
                }
            ],
        },
        "spec": {"selector": {"team": "blue"}, "clusterIP": "None"},
    }
    neg = {
        "apiVersion": "networking.gke.io/v1beta1",
        "kind": "ServiceNetworkEndpointGroup",
        "metadata": {
            "name": "k8s1-acme-neg",
            "namespace": NS,
            "uid": "uid-neg",
            "labels": {
                "networking.gke.io/service-name": "gke-acme-chat-pool-1a2b3c",
                "networking.gke.io/service-port": "8000",
                "networking.gke.io/managed-by": "neg-controller",
            },
            "ownerReferences": [
                {
                    "apiVersion": "v1",
                    "kind": "Service",
                    "name": "gke-acme-chat-pool-1a2b3c",
                    "uid": "uid-gen-svc",
                    "controller": True,
                }
            ],
        },
        "spec": {},
    }
    pod = _pod("qwen3-0", "gke-acme-pool-a-1")
    nodes = [_node("gke-acme-pool-a-1", zone="us-central1-a", tenant="blue-team")]
    _raw, pub = _published([pod, pool, epp_service, generated_service, neg], nodes)
    assert pub.validate() == []
    assert "acme-chat-pool" not in pub.model_dump_json()

    pool_out = objects_of(pub, "InferencePool")[0]
    services = {s["metadata"]["uid"]: s for s in objects_of(pub, "Service")}
    generated_out = next(s for s in services.values() if "labels" in s["metadata"])
    epp_out = next(s for s in services.values() if s is not generated_out)
    neg_out = objects_of(pub, "ServiceNetworkEndpointGroup")[0]

    # Each label can be followed to the object it names.
    assert generated_out["metadata"]["labels"]["networking.gke.io/inference-pool-name"] == pool_out["metadata"]["name"]
    assert (
        generated_out["metadata"]["annotations"]["networking.gke.io/inference-extension-ref-name"]
        == epp_out["metadata"]["name"]
    )
    assert pool_out["spec"]["endpointPickerRef"]["name"] == epp_out["metadata"]["name"]
    assert neg_out["metadata"]["labels"]["networking.gke.io/service-name"] == generated_out["metadata"]["name"]
    # Other labels of the same controller name no object and stay as written.
    assert neg_out["metadata"]["labels"]["networking.gke.io/service-port"] == "8000"
    assert neg_out["metadata"]["labels"]["networking.gke.io/managed-by"] == "neg-controller"
