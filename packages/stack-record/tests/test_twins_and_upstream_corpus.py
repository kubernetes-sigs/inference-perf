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

"""Adversarial near-twin corpus and verbatim upstream manifests, on the native-object record.

Ported from the first prototype's four-layer schema tests. The properties are the same, but
they are now established from published records only:

1. Blind bijection: single-knob-perturbed deployments, published with random salts and
   shuffled, are matched back 1-to-1 using nothing that identifies a cluster.
2. Clone collapse: the same stack in another cluster, namespace, registry mirror, and with
   another organisation's bookkeeping labels, has the same stack hash.
3. Identifying values seeded into every stack never reach a published record.
"""

from __future__ import annotations

import copy
import hashlib
import json
import random
import re
import tomllib
from pathlib import Path
from typing import Any

import yaml

from stack_record import (
    K8sStackRecord,
    RawClusterSnapshot,
    build_k8s_stack_record,
    evaluate_publication,
    non_resource_read,
)
from stack_record.scrub import is_withheld_token, pseudonymize
from tests.fixtures import (
    IMG_VLLM_B,
    ClusterSnapshotInput,
    build_aibrix,
    build_dynamo,
    build_kserve,
    build_llmd,
    build_multi_cluster_llmd,
    build_ray_serve,
    build_single_node,
    build_unknown_future_stack,
    clone_into_different_cluster,
)
from tests.k8s_fixtures import objects_of
from tests.upstream_sim import load_docs, simulate_reconciler

SERVER_VERSION = {"major": "1", "minor": "34", "gitVersion": "v1.34.1-gke.100", "platform": "linux/amd64"}


def _to_reader_output(cin: ClusterSnapshotInput) -> tuple[list[RawClusterSnapshot], list[dict[str, Any]]]:
    """Convert one fixture cluster into what a reader and the harness would hand the builder."""
    if not cin.reachable:
        return [RawClusterSnapshot(reads=[non_resource_read("get", "/version", status=None)])], []

    def _bind(objs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        # The legacy fixtures bind every Pod to a Node name that is not in their Node list.
        # Bind Pods to the first listed Node so Pod and Node belong to the same cluster.
        out = copy.deepcopy(objs)
        if cin.nodes:
            for obj in out:
                if obj.get("kind") == "Pod":
                    obj["spec"]["nodeName"] = cin.nodes[0]["metadata"]["name"]
        return out

    def _snap(objs: list[dict[str, Any]]) -> RawClusterSnapshot:
        return RawClusterSnapshot(
            cluster_id=cin.cluster_id,
            server_version=SERVER_VERSION,
            nodes=copy.deepcopy(cin.nodes),
            objects=_bind(objs),
        )

    snaps = [_snap(cin.live_objects_start)]
    if cin.live_objects_end is not None:
        snaps.append(_snap(cin.live_objects_end))

    out_of_band: list[dict[str, Any]] = []
    if cin.ray_dashboard_snapshot is not None:
        out_of_band.append(
            {"request": {"method": "GET", "path": "/api/serve/applications/"}, "response": cin.ray_dashboard_snapshot}
        )
    if cin.openai_models_probe is not None:
        out_of_band.append({"request": {"method": "GET", "path": "/v1/models"}, "response": cin.openai_models_probe})
    return snaps, out_of_band


def _records(inputs: list[ClusterSnapshotInput], *, scrub: bool = True, salt: str | None = None) -> list[K8sStackRecord]:
    """One record per cluster. A multi-cluster deployment is a set of records."""
    out = []
    for cin in inputs:
        snaps, oob = _to_reader_output(cin)
        out.append(build_k8s_stack_record(snaps, out_of_band=oob, scrub=scrub, salt=salt))
    return out


def _fingerprint(records: list[K8sStackRecord]) -> str:
    """Identity-free signature computed from published records only: each cluster's stack
    hash, which kinds changed during the run, and which reads failed (without namespaces)."""
    parts = []
    for rec in records:
        changes = sorted(
            f"{ev['type']} {ev['object']['apiVersion']}/{ev['object']['kind']}"
            for obs in rec.kubernetes.observations[1:]
            for ev in obs.events
        )
        failed = sorted(
            json.dumps(
                {
                    k: v
                    for k, v in (r.resourceAttributes or r.nonResourceAttributes or {}).items()
                    if k not in ("namespace", "name")
                },
                sort_keys=True,
            )
            for obs in rec.kubernetes.observations
            for r in obs.reads
            if not (isinstance(r.status, dict) and r.status.get("status") == "Success")
        )
        parts.append([rec.stack_hash, changes, failed])
    parts.sort(key=lambda p: json.dumps(p))
    return hashlib.sha256(json.dumps(parts).encode()).hexdigest()


def build_adversarial_near_twin_corpus() -> dict[str, list[ClusterSnapshotInput]]:
    """24 single-knob-perturbed deployments spanning every target stack."""
    return {
        # --- Single-node vLLM ---
        "01_single_vllm_baseline": build_single_node(),
        "02_single_vllm_image_digest_drift": build_single_node(image=IMG_VLLM_B),
        "03_single_vllm_webhook_env_injection": build_single_node(webhook_env=[{"name": "VLLM_USE_V1", "value": "1"}]),
        "04_single_vllm_model_revision_drift": build_single_node(model_rev="deadbeef9999"),
        "05_single_vllm_tpu_v6e_hardware": build_single_node(sku="tpu-v6e-slice", is_tpu=True),
        "06_single_vllm_host_sysctl_mutation": build_single_node(
            host_probe={
                "node_name": "gke-tpu-node-1",
                "sysctls": {"vm.max_map_count": 2097152},
                "startup_pip_installs": ["runai-model-streamer[gcs]==0.11.0"],
            }
        ),
        # --- llm-d ---
        "07_llmd_pd_baseline": build_llmd(),
        "08_llmd_keda_dryrun_true_2168": build_llmd(dry_run_keda=True),
        "09_llmd_epp_scorer_weight_drift": build_llmd(epp_scorer_weight="prefix-cache:5.0,queue:1.0"),
        "10_llmd_keda_scaled_mid_run": build_llmd(decode_start=4, decode_end=6),
        # --- NVIDIA Dynamo (three workload providers, Planner, LoRA) ---
        "11_dynamo_component_static_2p4d": build_dynamo(workload_provider="component"),
        "12_dynamo_grove_static_2p4d": build_dynamo(workload_provider="grove"),
        "13_dynamo_disaggregatedset_static_2p4d": build_dynamo(workload_provider="disaggregatedset"),
        "14_dynamo_grove_planner_shifted_4p2d": build_dynamo(
            workload_provider="grove", prefill_start=2, decode_start=4, prefill_end=4, decode_end=2
        ),
        "15_dynamo_grove_dynamic_lora": build_dynamo(workload_provider="grove", lora_name="customer-sql-adapter-v3"),
        # --- Ray Serve ---
        "16_ray_service_verified_baseline": build_ray_serve(),
        "17_ray_service_out_of_band_serve_deploy_drift": build_ray_serve(out_of_band_max_ongoing=256),
        "18_ray_service_dashboard_unreachable": build_ray_serve(dashboard_reachable=False),
        "19_ray_bare_cluster_cli_deploy_runtime_env_pip": build_ray_serve(
            bare_ray_cluster=True, runtime_env_pip=["vllm==0.9.1"]
        ),
        # --- Multi-cluster and emerging stacks ---
        "20_multicluster_karmada_complete": build_multi_cluster_llmd(worker2_reachable=True),
        "21_multicluster_karmada_worker2_unreachable": build_multi_cluster_llmd(worker2_reachable=False),
        "22_kserve_llminferenceservice": build_kserve(),
        "23_aibrix_stormservice": build_aibrix(),
        "24_unknown_future_stack": build_unknown_future_stack(),
    }


def test_blind_1_to_1_disambiguation_across_adversarial_twins_from_published_records():
    """22 of the 24 twins are told apart blind. The two that are not are stated here with the
    reason, so the limit is part of the contract instead of a surprise.
    """
    corpus = build_adversarial_near_twin_corpus()
    assert len(corpus) == 24

    # Ground truth index, built from one publication of every deployment.
    index: dict[str, list[str]] = {}
    for name, inputs in corpus.items():
        index.setdefault(_fingerprint(_records(inputs)), []).append(name)
    collisions = sorted(sorted(group) for group in index.values() if len(group) > 1)

    assert collisions == [
        # Host-level state (sysctls, pip installs at container start) is not served by the
        # Kubernetes API or by any out-of-band source this record has, so it is not recorded.
        ["01_single_vllm_baseline", "06_single_vllm_host_sysctl_mutation"],
        # The fixture's scorer weights live in a ConfigMap that no captured workload mounts
        # or references. A ConfigMap nothing uses is not published.
        ["07_llmd_pd_baseline", "09_llmd_epp_scorer_weight_drift"],
    ]
    # The second difference is in the unscrubbed record, at the native field.
    raw_07 = _records(corpus["07_llmd_pd_baseline"], scrub=False)[0]
    raw_09 = _records(corpus["09_llmd_epp_scorer_weight_drift"], scrub=False)[0]
    assert objects_of(raw_07, "ConfigMap")[0]["data"] == {"epp_scorer_weights": "prefix-cache:2.0"}
    assert objects_of(raw_09, "ConfigMap")[0]["data"] == {"epp_scorer_weights": "prefix-cache:5.0,queue:1.0"}

    # A second publication with fresh random salts, shuffled. Match each record set back.
    unambiguous = {group[0]: fp for fp, group in index.items() if len(group) == 1}
    assert len(unambiguous) == 20
    shuffled = [(name, _records(corpus[name])) for name in unambiguous]
    random.Random(42).shuffle(shuffled)
    matched: set[str] = set()
    for true_name, records in shuffled:
        candidates = index.get(_fingerprint(records), [])
        assert candidates == [true_name], f"blind mismatch for {true_name}: {candidates}"
        matched.add(true_name)
        for rec in records:
            assert rec.validate() == [], f"{true_name}: {rec.validate()}"
    assert matched == set(unambiguous)

    # What distinguishes a few of them, read from the native objects.
    def _single(name: str) -> K8sStackRecord:
        return _records(corpus[name])[0]

    baseline_pod = objects_of(_single("01_single_vllm_baseline"), "Pod")[0]
    injected_pod = objects_of(_single("03_single_vllm_webhook_env_injection"), "Pod")[0]
    assert baseline_pod["spec"]["containers"][0]["env"] == []
    assert injected_pod["spec"]["containers"][0]["env"] == [{"name": "VLLM_USE_V1", "value": "1"}]
    revision_pod = objects_of(_single("04_single_vllm_model_revision_drift"), "Pod")[0]
    assert "--revision=deadbeef9999" in revision_pod["spec"]["containers"][0]["args"]
    tpu_pod = objects_of(_single("05_single_vllm_tpu_v6e_hardware"), "Pod")[0]
    assert tpu_pod["spec"]["containers"][0]["resources"]["limits"] == {"google.com/tpu": "8"}
    keda = objects_of(_single("08_llmd_keda_dryrun_true_2168"), "ScaledObject")[0]
    assert keda["apiVersion"] == "keda.sh/v1alpha1" and keda["spec"]["dryRun"] is True
    # The unknown CRD needs no adapter: it is recorded as the object it is.
    future = objects_of(_single("24_unknown_future_stack"), "FutureServingCluster")[0]
    assert future["apiVersion"] == "future.ai/v1alpha1" and future["spec"] == {"customField": "enabled"}
    # Ray: the Serve application state comes verbatim from the dashboard API.
    ray_drift = _single("17_ray_service_out_of_band_serve_deploy_drift")
    assert ray_drift.out_of_band[0].request.path == "/api/serve/applications/"
    assert (
        ray_drift.out_of_band[0].response["applications"]["llm_app"]["deployments"]["LLMServer"]["max_ongoing_requests"] == 256
    )
    assert _single("18_ray_service_dashboard_unreachable").out_of_band[0].request.path == "/v1/models"
    # Multi-cluster: one record per cluster; the unreachable one holds a single read with no Status.
    unreachable = _records(corpus["21_multicluster_karmada_worker2_unreachable"])[2]
    assert (
        unreachable.kubernetes.observations[0].events == [] and unreachable.kubernetes.observations[0].reads[0].status is None
    )


def test_cross_cluster_clone_collapses_to_the_same_stack_hash():
    """Identical stacks in different clusters, namespaces, UIDs, private registry mirrors, and
    with extra organisation labels have the same stack hash, and share no identifier.
    """
    clone_targets = {
        "single_node": build_single_node(),
        "llmd": build_llmd(),
        "dynamo_grove": build_dynamo(workload_provider="grove"),
        "dynamo_planner": build_dynamo(
            workload_provider="grove", prefill_start=2, decode_start=4, prefill_end=4, decode_end=2
        ),
        "ray_serve": build_ray_serve(),
        "kserve": build_kserve(),
        "unknown_future_stack": build_unknown_future_stack(),
        "multicluster": build_multi_cluster_llmd(),
    }
    for label, orig_inputs in clone_targets.items():
        cloned_inputs = clone_into_different_cluster(orig_inputs, suffix="eu-west-prod-77")
        orig_recs = _records(orig_inputs)
        clone_recs = _records(cloned_inputs)
        assert [r.stack_hash for r in orig_recs] == [r.stack_hash for r in clone_recs], f"{label}: clone did not collapse"
        assert _fingerprint(orig_recs) == _fingerprint(clone_recs), label
        for orig, clone in zip(orig_recs, clone_recs, strict=True):
            # Different clusters stay distinguishable as runs: nothing identifying is shared.
            assert orig.run.cid != clone.run.cid
            orig_names = {o["metadata"]["name"] for o in orig.objects_at(0)}
            clone_names = {o["metadata"]["name"] for o in clone.objects_at(0)}
            assert not (orig_names & clone_names), label
            dumped = clone.model_dump_json()
            assert "gcp-proj-999111" not in dumped and "eu-west-prod-77" not in dumped and "cc-eu-west" not in dumped


def test_same_start_state_has_the_same_stack_hash_even_when_the_run_scales():
    """A static 2P:4D Dynamo run and one the Planner shifted to 4P:2D started from the same
    stack. The hash says so, and the difference is the list of changes during the run.
    """
    static_rec = _records(
        build_dynamo(workload_provider="grove", prefill_start=2, decode_start=4, prefill_end=2, decode_end=4)
    )[0]
    scaled_rec = _records(
        build_dynamo(workload_provider="grove", prefill_start=2, decode_start=4, prefill_end=4, decode_end=2)
    )[0]

    assert static_rec.stack_hash == scaled_rec.stack_hash
    assert static_rec.kubernetes.observations[1].events == []
    changes = sorted((ev["type"], ev["object"]["kind"]) for ev in scaled_rec.kubernetes.observations[1].events)
    assert changes == [
        ("ADDED", "Pod"),
        ("ADDED", "Pod"),
        ("DELETED", "Pod"),
        ("DELETED", "Pod"),
        ("MODIFIED", "DynamoGraphDeployment"),
    ]
    dgd = next(
        ev["object"] for ev in scaled_rec.kubernetes.observations[1].events if ev["object"]["kind"] == "DynamoGraphDeployment"
    )
    assert dgd["spec"]["components"] == {"prefill": {"replicas": 4}, "decode": {"replicas": 2}}
    rules = {i.rule for i in evaluate_publication(scaled_rec)}
    assert {"publication-pod-added", "publication-pod-deleted", "publication-replicas-changed"} <= rules

    # The unscrubbed record also says who changed the replica counts, in native managedFields.
    raw_scaled = _records(
        build_dynamo(workload_provider="grove", prefill_start=2, decode_start=4, prefill_end=4, decode_end=2), scrub=False
    )[0]
    raw_dgd = next(
        ev["object"] for ev in raw_scaled.kubernetes.observations[1].events if ev["object"]["kind"] == "DynamoGraphDeployment"
    )
    assert raw_dgd["metadata"]["managedFields"][0]["manager"] == "dynamo-dgdsa-controller"


def test_different_secrets_and_private_buckets_still_collapse_without_leaking():
    """Two identical clusters that differ only in an HF token, a private bucket, and an
    internal proxy address have the same stack hash, and none of those values is published.
    """
    a_inputs = build_single_node(
        cluster_id="cluster-prod-us",
        webhook_env=[
            {"name": "VLLM_USE_V1", "value": "1"},
            {"name": "HF_TOKEN", "value": "hf_SecretAlpha1111111111"},
            {"name": "INTERNAL_PROXY", "value": "10.128.1.10"},
        ],
    )
    b_inputs = build_single_node(
        cluster_id="cluster-prod-eu",
        webhook_env=[
            {"name": "VLLM_USE_V1", "value": "1"},
            {"name": "HF_TOKEN", "value": "hf_SecretBravo2222222222"},
            {"name": "INTERNAL_PROXY", "value": "10.128.2.20"},
        ],
    )
    a_inputs[0].live_objects_start[-1]["spec"]["containers"][0]["args"].append("--download-dir=gs://proj-us-111/weights")
    b_inputs[0].live_objects_start[-1]["spec"]["containers"][0]["args"].append("--download-dir=gs://proj-eu-222/weights")

    rec_a = _records(a_inputs)[0]
    rec_b = _records(b_inputs)[0]
    assert rec_a.stack_hash == rec_b.stack_hash
    for rec in (rec_a, rec_b):
        dumped = rec.model_dump_json()
        for leaked in (
            "hf_SecretAlpha",
            "hf_SecretBravo",
            "gs://proj-us-111",
            "gs://proj-eu-222",
            "10.128.1.10",
            "10.128.2.20",
        ):
            assert leaked not in dumped
        args = objects_of(rec, "Pod")[0]["spec"]["containers"][0]["args"]
        # A storage location is withheld with an alias (it is not a secret, so equal paths can be matched).
        assert re.fullmatch(r"--download-dir=<REDACTED_ARG:[0-9a-f]{12}>", args[-1]) and "--tensor-parallel-size=8" in args


CANARIES = [
    "gcp-secret-proj-99881",
    "hf_SuperSecretToken1234567890",
    "us-docker.pkg.dev/internal-corp-proj/",
    "alice@example.com",
    "10.128.44.99",
    "gs://internal-weights-bucket-777/llama",
    "https://internal-control.corp.example.com/api",
]


def _inject_canaries(inputs: list[ClusterSnapshotInput]) -> list[ClusterSnapshotInput]:
    """Plant synthetic secrets and identifiers in Pods, a ConfigMap, a Secret, and a CR."""
    out = copy.deepcopy(inputs)
    c0 = out[0]
    c0.cluster_name = "cluster-gcp-secret-proj-99881"
    c0.api_server_url = "https://internal-control.corp.example.com/api"

    def _seed(objects: list[dict[str, Any]]) -> None:
        namespace = objects[0]["metadata"]["namespace"]
        objects.append(
            {
                "apiVersion": "v1",
                "kind": "Secret",
                "metadata": {"name": "hf-secret", "namespace": namespace, "uid": "sec-1"},
                "data": {"HF_TOKEN": "hf_SuperSecretToken1234567890"},
            }
        )
        objects.append(
            {
                "apiVersion": "v1",
                "kind": "ConfigMap",
                "metadata": {
                    "name": "run-cfg",
                    "namespace": namespace,
                    "uid": "cm-canary",
                    "annotations": {"internal.corp/author": "alice@example.com"},
                },
                "data": {
                    "weights_uri": "gs://internal-weights-bucket-777/llama",
                    "api_token": "hf_SuperSecretToken1234567890",
                },
            }
        )
        for obj in objects:
            if obj.get("kind") == "Pod":
                c = obj["spec"]["containers"][0]
                c["env"] = [
                    {"name": "HF_TOKEN", "value": "hf_SuperSecretToken1234567890"},
                    {"name": "INTERNAL_HOST", "value": "10.128.44.99"},
                    {"name": "VLLM_USE_V1", "value": "1"},
                ]
                c["envFrom"] = [{"configMapRef": {"name": "run-cfg"}}]
                c["args"] = list(c.get("args") or []) + [
                    "--download-dir=gs://internal-weights-bucket-777/llama",
                    "--api-key=hf_SuperSecretToken1234567890",
                ]
                c["image"] = "us-docker.pkg.dev/internal-corp-proj/vllm:latest"
                obj["metadata"].setdefault("annotations", {})["corp/owner"] = "alice@example.com"
            elif obj.get("kind") == "RayService":
                obj["spec"]["serveConfigV2"] += "\n# owner: alice@example.com bucket: gs://internal-weights-bucket-777/llama\n"

    _seed(c0.live_objects_start)
    if c0.live_objects_end is not None:
        _seed(c0.live_objects_end)
    return out


def test_seeded_identifiers_do_not_leak_from_any_stack_including_an_unknown_crd():
    """The scrub policy needs no per-stack adapter: the same rules strip every seeded value
    from single-node, Dynamo, Ray, and a CRD it has never seen."""
    test_stacks = {
        "single_node": build_single_node(),
        "dynamo_grove": build_dynamo(workload_provider="grove", lora_name="sql-lora-v1"),
        "ray_serve": build_ray_serve(),
        "unknown_future_stack": build_unknown_future_stack(),
    }
    for label, inputs in test_stacks.items():
        seeded = _inject_canaries(inputs)
        raw_rec = _records(seeded, scrub=False)[0]
        # An unscrubbed record is refused by the consumer gate, and never holds a Secret object.
        assert "publication-not-anonymized" in {i.rule for i in evaluate_publication(raw_rec)}
        assert objects_of(raw_rec, "Secret") == []
        assert "hf_SuperSecretToken1234567890" in raw_rec.model_dump_json()  # still in env and args of the raw record

        pub_rec = raw_rec.anonymize()
        assert pub_rec.stack_hash == raw_rec.stack_hash, f"{label}: scrubbing changed the stack hash"
        assert pub_rec.validate() == [], f"{label}: {pub_rec.validate()}"
        serialized = pub_rec.model_dump_json()
        for canary in CANARIES:
            assert canary not in serialized, f"{label}: seeded value leaked after scrubbing: {canary}"
        # The ConfigMap the Pods consume as environment is published with every value withheld.
        run_cfg = next(c for c in objects_of(pub_rec, "ConfigMap") if "weights_uri" in c["data"])
        assert run_cfg["data"]["api_token"] == "<REDACTED_SECRET>"
        assert is_withheld_token(run_cfg["data"]["weights_uri"])


def test_blind_bijection_and_verbatim_user_config_across_11_real_upstream_stacks():
    """Every verbatim upstream manifest in the cited corpus is told apart blind after
    scrubbing, and what its author configured is still where the author put it.
    """
    corpus = {
        "dynamo_vllm_disagg": simulate_reconciler("dynamo_vllm_disagg.yaml", cluster_id="u1"),
        "dynamo_trtllm_planner": simulate_reconciler("dynamo_trtllm_disagg_planner.yaml", cluster_id="u2"),
        "dynamo_grove": simulate_reconciler(
            "dynamo_grove_input.yaml", cluster_id="u3", extra_docs=load_docs("dynamo_grove_output.yaml")
        ),
        "kuberay_qwen": simulate_reconciler(
            "kuberay_llm_serve.yaml", cluster_id="u4", ray_dashboard={"applications": {"llms": {"deployments": {}}}}
        ),
        "kuberay_deepseek": simulate_reconciler(
            "kuberay_deepseek.yaml", cluster_id="u5", ray_dashboard={"applications": {"llm_app": {"deployments": {}}}}
        ),
        "aibrix_qwen3_4p4d": simulate_reconciler("aibrix_qwen3_pd.yaml", cluster_id="u6"),
        "llmd_qwen3_4p4d": simulate_reconciler("llmd_qwen3_pd.yaml", cluster_id="u7"),
        "kserve_gpt_oss_pd": simulate_reconciler("kserve_pd_disagg.yaml", cluster_id="u8"),
        "ome_llama3_70b": simulate_reconciler("ome_llama3_70b.yaml", cluster_id="u9"),
        "lws_disaggregatedset": simulate_reconciler("lws_disaggregatedset_vllm.yaml", cluster_id="u10"),
        "lws_leaderworkerset": simulate_reconciler("lws_leaderworkerset_vllm.yaml", cluster_id="u11"),
    }
    salt = "upstream-corpus-salt"
    raw = {name: _records(inputs, scrub=False)[0] for name, inputs in corpus.items()}
    published = {name: rec.anonymize(salt=salt) for name, rec in raw.items()}

    index: dict[str, list[str]] = {}
    for name, rec in published.items():
        assert rec.validate() == [], f"{name}: {rec.validate()}"
        assert rec.stack_hash == raw[name].stack_hash
        index.setdefault(rec.stack_hash, []).append(name)
    assert not {h: g for h, g in index.items() if len(g) > 1}, "real upstream stacks collided"

    shuffled = [(name, raw[name].anonymize()) for name in corpus]  # fresh random salts
    random.Random(7).shuffle(shuffled)
    for true_name, rec in shuffled:
        assert index.get(rec.stack_hash) == [true_name]

    # argv fidelity over the whole corpus: same length, and every element is either the
    # author's string or that string with a redaction marker in place of a withheld value.
    elements = verbatim = 0
    for name in corpus:
        raw_pods = {pseudonymize("uid", p["metadata"]["uid"], salt): p for p in objects_of(raw[name], "Pod")}
        for pod in objects_of(published[name], "Pod"):
            raw_pod = raw_pods[pod["metadata"]["uid"]]
            for c_key in ("containers", "initContainers"):
                for raw_c, pub_c in zip(raw_pod["spec"].get(c_key) or [], pod["spec"].get(c_key) or [], strict=True):
                    for field in ("command", "args"):
                        raw_argv, pub_argv = raw_c.get(field), pub_c.get(field)
                        assert (raw_argv is None) == (pub_argv is None), f"{name}: {field} appeared or disappeared"
                        if raw_argv is None:
                            continue
                        assert len(raw_argv) == len(pub_argv), f"{name}: {field} changed length"
                        for raw_el, pub_el in zip(raw_argv, pub_argv, strict=True):
                            elements += 1
                            if raw_el == pub_el:
                                verbatim += 1
                            else:
                                assert "<REDACTED" in pub_el, f"{name}: {raw_el!r} became {pub_el!r}"
    assert elements > 100 and verbatim / elements > 0.9, (elements, verbatim)

    # Four upstream authors set tensor parallelism four different ways. Each is still exactly
    # where and how its author wrote it, and nothing restates it under a common name.
    llmd_args = [
        a
        for pod in objects_of(published["llmd_qwen3_4p4d"], "Pod")
        for c in pod["spec"]["containers"]
        for a in (c.get("args") or [])
    ]
    assert "--tensor-parallel-size=1" in llmd_args  # one argv element
    aibrix_commands = [
        s
        for pod in objects_of(published["aibrix_qwen3_4p4d"], "Pod")
        for c in pod["spec"]["containers"]
        for s in (c.get("command") or []) + (c.get("args") or [])
    ]
    assert any("--tensor-parallel-size=1" in s and "\n" in s for s in aibrix_commands)  # inside a shell script
    lws_args = [
        c.get("args") or c.get("command") or []
        for pod in objects_of(published["lws_leaderworkerset"], "Pod")
        for c in pod["spec"]["containers"]
    ]
    assert any(
        "--tensor-parallel-size" in argv and argv[argv.index("--tensor-parallel-size") + 1].isdigit() for argv in lws_args
    )  # two argv elements
    ray_service = objects_of(published["kuberay_deepseek"], "RayService")[0]
    serve_config = ray_service["spec"]["serveConfigV2"]
    assert isinstance(serve_config, str)  # a YAML document inside a string field of the CR
    engine_kwargs = yaml.safe_load(serve_config)["applications"][0]["args"]["llm_configs"][0]["engine_kwargs"]
    assert engine_kwargs["tensor_parallel_size"] == 8 and engine_kwargs["pipeline_parallel_size"] == 2
    for rec in published.values():
        assert '"tp"' not in rec.model_dump_json() and '"parallelism"' not in rec.model_dump_json()

    # Both side-by-side manifests hardcode a private IP as the node hostname selector.
    for name in ("aibrix_qwen3_4p4d", "llmd_qwen3_4p4d"):
        assert "192.168.0.7" not in published[name].model_dump_json()
        selectors = [
            p["spec"].get("nodeSelector") for p in objects_of(published[name], "Pod") if p["spec"].get("nodeSelector")
        ]
        assert selectors and all(s["kubernetes.io/hostname"].startswith("node-") for s in selectors)
    # The KubeRay manifest ships a Secret. It is never recorded, not even unscrubbed.
    assert any(d.get("kind") == "Secret" for d in load_docs("kuberay_llm_serve.yaml"))
    assert objects_of(raw["kuberay_qwen"], "Secret") == []
    # KServe and OME both name their CR `InferenceService`-like kinds. The API group tells them apart natively.
    assert objects_of(published["kserve_gpt_oss_pd"], "LLMInferenceService")[0]["apiVersion"].startswith("serving.kserve.io/")
    assert objects_of(published["ome_llama3_70b"], "InferenceService")[0]["apiVersion"].startswith("ome.io/")


def test_package_has_no_ml_or_load_generator_dependencies():
    pyproject = tomllib.loads((Path(__file__).resolve().parent.parent / "pyproject.toml").read_text())
    deps = [d.lower() for d in pyproject["project"]["dependencies"]]
    forbidden = ("torch", "transformers", "vllm", "sglang", "ray", "aiohttp", "locust", "kubernetes")
    for dep in deps:
        for bad in forbidden:
            assert bad not in dep, f"Heavy dependency leaked into core package: {dep}"
