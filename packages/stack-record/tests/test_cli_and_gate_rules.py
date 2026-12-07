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

"""CLI and remaining consumer-gate rules that the other modules do not exercise."""

from __future__ import annotations

import copy
import json
from typing import Any

import yaml

import stack_record.cli as cli
from stack_record import (
    PublicationPolicy,
    RawClusterSnapshot,
    ScrubPolicy,
    TargetUnresolvedError,
    build_k8s_stack_record,
    evaluate_publication,
)
from stack_record.scrub import DEFAULT_POLICY_PATH, is_withheld_token
from tests.k8s_fixtures import h100_node, llmd_pd_objects, objects_of

SERVER_VERSION = {"major": "1", "minor": "32", "gitVersion": "v1.32.2-gke.1297000", "platform": "linux/amd64"}
TARGET = "InferencePool/llm-d-prod/qwen3-pool"


def _snap(**kwargs: Any) -> RawClusterSnapshot:
    return RawClusterSnapshot(
        cluster_id="cid-cli",
        server_version=kwargs.pop("server_version", SERVER_VERSION),
        nodes=kwargs.pop("nodes", [h100_node()]),
        objects=kwargs.pop("objects", llmd_pd_objects()),
        **kwargs,
    )


def test_cli_validate_export_schema_and_unresolved_target_exit_code(tmp_path, capsys, monkeypatch):
    good = build_k8s_stack_record(_snap(), target_ref=TARGET, scrub=True)
    good_path = tmp_path / "good.json"
    good_path.write_text(good.model_dump_json(indent=2, exclude_none=True), encoding="utf-8")

    assert cli.main(["validate", str(good_path)]) == 0
    assert json.loads(capsys.readouterr().out) == []
    assert cli.main(["validate", "--publication-gate", str(good_path)]) == 0
    capsys.readouterr()

    # An unscrubbed record validates structurally but the consumer gate refuses it.
    raw = build_k8s_stack_record(_snap(), target_ref=TARGET, scrub=False)
    raw_path = tmp_path / "raw.json"
    raw_path.write_text(raw.model_dump_json(exclude_none=True), encoding="utf-8")
    assert cli.main(["validate", str(raw_path)]) == 0
    capsys.readouterr()
    assert cli.main(["validate", "--publication-gate", str(raw_path)]) == 1
    assert "publication-not-anonymized" in {i["rule"] for i in json.loads(capsys.readouterr().out)}

    # The exported schema names the upstream type of every payload field.
    assert cli.main(["export-schema", "--kind", "k8s"]) == 0
    schema = json.loads(capsys.readouterr().out)
    assert schema["additionalProperties"] is False
    assert "meta/v1 WatchEvent" in schema["$defs"]["Observation"]["properties"]["events"]["description"]
    assert "ResourceAttributes" in schema["$defs"]["Read"]["properties"]["resourceAttributes"]["description"]
    assert "ObjectReference" in schema["$defs"]["KubernetesSection"]["properties"]["targets"]["description"]
    assert cli.main(["export-schema", "--kind", "base"]) == 0
    assert json.loads(capsys.readouterr().out)["additionalProperties"] is True

    # A target that resolves to nothing: exit code 3 and no record on stdout.
    def _unresolved(**_kwargs: Any) -> Any:
        raise TargetUnresolvedError("target 'Service/x/y' matched no object in the namespaces read")

    monkeypatch.setattr(cli, "capture_once", _unresolved)
    assert cli.main(["capture", "-n", "x", "--target-ref", "Service/x/y"]) == 3
    captured = capsys.readouterr()
    assert captured.out == "" and "matched no object" in captured.err


def test_gate_rules_for_policy_mismatch_unidentified_accelerator_and_control_plane_change():
    # 1. A record scrubbed with a policy other than the one the consumer trusts.
    lax_dict = yaml.safe_load(DEFAULT_POLICY_PATH.read_text(encoding="utf-8"))
    lax_dict["allowed_public_env_keys"] = list(lax_dict["allowed_public_env_keys"]) + ["INTERNAL_BENCH_TAG"]
    lax_policy = ScrubPolicy.from_dict(lax_dict)
    lax_record = build_k8s_stack_record(_snap(), target_ref=TARGET, scrub=True, policy=lax_policy)
    assert lax_record.scrub_policy.digest == lax_policy.digest != ScrubPolicy.load().digest

    def _bench_tag(record: Any) -> str:
        decode = next(p for p in objects_of(record, "Pod") if p["metadata"]["labels"].get("llm-d.ai/role") == "decode")
        return next(e["value"] for e in decode["spec"]["containers"][0]["env"] if e["name"] == "INTERNAL_BENCH_TAG")

    default_record = build_k8s_stack_record(_snap(), target_ref=TARGET, scrub=True)
    assert is_withheld_token(_bench_tag(default_record))
    assert not is_withheld_token(_bench_tag(lax_record))  # the lax policy published the value
    assert [i.rule for i in evaluate_publication(lax_record)] == ["publication-scrub-policy-mismatch"]
    assert evaluate_publication(lax_record, scrub_policy=lax_policy) == []
    # The hash is defined by the policy, so it is not comparable across policies either.
    assert lax_record.stack_hash != default_record.stack_hash

    # 2. A Pod requests a GPU but its Node carries no label that identifies public hardware.
    anonymous_node = h100_node()
    anonymous_node["metadata"]["labels"].pop("cloud.google.com/gke-accelerator")
    unidentified = build_k8s_stack_record(_snap(nodes=[anonymous_node]), target_ref=TARGET, scrub=True)
    rules = [i.rule for i in evaluate_publication(unidentified)]
    assert set(rules) == {"publication-unidentified-accelerator"} and len(rules) == 2  # decode and prefill request GPUs
    # A consumer that publishes hardware identified by another label lists that label in its policy.
    nfd_node = copy.deepcopy(anonymous_node)
    nfd_node["metadata"]["labels"]["nvidia.com/gpu.product"] = "NVIDIA-H100-80GB-HBM3"
    nfd_dict = yaml.safe_load(DEFAULT_POLICY_PATH.read_text(encoding="utf-8"))
    nfd_dict["public_node_label_values"]["nvidia.com/gpu.product"] = ["NVIDIA-H100-80GB-HBM3"]
    nfd_policy = ScrubPolicy.from_dict(nfd_dict)
    nfd_record = build_k8s_stack_record(_snap(nodes=[nfd_node]), target_ref=TARGET, scrub=True, policy=nfd_policy)
    assert objects_of(nfd_record, "Node")[0]["metadata"]["labels"]["nvidia.com/gpu.product"] == "NVIDIA-H100-80GB-HBM3"
    assert evaluate_publication(nfd_record, scrub_policy=nfd_policy) == []

    # 3. A control plane upgrade during a run is visible as a different version.Info per observation.
    upgraded = {**SERVER_VERSION, "gitVersion": "v1.32.3-gke.1785000"}
    across_upgrade = build_k8s_stack_record([_snap(), _snap(server_version=upgraded)], target_ref=TARGET, scrub=True)
    assert [obs.server_version["gitVersion"] for obs in across_upgrade.kubernetes.observations] == [
        "v1.32.2-gke.1297000",
        "v1.32.3-gke.1785000",
    ]
    assert across_upgrade.kubernetes.observations[1].events == []

    # 4. The publication policy is a data file with a digest of its own, and rejects unknown keys.
    default_policy = PublicationPolicy.load()
    assert default_policy.digest.startswith("sha256:") and default_policy.policy_version == "0.1"
    try:
        PublicationPolicy.from_dict({"allow_pod_aded": True})
    except ValueError as exc:
        assert "allow_pod_aded" in str(exc)
    else:
        raise AssertionError("misspelled publication policy key was accepted")
