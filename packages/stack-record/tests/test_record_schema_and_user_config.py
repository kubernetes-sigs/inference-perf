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

"""The record schema holds only externally typed values, and whatever a user configured
appears exactly once, verbatim, where the user set it.

These tests are the guard for the design rule that the record defines no vocabulary of its
own: no enums, no normalized labels, no derived summaries, no defaults that assert a fact.
"""

from __future__ import annotations

import ast
import copy
import datetime
import enum
import hashlib
import json
from pathlib import Path
from typing import Any, Literal, get_origin

import yaml

import stack_record
from stack_record import (
    DockerObservation,
    DockerRead,
    DockerSection,
    HttpRequest,
    K8sStackRecord,
    KubernetesSection,
    Observation,
    OutOfBand,
    RawClusterSnapshot,
    Read,
    ScrubPolicyRef,
    StackRecord,
    build_k8s_stack_record,
)
from stack_record.scrub import is_withheld_token, pseudonymize
from tests.k8s_fixtures import (
    all_keys,
    h100_node,
    infra_baseline,
    objects_of,
    string_pointers,
    tpu_v6e_snapshot,
)

PKG_DIR = Path(stack_record.__file__).parent
SERVER_VERSION = {"major": "1", "minor": "32", "gitVersion": "v1.32.2-gke.1297000", "platform": "linux/amd64"}

# Every key the record itself defines. Everything below these is an upstream type.
ENVELOPE_FIELDS = {"kind", "version", "run", "producer", "derived_from"}
RECORD_FIELDS = {"stack_hash", "anonymized", "scrub_policy", "kubernetes", "docker", "out_of_band"}

# Names earlier iterations of the schema invented. None may ever come back as a key.
BANNED_KEYS = {
    "tp",
    "dp",
    "dp_local",
    "pp",
    "ep",
    "workers",
    "parallelism",
    "summary",
    "planes",
    "substrate",
    "hash_version",
    "runtime_stability",
    "capture_completeness",
    "skipped_scopes",
    "unverified_planes",
    "unobserved_scopes",
    "observation_mode",
    "lifecycle_observations",
    "checkpoints",
    "mutations",
    "cluster_metadata",
    "scrub_report",
    "anchor",
    "tool",
    "tool_version",
    "role",
    "severity",
    "taints_detected",
    "run_health",
    "accelerator",
    "physical_chips",
}


def _engine_pod(
    name: str,
    *,
    args: list[str] | None = None,
    command: list[str] | None = None,
    env: list[dict[str, Any]] | None = None,
    env_from: list[dict[str, Any]] | None = None,
    volumes: list[dict[str, Any]] | None = None,
    volume_mounts: list[dict[str, Any]] | None = None,
    image: str = "vllm/vllm-openai:v0.9.1",
) -> dict[str, Any]:
    container: dict[str, Any] = {
        "name": "engine",
        "image": image,
        "resources": {"limits": {"nvidia.com/gpu": "4"}},
    }
    if command is not None:
        container["command"] = command
    if args is not None:
        container["args"] = args
    if env is not None:
        container["env"] = env
    if env_from is not None:
        container["envFrom"] = env_from
    if volume_mounts is not None:
        container["volumeMounts"] = volume_mounts
    spec: dict[str, Any] = {"nodeName": "gke-prod-h100-pool-01", "containers": [container]}
    if volumes is not None:
        spec["volumes"] = volumes
    return {
        "apiVersion": "v1",
        "kind": "Pod",
        "metadata": {"name": name, "namespace": "bench", "uid": f"uid-{name}", "labels": {"llm-d.ai/role": "decode"}},
        "spec": spec,
        "status": {
            "phase": "Running",
            "containerStatuses": [
                {"name": "engine", "imageID": "docker.io/" + image.split(":")[0] + "@sha256:" + "a" * 64, "restartCount": 0}
            ],
        },
    }


def _user_config_snapshot() -> RawClusterSnapshot:
    """Six Pods that set engine parallelism six different ways (or not at all)."""
    pods = [
        # 1. vLLM long flag in `args`.
        _engine_pod(
            "vllm-flag", args=["vllm", "serve", "Qwen/Qwen3-32B", "--tensor-parallel-size=4", "--max-model-len=32768"]
        ),
        # 2. SGLang flags as separate argv elements.
        _engine_pod(
            "sglang-flags",
            command=["python3", "-m", "sglang.launch_server"],
            args=["--model-path", "Qwen/Qwen3-32B", "--tp-size", "4", "--dp-size", "2"],
            image="lmsysorg/sglang:v0.4.6",
        ),
        # 3. A flag no engine has today. The record must not need to know a flag to carry it.
        _engine_pod("future-flag", args=["serve", "--future-parallel-axis=7"]),
        # 4. The whole command line inside one shell string.
        _engine_pod(
            "shell-wrapped",
            command=["/bin/sh", "-c"],
            args=["exec vllm serve Qwen/Qwen3-32B --tensor-parallel-size 8 --data-parallel-size 2"],
        ),
        # 5. A mounted config file passed with --config.
        _engine_pod(
            "config-file",
            args=["vllm", "serve", "--config", "/etc/vllm/serve.yaml"],
            volumes=[{"name": "cfg", "configMap": {"name": "serve-config"}}],
            volume_mounts=[{"name": "cfg", "mountPath": "/etc/vllm"}],
        ),
        # 6. Environment variables, inline and through a ConfigMap.
        _engine_pod(
            "env-config",
            args=["vllm", "serve", "Qwen/Qwen3-32B"],
            env=[{"name": "VLLM_KV_CACHE_DTYPE", "value": "fp8"}],
            env_from=[{"configMapRef": {"name": "engine-env"}}],
        ),
    ]
    config_cm = {
        "apiVersion": "v1",
        "kind": "ConfigMap",
        "metadata": {"name": "serve-config", "namespace": "bench", "uid": "uid-cm-serve"},
        "data": {"serve.yaml": "# launch settings\ntensor-parallel-size: 2\nmax-model-len: 16384\n"},
    }
    env_cm = {
        "apiVersion": "v1",
        "kind": "ConfigMap",
        "metadata": {"name": "engine-env", "namespace": "bench", "uid": "uid-cm-env"},
        "data": {"SGLANG_DP_SIZE": "2", "TEAM_COST_CENTER": "cc-4411"},
    }
    return RawClusterSnapshot(
        cluster_id="cid-user-config",
        server_version=SERVER_VERSION,
        nodes=[h100_node()],
        objects=pods + [config_cm, env_cm],
        observed_at=datetime.datetime(2026, 12, 4, 9, 30, tzinfo=datetime.timezone.utc),
    )


def _pod(record: K8sStackRecord, raw_name: str, salt: str) -> dict[str, Any]:
    uid = pseudonymize("uid", f"uid-{raw_name}", salt) if record.anonymized else f"uid-{raw_name}"
    return next(o for o in objects_of(record, "Pod") if o["metadata"]["uid"] == uid)


def test_record_fields_are_the_envelope_plus_externally_typed_payloads():
    """The complete list of keys the record defines is pinned here. Adding one is a schema
    decision that has to change this test."""
    assert set(StackRecord.model_fields) == ENVELOPE_FIELDS | RECORD_FIELDS
    assert set(KubernetesSection.model_fields) == {"targets", "observations"}
    assert set(DockerSection.model_fields) == {"targets", "observations"}
    assert set(DockerObservation.model_fields) == {"time", "version", "info", "containers", "images", "networks", "reads"}
    assert set(DockerRead.model_fields) == {"path", "ok", "error"}
    assert set(Observation.model_fields) == {"time", "server_version", "events", "reads"}
    assert set(Read.model_fields) == {"resourceAttributes", "nonResourceAttributes", "status"}
    assert set(OutOfBand.model_fields) == {"target", "request", "response"}
    assert set(HttpRequest.model_fields) == {"method", "path"}
    assert set(ScrubPolicyRef.model_fields) == {"version", "digest"}

    # No enum and no closed string set anywhere in the record models, except the artifact `kind`.
    for model in (
        StackRecord,
        KubernetesSection,
        DockerSection,
        DockerObservation,
        DockerRead,
        Observation,
        Read,
        OutOfBand,
        HttpRequest,
        ScrubPolicyRef,
    ):
        for name, info in model.model_fields.items():
            if name == "kind":
                continue
            annotation = info.annotation
            assert get_origin(annotation) is not Literal, f"{model.__name__}.{name} is a closed string set"
            assert not (isinstance(annotation, type) and issubclass(annotation, enum.Enum)), (
                f"{model.__name__}.{name} is an enum"
            )

    # No Enum class anywhere in the package.
    for path in sorted(PKG_DIR.glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                bases = {b.id if isinstance(b, ast.Name) else getattr(b, "attr", "") for b in node.bases}
                assert not bases & {"Enum", "StrEnum", "IntEnum"}, f"enum class {node.name} in {path.name}"

    nodes, objs, infra = infra_baseline()
    snap = RawClusterSnapshot(cluster_id="c1", server_version=SERVER_VERSION, nodes=nodes, objects=objs, cluster_infra=infra)
    for scrub in (False, True):
        rec = build_k8s_stack_record(snap, target_ref="InferencePool/llm-d-prod/qwen3-pool", scrub=scrub)
        dumped = rec.model_dump(mode="json")
        assert set(dumped) == ENVELOPE_FIELDS | RECORD_FIELDS
        assert set(dumped["kubernetes"]) == {"targets", "observations"}
        for obs in dumped["kubernetes"]["observations"]:
            assert set(obs) == {"time", "server_version", "events", "reads"}
            for ev in obs["events"]:
                # meta/v1 WatchEvent wrapping a native API object.
                assert set(ev) == {"type", "object"}
                assert ev["type"] in ("ADDED", "MODIFIED", "DELETED")
                assert ev["object"]["apiVersion"] and ev["object"]["kind"]
        assert not (all_keys(dumped) & BANNED_KEYS), all_keys(dumped) & BANNED_KEYS
        assert rec.validate() == []


def test_user_configured_values_appear_once_verbatim_where_the_user_set_them():
    """`--tensor-parallel-size=4` lives in container args and nowhere else. A value the user
    did not set does not appear anywhere."""
    salt = "fixed-test-salt"
    snap = _user_config_snapshot()
    raw = build_k8s_stack_record(snap, scrub=False)
    rec = build_k8s_stack_record(snap, scrub=True, salt=salt)
    assert rec.validate() == []
    dumped = rec.model_dump(mode="json")

    # 1. argv arrays are identical element for element, raw versus published.
    for name in ("vllm-flag", "sglang-flags", "future-flag", "shell-wrapped", "config-file", "env-config"):
        raw_c = _pod(raw, name, salt)["spec"]["containers"][0]
        pub_c = _pod(rec, name, salt)["spec"]["containers"][0]
        assert pub_c.get("args") == raw_c.get("args"), name
        assert pub_c.get("command") == raw_c.get("command"), name

    # 2. The flag sits at exactly one JSON Pointer: the args element where the user wrote it.
    pointers = string_pointers(dumped, "--tensor-parallel-size=4")
    assert len(pointers) == 1
    assert pointers[0].startswith("/kubernetes/observations/0/events/")
    assert pointers[0].endswith("/object/spec/containers/0/args/3")

    # 3. Flags spelled another way stay spelled that way. Nothing is renamed to a common name.
    sglang_args = _pod(rec, "sglang-flags", salt)["spec"]["containers"][0]["args"]
    assert sglang_args == ["--model-path", "Qwen/Qwen3-32B", "--tp-size", "4", "--dp-size", "2"]
    assert _pod(rec, "future-flag", salt)["spec"]["containers"][0]["args"] == ["serve", "--future-parallel-axis=7"]
    assert _pod(rec, "shell-wrapped", salt)["spec"]["containers"][0]["args"] == [
        "exec vllm serve Qwen/Qwen3-32B --tensor-parallel-size 8 --data-parallel-size 2"
    ]

    # 4. The Pod that only set tensor parallelism says nothing about data parallelism:
    #    no key, no default "1", no mention at all.
    vllm_pod_text = json.dumps(_pod(rec, "vllm-flag", salt))
    for absent in ("data-parallel", "dp-size", "dp_size", "pipeline-parallel"):
        assert absent not in vllm_pod_text
    assert not (all_keys(dumped) & BANNED_KEYS)

    # 5. A config file keeps the user's keys and values. Nothing is added to it.
    cm = next(o for o in objects_of(rec, "ConfigMap") if "serve.yaml" in o["data"])
    assert isinstance(cm["data"]["serve.yaml"], str)
    assert yaml.safe_load(cm["data"]["serve.yaml"]) == {"tensor-parallel-size": 2, "max-model-len": 16384}

    # 6. Environment variables: the inline one stays in `env`; the one injected from a
    #    ConfigMap stays in that ConfigMap, and the Pod keeps the native reference to it.
    env_container = _pod(rec, "env-config", salt)["spec"]["containers"][0]
    assert env_container["env"] == [{"name": "VLLM_KV_CACHE_DTYPE", "value": "fp8"}]
    env_cm = next(o for o in objects_of(rec, "ConfigMap") if "SGLANG_DP_SIZE" in o["data"])
    assert env_container["envFrom"] == [{"configMapRef": {"name": env_cm["metadata"]["name"]}}]
    assert env_cm["data"]["SGLANG_DP_SIZE"] == "2"
    # A variable outside the env allowlist keeps its slot with the value withheld.
    assert is_withheld_token(env_cm["data"]["TEAM_COST_CENTER"])
    assert "cc-4411" not in json.dumps(dumped)
    assert len(string_pointers(dumped, "fp8")) == 1


def _assert_type_preserving(raw: Any, pub: Any, path: str) -> None:
    """`pub` must be a projection of `raw`: same JSON type at every path, no invented field."""
    if isinstance(pub, dict):
        assert isinstance(raw, dict), f"{path}: object in published form, {type(raw).__name__} in raw"
        for key, value in pub.items():
            if is_withheld_token(key):
                assert isinstance(value, str), f"{path}/{key}"
                continue
            assert key in raw, f"{path}/{key}: field does not exist in the raw object"
            _assert_type_preserving(raw[key], value, f"{path}/{key}")
    elif isinstance(pub, list):
        assert isinstance(raw, list), f"{path}: array in published form, {type(raw).__name__} in raw"
        assert len(pub) <= len(raw), f"{path}: published array is longer than the raw array"
        if len(pub) == len(raw):
            for i, (r, p) in enumerate(zip(raw, pub, strict=True)):
                _assert_type_preserving(r, p, f"{path}/{i}")
        else:
            # Whole elements were omitted (for example the auto-injected kube-api-access volume).
            for i, p in enumerate(pub):
                for r in raw:
                    try:
                        _assert_type_preserving(r, p, f"{path}/{i}")
                        break
                    except AssertionError:
                        continue
                else:
                    raise AssertionError(f"{path}/{i}: no raw element has this shape")
    elif isinstance(pub, bool) or pub is None:
        assert pub is raw or pub == raw, f"{path}: {pub!r} versus raw {raw!r}"
    elif isinstance(pub, (int, float)):
        assert isinstance(raw, (int, float)) and not isinstance(raw, bool), f"{path}: number versus raw {type(raw).__name__}"
        assert pub == raw, f"{path}: number changed from {raw!r} to {pub!r}"
    else:
        assert isinstance(pub, str) and isinstance(raw, str), f"{path}: string versus raw {type(raw).__name__}"


def test_published_objects_keep_native_json_types_and_never_gain_a_field():
    """Scrubbing may withhold a value or omit a field. It may not change an array into a
    string, add a field the API did not return, or change a number."""
    salt = "type-check-salt"
    nodes, objs, infra = infra_baseline()
    # Exercise the fields that used to be flattened into marker strings.
    decode = next(o for o in objs if o["metadata"]["name"] == "qwen3-decode-0")
    decode["spec"]["imagePullSecrets"] = [{"name": "regcred"}]
    decode["spec"]["serviceAccountName"] = "bench-sa"
    decode["spec"]["volumes"].extend(
        [
            {"name": "hf", "secret": {"secretName": "hf-token", "defaultMode": 420, "optional": True}},
            {"name": "cache", "persistentVolumeClaim": {"claimName": "model-cache"}},
            {"name": "kube-api-access-x7k2p", "projected": {"sources": []}},
        ]
    )
    decode["spec"]["containers"][0]["envFrom"] = [{"secretRef": {"name": "hf-secret"}, "prefix": "HF_"}]
    decode["spec"]["containers"][0]["env"].extend(
        [
            {"name": "HF_TOKEN", "valueFrom": {"secretKeyRef": {"name": "hf-secret", "key": "token"}}},
            {"name": "POD_IP", "valueFrom": {"fieldRef": {"fieldPath": "status.podIP"}}},
            {"name": "EMPTY_VAR"},
        ]
    )
    objs.append(
        {
            "apiVersion": "v1",
            "kind": "Service",
            "metadata": {"name": "decode-headless", "namespace": "llm-d-prod", "uid": "uid-svc-headless"},
            "spec": {"clusterIP": "None", "clusterIPs": ["None"], "selector": {"llm-d.ai/role": "decode", "app": "qwen3"}},
        }
    )
    tpu = tpu_v6e_snapshot()
    snaps = [
        RawClusterSnapshot(cluster_id="c1", server_version=SERVER_VERSION, nodes=nodes, objects=objs, cluster_infra=infra),
        tpu,
    ]
    checked = 0
    for snap in snaps:
        raw = build_k8s_stack_record(snap, scrub=False)
        pub = raw.anonymize(salt=salt)
        raw_by_uid = {
            pseudonymize("uid", str(o["metadata"]["uid"]), salt): o for o in raw.objects_at(0) if o["metadata"].get("uid")
        }
        for obj in pub.objects_at(0):
            raw_obj = raw_by_uid[obj["metadata"]["uid"]]
            _assert_type_preserving(raw_obj, obj, f"{obj['kind']}")
            checked += 1
    assert checked >= 20

    # Spot checks on the shapes that changed.
    pub_decode = next(
        o
        for o in build_k8s_stack_record(snaps[0], scrub=True, salt=salt).objects_at(0)
        if o["metadata"]["uid"] == pseudonymize("uid", "uid-decode-pod-1", salt)
    )
    spec = pub_decode["spec"]
    assert spec["imagePullSecrets"] == [{"name": spec["imagePullSecrets"][0]["name"]}]
    assert spec["imagePullSecrets"][0]["name"].startswith("secret-")
    hf_volume = next(v for v in spec["volumes"] if v["name"] == "hf")
    assert hf_volume["secret"] == {"secretName": hf_volume["secret"]["secretName"], "optional": True}
    env = {e["name"]: e for e in spec["containers"][0]["env"]}
    assert env["HF_TOKEN"]["valueFrom"]["secretKeyRef"]["key"] == "<REDACTED_SECRET>"
    # Both references to the same Secret carry the same pseudonym.
    assert env["HF_TOKEN"]["valueFrom"]["secretKeyRef"]["name"] == spec["containers"][0]["envFrom"][0]["secretRef"]["name"]
    assert env["POD_IP"] == {"name": "POD_IP", "valueFrom": {"fieldRef": {"fieldPath": "status.podIP"}}}
    assert env["EMPTY_VAR"] == {"name": "EMPTY_VAR"}
    assert all(not v["name"].startswith("kube-api-access-") for v in spec["volumes"])


def test_secret_flag_values_are_redacted_in_every_spelling_with_arity_preserved():
    """Regression: `--api-key` (hyphenated) used to pass through unredacted in args, in a
    config file, and inside a shell string."""
    secret = "hunter2-live-key"
    pods = [
        _engine_pod("eq-form", args=["vllm", "serve", "--api-key=" + secret, "--tensor-parallel-size=4"]),
        _engine_pod("two-token", args=["vllm", "serve", "--api-key", secret, "--tensor-parallel-size", "4"]),
        _engine_pod(
            "shell",
            command=["sh", "-c", f"exec vllm serve Qwen/Qwen3-32B --api-key {secret} --tensor-parallel-size 4"],
        ),
        _engine_pod(
            "config",
            args=["vllm", "serve", "--config", "/etc/vllm/serve.yaml"],
            volumes=[{"name": "cfg", "configMap": {"name": "serve-config"}}],
            volume_mounts=[{"name": "cfg", "mountPath": "/etc/vllm"}],
        ),
        _engine_pod("env", env=[{"name": "VLLM_API_KEY", "value": secret}, {"name": "VLLM_USE_V1", "value": "1"}]),
    ]
    cm = {
        "apiVersion": "v1",
        "kind": "ConfigMap",
        "metadata": {"name": "serve-config", "namespace": "bench", "uid": "uid-cm-serve"},
        "data": {"serve.yaml": f"api-key: {secret}\ntensor-parallel-size: 4\nhf_token: {secret}\n"},
    }
    snap = RawClusterSnapshot(cluster_id="c1", server_version=SERVER_VERSION, nodes=[h100_node()], objects=pods + [cm])
    salt = "s"
    rec = build_k8s_stack_record(
        snap,
        out_of_band=[
            {
                "target": {"apiVersion": "v1", "kind": "Pod", "namespace": "bench", "name": "eq-form", "uid": "uid-eq-form"},
                "request": {"method": "GET", "path": "/get_server_info"},
                "response": {"api_key": secret, "tp_size": 4, "nested": {"hf_token": secret}},
            }
        ],
        scrub=True,
        salt=salt,
    )
    assert secret not in rec.model_dump_json()
    assert rec.validate() == []

    assert _pod(rec, "eq-form", salt)["spec"]["containers"][0]["args"] == [
        "vllm",
        "serve",
        "--api-key=<REDACTED_ARG>",
        "--tensor-parallel-size=4",
    ]
    assert _pod(rec, "two-token", salt)["spec"]["containers"][0]["args"] == [
        "vllm",
        "serve",
        "--api-key",
        "<REDACTED_ARG>",
        "--tensor-parallel-size",
        "4",
    ]
    assert _pod(rec, "shell", salt)["spec"]["containers"][0]["command"] == [
        "sh",
        "-c",
        "exec vllm serve Qwen/Qwen3-32B --api-key <REDACTED_ARG> --tensor-parallel-size 4",
    ]
    cfg = yaml.safe_load(next(o for o in objects_of(rec, "ConfigMap"))["data"]["serve.yaml"])
    assert cfg == {"api-key": "<REDACTED_SECRET>", "tensor-parallel-size": 4, "hf_token": "<REDACTED_SECRET>"}
    assert _pod(rec, "env", salt)["spec"]["containers"][0]["env"] == [
        {"name": "VLLM_API_KEY", "value": "<REDACTED_ENV>"},
        {"name": "VLLM_USE_V1", "value": "1"},
    ]
    oob = rec.out_of_band[0]
    assert oob.response == {"api_key": "<REDACTED_SECRET>", "tp_size": 4, "nested": {"hf_token": "<REDACTED_SECRET>"}}
    assert oob.target["uid"] == _pod(rec, "eq-form", salt)["metadata"]["uid"]


def test_stack_hash_is_the_same_for_raw_and_published_and_does_not_depend_on_the_salt():
    snap = _user_config_snapshot()
    raw = build_k8s_stack_record(snap, scrub=False)
    a = build_k8s_stack_record(snap, scrub=True, salt="salt-a")
    b = build_k8s_stack_record(snap, scrub=True)  # random salt
    assert raw.stack_hash == a.stack_hash == b.stack_hash
    assert (
        a.kubernetes.observations[0].events[0]["object"]["metadata"]["name"]
        != b.kubernetes.observations[0].events[0]["object"]["metadata"]["name"]
    )
    # The record names the policy that defines the hash, whether or not it was applied to the content.
    assert raw.anonymized is False and a.anonymized is True
    assert raw.scrub_policy == a.scrub_policy
    assert raw.scrub_policy.digest == stack_record.ScrubPolicy.load().digest

    # A different control plane version is a different stack.
    other = copy.deepcopy(snap)
    other.server_version = {**SERVER_VERSION, "minor": "33", "gitVersion": "v1.33.1-gke.100"}
    assert build_k8s_stack_record(other, scrub=True).stack_hash != a.stack_hash
    # One changed flag is a different stack.
    flagged = copy.deepcopy(snap)
    flagged.objects[0]["spec"]["containers"][0]["args"][3] = "--tensor-parallel-size=8"
    assert build_k8s_stack_record(flagged, scrub=True).stack_hash != a.stack_hash


def test_withheld_values_cannot_be_confirmed_by_guessing_but_a_change_is_visible_within_a_record():
    """A withheld value is replaced by a marker keyed with a per-run random salt. Two runs
    give different markers for the same value, so a reader cannot test a guess. Inside one
    record the marker changes when the value does."""

    def _deployment(window: str) -> dict[str, Any]:
        return {
            "apiVersion": "apps/v1",
            "kind": "Deployment",
            "metadata": {"name": "vllm", "namespace": "bench", "uid": "uid-dep", "generation": 1 if window == "50" else 2},
            "spec": {
                "replicas": 1,
                "template": {
                    "spec": {
                        "containers": [
                            {
                                "name": "engine",
                                "image": "vllm/vllm-openai:v0.9.1",
                                "env": [{"name": "CUSTOM_SCHED_WINDOW", "value": window}],
                            }
                        ]
                    }
                },
            },
        }

    def _snap(window: str) -> RawClusterSnapshot:
        return RawClusterSnapshot(cluster_id="c1", server_version=SERVER_VERSION, nodes=[], objects=[_deployment(window)])

    def _token(rec: K8sStackRecord, index: int) -> str:
        dep = next(o for o in rec.objects_at(index) if o["kind"] == "Deployment")
        return dep["spec"]["template"]["spec"]["containers"][0]["env"][0]["value"]

    rec1 = build_k8s_stack_record([_snap("50"), _snap("100")], scrub=True)
    rec2 = build_k8s_stack_record([_snap("50"), _snap("100")], scrub=True)

    before, after = _token(rec1, 0), _token(rec1, 1)
    assert is_withheld_token(before) and is_withheld_token(after)
    assert before != after, "a change of a withheld value must be visible inside one record"
    assert [ev["type"] for ev in rec1.kubernetes.observations[1].events] == ["MODIFIED"]
    assert _token(rec2, 0) != before, "markers must not be comparable across records"

    text = rec1.model_dump_json()
    for guess in ("50", "100"):
        assert hashlib.sha256(guess.encode()).hexdigest()[:12] not in text
    # The stack hash cannot be used to confirm a guess either: it does not see withheld values.
    assert (
        build_k8s_stack_record(_snap("50"), scrub=True).stack_hash
        == build_k8s_stack_record(_snap("100"), scrub=True).stack_hash
    )
    # The unscrubbed record keeps the exact values for whoever holds it.
    raw = build_k8s_stack_record([_snap("50"), _snap("100")], scrub=False)
    assert _token(raw, 0) == "50" and _token(raw, 1) == "100"
