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

"""BLIS merge-blocker tests: disaggregated P/D + EPP capture, env/DNS leak closure,
private-image /server_info gate, and multi-platform StackRecord envelope invariants.
"""

from __future__ import annotations

import copy
import datetime
from typing import Any

from stack_record import (
    HttpRequest,
    OutOfBand,
    PolicyScrubber,
    RawClusterSnapshot,
    Run,
    ScrubPolicy,
    ScrubPolicyRef,
    StackRecord,
    build_k8s_stack_record,
    compute_stack_hash,
    evaluate_publication,
    object_reference,
)
from stack_record.scrub import is_withheld_token
from tests.k8s_fixtures import h100_node, llmd_pd_objects, objects_of

SERVER_VERSION = {"major": "1", "minor": "32", "gitVersion": "v1.32.2-gke.1297000", "platform": "linux/amd64"}


def _disaggregated_blis_snapshot(*, private_decode_image: bool = False) -> tuple[RawClusterSnapshot, dict[str, Any]]:
    """Build a disaggregated llm-d snapshot with distinct prefill, decode, and EPP settings."""
    objs = copy.deepcopy(llmd_pd_objects())
    decode_pod = next(
        o for o in objs if o["kind"] == "Pod" and (o["metadata"].get("labels") or {}).get("llm-d.ai/role") == "decode"
    )
    prefill_pod = next(
        o for o in objs if o["kind"] == "Pod" and (o["metadata"].get("labels") or {}).get("llm-d.ai/role") == "prefill"
    )

    decode_c = decode_pod["spec"]["containers"][0]
    decode_c["args"] = [
        "serve",
        "Qwen/Qwen3-32B",
        "--tensor-parallel-size=8",
        "--max-model-len=32768",
        "--gpu-memory-utilization=0.92",
        "--kv-cache-dtype=fp8",
        "--block-size=16",
        "--kv-transfer-config",
        '{"kv_connector":"NixlConnector","kv_role":"kv_consumer"}',
    ]
    decode_c["env"] = [
        {"name": "VLLM_USE_V1", "value": "1"},
        {"name": "VLLM_ATTENTION_BACKEND", "value": "FLASHINFER"},
        {"name": "NCCL_DEBUG", "value": "WARN"},
        {"name": "TORCH_COMPILE_DISABLE", "value": "0"},
        {"name": "FLASHINFER_WORKSPACE_SIZE", "value": "4294967296"},
        # Identity keys under allowlisted prefixes that MUST be withheld:
        {"name": "TPU_NAME", "value": "gke-secret-tpu-slice-01"},
        {"name": "TPU_WORKER_HOSTNAMES", "value": "10.128.0.4,10.128.0.5"},
        {"name": "DYN_NAMESPACE", "value": "benchmark-bench-user-private"},
        {"name": "VLLM_HOST_IP", "value": "10.200.1.99"},
        {"name": "VLLM_NIXL_SIDE_CHANNEL_HOST", "value": "decode-0.llm-d-prod.pod.cluster.local"},
        # Cluster DNS inside an allowlisted runtime env var:
        {"name": "DYN_NATS_SERVER", "value": "nats://nats-headless.benchmark-secret.svc.cluster.local:4222"},
    ]
    if private_decode_image:
        decode_c["image"] = "us-central1-docker.pkg.dev/secret-internal-proj/vllm/vllm-openai:v0.11.0"
        decode_pod["status"]["containerStatuses"][0]["imageID"] = (
            "us-central1-docker.pkg.dev/secret-internal-proj/vllm/vllm-openai@sha256:" + "d" * 64
        )
    else:
        decode_c["image"] = "docker.io/vllm/vllm-openai:v0.11.0"
        decode_pod["status"]["containerStatuses"][0]["imageID"] = "docker.io/vllm/vllm-openai@sha256:" + "d" * 64

    prefill_c = prefill_pod["spec"]["containers"][0]
    prefill_c["args"] = [
        "serve",
        "Qwen/Qwen3-32B",
        "--tensor-parallel-size=4",
        "--max-model-len=32768",
        "--gpu-memory-utilization=0.85",
        "--kv-cache-dtype=auto",
        "--block-size=32",
        "--kv-transfer-config",
        '{"kv_connector":"NixlConnector","kv_role":"kv_producer"}',
    ]
    prefill_c["env"] = [
        {"name": "VLLM_USE_V1", "value": "1"},
        {"name": "TORCH_CUDA_ARCH_LIST", "value": "9.0"},
        {"name": "FLASHINFER_ENABLE_FP8", "value": "1"},
        {"name": "VLLM_HOST_IP", "value": "10.200.1.88"},
    ]
    prefill_c["image"] = "docker.io/vllm/vllm-openai:v0.11.0-prefill"
    prefill_pod["status"]["containerStatuses"][0]["imageID"] = "docker.io/vllm/vllm-openai@sha256:" + "e" * 64

    snap = RawClusterSnapshot(
        cluster_id="gke-prod-us-central1-blis",
        server_version=SERVER_VERSION,
        nodes=[h100_node()],
        objects=objs,
    )
    return snap, decode_pod


def test_disaggregated_pd_and_epp_capture_satisfies_blis_asks_without_identity_leaks():
    """Target-rooted capture retains distinct prefill, decode, and EPP configs while withholding
    identity env vars (TPU_NAME, TPU_WORKER_HOSTNAMES, DYN_NAMESPACE, VLLM_HOST_IP) and cluster DNS.
    """
    snap, _ = _disaggregated_blis_snapshot(private_decode_image=False)
    rec = build_k8s_stack_record(
        snap,
        target_ref="InferencePool/llm-d-prod/qwen3-pool",
        scrub=True,
    )
    assert rec.validate() == []
    assert evaluate_publication(rec) == []

    pods = objects_of(rec, "Pod")
    decode = next(p for p in pods if (p["metadata"].get("labels") or {}).get("llm-d.ai/role") == "decode")
    prefill = next(p for p in pods if (p["metadata"].get("labels") or {}).get("llm-d.ai/role") == "prefill")

    # 1. Distinct real vLLM CLI flags for prefill vs decode survive verbatim.
    decode_args = decode["spec"]["containers"][0]["args"]
    prefill_args = prefill["spec"]["containers"][0]["args"]
    assert "--tensor-parallel-size=8" in decode_args
    assert "--kv-cache-dtype=fp8" in decode_args
    assert "--block-size=16" in decode_args
    assert "--tensor-parallel-size=4" in prefill_args
    assert "--kv-cache-dtype=auto" in prefill_args
    assert "--block-size=32" in prefill_args
    assert decode_args != prefill_args

    # 2. Distinct resolved @sha256 image digests survive.
    assert decode["status"]["containerStatuses"][0]["imageID"].endswith("@sha256:" + "d" * 64)
    assert prefill["status"]["containerStatuses"][0]["imageID"].endswith("@sha256:" + "e" * 64)

    # 3. Behavior-changing runtime env vars (including TORCH_ and FLASHINFER_) survive.
    decode_env = {e["name"]: e["value"] for e in decode["spec"]["containers"][0]["env"]}
    prefill_env = {e["name"]: e["value"] for e in prefill["spec"]["containers"][0]["env"]}
    assert decode_env["VLLM_USE_V1"] == "1"
    assert decode_env["VLLM_ATTENTION_BACKEND"] == "FLASHINFER"
    assert decode_env["NCCL_DEBUG"] == "WARN"
    assert decode_env["TORCH_COMPILE_DISABLE"] == "0"
    assert decode_env["FLASHINFER_WORKSPACE_SIZE"] == "4294967296"
    assert prefill_env["TORCH_CUDA_ARCH_LIST"] == "9.0"
    assert prefill_env["FLASHINFER_ENABLE_FP8"] == "1"

    # 4. Identity env keys under allowlisted prefixes are withheld and zero cluster DNS leaks exist.
    for blocked_key in (
        "TPU_NAME",
        "TPU_WORKER_HOSTNAMES",
        "DYN_NAMESPACE",
        "VLLM_HOST_IP",
        "VLLM_NIXL_SIDE_CHANNEL_HOST",
    ):
        assert is_withheld_token(decode_env[blocked_key]), f"{blocked_key} was not withheld: {decode_env[blocked_key]}"
    assert is_withheld_token(prefill_env["VLLM_HOST_IP"])

    dumped = rec.model_dump_json()
    for secret_str in (
        "gke-secret-tpu-slice-01",
        "10.128.0.4",
        "benchmark-bench-user-private",
        "10.200.1.99",
        "10.200.1.88",
        "nats-headless",
        "benchmark-secret",
    ):
        assert secret_str not in dumped, f"leaked {secret_str!r}"
    # K8s cluster DNS inside runtime env vars is pseudonymized label-by-label (keeping port/topology).
    assert decode_env["DYN_NATS_SERVER"].startswith("nats://service-")
    assert decode_env["DYN_NATS_SERVER"].endswith(".svc.cluster.local:4222")

    # 5. Mounted EPP EndpointPickerConfig ConfigMap is captured and readable.
    cms = objects_of(rec, "ConfigMap")
    assert any("EndpointPickerConfig" in str(v) for cm in cms for v in (cm.get("data") or {}).values())


def test_blocked_public_env_keys_override_allowlisted_prefixes():
    scrubber = PolicyScrubber()
    for key in ("TPU_NAME", "TPU_WORKER_HOSTNAMES", "DYN_NAMESPACE", "VLLM_HOST_IP", "VLLM_NIXL_SIDE_CHANNEL_HOST"):
        assert not scrubber.is_allowed_public_env_key(key)
    for key in ("VLLM_USE_V1", "TORCH_COMPILE_DISABLE", "FLASHINFER_WORKSPACE_SIZE", "NCCL_DEBUG"):
        assert scrubber.is_allowed_public_env_key(key)


def test_private_registry_image_requires_out_of_band_server_info_for_publication():
    """BLIS Requirement 3: private registry image fails publication unless /server_info is attached."""
    snap, decode_pod = _disaggregated_blis_snapshot(private_decode_image=True)

    without_oob = build_k8s_stack_record(
        snap,
        target_ref="InferencePool/llm-d-prod/qwen3-pool",
        scrub=True,
    )
    assert without_oob.validate() == []
    pub_rules = {i.rule for i in evaluate_publication(without_oob)}
    assert "publication-private-image-without-runtime-config" in pub_rules

    with_oob = build_k8s_stack_record(
        snap,
        target_ref="InferencePool/llm-d-prod/qwen3-pool",
        out_of_band=[
            {
                "target": object_reference(decode_pod),
                "request": {"method": "GET", "path": "/server_info"},
                "response": {
                    "vllm_version": "0.11.0",
                    "model": "Qwen/Qwen3-32B",
                    "tensor_parallel_size": 8,
                    "kv_cache_dtype": "fp8",
                },
            }
        ],
        scrub=True,
    )
    assert with_oob.validate() == []
    assert evaluate_publication(with_oob) == []
    assert "secret-internal-proj" not in with_oob.model_dump_json()


def test_empty_envelope_fails_validation_and_oob_only_envelope_passes():
    """StackRecord requires at least one populated container (kubernetes, docker, or out_of_band)."""
    pol = ScrubPolicy.load()
    empty = StackRecord(
        kind="stack-record",
        version=StackRecord.VERSIONS[-1],
        run=Run(uid="sr-empty-1"),
        stack_hash=compute_stack_hash([], policy=pol),
        scrub_policy=ScrubPolicyRef(version=pol.policy_version, digest=pol.digest),
    )
    assert "empty-record" in {i.rule for i in empty.validate()}

    oob_only = StackRecord(
        kind="stack-record",
        version=StackRecord.VERSIONS[-1],
        run=Run(uid="sr-oob-1", time={"start": datetime.datetime(2026, 12, 7, tzinfo=datetime.timezone.utc)}),
        stack_hash=compute_stack_hash(
            [],
            [{"request": {"method": "GET", "path": "/server_info"}, "response": {"engine": "vllm", "version": "0.11.0"}}],
            policy=pol,
        ),
        scrub_policy=ScrubPolicyRef(version=pol.policy_version, digest=pol.digest),
        out_of_band=[
            OutOfBand(
                target={"uri": "http://10.0.0.5:8000"},
                request=HttpRequest(method="GET", path="/server_info"),
                response={"engine": "vllm", "version": "0.11.0", "model": "Qwen/Qwen3-32B"},
            )
        ],
    )
    scrubbed = oob_only.anonymize(policy=pol)
    assert scrubbed.validate() == []
    assert "10.0.0.5" not in scrubbed.model_dump_json()


def test_shell_referenced_env_vars_survive_scrubbing_while_secrets_and_paths_stay_redacted():
    """llm-d-benchmark#2244 regression guard: `_macros.j2` launches vLLM via `bash -c` using
    `$VAR` / `${VAR}` / `$(VAR)` references. Referenced serving knobs survive scrubbing even
    without a `VLLM_` prefix, while secrets, host paths, identity keys, and unreferenced vars stay redacted.
    """
    snap, _ = _disaggregated_blis_snapshot(private_decode_image=False)
    decode_pod = next(
        o for o in snap.objects if o["kind"] == "Pod" and (o["metadata"].get("labels") or {}).get("llm-d.ai/role") == "decode"
    )
    decode_c = decode_pod["spec"]["containers"][0]
    decode_c["command"] = ["/bin/bash", "-c"]
    decode_c["args"] = [
        "exec vllm serve $MODEL --tensor-parallel-size $TP "
        "--max-model-len ${MAX_MODEL_LEN} --gpu-memory-utilization $(GPU_MEM_UTIL) "
        "--block-size ${BLOCK_SIZE:-16} --api-key $CUSTOM_KEY "
        "--download-dir $CACHE_DIR --model-path $LOCAL_WEIGHTS --host $POD_IP"
    ]
    decode_c["env"] = [
        {"name": "MODEL", "value": "Qwen/Qwen3-32B"},
        {"name": "TP", "value": "4"},
        {"name": "MAX_MODEL_LEN", "value": "16384"},
        {"name": "GPU_MEM_UTIL", "value": "0.92"},
        {"name": "BLOCK_SIZE", "value": "32"},
        # Must NOT survive despite being referenced in the shell script:
        {"name": "CUSTOM_KEY", "value": "sk-live-secret999999999"},
        {"name": "CACHE_DIR", "value": "/mnt/private-ssd/cache"},
        {"name": "LOCAL_WEIGHTS", "value": "/mnt/private-nfs/weights/qwen3"},
        {"name": "POD_IP", "value": "10.200.9.9"},
        # Unreferenced arbitrary env var stays withheld:
        {"name": "INTERNAL_OWNER_TAG", "value": "team-secret-bench"},
    ]

    rec = build_k8s_stack_record(snap, target_ref="InferencePool/llm-d-prod/qwen3-pool", scrub=True)
    assert rec.validate() == []

    decode_out = next(
        p for p in objects_of(rec, "Pod") if (p["metadata"].get("labels") or {}).get("llm-d.ai/role") == "decode"
    )
    env_out = {e["name"]: e["value"] for e in decode_out["spec"]["containers"][0]["env"]}
    assert env_out["MODEL"] == "Qwen/Qwen3-32B"
    assert env_out["TP"] == "4"
    assert env_out["MAX_MODEL_LEN"] == "16384"
    assert env_out["GPU_MEM_UTIL"] == "0.92"
    assert env_out["BLOCK_SIZE"] == "32"

    assert env_out["CUSTOM_KEY"] == "<REDACTED_ENV>" or is_withheld_token(env_out["CUSTOM_KEY"])
    assert is_withheld_token(env_out["CACHE_DIR"])
    assert is_withheld_token(env_out["LOCAL_WEIGHTS"])
    assert is_withheld_token(env_out["POD_IP"])
    assert is_withheld_token(env_out["INTERNAL_OWNER_TAG"])

    dumped = rec.model_dump_json()
    for leaked in (
        "sk-live-secret999999999",
        "/mnt/private-ssd/cache",
        "/mnt/private-nfs/weights",
        "10.200.9.9",
        "team-secret-bench",
    ):
        assert leaked not in dumped, f"leaked {leaked!r}"
