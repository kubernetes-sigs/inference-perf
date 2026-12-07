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

"""RL stack capture tests: JobSet + RayJob + vLLM rollout + Agent Sandbox namespace capture,
out_of_band RL job config scrubbing, optional CRD discovery, and RL PublicationPolicy gating.
"""

from __future__ import annotations

import copy
import datetime
from pathlib import Path
from typing import Any

from stack_record import (
    PublicationPolicy,
    RawClusterSnapshot,
    build_k8s_stack_record,
    evaluate_publication,
)
from stack_record.k8s_client import OPTIONAL_NAMESPACED_RESOURCES
from tests.k8s_fixtures import h100_node, objects_of

RL_POLICY_PATH = Path(__file__).resolve().parents[1] / "stack_record" / "policies" / "rl_publication_policy.yaml"
SERVER_VERSION = {"major": "1", "minor": "32", "gitVersion": "v1.32.2-gke.1297000", "platform": "linux/amd64"}


def _rl_namespace_objects(*, extra_sandbox_pod: bool = False) -> list[dict[str, Any]]:
    ns = "rl-grpo-exp-01"
    jobset = {
        "apiVersion": "jobset.x-k8s.io/v1alpha2",
        "kind": "JobSet",
        "metadata": {"name": "grpo-trainer-secret", "namespace": ns, "uid": "uid-js-1"},
        "spec": {
            "replicatedJobs": [
                {
                    "name": "trainer",
                    "replicas": 1,
                    "template": {
                        "spec": {
                            "parallelism": 2,
                            "template": {
                                "spec": {
                                    "containers": [
                                        {
                                            "name": "trainer",
                                            "image": "docker.io/verlai/verl:v0.4.0",
                                            "args": [
                                                "python3",
                                                "-m",
                                                "verl.trainer.main_ppo",
                                                "algorithm.adv_estimator=grpo",
                                                "data.train_batch_size=512",
                                                "--checkpoint-dir",
                                                "gs://secret-rl-bucket/grpo-ckpt",
                                            ],
                                            "env": [
                                                {"name": "NCCL_DEBUG", "value": "WARN"},
                                                {"name": "TORCH_COMPILE_DISABLE", "value": "0"},
                                                {"name": "WANDB_API_KEY", "value": "wandb_secret_1234567890"},
                                                {"name": "HF_TOKEN", "value": "hf_secretToken1234567890"},
                                            ],
                                        }
                                    ]
                                }
                            },
                        }
                    },
                }
            ]
        },
    }
    trainer_pod = {
        "apiVersion": "v1",
        "kind": "Pod",
        "metadata": {
            "name": "grpo-trainer-secret-trainer-0-0",
            "namespace": ns,
            "uid": "uid-trainer-pod-0",
            "labels": {
                "jobset.sigs.k8s.io/jobset-name": "grpo-trainer-secret",
                "jobset.sigs.k8s.io/replicatedjob-name": "trainer",
                "jobset.sigs.k8s.io/job-index": "0",
            },
            "ownerReferences": [
                {
                    "apiVersion": "jobset.x-k8s.io/v1alpha2",
                    "kind": "JobSet",
                    "name": "grpo-trainer-secret",
                    "uid": "uid-js-1",
                    "controller": True,
                }
            ],
        },
        "spec": {
            "nodeName": "gke-prod-h100-pool-01",
            "containers": [
                {
                    "name": "trainer",
                    "image": "docker.io/verlai/verl:v0.4.0",
                    "args": [
                        "python3",
                        "-m",
                        "verl.trainer.main_ppo",
                        "algorithm.adv_estimator=grpo",
                        "data.train_batch_size=512",
                    ],
                    "env": [
                        {"name": "NCCL_DEBUG", "value": "WARN"},
                        {"name": "WANDB_API_KEY", "value": "wandb_secret_1234567890"},
                    ],
                    "resources": {"requests": {"nvidia.com/gpu": "4"}},
                }
            ],
        },
        "status": {
            "phase": "Running",
            "conditions": [{"type": "Ready", "status": "True"}],
            "containerStatuses": [
                {
                    "name": "trainer",
                    "ready": True,
                    "restartCount": 0,
                    "image": "docker.io/verlai/verl:v0.4.0",
                    "imageID": "docker.io/verlai/verl@sha256:" + "1" * 64,
                }
            ],
        },
    }
    ray_job = {
        "apiVersion": "ray.io/v1",
        "kind": "RayJob",
        "metadata": {"name": "rl-rollout-job", "namespace": ns, "uid": "uid-rayjob-1"},
        "spec": {
            "entrypoint": "python3 rollout_driver.py --rollout-n=8 --max-turns=12 --api-key=sk-secret999999999",
            "clusterSelector": {"ray.io/cluster": "rl-rollout-cluster"},
        },
    }
    rollout_pod = {
        "apiVersion": "v1",
        "kind": "Pod",
        "metadata": {
            "name": "vllm-rollout-0",
            "namespace": ns,
            "uid": "uid-rollout-pod-0",
            "labels": {"ray.io/node-type": "worker", "ray.io/group": "vllm-rollout"},
        },
        "spec": {
            "nodeName": "gke-prod-h100-pool-01",
            "containers": [
                {
                    "name": "vllm",
                    "image": "docker.io/vllm/vllm-openai:v0.11.0",
                    "args": ["serve", "Qwen/Qwen3-32B", "--tensor-parallel-size=4", "--enable-sleep-mode"],
                    "env": [{"name": "VLLM_USE_V1", "value": "1"}],
                    "resources": {"requests": {"nvidia.com/gpu": "4"}},
                }
            ],
        },
        "status": {
            "phase": "Running",
            "conditions": [{"type": "Ready", "status": "True"}],
            "containerStatuses": [
                {
                    "name": "vllm",
                    "ready": True,
                    "restartCount": 0,
                    "image": "docker.io/vllm/vllm-openai:v0.11.0",
                    "imageID": "docker.io/vllm/vllm-openai@sha256:" + "2" * 64,
                }
            ],
        },
    }
    warm_pool = {
        "apiVersion": "extensions.agents.x-k8s.io/v1alpha1",
        "kind": "SandboxWarmPool",
        "metadata": {"name": "code-exec-pool", "namespace": ns, "uid": "uid-wp-1"},
        "spec": {"replicas": 16, "sandboxTemplateRef": {"name": "python-sandbox-tpl"}},
    }
    tpl = {
        "apiVersion": "extensions.agents.x-k8s.io/v1alpha1",
        "kind": "SandboxTemplate",
        "metadata": {"name": "python-sandbox-tpl", "namespace": ns, "uid": "uid-tpl-1"},
        "spec": {"podTemplate": {"spec": {"containers": [{"name": "sandbox", "image": "ghcr.io/llm-d/code-sandbox:v0.2.0"}]}}},
    }
    objs = [jobset, trainer_pod, ray_job, rollout_pod, warm_pool, tpl]
    if extra_sandbox_pod:
        objs.append(
            {
                "apiVersion": "v1",
                "kind": "Pod",
                "metadata": {
                    "name": "sandbox-ephemeral-42",
                    "namespace": ns,
                    "uid": "uid-sb-42",
                    "ownerReferences": [
                        {
                            "apiVersion": "extensions.agents.x-k8s.io/v1alpha1",
                            "kind": "SandboxWarmPool",
                            "name": "code-exec-pool",
                            "uid": "uid-wp-1",
                            "controller": True,
                        }
                    ],
                },
                "spec": {
                    "nodeName": "gke-prod-h100-pool-01",
                    "containers": [{"name": "sandbox", "image": "ghcr.io/llm-d/code-sandbox:v0.2.0"}],
                },
                "status": {
                    "phase": "Running",
                    "conditions": [{"type": "Ready", "status": "True"}],
                    "containerStatuses": [
                        {
                            "name": "sandbox",
                            "ready": True,
                            "restartCount": 0,
                            "image": "ghcr.io/llm-d/code-sandbox:v0.2.0",
                            "imageID": "ghcr.io/llm-d/code-sandbox@sha256:" + "3" * 64,
                        }
                    ],
                },
            }
        )
    return objs


def test_optional_discovery_includes_rl_training_crds():
    for resource in (
        "rayjobs.ray.io",
        "jobsets.jobset.x-k8s.io",
        "pytorchjobs.kubeflow.org",
        "trainjobs.trainer.kubeflow.org",
    ):
        assert resource in OPTIONAL_NAMESPACED_RESOURCES


def test_rl_namespace_capture_with_oob_job_config_and_rl_publication_policy():
    """Dedicated-namespace capture discovers JobSet, RayJob, rollout vLLM, and Sandbox CRDs,
    scrubs secrets/buckets in both K8s objects and out_of_band RL configs, and gates dynamic
    sandbox churn cleanly under rl_publication_policy.yaml while still catching OOMKills.
    """
    t0 = datetime.datetime(2026, 12, 7, 15, 0, 0, tzinfo=datetime.timezone.utc)
    t1 = datetime.datetime(2026, 12, 7, 15, 5, 0, tzinfo=datetime.timezone.utc)

    snap0 = RawClusterSnapshot(
        observed_at=t0,
        cluster_id="gke-rl-cluster-secret",
        server_version=SERVER_VERSION,
        nodes=[h100_node()],
        objects=_rl_namespace_objects(extra_sandbox_pod=False),
    )
    snap1 = RawClusterSnapshot(
        observed_at=t1,
        cluster_id="gke-rl-cluster-secret",
        server_version=SERVER_VERSION,
        nodes=[h100_node()],
        objects=_rl_namespace_objects(extra_sandbox_pod=True),
    )

    rec = build_k8s_stack_record(
        [snap0, snap1],
        out_of_band=[
            {
                "request": {"method": "GET", "path": "/api/jobs/raysubmit_abc123"},
                "response": {
                    "algorithm": "grpo",
                    "group_size": 8,
                    "kl_coef": 0.01,
                    "learning_rate": 1e-6,
                    "checkpoint_uri": "gs://secret-rl-bucket/grpo-ckpt",
                    "wandb_api_key": "wandb_secret_1234567890",
                },
            }
        ],
        scrub=True,
    )
    assert rec.validate() == []

    # All RL stack kinds survived namespace capture.
    kinds = {o["kind"] for o in rec.objects_at(0)}
    assert {"JobSet", "RayJob", "Pod", "SandboxWarmPool", "SandboxTemplate", "Node"} <= kinds

    # JobSet name label on the trainer Pod matches the JobSet's pseudonymized metadata.name.
    js_name = objects_of(rec, "JobSet")[0]["metadata"]["name"]
    trainer_pod = next(
        p
        for p in objects_of(rec, "Pod")
        if (p["metadata"].get("labels") or {}).get("jobset.sigs.k8s.io/replicatedjob-name") == "trainer"
    )
    assert trainer_pod["metadata"]["labels"]["jobset.sigs.k8s.io/jobset-name"] == js_name
    assert trainer_pod["metadata"]["labels"]["jobset.sigs.k8s.io/job-index"] == "0"

    # Secrets and private buckets are scrubbed everywhere while RL hyperparameters survive.
    dumped = rec.model_dump_json()
    for secret in (
        "wandb_secret_1234567890",
        "hf_secretToken1234567890",
        "sk-secret999999999",
        "secret-rl-bucket",
        "grpo-trainer-secret",
    ):
        assert secret not in dumped, f"leaked {secret!r}"
    assert "algorithm.adv_estimator=grpo" in dumped
    assert "--enable-sleep-mode" in dumped
    assert rec.out_of_band[0].response["algorithm"] == "grpo"
    assert rec.out_of_band[0].response["group_size"] == 8

    # Default strict serving gate rejects mid-run sandbox Pod addition; RL policy accepts it.
    default_rules = {i.rule for i in evaluate_publication(rec)}
    assert "publication-pod-added" in default_rules
    rl_policy = PublicationPolicy.load(RL_POLICY_PATH)
    assert rl_policy.policy_version == "0.1-rl"
    assert evaluate_publication(rec, pub_policy=rl_policy) == []

    # Even under RL policy, a real failure (container restart on the trainer) is still disqualified.
    snap_restarted = copy.deepcopy(snap1)
    for o in snap_restarted.objects:
        if o["kind"] == "Pod" and o["metadata"]["uid"] == "uid-trainer-pod-0":
            o["status"]["containerStatuses"][0]["restartCount"] = 1
    rec_restarted = build_k8s_stack_record([snap0, snap_restarted], scrub=True)
    rl_rules = {i.rule for i in evaluate_publication(rec_restarted, pub_policy=rl_policy)}
    assert "publication-container-restarted" in rl_rules
