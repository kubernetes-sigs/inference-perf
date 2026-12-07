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

"""Curated golden input -> expected_stack_record.json pairs for reviewer inspection.

Each directory under `tests/golden/` pairs a human-readable deployment input (Kubernetes
YAML manifests or Docker Engine inspect JSON) with the exact scrubbed `StackRecord` JSON
it produces under a deterministic test salt.

Regenerate after intentional schema or scrub-policy changes:
    UPDATE_GOLDENS=1 pytest tests/test_golden_examples.py
"""

from __future__ import annotations

import datetime
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
import yaml

from stack_record import (
    DockerRead,
    PublicationPolicy,
    RawClusterSnapshot,
    RawDockerSnapshot,
    build_docker_stack_record,
    build_k8s_stack_record,
    docker_container_reference,
    evaluate_publication,
)

GOLDEN_DIR = Path(__file__).parent / "golden"
RL_POLICY_PATH = Path(__file__).resolve().parents[1] / "stack_record" / "policies" / "rl_publication_policy.yaml"
FIXED_TIME = datetime.datetime(2026, 12, 7, 12, 0, 0, tzinfo=datetime.timezone.utc)
FIXED_SALT = "golden-example-salt"
SERVER_VERSION = {"major": "1", "minor": "32", "gitVersion": "v1.32.2-gke.1297000", "platform": "linux/amd64"}


@dataclass(frozen=True)
class GoldenCase:
    name: str
    platform: str
    target_ref: str | None = None
    out_of_band: tuple[dict[str, Any], ...] = ()
    publication_policy_path: Path | None = None


GOLDEN_CASES = (
    GoldenCase(name="01_single_node_vllm", platform="kubernetes"),
    GoldenCase(
        name="02_llmd_disaggregated_pd",
        platform="kubernetes",
        target_ref="InferencePool/llmd-prod/qwen3-pool",
    ),
    GoldenCase(name="03_nvidia_dynamo", platform="kubernetes"),
    GoldenCase(
        name="04_rl_grpo_namespace",
        platform="kubernetes",
        out_of_band=(
            {
                "request": {"method": "GET", "path": "/api/jobs/raysubmit_grpo_01"},
                "response": {
                    "algorithm": "grpo",
                    "group_size": 8,
                    "kl_coef": 0.01,
                    "learning_rate": 1e-6,
                    "checkpoint_uri": "gs://private-rl-bucket/grpo-ckpt",
                    "wandb_api_key": "wandb_secret_99999999",
                },
            },
        ),
        publication_policy_path=RL_POLICY_PATH,
    ),
    GoldenCase(name="05_docker_vllm", platform="docker"),
)


def _build_record(case: GoldenCase) -> Any:
    case_dir = GOLDEN_DIR / case.name
    if case.platform == "kubernetes":
        docs = [
            doc for doc in yaml.safe_load_all((case_dir / "input.yaml").read_text(encoding="utf-8")) if isinstance(doc, dict)
        ]
        nodes = [d for d in docs if d.get("kind") == "Node"]
        objects = [d for d in docs if d.get("kind") != "Node"]
        snap = RawClusterSnapshot(
            observed_at=FIXED_TIME,
            cluster_id=f"golden-cluster-{case.name}",
            server_version=SERVER_VERSION,
            nodes=nodes,
            objects=objects,
        )
        return build_k8s_stack_record(
            snap,
            target_ref=case.target_ref,
            out_of_band=list(case.out_of_band) or None,
            run_uid=f"sr-golden-{case.name}",
            run_eid=f"exp-{case.name}",
            scrub=True,
            salt=FIXED_SALT,
        )

    raw = json.loads((case_dir / "input.json").read_text(encoding="utf-8"))
    snap = RawDockerSnapshot(
        observed_at=FIXED_TIME,
        host_id=raw["host_id"],
        version=raw.get("version"),
        info=raw.get("info"),
        containers=raw.get("containers", []),
        images=raw.get("images", []),
        networks=raw.get("networks", []),
        reads=[
            DockerRead(path="/version", ok=True),
            DockerRead(path="/info", ok=True),
            DockerRead(path="/containers/json", ok=True),
            DockerRead(path="/containers/{id}/json", ok=True),
            DockerRead(path="/images/{id}/json", ok=True),
            DockerRead(path="/networks/{id}", ok=True),
        ],
    )
    oob = []
    for entry in raw.get("out_of_band", []):
        item = dict(entry)
        if "target" not in item and snap.containers:
            item["target"] = {"kind": "DockerContainer", **docker_container_reference(snap.containers[0])}
        oob.append(item)
    return build_docker_stack_record(
        snap,
        target_containers=raw.get("target_containers"),
        out_of_band=oob or None,
        run_uid=f"sr-golden-{case.name}",
        run_eid=f"exp-{case.name}",
        scrub=True,
        salt=FIXED_SALT,
    )


@pytest.mark.parametrize("case", GOLDEN_CASES, ids=lambda c: c.name)
def test_golden_deployment_matches_expected_stack_record(case: GoldenCase) -> None:
    rec = _build_record(case)
    assert rec.validate() == [], rec.validate()

    pub_policy = PublicationPolicy.load(case.publication_policy_path) if case.publication_policy_path is not None else None
    assert evaluate_publication(rec, pub_policy=pub_policy) == []

    actual_text = rec.model_dump_json(indent=2, exclude_none=True) + "\n"
    expected_path = GOLDEN_DIR / case.name / "expected_stack_record.json"

    if os.environ.get("UPDATE_GOLDENS") == "1":
        expected_path.write_text(actual_text, encoding="utf-8")

    assert expected_path.exists(), f"Missing golden file {expected_path}; run with UPDATE_GOLDENS=1"
    expected_text = expected_path.read_text(encoding="utf-8")
    assert actual_text == expected_text
