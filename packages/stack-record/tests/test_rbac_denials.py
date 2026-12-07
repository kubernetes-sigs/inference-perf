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

"""RBAC denial handling across capture, producer validation, and publication gating."""

from __future__ import annotations

import pytest

from stack_record import (
    PublicationPolicy,
    RawClusterSnapshot,
    TargetUnresolvedError,
    build_k8s_stack_record,
    capture,
    evaluate_publication,
)
from stack_record.k8s_client import non_resource_read, resource_read, status_failure, status_success
from tests.k8s_fixtures import SequenceReader, h100_node, llmd_pd_objects

SERVER_VERSION = {"major": "1", "minor": "32", "gitVersion": "v1.32.2-gke.1297000", "platform": "linux/amd64"}
TARGET = "InferencePool/llm-d-prod/qwen3-pool"


def _rules(issues: list[object]) -> list[str]:
    return [i.rule for i in issues]  # type: ignore[attr-defined]


def test_zero_rbac_target_ref_and_url_emit_valid_denied_record_instead_of_raising():
    """When RBAC refuses discovery or the target resource, capture does not abort the run.
    It emits a valid record with targets=[] and events=[], recording the 403s in reads[].
    """
    denied_ref_snap = RawClusterSnapshot(
        cluster_id="cid-denied",
        server_version=SERVER_VERSION,
        objects=[],
        reads=[
            resource_read(
                "list",
                "inferencepools",
                group="inference.networking.x-k8s.io",
                namespace="llm-d-prod",
                status=status_failure("Forbidden"),
            ),
        ],
    )
    body_ran = False
    with capture(
        namespaces=["llm-d-prod"],
        target_ref=TARGET,
        reader=SequenceReader([denied_ref_snap, denied_ref_snap]),
        scrub=True,
    ) as session:
        body_ran = True

    assert body_ran is True
    rec = session.record
    assert rec is not None
    assert rec.validate() == []
    assert rec.kubernetes is not None
    assert rec.kubernetes.targets == []
    assert rec.kubernetes.observations[0].events == []
    assert rec.kubernetes.observations[0].reads[0].status == {
        "kind": "Status",
        "apiVersion": "v1",
        "status": "Failure",
        "reason": "Forbidden",
    }
    pub_rules = set(_rules(evaluate_publication(rec)))
    assert {"publication-read-failed", "publication-no-pods"} <= pub_rules

    # Same when API discovery itself is denied for target_url.
    denied_discovery_snap = RawClusterSnapshot(
        cluster_id="cid-denied",
        server_version=None,
        objects=[],
        reads=[non_resource_read("get", "/apis", status=status_failure("Forbidden"))],
    )
    rec_url = build_k8s_stack_record(
        denied_discovery_snap,
        target_url="https://qwen3.bench.internal/v1/chat/completions",
        scrub=True,
    )
    assert rec_url.validate() == []
    assert rec_url.kubernetes is not None
    assert rec_url.kubernetes.targets == []
    assert rec_url.kubernetes.observations[0].events == []


def test_unrelated_forbidden_read_does_not_mask_nonexistent_target():
    """A 403 on `nodes` must NOT suppress TargetUnresolvedError when `list services`
    succeeded and the target Service genuinely does not exist.
    """
    snap = RawClusterSnapshot(
        cluster_id="cid-partial",
        server_version=SERVER_VERSION,
        objects=llmd_pd_objects(),
        reads=[
            resource_read("list", "services", namespace="llm-d-prod", status=status_success()),
            resource_read("list", "nodes", status=status_failure("Forbidden")),
        ],
    )
    with pytest.raises(TargetUnresolvedError):
        build_k8s_stack_record(snap, target_ref="Service/llm-d-prod/does-not-exist", scrub=True)

    # Localhost URL can never resolve to a Kubernetes object even if services was 403.
    snap_svc_denied = RawClusterSnapshot(
        cluster_id="cid-partial",
        server_version=SERVER_VERSION,
        objects=[],
        reads=[resource_read("list", "services", namespace="llm-d-prod", status=status_failure("Forbidden"))],
    )
    with pytest.raises(TargetUnresolvedError):
        build_k8s_stack_record(snap_svc_denied, target_url="http://localhost:8000/v1/completions", scrub=True)


def test_validate_distinguishes_configmap_rbac_denial_from_malformed_capture():
    """Missing mounted --config ConfigMap is NOT `dangling-config-file` when reads[] records
    that `list configmaps` was refused; it IS still `dangling-config-file` when `list configmaps`
    succeeded.
    """
    objs_without_cm = [o for o in llmd_pd_objects() if o.get("kind") != "ConfigMap"]

    # 1. ConfigMaps denied -> structurally valid (raw AND scrubbed), blocked by publication gate.
    denied_cm_snap = RawClusterSnapshot(
        cluster_id="cid-cm-denied",
        server_version=SERVER_VERSION,
        nodes=[h100_node()],
        objects=objs_without_cm,
        reads=[
            resource_read("list", "pods", namespace="llm-d-prod", status=status_success()),
            resource_read("list", "configmaps", namespace="llm-d-prod", status=status_failure("Forbidden")),
        ],
    )
    raw_rec = build_k8s_stack_record(denied_cm_snap, target_ref=TARGET, scrub=False)
    scrubbed_rec = raw_rec.anonymize()
    assert raw_rec.validate() == []
    assert scrubbed_rec.validate() == []
    assert "publication-read-failed" in _rules(evaluate_publication(scrubbed_rec))

    # 2. ConfigMaps list succeeded yet ConfigMap is absent -> still a structural validation error.
    ok_cm_snap = RawClusterSnapshot(
        cluster_id="cid-cm-missing",
        server_version=SERVER_VERSION,
        nodes=[h100_node()],
        objects=objs_without_cm,
        reads=[
            resource_read("list", "pods", namespace="llm-d-prod", status=status_success()),
            resource_read("list", "configmaps", namespace="llm-d-prod", status=status_success()),
        ],
    )
    bad_rec = build_k8s_stack_record(ok_cm_snap, target_ref=TARGET, scrub=True)
    assert "dangling-config-file" in _rules(bad_rec.validate())


def test_publication_policy_required_reads_tolerates_non_required_crd_forbidden_only():
    """With `required_reads` configured, a 403 on an unrelated discovered CRD does not block
    publication, while a 403 on a required resource or a timeout on any resource still blocks.
    """
    snap = RawClusterSnapshot(
        cluster_id="cid-narrow",
        server_version=SERVER_VERSION,
        nodes=[h100_node()],
        objects=llmd_pd_objects(),
        reads=[
            resource_read("list", "pods", namespace="llm-d-prod", status=status_success()),
            resource_read("list", "nodes", status=status_success()),
            resource_read(
                "list",
                "customwidgets",
                group="unrelated.example.io",
                namespace="llm-d-prod",
                status=status_failure("Forbidden"),
            ),
        ],
    )
    rec = build_k8s_stack_record(snap, target_ref=TARGET, scrub=True)

    # Strict default policy (required_reads=()) still flags the 403.
    assert "publication-read-failed" in _rules(evaluate_publication(rec))

    # Narrow-RBAC policy naming required resources accepts the unrelated CRD 403.
    narrow_policy = PublicationPolicy.load().with_overrides(
        required_reads=({"resource": "pods"}, {"resource": "nodes"}, {"resource": "configmaps"})
    )
    assert evaluate_publication(rec, pub_policy=narrow_policy) == []

    # A 403 on a required resource (nodes) still blocks under the narrow policy.
    snap_nodes_denied = RawClusterSnapshot(
        cluster_id="cid-narrow",
        server_version=SERVER_VERSION,
        nodes=[h100_node()],
        objects=llmd_pd_objects(),
        reads=[
            resource_read("list", "pods", namespace="llm-d-prod", status=status_success()),
            resource_read("list", "nodes", status=status_failure("Forbidden")),
        ],
    )
    rec_nodes_denied = build_k8s_stack_record(snap_nodes_denied, target_ref=TARGET, scrub=True)
    assert "publication-read-failed" in _rules(evaluate_publication(rec_nodes_denied, pub_policy=narrow_policy))

    # A connection timeout (status=None, not Forbidden) on a non-required CRD still blocks.
    snap_timeout = RawClusterSnapshot(
        cluster_id="cid-narrow",
        server_version=SERVER_VERSION,
        nodes=[h100_node()],
        objects=llmd_pd_objects(),
        reads=[
            resource_read("list", "pods", namespace="llm-d-prod", status=status_success()),
            resource_read("list", "nodes", status=status_success()),
            resource_read(
                "list",
                "customwidgets",
                group="unrelated.example.io",
                namespace="llm-d-prod",
                status=None,
            ),
        ],
    )
    rec_timeout = build_k8s_stack_record(snap_timeout, target_ref=TARGET, scrub=True)
    assert "publication-read-failed" in _rules(evaluate_publication(rec_timeout, pub_policy=narrow_policy))
