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

"""Kubernetes Stack Record prototype: zero loadgen or ML dependencies.

The record holds native Kubernetes API objects and verbatim API responses. See
`stack_record.contract` for the schema and `stack_record.publication` for an example
consumer that decides whether a record may be published.
"""

from stack_record.api import (
    PACKAGE_VERSION,
    CaptureSession,
    SnapshotUpdate,
    TargetUnresolvedError,
    build_k8s_stack_record,
    capture,
    capture_once,
    is_pod_stale,
)
from stack_record.contract import (
    USING_LLMD_REPORT_BASE,
    DockerObservation,
    DockerRead,
    DockerSection,
    HttpRequest,
    K8sStackRecord,
    KubernetesSection,
    Observation,
    OutOfBand,
    Read,
    Run,
    ScrubPolicyRef,
    StackRecord,
    StackRecordBase,
    ValidationIssue,
    compute_stack_hash,
    load_artifact,
    object_key,
    object_reference,
)
from stack_record.docker import (
    DockerCaptureSession,
    DockerCliReader,
    DockerReader,
    RawDockerSnapshot,
    build_docker_stack_record,
    capture_docker,
    capture_docker_once,
    docker_container_reference,
)
from stack_record.graph import (
    AnchoredGraphResult,
    AnchorSpec,
    discover_anchored_graph,
    discover_workload_graph,
    unreferenced_objects,
)
from stack_record.k8s_client import (
    ApiServerReader,
    ApiTransport,
    InClusterTransport,
    K8sReader,
    KubectlProxyTransport,
    KubectlReader,
    RawClusterSnapshot,
    default_reader,
    in_cluster_available,
    non_resource_read,
    resource_read,
    status_failure,
    status_success,
)
from stack_record.publication import PublicationPolicy, evaluate_publication
from stack_record.scrub import (
    ConfigMapUsage,
    PolicyScrubber,
    Scrubber,
    ScrubPolicy,
    anonymize_run_bundle,
    is_withheld_token,
)
from stack_record.watch import (
    InClusterPodWatchStream,
    KubectlPodWatchStream,
    PodWatchController,
    PodWatchStream,
    WatchFrame,
)

__all__ = [
    "PACKAGE_VERSION",
    "USING_LLMD_REPORT_BASE",
    "AnchorSpec",
    "AnchoredGraphResult",
    "ApiServerReader",
    "ApiTransport",
    "DockerCaptureSession",
    "DockerCliReader",
    "DockerObservation",
    "DockerRead",
    "DockerReader",
    "DockerSection",
    "CaptureSession",
    "ConfigMapUsage",
    "HttpRequest",
    "InClusterPodWatchStream",
    "InClusterTransport",
    "K8sReader",
    "K8sStackRecord",
    "KubernetesSection",
    "KubectlPodWatchStream",
    "KubectlProxyTransport",
    "KubectlReader",
    "Observation",
    "OutOfBand",
    "PodWatchController",
    "PodWatchStream",
    "PolicyScrubber",
    "PublicationPolicy",
    "RawClusterSnapshot",
    "RawDockerSnapshot",
    "Read",
    "Run",
    "ScrubPolicy",
    "ScrubPolicyRef",
    "Scrubber",
    "SnapshotUpdate",
    "StackRecord",
    "StackRecordBase",
    "TargetUnresolvedError",
    "ValidationIssue",
    "WatchFrame",
    "anonymize_run_bundle",
    "build_docker_stack_record",
    "build_k8s_stack_record",
    "capture",
    "capture_docker",
    "capture_docker_once",
    "capture_once",
    "compute_stack_hash",
    "default_reader",
    "discover_anchored_graph",
    "discover_workload_graph",
    "docker_container_reference",
    "evaluate_publication",
    "in_cluster_available",
    "is_pod_stale",
    "is_withheld_token",
    "load_artifact",
    "non_resource_read",
    "object_key",
    "object_reference",
    "resource_read",
    "status_failure",
    "status_success",
    "unreferenced_objects",
]
