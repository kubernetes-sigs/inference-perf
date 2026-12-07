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

"""Stack Record contract.

The record is a container of externally typed values. It defines no vocabulary of its own
for describing a serving stack:

- The envelope (`kind`, `version`, `run`, `producer`, `derived_from`) is the
  llmd-benchmark-report `Artifact` header.
- Everything observed in the cluster is a native Kubernetes API object, wrapped in a
  meta/v1 `WatchEvent` (`{"type": "ADDED" | "MODIFIED" | "DELETED", "object": {...}}`).
- What the collector was able to read is a list of authorization.k8s.io/v1
  `ResourceAttributes` / `NonResourceAttributes`, each paired with the meta/v1 `Status`
  the API server returned.
- The benchmark target is a list of core/v1 `ObjectReference`.
- Non-Kubernetes control planes are verbatim API responses.

Anything a user configures (for example vLLM `--tensor-parallel-size=4`) therefore appears
exactly where the user set it: as the same string in `spec.containers[].args`, as the same
key and value in the mounted config file, or as the same `env` entry. The record never
restates, renames, normalizes, or defaults such a value, and a value the user did not set
does not appear anywhere.

Interpretation (which engine this is, what counts as a disqualified run, which hardware may
be published) is the consumer's job. See `stack_record.publication` for one such consumer.
"""

from __future__ import annotations

import copy
import datetime
import hashlib
import inspect
import json
from abc import abstractmethod
from collections.abc import Mapping
from typing import Any, ClassVar, Literal, Union, get_args, get_origin

from pydantic import BaseModel, ConfigDict, Field

from stack_record.scrub import (
    CANONICAL_SALT,
    ConfigMapUsage,
    IdentityMap,
    PolicyScrubber,
    ScrubPolicy,
    ScrubStats,
    alias_scope,
    generate_run_salt,
    is_withheld_token,
    pseudonymize,
)

# ---------------------------------------------------------------------------
# Envelope: llmd-benchmark-report Artifact header (optional dependency, zero hard dep).
# Only the header and registry are used. The report's component models are not.
# ---------------------------------------------------------------------------
USING_LLMD_REPORT_BASE = False

try:
    from llmd_benchmark_report.artifacts.base import (  # type: ignore[import-not-found]
        Artifact,
        Producer,
        Run,
        RunTime,
        ValidationIssue,
    )
    from llmd_benchmark_report.artifacts.registry import (  # type: ignore[import-not-found]
        load_artifact,
        register,
    )

    USING_LLMD_REPORT_BASE = True
except Exception:
    _STRICT_CONFIG = ConfigDict(extra="forbid", validate_assignment=True)

    class RunTime(BaseModel):  # type: ignore[no-redef]
        model_config = _STRICT_CONFIG.copy()
        start: datetime.datetime | None = None
        end: datetime.datetime | None = None
        duration: str | None = None

    class Run(BaseModel):  # type: ignore[no-redef]
        model_config = _STRICT_CONFIG.copy()
        uid: str
        eid: str | None = None
        cid: str | None = None
        pid: str | None = None
        time: RunTime | None = None
        user: str | None = None
        description: str | None = None
        keywords: list[str] | None = None

    class Producer(BaseModel):  # type: ignore[no-redef]
        model_config = _STRICT_CONFIG.copy()
        name: str
        version: str

    class ValidationIssue(BaseModel):  # type: ignore[no-redef]
        model_config = ConfigDict(extra="forbid", frozen=True)
        rule: str
        path: str
        message: str

    class Artifact(BaseModel):  # type: ignore[no-redef]
        model_config = _STRICT_CONFIG.copy()
        VERSIONS: ClassVar[tuple[str, ...]] = ()
        kind: str
        version: str
        run: Run
        producer: Producer | None = None
        derived_from: list[str] | None = None

        @classmethod
        def __pydantic_init_subclass__(cls, **kwargs: Any) -> None:
            super().__pydantic_init_subclass__(**kwargs)
            if inspect.isabstract(cls):
                return
            field = cls.model_fields["kind"]
            names = get_args(field.annotation)
            if get_origin(field.annotation) is not Literal or len(names) != 1 or not isinstance(names[0], str):
                raise TypeError(f"{cls.__name__} must narrow kind to a single Literal string")
            if not cls.VERSIONS:
                raise TypeError(f"{cls.__name__} must list supported VERSIONS")

        @classmethod
        def kind_name(cls) -> str:
            return get_args(cls.model_fields["kind"].annotation)[0]

        @abstractmethod
        def validate(self) -> list[ValidationIssue]:  # type: ignore[override]
            ...

    _LOCAL_REGISTRY: dict[tuple[str, str], type[Artifact]] = {}

    def register(cls: type[Artifact]) -> type[Artifact]:  # type: ignore[no-redef]
        if inspect.isabstract(cls):
            raise TypeError(f"{cls.__name__} is abstract and cannot read documents")
        kind = cls.kind_name()
        for v in cls.VERSIONS:
            existing = _LOCAL_REGISTRY.get((kind, v))
            if existing is not None and existing is not cls:
                raise ValueError(f"{kind} {v} is already read by {existing.__name__}")
        for v in cls.VERSIONS:
            _LOCAL_REGISTRY[(kind, v)] = cls
        return cls

    def load_artifact(data: dict[str, Any]) -> Artifact:  # type: ignore[no-redef]
        kind = data.get("kind")
        version = data.get("version")
        cls = _LOCAL_REGISTRY.get((kind, version))
        if cls is None:
            raise ValueError(f"Unknown artifact kind {kind!r} version {version!r}")
        return cls.model_validate(data)


# meta/v1 WatchEvent.type values the record uses (BOOKMARK and ERROR never appear).
WATCH_EVENT_TYPES = ("ADDED", "MODIFIED", "DELETED")

_RECORD_CONFIG = ConfigDict(extra="forbid")


def canonical_json(obj: Any) -> str:
    """Deterministic JSON serialization used for hashing."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)


def sha256_hex(obj: Any) -> str:
    return hashlib.sha256(canonical_json(obj).encode("utf-8")).hexdigest()


def object_key(obj: dict[str, Any]) -> str:
    """Identity of a Kubernetes object across observations: its UID, else group/kind/namespace/name."""
    meta = obj.get("metadata") or {}
    uid = meta.get("uid")
    if uid:
        return f"uid:{uid}"
    group = str(obj.get("apiVersion") or "").rpartition("/")[0]
    return f"{group}/{obj.get('kind', '')}/{meta.get('namespace', '')}/{meta.get('name', '')}"


def object_reference(obj: dict[str, Any]) -> dict[str, Any]:
    """core/v1 ObjectReference pointing at a captured object. Only fields the object has are set."""
    meta = obj.get("metadata") or {}
    ref: dict[str, Any] = {}
    for key in ("apiVersion", "kind"):
        if obj.get(key):
            ref[key] = str(obj[key])
    for key in ("namespace", "name", "uid"):
        if meta.get(key):
            ref[key] = str(meta[key])
    return ref


def has_controller_owner(obj: dict[str, Any]) -> bool:
    """True when meta/v1 OwnerReference.controller is set on any owner of the object."""
    for ref in (obj.get("metadata") or {}).get("ownerReferences") or []:
        if isinstance(ref, dict) and ref.get("controller") is True:
            return True
    return False


# ---------------------------------------------------------------------------
# Record-owned wrappers. Each one only positions an externally typed value.
# ---------------------------------------------------------------------------
class ScrubPolicyRef(BaseModel):
    """Identifies the scrub policy data file by its declared version and content digest."""

    model_config = _RECORD_CONFIG

    version: str = Field(description="`policy_version` declared inside the scrub policy data file.")
    digest: str = Field(description="sha256 of the scrub policy data file content, as `sha256:<hex>`.")


class Read(BaseModel):
    """One API read the collector attempted, and what the API server answered.

    `resourceAttributes` and `nonResourceAttributes` are the two fields of
    authorization.k8s.io/v1 SelfSubjectAccessReviewSpec, under their upstream names, so a
    read can be pasted into a SelfSubjectAccessReview to check the same permission.
    """

    model_config = _RECORD_CONFIG

    resourceAttributes: dict[str, Any] | None = Field(
        default=None,
        description="authorization.k8s.io/v1 ResourceAttributes of the request (verb, group, resource, namespace, name).",
    )
    nonResourceAttributes: dict[str, Any] | None = Field(
        default=None,
        description="authorization.k8s.io/v1 NonResourceAttributes of the request (path, verb).",
    )
    status: dict[str, Any] | None = Field(
        default=None,
        description="meta/v1 Status the API server returned. Absent when no Status was received, "
        "for example when the connection failed or timed out.",
    )


class Observation(BaseModel):
    """What the collector saw at one point in time.

    The first observation lists every captured object as an ADDED event. Each later
    observation lists only what changed since the previous one. The events are computed by
    comparing consecutive reads. They are not frames received from a watch connection, so
    two changes to one object between two reads appear as one MODIFIED event.
    """

    model_config = _RECORD_CONFIG

    time: datetime.datetime = Field(description="When this read of the cluster started (RFC 3339).")
    server_version: dict[str, Any] | None = Field(
        default=None,
        description="k8s.io/apimachinery version.Info returned by `GET /version` at this observation. "
        "Absent when that read failed.",
    )
    events: list[dict[str, Any]] = Field(
        default_factory=list,
        description='meta/v1 WatchEvent list: {"type": "ADDED" | "MODIFIED" | "DELETED", "object": <Kubernetes API object>}. '
        "DELETED carries the last state seen.",
    )
    reads: list[Read] = Field(
        default_factory=list,
        description="Every API read attempted for this observation, with the Status returned.",
    )


class HttpRequest(BaseModel):
    """The request that produced an out-of-band payload: HTTP method (RFC 9110) and request
    target path (RFC 9113 `:path`).

    gRPC calls fit the same two fields (`POST` and `/package.Service/Method`).
    """

    model_config = _RECORD_CONFIG

    method: str = Field(description="HTTP method (RFC 9110), for example GET. POST for gRPC.")
    path: str = Field(description="Request target path (RFC 9113 `:path`). `/package.Service/Method` for gRPC.")


class OutOfBand(BaseModel):
    """A verbatim response from an API outside the platform control plane (engine info endpoint,
    Ray Dashboard, Agent Substrate ateapi)."""

    model_config = _RECORD_CONFIG

    target: dict[str, Any] | None = Field(
        default=None,
        description="Reference to the object the request was sent to (for example a core/v1 ObjectReference "
        "for Kubernetes, or a Docker container reference), when it is a captured object.",
    )
    request: HttpRequest
    response: Any = Field(default=None, description="Response body, verbatim.")


class KubernetesSection(BaseModel):
    """Kubernetes-native cluster capture: targets and time-ordered observations."""

    model_config = _RECORD_CONFIG

    targets: list[dict[str, Any]] = Field(
        default_factory=list,
        description="core/v1 ObjectReference of each object the benchmark target resolved to. "
        "Empty when the record covers whole namespaces.",
    )
    observations: list[Observation] = Field(
        default_factory=list,
        description="Reads of the cluster in time order. The first lists every object as ADDED; "
        "each later one lists what changed since the previous one.",
    )


class DockerRead(BaseModel):
    """One Docker Engine API read attempted during an observation."""

    model_config = _RECORD_CONFIG

    path: str = Field(description="Docker Engine API path (for example /version, /info, /containers/json).")
    ok: bool = Field(default=True, description="True when the Docker Engine read succeeded.")
    error: str | None = Field(default=None, description="Short reason when the read failed.")


class DockerObservation(BaseModel):
    """One time-ordered read of a Docker Engine host using verbatim Engine API payloads."""

    model_config = _RECORD_CONFIG

    time: datetime.datetime = Field(description="When this read of the Docker Engine started (RFC 3339).")
    version: dict[str, Any] | None = Field(
        default=None,
        description="Docker Engine API Version response (`GET /version`, i.e. `docker version --format json`).",
    )
    info: dict[str, Any] | None = Field(
        default=None,
        description="Docker Engine API SystemInfo (`GET /info`, i.e. `docker info --format json`).",
    )
    containers: list[dict[str, Any]] = Field(
        default_factory=list,
        description="Verbatim Docker Engine API ContainerInspectResponse per container (`docker inspect`).",
    )
    images: list[dict[str, Any]] = Field(
        default_factory=list,
        description="Verbatim Docker Engine API ImageInspectResponse per referenced image (`docker image inspect`).",
    )
    networks: list[dict[str, Any]] = Field(
        default_factory=list,
        description="Verbatim Docker Engine API NetworkInspectResponse per referenced network (`docker network inspect`).",
    )
    reads: list[DockerRead] = Field(
        default_factory=list,
        description="Every Docker Engine API read attempted for this observation.",
    )


class DockerSection(BaseModel):
    """Docker Engine capture: container targets and time-ordered observations."""

    model_config = _RECORD_CONFIG

    targets: list[dict[str, Any]] = Field(
        default_factory=list,
        description="Container references (`id`, `name`, `image`) the benchmark target resolved to.",
    )
    observations: list[DockerObservation] = Field(
        default_factory=list,
        description="Reads of the Docker Engine in time order.",
    )


class StackRecordBase(Artifact):
    """Base contract shared by every stack record kind.

    Adds only what the artifact needs to describe itself: a content hash, whether the
    scrub policy has been applied to the content, and which policy that is. Everything
    else lives in the concrete kinds as externally typed payloads.
    """

    stack_hash: str = Field(
        description="`sha256:<hex>` over the first observation, independent of names, cluster, and scrub salt. "
        "Comparable only between records with the same `version` and `scrub_policy.digest`."
    )
    anonymized: bool = Field(
        default=False,
        description="True when the scrub policy has been applied to the content. A record with false must not be published.",
    )
    scrub_policy: ScrubPolicyRef | None = Field(
        default=None,
        description="The scrub policy that defines `stack_hash` and, when `anonymized` is true, the published content.",
    )

    @abstractmethod
    def anonymize(
        self,
        *,
        policy: ScrubPolicy | None = None,
        salt: str | None = None,
    ) -> StackRecordBase:
        """Return a scrubbed copy that is safe to promote to a results store."""
        ...

    @classmethod
    def base_json_schema(cls) -> dict[str, Any]:
        """Open JSON Schema (additionalProperties: true) for Prism, Go, and downstream consumers.

        A consumer can validate any concrete stack record against this schema without
        knowing the concrete kind's fields.
        """
        schema = cls.model_json_schema()
        schema["additionalProperties"] = True
        return schema


def _canonical_image_id(image_id: Any) -> Any:
    """Content identity of a resolved image: its digest, whichever registry served it."""
    if not isinstance(image_id, str):
        return image_id
    _, sep, digest = image_id.rpartition("@")
    return digest if sep and digest.startswith("sha256:") else image_id


_PRUNED = object()


def _drop_withheld_keys(node: Any) -> Any:
    """Remove map entries and selector requirements whose key the policy withholds (hashing only).

    Such an entry says only that some private label, annotation, or selector term exists.
    Keeping it would make two otherwise identical stacks hash differently because one
    organisation adds its own bookkeeping labels. A map or list left empty by the removal is
    removed as well (returned as `_PRUNED`), so it hashes like one that was never there.
    """
    if isinstance(node, dict):
        out: dict[str, Any] = {}
        removed = False
        for k, v in node.items():
            if is_withheld_token(k):
                removed = True
                continue
            child = _drop_withheld_keys(v)
            if child is _PRUNED:
                removed = True
                continue
            out[k] = child
        return _PRUNED if removed and not out else out
    if isinstance(node, list):
        out_list: list[Any] = []
        removed = False
        for v in node:
            if isinstance(v, dict) and is_withheld_token(v.get("key")):
                removed = True
                continue
            child = _drop_withheld_keys(v)
            if child is _PRUNED:
                removed = True
                continue
            out_list.append(child)
        return _PRUNED if removed and not out_list else out_list
    return node


def _strip_run_state(projected: dict[str, Any]) -> None:
    """Remove fields that describe one run rather than the stack (in place, hashing only)."""
    meta = projected.get("metadata")
    if isinstance(meta, dict):
        for key in ("uid", "resourceVersion", "generation", "creationTimestamp", "deletionTimestamp"):
            meta.pop(key, None)
    kind = projected.get("kind")
    if kind == "Pod" and isinstance(projected.get("spec"), dict):
        # Placement is hashed structurally (Pods grouped under their Node), not by name.
        projected["spec"].pop("nodeName", None)
    status = projected.get("status")
    if kind == "Node":
        if isinstance(status, dict):
            status.pop("conditions", None)
        spec = projected.get("spec")
        if isinstance(spec, dict):
            for taint in spec.get("taints") or []:
                if isinstance(taint, dict):
                    taint.pop("timeAdded", None)
        return
    if isinstance(status, dict):
        kept: dict[str, Any] = {}
        for status_key in ("containerStatuses", "initContainerStatuses", "ephemeralContainerStatuses"):
            if isinstance(status.get(status_key), list):
                kept[status_key] = [
                    {k: (_canonical_image_id(cs[k]) if k == "imageID" else cs[k]) for k in ("name", "imageID") if k in cs}
                    for cs in status[status_key]
                    if isinstance(cs, dict)
                ]
        if kept:
            projected["status"] = kept
        else:
            projected.pop("status", None)


def compute_stack_hash(
    objects: list[dict[str, Any]] | None = None,
    out_of_band: list[dict[str, Any]] | None = None,
    policy: ScrubPolicy | None = None,
    server_version: dict[str, Any] | None = None,
    *,
    docker_observation: DockerObservation | dict[str, Any] | None = None,
) -> str:
    """Hash the stack as first observed, independent of names, cluster, and scrub salt.

    Input is the raw (unscrubbed) objects of the first observation, plus the version.Info
    of the API server at that observation. They are projected
    through the same policy as a published record, but with a canonical salt under which
    every identity is a constant per-kind token and every withheld value a constant marker.
    The hash therefore:

    - is identical for the raw and the scrubbed form of the same capture;
    - changes when any published field changes (args, env, mounted config, images, Node
      labels and capacity, classes, controller images, out-of-band payloads);
    - distinguishes which Pods share a Node, by hashing Pods grouped under their Node;
    - ignores run state (restart counts, conditions, timestamps, resourceVersion,
      generation) and Kubernetes Event objects;
    - ignores objects that have a controller owner, except Pods. Such objects (ReplicaSets,
      EndpointSlices, the StatefulSets of a LeaderWorkerSet) are derived from an owner that
      is hashed, and their number depends on rollout history;
    - compares a resolved image by its digest only, so the same image pulled through a
      registry mirror hashes the same. `spec.containers[].image` is still compared as written;
    - ignores labels, annotations, and selector terms whose key the policy withholds;
    - does not see values the policy withholds. This is deliberate: a hash over withheld
      values would let a reader confirm a guessed value.

    The result is only comparable between records with the same schema `version` and the
    same `scrub_policy.digest`.

    Known limit: apart from Pod-to-Node placement, the hash does not encode which object
    references which (two stacks that swap two ConfigMaps between two Pods hash the same).
    The objects in the record still show that difference.
    """
    scrubber = PolicyScrubber(policy)
    pol = scrubber.policy
    raw = [o for o in (objects or []) if isinstance(o, dict)]
    identity_map = IdentityMap.from_k8s_objects(raw, CANONICAL_SALT, public_namespaces=pol.public_system_namespaces)
    usage = ConfigMapUsage.from_objects(raw, pol.config_file_flags)

    nodes: list[tuple[str, dict[str, Any]]] = []
    pods_by_node: dict[str, list[dict[str, Any]]] = {}
    others: list[dict[str, Any]] = []
    for obj in raw:
        kind = str(obj.get("kind") or "")
        if kind == "Event":
            continue
        if kind != "Pod" and has_controller_owner(obj):
            continue
        projected = scrubber.project_native_object(
            obj,
            salt=CANONICAL_SALT,
            identity_map=identity_map,
            configmap_usage=usage,
        )
        if projected is None:
            continue
        _strip_run_state(projected)
        projected = _drop_withheld_keys(projected)
        if projected is _PRUNED:
            projected = {}
        if kind == "Node":
            nodes.append((str((obj.get("metadata") or {}).get("name") or ""), projected))
        elif kind == "Pod":
            pods_by_node.setdefault(str((obj.get("spec") or {}).get("nodeName") or ""), []).append(projected)
        else:
            others.append(projected)

    placements: list[dict[str, Any]] = []
    captured_node_names: set[str] = set()
    for name, projected in nodes:
        captured_node_names.add(name)
        placements.append({"node": projected, "pods": sorted(pods_by_node.get(name, []), key=sha256_hex)})
    for node_ref, pods in pods_by_node.items():
        if node_ref not in captured_node_names:
            placements.append({"node": None, "pods": sorted(pods, key=sha256_hex)})

    canonical_oob: list[dict[str, Any]] = []
    for entry in out_of_band or []:
        canonical_oob.append(_scrub_out_of_band_entry(entry, scrubber, identity_map, CANONICAL_SALT, None))

    payload: dict[str, Any] = {
        "server_version": (
            scrubber.scrub_value(server_version, field_path="server_version") if server_version is not None else None
        ),
        "placements": sorted(placements, key=sha256_hex),
        "objects": sorted(others, key=sha256_hex),
        "out_of_band": sorted(canonical_oob, key=sha256_hex),
    }
    if docker_observation is not None:
        from stack_record.docker import canonical_docker_payload

        obs_dict = (
            docker_observation.model_dump(mode="json")
            if isinstance(docker_observation, DockerObservation)
            else docker_observation
        )
        payload["docker"] = canonical_docker_payload(obs_dict, scrubber=scrubber)
    return f"sha256:{sha256_hex(payload)}"


def _scrub_object_reference(
    ref: dict[str, Any] | None,
    identity_map: IdentityMap,
    salt: str,
) -> dict[str, Any] | None:
    if not isinstance(ref, dict):
        return None
    kind = str(ref.get("kind") or "")
    out: dict[str, Any] = {}
    for key in ("apiVersion", "kind"):
        if ref.get(key):
            out[key] = str(ref[key])
    if ref.get("namespace"):
        out["namespace"] = identity_map.pseudonymize_namespace(str(ref["namespace"]))
    if ref.get("name"):
        out["name"] = identity_map.pseudonymize_resource(kind, str(ref["name"]))
    if ref.get("uid"):
        out["uid"] = pseudonymize("uid", str(ref["uid"]), salt)
    return out


def _scrub_oob_target(
    ref: dict[str, Any] | None,
    scrubber: PolicyScrubber,
    identity_map: IdentityMap,
    salt: str,
    stats: ScrubStats | None,
) -> dict[str, Any] | None:
    if not isinstance(ref, dict):
        return None
    if ref.get("kind") and ref.get("name") and ref.get("kind") != "DockerContainer":
        return _scrub_object_reference(ref, identity_map, salt)
    out: dict[str, Any] = {}
    for key, value in ref.items():
        if key in ("id", "container_id", "uid") and isinstance(value, str):
            out[key] = pseudonymize(key, value, salt)
        elif key == "name" and isinstance(value, str):
            out[key] = pseudonymize("name", value, salt)
        else:
            out[key] = scrubber.scrub_value(value, field_path=f"out_of_band.target.{key}", stats=stats)
    return out


def _scrub_out_of_band_entry(
    entry: dict[str, Any],
    scrubber: PolicyScrubber,
    identity_map: IdentityMap,
    salt: str,
    stats: ScrubStats | None,
) -> dict[str, Any]:
    request = entry.get("request") or {}
    return {
        "target": _scrub_oob_target(entry.get("target"), scrubber, identity_map, salt, stats),
        "request": {
            "method": str(request.get("method") or ""),
            "path": scrubber.scrub_string(str(request.get("path") or ""), identity_map=identity_map, stats=stats),
        },
        "response": scrubber.scrub_out_of_band_payload(
            entry.get("response"), salt=salt, identity_map=identity_map, stats=stats
        ),
    }


def _major_version(version: Any) -> int | None:
    if not isinstance(version, str) or not version.strip():
        return None
    head = version.strip().split(".", 1)[0]
    return int(head) if head.isdigit() else None


def _unwrap_model_type(annotation: Any) -> tuple[type[BaseModel] | None, bool]:
    """Return (BaseModel subclass, is_list) if an annotation points at a Pydantic model."""
    origin = get_origin(annotation)
    if origin is list:
        args = get_args(annotation)
        if args:
            inner, _ = _unwrap_model_type(args[0])
            return inner, True
        return None, False
    if origin is Union or str(origin) == "<class 'types.UnionType'>":
        for arg in get_args(annotation):
            if arg is type(None):
                continue
            inner, is_list = _unwrap_model_type(arg)
            if inner is not None:
                return inner, is_list
        return None, False
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        return annotation, False
    return None, False


def _prune_unknown_wrapper_fields(model_cls: type[BaseModel], value: Any) -> Any:
    """Strip unknown keys only from StackRecord's own Pydantic wrapper models.

    Externally typed payloads (native Kubernetes objects, Status, version.Info,
    Docker Engine responses, and verbatim out_of_band bodies) are typed as `dict[str, Any]`
    or `Any` and are preserved untouched.
    """
    if not isinstance(value, Mapping):
        return value
    known_fields = model_cls.model_fields
    out: dict[str, Any] = {}
    for key, val in value.items():
        if key not in known_fields:
            continue
        sub_model, is_list = _unwrap_model_type(known_fields[key].annotation)
        if sub_model is not None:
            if is_list and isinstance(val, list):
                out[key] = [_prune_unknown_wrapper_fields(sub_model, item) for item in val]
            elif not is_list and isinstance(val, Mapping):
                out[key] = _prune_unknown_wrapper_fields(sub_model, val)
            else:
                out[key] = val
        else:
            out[key] = val
    return out


@register
class StackRecord(StackRecordBase):
    """Unified multi-platform stack record (intended home: kubernetes-sigs/inference-perf).

    Besides the Artifact envelope and provenance metadata, the record holds platform-specific
    sibling containers (such as `kubernetes` and `docker`) plus platform-agnostic `out_of_band`
    verbatim API responses.
    """

    VERSIONS: ClassVar[tuple[str, ...]] = ("0.3",)

    kind: Literal["stack-record"]
    kubernetes: KubernetesSection | None = Field(
        default=None,
        description="Kubernetes cluster capture (`targets` and `observations` of native WatchEvents).",
    )
    docker: DockerSection | None = Field(
        default=None,
        description="Docker Engine host capture (`targets` and `observations` of verbatim Engine API objects).",
    )
    out_of_band: list[OutOfBand] = Field(
        default_factory=list,
        description="Verbatim responses from APIs outside the platform control plane (for example /server_info).",
    )

    # -- serialization / deserialization -------------------------------------------------
    def to_dict(self, *, exclude_none: bool = True) -> dict[str, Any]:
        """Serialize to a JSON-compatible dictionary."""
        return self.model_dump(mode="json", exclude_none=exclude_none)

    def to_json(self, *, indent: int | None = None, exclude_none: bool = True) -> str:
        """Serialize to a JSON string."""
        return self.model_dump_json(indent=indent, exclude_none=exclude_none)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], *, allow_unknown: bool = False) -> StackRecord:
        """Deserialize a StackRecord from a dictionary.

        - `allow_unknown=False` (default): strict validation (`extra="forbid"`).
        - `allow_unknown=True`: forward-compatible reader mode for downstream consumers
          such as Prism. Rejects incompatible major versions, ignores unknown additive
          fields on record wrappers from newer minor versions, and preserves all native
          Kubernetes/Docker/out_of_band payloads intact.
        """
        if not isinstance(data, Mapping):
            raise TypeError(f"expected a mapping, got {type(data).__name__}")
        if not allow_unknown:
            return cls.model_validate(data)
        supported_majors = {m for v in cls.VERSIONS if (m := _major_version(v)) is not None}
        incoming_major = _major_version(data.get("version"))
        if incoming_major is not None and supported_majors and incoming_major not in supported_majors:
            raise ValueError(
                f"Incompatible StackRecord major version {data.get('version')!r}; "
                f"supported versions: {', '.join(cls.VERSIONS)}"
            )
        cleaned = _prune_unknown_wrapper_fields(cls, data)
        return cls.model_validate(cleaned)

    @classmethod
    def from_json(cls, raw: str | bytes, *, allow_unknown: bool = False) -> StackRecord:
        """Deserialize a StackRecord from a JSON string or bytes."""
        data = json.loads(raw)
        return cls.from_dict(data, allow_unknown=allow_unknown)

    # -- read helpers (not part of the serialized schema) --------------------------------
    def objects_at(self, index: int = -1) -> list[dict[str, Any]]:
        """Kubernetes objects present after replaying WatchEvents through `kubernetes.observations[index]`."""
        if self.kubernetes is None or not self.kubernetes.observations:
            return []
        observations = self.kubernetes.observations
        last = index if index >= 0 else len(observations) + index
        state: dict[str, dict[str, Any]] = {}
        for obs in observations[: last + 1]:
            for ev in obs.events:
                obj = ev.get("object")
                if not isinstance(obj, dict):
                    continue
                if ev.get("type") == "DELETED":
                    state.pop(object_key(obj), None)
                else:
                    state[object_key(obj)] = obj
        return list(state.values())

    # -- scrubbing -----------------------------------------------------------------------
    def anonymize(
        self,
        *,
        policy: ScrubPolicy | None = None,
        salt: str | None = None,
    ) -> StackRecord:
        """Scrub the record under a key that exists only for this call.

        `salt` is the key for every pseudonym and alias. When omitted (the publishing path),
        a random 256-bit key is generated, held in memory, and never written anywhere, so no
        alias can be traced back or compared with another record's. Pass `salt` only in tests,
        or to scrub a benchmark report and its stack record under one key in one process.
        """
        if self.anonymized:
            return self.model_copy(deep=True)
        with alias_scope():
            return self._anonymize(policy=policy, salt=salt)

    def _anonymize(
        self,
        *,
        policy: ScrubPolicy | None,
        salt: str | None,
    ) -> StackRecord:
        scrubber = PolicyScrubber(policy)
        pol = scrubber.policy
        run_salt = salt or generate_run_salt()
        stats = ScrubStats()
        rec = self.model_copy(deep=True)

        if rec.run.cid:
            rec.run.cid = pseudonymize("cid", rec.run.cid, run_salt)
        if rec.run.pid:
            rec.run.pid = pseudonymize("pid", rec.run.pid, run_salt)
        if rec.run.user:
            rec.run.user = pseudonymize("user", rec.run.user, run_salt)
        if rec.derived_from:
            # Caller-supplied paths or URLs of the inputs this record was derived from.
            rec.derived_from = [scrubber.scrub_string(str(item), stats=stats) for item in rec.derived_from]

        k8s_observations = rec.kubernetes.observations if rec.kubernetes is not None else []
        raw_objects = [ev["object"] for obs in k8s_observations for ev in obs.events if isinstance(ev.get("object"), dict)]
        raw_initial = (
            [ev["object"] for ev in k8s_observations[0].events if isinstance(ev.get("object"), dict)]
            if k8s_observations
            else []
        )
        raw_oob = [entry.model_dump(mode="json") for entry in rec.out_of_band]
        raw_server_version = copy.deepcopy(k8s_observations[0].server_version) if k8s_observations else None
        raw_docker_initial = (
            rec.docker.observations[0].model_dump(mode="json") if rec.docker is not None and rec.docker.observations else None
        )

        # One identity map across every observation so a name maps to the same pseudonym everywhere.
        identity_map = IdentityMap.from_k8s_objects(raw_objects, run_salt, public_namespaces=pol.public_system_namespaces)
        usage = ConfigMapUsage.from_objects(raw_objects, pol.config_file_flags)

        if rec.kubernetes is not None:
            published: dict[str, dict[str, Any]] = {}
            for obs in rec.kubernetes.observations:
                out_events: list[dict[str, Any]] = []
                for ev in obs.events:
                    raw_obj = ev.get("object")
                    if not isinstance(raw_obj, dict):
                        continue
                    etype = str(ev.get("type") or "")
                    key = object_key(raw_obj)
                    projected = scrubber.project_native_object(
                        raw_obj,
                        salt=run_salt,
                        identity_map=identity_map,
                        stats=stats,
                        configmap_usage=usage,
                    )
                    if projected is None:
                        # Never published as a whole object (Secret, ConfigMap no workload uses).
                        continue
                    if etype == "DELETED":
                        if key not in published:
                            continue
                        published.pop(key)
                    elif etype == "MODIFIED":
                        if published.get(key) == projected:
                            continue  # The only change was in a field the policy does not publish.
                        if key not in published:
                            etype = "ADDED"
                        published[key] = projected
                    else:
                        published[key] = projected
                    out_events.append({"type": etype, "object": projected})
                obs.events = out_events
                obs.reads = [self._scrub_read(read, identity_map, pol, run_salt) for read in obs.reads]
                if obs.server_version is not None:
                    obs.server_version = scrubber.scrub_value(
                        obs.server_version, field_path="kubernetes.server_version", stats=stats
                    )

            rec.kubernetes.targets = [
                ref
                for ref in (_scrub_object_reference(t, identity_map, run_salt) for t in rec.kubernetes.targets)
                if ref is not None
            ]

        if rec.docker is not None:
            from stack_record.docker import scrub_docker_section

            rec.docker = scrub_docker_section(rec.docker, scrubber=scrubber, salt=run_salt, stats=stats)

        rec.out_of_band = [
            OutOfBand(**_scrub_out_of_band_entry(entry, scrubber, identity_map, run_salt, stats)) for entry in raw_oob
        ]
        rec.stack_hash = compute_stack_hash(
            raw_initial,
            raw_oob,
            pol,
            raw_server_version,
            docker_observation=raw_docker_initial,
        )
        rec.anonymized = True
        rec.scrub_policy = ScrubPolicyRef(version=pol.policy_version, digest=pol.digest)
        return rec

    @staticmethod
    def _scrub_read(read: Read, identity_map: IdentityMap, pol: ScrubPolicy, salt: str) -> Read:
        attrs = copy.deepcopy(read.resourceAttributes)
        if isinstance(attrs, dict):
            if attrs.get("namespace"):
                attrs["namespace"] = identity_map.pseudonymize_namespace(str(attrs["namespace"]))
            if attrs.get("name") and str(attrs["name"]) not in pol.public_system_namespaces:
                attrs["name"] = pseudonymize("name", str(attrs["name"]), salt)
        status = read.status
        if isinstance(status, dict):
            # Status.message and Status.details can name the calling user and specific objects.
            status = {k: status[k] for k in ("kind", "apiVersion", "status", "reason", "code") if k in status}
        return Read(
            resourceAttributes=attrs,
            nonResourceAttributes=copy.deepcopy(read.nonResourceAttributes),
            status=status,
        )

    # -- producer-side validation --------------------------------------------------------
    def validate(self) -> list[ValidationIssue]:  # type: ignore[override]
        """Structural and privacy soundness. No judgement about whether the run was a good one."""
        issues: list[ValidationIssue] = []

        def add(rule: str, path: str, message: str) -> None:
            issues.append(ValidationIssue(rule=rule, path=path, message=message))

        if not self.stack_hash.startswith("sha256:") or len(self.stack_hash) < 15:
            add("invalid-stack-hash", "stack_hash", "stack_hash must be a sha256:<hex> digest")
        if self.scrub_policy is None:
            add(
                "missing-scrub-policy",
                "scrub_policy",
                "stack_hash is defined by a scrub policy projection, so the record must name that policy",
            )
        if self.kubernetes is None and self.docker is None and not self.out_of_band:
            add(
                "empty-record",
                "$",
                "a stack record must populate at least one platform container (kubernetes, docker) or out_of_band",
            )

        if self.kubernetes is not None:
            k8s = self.kubernetes
            if not k8s.observations:
                add(
                    "no-observations",
                    "kubernetes.observations",
                    "a kubernetes section must contain at least one observation",
                )

            state: dict[str, dict[str, Any]] = {}
            initial: list[dict[str, Any]] = []
            for oi, obs in enumerate(k8s.observations):
                for ei, ev in enumerate(obs.events):
                    path = f"kubernetes.observations[{oi}].events[{ei}]"
                    etype = ev.get("type")
                    obj = ev.get("object")
                    if set(ev.keys()) != {"type", "object"}:
                        add("watch-event-shape", path, "events must be meta/v1 WatchEvents with exactly `type` and `object`")
                    if etype not in WATCH_EVENT_TYPES:
                        add("watch-event-type", f"{path}.type", f"type must be one of {', '.join(WATCH_EVENT_TYPES)}")
                    if not isinstance(obj, dict) or not obj.get("apiVersion") or not obj.get("kind"):
                        add(
                            "non-native-object",
                            f"{path}.object",
                            "object must be a Kubernetes API object with apiVersion and kind",
                        )
                        continue
                    obj_meta = obj.get("metadata") or {}
                    if not obj_meta.get("uid") and not obj_meta.get("name"):
                        add(
                            "object-without-identity",
                            f"{path}.object.metadata",
                            "object has neither metadata.uid nor metadata.name",
                        )
                    key = object_key(obj)
                    if oi == 0 and etype != "ADDED":
                        add("first-observation-not-added", f"{path}.type", "the first observation lists every object as ADDED")
                    if etype == "ADDED":
                        if key in state:
                            add("duplicate-added", path, "object was ADDED while already present")
                        state[key] = obj
                    elif etype == "MODIFIED":
                        if key not in state:
                            add("modified-unknown-object", path, "MODIFIED refers to an object that was never ADDED")
                        state[key] = obj
                    elif etype == "DELETED":
                        if key not in state:
                            add("deleted-unknown-object", path, "DELETED refers to an object that was never ADDED")
                        state.pop(key, None)

                    if self.anonymized:
                        kind = obj.get("kind")
                        if kind == "Secret":
                            add(
                                "secret-object-present",
                                f"{path}.object",
                                "Secret objects must never appear in anonymized records",
                            )
                        if kind == "Node":
                            if "images" in (obj.get("status") or {}):
                                add(
                                    "node-status-images-not-dropped",
                                    f"{path}.object.status.images",
                                    "Node.status.images must be omitted in anonymized records",
                                )
                            if "providerID" in (obj.get("spec") or {}):
                                add(
                                    "node-provider-id-not-dropped",
                                    f"{path}.object.spec.providerID",
                                    "Node.spec.providerID must be omitted in anonymized records",
                                )
                        if kind == "Event" and ("message" in obj or "note" in obj):
                            add(
                                "event-free-text-present",
                                f"{path}.object",
                                "Event.message and Event.note must never appear in anonymized records",
                            )
                if oi == 0:
                    initial = list(state.values())
                for ri, read in enumerate(obs.reads):
                    if (read.resourceAttributes is None) == (read.nonResourceAttributes is None):
                        add(
                            "read-shape",
                            f"kubernetes.observations[{oi}].reads[{ri}]",
                            "a read carries exactly one of resourceAttributes or nonResourceAttributes",
                        )

            initial_keys = {object_key(o) for o in initial}
            for ti, target in enumerate(k8s.targets):
                if not target.get("kind") or not target.get("name"):
                    add("target-shape", f"kubernetes.targets[{ti}]", "targets are core/v1 ObjectReferences with kind and name")
                elif target.get("uid") and f"uid:{target['uid']}" not in initial_keys:
                    add(
                        "target-not-captured",
                        f"kubernetes.targets[{ti}]",
                        "target does not match any object in the first observation",
                    )

            # A container that points a config flag at a mounted file must have that file captured as text,
            # unless the ConfigMap read itself failed or was denied in the read log.
            cfg_refs = ConfigMapUsage.from_objects(initial).config_flag_keys
            if cfg_refs:
                obs0_reads = k8s.observations[0].reads if k8s.observations else []

                def _configmap_read_failed(namespace: str) -> bool:
                    for read in obs0_reads:
                        attrs = read.resourceAttributes or {}
                        if attrs.get("resource") != "configmaps":
                            continue
                        if attrs.get("verb") not in ("list", "get"):
                            continue
                        rns = str(attrs.get("namespace") or "")
                        if namespace and rns and rns != namespace:
                            continue
                        st = read.status
                        if not (isinstance(st, dict) and st.get("status") == "Success"):
                            return True
                    return False

                cm_index: dict[tuple[str, str], dict[str, Any]] = {}
                for obj in initial:
                    if obj.get("kind") == "ConfigMap":
                        meta = obj.get("metadata") or {}
                        cm_index[(str(meta.get("namespace") or ""), str(meta.get("name") or ""))] = obj
                        cm_index[("", str(meta.get("name") or ""))] = obj
                for ns, cm_name, key in sorted(cfg_refs):
                    cm_obj = cm_index.get((ns, cm_name)) or cm_index.get(("", cm_name))
                    if cm_obj is None:
                        if _configmap_read_failed(ns):
                            continue
                        add(
                            "dangling-config-file",
                            "kubernetes.observations[0]",
                            f"a container config flag references ConfigMap {cm_name!r} (key {key!r}), which was not captured",
                        )
                        continue
                    cm_data = cm_obj.get("data") or {}
                    if key not in cm_data:
                        add(
                            "dangling-config-file",
                            "kubernetes.observations[0]",
                            f"ConfigMap {cm_name!r} is missing the key {key!r} referenced by a container config flag",
                        )
                    elif self.anonymized and is_withheld_token(cm_data[key]):
                        add(
                            "config-file-withheld",
                            "kubernetes.observations[0]",
                            f"ConfigMap {cm_name!r} key {key!r} is referenced by a container config flag but was withheld instead of captured as structured text",
                        )

        if self.docker is not None:
            dk = self.docker
            if not dk.observations:
                add(
                    "no-docker-observations",
                    "docker.observations",
                    "a docker section must contain at least one observation",
                )
            for oi, obs in enumerate(dk.observations):
                for ci, ctr in enumerate(obs.containers):
                    if not isinstance(ctr, dict) or (not ctr.get("Id") and not ctr.get("Name")):
                        add(
                            "docker-container-without-identity",
                            f"docker.observations[{oi}].containers[{ci}]",
                            "Docker container inspect object must carry Id or Name",
                        )

        if self.anonymized:
            for reason in PolicyScrubber().audit_serialized_json(self.model_dump_json(), allow_emails=False):
                add(f"privacy-audit-{reason.split(':', 1)[0]}", "$", reason)
        return issues

    def validate_for_publication(
        self,
        policy: ScrubPolicy | None = None,
        pub_policy: Any = None,
    ) -> list[ValidationIssue]:
        """Convenience wrapper around the consumer-side gate in `stack_record.publication`."""
        from stack_record.publication import evaluate_publication

        return evaluate_publication(self, pub_policy=pub_policy, scrub_policy=policy)


# Backwards-compatible alias while callers migrate to `StackRecord`.
K8sStackRecord = StackRecord
