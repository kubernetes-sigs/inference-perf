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

"""Consumer-side publication gate for Kubernetes stack records.

The record carries facts only. Whether a run is acceptable for a results store is a
consumer decision, and this module is one such consumer: it reads the native objects in
the record and applies a `PublicationPolicy` (a versioned data file) to them. Nothing here
is written back into the record.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from stack_record.contract import (
    StackRecord,
    ValidationIssue,
    has_controller_owner,
    object_key,
)
from stack_record.scrub import ScrubPolicy, is_withheld_token

DEFAULT_PUBLICATION_POLICY_PATH = Path(__file__).parent / "policies" / "default_publication_policy.yaml"

_CONTAINER_STATUS_KEYS = ("containerStatuses", "initContainerStatuses", "ephemeralContainerStatuses")
_CONTAINER_SPEC_KEYS = ("containers", "initContainers", "ephemeralContainers")
_WORKLOAD_KINDS = ("Deployment", "DaemonSet", "StatefulSet")


@dataclass(frozen=True)
class PublicationPolicy:
    """Rules one consumer applies before accepting a record. Loaded from a data file.

    Every `allow_*` flag permits one native fact observed after the first observation and
    defaults to False, so an unset policy is the strictest one.
    """

    policy_version: str = "unversioned"
    allow_pod_added: bool = False
    allow_pod_deleted: bool = False
    allow_replicas_changed: bool = False
    allow_config_edits: bool = False
    allow_container_restarts: bool = False
    allow_readiness_loss: bool = False
    allow_readiness_transitions: bool = False
    allow_job_suspension: bool = False
    allow_withheld_event_reasons: bool = False
    ignored_container_names: frozenset[str] = frozenset()
    disqualifying_event_reasons: frozenset[str] = frozenset()
    require_runtime_config_for_private_images: bool = True
    require_system_controllers: bool = False
    kinds_requiring_out_of_band: frozenset[str] = frozenset()
    tolerated_read_failures: tuple[dict[str, Any], ...] = ()
    required_reads: tuple[dict[str, Any], ...] = ()
    digest: str = ""

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> PublicationPolicy:
        known = {
            "policy_version",
            "allow_pod_added",
            "allow_pod_deleted",
            "allow_replicas_changed",
            "allow_config_edits",
            "allow_container_restarts",
            "allow_readiness_loss",
            "allow_readiness_transitions",
            "allow_job_suspension",
            "allow_withheld_event_reasons",
            "ignored_container_names",
            "disqualifying_event_reasons",
            "require_runtime_config_for_private_images",
            "require_system_controllers",
            "kinds_requiring_out_of_band",
            "tolerated_read_failures",
            "required_reads",
        }
        unknown = sorted(set(raw) - known)
        if unknown:
            # A misspelled flag must not silently fall back to its default.
            raise ValueError(f"unknown publication policy keys: {', '.join(unknown)}")
        kwargs: dict[str, Any] = {}
        for key in known:
            if key not in raw:
                continue
            value = raw[key]
            if key in ("ignored_container_names", "disqualifying_event_reasons", "kinds_requiring_out_of_band"):
                kwargs[key] = frozenset(str(v) for v in (value or []))
            elif key in ("tolerated_read_failures", "required_reads"):
                kwargs[key] = tuple(dict(v) for v in (value or []))
            elif key == "policy_version":
                kwargs[key] = str(value)
            else:
                kwargs[key] = bool(value)
        kwargs["digest"] = (
            "sha256:"
            + hashlib.sha256(json.dumps(raw, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")).hexdigest()
        )
        return cls(**kwargs)

    @classmethod
    def load(cls, path: Path | str | None = None) -> PublicationPolicy:
        target = Path(path) if path is not None else DEFAULT_PUBLICATION_POLICY_PATH
        return cls.from_dict(yaml.safe_load(target.read_text(encoding="utf-8")) or {})

    def with_overrides(self, **overrides: Any) -> PublicationPolicy:
        """Copy of this policy with some rules changed (the digest then describes the base file only)."""
        data = {f: getattr(self, f) for f in self.__dataclass_fields__}
        unknown = sorted(set(overrides) - set(data))
        if unknown:
            raise ValueError(f"unknown publication policy keys: {', '.join(unknown)}")
        data.update(overrides)
        for key in ("ignored_container_names", "disqualifying_event_reasons", "kinds_requiring_out_of_band"):
            data[key] = frozenset(data[key])
        data["tolerated_read_failures"] = tuple(data["tolerated_read_failures"])
        data["required_reads"] = tuple(data["required_reads"])
        return PublicationPolicy(**data)


def changed_paths(before: Any, after: Any, prefix: str = "") -> list[str]:
    """Dotted paths at which two JSON values differ. A list whose length changed is one path."""
    if isinstance(before, dict) and isinstance(after, dict):
        out: list[str] = []
        for key in sorted(set(before) | set(after), key=str):
            path = f"{prefix}.{key}" if prefix else str(key)
            if key not in before or key not in after:
                out.append(path)
            else:
                out.extend(changed_paths(before[key], after[key], path))
        return out
    if isinstance(before, list) and isinstance(after, list):
        if len(before) != len(after):
            return [prefix]
        out = []
        for i, (x, y) in enumerate(zip(before, after, strict=True)):
            out.extend(changed_paths(x, y, f"{prefix}[{i}]"))
        return out
    return [] if before == after else [prefix]


def _meta(obj: dict[str, Any]) -> dict[str, Any]:
    meta = obj.get("metadata")
    return meta if isinstance(meta, dict) else {}


def _condition(obj: dict[str, Any], cond_type: str) -> dict[str, Any] | None:
    for cond in (obj.get("status") or {}).get("conditions") or []:
        if isinstance(cond, dict) and cond.get("type") == cond_type:
            return cond
    return None


def _describe(obj: dict[str, Any]) -> str:
    meta = _meta(obj)
    ns = meta.get("namespace")
    return f"{obj.get('kind', '')} {ns + '/' if ns else ''}{meta.get('name', '')}"


def _requests_device(pod_spec: dict[str, Any]) -> bool:
    """True when a Pod asks for an extended resource (a resource name with a domain, such as
    `nvidia.com/gpu` or `google.com/tpu`) or a DRA claim."""
    if pod_spec.get("resourceClaims"):
        return True
    for c_key in _CONTAINER_SPEC_KEYS:
        for container in pod_spec.get(c_key) or []:
            if not isinstance(container, dict):
                continue
            resources = container.get("resources") or {}
            for bucket in ("limits", "requests"):
                for name in resources.get(bucket) or {}:
                    if "/" in str(name) and not str(name).startswith("kubernetes.io/"):
                        return True
            if resources.get("claims"):
                return True
    return False


def _read_ok(status: dict[str, Any] | None) -> bool:
    return isinstance(status, dict) and status.get("status") == "Success"


def _read_access_denied(status: dict[str, Any] | None) -> bool:
    if not isinstance(status, dict) or status.get("status") == "Success":
        return False
    reason = str(status.get("reason") or "")
    code = status.get("code")
    return reason in ("Forbidden", "Unauthorized") or code in (401, 403)


def evaluate_publication(
    record: StackRecord,
    pub_policy: PublicationPolicy | None = None,
    scrub_policy: ScrubPolicy | None = None,
) -> list[ValidationIssue]:
    """Return every reason this consumer would refuse to publish the record (empty means accept)."""
    pub = pub_policy or PublicationPolicy.load()
    pol = scrub_policy or ScrubPolicy.load()
    issues: list[ValidationIssue] = list(record.validate())

    def add(rule: str, path: str, message: str) -> None:
        issues.append(ValidationIssue(rule=rule, path=path, message=message))

    if not record.anonymized:
        add("publication-not-anonymized", "anonymized", "only records the scrub policy was applied to can be published")
    if record.scrub_policy is not None and record.scrub_policy.digest != pol.digest:
        add(
            "publication-scrub-policy-mismatch",
            "scrub_policy.digest",
            "the record was produced with a different scrub policy than the one this consumer trusts",
        )

    if record.kubernetes is None:
        if record.docker is not None:
            dk_obs = record.docker.observations
            if not dk_obs or not dk_obs[0].containers:
                add(
                    "publication-no-containers", "docker.observations[0]", "the first docker observation contains no container"
                )
            for oi, obs in enumerate(dk_obs):
                for ri, read in enumerate(obs.reads):
                    if not read.ok:
                        add(
                            "publication-read-failed",
                            f"docker.observations[{oi}].reads[{ri}]",
                            f"docker read {read.path} did not succeed" + (f" ({read.error})" if read.error else ""),
                        )
        return issues

    k8s_observations = record.kubernetes.observations

    # -- what the collector could read ---------------------------------------------------
    system_read_ok = False
    for oi, obs in enumerate(k8s_observations):
        for ri, read in enumerate(obs.reads):
            attrs = read.resourceAttributes or read.nonResourceAttributes or {}
            in_system_ns = attrs.get("namespace") in pol.public_system_namespaces
            if _read_ok(read.status):
                if in_system_ns and attrs.get("verb") == "list":
                    system_read_ok = True
                continue
            if any(all(attrs.get(k) == v for k, v in matcher.items()) for matcher in pub.tolerated_read_failures):
                continue
            if (
                pub.required_reads
                and _read_access_denied(read.status)
                and not any(all(attrs.get(k) == v for k, v in matcher.items()) for matcher in pub.required_reads)
            ):
                continue
            if in_system_ns and not pub.require_system_controllers:
                continue
            reason = (read.status or {}).get("reason") if isinstance(read.status, dict) else None
            add(
                "publication-read-failed",
                f"kubernetes.observations[{oi}].reads[{ri}]",
                f"read {json.dumps(attrs, sort_keys=True)} did not succeed"
                + (f" ({reason})" if reason else " (no Status received)"),
            )

    oob_target_uids = {
        str(entry.target.get("uid"))
        for entry in record.out_of_band
        if isinstance(entry.target, dict) and entry.target.get("uid")
    }

    state: dict[str, dict[str, Any]] = {}

    def nodes_by_name() -> dict[str, dict[str, Any]]:
        return {str(_meta(o).get("name")): o for o in state.values() if o.get("kind") == "Node"}

    def check_node(node: dict[str, Any], path: str) -> None:
        labels = _meta(node).get("labels") or {}
        for key, allowed in pol.public_node_label_values.items():
            if key in labels and labels[key] not in allowed:
                add(
                    "publication-unlisted-hardware",
                    f"{path}.object.metadata.labels",
                    f"Node label {key}={labels[key]!r} is not on the public hardware list",
                )

    def check_pod(pod: dict[str, Any], path: str) -> None:
        spec = pod.get("spec") or {}
        status = pod.get("status") or {}
        node_name = spec.get("nodeName")
        node = nodes_by_name().get(str(node_name)) if node_name else None
        if node_name and node is None:
            add(
                "publication-missing-node",
                f"{path}.object.spec.nodeName",
                f"the Node hosting {_describe(pod)} was not captured",
            )
        if node is not None and _requests_device(spec):
            labels = _meta(node).get("labels") or {}
            if not any(key in labels for key in pol.public_node_label_values):
                add(
                    "publication-unidentified-accelerator",
                    f"{path}.object.spec",
                    f"{_describe(pod)} requests a device but its Node carries none of the labels "
                    f"that identify public hardware ({', '.join(sorted(pol.public_node_label_values))})",
                )

        image_refs: list[str] = []
        status_names: set[str] = set()
        for status_key in _CONTAINER_STATUS_KEYS:
            for ci, cs in enumerate(status.get(status_key) or []):
                if not isinstance(cs, dict):
                    continue
                status_names.add(str(cs.get("name")))
                image_id = str(cs.get("imageID") or "")
                image_refs.append(image_id)
                if "@sha256:" not in image_id:
                    add(
                        "publication-missing-image-digest",
                        f"{path}.object.status.{status_key}[{ci}].imageID",
                        f"container {cs.get('name')!r} of {_describe(pod)} has no resolved image digest",
                    )
        for c_key in _CONTAINER_SPEC_KEYS:
            for ci, container in enumerate(spec.get(c_key) or []):
                if not isinstance(container, dict):
                    continue
                image_refs.append(str(container.get("image") or ""))
                if status.get("phase") == "Running" and str(container.get("name")) not in status_names:
                    add(
                        "publication-missing-image-digest",
                        f"{path}.object.spec.{c_key}[{ci}]",
                        f"running container {container.get('name')!r} of {_describe(pod)} has no status entry, so no resolved image digest",
                    )
        if (
            pub.require_runtime_config_for_private_images
            and any("<REDACTED" in ref for ref in image_refs)
            and str(_meta(pod).get("uid")) not in oob_target_uids
        ):
            add(
                "publication-private-image-without-runtime-config",
                f"{path}.object",
                f"{_describe(pod)} runs an image whose reference was redacted, and no out_of_band entry targets this Pod",
            )

    def judge_pod_change(prev: dict[str, Any], cur: dict[str, Any], path: str) -> None:
        prev_status = prev.get("status") or {}
        cur_status = cur.get("status") or {}
        if not pub.allow_container_restarts:
            for status_key in _CONTAINER_STATUS_KEYS:
                before = {
                    str(cs.get("name")): int(cs.get("restartCount") or 0)
                    for cs in prev_status.get(status_key) or []
                    if isinstance(cs, dict)
                }
                for ci, cs in enumerate(cur_status.get(status_key) or []):
                    if not isinstance(cs, dict):
                        continue
                    name = str(cs.get("name"))
                    now = int(cs.get("restartCount") or 0)
                    if name in pub.ignored_container_names or now <= before.get(name, 0):
                        continue
                    terminated = (cs.get("lastState") or {}).get("terminated") or {}
                    why = f", last termination reason {terminated['reason']}" if terminated.get("reason") else ""
                    add(
                        "publication-container-restarted",
                        f"{path}.object.status.{status_key}[{ci}].restartCount",
                        f"container {name!r} of {_describe(cur)} restarted ({before.get(name, 0)} -> {now}{why})",
                    )
        judge_readiness(prev, cur, path)
        if not _meta(prev).get("deletionTimestamp") and _meta(cur).get("deletionTimestamp") and not pub.allow_pod_deleted:
            add(
                "publication-pod-deleted",
                f"{path}.object.metadata.deletionTimestamp",
                f"{_describe(cur)} began terminating during the run",
            )
        if not pub.allow_config_edits:
            edited = [p for p in changed_paths(prev.get("spec") or {}, cur.get("spec") or {}, "spec") if p != "spec.nodeName"]
            if edited:
                add(
                    "publication-config-edited",
                    f"{path}.object",
                    f"{_describe(cur)} changed during the run at {', '.join(edited[:5])}",
                )

    def judge_readiness(prev: dict[str, Any], cur: dict[str, Any], path: str) -> None:
        before = _condition(prev, "Ready")
        after = _condition(cur, "Ready")
        if not before or before.get("status") != "True":
            return
        if not after or after.get("status") != "True":
            if not pub.allow_readiness_loss:
                add(
                    "publication-readiness-lost",
                    f"{path}.object.status.conditions",
                    f"{_describe(cur)} stopped being Ready during the run",
                )
        elif (
            before.get("lastTransitionTime")
            and after.get("lastTransitionTime")
            and before["lastTransitionTime"] != after["lastTransitionTime"]
            and not pub.allow_readiness_transitions
        ):
            add(
                "publication-readiness-transition",
                f"{path}.object.status.conditions",
                f"{_describe(cur)} left and regained Ready during the run (lastTransitionTime moved)",
            )

    def judge_event_object(obj: dict[str, Any], path: str) -> None:
        reason = obj.get("reason")
        if reason in pub.disqualifying_event_reasons:
            regarding = obj.get("regarding") or obj.get("involvedObject") or {}
            add(
                "publication-disqualifying-event",
                f"{path}.object.reason",
                f"Event {reason} was reported for {regarding.get('kind', '')} {regarding.get('name', '')} during the run",
            )
        elif is_withheld_token(reason) and not pub.allow_withheld_event_reasons:
            add(
                "publication-withheld-event-reason",
                f"{path}.object.reason",
                "an Event was reported during the run whose reason the scrub policy does not publish",
            )

    def judge_job(prev: dict[str, Any], cur: dict[str, Any], path: str) -> None:
        if pub.allow_job_suspension:
            return
        was_suspended = bool((prev.get("spec") or {}).get("suspend"))
        is_suspended = bool((cur.get("spec") or {}).get("suspend"))
        newly_true = [
            ctype
            for ctype in ("Suspended", "Failed")
            if (_condition(cur, ctype) or {}).get("status") == "True"
            and (_condition(prev, ctype) or {}).get("status") != "True"
        ]
        if (is_suspended and not was_suspended) or newly_true:
            reason = next(
                (
                    str((_condition(cur, ctype) or {}).get("reason"))
                    for ctype in newly_true
                    if (_condition(cur, ctype) or {}).get("reason")
                ),
                "",
            )
            add(
                "publication-job-suspended-or-failed",
                f"{path}.object",
                f"{_describe(cur)} was suspended or failed during the run" + (f" ({reason})" if reason else ""),
            )

    def judge_object_change(prev: dict[str, Any], cur: dict[str, Any], path: str) -> None:
        kind = cur.get("kind")
        if kind == "Job":
            judge_job(prev, cur, path)
        diffs = [
            p
            for p in changed_paths(prev, cur)
            if not p.startswith("status")
            and p not in ("metadata.resourceVersion", "metadata.generation")
            and not p.startswith("metadata.managedFields")
            and not (kind == "Job" and p == "spec.suspend")
        ]
        replica_paths = [p for p in diffs if p.rsplit(".", 1)[-1] == "replicas"]
        other_paths = [p for p in diffs if p not in replica_paths]
        if replica_paths and not pub.allow_replicas_changed:
            add(
                "publication-replicas-changed",
                f"{path}.object",
                f"{_describe(cur)} changed {', '.join(replica_paths)} during the run",
            )
        if has_controller_owner(cur):
            return  # Derived from an owner whose own changes are judged.
        if pub.allow_config_edits:
            return
        if other_paths:
            add(
                "publication-config-edited",
                f"{path}.object",
                f"{_describe(cur)} changed during the run at {', '.join(other_paths[:5])}",
            )
        elif not replica_paths:
            generation_moved = _meta(prev).get("generation") != _meta(cur).get("generation")
            written = _meta(prev).get("resourceVersion") != _meta(cur).get("resourceVersion")
            # A ConfigMap has no status and no generation, so a new resourceVersion with
            # identical content means it was written and restored between observations.
            if generation_moved or (kind == "ConfigMap" and written):
                add(
                    "publication-config-edited",
                    f"{path}.object.metadata",
                    f"{_describe(cur)} was written during the run and its content is the same again",
                )

    # -- first observation: the stack as benchmarked ---------------------------------------
    if k8s_observations:
        for ev in k8s_observations[0].events:
            obj = ev.get("object")
            if isinstance(obj, dict):
                state[object_key(obj)] = obj
        for ei, ev in enumerate(k8s_observations[0].events):
            obj = ev.get("object")
            if not isinstance(obj, dict):
                continue
            path = f"kubernetes.observations[0].events[{ei}]"
            if obj.get("kind") == "Node":
                check_node(obj, path)
            elif obj.get("kind") == "Pod":
                check_pod(obj, path)

    if not any(o.get("kind") == "Pod" for o in state.values()):
        add("publication-no-pods", "kubernetes.observations[0]", "the first observation contains no Pod")
    if not record.out_of_band:
        needing = sorted(
            {f"{o.get('kind')}.{str(o.get('apiVersion') or '').rpartition('/')[0]}" for o in state.values()}
            & pub.kinds_requiring_out_of_band
        )
        for kind_group in needing:
            add(
                "publication-missing-out-of-band",
                "out_of_band",
                f"the stack contains {kind_group}, whose configuration is partly held outside the "
                "Kubernetes API, and the record has no out_of_band payload",
            )
    if (
        pub.require_system_controllers
        and not system_read_ok
        and not any(
            o.get("kind") in _WORKLOAD_KINDS and _meta(o).get("namespace") in pol.public_system_namespaces
            for o in state.values()
        )
    ):
        add(
            "publication-missing-system-controllers",
            "kubernetes.observations[0]",
            "no controller workload from a system namespace was captured",
        )

    # -- later observations: what changed while the benchmark ran ----------------------------
    for oi, obs in enumerate(k8s_observations[1:], start=1):
        added_here: list[tuple[dict[str, Any], str]] = []
        for ei, ev in enumerate(obs.events):
            obj = ev.get("object")
            if not isinstance(obj, dict):
                continue
            path = f"kubernetes.observations[{oi}].events[{ei}]"
            etype = ev.get("type")
            kind = obj.get("kind")
            key = object_key(obj)
            prev = state.get(key)

            if kind == "Event":
                if etype in ("ADDED", "MODIFIED"):
                    judge_event_object(obj, path)
            elif kind == "Pod":
                if etype == "ADDED":
                    if not pub.allow_pod_added:
                        add("publication-pod-added", path, f"{_describe(obj)} appeared during the run")
                    added_here.append((obj, path))
                elif etype == "DELETED":
                    if not pub.allow_pod_deleted:
                        add("publication-pod-deleted", path, f"{_describe(obj)} was deleted during the run")
                elif prev is not None:
                    judge_pod_change(prev, obj, path)
            elif kind == "Node":
                if etype == "ADDED":
                    added_here.append((obj, path))
                elif etype == "MODIFIED" and prev is not None:
                    judge_readiness(prev, obj, path)
            elif etype == "MODIFIED" and prev is not None:
                judge_object_change(prev, obj, path)
            elif etype in ("ADDED", "DELETED") and not has_controller_owner(obj) and not pub.allow_config_edits:
                verb = "added" if etype == "ADDED" else "deleted"
                add("publication-config-edited", path, f"{_describe(obj)} was {verb} during the run")

            if etype == "DELETED":
                state.pop(key, None)
            else:
                state[key] = obj
        for obj, path in added_here:
            if obj.get("kind") == "Node":
                check_node(obj, path)
            else:
                check_pod(obj, path)

    return issues
