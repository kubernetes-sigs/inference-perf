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

"""Build a Kubernetes stack record from one or more reads of a cluster.

One read:

    rec = capture_once(namespaces=["serving"], target_ref="InferencePool/serving/my-pool")

Reads around a benchmark run (the record then also lists what changed):

    with capture(namespaces=["serving"], target_url="http://gw.example/v1/completions") as session:
        run_benchmark()            # optionally call session.checkpoint() between load stages
    rec = session.record

The builder copies what the Kubernetes API returned. It derives nothing: no engine name,
no accelerator count, no parallelism, no verdict about the run. A consumer reads those
from the native objects (see `stack_record.publication` for one consumer).
"""

from __future__ import annotations

import threading
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator, Sequence

from stack_record.contract import (
    KubernetesSection,
    Observation,
    OutOfBand,
    Producer,
    Read,
    Run,
    RunTime,
    ScrubPolicyRef,
    StackRecord,
    compute_stack_hash,
    object_key,
    object_reference,
)
from stack_record.graph import AnchorSpec, discover_anchored_graph, discover_workload_graph, unreferenced_objects
from stack_record.k8s_client import (
    K8sReader,
    RawClusterSnapshot,
    default_reader,
    in_cluster_available,
    read_attributes_key,
    read_succeeded,
    resource_read,
    status_failure,
    status_success,
)
from stack_record.scrub import PolicyScrubber, ScrubPolicy
from stack_record.watch import InClusterPodWatchStream, KubectlPodWatchStream, PodWatchController, PodWatchStream

PACKAGE_VERSION = "0.4.0"


class TargetUnresolvedError(LookupError):
    """The benchmark target did not match any object the reader returned.

    Raised instead of emitting a record, because a record of unrelated objects would look
    like a description of the benchmarked stack.
    """


def _is_access_denied_read(read: dict[str, Any]) -> bool:
    """True when the API server refused a read with 401 Unauthorized or 403 Forbidden."""
    status = read.get("status")
    if not isinstance(status, dict) or status.get("status") == "Success":
        return False
    reason = str(status.get("reason") or "")
    code = status.get("code")
    return reason in ("Forbidden", "Unauthorized") or code in (401, 403)


def _resource_matches_kind(resource: str, kind: str) -> bool:
    """Match a Kubernetes plural resource name (e.g. 'services', 'inferencepools') to a Kind."""
    res = resource.strip().lower()
    k = kind.strip().lower()
    if not res or not k:
        return False
    if res == k or res == f"{k}s" or res == f"{k}es":
        return True
    if k.endswith("y") and res == f"{k[:-1]}ies":
        return True
    return False


def _target_resolution_denied(
    snap: RawClusterSnapshot,
    *,
    target_ref: str | None,
    target_url: str | None,
) -> bool:
    """True when an unresolved target is explained by RBAC refusal rather than absence.

    A read failure on an unrelated resource (for example `list nodes` returning 403 while
    `list services` succeeded) must not mask a nonexistent target.
    """
    if not snap.reads:
        return False

    denied_reads = [r for r in snap.reads if _is_access_denied_read(r)]
    if not denied_reads:
        return False

    # If API discovery itself was denied, the reader could not enumerate resource types at all.
    for read in denied_reads:
        non_res = read.get("nonResourceAttributes") or {}
        path = str(non_res.get("path") or "")
        if path == "/api" or path == "/apis" or path.startswith("/api/") or path.startswith("/apis/"):
            return True

    if target_ref:
        spec = AnchorSpec.parse_ref(target_ref)
        kind = spec.kind or ""
        ns = (spec.namespace or "").lower() or None
        matching_succeeded = False
        matching_denied = False
        ns_denied = False
        for read in snap.reads:
            attrs = read.get("resourceAttributes") or {}
            if attrs.get("verb") not in ("list", "get"):
                continue
            r_ns = str(attrs.get("namespace") or "").lower() or None
            if ns is not None and r_ns is not None and r_ns != ns:
                continue
            res = str(attrs.get("resource") or "")
            if _resource_matches_kind(res, kind):
                if read_succeeded(read):
                    matching_succeeded = True
                elif _is_access_denied_read(read):
                    matching_denied = True
            elif _is_access_denied_read(read) and (ns is None or r_ns == ns):
                ns_denied = True
        if matching_denied:
            return True
        if matching_succeeded:
            return False
        # Custom pluralisation not matched directly: treat as denied only when no matching read
        # succeeded and a read in the target namespace was denied.
        return ns_denied

    if target_url:
        from urllib.parse import urlparse

        parsed = urlparse(target_url if "://" in target_url else f"http://{target_url}")
        host = (parsed.hostname or "").strip().lower()
        if not host or host in ("localhost", "127.0.0.1", "::1"):
            return False
        for read in denied_reads:
            attrs = read.get("resourceAttributes") or {}
            if attrs.get("verb") not in ("list", "get"):
                continue
            res = str(attrs.get("resource") or "").lower()
            if res in ("services", "gateways") or res.endswith("routes"):
                return True

    return False


def _meta(obj: dict[str, Any]) -> dict[str, Any]:
    meta = obj.get("metadata")
    return meta if isinstance(meta, dict) else {}


def _index(objects: Sequence[dict[str, Any]] | None) -> dict[str, dict[str, Any]]:
    """Objects by identity. Secrets are never kept, even in an unscrubbed record."""
    out: dict[str, dict[str, Any]] = {}
    for obj in objects or []:
        if isinstance(obj, dict) and obj.get("kind") != "Secret":
            out.setdefault(object_key(obj), obj)
    return out


def _select_objects(
    snap: RawClusterSnapshot,
    *,
    target_ref: str | None,
    target_url: str | None,
    tracked: set[str],
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]], bool]:
    """Choose which of a snapshot's objects belong in the record.

    Returns (objects by identity, target objects, whether the target resolved).

    - With a target: the objects reachable from it along native reference fields, plus the
      objects that point at or select them (see `stack_record.graph`).
      Without one: every object connected to a Pod or Pod template in the requested
      namespaces.
    - In both cases, configuration that is linked to no workload at all (it has a `spec`
      and no owner). It cannot be shown to belong to another stack.
    - Every object selected at an earlier observation that still exists, so an object
      that merely left the graph is reported as modified, never as deleted.
    - The Nodes that selected Pods are bound to (`spec.nodeName`).
    - Every cluster-scoped class object and system-namespace controller workload read.
    - Kubernetes Events that regard a selected object.
    """
    workload = _index(snap.objects)
    everything: dict[str, dict[str, Any]] = dict(workload)
    for extra in (snap.nodes, snap.cluster_infra, snap.events):
        for key, obj in _index(extra).items():
            everything.setdefault(key, obj)

    anchors: list[dict[str, Any]] = []
    resolved = True
    selected: dict[str, dict[str, Any]] = {}
    listed = list(workload.values())
    workload_graph = discover_workload_graph(listed)
    if target_ref or target_url:
        graph = discover_anchored_graph(listed, target_ref=target_ref, target_url=target_url)
        resolved = graph.anchor_resolved
        anchors = graph.anchors
        for obj in graph.objects:
            selected[object_key(obj)] = obj
    else:
        for obj in workload_graph.objects:
            selected[object_key(obj)] = obj
    if resolved:
        for obj in unreferenced_objects(listed, workload_graph):
            selected.setdefault(object_key(obj), obj)

    for key in tracked:
        if key in everything:
            selected.setdefault(key, everything[key])

    if resolved or tracked:
        node_names = {
            str((obj.get("spec") or {}).get("nodeName"))
            for obj in selected.values()
            if obj.get("kind") == "Pod" and (obj.get("spec") or {}).get("nodeName")
        }
        for key, node in _index(snap.nodes).items():
            if str(_meta(node).get("name")) in node_names:
                selected.setdefault(key, node)

        for key, obj in _index(snap.cluster_infra).items():
            selected.setdefault(key, obj)

        selected_uids = {str(_meta(o).get("uid")) for o in selected.values() if _meta(o).get("uid")}
        selected_names = {
            (str(o.get("kind") or ""), str(_meta(o).get("namespace") or ""), str(_meta(o).get("name") or ""))
            for o in selected.values()
        }
        for key, event in _index(snap.events).items():
            ref = event.get("regarding") or event.get("involvedObject")
            if not isinstance(ref, dict):
                continue
            by_uid = ref.get("uid") and str(ref["uid"]) in selected_uids
            by_name = (
                str(ref.get("kind") or ""),
                str(ref.get("namespace") or ""),
                str(ref.get("name") or ""),
            ) in selected_names
            if by_uid or by_name:
                selected.setdefault(key, event)

    return selected, anchors, resolved


def _watch_events(
    previous: dict[str, dict[str, Any]],
    current: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    """meta/v1 WatchEvents that turn `previous` into `current`.

    A DELETED event carries the last state seen, as the Kubernetes watch API does.
    """
    events: list[dict[str, Any]] = []
    for key, obj in current.items():
        if key not in previous:
            events.append({"type": "ADDED", "object": obj})
        elif previous[key] != obj:
            events.append({"type": "MODIFIED", "object": obj})
    for key, obj in previous.items():
        if key not in current:
            events.append({"type": "DELETED", "object": obj})
    return events


def build_k8s_stack_record(
    snapshots: RawClusterSnapshot | Sequence[RawClusterSnapshot],
    *,
    target_ref: str | None = None,
    target_url: str | None = None,
    out_of_band: Sequence[dict[str, Any]] | None = None,
    run_uid: str | None = None,
    run_eid: str | None = None,
    run_user: str | None = None,
    derived_from: list[str] | None = None,
    scrub: bool = True,
    policy: ScrubPolicy | None = None,
    salt: str | None = None,
) -> StackRecord:
    """Build (and by default scrub) a record from cluster reads in time order.

    The first snapshot becomes the first observation, in which every object is ADDED.
    Each later snapshot becomes an observation listing what changed since the one before.

    `out_of_band` entries are `{"target": <ObjectReference> | None, "request": {"method",
    "path"}, "response": <verbatim payload>}`.

    Raises `TargetUnresolvedError` when a target is given and matches nothing in the first
    snapshot.
    """
    snaps = [snapshots] if isinstance(snapshots, RawClusterSnapshot) else list(snapshots)
    if not snaps:
        raise ValueError("at least one cluster snapshot is required")

    observations: list[Observation] = []
    targets: list[dict[str, Any]] = []
    state: dict[str, dict[str, Any]] = {}
    # Identity of each tracked object -> the read that last returned it (when the reader says).
    origin: dict[str, str] = {}

    for index, snap in enumerate(snaps):
        selected, anchors, resolved = _select_objects(snap, target_ref=target_ref, target_url=target_url, tracked=set(state))
        if index == 0:
            if not resolved:
                if not _target_resolution_denied(snap, target_ref=target_ref, target_url=target_url):
                    raise TargetUnresolvedError(
                        f"target {target_ref or target_url!r} matched no object in the namespaces read"
                    )
                targets = []
            else:
                targets = [object_reference(a) for a in anchors]

        for read_key, keys in snap.returned_by.items():
            for key in keys:
                origin[key] = read_key
        succeeded = {read_attributes_key(r) for r in snap.reads if read_succeeded(r)}

        # An object that is absent now is only reported as deleted when the read that used
        # to return it succeeded this time. Otherwise its state is unknown and it is carried
        # forward unchanged, with the failed read visible in this observation's read log.
        for key, obj in state.items():
            if key in selected:
                continue
            read_key = origin.get(key)
            if read_key is not None:
                if read_key not in succeeded:
                    selected[key] = obj
            elif obj.get("kind") == "Node" and snap.nodes is None:
                selected[key] = obj

        observations.append(
            Observation(
                time=snap.observed_at,
                server_version=snap.server_version,
                events=_watch_events(state, selected),
                reads=[Read(**r) for r in snap.reads],
            )
        )
        state = selected

    first = snaps[0]
    oob_entries = [OutOfBand(**entry) for entry in (out_of_band or [])]
    oob_dicts = [entry.model_dump(mode="json") for entry in oob_entries]
    scrub_policy = PolicyScrubber(policy).policy
    initial_objects = [ev["object"] for ev in observations[0].events]

    rec = StackRecord(
        kind="stack-record",
        version=StackRecord.VERSIONS[-1],
        run=Run(
            uid=run_uid or f"sr-{uuid.uuid4().hex[:12]}",
            eid=run_eid,
            cid=first.cluster_id,
            user=run_user,
            time=RunTime(start=observations[0].time, end=observations[-1].time),
        ),
        producer=Producer(name="stack-record", version=PACKAGE_VERSION),
        derived_from=derived_from,
        stack_hash=compute_stack_hash(initial_objects, oob_dicts, scrub_policy, first.server_version),
        anonymized=False,
        scrub_policy=ScrubPolicyRef(version=scrub_policy.policy_version, digest=scrub_policy.digest),
        kubernetes=KubernetesSection(
            targets=targets,
            observations=observations,
        ),
        out_of_band=oob_entries,
    )
    if scrub:
        return rec.anonymize(policy=scrub_policy, salt=salt)
    return rec


def is_pod_stale(pod: dict[str, Any], *, in_active_graph: bool = True) -> bool:
    """True when a Pod should stop being treated as an active live scrape target.

    A Pod is stale once it leaves the active serving graph, begins terminating
    (`metadata.deletionTimestamp` set), or reaches a terminal phase (`Succeeded` / `Failed`).
    """
    if not in_active_graph:
        return True
    meta = _meta(pod)
    if meta.get("deletionTimestamp"):
        return True
    phase = str((pod.get("status") or {}).get("phase") or "")
    return phase in ("Succeeded", "Failed")


@dataclass(frozen=True)
class SnapshotUpdate:
    """Live view emitted to `on_snapshot` consumers during a `capture(...)` session.

    Runtime-only helper (not part of the serialized StackRecord schema) so live scrapers
    can activate newly spawned pods and drain stale/deleted endpoints during autoscaling.
    """

    snapshot: RawClusterSnapshot
    # Objects currently in the anchored/workload graph at this observation.
    active_objects: dict[str, dict[str, Any]]
    # Full selected set (active + carried-forward tracked objects + hosting nodes/events).
    selected_objects: dict[str, dict[str, Any]]
    # Previously active or newly terminating/non-Running objects that should be drained/dropped.
    stale_objects: dict[str, dict[str, Any]]
    resolved: bool


@dataclass
class CaptureSession:
    """Handle yielded by `with stack_record.capture(...) as session:`."""

    namespaces: list[str]
    record: StackRecord | None = None
    snapshots: list[RawClusterSnapshot] = field(default_factory=list)
    out_of_band: list[dict[str, Any]] = field(default_factory=list)
    _reader: K8sReader | None = field(default=None, repr=False)
    _label_selector: str | None = field(default=None, repr=False)
    _target_ref: str | None = field(default=None, repr=False)
    _target_url: str | None = field(default=None, repr=False)
    _on_snapshot: Callable[[SnapshotUpdate], None] | None = field(default=None, repr=False)
    _tracked_keys: set[str] = field(default_factory=set, repr=False)
    _prev_active: dict[str, dict[str, Any]] = field(default_factory=dict, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def checkpoint(self) -> RawClusterSnapshot:
        """Read the cluster now (thread-safe). The record gains one observation listing what changed."""
        if self._reader is None:
            raise RuntimeError("CaptureSession has no attached K8sReader")
        update: SnapshotUpdate | None = None
        with self._lock:
            snap = self._reader.snapshot(namespaces=self.namespaces, label_selector=self._label_selector)
            self.snapshots.append(snap)
            if self._on_snapshot is not None:
                update = self._compute_snapshot_update(snap)
        if update is not None and self._on_snapshot is not None:
            self._on_snapshot(update)
        return snap

    def _compute_snapshot_update(self, snap: RawClusterSnapshot) -> SnapshotUpdate:
        selected, _, resolved = _select_objects(
            snap,
            target_ref=self._target_ref,
            target_url=self._target_url,
            tracked=set(self._tracked_keys),
        )
        # Re-run selection with empty tracked set to know which objects are still actively in-graph.
        active_only, _, _ = _select_objects(
            snap,
            target_ref=self._target_ref,
            target_url=self._target_url,
            tracked=set(),
        )
        stale: dict[str, dict[str, Any]] = {}
        active: dict[str, dict[str, Any]] = {}
        for key, obj in active_only.items():
            if obj.get("kind") == "Pod" and is_pod_stale(obj, in_active_graph=True):
                stale[key] = obj
            else:
                active[key] = obj
        for key, prev_obj in self._prev_active.items():
            if key not in active:
                stale.setdefault(key, selected.get(key, prev_obj))
        self._tracked_keys.update(selected.keys())
        self._prev_active = active
        return SnapshotUpdate(
            snapshot=snap,
            active_objects=active,
            selected_objects=selected,
            stale_objects=stale,
            resolved=resolved,
        )

    def add_out_of_band(
        self,
        *,
        method: str,
        path: str,
        response: Any,
        target: dict[str, Any] | None = None,
    ) -> None:
        """Attach a verbatim response from a non-Kubernetes API (engine info endpoint, ateapi).

        `target` is the core/v1 ObjectReference of the Pod or Service that was queried.
        """
        self.out_of_band.append({"target": target, "request": {"method": method, "path": path}, "response": response})


def capture_once(
    namespaces: list[str],
    *,
    context: str | None = None,
    label_selector: str | None = None,
    target_ref: str | None = None,
    target_url: str | None = None,
    reader: K8sReader | None = None,
    on_snapshot: Callable[[SnapshotUpdate], None] | None = None,
    out_of_band: Sequence[dict[str, Any]] | None = None,
    run_uid: str | None = None,
    run_eid: str | None = None,
    run_user: str | None = None,
    derived_from: list[str] | None = None,
    scrub: bool = True,
    policy: ScrubPolicy | None = None,
    salt: str | None = None,
) -> StackRecord:
    """Single-function entrypoint for a point-in-time Kubernetes stack record."""
    k8s = reader or default_reader(context)
    snap = k8s.snapshot(namespaces=namespaces, label_selector=label_selector)
    return build_k8s_stack_record(
        snap,
        target_ref=target_ref,
        target_url=target_url,
        out_of_band=out_of_band,
        run_uid=run_uid,
        run_eid=run_eid,
        run_user=run_user,
        derived_from=derived_from,
        scrub=scrub,
        policy=policy,
        salt=salt,
    )


@contextmanager
def capture(
    namespaces: list[str],
    *,
    context: str | None = None,
    label_selector: str | None = None,
    target_ref: str | None = None,
    target_url: str | None = None,
    enable_watch: bool = False,
    watch_stream: PodWatchStream | None = None,
    reader: K8sReader | None = None,
    on_snapshot: Callable[[SnapshotUpdate], None] | None = None,
    out_of_band: Sequence[dict[str, Any]] | None = None,
    run_uid: str | None = None,
    run_eid: str | None = None,
    run_user: str | None = None,
    derived_from: list[str] | None = None,
    scrub: bool = True,
    policy: ScrubPolicy | None = None,
    salt: str | None = None,
) -> Iterator[CaptureSession]:
    """Read the cluster before and after the body, and whenever `session.checkpoint()` is called.

    With `enable_watch=True` a Pod watch also triggers a read whenever a Pod is added,
    deleted, restarts, changes readiness, or moves. The watch only triggers reads; the
    record is always built from full reads. Its outcome is logged as a `watch` read.

    Raises `TargetUnresolvedError` before the body runs when the target matches nothing.
    """
    k8s = reader or default_reader(context)
    session = CaptureSession(
        namespaces=list(namespaces),
        out_of_band=list(out_of_band or []),
        _reader=k8s,
        _label_selector=label_selector,
        _target_ref=target_ref,
        _target_url=target_url,
        _on_snapshot=on_snapshot,
    )
    first = session.checkpoint()
    if target_ref or target_url:
        _, _, resolved = _select_objects(first, target_ref=target_ref, target_url=target_url, tracked=set())
        if not resolved and not _target_resolution_denied(first, target_ref=target_ref, target_url=target_url):
            raise TargetUnresolvedError(
                f"target {target_ref or target_url!r} matched no object in namespaces {', '.join(namespaces)}"
            )

    controllers: list[PodWatchController] = []
    if enable_watch and namespaces:
        initial_pods = [o for o in first.objects if o.get("kind") == "Pod"]

        def _on_dirty(_reason: str) -> str | None:
            snap = session.checkpoint()
            # Return the latest Pod resourceVersion if present so reconnects stay current.
            versions = [
                str(_meta(o).get("resourceVersion"))
                for o in snap.objects
                if o.get("kind") == "Pod" and _meta(o).get("resourceVersion")
            ]
            return versions[-1] if versions else None

        watch_targets = [namespaces[0]] if watch_stream is not None else list(namespaces)
        for ns in watch_targets:
            if watch_stream is not None:
                stream: PodWatchStream = watch_stream
            elif context is None and in_cluster_available():
                stream = InClusterPodWatchStream()
            else:
                stream = KubectlPodWatchStream(context=context)
            ctrl = PodWatchController(
                stream=stream,
                namespace=ns,
                initial_pods=[p for p in initial_pods if str(_meta(p).get("namespace") or ns) == ns],
                on_dirty=_on_dirty,
            )
            ctrl.start()
            controllers.append(ctrl)

    try:
        yield session
    finally:
        for ctrl in controllers:
            ctrl.stop()
        last = session.checkpoint()
        for ctrl in controllers:
            # Log what happened to the watch, in the same form as every other read.
            if ctrl.forbidden:
                status: dict[str, Any] | None = status_failure("Forbidden")
            elif ctrl.last_error:
                status = None
            else:
                status = status_success()
            last.reads.append(resource_read("watch", "pods", namespace=ctrl.namespace, status=status))

        session.record = build_k8s_stack_record(
            session.snapshots,
            target_ref=target_ref,
            target_url=target_url,
            out_of_band=session.out_of_band,
            run_uid=run_uid,
            run_eid=run_eid,
            run_user=run_user,
            derived_from=derived_from,
            scrub=scrub,
            policy=policy,
            salt=salt,
        )
