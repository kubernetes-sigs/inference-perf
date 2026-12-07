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

"""Stateless single-flight Pod watch trigger (zero timers, never watches Events).

Design grounded in GKE ClusterLoader2, OpenTelemetry Collector, and SIG API Machinery lessons:
- Watches ONLY Pods (which are backed by kube-apiserver's watch cache). NEVER watches
  Kubernetes Events (no watch cache -> very-short-watch storms on busy clusters).
- The watch never owns object state and nothing it receives is written to the record. It
  only notices structural Pod changes (UID added or deleted, restartCount increase, Ready
  flip or lastTransitionTime change, nodeName change, ownerReferences change) and trips a
  single-flight (in_flight + dirty) coalescer that asks the capture session for a full read.
- Zero debounce or polling timers: self-paces to cluster API round-trip time.
- 410 Gone / EOF recovery: triggers one full read and reopens the watch from the new
  resourceVersion. A connection that ends without delivering a single frame is retried
  once; if the retry is also empty the watch stops and reports an error, so a broken watch
  cannot turn into a loop of full cluster reads during a benchmark.
- When RBAC forbids `watch` (403) the controller stops and says so. The capture session
  logs the outcome as a `watch` read with the Status it got.
"""

from __future__ import annotations

import http.client
import json
import logging
import os
import ssl
import subprocess
import threading
import urllib.parse
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator, Protocol, runtime_checkable

from stack_record.k8s_client import IN_CLUSTER_CA_PATH, IN_CLUSTER_TOKEN_PATH

logger = logging.getLogger(__name__)


@dataclass
class WatchFrame:
    """Single decoded watch frame from Kubernetes Watch API."""

    event_type: str  # ADDED | MODIFIED | DELETED | BOOKMARK | ERROR
    obj: dict[str, Any] = field(default_factory=dict)
    resource_version: str | None = None
    status_code: int | None = None


@runtime_checkable
class PodWatchStream(Protocol):
    """Pluggable read-only Pod watch stream (mockable in tests, kubectl-backed in prod)."""

    def iter_frames(
        self,
        *,
        namespace: str,
        resource_version: str | None = None,
    ) -> Iterator[WatchFrame]: ...

    def close(self) -> None: ...


class WatchForbiddenError(PermissionError):
    """Raised when the caller lacks Kubernetes `watch` RBAC on Pods."""


class InClusterPodWatchStream:
    """Direct HTTPS Pod watch stream using mounted Kubernetes ServiceAccount credentials.

    Streams newline-delimited WatchEvents from `/api/v1/namespaces/<ns>/pods?watch=true`
    without requiring the `kubectl` binary inside the container.
    """

    def __init__(
        self,
        *,
        host: str | None = None,
        port: int | None = None,
        token_path: str = IN_CLUSTER_TOKEN_PATH,
        ca_path: str = IN_CLUSTER_CA_PATH,
        timeout_sec: float = 300.0,
        ssl_context: ssl.SSLContext | None = None,
        use_tls: bool = True,
    ):
        self.host = host or os.environ.get("KUBERNETES_SERVICE_HOST") or ""
        env_port = os.environ.get("KUBERNETES_SERVICE_PORT")
        self.port = port or (int(env_port) if env_port else 443)
        self.token_path = token_path
        self.ca_path = ca_path
        self.timeout_sec = timeout_sec
        self.use_tls = use_tls
        self._ssl_context = ssl_context or (
            ssl.create_default_context(cafile=ca_path) if use_tls and os.path.isfile(ca_path) else None
        )
        self._lock = threading.Lock()
        self._conn: http.client.HTTPConnection | None = None

    def _read_token(self) -> str:
        with open(self.token_path, encoding="utf-8") as fh:
            return fh.read().strip()

    def iter_frames(
        self,
        *,
        namespace: str,
        resource_version: str | None = None,
    ) -> Iterator[WatchFrame]:
        params: dict[str, str] = {"watch": "true", "allowWatchBookmarks": "true"}
        if resource_version:
            params["resourceVersion"] = resource_version
        ns_q = urllib.parse.quote(namespace, safe="")
        path = f"/api/v1/namespaces/{ns_q}/pods?{urllib.parse.urlencode(params)}"

        if self.use_tls:
            conn: http.client.HTTPConnection = http.client.HTTPSConnection(
                self.host, self.port, timeout=self.timeout_sec, context=self._ssl_context
            )
        else:
            conn = http.client.HTTPConnection(self.host, self.port, timeout=self.timeout_sec)
        with self._lock:
            self._conn = conn

        try:
            conn.request(
                "GET",
                path,
                headers={
                    "Accept": "application/json",
                    "Authorization": f"Bearer {self._read_token()}",
                },
            )
            resp = conn.getresponse()
            if resp.status in (401, 403):
                body = resp.read().decode("utf-8", "replace").strip()
                raise WatchForbiddenError(body or f"HTTP {resp.status} watching pods in {namespace}")
            if resp.status != 200:
                body = resp.read().decode("utf-8", "replace").strip()
                raise RuntimeError(f"Pod watch HTTP {resp.status}: {body}")

            while True:
                raw_line = resp.readline()
                if not raw_line:
                    break
                line = raw_line.decode("utf-8", "replace").strip()
                if not line:
                    continue
                try:
                    payload = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(payload, dict):
                    continue
                etype = str(payload.get("type") or "").upper()
                obj = payload.get("object") or {}
                if not isinstance(obj, dict):
                    obj = {}
                rv = str((obj.get("metadata") or {}).get("resourceVersion") or "") or None
                code = int(obj.get("code")) if etype == "ERROR" and obj.get("code") else None
                yield WatchFrame(event_type=etype, obj=obj, resource_version=rv, status_code=code)
        finally:
            with self._lock:
                if self._conn is conn:
                    self._conn = None
            try:
                conn.close()
            except Exception:
                pass

    def close(self) -> None:
        with self._lock:
            conn = self._conn
            self._conn = None
        if conn is not None:
            try:
                if conn.sock is not None:
                    conn.sock.close()
            except Exception:
                pass
            try:
                conn.close()
            except Exception:
                pass


class KubectlPodWatchStream:
    """Zero-dependency Pod watch stream backed by `kubectl get pods --watch-only`."""

    def __init__(self, context: str | None = None):
        self.context = context
        self._proc: subprocess.Popen[str] | None = None
        self._lock = threading.Lock()

    def iter_frames(
        self,
        *,
        namespace: str,
        resource_version: str | None = None,
    ) -> Iterator[WatchFrame]:
        cmd = ["kubectl"]
        if self.context:
            cmd.extend(["--context", self.context])
        cmd.extend(
            [
                "get",
                "pods",
                "-n",
                namespace,
                "--watch-only",
                "--output-watch-events",
                "-o",
                "json",
            ]
        )
        if resource_version:
            cmd.extend(["--resource-version", resource_version])

        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        with self._lock:
            self._proc = proc

        assert proc.stdout is not None
        decoder = json.JSONDecoder()
        buf = ""
        try:
            for line in proc.stdout:
                buf += line
                while buf:
                    stripped = buf.lstrip()
                    if not stripped:
                        buf = ""
                        break
                    try:
                        payload, idx = decoder.raw_decode(stripped)
                        buf = stripped[idx:]
                    except json.JSONDecodeError:
                        break
                    if not isinstance(payload, dict):
                        continue
                    etype = str(payload.get("type") or "").upper()
                    obj = payload.get("object") or {}
                    if not isinstance(obj, dict):
                        obj = {}
                    rv = str((obj.get("metadata") or {}).get("resourceVersion") or "") or None
                    code = int(obj.get("code")) if etype == "ERROR" and obj.get("code") else None
                    yield WatchFrame(event_type=etype, obj=obj, resource_version=rv, status_code=code)
        finally:
            stderr_text = ""
            if proc.stderr is not None:
                try:
                    stderr_text = proc.stderr.read()
                except Exception:
                    pass
            proc.wait(timeout=2)
            with self._lock:
                if self._proc is proc:
                    self._proc = None
            if proc.returncode not in (0, None, -15, -9):
                low = stderr_text.lower()
                if "forbidden" in low or "cannot watch resource" in low:
                    raise WatchForbiddenError(stderr_text.strip())

    def close(self) -> None:
        with self._lock:
            proc = self._proc
            self._proc = None
        if proc is not None and proc.poll() is None:
            proc.terminate()


@dataclass
class _PodEdgeState:
    restarts: dict[str, int]
    ready_status: str | None
    ready_ts: str | None
    node_name: str | None
    owner_uids: tuple[str, ...]
    pod_ip: str | None = None
    deletion_timestamp: str | None = None


def _extract_pod_edge_state(pod: dict[str, Any]) -> _PodEdgeState:
    meta = pod.get("metadata") or {}
    status = pod.get("status") or {}
    restarts: dict[str, int] = {}
    for cs in (status.get("containerStatuses") or []) + (status.get("initContainerStatuses") or []):
        if isinstance(cs, dict) and cs.get("name"):
            restarts[str(cs["name"])] = int(cs.get("restartCount") or 0)
    ready_status = None
    ready_ts = None
    for cond in status.get("conditions") or []:
        if isinstance(cond, dict) and cond.get("type") == "Ready":
            ready_status = str(cond.get("status")) if cond.get("status") is not None else None
            ready_ts = str(cond.get("lastTransitionTime")) if cond.get("lastTransitionTime") else None
            break
    node_name = str((pod.get("spec") or {}).get("nodeName") or "") or None
    owner_uids = tuple(
        sorted(str(o.get("uid") or "") for o in (meta.get("ownerReferences") or []) if isinstance(o, dict) and o.get("uid"))
    )
    pod_ip = str(status.get("podIP") or "") or None
    deletion_timestamp = str(meta.get("deletionTimestamp") or "") or None
    return _PodEdgeState(
        restarts=restarts,
        ready_status=ready_status,
        ready_ts=ready_ts,
        node_name=node_name,
        owner_uids=owner_uids,
        pod_ip=pod_ip,
        deletion_timestamp=deletion_timestamp,
    )


class PodWatchController:
    """Edge-filtered, single-flight coalescing dirty-flag controller over Pod Watch streams."""

    def __init__(
        self,
        *,
        stream: PodWatchStream,
        namespace: str,
        initial_pods: list[dict[str, Any]],
        on_dirty: Callable[[str], str | None],
        initial_resource_version: str | None = None,
    ):
        self.stream = stream
        self.namespace = namespace
        self.on_dirty = on_dirty
        self.last_resource_version = initial_resource_version

        self._cond = threading.Condition()
        self._in_flight = False
        self._dirty = False
        self._pending_reason: str | None = None
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._worker_thread: threading.Thread | None = None

        self.resync_count = 0
        self.trigger_count = 0
        self.coalesced_count = 0
        self.forbidden = False
        self.last_error: str | None = None

        self._seen_pods: dict[str, _PodEdgeState] = {}
        for p in initial_pods:
            uid = str((p.get("metadata") or {}).get("uid") or "")
            if uid:
                self._seen_pods[uid] = _extract_pod_edge_state(p)

    def _is_structural_edge(self, frame: WatchFrame) -> str | None:
        if frame.event_type == "BOOKMARK":
            return None
        if frame.event_type == "ERROR":
            if frame.status_code == 410:
                return "watch_410_gone"
            return "watch_error"
        pod = frame.obj
        uid = str((pod.get("metadata") or {}).get("uid") or "")
        if not uid:
            return None

        if frame.event_type == "DELETED":
            self._seen_pods.pop(uid, None)
            return "pod_deleted"

        new_state = _extract_pod_edge_state(pod)
        prev = self._seen_pods.get(uid)
        self._seen_pods[uid] = new_state

        if prev is None:
            return "pod_added"
        for cname, rc in new_state.restarts.items():
            if rc > prev.restarts.get(cname, 0):
                return "pod_restart_incremented"
        if new_state.ready_status != prev.ready_status or (
            new_state.ready_ts and prev.ready_ts and new_state.ready_ts != prev.ready_ts
        ):
            return "pod_ready_transition"
        if new_state.node_name != prev.node_name:
            return "pod_node_changed"
        if new_state.owner_uids != prev.owner_uids:
            return "pod_owner_changed"
        if new_state.pod_ip != prev.pod_ip:
            return "pod_ip_changed"
        if new_state.deletion_timestamp != prev.deletion_timestamp:
            return "pod_terminating"
        return None

    def _dispatch_single_flight(self, reason: str, *, synchronous: bool = False) -> None:
        """Zero-timer single-flight coalescer.

        When running asynchronously (start()), signals the dedicated worker thread so the
        watch reader never blocks and cannot be evicted by kube-apiserver as a slow consumer.
        """
        if synchronous:
            self.trigger_count += 1
            new_rv = self.on_dirty(reason)
            if new_rv:
                self.last_resource_version = new_rv
            return

        with self._cond:
            if self._in_flight or self._dirty:
                self._dirty = True
                self._pending_reason = reason
                self.coalesced_count += 1
            else:
                self._dirty = True
                self._pending_reason = reason
            self._cond.notify()

    def _worker_loop(self) -> None:
        while True:
            with self._cond:
                while not self._dirty and not self._stop_event.is_set():
                    self._cond.wait()
                if self._stop_event.is_set() and not self._dirty:
                    return
                self._dirty = False
                cur_reason = self._pending_reason or "coalesced_edge"
                self._pending_reason = None
                self._in_flight = True

            done = False
            try:
                self.trigger_count += 1
                new_rv = self.on_dirty(cur_reason)
                if new_rv:
                    self.last_resource_version = new_rv
            except Exception as exc:
                self.last_error = str(exc)
            finally:
                with self._cond:
                    self._in_flight = False
                    done = self._stop_event.is_set() and not self._dirty
                    self._cond.notify_all()
            if done:
                return

    def process_frame(self, frame: WatchFrame, *, synchronous: bool = False) -> bool:
        """Process one watch frame; returns True if the stream must resync & reconnect."""
        if frame.resource_version and frame.event_type != "ERROR":
            self.last_resource_version = frame.resource_version
        reason = self._is_structural_edge(frame)
        if reason is None:
            return False
        if reason in ("watch_410_gone", "watch_error"):
            self.resync_count += 1
            self.last_resource_version = None
            self._dispatch_single_flight(reason, synchronous=synchronous)
            return True
        self._dispatch_single_flight(reason, synchronous=synchronous)
        return False

    def _run_loop(self) -> None:
        # A connection that delivers at least one frame is healthy and is reopened whenever
        # it ends (the API server closes watches routinely). One that delivers nothing is
        # retried once. Two empty connections in a row stop the watch with an error.
        previous_connection_empty = False
        while not self._stop_event.is_set():
            frames_seen = 0
            failure: str | None = None
            try:
                need_resync = False
                for frame in self.stream.iter_frames(
                    namespace=self.namespace,
                    resource_version=self.last_resource_version,
                ):
                    if self._stop_event.is_set():
                        return
                    frames_seen += 1
                    if self.process_frame(frame, synchronous=False):
                        need_resync = True
                        break
                if self._stop_event.is_set():
                    return
                if not need_resync:
                    # Server-initiated EOF: read once so nothing that happened while the
                    # watch was closed is missed.
                    self.resync_count += 1
                    self._dispatch_single_flight("watch_eof_resync", synchronous=False)
            except WatchForbiddenError as exc:
                self.forbidden = True
                self.last_error = str(exc)
                return
            except Exception as exc:
                failure = str(exc) or type(exc).__name__
                self.resync_count += 1
                self._dispatch_single_flight("watch_exception_resync", synchronous=False)

            if frames_seen == 0 and previous_connection_empty:
                self.last_error = failure or "watch connection ended twice in a row without delivering a frame"
                return
            previous_connection_empty = frames_seen == 0

    def start(self) -> None:
        self._worker_thread = threading.Thread(target=self._worker_loop, daemon=True)
        self._worker_thread.start()
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()

    def stop(self, join_timeout: float = 2.0) -> None:
        self._stop_event.set()
        self.stream.close()
        with self._cond:
            self._cond.notify_all()
        if self._thread is not None:
            self._thread.join(timeout=join_timeout)
        if self._worker_thread is not None:
            self._worker_thread.join(timeout=join_timeout)
