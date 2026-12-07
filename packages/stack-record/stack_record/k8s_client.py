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

"""Read-only Kubernetes readers with per-read outcome logging.

`ApiServerReader` is the default. It asks the API server which resource types it serves
(API discovery) and lists every listable namespaced type in the requested namespaces, over
one authenticated connection opened by `kubectl proxy`. No list of resource types in this
file decides what a record can contain.

`KubectlReader` is the fallback for hosts where `kubectl proxy` cannot open a unix socket.
It runs one `kubectl get` per resource type from the fixed lists below.

Neither reader ever sends a request that changes the cluster, and neither reads Secrets.
"""

from __future__ import annotations

import datetime
import http.client
import json
import logging
import os
import re
import shutil
import socket
import ssl
import subprocess
import tempfile
import threading
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Protocol, runtime_checkable

from stack_record.contract import object_key
from stack_record.scrub import ScrubPolicy

logger = logging.getLogger(__name__)

# Resource types the fallback `KubectlReader` lists. With that reader these lists bound what
# a record can contain: an object whose type is not listed here is never read. The record's
# read log states exactly which types were listed, so the bound is visible to a consumer.
# `ApiServerReader` does not use the two namespaced lists: it lists what discovery reports.
# Secrets are never listed by either reader.
CORE_NAMESPACED_RESOURCES = (
    "pods",
    "replicasets.apps",
    "deployments.apps",
    "statefulsets.apps",
    "daemonsets.apps",
    "jobs.batch",
    "services",
    "endpointslices.discovery.k8s.io",
    "horizontalpodautoscalers.autoscaling",
    "configmaps",
    "persistentvolumeclaims",
)

# Listed only when API discovery reports the type as served by the cluster.
OPTIONAL_NAMESPACED_RESOURCES = (
    "leaderworkersets.leaderworkerset.x-k8s.io",
    "disaggregatedsets.disaggregatedset.x-k8s.io",
    "inferencepools.inference.networking.x-k8s.io",
    "inferencepools.inference.networking.k8s.io",
    "inferenceobjectives.inference.networking.x-k8s.io",
    "gateways.gateway.networking.k8s.io",
    "httproutes.gateway.networking.k8s.io",
    "dynamographdeployments.nvidia.com",
    "dynamocomponentdeployments.nvidia.com",
    "dynamographdeploymentscalingadapters.nvidia.com",
    "dynamomodels.nvidia.com",
    "podcliquesets.grove.io",
    "rayservices.ray.io",
    "rayclusters.ray.io",
    "rayjobs.ray.io",
    "jobsets.jobset.x-k8s.io",
    "pytorchjobs.kubeflow.org",
    "trainjobs.trainer.kubeflow.org",
    "llminferenceservices.serving.kserve.io",
    "stormservices.orchestration.aibrix.ai",
    "workerpools.ate.dev",
    "sandboxes.agents.x-k8s.io",
    "sandboxtemplates.extensions.agents.x-k8s.io",
    "sandboxwarmpools.extensions.agents.x-k8s.io",
    "sandboxclaims.extensions.agents.x-k8s.io",
    "resourceclaims.resource.k8s.io",
    "resourceclaimtemplates.resource.k8s.io",
)

# Cluster-scoped types both readers list in full, when served. Cluster scope is not listed by
# discovery: on the cluster measured for this decision that would read 9.2 MB per observation
# (8.3 MB of it CustomResourceDefinitions) plus every ClusterRoleBinding and Namespace of
# every other tenant, and nothing in a namespace references most of it.
OPTIONAL_CLUSTER_RESOURCES = (
    "gatewayclasses.gateway.networking.k8s.io",
    "storageclasses.storage.k8s.io",
    "runtimeclasses.node.k8s.io",
    "deviceclasses.resource.k8s.io",
    "sandboxconfigs.ate.dev",
    "csidriverconfigs.ate.dev",
    "basemodels.ome.io",
)

# Controller workload types listed in each system namespace.
SYSTEM_WORKLOAD_RESOURCES = ("deployments.apps", "daemonsets.apps", "statefulsets.apps")


def status_success() -> dict[str, Any]:
    """meta/v1 Status for a read the API server answered successfully."""
    return {"kind": "Status", "apiVersion": "v1", "status": "Success"}


def status_failure(reason: str) -> dict[str, Any]:
    """meta/v1 Status carrying the StatusReason the API server reported (e.g. Forbidden)."""
    return {"kind": "Status", "apiVersion": "v1", "status": "Failure", "reason": reason}


def resource_read(
    verb: str,
    resource: str,
    *,
    group: str = "",
    namespace: str | None = None,
    name: str | None = None,
    status: dict[str, Any] | None,
) -> dict[str, Any]:
    """One attempted API read: authorization.k8s.io/v1 ResourceAttributes plus the meta/v1 Status.

    `status` is None when no Status came back from the API server (for example the
    connection failed), which is different from the server answering with a Failure.
    """
    attrs: dict[str, Any] = {"verb": verb, "group": group, "resource": resource}
    if namespace:
        attrs["namespace"] = namespace
    if name:
        attrs["name"] = name
    return {"resourceAttributes": attrs, "status": status}


def non_resource_read(verb: str, path: str, *, status: dict[str, Any] | None) -> dict[str, Any]:
    """One attempted non-resource read: authorization.k8s.io/v1 NonResourceAttributes plus Status."""
    return {"nonResourceAttributes": {"path": path, "verb": verb}, "status": status}


def read_succeeded(read: dict[str, Any]) -> bool:
    return isinstance(read.get("status"), dict) and read["status"].get("status") == "Success"


def read_attributes_key(read: dict[str, Any]) -> str:
    """Stable identity of a read across observations (its attributes, without the outcome)."""
    attrs = read.get("resourceAttributes") or read.get("nonResourceAttributes") or {}
    return json.dumps(attrs, sort_keys=True, separators=(",", ":"))


def _utc_now() -> datetime.datetime:
    return datetime.datetime.now(datetime.timezone.utc)


@dataclass
class RawClusterSnapshot:
    """What a K8sReader returned for one observation (reader output, not the record schema).

    Every object is the JSON the Kubernetes API served. `reads` lists each read the reader
    attempted with its outcome, so nothing about coverage has to be inferred.
    """

    # UID of the kube-system Namespace, used as the benchmark-report `run.cid`.
    cluster_id: str | None = None
    # version.Info from `GET /version`.
    server_version: dict[str, Any] | None = None
    # Cluster Nodes. None means the Node list could not be read.
    nodes: list[dict[str, Any]] | None = None
    # Objects listed in the requested namespaces, plus cluster-scoped custom resources.
    objects: list[dict[str, Any]] = field(default_factory=list)
    # Cluster-scoped class objects and controller workloads from system namespaces.
    cluster_infra: list[dict[str, Any]] = field(default_factory=list)
    # Kubernetes Event objects listed in the requested namespaces.
    events: list[dict[str, Any]] = field(default_factory=list)
    # Read log: {"resourceAttributes" | "nonResourceAttributes": {...}, "status": {...} | None}.
    reads: list[dict[str, Any]] = field(default_factory=list)
    # For each successful list read (keyed by `read_attributes_key`), the identity of every
    # object it returned. Lets the record builder tell "this object is gone" apart from
    # "the read that used to return this object failed this time".
    returned_by: dict[str, list[str]] = field(default_factory=dict)
    observed_at: datetime.datetime = field(default_factory=_utc_now)


@runtime_checkable
class K8sReader(Protocol):
    """Read-only Kubernetes snapshot interface (mockable in tests, live via kubectl)."""

    def snapshot(
        self,
        *,
        namespaces: list[str],
        label_selector: str | None = None,
    ) -> RawClusterSnapshot: ...


_SERVER_ERROR_RE = re.compile(r"Error from server \((?P<reason>[A-Za-z]+)\)")
_CLUSTER_CLASS_KINDS = frozenset({"GatewayClass", "StorageClass", "RuntimeClass", "DeviceClass"})


class KubectlReader:
    """Zero-dependency read-only reader backed by `kubectl get -o json`."""

    def __init__(
        self,
        context: str | None = None,
        timeout_sec: int = 15,
        max_workers: int = 8,
        *,
        namespaced_resources: Iterable[str] = CORE_NAMESPACED_RESOURCES,
        optional_namespaced_resources: Iterable[str] = OPTIONAL_NAMESPACED_RESOURCES,
        optional_cluster_resources: Iterable[str] = OPTIONAL_CLUSTER_RESOURCES,
        system_namespaces: Iterable[str] | None = None,
        collect_events: bool = True,
    ):
        self.context = context
        self.timeout_sec = timeout_sec
        self.max_workers = max(1, max_workers)
        self.namespaced_resources = tuple(namespaced_resources)
        self.optional_namespaced_resources = tuple(optional_namespaced_resources)
        self.optional_cluster_resources = tuple(optional_cluster_resources)
        # One source of truth: the namespaces the scrub policy treats as public platform
        # namespaces are the ones whose controller workloads are read.
        self.system_namespaces = tuple(
            sorted(ScrubPolicy.load().public_system_namespaces) if system_namespaces is None else system_namespaces
        )
        self.collect_events = collect_events

    def _base_cmd(self) -> list[str]:
        cmd = ["kubectl"]
        if self.context:
            cmd.extend(["--context", self.context])
        return cmd

    def _run(self, args: list[str]) -> tuple[int, str, str]:
        proc = subprocess.run(
            self._base_cmd() + args,
            capture_output=True,
            text=True,
            timeout=self.timeout_sec,
            check=False,
        )
        return proc.returncode, proc.stdout, proc.stderr

    def _run_safe(self, args: list[str]) -> tuple[int, str, str]:
        """Run kubectl. A local timeout is reported like any other read without a Status."""
        try:
            return self._run(args)
        except subprocess.TimeoutExpired:
            return 124, "", ""

    @staticmethod
    def _status_from_kubectl(rc: int, err: str) -> dict[str, Any] | None:
        """Translate a kubectl result into the Status the API server returned, if any.

        kubectl prints server errors as `Error from server (<StatusReason>): ...`; the reason
        is copied verbatim. Any other failure means no Status was received.
        """
        if rc == 0:
            return status_success()
        match = _SERVER_ERROR_RE.search(err or "")
        if match:
            return status_failure(match.group("reason"))
        return None

    def _discover_api_resources(self) -> tuple[set[str], dict[str, Any]]:
        rc, out, err = self._run_safe(["api-resources", "--no-headers", "-o", "wide"])
        read = non_resource_read("get", "/apis", status=self._status_from_kubectl(rc, err))
        if rc != 0:
            return set(), read
        found: set[str] = set()
        for line in out.splitlines():
            parts = line.split()
            if len(parts) >= 3:
                name = parts[0].strip()
                # APIGROUP column may be blank (v1) or versioned; extract group if present.
                for p in parts[1:4]:
                    if "/" in p:
                        group = p.split("/", 1)[0]
                        found.add(f"{name}.{group}")
                        break
                found.add(name)
        return found, read

    def _list(
        self,
        resource: str,
        *,
        namespace: str | None = None,
        label_selector: str | None = None,
    ) -> tuple[list[dict[str, Any]] | None, dict[str, Any] | None]:
        """List one resource type. Returns (items, read entry).

        items is None when the read failed. The read entry is None only when kubectl
        resolved the type as unserved from discovery, in which case no list request was sent.
        """
        args = ["get", resource, "-o", "json"]
        if namespace:
            args.extend(["-n", namespace])
        if label_selector:
            args.extend(["-l", label_selector])
        rc, out, err = self._run_safe(args)
        res_name, _, group = resource.partition(".")
        if rc == 0:
            data = json.loads(out or "{}")
            read = resource_read("list", res_name, group=group, namespace=namespace, status=status_success())
            if isinstance(data, dict) and data.get("kind", "").endswith("List"):
                return [i for i in (data.get("items") or []) if isinstance(i, dict)], read
            if isinstance(data, dict):
                return [data], read
            return [], read

        low = (err or "").lower()
        if "doesn't have a resource type" in low or "no matches for kind" in low:
            return [], None
        return None, resource_read(
            "list", res_name, group=group, namespace=namespace, status=self._status_from_kubectl(rc, err)
        )

    def snapshot(
        self,
        *,
        namespaces: list[str],
        label_selector: str | None = None,
    ) -> RawClusterSnapshot:
        snap = RawClusterSnapshot()

        def _record(items: list[dict[str, Any]] | None, read: dict[str, Any] | None) -> list[dict[str, Any]]:
            if read is not None:
                snap.reads.append(read)
                if items is not None:
                    snap.returned_by[read_attributes_key(read)] = [object_key(i) for i in items]
            return items or []

        # 1. GET /version (version.Info, stored verbatim) doubles as the connectivity check.
        rc, out, err = self._run_safe(["version", "-o", "json"])
        version_status = self._status_from_kubectl(rc, err)
        snap.reads.append(non_resource_read("get", "/version", status=version_status))
        if version_status is None:
            return snap
        if rc == 0:
            try:
                server_version = json.loads(out).get("serverVersion")
                if isinstance(server_version, dict):
                    snap.server_version = server_version
            except Exception:
                pass

        # 2-4. kube-system UID, cluster Nodes, and served API types in parallel.
        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            f_kube_sys = pool.submit(self._run_safe, ["get", "namespace", "kube-system", "-o", "json"])
            f_nodes = pool.submit(self._list, "nodes")
            f_api_res = pool.submit(self._discover_api_resources)

            rc, out, err = f_kube_sys.result()
            snap.reads.append(
                resource_read("get", "namespaces", name="kube-system", status=self._status_from_kubectl(rc, err))
            )
            if rc == 0:
                try:
                    snap.cluster_id = str((json.loads(out).get("metadata") or {}).get("uid") or "") or None
                except Exception:
                    pass

            nodes, node_read = f_nodes.result()
            _record(nodes, node_read)
            if nodes is None:
                logger.warning(
                    "Cluster Nodes were not readable; attach the opt-in read-only ClusterRole for hardware capture."
                )
            snap.nodes = nodes

            installed, discovery_read = f_api_res.result()
            snap.reads.append(discovery_read)

            def _served(resource: str) -> bool:
                return resource in installed or resource.split(".", 1)[0] in installed

            # Deterministic fetch list: cluster-scoped types, then each namespace's types.
            fetch_tasks: list[tuple[str | None, str, str | None]] = [
                (None, res, None) for res in self.optional_cluster_resources if _served(res)
            ]
            ns_resources = list(self.namespaced_resources) + [
                res for res in self.optional_namespaced_resources if _served(res)
            ]
            for ns in namespaces:
                for res in ns_resources:
                    # ConfigMaps and CRDs often don't share the Pod label selector; only filter Pods by selector.
                    sel = label_selector if res == "pods" else None
                    fetch_tasks.append((ns, res, sel))

            futures = [pool.submit(self._list, res, namespace=ns, label_selector=sel) for ns, res, sel in fetch_tasks]
            # Controller workloads (CNI, CSI, device plugins, serving operators) in system
            # namespaces. Every workload is kept; nothing is filtered by name.
            sys_futures = [
                pool.submit(self._list, sres, namespace=sns)
                for sns in self.system_namespaces
                if sns not in namespaces
                for sres in SYSTEM_WORKLOAD_RESOURCES
            ]
            event_futures = (
                [(ns, pool.submit(self._list, "events.events.k8s.io", namespace=ns)) for ns in namespaces]
                if self.collect_events
                else []
            )

            for fut in futures:
                items, read = fut.result()
                for it in _record(items, read):
                    if it.get("kind") in _CLUSTER_CLASS_KINDS:
                        snap.cluster_infra.append(it)
                    else:
                        snap.objects.append(it)

            for fut in sys_futures:
                items, read = fut.result()
                snap.cluster_infra.extend(_record(items, read))

            # Kubernetes Events are listed, never watched (the API server keeps no watch cache for them).
            for ns, fut in event_futures:
                items, read = fut.result()
                listed = _record(items, read)
                if items is None:
                    # Fall back to core/v1 events when events.k8s.io is not readable.
                    items_v1, read_v1 = self._list("events", namespace=ns)
                    listed = _record(items_v1, read_v1)
                snap.events.extend(listed)

        return snap


# ---------------------------------------------------------------------------
# Discovery-driven reader over one authenticated connection
# ---------------------------------------------------------------------------

# Never listed, whatever discovery reports:
# - core/v1 Secret. This is the one hard rule.
# - coordination.k8s.io Lease. A Lease is a heartbeat: its `spec` is rewritten every few
#   seconds and names its holder in free text. Recording it would make every observation
#   report a change, and no two reads of one stack would hash the same. Cost of leaving it
#   out: the record does not show which replica of a leader-elected controller is the leader.
NEVER_LISTED_RESOURCES = frozenset({"secrets", "leases.coordination.k8s.io"})
# Listed separately (and only when `collect_events` is set), because the same Event objects
# are served under two API groups and are selected by what they regard, not by reference.
EVENT_RESOURCES = frozenset({"events", "events.events.k8s.io"})
# Page size for list requests, the value kubectl uses (`--chunk-size`).
LIST_PAGE_SIZE = 500

_AGGREGATED_DISCOVERY_ACCEPT = (
    "application/json;g=apidiscovery.k8s.io;v=v2;as=APIGroupDiscoveryList,"
    "application/json;g=apidiscovery.k8s.io;v=v2beta1;as=APIGroupDiscoveryList,"
    "application/json"
)


@runtime_checkable
class ApiTransport(Protocol):
    """Sends GET requests to one Kubernetes API server (mockable in tests)."""

    def get(self, path: str, *, accept: str = "application/json") -> tuple[int, bytes]:
        """Return (HTTP status, body). Status 0 means no response was received."""
        ...

    def close(self) -> None: ...


class TransportUnavailableError(RuntimeError):
    """The transport could not be opened on this host (for example no unix socket support)."""


class _UnixHTTPConnection(http.client.HTTPConnection):
    def __init__(self, socket_path: str, timeout: float):
        super().__init__("localhost", timeout=timeout)
        self._socket_path = socket_path

    def connect(self) -> None:
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(self.timeout)
        sock.connect(self._socket_path)
        self.sock = sock


IN_CLUSTER_TOKEN_PATH = "/var/run/secrets/kubernetes.io/serviceaccount/token"
IN_CLUSTER_CA_PATH = "/var/run/secrets/kubernetes.io/serviceaccount/ca.crt"
_FORBIDDEN_API_PATH_RE = re.compile(r"(/secrets(?:/|\?|$)|^/api/.*/pods/.*/(?:exec|attach)(?:/|\?|$))")


def in_cluster_available(
    *,
    token_path: str = IN_CLUSTER_TOKEN_PATH,
    ca_path: str = IN_CLUSTER_CA_PATH,
) -> bool:
    """True when standard Kubernetes in-cluster ServiceAccount credentials are mounted."""
    return bool(
        os.environ.get("KUBERNETES_SERVICE_HOST")
        and os.environ.get("KUBERNETES_SERVICE_PORT")
        and os.path.isfile(token_path)
        and os.path.isfile(ca_path)
    )


class InClusterTransport:
    """Direct read-only HTTPS transport using mounted Kubernetes ServiceAccount credentials.

    Avoids shipping or spawning `kubectl` inside an in-cluster container (for example an
    inference-perf Job pod). Re-reads the projected ServiceAccount token periodically and
    on 401 responses so token rotation during long benchmark runs succeeds. Enforces the
    same GET-only, no-`/secrets` guard as `KubectlProxyTransport`.
    """

    TOKEN_REFRESH_SEC = 60.0

    def __init__(
        self,
        *,
        host: str | None = None,
        port: int | None = None,
        token_path: str = IN_CLUSTER_TOKEN_PATH,
        ca_path: str = IN_CLUSTER_CA_PATH,
        timeout_sec: float = 30.0,
        ssl_context: ssl.SSLContext | None = None,
        use_tls: bool = True,
    ):
        resolved_host = host or os.environ.get("KUBERNETES_SERVICE_HOST")
        resolved_port = port or (
            int(os.environ["KUBERNETES_SERVICE_PORT"]) if os.environ.get("KUBERNETES_SERVICE_PORT") else None
        )
        if not resolved_host or not resolved_port:
            raise TransportUnavailableError("KUBERNETES_SERVICE_HOST / KUBERNETES_SERVICE_PORT are not set")
        if not os.path.isfile(token_path):
            raise TransportUnavailableError(f"in-cluster service account token not found at {token_path}")
        if use_tls and ssl_context is None and not os.path.isfile(ca_path):
            raise TransportUnavailableError(f"in-cluster CA bundle not found at {ca_path}")

        self.host = resolved_host
        self.port = resolved_port
        self.token_path = token_path
        self.ca_path = ca_path
        self.timeout_sec = timeout_sec
        self.use_tls = use_tls
        self._ssl_context = ssl_context or (ssl.create_default_context(cafile=ca_path) if use_tls else None)
        self._token_lock = threading.Lock()
        self._token: str = ""
        self._token_loaded_at: float = 0.0
        self._local = threading.local()
        self._conns_lock = threading.Lock()
        self._conns: list[http.client.HTTPConnection] = []

    def _read_token(self, *, force: bool = False) -> str:
        now = time.monotonic()
        with self._token_lock:
            if not force and self._token and (now - self._token_loaded_at) < self.TOKEN_REFRESH_SEC:
                return self._token
            with open(self.token_path, encoding="utf-8") as fh:
                self._token = fh.read().strip()
            self._token_loaded_at = now
            return self._token

    def _open_conn(self) -> http.client.HTTPConnection:
        if self.use_tls:
            conn: http.client.HTTPConnection = http.client.HTTPSConnection(
                self.host, self.port, timeout=self.timeout_sec, context=self._ssl_context
            )
        else:
            conn = http.client.HTTPConnection(self.host, self.port, timeout=self.timeout_sec)
        with self._conns_lock:
            self._conns.append(conn)
        return conn

    def get(self, path: str, *, accept: str = "application/json") -> tuple[int, bytes]:
        if _FORBIDDEN_API_PATH_RE.search(path):
            body = json.dumps(status_failure("Forbidden")).encode("utf-8")
            return 403, body
        conn = getattr(self._local, "conn", None)
        refreshed = False
        for attempt in (0, 1):
            if conn is None:
                conn = self._open_conn()
                self._local.conn = conn
            try:
                token = self._read_token(force=refreshed)
                conn.request(
                    "GET",
                    path,
                    headers={
                        "Accept": accept,
                        "Authorization": f"Bearer {token}",
                    },
                )
                response = conn.getresponse()
                body = response.read()
                if response.status == 401 and not refreshed:
                    refreshed = True
                    continue
                return response.status, body
            except (OSError, http.client.HTTPException):
                conn.close()
                conn = None
                self._local.conn = None
                if attempt == 1:
                    return 0, b""
        return 0, b""

    def close(self) -> None:
        with self._conns_lock:
            conns, self._conns = self._conns, []
        for conn in conns:
            try:
                conn.close()
            except Exception:
                pass


class KubectlProxyTransport:
    """GET requests through one `kubectl proxy` listening on a private unix socket.

    kubectl handles credentials (including exec plugins) and keeps connections open, so
    reading every resource type in a namespace costs one process and about a second,
    instead of one kubectl process per type.

    The proxy is started with every method except GET and HEAD rejected, and with every path
    that contains `/secrets` rejected. The socket lives in a directory only the current user
    can enter. This transport therefore cannot change the cluster or read a Secret, even if
    a caller asks it to.
    """

    START_TIMEOUT_SEC = 15.0

    def __init__(self, context: str | None = None, timeout_sec: float = 30.0):
        if not hasattr(socket, "AF_UNIX"):
            raise TransportUnavailableError("unix sockets are not available on this platform")
        self.timeout_sec = timeout_sec
        self._dir = tempfile.mkdtemp(prefix="stack-record-")
        os.chmod(self._dir, 0o700)
        self._socket_path = os.path.join(self._dir, "apiserver.sock")
        cmd = ["kubectl"]
        if context:
            cmd.extend(["--context", context])
        cmd.extend(
            [
                "proxy",
                f"--unix-socket={self._socket_path}",
                "--reject-methods=^(POST|PUT|PATCH|DELETE|CONNECT|OPTIONS|TRACE)$",
                "--reject-paths=^/api/.*/pods/.*/exec,^/api/.*/pods/.*/attach,/secrets",
            ]
        )
        try:
            self._proc: subprocess.Popen[bytes] | None = subprocess.Popen(
                cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE
            )
        except OSError as exc:
            shutil.rmtree(self._dir, ignore_errors=True)
            raise TransportUnavailableError(f"kubectl could not be started: {exc}") from exc
        deadline = time.monotonic() + self.START_TIMEOUT_SEC
        while not os.path.exists(self._socket_path):
            if self._proc.poll() is not None or time.monotonic() > deadline:
                detail = ""
                if self._proc.poll() is not None and self._proc.stderr is not None:
                    detail = self._proc.stderr.read().decode("utf-8", "replace").strip()
                self.close()
                raise TransportUnavailableError(f"kubectl proxy did not start: {detail or 'timed out'}")
            time.sleep(0.02)
        self._local = threading.local()

    def get(self, path: str, *, accept: str = "application/json") -> tuple[int, bytes]:
        conn = getattr(self._local, "conn", None)
        for attempt in (0, 1):
            if conn is None:
                conn = _UnixHTTPConnection(self._socket_path, self.timeout_sec)
                self._local.conn = conn
            try:
                conn.request("GET", path, headers={"Accept": accept, "Host": "localhost"})
                response = conn.getresponse()
                return response.status, response.read()
            except (OSError, http.client.HTTPException):
                conn.close()
                conn = None
                self._local.conn = None
                if attempt == 1:
                    return 0, b""
        return 0, b""

    def close(self) -> None:
        proc, self._proc = self._proc, None
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
        shutil.rmtree(self._dir, ignore_errors=True)


@dataclass(frozen=True)
class ApiResourceType:
    """One served resource type, as API discovery describes it."""

    resource: str  # plural name, for example "deployments"
    group: str  # "" for the core group
    version: str
    kind: str
    namespaced: bool
    verbs: tuple[str, ...]

    @property
    def name(self) -> str:
        """`<resource>.<group>`, the form `kubectl api-resources -o name` prints."""
        return f"{self.resource}.{self.group}" if self.group else self.resource

    @property
    def api_version(self) -> str:
        return f"{self.group}/{self.version}" if self.group else self.version

    def path(self, namespace: str | None = None) -> str:
        prefix = f"/apis/{self.group}/{self.version}" if self.group else f"/api/{self.version}"
        if namespace:
            return f"{prefix}/namespaces/{urllib.parse.quote(namespace, safe='')}/{self.resource}"
        return f"{prefix}/{self.resource}"


def _status_from_response(status: int, body: bytes) -> dict[str, Any] | None:
    """The meta/v1 Status the API server returned, verbatim. None when it returned none."""
    if status == 200:
        return status_success()
    try:
        doc = json.loads(body or b"null")
    except ValueError:
        return None
    if isinstance(doc, dict) and doc.get("kind") == "Status":
        return doc
    return None


class ApiServerReader:
    """Read-only reader that lists every resource type the API server serves.

    What is read:
    - `GET /version`, and API discovery (`/api` and `/apis`).
    - In each requested namespace: every namespaced type whose discovery entry has the `list`
      verb. Never Secrets, never Leases (`NEVER_LISTED_RESOURCES`). Events are listed separately.
    - Cluster scope: Nodes, and the class types in `cluster_resources`.
    - In each public system namespace: Deployments, DaemonSets, and StatefulSets.

    Every request and its outcome goes into the read log, so a consumer can see exactly
    which types were asked for and which the caller was not allowed to read.
    """

    def __init__(
        self,
        context: str | None = None,
        *,
        transport_factory: Callable[[], ApiTransport] | None = None,
        max_workers: int = 8,
        timeout_sec: float = 30.0,
        cluster_resources: Iterable[str] = OPTIONAL_CLUSTER_RESOURCES,
        system_namespaces: Iterable[str] | None = None,
        collect_events: bool = True,
        fallback: K8sReader | None = None,
    ):
        self.context = context
        self.max_workers = max(1, max_workers)
        self.timeout_sec = timeout_sec
        self.cluster_resources = tuple(cluster_resources)
        self.system_namespaces = tuple(
            sorted(ScrubPolicy.load().public_system_namespaces) if system_namespaces is None else system_namespaces
        )
        self.collect_events = collect_events
        if transport_factory is not None:
            self._transport_factory = transport_factory
        elif context is None and in_cluster_available():
            self._transport_factory = lambda: InClusterTransport(timeout_sec=timeout_sec)
        else:
            self._transport_factory = lambda: KubectlProxyTransport(context=context, timeout_sec=timeout_sec)
        # Used only when the transport cannot be opened at all on this host.
        self._fallback = fallback if fallback is not None else (None if transport_factory else KubectlReader(context))

    # -- discovery -------------------------------------------------------------------------
    def _discover(self, transport: ApiTransport, reads: list[dict[str, Any]]) -> dict[str, ApiResourceType]:
        """Every served resource type, keyed by `<resource>.<group>`.

        Uses aggregated discovery (two requests). Falls back to one request per group
        version on API servers that do not serve it.
        """
        table: dict[str, ApiResourceType] = {}

        def _add(
            group: str, version: str, res: dict[str, Any], name_key: str, kind_of: Callable[[dict[str, Any]], str]
        ) -> None:
            resource = str(res.get(name_key) or "")
            if not resource or "/" in resource:
                return
            entry = ApiResourceType(
                resource=resource,
                group=group,
                version=version,
                kind=kind_of(res),
                namespaced=(res.get("scope") == "Namespaced") if "scope" in res else bool(res.get("namespaced")),
                verbs=tuple(str(v) for v in (res.get("verbs") or [])),
            )
            # Versions arrive preferred first. A type served only by a later version is kept.
            table.setdefault(entry.name, entry)

        for root in ("/api", "/apis"):
            status, body = transport.get(root, accept=_AGGREGATED_DISCOVERY_ACCEPT)
            reads.append(non_resource_read("get", root, status=_status_from_response(status, body)))
            if status != 200:
                continue
            try:
                doc = json.loads(body)
            except ValueError:
                continue
            if doc.get("kind") == "APIGroupDiscoveryList":
                for group in doc.get("items") or []:
                    gname = str((group.get("metadata") or {}).get("name") or "")
                    for ver in group.get("versions") or []:
                        for res in ver.get("resources") or []:
                            _add(
                                gname,
                                str(ver.get("version") or ""),
                                res,
                                "resource",
                                lambda r: str((r.get("responseKind") or {}).get("kind") or ""),
                            )
                continue
            # Unaggregated discovery: `/api` lists versions, `/apis` lists groups.
            group_versions: list[tuple[str, str]] = []
            if doc.get("kind") == "APIVersions":
                group_versions = [("", str(v)) for v in doc.get("versions") or []]
            elif doc.get("kind") == "APIGroupList":
                for group in doc.get("groups") or []:
                    preferred = str((group.get("preferredVersion") or {}).get("version") or "")
                    versions = [str(v.get("version") or "") for v in group.get("versions") or []]
                    ordered = ([preferred] if preferred else []) + [v for v in versions if v != preferred]
                    group_versions.extend((str(group.get("name") or ""), v) for v in ordered if v)
            for gname, version in group_versions:
                gv_path = f"/apis/{gname}/{version}" if gname else f"/api/{version}"
                gv_status, gv_body = transport.get(gv_path)
                reads.append(non_resource_read("get", gv_path, status=_status_from_response(gv_status, gv_body)))
                if gv_status != 200:
                    continue
                try:
                    gv_doc = json.loads(gv_body)
                except ValueError:
                    continue
                for res in gv_doc.get("resources") or []:
                    _add(gname, version, res, "name", lambda r: str(r.get("kind") or ""))
        return table

    # -- requests --------------------------------------------------------------------------
    def _list(
        self,
        transport: ApiTransport,
        rtype: ApiResourceType,
        *,
        namespace: str | None = None,
        label_selector: str | None = None,
    ) -> tuple[list[dict[str, Any]] | None, dict[str, Any]]:
        """List one type (following `continue` tokens). Returns (items, read entry); items is
        None when the read failed."""
        items: list[dict[str, Any]] = []
        params = {"limit": str(LIST_PAGE_SIZE)}
        if label_selector:
            params["labelSelector"] = label_selector
        while True:
            status, body = transport.get(f"{rtype.path(namespace)}?{urllib.parse.urlencode(params)}")
            if status != 200:
                return None, resource_read(
                    "list",
                    rtype.resource,
                    group=rtype.group,
                    namespace=namespace,
                    status=_status_from_response(status, body),
                )
            try:
                doc = json.loads(body)
            except ValueError:
                return None, resource_read("list", rtype.resource, group=rtype.group, namespace=namespace, status=None)
            for item in doc.get("items") or []:
                if isinstance(item, dict):
                    # Items of a list response omit their type. A watch event carries it.
                    item.setdefault("apiVersion", rtype.api_version)
                    item.setdefault("kind", rtype.kind)
                    items.append(item)
            token = (doc.get("metadata") or {}).get("continue")
            if not token:
                break
            params["continue"] = str(token)
        return items, resource_read("list", rtype.resource, group=rtype.group, namespace=namespace, status=status_success())

    def snapshot(
        self,
        *,
        namespaces: list[str],
        label_selector: str | None = None,
    ) -> RawClusterSnapshot:
        try:
            transport = self._transport_factory()
        except TransportUnavailableError as exc:
            if self._fallback is None:
                raise
            logger.warning("%s; falling back to one kubectl process per resource type from fixed lists", exc)
            return self._fallback.snapshot(namespaces=namespaces, label_selector=label_selector)
        try:
            return self._snapshot(transport, namespaces=namespaces, label_selector=label_selector)
        finally:
            transport.close()

    def _snapshot(
        self,
        transport: ApiTransport,
        *,
        namespaces: list[str],
        label_selector: str | None,
    ) -> RawClusterSnapshot:
        snap = RawClusterSnapshot()

        def _record(items: list[dict[str, Any]] | None, read: dict[str, Any]) -> list[dict[str, Any]]:
            snap.reads.append(read)
            if items is not None:
                snap.returned_by[read_attributes_key(read)] = [object_key(i) for i in items]
            return items or []

        # 1. GET /version (version.Info, stored verbatim) doubles as the connectivity check.
        status, body = transport.get("/version")
        version_status = _status_from_response(status, body)
        snap.reads.append(non_resource_read("get", "/version", status=version_status))
        if status == 0:
            return snap
        if status == 200:
            try:
                info = json.loads(body)
                if isinstance(info, dict):
                    snap.server_version = info
            except ValueError:
                pass

        # 2. Which types does this API server serve?
        table = self._discover(transport, snap.reads)

        # 3. Everything else in parallel, recorded in a fixed order.
        namespaced_types = [
            t
            for t in sorted(table.values(), key=lambda t: t.name)
            if t.namespaced and "list" in t.verbs and t.name not in NEVER_LISTED_RESOURCES and t.name not in EVENT_RESOURCES
        ]
        cluster_types = [table[name] for name in self.cluster_resources if name in table]
        system_types = [table[name] for name in SYSTEM_WORKLOAD_RESOURCES if name in table]
        node_type = table.get("nodes")
        event_type = table.get("events.events.k8s.io")
        core_event_type = table.get("events")

        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            f_kube_system = pool.submit(transport.get, "/api/v1/namespaces/kube-system")
            f_nodes = pool.submit(self._list, transport, node_type) if node_type is not None else None
            cluster_futures = [pool.submit(self._list, transport, t) for t in cluster_types]
            ns_futures = [
                pool.submit(
                    self._list,
                    transport,
                    t,
                    namespace=ns,
                    # Only Pods are filtered by the selector: ConfigMaps and custom resources rarely share Pod labels.
                    label_selector=label_selector if t.name == "pods" else None,
                )
                for ns in namespaces
                for t in namespaced_types
            ]
            # Controller workloads (CNI, CSI, device plugins, serving operators) in system
            # namespaces. Every workload is kept; nothing is filtered by name.
            sys_futures = [
                pool.submit(self._list, transport, t, namespace=sns)
                for sns in self.system_namespaces
                if sns not in namespaces
                for t in system_types
            ]
            event_futures = (
                [(ns, pool.submit(self._list, transport, event_type, namespace=ns)) for ns in namespaces]
                if self.collect_events and event_type is not None
                else []
            )

            ks_status, ks_body = f_kube_system.result()
            snap.reads.append(
                resource_read("get", "namespaces", name="kube-system", status=_status_from_response(ks_status, ks_body))
            )
            if ks_status == 200:
                try:
                    snap.cluster_id = str((json.loads(ks_body).get("metadata") or {}).get("uid") or "") or None
                except ValueError:
                    pass

            if f_nodes is not None:
                nodes, node_read = f_nodes.result()
                _record(nodes, node_read)
                if nodes is None:
                    logger.warning(
                        "Cluster Nodes were not readable; attach the opt-in read-only ClusterRole for hardware capture."
                    )
                snap.nodes = nodes

            for fut in cluster_futures:
                items, read = fut.result()
                for it in _record(items, read):
                    if it.get("kind") in _CLUSTER_CLASS_KINDS:
                        snap.cluster_infra.append(it)
                    else:
                        snap.objects.append(it)

            for fut in ns_futures:
                items, read = fut.result()
                snap.objects.extend(_record(items, read))

            for fut in sys_futures:
                items, read = fut.result()
                snap.cluster_infra.extend(_record(items, read))

            # Kubernetes Events are listed, never watched (the API server keeps no watch cache for them).
            for ns, fut in event_futures:
                items, read = fut.result()
                listed = _record(items, read)
                if items is None and core_event_type is not None:
                    # Fall back to core/v1 events when events.k8s.io is not readable.
                    items_v1, read_v1 = self._list(transport, core_event_type, namespace=ns)
                    listed = _record(items_v1, read_v1)
                snap.events.extend(listed)

        return snap


def default_reader(context: str | None = None) -> K8sReader:
    """The reader `capture` and `capture_once` use when the caller passes none."""
    return ApiServerReader(context=context)
