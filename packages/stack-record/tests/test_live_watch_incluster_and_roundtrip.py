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

"""Tests for live watch edges, CaptureSession on_snapshot staleness, in-cluster HTTPS
transport/watch, and StackRecord serialization/deserialization + forward compatibility.
"""

from __future__ import annotations

import copy
import http.server
import json
import threading
from typing import Any

import pytest
from pydantic import ValidationError

from stack_record import (
    ApiServerReader,
    InClusterPodWatchStream,
    InClusterTransport,
    PodWatchController,
    RawClusterSnapshot,
    SnapshotUpdate,
    StackRecord,
    WatchFrame,
    build_k8s_stack_record,
    capture,
    evaluate_publication,
    in_cluster_available,
    is_pod_stale,
    object_reference,
)
from stack_record.watch import WatchForbiddenError
from tests.k8s_fixtures import SequenceReader, h100_node, llmd_pd_objects

SERVER_VERSION = {"major": "1", "minor": "32", "gitVersion": "v1.32.2-gke.1297000", "platform": "linux/amd64"}
TARGET = "InferencePool/llm-d-prod/qwen3-pool"


class _NullStream:
    def iter_frames(self, *, namespace: str, resource_version: str | None = None):
        return iter([])

    def close(self) -> None:
        pass


def test_pod_watch_controller_fires_on_pod_ip_and_deletion_timestamp():
    """Assigning a podIP and setting metadata.deletionTimestamp both trigger checkpoints,
    while unrelated status chatter does not.
    """
    pod = {
        "apiVersion": "v1",
        "kind": "Pod",
        "metadata": {"name": "vllm-0", "namespace": "serving", "uid": "uid-p0", "resourceVersion": "10"},
        "spec": {"nodeName": "node-a"},
        "status": {"phase": "Pending"},
    }
    reasons: list[str] = []
    ctrl = PodWatchController(
        stream=_NullStream(),
        namespace="serving",
        initial_pods=[pod],
        on_dirty=lambda reason: (reasons.append(reason), "11")[1],
    )

    # 1. CNI assigns podIP before Ready=True -> triggers pod_ip_changed.
    pod_with_ip = copy.deepcopy(pod)
    pod_with_ip["status"]["podIP"] = "10.0.1.5"
    ctrl.process_frame(WatchFrame("MODIFIED", pod_with_ip, resource_version="11"), synchronous=True)
    assert reasons == ["pod_ip_changed"]

    # 2. Unrelated annotation/status update -> no trigger.
    pod_noise = copy.deepcopy(pod_with_ip)
    pod_noise["metadata"]["annotations"] = {"noise": "1"}
    ctrl.process_frame(WatchFrame("MODIFIED", pod_noise, resource_version="12"), synchronous=True)
    assert reasons == ["pod_ip_changed"]

    # 3. Graceful termination begins (deletionTimestamp set) -> triggers pod_terminating.
    pod_term = copy.deepcopy(pod_with_ip)
    pod_term["metadata"]["deletionTimestamp"] = "2026-12-07T10:30:00Z"
    ctrl.process_frame(WatchFrame("MODIFIED", pod_term, resource_version="13"), synchronous=True)
    assert reasons == ["pod_ip_changed", "pod_terminating"]


def test_capture_on_snapshot_tracks_active_autoscaled_and_stale_pods():
    """Live on_snapshot consumer sees newly autoscaled pods become active and sees
    terminating, detached, and deleted pods transition into stale_objects.
    """
    t0_objs = llmd_pd_objects()
    t1_objs = copy.deepcopy(t0_objs)
    # Autoscaler adds a second decode pod; original decode pod enters termination.
    decode0 = next(o for o in t1_objs if o["metadata"]["name"] == "qwen3-decode-0")
    decode1 = copy.deepcopy(decode0)
    decode1["metadata"]["name"] = "qwen3-decode-1"
    decode1["metadata"]["uid"] = "uid-decode-1"
    decode1["status"]["podIP"] = "10.0.1.99"
    t1_objs.append(decode1)
    decode0["metadata"]["deletionTimestamp"] = "2026-12-07T10:35:00Z"

    # At t2, decode0 is deleted completely.
    t2_objs = [o for o in copy.deepcopy(t1_objs) if o["metadata"]["name"] != "qwen3-decode-0"]

    snaps = [
        RawClusterSnapshot(cluster_id="cid-auto", server_version=SERVER_VERSION, nodes=[h100_node()], objects=objs)
        for objs in (t0_objs, t1_objs, t2_objs)
    ]

    updates: list[SnapshotUpdate] = []
    with capture(
        namespaces=["llm-d-prod"],
        target_ref=TARGET,
        reader=SequenceReader(snaps),
        on_snapshot=updates.append,
        scrub=True,
    ) as session:
        session.checkpoint()

    assert len(updates) == 3

    def _pod_names(mapping: dict[str, dict[str, Any]]) -> set[str]:
        return {o["metadata"]["name"] for o in mapping.values() if o.get("kind") == "Pod"}

    # t0: decode-0 active, nothing stale.
    assert "qwen3-decode-0" in _pod_names(updates[0].active_objects)
    assert _pod_names(updates[0].stale_objects) == set()

    # t1: decode-1 added to active; decode-0 moved to stale due to deletionTimestamp.
    assert "qwen3-decode-1" in _pod_names(updates[1].active_objects)
    assert "qwen3-decode-0" not in _pod_names(updates[1].active_objects)
    assert "qwen3-decode-0" in _pod_names(updates[1].stale_objects)
    assert is_pod_stale(decode0, in_active_graph=True) is True
    assert is_pod_stale(decode1, in_active_graph=True) is False
    assert is_pod_stale(decode1, in_active_graph=False) is True

    # t2: decode-1 stays active, decode-0 is gone.
    assert "qwen3-decode-1" in _pod_names(updates[2].active_objects)


def test_in_cluster_transport_and_watch_stream_against_local_server(tmp_path, monkeypatch):
    """InClusterTransport authenticates with Bearer tokens, rotates on 401, blocks /secrets
    locally, and InClusterPodWatchStream streams WatchEvents and raises WatchForbiddenError on 403.
    """
    token_file = tmp_path / "token"
    ca_file = tmp_path / "ca.crt"
    token_file.write_text("token-v1\n", encoding="utf-8")
    ca_file.write_text("dummy-ca", encoding="utf-8")

    seen_paths: list[str] = []
    watch_frames = [
        {
            "type": "ADDED",
            "object": {
                "apiVersion": "v1",
                "kind": "Pod",
                "metadata": {"name": "p1", "namespace": "serving", "uid": "u1", "resourceVersion": "50"},
            },
        },
        {
            "type": "BOOKMARK",
            "object": {"apiVersion": "v1", "kind": "Pod", "metadata": {"resourceVersion": "51"}},
        },
    ]

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            pass

        def do_GET(self) -> None:
            seen_paths.append(self.path)
            auth = self.headers.get("Authorization", "")
            if self.path == "/version":
                if auth == "Bearer token-v1":
                    # Simulate token rotation: write new token and return 401 once.
                    token_file.write_text("token-v2\n", encoding="utf-8")
                    self.send_response(401)
                    self.end_headers()
                    self.wfile.write(b'{"kind":"Status","status":"Failure","reason":"Unauthorized","code":401}')
                    return
                if auth == "Bearer token-v2":
                    self.send_response(200)
                    self.end_headers()
                    self.wfile.write(json.dumps(SERVER_VERSION).encode("utf-8"))
                    return
            if self.path.startswith("/api/v1/namespaces/serving/pods?watch=true"):
                self.send_response(200)
                self.end_headers()
                for frame in watch_frames:
                    self.wfile.write((json.dumps(frame) + "\n").encode("utf-8"))
                return
            if self.path.startswith("/api/v1/namespaces/forbidden-ns/pods?watch=true"):
                self.send_response(403)
                self.end_headers()
                self.wfile.write(b'{"kind":"Status","status":"Failure","reason":"Forbidden","code":403}')
                return
            self.send_response(404)
            self.end_headers()

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    host, port = server.server_address
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        monkeypatch.setenv("KUBERNETES_SERVICE_HOST", host)
        monkeypatch.setenv("KUBERNETES_SERVICE_PORT", str(port))
        assert in_cluster_available(token_path=str(token_file), ca_path=str(ca_file)) is True

        transport = InClusterTransport(
            host=host,
            port=port,
            token_path=str(token_file),
            ca_path=str(ca_file),
            use_tls=False,
        )
        try:
            # 1. Token rotation on 401 succeeds transparently.
            status, body = transport.get("/version")
            assert status == 200
            assert json.loads(body) == SERVER_VERSION

            # 2. Local /secrets and /exec guard blocks before hitting the server.
            s_code, _ = transport.get("/api/v1/namespaces/serving/secrets")
            e_code, _ = transport.get("/api/v1/namespaces/serving/pods/p1/exec")
            assert s_code == 403 and e_code == 403
            assert not any("secrets" in p or "/exec" in p for p in seen_paths)
        finally:
            transport.close()

        # 3. InClusterPodWatchStream streams WatchFrames and surfaces 403 as WatchForbiddenError.
        stream = InClusterPodWatchStream(
            host=host,
            port=port,
            token_path=str(token_file),
            ca_path=str(ca_file),
            use_tls=False,
        )
        frames = list(stream.iter_frames(namespace="serving", resource_version="49"))
        assert [(f.event_type, f.resource_version) for f in frames] == [("ADDED", "50"), ("BOOKMARK", "51")]
        assert any("resourceVersion=49" in p for p in seen_paths)

        with pytest.raises(WatchForbiddenError):
            list(stream.iter_frames(namespace="forbidden-ns"))

        # 4. ApiServerReader accepts InClusterTransport via transport_factory.
        reader = ApiServerReader(
            transport_factory=lambda: InClusterTransport(
                host=host, port=port, token_path=str(token_file), ca_path=str(ca_file), use_tls=False
            )
        )
        snap = reader.snapshot(namespaces=["serving"])
        assert snap.server_version == SERVER_VERSION
    finally:
        server.shutdown()
        server.server_close()


def test_stack_record_roundtrip_and_forward_compatible_deserialization():
    """StackRecord round-trips cleanly through JSON and supports forward-compatible
    deserialization (`allow_unknown=True`) for downstream readers like Prism.
    """
    t0 = RawClusterSnapshot(
        cluster_id="cid-roundtrip",
        server_version=SERVER_VERSION,
        nodes=[h100_node()],
        objects=llmd_pd_objects(),
    )
    t1_objs = copy.deepcopy(llmd_pd_objects())
    decode = next(o for o in t1_objs if o["metadata"]["name"] == "qwen3-decode-0")
    t1 = RawClusterSnapshot(
        cluster_id="cid-roundtrip",
        server_version=SERVER_VERSION,
        nodes=[h100_node()],
        objects=t1_objs,
    )
    rec = build_k8s_stack_record(
        [t0, t1],
        target_ref=TARGET,
        out_of_band=[
            {
                "target": object_reference(decode),
                "request": {"method": "GET", "path": "/version"},
                "response": {"version": "0.15.0"},
            }
        ],
        scrub=True,
    )

    # 1. Exact JSON round-trip.
    raw_json = rec.to_json(indent=2)
    reloaded = StackRecord.from_json(raw_json)
    assert reloaded.to_dict() == rec.to_dict()
    assert reloaded.stack_hash == rec.stack_hash
    assert reloaded.validate() == []
    assert evaluate_publication(reloaded) == []
    assert len(reloaded.objects_at(-1)) == len(rec.objects_at(-1))
    assert reloaded.kubernetes is not None
    assert reloaded.kubernetes.observations[0].time.tzinfo is not None

    # 2. Forward-compatible reader mode (Prism reading a newer 0.4 record with additive fields).
    future_dict = rec.to_dict()
    future_dict["version"] = "0.4"
    future_dict["ray"] = {"cluster": "future-platform-section"}
    future_dict["kubernetes"]["observations"][0]["future_obs_field"] = "hello"
    future_dict["out_of_band"][0]["status"] = {"code": 200}
    # Native Kubernetes object fields inside events[].object MUST be preserved untouched.
    future_dict["kubernetes"]["observations"][0]["events"][0]["object"]["futureNativeField"] = {"nested": 42}

    # Strict mode still rejects unknown wrapper fields.
    with pytest.raises(ValidationError):
        StackRecord.from_dict(future_dict, allow_unknown=False)

    # Forward-compatible mode accepts the 0.4 record, drops unknown wrapper keys, and keeps native fields.
    compat = StackRecord.from_json(json.dumps(future_dict), allow_unknown=True)
    assert compat.version == "0.4"
    assert compat.stack_hash == rec.stack_hash
    assert compat.kubernetes is not None
    assert compat.kubernetes.observations[0].events[0]["object"]["futureNativeField"] == {"nested": 42}

    # 3. Incompatible major version is rejected even with allow_unknown=True.
    major_bump = {**future_dict, "version": "2.0"}
    with pytest.raises(ValueError, match="Incompatible StackRecord major version"):
        StackRecord.from_dict(major_bump, allow_unknown=True)
