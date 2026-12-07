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

"""Tests for the Docker Engine API collector, scrubbing, canonicalization, and live smoke test."""

from __future__ import annotations

import copy
import datetime
import json
import shutil
import subprocess
from typing import Any, Sequence
from unittest.mock import patch

import pytest

from stack_record import PolicyScrubber, TargetUnresolvedError, evaluate_publication
from stack_record.contract import DockerRead
from stack_record.docker import (
    DockerCliReader,
    DockerReader,
    RawDockerSnapshot,
    build_docker_stack_record,
    capture_docker,
    capture_docker_once,
    docker_container_reference,
)

VLLM_DIGEST = "sha256:" + "a" * 64
ROUTER_DIGEST = "sha256:" + "b" * 64
ALT_VLLM_DIGEST = "sha256:" + "c" * 64


def _docker_version_fixture() -> dict[str, Any]:
    return {
        "Client": {
            "Platform": {"Name": "Docker Engine - Community"},
            "Version": "27.4.1",
            "ApiVersion": "1.47",
            "GoVersion": "go1.22.10",
            "Os": "linux",
            "Arch": "amd64",
            "Context": "gpu-bench-ctx",
        },
        "Server": {
            "Platform": {"Name": "Docker Engine - Community"},
            "Version": "27.4.1",
            "ApiVersion": "1.47",
            "MinAPIVersion": "1.24",
            "Os": "linux",
            "Arch": "amd64",
            "Components": [
                {"Name": "Engine", "Version": "27.4.1"},
                {"Name": "containerd", "Version": "1.7.24"},
                {"Name": "runc", "Version": "1.2.2"},
            ],
        },
    }


def _docker_info_fixture(*, system_time: str = "2026-12-07T09:00:00Z") -> dict[str, Any]:
    return {
        "ID": "host-uuid-1111-2222-3333-444444444444",
        "Name": "gpu-host-01.corp.internal",
        "ServerVersion": "27.4.1",
        "KernelVersion": "6.8.0-49-generic",
        "OperatingSystem": "Ubuntu 24.04.1 LTS",
        "OSVersion": "24.04",
        "OSType": "linux",
        "Architecture": "x86_64",
        "NCPU": 128,
        "MemTotal": 1081800000000,
        "Driver": "overlay2",
        "CgroupDriver": "systemd",
        "CgroupVersion": "2",
        "DockerRootDir": "/home/user/docker-root",
        "HTTPProxy": "http://user:superpass@proxy.corp.internal:8080",
        "HTTPSProxy": "https://proxy.corp.internal:8443",
        "HttpProxy": "http://proxy.corp.internal:8080",
        "HttpsProxy": "https://proxy.corp.internal:8443",
        "NoProxy": "localhost,127.0.0.1,.corp.internal",
        "ClusterStore": "consul://10.128.0.50:8500",
        "ClusterAdvertise": "10.128.0.14:2376",
        "DefaultRuntime": "nvidia",
        "Runtimes": {
            "nvidia": {"path": "nvidia-container-runtime"},
            "runc": {"path": "runc"},
        },
        "Swarm": {
            "NodeID": "swarm-node-abc123",
            "NodeAddr": "10.128.0.14",
            "LocalNodeState": "inactive",
            "ControlAvailable": False,
            "RemoteManagers": [{"NodeID": "mgr-1", "Addr": "10.128.0.10:2377"}],
        },
        "RegistryConfig": {
            "InsecureRegistryCIDRs": ["127.0.0.0/8", "10.128.0.0/16"],
            "IndexConfigs": {
                "docker.io": {"Name": "docker.io", "Official": True, "Secure": True, "Mirrors": []},
                "registry.corp.internal:5000": {
                    "Name": "registry.corp.internal:5000",
                    "Official": False,
                    "Secure": False,
                    "Mirrors": ["https://mirror.corp.internal/v2/"],
                },
            },
            "Mirrors": ["https://mirror.corp.internal/v2/"],
        },
        "Labels": ["rack=us-east-rack-42", "owner_api_key=secret-daemon-key"],
        "SystemTime": system_time,
    }


def _vllm_container_fixture(
    *,
    cid: str = "111122223333444455556666777788889999aaaabbbbccccddddeeeeffff0001",
    name: str = "/vllm-decode-0",
    created: str = "2026-12-07T08:50:00Z",
    ip: str = "172.18.0.2",
    mac: str = "02:42:ac:12:00:02",
    tp_size: str = "4",
    image_digest: str = VLLM_DIGEST,
    hf_token: str = "hf_abcdefghijklmnopqrstuvwxyz123456",
    api_key: str = "sk-live-secret-key-9876543210",
    extra_org_label: dict[str, str] | None = None,
) -> dict[str, Any]:
    labels: dict[str, str] = {
        "org.opencontainers.image.version": "0.8.2",
        "llm-d.ai/role": "decode",
        "com.docker.compose.project.working_dir": "/home/user/secret-bench-workspace",
        "com.corp.internal/owner": "alice@corp.example.com",
        "com.corp.internal/api_key": "raw-label-secret",
    }
    if extra_org_label:
        labels.update(extra_org_label)
    return {
        "Id": cid,
        "Name": name,
        "Created": created,
        "Path": "python3",
        "Args": [
            "-m",
            "vllm.entrypoints.openai.api_server",
            "--model",
            "Qwen/Qwen3-32B",
            "--tensor-parallel-size",
            tp_size,
            "--kv-cache-dtype",
            "fp8",
            "--max-model-len",
            "32768",
            "--api-key",
            api_key,
            "--download-dir",
            "/home/user/hf-cache",
        ],
        "Image": image_digest,
        "ResolvConfPath": f"/home/user/docker-root/containers/{cid}/resolv.conf",
        "HostnamePath": f"/home/user/docker-root/containers/{cid}/hostname",
        "HostsPath": f"/home/user/docker-root/containers/{cid}/hosts",
        "LogPath": f"/home/user/docker-root/containers/{cid}/{cid}-json.log",
        "RestartCount": 0,
        "State": {
            "Status": "running",
            "Running": True,
            "OOMKilled": False,
            "Pid": 42100,
            "ExitCode": 0,
            "StartedAt": created,
            "FinishedAt": "0001-01-01T00:00:00Z",
        },
        "GraphDriver": {
            "Name": "overlay2",
            "Data": {
                "LowerDir": "/home/user/docker-root/overlay2/layer1/diff",
                "MergedDir": "/home/user/docker-root/overlay2/layer1/merged",
            },
        },
        "Config": {
            "Hostname": cid[:12],
            "Domainname": "corp.internal",
            "Image": "vllm/vllm-openai:v0.8.2",
            "Entrypoint": ["python3"],
            "Cmd": [
                "-m",
                "vllm.entrypoints.openai.api_server",
                "--model",
                "Qwen/Qwen3-32B",
                "--tensor-parallel-size",
                tp_size,
                "--kv-cache-dtype",
                "fp8",
                "--max-model-len",
                "32768",
                "--api-key=" + api_key,
            ],
            "Env": [
                "VLLM_USE_V1=1",
                "VLLM_ATTENTION_BACKEND=FLASHINFER",
                "NCCL_DEBUG=INFO",
                "NCCL_IB_DISABLE=0",
                f"HF_TOKEN={hf_token}",
                f"VLLM_API_KEY={api_key}",
                "CUSTOM_INTERNAL_TAG=team-alpha-run-42",
                "USER_EMAIL=alice@corp.example.com",
            ],
            "Labels": labels,
        },
        "HostConfig": {
            "Binds": ["/home/user/models:/models:ro"],
            "Mounts": [
                {
                    "Type": "bind",
                    "Source": "/home/user/models",
                    "Target": "/models",
                    "ReadOnly": True,
                }
            ],
            "NetworkMode": "vllm-serving-net",
            "IpcMode": "host",
            "ShmSize": 17179869184,
            "Runtime": "nvidia",
            "Ulimits": [
                {"Name": "memlock", "Hard": -1, "Soft": -1},
                {"Name": "stack", "Hard": 67108864, "Soft": 67108864},
            ],
            "DeviceRequests": [
                {
                    "Driver": "nvidia",
                    "Count": 4,
                    "DeviceIDs": None,
                    "Capabilities": [["gpu"]],
                    "Options": {},
                }
            ],
            "PortBindings": {"8000/tcp": [{"HostIp": "10.128.0.14", "HostPort": "8000"}]},
        },
        "Mounts": [
            {
                "Type": "bind",
                "Source": "/home/user/models",
                "Destination": "/models",
                "Mode": "ro",
                "RW": False,
                "Propagation": "rprivate",
            }
        ],
        "NetworkSettings": {
            "SandboxID": "sandbox-" + cid[:12],
            "SandboxKey": "/var/run/docker/netns/" + cid[:12],
            "Ports": {"8000/tcp": [{"HostIp": "10.128.0.14", "HostPort": "8000"}]},
            "Networks": {
                "vllm-serving-net": {
                    "NetworkID": "net-id-111122223333",
                    "EndpointID": "ep-vllm-" + cid[:8],
                    "Gateway": "172.18.0.1",
                    "IPAddress": ip,
                    "IPPrefixLen": 16,
                    "MacAddress": mac,
                    "Aliases": ["vllm-decode-0", cid[:12]],
                }
            },
        },
    }


def _router_container_fixture(
    *,
    cid: str = "22223333444455556666777788889999aaaabbbbccccddddeeeeffff0002",
    name: str = "/vllm-router",
    created: str = "2026-12-07T08:50:05Z",
    ip: str = "172.18.0.3",
    mac: str = "02:42:ac:12:00:03",
) -> dict[str, Any]:
    return {
        "Id": cid,
        "Name": name,
        "Created": created,
        "Path": "/usr/local/bin/router",
        "Args": ["--port", "8080", "--routing-policy", "prefix-aware", "--backend", "http://172.18.0.2:8000"],
        "Image": ROUTER_DIGEST,
        "RestartCount": 0,
        "State": {"Status": "running", "Running": True, "OOMKilled": False, "Pid": 42200, "ExitCode": 0},
        "Config": {
            "Hostname": cid[:12],
            "Image": "us-docker.pkg.dev/gcp-proj-999111/internal-serving/inference-router:v1.4.0",
            "Entrypoint": ["/usr/local/bin/router"],
            "Cmd": ["--port", "8080", "--routing-policy", "prefix-aware"],
            "Env": [
                "API_KEY=sk-router-secret-token-1234567890",
                "ROUTER_CLUSTER_TAG=prod-us-central",
            ],
            "Labels": {"llm-d.ai/component": "router"},
        },
        "HostConfig": {
            "NetworkMode": "vllm-serving-net",
            "ShmSize": 67108864,
            "IpcMode": "private",
        },
        "Mounts": [],
        "NetworkSettings": {
            "Networks": {
                "vllm-serving-net": {
                    "NetworkID": "net-id-111122223333",
                    "EndpointID": "ep-router-" + cid[:8],
                    "Gateway": "172.18.0.1",
                    "IPAddress": ip,
                    "IPPrefixLen": 16,
                    "MacAddress": mac,
                    "Aliases": ["vllm-router", cid[:12]],
                }
            }
        },
    }


def _images_fixture(*, vllm_digest: str = VLLM_DIGEST) -> list[dict[str, Any]]:
    return [
        {
            "Id": vllm_digest,
            "RepoTags": ["vllm/vllm-openai:v0.8.2"],
            "RepoDigests": [f"vllm/vllm-openai@{vllm_digest}"],
            "Architecture": "amd64",
            "Os": "linux",
            "Config": {
                "Env": ["VLLM_USE_V1=1", "IMAGE_BUILD_TOKEN=ghp_1234567890abcdef123456"],
                "Labels": {"org.opencontainers.image.version": "0.8.2"},
            },
            "GraphDriver": {"Name": "overlay2", "Data": {"MergedDir": "/home/user/docker-root/overlay2/img/merged"}},
        },
        {
            "Id": ROUTER_DIGEST,
            "RepoTags": ["us-docker.pkg.dev/gcp-proj-999111/internal-serving/inference-router:v1.4.0"],
            "RepoDigests": [f"us-docker.pkg.dev/gcp-proj-999111/internal-serving/inference-router@{ROUTER_DIGEST}"],
            "Architecture": "amd64",
            "Os": "linux",
            "Config": {"Env": [], "Labels": {}},
        },
    ]


def _networks_fixture(
    *,
    vllm_cid: str = "111122223333444455556666777788889999aaaabbbbccccddddeeeeffff0001",
    router_cid: str = "22223333444455556666777788889999aaaabbbbccccddddeeeeffff0002",
) -> list[dict[str, Any]]:
    return [
        {
            "Name": "vllm-serving-net",
            "Id": "net-id-111122223333",
            "Driver": "bridge",
            "Scope": "local",
            "IPAM": {
                "Driver": "default",
                "Config": [{"Subnet": "172.18.0.0/16", "Gateway": "172.18.0.1"}],
            },
            "Containers": {
                vllm_cid: {
                    "Name": "vllm-decode-0",
                    "EndpointID": "ep-vllm",
                    "MacAddress": "02:42:ac:12:00:02",
                    "IPv4Address": "172.18.0.2/16",
                },
                router_cid: {
                    "Name": "vllm-router",
                    "EndpointID": "ep-router",
                    "MacAddress": "02:42:ac:12:00:03",
                    "IPv4Address": "172.18.0.3/16",
                },
            },
            "Labels": {"com.corp/env": "prod"},
        }
    ]


def _multi_container_snapshot(
    *,
    observed_at: datetime.datetime | None = None,
    vllm_overrides: dict[str, Any] | None = None,
    router_overrides: dict[str, Any] | None = None,
    info_system_time: str = "2026-12-07T09:00:00Z",
    host_id: str = "host-uuid-1111-2222-3333-444444444444",
) -> RawDockerSnapshot:
    vllm_kw = dict(vllm_overrides or {})
    router_kw = dict(router_overrides or {})
    vllm_c = _vllm_container_fixture(**vllm_kw)
    router_c = _router_container_fixture(**router_kw)
    vllm_digest = vllm_kw.get("image_digest", VLLM_DIGEST)
    return RawDockerSnapshot(
        observed_at=observed_at or datetime.datetime(2026, 12, 7, 9, 0, 0, tzinfo=datetime.timezone.utc),
        host_id=host_id,
        version=_docker_version_fixture(),
        info=_docker_info_fixture(system_time=info_system_time),
        containers=[vllm_c, router_c],
        images=_images_fixture(vllm_digest=vllm_digest),
        networks=_networks_fixture(vllm_cid=vllm_c["Id"], router_cid=router_c["Id"]),
        reads=[
            DockerRead(path="/version", ok=True),
            DockerRead(path="/info", ok=True),
            DockerRead(path="/containers/json", ok=True),
            DockerRead(path="/containers/{id}/json", ok=True),
            DockerRead(path="/images/{id}/json", ok=True),
            DockerRead(path="/networks/{id}", ok=True),
        ],
    )


class FakeDockerReader:
    """Deterministic in-memory DockerReader for testing capture_docker / capture_docker_once."""

    def __init__(self, snapshots: list[RawDockerSnapshot]) -> None:
        self._snapshots = list(snapshots)
        self.calls: list[tuple[list[str] | None, bool]] = []

    def snapshot(
        self,
        containers: Sequence[str] | None = None,
        all_containers: bool = False,
    ) -> RawDockerSnapshot:
        self.calls.append((list(containers) if containers is not None else None, all_containers))
        idx = min(len(self.calls) - 1, len(self._snapshots) - 1)
        return copy.deepcopy(self._snapshots[idx])


def test_multicontainer_vllm_router_capture_preserves_verbatim_serving_config() -> None:
    snap = _multi_container_snapshot()
    raw = build_docker_stack_record(snap, target_containers=["vllm-decode-0", "vllm-router"], scrub=False)
    pub = build_docker_stack_record(snap, target_containers=["vllm-decode-0", "vllm-router"], scrub=True)

    assert raw.anonymized is False
    assert pub.anonymized is True
    assert raw.stack_hash == pub.stack_hash
    assert raw.validate() == []
    assert pub.validate() == []
    assert evaluate_publication(pub) == []

    # Check both raw and scrubbed preserve verbatim serving configuration.
    for rec in (raw, pub):
        assert rec.docker is not None
        assert len(rec.docker.targets) == 2
        obs = rec.docker.observations[0]
        assert len(obs.containers) == 2
        vllm_ctr = next(c for c in obs.containers if c["Image"] == VLLM_DIGEST)

        # Verbatim CLI flags in Config.Cmd and Args.
        for argv in (vllm_ctr["Config"]["Cmd"], vllm_ctr["Args"]):
            assert "--tensor-parallel-size" in argv
            assert argv[argv.index("--tensor-parallel-size") + 1] == "4"
            assert "--kv-cache-dtype" in argv
            assert argv[argv.index("--kv-cache-dtype") + 1] == "fp8"
            assert "--max-model-len" in argv
            assert argv[argv.index("--max-model-len") + 1] == "32768"

        # Allowlisted env vars (VLLM_*, NCCL_*).
        env_map = dict(item.split("=", 1) for item in vllm_ctr["Config"]["Env"])
        assert env_map["VLLM_USE_V1"] == "1"
        assert env_map["VLLM_ATTENTION_BACKEND"] == "FLASHINFER"
        assert env_map["NCCL_DEBUG"] == "INFO"
        assert env_map["NCCL_IB_DISABLE"] == "0"

        # Resolved image sha256, public image name, GPU DeviceRequests, ShmSize, IpcMode, Ulimits.
        assert vllm_ctr["Image"] == VLLM_DIGEST
        assert vllm_ctr["Config"]["Image"] == "vllm/vllm-openai:v0.8.2"
        assert vllm_ctr["HostConfig"]["DeviceRequests"][0]["Driver"] == "nvidia"
        assert vllm_ctr["HostConfig"]["DeviceRequests"][0]["Count"] == 4
        assert vllm_ctr["HostConfig"]["DeviceRequests"][0]["Capabilities"] == [["gpu"]]
        assert vllm_ctr["HostConfig"]["ShmSize"] == 17179869184
        assert vllm_ctr["HostConfig"]["IpcMode"] == "host"
        assert vllm_ctr["HostConfig"]["Ulimits"][0]["Name"] == "memlock"

        # Info hardware/runtime and Version component names preserved.
        assert obs.info is not None
        assert obs.info["ServerVersion"] == "27.4.1"
        assert obs.info["NCPU"] == 128
        assert obs.info["MemTotal"] == 1081800000000
        assert obs.info["DefaultRuntime"] == "nvidia"
        assert "nvidia" in obs.info["Runtimes"]
        assert obs.version is not None
        assert obs.version["Server"]["Platform"]["Name"] == "Docker Engine - Community"
        assert obs.version["Server"]["Components"][0]["Name"] == "Engine"


def test_docker_redaction_strips_secrets_identities_mounts_and_passes_audit() -> None:
    snap = _multi_container_snapshot()
    rec = build_docker_stack_record(snap, target_containers=["vllm-decode-0", "vllm-router"], scrub=True)

    assert rec.validate() == []
    assert evaluate_publication(rec) == []
    dumped = rec.model_dump_json()

    # None of these sensitive values may appear anywhere in the scrubbed record.
    forbidden_substrings = [
        "hf_abcdefghijklmnopqrstuvwxyz123456",
        "sk-live-secret-key-9876543210",
        "sk-router-secret-token-1234567890",
        "ghp_1234567890abcdef123456",
        "raw-label-secret",
        "secret-daemon-key",
        "team-alpha-run-42",
        "prod-us-central",
        "alice@corp.example.com",
        "gcp-proj-999111",
        "/home/user/models",
        "/home/user/docker-root",
        "/home/user/hf-cache",
        "/home/user/secret-bench-workspace",
        "172.18.0.2",
        "172.18.0.3",
        "172.18.0.1",
        "10.128.0.14",
        "10.128.0.50",
        "02:42:ac:12:00:02",
        "02:42:ac:12:00:03",
        "gpu-host-01.corp.internal",
        "proxy.corp.internal",
        "superpass",
        "mirror.corp.internal",
        "registry.corp.internal",
        "vllm-serving-net",
        "vllm-decode-0",
        "vllm-router",
        "host-uuid-1111",
    ]
    for secret in forbidden_substrings:
        assert secret not in dumped, f"sensitive value leaked in scrubbed Docker record: {secret!r}"

    obs = rec.docker.observations[0]
    vllm_ctr = next(c for c in obs.containers if c["Image"] == VLLM_DIGEST)
    router_ctr = next(c for c in obs.containers if c["Image"] == ROUTER_DIGEST)

    # Secrets stripped; non-allowlisted env vars pseudonymized.
    vllm_env = dict(item.split("=", 1) for item in vllm_ctr["Config"]["Env"])
    assert vllm_env["HF_TOKEN"] == "<REDACTED_SECRET>"
    assert vllm_env["VLLM_API_KEY"] == "<REDACTED_SECRET>"
    assert vllm_env["CUSTOM_INTERNAL_TAG"].startswith("env:CUSTOM_INTERNAL_TAG-")
    router_env = dict(item.split("=", 1) for item in router_ctr["Config"]["Env"])
    assert router_env["API_KEY"] == "<REDACTED_SECRET>"
    assert router_env["ROUTER_CLUSTER_TAG"].startswith("env:ROUTER_CLUSTER_TAG-")

    # Secret flags in Cmd / Args redacted.
    assert vllm_ctr["Args"][vllm_ctr["Args"].index("--api-key") + 1] == "<REDACTED_ARG>"
    assert any(a == "--api-key=<REDACTED_ARG>" for a in vllm_ctr["Config"]["Cmd"])

    # Public image stays readable; private registry prefix is redacted.
    assert vllm_ctr["Config"]["Image"] == "vllm/vllm-openai:v0.8.2"
    assert router_ctr["Config"]["Image"].startswith("<REDACTED_REGISTRY:")
    assert router_ctr["Config"]["Image"].endswith("/internal-serving/inference-router:v1.4.0")

    # Bind mount source is consistently pseudonymized across Mounts, HostConfig.Mounts, and Binds,
    # while container destination `/models` remains readable.
    src_from_mounts = vllm_ctr["Mounts"][0]["Source"]
    src_from_host_mounts = vllm_ctr["HostConfig"]["Mounts"][0]["Source"]
    src_from_binds, bind_rest = vllm_ctr["HostConfig"]["Binds"][0].split(":", 1)
    assert src_from_mounts.startswith("mount_source-")
    assert src_from_mounts == src_from_host_mounts == src_from_binds
    assert vllm_ctr["Mounts"][0]["Destination"] == "/models"
    assert bind_rest == "/models:ro"

    # Public OCI and allowlisted labels survive; custom labels withheld.
    assert vllm_ctr["Config"]["Labels"]["org.opencontainers.image.version"] == "0.8.2"
    assert vllm_ctr["Config"]["Labels"]["llm-d.ai/role"] == "decode"
    assert vllm_ctr["Config"]["Labels"]["com.docker.compose.project.working_dir"].startswith("REDACTED_VALUE.")

    # Info fields scrubbed cleanly.
    assert obs.info["Name"].startswith("hostname-")
    assert obs.info["DockerRootDir"].startswith("docker_root_dir-")
    assert obs.info["HTTPProxy"] == "<REDACTED_PROXY>"
    assert obs.info["HTTPSProxy"].startswith("docker_proxy-")
    assert obs.info["Swarm"]["NodeAddr"].startswith("docker_ip-")
    assert obs.info["ClusterStore"].startswith("docker:ClusterStore-")

    # Network pseudonym consistency between container HostConfig.NetworkMode, NetworkSettings, and networks[].
    net_pseudo = vllm_ctr["HostConfig"]["NetworkMode"]
    assert net_pseudo.startswith("docker_network-")
    assert net_pseudo in vllm_ctr["NetworkSettings"]["Networks"]
    assert obs.networks[0]["Name"] == net_pseudo


def test_docker_stack_hash_determinism_and_sensitivity() -> None:
    snap_a = _multi_container_snapshot(
        observed_at=datetime.datetime(2026, 12, 7, 9, 0, 0, tzinfo=datetime.timezone.utc),
        info_system_time="2026-12-07T09:00:00Z",
        host_id="host-a",
    )
    snap_b = _multi_container_snapshot(
        observed_at=datetime.datetime(2026, 12, 8, 14, 30, 0, tzinfo=datetime.timezone.utc),
        info_system_time="2026-12-08T14:30:00Z",
        host_id="host-b-completely-different",
        vllm_overrides={
            "cid": "9999888877776666555544443333222211110000aaaabbbbccccddddeeee9999",
            "name": "/vllm-decode-clone-99",
            "created": "2026-12-08T14:25:00Z",
            "ip": "172.19.0.88",
            "mac": "02:42:ac:13:00:88",
            "hf_token": "hf_completelyDifferentToken99999",
            "api_key": "sk-other-key-abcdef1234567890",
            "extra_org_label": {"com.otherorg/ticket": "JIRA-999"},
        },
        router_overrides={
            "cid": "8888777766665555444433332222111100009999aaaabbbbccccddddeeee8888",
            "name": "/router-clone-99",
            "created": "2026-12-08T14:25:05Z",
            "ip": "172.19.0.89",
            "mac": "02:42:ac:13:00:89",
        },
    )

    rec_a = build_docker_stack_record(snap_a, scrub=True)
    rec_b = build_docker_stack_record(snap_b, scrub=True)
    assert rec_a.stack_hash == rec_b.stack_hash

    # Changing a CLI flag changes stack_hash.
    snap_tp8 = _multi_container_snapshot(vllm_overrides={"tp_size": "8"})
    rec_tp8 = build_docker_stack_record(snap_tp8, scrub=True)
    assert rec_tp8.stack_hash != rec_a.stack_hash

    # Changing the image digest changes stack_hash.
    snap_new_img = _multi_container_snapshot(vllm_overrides={"image_digest": ALT_VLLM_DIGEST})
    rec_new_img = build_docker_stack_record(snap_new_img, scrub=True)
    assert rec_new_img.stack_hash != rec_a.stack_hash
    assert rec_new_img.stack_hash != rec_tp8.stack_hash


def test_docker_out_of_band_server_info_survives_scrubbing() -> None:
    snap = _multi_container_snapshot()
    vllm_ref = {"kind": "DockerContainer", **docker_container_reference(snap.containers[0])}
    oob = [
        {
            "target": vllm_ref,
            "request": {"method": "GET", "path": "/server_info"},
            "response": {
                "model_path": "Qwen/Qwen3-32B",
                "tp_size": 4,
                "kv_cache_dtype": "fp8",
                "max_model_len": 32768,
                "api_key": "sk-server-info-secret-123456",
                "endpoint": "http://172.18.0.2:8000/v1",
            },
        }
    ]
    rec = build_docker_stack_record(
        snap,
        target_containers=["vllm-decode-0"],
        out_of_band=oob,
        scrub=True,
    )
    assert rec.validate() == []
    assert evaluate_publication(rec) == []
    assert len(rec.out_of_band) == 1
    entry = rec.out_of_band[0]
    assert entry.request.method == "GET"
    assert entry.request.path == "/server_info"
    assert entry.target is not None
    assert entry.target["kind"] == "DockerContainer"
    assert entry.target["id"].startswith("id-")
    assert entry.target["name"].startswith("name-")
    assert entry.target["image"] == "vllm/vllm-openai:v0.8.2"
    assert entry.response["model_path"] == "Qwen/Qwen3-32B"
    assert entry.response["tp_size"] == 4
    assert entry.response["kv_cache_dtype"] == "fp8"
    assert entry.response["api_key"] == "<REDACTED_SECRET>"
    assert "172.18.0.2" not in rec.model_dump_json()
    assert "sk-server-info-secret-123456" not in rec.model_dump_json()


def test_capture_docker_context_manager_and_target_unresolved() -> None:
    snap1 = _multi_container_snapshot(observed_at=datetime.datetime(2026, 12, 7, 9, 0, 0, tzinfo=datetime.timezone.utc))
    snap2 = _multi_container_snapshot(observed_at=datetime.datetime(2026, 12, 7, 9, 5, 0, tzinfo=datetime.timezone.utc))
    snap3 = _multi_container_snapshot(observed_at=datetime.datetime(2026, 12, 7, 9, 10, 0, tzinfo=datetime.timezone.utc))
    reader = FakeDockerReader([snap1, snap2, snap3])
    assert isinstance(reader, DockerReader)

    with capture_docker(target_containers=["vllm-decode-0"], reader=reader, scrub=True) as session:
        session.checkpoint()
        session.add_out_of_band(
            method="GET",
            path="/server_info",
            target={"kind": "DockerContainer", **docker_container_reference(snap1.containers[0])},
            response={"model": "Qwen/Qwen3-32B", "tp_size": 4},
        )

    assert session.record is not None
    rec = session.record
    assert rec.validate() == []
    assert evaluate_publication(rec) == []
    assert rec.docker is not None
    assert len(rec.docker.observations) == 3
    assert len(rec.docker.targets) == 1
    assert len(rec.out_of_band) == 1
    assert rec.run.time is not None
    assert rec.run.time.start == snap1.observed_at
    assert rec.run.time.end == snap3.observed_at

    # Missing target container raises TargetUnresolvedError before the body runs.
    body_ran = False
    with pytest.raises(TargetUnresolvedError):
        with capture_docker(target_containers=["nonexistent-container"], reader=FakeDockerReader([snap1])):
            body_ran = True
    assert body_ran is False

    # Also raises in capture_docker_once.
    with pytest.raises(TargetUnresolvedError):
        capture_docker_once(target_containers=["nonexistent-container"], reader=FakeDockerReader([snap1]))


def test_docker_cli_reader_records_reads_and_handles_errors_gracefully() -> None:
    snap_fixture = _multi_container_snapshot()

    def _fake_run(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        sub = cmd[1:]
        if sub == ["version", "--format", "json"]:
            return subprocess.CompletedProcess(cmd, 0, json.dumps(snap_fixture.version), "")
        if sub == ["info", "--format", "json"]:
            return subprocess.CompletedProcess(cmd, 0, json.dumps(snap_fixture.info), "")
        if sub == ["ps", "-q"]:
            return subprocess.CompletedProcess(cmd, 0, "\n".join(c["Id"][:12] for c in snap_fixture.containers) + "\n", "")
        if sub[0] == "inspect":
            return subprocess.CompletedProcess(cmd, 0, json.dumps(snap_fixture.containers), "")
        if sub[:2] == ["image", "inspect"]:
            return subprocess.CompletedProcess(cmd, 0, json.dumps(snap_fixture.images), "")
        if sub[:2] == ["network", "inspect"]:
            return subprocess.CompletedProcess(cmd, 0, json.dumps(snap_fixture.networks), "")
        raise AssertionError(f"unexpected docker command: {cmd}")

    reader = DockerCliReader()
    with patch("stack_record.docker.subprocess.run", side_effect=_fake_run):
        snap = reader.snapshot()

    assert snap.host_id == snap_fixture.info["ID"]
    assert len(snap.containers) == 2
    assert len(snap.images) == 2
    assert len(snap.networks) == 1
    assert [(r.path, r.ok) for r in snap.reads] == [
        ("/version", True),
        ("/info", True),
        ("/containers/json", True),
        ("/containers/{id}/json", True),
        ("/images/{id}/json", True),
        ("/networks/{id}", True),
    ]

    # Unreachable daemon never crashes; records ok=False reads.
    def _daemon_down(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(
            cmd,
            1,
            "",
            "Cannot connect to the Docker daemon at unix:///var/run/docker.sock. Is the docker daemon running?",
        )

    with patch("stack_record.docker.subprocess.run", side_effect=_daemon_down):
        down_snap = reader.snapshot()

    assert down_snap.version is None
    assert down_snap.info is None
    assert down_snap.containers == []
    assert len(down_snap.reads) == 3
    assert all(not r.ok and r.error for r in down_snap.reads)


def test_live_readonly_docker_smoke() -> None:
    """Read-only smoke test against the local Docker Engine daemon (skips if unavailable)."""
    if shutil.which("docker") is None:
        pytest.skip("docker binary not found on PATH")
    probe = subprocess.run(
        ["docker", "version", "--format", "json"],
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    if probe.returncode != 0:
        pytest.skip(f"docker daemon unavailable: {probe.stderr.strip()}")

    raw_info_proc = subprocess.run(
        ["docker", "info", "--format", "json"],
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    raw_info = json.loads(raw_info_proc.stdout) if raw_info_proc.returncode == 0 else {}

    rec = capture_docker_once(scrub=True)
    assert rec.anonymized is True
    assert rec.docker is not None
    assert len(rec.docker.observations) == 1
    obs = rec.docker.observations[0]
    assert obs.version is not None
    assert obs.info is not None
    assert all(r.ok for r in obs.reads)

    # Structural validation and privacy audit must report zero issues.
    assert rec.validate() == []
    if obs.containers:
        assert evaluate_publication(rec) == []
    audit_issues = PolicyScrubber().audit_serialized_json(rec.model_dump_json(), allow_emails=False)
    assert audit_issues == []

    # Local host identity and DockerRootDir must not leak into the scrubbed record.
    dumped = rec.model_dump_json()
    for sensitive in (raw_info.get("Name"), raw_info.get("DockerRootDir"), raw_info.get("ID")):
        if isinstance(sensitive, str) and len(sensitive) > 3:
            assert sensitive not in dumped, f"live host field leaked: {sensitive!r}"


def test_docker_shell_referenced_env_vars_survive_while_secrets_and_paths_redacted() -> None:
    """Docker containers launching vLLM via `sh -c` retain referenced serving knobs while keeping
    secrets, host paths, identity vars, and unreferenced vars redacted.
    """
    snap = _multi_container_snapshot()
    ctr = snap.containers[0]
    ctr["Config"]["Entrypoint"] = ["/bin/sh", "-c"]
    ctr["Config"]["Cmd"] = [
        "vllm serve $MODEL --tensor-parallel-size $TP --max-model-len ${MAX_MODEL_LEN} "
        "--api-key $CUSTOM_KEY --download-dir $CACHE_DIR --host $HOST_IP"
    ]
    ctr["Args"] = list(ctr["Config"]["Cmd"])
    ctr["Config"]["Env"] = [
        "MODEL=Qwen/Qwen3-32B",
        "TP=8",
        "MAX_MODEL_LEN=32768",
        "CUSTOM_KEY=sk-docker-secret99999999",
        "CACHE_DIR=/mnt/private-nvme/cache",
        "HOST_IP=10.128.0.9",
        "UNREFERENCED_TAG=secret-org-label",
    ]

    rec = build_docker_stack_record(snap, target_containers=["vllm-decode-0"], scrub=True)
    assert rec.validate() == []
    assert evaluate_publication(rec) == []

    vllm_ctr = rec.docker.observations[0].containers[0]
    env_map = dict(item.split("=", 1) for item in vllm_ctr["Config"]["Env"])
    assert env_map["MODEL"] == "Qwen/Qwen3-32B"
    assert env_map["TP"] == "8"
    assert env_map["MAX_MODEL_LEN"] == "32768"
    assert env_map["CUSTOM_KEY"] == "<REDACTED_SECRET>" or env_map["CUSTOM_KEY"].startswith("env:CUSTOM_KEY-")
    assert env_map["CACHE_DIR"].startswith("env:CACHE_DIR-")
    assert env_map["HOST_IP"].startswith("env:HOST_IP-")
    assert env_map["UNREFERENCED_TAG"].startswith("env:UNREFERENCED_TAG-")

    dumped = rec.model_dump_json()
    for secret in ("sk-docker-secret99999999", "/mnt/private-nvme/cache", "10.128.0.9", "secret-org-label"):
        assert secret not in dumped, f"leaked {secret!r}"
