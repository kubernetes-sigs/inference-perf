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

"""Docker Engine API collector, scrubbing, and canonicalization for `StackRecord.docker`.

Captures verbatim Docker Engine API JSON payloads via the `docker` CLI (`docker version`,
`docker info`, `docker ps`, `docker inspect`, `docker image inspect`, `docker network inspect`),
scrubs host/network/secret identity fields with the shared `PolicyScrubber`, and computes a
deterministic canonical form for `stack_hash`.
"""

from __future__ import annotations

import copy
import datetime
import json
import subprocess
import threading
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Iterator, Protocol, Sequence, runtime_checkable

from stack_record.api import PACKAGE_VERSION, TargetUnresolvedError
from stack_record.contract import (
    DockerObservation,
    DockerRead,
    DockerSection,
    OutOfBand,
    Producer,
    Run,
    RunTime,
    ScrubPolicyRef,
    StackRecord,
    compute_stack_hash,
    sha256_hex,
)
from stack_record.scrub import (
    CANONICAL_SALT,
    IdentityMap,
    PolicyScrubber,
    ScrubPolicy,
    ScrubStats,
    is_withheld_token,
    pseudonymize,
    withheld_key,
    withheld_token,
)

_BUILTIN_DOCKER_NETWORKS = frozenset({"bridge", "host", "none", "default"})
_LOOPBACK_OR_WILDCARD_IPS = frozenset({"", "0.0.0.0", "::", "127.0.0.1", "::1"})
_LOOPBACK_CIDRS = frozenset({"127.0.0.0/8", "::1/128"})
_PUBLIC_REGISTRY_HOSTS = frozenset(
    {
        "docker.io",
        "index.docker.io",
        "registry-1.docker.io",
        "quay.io",
        "ghcr.io",
        "nvcr.io",
        "registry.k8s.io",
        "k8s.gcr.io",
        "gke.gcr.io",
        "mcr.microsoft.com",
        "public.ecr.aws",
    }
)
_PUBLIC_DOCKER_LABEL_KEYS = frozenset(
    {
        "org.opencontainers.image.title",
        "org.opencontainers.image.version",
        "org.opencontainers.image.revision",
        "org.opencontainers.image.created",
        "org.opencontainers.image.vendor",
        "org.opencontainers.image.licenses",
        "org.opencontainers.image.ref.name",
        "com.nvidia.volumes.needed",
        "com.nvidia.cuda.version",
        "com.nvidia.cudnn.version",
        "com.nvidia.nccl.version",
        "com.nvidia.tensorrt.version",
    }
)
_READABLE_DOCKER_LABEL_PREFIXES = (
    "org.opencontainers.image.",
    "com.docker.compose.",
    "com.nvidia.",
)
_PROXY_INFO_KEYS = frozenset({"HTTPProxy", "HTTPSProxy", "HttpProxy", "HttpsProxy", "NoProxy"})
_NETWORK_IDENTITY_KEYS = frozenset(
    {
        "EndpointID",
        "SandboxID",
        "SandboxKey",
        "MacAddress",
        "IPAddress",
        "IPv4Address",
        "IPv6Address",
        "GlobalIPv6Address",
        "LinkLocalIPv6Address",
        "Gateway",
        "IPv6Gateway",
    }
)
_CANONICAL_INFO_FIELDS = frozenset(
    {
        "ServerVersion",
        "KernelVersion",
        "OperatingSystem",
        "OSVersion",
        "OSType",
        "Architecture",
        "NCPU",
        "MemTotal",
        "Runtimes",
        "DefaultRuntime",
        "CgroupDriver",
        "CgroupVersion",
        "Driver",
        "Isolation",
        "SecurityOptions",
    }
)
_EPHEMERAL_CONTAINER_FIELDS = (
    "Id",
    "Name",
    "Created",
    "State",
    "RestartCount",
    "NetworkSettings",
    "GraphDriver",
    "ResolvConfPath",
    "HostnamePath",
    "HostsPath",
    "LogPath",
    "MountLabel",
    "ProcessLabel",
    "ExecIDs",
    "AppArmorProfile",
    "SizeRw",
    "SizeRootFs",
)


def _utc_now() -> datetime.datetime:
    return datetime.datetime.now(datetime.timezone.utc)


def docker_container_reference(container: dict[str, Any]) -> dict[str, Any]:
    """Minimal reference (`id`, `name`, `image`) pointing at a captured Docker container."""
    ref: dict[str, Any] = {}
    if container.get("Id"):
        ref["id"] = str(container["Id"])
    if container.get("Name"):
        ref["name"] = str(container["Name"]).lstrip("/")
    cfg = container.get("Config")
    if isinstance(cfg, dict) and cfg.get("Image"):
        ref["image"] = str(cfg["Image"])
    elif container.get("Image"):
        ref["image"] = str(container["Image"])
    return ref


def _scrub_strings_only(
    node: Any,
    *,
    scrubber: PolicyScrubber,
    salt: str,
    stats: ScrubStats | None,
    prefix: str,
) -> Any:
    """Recursively scrub string leaves without rewriting arbitrary structural `Name`/`ID` keys."""
    if isinstance(node, dict):
        return {
            scrubber.scrub_string(str(k), field_path=prefix, salt=salt, stats=stats): _scrub_strings_only(
                v, scrubber=scrubber, salt=salt, stats=stats, prefix=f"{prefix}.{k}"
            )
            for k, v in node.items()
        }
    if isinstance(node, list):
        return [_scrub_strings_only(item, scrubber=scrubber, salt=salt, stats=stats, prefix=prefix) for item in node]
    if isinstance(node, str):
        return scrubber.scrub_string(node, field_path=prefix, salt=salt, stats=stats)
    return node


def _pseudonymize_network_name(name: str, salt: str) -> str:
    if not name or name in _BUILTIN_DOCKER_NETWORKS:
        return name
    return pseudonymize("docker_network", name, salt)


def _scrub_docker_labels(
    labels: dict[str, Any],
    *,
    scrubber: PolicyScrubber,
    salt: str,
    stats: ScrubStats | None,
    field_path: str,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for raw_k, raw_v in labels.items():
        k = str(raw_k)
        v = "" if raw_v is None else str(raw_v)
        if scrubber.is_secret_key(k):
            out[withheld_key(k, salt)] = "<REDACTED_SECRET>"
            if stats:
                stats.record_redaction("secret_field", 1)
            continue
        if k in _PUBLIC_DOCKER_LABEL_KEYS or scrubber._is_allowed_metadata_key(k):
            out[k] = scrubber.scrub_string(v, field_path=f"{field_path}.{k}", salt=salt, stats=stats)
            continue
        readable = scrubber._is_readable_key(k) or any(k.startswith(p) for p in _READABLE_DOCKER_LABEL_PREFIXES)
        out_key = k if readable else withheld_key(k, salt)
        out[out_key] = withheld_token(v, salt, scope=("docker_label", k))
        if stats:
            stats.record_redaction("metadata_value_withheld", 1)
    return out


def _scrub_docker_env_list(
    env_list: list[Any],
    *,
    scrubber: PolicyScrubber,
    salt: str,
    stats: ScrubStats | None,
    extra_allowed_env_keys: frozenset[str] | None = None,
) -> list[Any]:
    out: list[Any] = []
    for item in env_list:
        if not isinstance(item, str) or "=" not in item:
            out.append(scrubber.scrub_value(item, field_path="docker.env", salt=salt, stats=stats))
            continue
        key, val = item.split("=", 1)
        if scrubber.is_secret_key(key):
            out.append(f"{key}=<REDACTED_SECRET>")
            if stats:
                stats.record_redaction("secret_field", 1)
                stats.redacted_env_keys.add(key)
            continue
        if scrubber.is_allowed_public_env_key(key) or (
            extra_allowed_env_keys is not None
            and key in extra_allowed_env_keys
            and key not in scrubber.policy.blocked_public_env_keys
        ):
            cleaned = scrubber.scrub_string(val, field_path=f"docker.env.{key}", salt=salt, stats=stats)
            out.append(f"{key}={cleaned}")
        else:
            out.append(f"{key}={pseudonymize(f'env:{key}', val, salt)}")
            if stats:
                stats.record_redaction("env_redacted", 1)
                stats.redacted_env_keys.add(key)
    return out


def _scrub_args_or_cmd(
    items: list[Any],
    *,
    scrubber: PolicyScrubber,
    id_map: IdentityMap,
    salt: str,
    stats: ScrubStats | None,
    field_path: str,
) -> list[Any]:
    if all(isinstance(x, str) for x in items):
        return scrubber.scrub_args_list(items, identity_map=id_map, stats=stats)
    return [scrubber.scrub_value(a, field_path=field_path, salt=salt, identity_map=id_map, stats=stats) for a in items]


def _scrub_docker_config(
    cfg: dict[str, Any],
    *,
    scrubber: PolicyScrubber,
    salt: str,
    stats: ScrubStats | None,
    id_map: IdentityMap,
    prefix: str,
    extra_args: list[Any] | None = None,
) -> dict[str, Any]:
    raw_env_map: dict[str, str] = {}
    if isinstance(cfg.get("Env"), list):
        for entry in cfg["Env"]:
            if isinstance(entry, str) and "=" in entry:
                ek, ev = entry.split("=", 1)
                raw_env_map[ek] = ev
    combined_args: list[Any] = []
    if isinstance(cfg.get("Cmd"), list):
        combined_args.extend(cfg["Cmd"])
    if isinstance(extra_args, list):
        combined_args.extend(extra_args)
    referenced_env_keys = scrubber.extract_referenced_env_vars(
        cfg.get("Entrypoint"),
        combined_args,
        env_values=raw_env_map,
    )
    out: dict[str, Any] = {}
    for k, v in cfg.items():
        if k == "Hostname" and isinstance(v, str) and v:
            out[k] = pseudonymize("hostname", v, salt)
        elif k == "Domainname" and isinstance(v, str) and v:
            out[k] = pseudonymize("domainname", v, salt)
        elif k == "Env" and isinstance(v, list):
            out[k] = _scrub_docker_env_list(
                v,
                scrubber=scrubber,
                salt=salt,
                stats=stats,
                extra_allowed_env_keys=referenced_env_keys,
            )
        elif k == "Image" and isinstance(v, str):
            out[k] = scrubber.scrub_string(v, field_path=f"{prefix}.Image", salt=salt, stats=stats)
        elif k in ("Cmd", "Entrypoint") and isinstance(v, list):
            out[k] = _scrub_args_or_cmd(
                v, scrubber=scrubber, id_map=id_map, salt=salt, stats=stats, field_path=f"{prefix}.{k}"
            )
        elif k == "Labels" and isinstance(v, dict):
            out[k] = _scrub_docker_labels(v, scrubber=scrubber, salt=salt, stats=stats, field_path=f"{prefix}.Labels")
        elif k == "Healthcheck" and isinstance(v, dict):
            hc = dict(v)
            if isinstance(hc.get("Test"), list):
                hc["Test"] = _scrub_args_or_cmd(
                    hc["Test"],
                    scrubber=scrubber,
                    id_map=id_map,
                    salt=salt,
                    stats=stats,
                    field_path=f"{prefix}.Healthcheck.Test",
                )
            out[k] = _scrub_strings_only(hc, scrubber=scrubber, salt=salt, stats=stats, prefix=f"{prefix}.Healthcheck")
        else:
            out[k] = _scrub_strings_only(v, scrubber=scrubber, salt=salt, stats=stats, prefix=f"{prefix}.{k}")
    return out


def _scrub_graph_driver(
    driver: dict[str, Any],
    *,
    scrubber: PolicyScrubber,
    salt: str,
    stats: ScrubStats | None,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in driver.items():
        if k == "Data" and isinstance(v, dict):
            out[k] = {
                str(dk): (pseudonymize("graphdriver_path", dv, salt) if isinstance(dv, str) and dv else dv)
                for dk, dv in v.items()
            }
        else:
            out[k] = _scrub_strings_only(v, scrubber=scrubber, salt=salt, stats=stats, prefix=f"docker.GraphDriver.{k}")
    return out


def _scrub_mount_entry(
    mount: Any,
    *,
    scrubber: PolicyScrubber,
    salt: str,
    stats: ScrubStats | None,
    prefix: str,
) -> Any:
    if not isinstance(mount, dict):
        return _scrub_strings_only(mount, scrubber=scrubber, salt=salt, stats=stats, prefix=prefix)
    out: dict[str, Any] = {}
    for k, v in mount.items():
        if k == "Source" and isinstance(v, str) and v:
            out[k] = pseudonymize("mount_source", v, salt)
        elif k == "Name" and isinstance(v, str) and v:
            out[k] = pseudonymize("docker_volume", v, salt)
        elif k == "VolumeOptions" and isinstance(v, dict):
            vol_opts = dict(v)
            if isinstance(vol_opts.get("Labels"), dict):
                vol_opts["Labels"] = _scrub_docker_labels(
                    vol_opts["Labels"],
                    scrubber=scrubber,
                    salt=salt,
                    stats=stats,
                    field_path=f"{prefix}.VolumeOptions.Labels",
                )
            out[k] = _scrub_strings_only(vol_opts, scrubber=scrubber, salt=salt, stats=stats, prefix=f"{prefix}.VolumeOptions")
        else:
            out[k] = _scrub_strings_only(v, scrubber=scrubber, salt=salt, stats=stats, prefix=f"{prefix}.{k}")
    return out


def _scrub_container_mode_ref(value: str, salt: str) -> str:
    if value.startswith("container:"):
        target = value.split(":", 1)[1]
        if target:
            return f"container:{pseudonymize('docker_container_id', target, salt)}"
    return value


def _scrub_port_bindings(
    bindings: dict[str, Any],
    *,
    scrubber: PolicyScrubber,
    salt: str,
    stats: ScrubStats | None,
    prefix: str,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for port_key, entries in bindings.items():
        if not isinstance(entries, list):
            out[str(port_key)] = entries
            continue
        cleaned_entries: list[Any] = []
        for entry in entries:
            if not isinstance(entry, dict):
                cleaned_entries.append(entry)
                continue
            item = dict(entry)
            host_ip = item.get("HostIp")
            if isinstance(host_ip, str) and host_ip not in _LOOPBACK_OR_WILDCARD_IPS:
                item["HostIp"] = pseudonymize("docker_ip", host_ip, salt)
            cleaned_entries.append(
                _scrub_strings_only(item, scrubber=scrubber, salt=salt, stats=stats, prefix=f"{prefix}.{port_key}")
            )
        out[str(port_key)] = cleaned_entries
    return out


def _scrub_docker_host_config(
    host_cfg: dict[str, Any],
    *,
    scrubber: PolicyScrubber,
    salt: str,
    stats: ScrubStats | None,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in host_cfg.items():
        if k == "Binds" and isinstance(v, list):
            scrubbed_binds: list[Any] = []
            for b in v:
                if isinstance(b, str) and ":" in b:
                    src, rest = b.split(":", 1)
                    scrubbed_rest = scrubber.scrub_string(rest, field_path="docker.HostConfig.Binds", salt=salt, stats=stats)
                    scrubbed_binds.append(f"{pseudonymize('mount_source', src, salt)}:{scrubbed_rest}")
                else:
                    scrubbed_binds.append(
                        scrubber.scrub_value(b, field_path="docker.HostConfig.Binds", salt=salt, stats=stats)
                    )
            out[k] = scrubbed_binds
        elif k == "Mounts" and isinstance(v, list):
            out[k] = [
                _scrub_mount_entry(m, scrubber=scrubber, salt=salt, stats=stats, prefix="docker.HostConfig.Mounts") for m in v
            ]
        elif k == "NetworkMode" and isinstance(v, str):
            if v.startswith("container:"):
                out[k] = _scrub_container_mode_ref(v, salt)
            else:
                out[k] = _pseudonymize_network_name(v, salt)
        elif k in ("IpcMode", "PidMode") and isinstance(v, str):
            out[k] = _scrub_container_mode_ref(v, salt)
        elif k == "PortBindings" and isinstance(v, dict):
            out[k] = _scrub_port_bindings(
                v, scrubber=scrubber, salt=salt, stats=stats, prefix="docker.HostConfig.PortBindings"
            )
        elif k == "ExtraHosts" and isinstance(v, list):
            out[k] = [
                (
                    f"{pseudonymize('hostname', item.split(':', 1)[0], salt)}:"
                    f"{item.split(':', 1)[1] if item.split(':', 1)[1] in ('host-gateway', '127.0.0.1', '::1') else pseudonymize('docker_ip', item.split(':', 1)[1], salt)}"
                    if isinstance(item, str) and ":" in item
                    else _scrub_strings_only(
                        item, scrubber=scrubber, salt=salt, stats=stats, prefix="docker.HostConfig.ExtraHosts"
                    )
                )
                for item in v
            ]
        elif k == "Dns" and isinstance(v, list):
            out[k] = [
                (
                    pseudonymize("docker_ip", item, salt)
                    if isinstance(item, str) and item not in _LOOPBACK_OR_WILDCARD_IPS
                    else item
                )
                for item in v
            ]
        elif k == "DnsSearch" and isinstance(v, list):
            out[k] = [(pseudonymize("domainname", item, salt) if isinstance(item, str) and item else item) for item in v]
        elif k in ("Links", "VolumesFrom") and isinstance(v, list):
            out[k] = [
                (pseudonymize("docker_container_name", item, salt) if isinstance(item, str) and item else item) for item in v
            ]
        elif k == "ContainerIDFile" and isinstance(v, str) and v:
            out[k] = pseudonymize("host_path", v, salt)
        elif k == "LogConfig" and isinstance(v, dict):
            lc = dict(v)
            if isinstance(lc.get("Config"), dict):
                lc["Config"] = {
                    str(lk): (
                        "<REDACTED_SECRET>"
                        if scrubber.is_secret_key(str(lk))
                        else scrubber.scrub_string(
                            str(lv), field_path=f"docker.HostConfig.LogConfig.{lk}", salt=salt, stats=stats
                        )
                    )
                    for lk, lv in lc["Config"].items()
                }
            out[k] = lc
        else:
            out[k] = _scrub_strings_only(v, scrubber=scrubber, salt=salt, stats=stats, prefix=f"docker.HostConfig.{k}")
    return out


def _scrub_network_endpoint(
    endpoint: Any,
    *,
    scrubber: PolicyScrubber,
    salt: str,
    stats: ScrubStats | None,
    prefix: str,
) -> Any:
    if not isinstance(endpoint, dict):
        return _scrub_strings_only(endpoint, scrubber=scrubber, salt=salt, stats=stats, prefix=prefix)
    out: dict[str, Any] = {}
    for k, v in endpoint.items():
        if k == "NetworkID" and isinstance(v, str) and v:
            out[k] = pseudonymize("docker_network_id", v, salt)
        elif k in _NETWORK_IDENTITY_KEYS and isinstance(v, str) and v:
            out[k] = pseudonymize(f"docker:{k}", v, salt)
        elif k in ("Aliases", "DNSNames") and isinstance(v, list):
            out[k] = [(pseudonymize("docker_alias", item, salt) if isinstance(item, str) and item else item) for item in v]
        elif k == "Links" and isinstance(v, list):
            out[k] = [
                (pseudonymize("docker_container_name", item, salt) if isinstance(item, str) and item else item) for item in v
            ]
        elif k == "IPAMConfig" and isinstance(v, dict):
            ipam_out: dict[str, Any] = {}
            for ik, iv in v.items():
                if isinstance(iv, str) and iv:
                    ipam_out[ik] = pseudonymize("docker_ip", iv, salt)
                elif isinstance(iv, list):
                    ipam_out[ik] = [(pseudonymize("docker_ip", x, salt) if isinstance(x, str) and x else x) for x in iv]
                else:
                    ipam_out[ik] = iv
            out[k] = ipam_out
        else:
            out[k] = _scrub_strings_only(v, scrubber=scrubber, salt=salt, stats=stats, prefix=f"{prefix}.{k}")
    return out


def _scrub_docker_network_settings(
    net: dict[str, Any],
    *,
    scrubber: PolicyScrubber,
    salt: str,
    stats: ScrubStats | None,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in net.items():
        if k in _NETWORK_IDENTITY_KEYS and isinstance(v, str) and v:
            out[k] = pseudonymize(f"docker:{k}", v, salt)
        elif k == "Ports" and isinstance(v, dict):
            out[k] = _scrub_port_bindings(v, scrubber=scrubber, salt=salt, stats=stats, prefix="docker.NetworkSettings.Ports")
        elif k == "Networks" and isinstance(v, dict):
            nets_out: dict[str, Any] = {}
            for net_name, ep in v.items():
                scrubbed_name = _pseudonymize_network_name(str(net_name), salt)
                nets_out[scrubbed_name] = _scrub_network_endpoint(
                    ep,
                    scrubber=scrubber,
                    salt=salt,
                    stats=stats,
                    prefix=f"docker.NetworkSettings.Networks.{scrubbed_name}",
                )
            out[k] = nets_out
        elif k in ("SecondaryIPAddresses", "SecondaryIPv6Addresses") and isinstance(v, list):
            out[k] = [
                (
                    {
                        **entry,
                        **(
                            {"Addr": pseudonymize("docker_ip", entry["Addr"], salt)}
                            if isinstance(entry.get("Addr"), str) and entry["Addr"]
                            else {}
                        ),
                    }
                    if isinstance(entry, dict)
                    else pseudonymize("docker_ip", str(entry), salt)
                )
                for entry in v
            ]
        else:
            out[k] = _scrub_strings_only(v, scrubber=scrubber, salt=salt, stats=stats, prefix=f"docker.NetworkSettings.{k}")
    return out


def _scrub_docker_container(
    container: dict[str, Any],
    *,
    scrubber: PolicyScrubber,
    salt: str,
    stats: ScrubStats | None,
) -> dict[str, Any]:
    id_map = IdentityMap(salt=salt)
    out: dict[str, Any] = {}
    for k, v in container.items():
        if k == "Id" and isinstance(v, str):
            out[k] = pseudonymize("docker_container_id", v, salt)
        elif k == "Name" and isinstance(v, str):
            out[k] = "/" + pseudonymize("docker_container_name", v.lstrip("/"), salt)
        elif k in ("ResolvConfPath", "HostnamePath", "HostsPath", "LogPath") and isinstance(v, str) and v:
            out[k] = pseudonymize(k, v, salt)
        elif k == "Config" and isinstance(v, dict):
            out[k] = _scrub_docker_config(
                v,
                scrubber=scrubber,
                salt=salt,
                stats=stats,
                id_map=id_map,
                prefix="docker.Config",
                extra_args=container.get("Args") if isinstance(container.get("Args"), list) else None,
            )
        elif k == "Args" and isinstance(v, list):
            out[k] = _scrub_args_or_cmd(v, scrubber=scrubber, id_map=id_map, salt=salt, stats=stats, field_path="docker.Args")
        elif k == "Mounts" and isinstance(v, list):
            out[k] = [_scrub_mount_entry(m, scrubber=scrubber, salt=salt, stats=stats, prefix="docker.Mounts") for m in v]
        elif k == "HostConfig" and isinstance(v, dict):
            out[k] = _scrub_docker_host_config(v, scrubber=scrubber, salt=salt, stats=stats)
        elif k == "NetworkSettings" and isinstance(v, dict):
            out[k] = _scrub_docker_network_settings(v, scrubber=scrubber, salt=salt, stats=stats)
        elif k == "GraphDriver" and isinstance(v, dict):
            out[k] = _scrub_graph_driver(v, scrubber=scrubber, salt=salt, stats=stats)
        else:
            out[k] = _scrub_strings_only(v, scrubber=scrubber, salt=salt, stats=stats, prefix=f"docker.container.{k}")
    return out


def _scrub_docker_image(
    image: dict[str, Any],
    *,
    scrubber: PolicyScrubber,
    salt: str,
    stats: ScrubStats | None,
) -> dict[str, Any]:
    id_map = IdentityMap(salt=salt)
    out: dict[str, Any] = {}
    for k, v in image.items():
        if k in ("Config", "ContainerConfig") and isinstance(v, dict):
            out[k] = _scrub_docker_config(
                v, scrubber=scrubber, salt=salt, stats=stats, id_map=id_map, prefix=f"docker.image.{k}"
            )
        elif k == "Container" and isinstance(v, str) and v:
            out[k] = pseudonymize("docker_container_id", v, salt)
        elif k == "GraphDriver" and isinstance(v, dict):
            out[k] = _scrub_graph_driver(v, scrubber=scrubber, salt=salt, stats=stats)
        else:
            out[k] = _scrub_strings_only(v, scrubber=scrubber, salt=salt, stats=stats, prefix=f"docker.image.{k}")
    return out


def _scrub_docker_network(
    network: dict[str, Any],
    *,
    scrubber: PolicyScrubber,
    salt: str,
    stats: ScrubStats | None,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in network.items():
        if k == "Name" and isinstance(v, str):
            out[k] = _pseudonymize_network_name(v, salt)
        elif k == "Id" and isinstance(v, str) and v:
            out[k] = pseudonymize("docker_network_id", v, salt)
        elif k == "Labels" and isinstance(v, dict):
            out[k] = _scrub_docker_labels(v, scrubber=scrubber, salt=salt, stats=stats, field_path="docker.network.Labels")
        elif k == "IPAM" and isinstance(v, dict):
            ipam = dict(v)
            if isinstance(ipam.get("Config"), list):
                cfg_out: list[Any] = []
                for entry in ipam["Config"]:
                    if not isinstance(entry, dict):
                        cfg_out.append(entry)
                        continue
                    c_entry: dict[str, Any] = {}
                    for ck, cv in entry.items():
                        if ck in ("Subnet", "IPRange", "Gateway") and isinstance(cv, str) and cv:
                            c_entry[ck] = pseudonymize(f"docker_ipam_{ck.lower()}", cv, salt)
                        elif ck == "AuxiliaryAddresses" and isinstance(cv, dict):
                            c_entry[ck] = {
                                pseudonymize("hostname", str(ak), salt): pseudonymize("docker_ip", str(av), salt)
                                for ak, av in cv.items()
                            }
                        else:
                            c_entry[ck] = _scrub_strings_only(
                                cv, scrubber=scrubber, salt=salt, stats=stats, prefix=f"docker.network.IPAM.{ck}"
                            )
                    cfg_out.append(c_entry)
                ipam["Config"] = cfg_out
            out[k] = _scrub_strings_only(ipam, scrubber=scrubber, salt=salt, stats=stats, prefix="docker.network.IPAM")
        elif k == "Containers" and isinstance(v, dict):
            ctrs_out: dict[str, Any] = {}
            for cid, cinfo in v.items():
                scrubbed_cid = pseudonymize("docker_container_id", str(cid), salt)
                if isinstance(cinfo, dict):
                    c_out: dict[str, Any] = {}
                    for ck, cv in cinfo.items():
                        if ck == "Name" and isinstance(cv, str) and cv:
                            c_out[ck] = pseudonymize("docker_container_name", cv.lstrip("/"), salt)
                        elif ck in _NETWORK_IDENTITY_KEYS and isinstance(cv, str) and cv:
                            c_out[ck] = pseudonymize(f"docker:{ck}", cv, salt)
                        else:
                            c_out[ck] = _scrub_strings_only(
                                cv, scrubber=scrubber, salt=salt, stats=stats, prefix=f"docker.network.Containers.{ck}"
                            )
                    ctrs_out[scrubbed_cid] = c_out
                else:
                    ctrs_out[scrubbed_cid] = cinfo
            out[k] = ctrs_out
        else:
            out[k] = _scrub_strings_only(v, scrubber=scrubber, salt=salt, stats=stats, prefix=f"docker.network.{k}")
    return out


def _scrub_docker_info(
    info: dict[str, Any],
    *,
    scrubber: PolicyScrubber,
    salt: str,
    stats: ScrubStats | None,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in info.items():
        if k == "ID" and isinstance(v, str) and v:
            out[k] = pseudonymize("docker_host_id", v, salt)
        elif k == "Name" and isinstance(v, str) and v:
            out[k] = pseudonymize("hostname", v, salt)
        elif k == "DockerRootDir" and isinstance(v, str) and v:
            out[k] = pseudonymize("docker_root_dir", v, salt)
        elif k in _PROXY_INFO_KEYS and isinstance(v, str) and v:
            out[k] = "<REDACTED_PROXY>" if "@" in v else pseudonymize("docker_proxy", v, salt)
            if stats:
                stats.record_redaction("proxy_url", 1)
        elif k in ("ClusterStore", "ClusterAdvertise") and isinstance(v, str) and v:
            out[k] = pseudonymize(f"docker:{k}", v, salt)
        elif k == "Swarm" and isinstance(v, dict):
            swarm_out: dict[str, Any] = {}
            for sk, sv in v.items():
                if sk == "NodeID" and isinstance(sv, str) and sv:
                    swarm_out[sk] = pseudonymize("docker_swarm_node_id", sv, salt)
                elif sk == "NodeAddr" and isinstance(sv, str) and sv:
                    swarm_out[sk] = pseudonymize("docker_ip", sv, salt)
                elif sk == "RemoteManagers" and isinstance(sv, list):
                    rms: list[Any] = []
                    for rm in sv:
                        if isinstance(rm, dict):
                            rm_out = dict(rm)
                            if isinstance(rm_out.get("NodeID"), str) and rm_out["NodeID"]:
                                rm_out["NodeID"] = pseudonymize("docker_swarm_node_id", rm_out["NodeID"], salt)
                            if isinstance(rm_out.get("Addr"), str) and rm_out["Addr"]:
                                rm_out["Addr"] = pseudonymize("docker_ip", rm_out["Addr"], salt)
                            rms.append(rm_out)
                        else:
                            rms.append(rm)
                    swarm_out[sk] = rms
                elif sk == "Cluster" and isinstance(sv, dict):
                    cl_out = dict(sv)
                    if isinstance(cl_out.get("ID"), str) and cl_out["ID"]:
                        cl_out["ID"] = pseudonymize("docker_swarm_cluster_id", cl_out["ID"], salt)
                    swarm_out[sk] = _scrub_strings_only(
                        cl_out, scrubber=scrubber, salt=salt, stats=stats, prefix="docker.info.Swarm.Cluster"
                    )
                else:
                    swarm_out[sk] = _scrub_strings_only(
                        sv, scrubber=scrubber, salt=salt, stats=stats, prefix=f"docker.info.Swarm.{sk}"
                    )
            out[k] = swarm_out
        elif k == "Labels" and isinstance(v, list):
            scrubbed_labels: list[Any] = []
            for item in v:
                if isinstance(item, str) and "=" in item:
                    lk, lv = item.split("=", 1)
                    if scrubber.is_secret_key(lk):
                        scrubbed_labels.append(f"{withheld_key(lk, salt)}=<REDACTED_SECRET>")
                    else:
                        scrubbed_labels.append(
                            f"{withheld_key(lk, salt)}={withheld_token(lv, salt, scope=('docker_daemon_label', lk))}"
                        )
                elif isinstance(item, str):
                    scrubbed_labels.append(withheld_token(item, salt, scope=("docker_daemon_label",)))
                else:
                    scrubbed_labels.append(item)
            out[k] = scrubbed_labels
        elif k == "RegistryConfig" and isinstance(v, dict):
            rc_out: dict[str, Any] = {}
            for rk, rv in v.items():
                if rk == "IndexConfigs" and isinstance(rv, dict):
                    idx_out: dict[str, Any] = {}
                    for host_k, host_cfg in rv.items():
                        is_public = str(host_k).lower() in _PUBLIC_REGISTRY_HOSTS
                        out_host = str(host_k) if is_public else pseudonymize("docker_registry", str(host_k), salt)
                        if isinstance(host_cfg, dict):
                            hc_out = dict(host_cfg)
                            if isinstance(hc_out.get("Name"), str) and not is_public:
                                hc_out["Name"] = out_host
                            idx_out[out_host] = _scrub_strings_only(
                                hc_out,
                                scrubber=scrubber,
                                salt=salt,
                                stats=stats,
                                prefix="docker.info.RegistryConfig.IndexConfigs",
                            )
                        else:
                            idx_out[out_host] = host_cfg
                    rc_out[rk] = idx_out
                elif rk == "InsecureRegistryCIDRs" and isinstance(rv, list):
                    rc_out[rk] = [
                        (
                            item
                            if isinstance(item, str) and item in _LOOPBACK_CIDRS
                            else pseudonymize("docker_cidr", str(item), salt)
                        )
                        for item in rv
                    ]
                else:
                    rc_out[rk] = _scrub_strings_only(
                        rv, scrubber=scrubber, salt=salt, stats=stats, prefix=f"docker.info.RegistryConfig.{rk}"
                    )
            out[k] = rc_out
        elif k == "ClientInfo" and isinstance(v, dict):
            ci_out: dict[str, Any] = {}
            for ck, cv in v.items():
                if ck == "Context" and isinstance(cv, str) and cv and cv != "default":
                    ci_out[ck] = pseudonymize("docker_context", cv, salt)
                elif ck == "Plugins" and isinstance(cv, list):
                    plugs: list[Any] = []
                    for p in cv:
                        if isinstance(p, dict):
                            p_out = dict(p)
                            ppath = p_out.get("Path")
                            if isinstance(ppath, str) and ppath.startswith(("/home/", "/Users/", "/usr/local/google/")):
                                p_out["Path"] = pseudonymize("host_path", ppath, salt)
                            plugs.append(
                                _scrub_strings_only(
                                    p_out, scrubber=scrubber, salt=salt, stats=stats, prefix="docker.info.ClientInfo.Plugins"
                                )
                            )
                        else:
                            plugs.append(p)
                    ci_out[ck] = plugs
                else:
                    ci_out[ck] = _scrub_strings_only(
                        cv, scrubber=scrubber, salt=salt, stats=stats, prefix=f"docker.info.ClientInfo.{ck}"
                    )
            out[k] = ci_out
        else:
            out[k] = _scrub_strings_only(v, scrubber=scrubber, salt=salt, stats=stats, prefix=f"docker.info.{k}")
    return out


def _scrub_docker_version(
    version: dict[str, Any],
    *,
    scrubber: PolicyScrubber,
    salt: str,
    stats: ScrubStats | None,
) -> dict[str, Any]:
    out = _scrub_strings_only(version, scrubber=scrubber, salt=salt, stats=stats, prefix="docker.version")
    if isinstance(out, dict) and isinstance(out.get("Client"), dict):
        ctx = out["Client"].get("Context")
        if isinstance(ctx, str) and ctx and ctx != "default":
            out["Client"]["Context"] = pseudonymize("docker_context", ctx, salt)
    return out


def scrub_docker_section(
    section: DockerSection,
    *,
    scrubber: PolicyScrubber,
    salt: str,
    stats: ScrubStats | None = None,
) -> DockerSection:
    """Return a scrubbed copy of a `DockerSection` using the shared `PolicyScrubber`."""
    out_targets: list[dict[str, Any]] = []
    for t in section.targets:
        t_copy: dict[str, Any] = {}
        for k, v in t.items():
            if k in ("id", "Id") and isinstance(v, str):
                t_copy[k] = pseudonymize("docker_container_id", v, salt)
            elif k in ("name", "Name") and isinstance(v, str):
                t_copy[k] = pseudonymize("docker_container_name", v.lstrip("/"), salt)
            else:
                t_copy[k] = scrubber.scrub_value(v, field_path=f"docker.targets.{k}", salt=salt, stats=stats)
        out_targets.append(t_copy)

    out_obs: list[DockerObservation] = []
    for obs in section.observations:
        out_obs.append(
            DockerObservation(
                time=obs.time,
                version=(
                    _scrub_docker_version(obs.version, scrubber=scrubber, salt=salt, stats=stats)
                    if obs.version is not None
                    else None
                ),
                info=(
                    _scrub_docker_info(obs.info, scrubber=scrubber, salt=salt, stats=stats) if obs.info is not None else None
                ),
                containers=[_scrub_docker_container(c, scrubber=scrubber, salt=salt, stats=stats) for c in obs.containers],
                images=[_scrub_docker_image(img, scrubber=scrubber, salt=salt, stats=stats) for img in obs.images],
                networks=[_scrub_docker_network(net, scrubber=scrubber, salt=salt, stats=stats) for net in obs.networks],
                reads=[
                    DockerRead(
                        path=scrubber.scrub_string(r.path, field_path="docker.reads.path", salt=salt, stats=stats),
                        ok=r.ok,
                        error=(
                            scrubber.scrub_string(r.error, field_path="docker.reads.error", salt=salt, stats=stats)
                            if r.error
                            else None
                        ),
                    )
                    for r in obs.reads
                ],
            )
        )

    return DockerSection(targets=out_targets, observations=out_obs)


def _strip_withheld_label_entries(labels: Any) -> Any:
    if not isinstance(labels, dict):
        return labels
    return {k: v for k, v in labels.items() if not is_withheld_token(k)}


def canonical_docker_payload(
    obs_dict: dict[str, Any],
    *,
    scrubber: PolicyScrubber,
) -> dict[str, Any]:
    """Deterministic, salt-independent canonical form of a `DockerObservation` for `stack_hash`."""
    obs = DockerObservation.model_validate(obs_dict)
    scrubbed = scrub_docker_section(DockerSection(observations=[obs]), scrubber=scrubber, salt=CANONICAL_SALT).observations[0]

    containers: list[dict[str, Any]] = []
    for c in scrubbed.containers:
        c_norm = copy.deepcopy(c)
        for ephemeral in _EPHEMERAL_CONTAINER_FIELDS:
            c_norm.pop(ephemeral, None)
        cfg = c_norm.get("Config")
        if isinstance(cfg, dict):
            cfg.pop("Hostname", None)
            cfg.pop("Domainname", None)
            if isinstance(cfg.get("Labels"), dict):
                cleaned_labels = _strip_withheld_label_entries(cfg["Labels"])
                if cleaned_labels:
                    cfg["Labels"] = cleaned_labels
                else:
                    cfg.pop("Labels", None)
            if isinstance(cfg.get("Env"), list):
                cfg["Env"] = sorted(str(e) for e in cfg["Env"])
        host_cfg = c_norm.get("HostConfig")
        if isinstance(host_cfg, dict):
            host_cfg.pop("ContainerIDFile", None)
        containers.append(c_norm)

    images: list[dict[str, Any]] = []
    for img in scrubbed.images:
        img_norm = copy.deepcopy(img)
        for ephemeral in ("GraphDriver", "Metadata", "Container"):
            img_norm.pop(ephemeral, None)
        for cfg_key in ("Config", "ContainerConfig"):
            icfg = img_norm.get(cfg_key)
            if isinstance(icfg, dict):
                icfg.pop("Hostname", None)
                icfg.pop("Domainname", None)
                if isinstance(icfg.get("Labels"), dict):
                    cleaned_labels = _strip_withheld_label_entries(icfg["Labels"])
                    if cleaned_labels:
                        icfg["Labels"] = cleaned_labels
                    else:
                        icfg.pop("Labels", None)
                if isinstance(icfg.get("Env"), list):
                    icfg["Env"] = sorted(str(e) for e in icfg["Env"])
        images.append(img_norm)

    return {
        "version": scrubbed.version,
        "info": (
            {k: v for k, v in scrubbed.info.items() if k in _CANONICAL_INFO_FIELDS} if scrubbed.info is not None else None
        ),
        "containers": sorted(containers, key=sha256_hex),
        "images": sorted(images, key=sha256_hex),
    }


# ---------------------------------------------------------------------------
# Reader, builder, and capture session APIs
# ---------------------------------------------------------------------------


@dataclass
class RawDockerSnapshot:
    """What a `DockerReader` returned for one observation (reader output, not the record schema)."""

    observed_at: datetime.datetime = field(default_factory=_utc_now)
    host_id: str | None = None
    version: dict[str, Any] | None = None
    info: dict[str, Any] | None = None
    containers: list[dict[str, Any]] = field(default_factory=list)
    images: list[dict[str, Any]] = field(default_factory=list)
    networks: list[dict[str, Any]] = field(default_factory=list)
    reads: list[DockerRead] = field(default_factory=list)


@runtime_checkable
class DockerReader(Protocol):
    """Read-only Docker Engine snapshot interface (mockable in tests, live via `docker` CLI)."""

    def snapshot(
        self,
        containers: Sequence[str] | None = None,
        all_containers: bool = False,
    ) -> RawDockerSnapshot: ...


def _short_error(stderr: str, fallback: str) -> str:
    for line in stderr.splitlines():
        stripped = line.strip()
        if stripped:
            return stripped[:240]
    return fallback


def _parse_json_object(stdout: str) -> dict[str, Any] | None:
    text = stdout.strip()
    if not text:
        return None
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def _parse_json_list(stdout: str) -> list[dict[str, Any]] | None:
    text = stdout.strip()
    if not text:
        return None
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return None
    if not isinstance(parsed, list):
        return None
    return [item for item in parsed if isinstance(item, dict)]


class DockerCliReader:
    """Zero-dependency read-only Docker Engine reader backed by the `docker` CLI."""

    def __init__(
        self,
        *,
        binary: str = "docker",
        host: str | None = None,
        context: str | None = None,
        timeout_sec: int = 15,
    ) -> None:
        self.binary = binary
        self.host = host
        self.context = context
        self.timeout_sec = timeout_sec

    def _base_cmd(self) -> list[str]:
        cmd = [self.binary]
        if self.context:
            cmd.extend(["--context", self.context])
        if self.host:
            cmd.extend(["-H", self.host])
        return cmd

    def _run(self, args: list[str]) -> tuple[int, str, str]:
        try:
            proc = subprocess.run(
                self._base_cmd() + args,
                capture_output=True,
                text=True,
                timeout=self.timeout_sec,
                check=False,
            )
            return proc.returncode, proc.stdout, proc.stderr
        except FileNotFoundError:
            return 127, "", f"{self.binary}: command not found"
        except subprocess.TimeoutExpired:
            return 124, "", f"timed out after {self.timeout_sec}s"
        except OSError as exc:
            return 1, "", str(exc)

    def snapshot(
        self,
        containers: Sequence[str] | None = None,
        all_containers: bool = False,
    ) -> RawDockerSnapshot:
        observed_at = _utc_now()
        reads: list[DockerRead] = []

        # 1. GET /version
        rc, out, err = self._run(["version", "--format", "json"])
        version = _parse_json_object(out) if rc == 0 else None
        if rc == 0 and version is not None:
            reads.append(DockerRead(path="/version", ok=True))
        else:
            version = None
            reads.append(DockerRead(path="/version", ok=False, error=_short_error(err, f"exit {rc}")))

        # 2. GET /info
        rc, out, err = self._run(["info", "--format", "json"])
        info = _parse_json_object(out) if rc == 0 else None
        host_id: str | None = None
        if rc == 0 and info is not None and not info.get("ServerErrors"):
            host_id = str(info.get("ID") or info.get("Name") or "") or None
            reads.append(DockerRead(path="/info", ok=True))
        else:
            server_err = ""
            if isinstance(info, dict) and isinstance(info.get("ServerErrors"), list) and info["ServerErrors"]:
                server_err = str(info["ServerErrors"][0])
            info = None
            reads.append(DockerRead(path="/info", ok=False, error=_short_error(err or server_err, f"exit {rc}")))

        # 3. Discover container IDs (unless explicitly targeted).
        target_ids: list[str] = []
        if containers is None:
            ps_args = ["ps", "-aq"] if all_containers else ["ps", "-q"]
            ps_path = "/containers/json?all=1" if all_containers else "/containers/json"
            rc, out, err = self._run(ps_args)
            if rc == 0:
                target_ids = [line.strip() for line in out.splitlines() if line.strip()]
                reads.append(DockerRead(path=ps_path, ok=True))
            else:
                reads.append(DockerRead(path=ps_path, ok=False, error=_short_error(err, f"exit {rc}")))
        else:
            target_ids = [str(c).strip() for c in containers if str(c).strip()]

        # 4. Inspect containers (`docker inspect`).
        inspected_containers: list[dict[str, Any]] = []
        if target_ids:
            rc, out, err = self._run(["inspect", *target_ids])
            parsed = _parse_json_list(out)
            if parsed is not None:
                inspected_containers = parsed
            if rc == 0 and parsed is not None:
                reads.append(DockerRead(path="/containers/{id}/json", ok=True))
            else:
                reads.append(DockerRead(path="/containers/{id}/json", ok=False, error=_short_error(err, f"exit {rc}")))

        # 5. Inspect referenced images (`docker image inspect`).
        image_refs: list[str] = []
        seen_images: set[str] = set()
        for ctr in inspected_containers:
            img_id = ctr.get("Image")
            if isinstance(img_id, str) and img_id and img_id not in seen_images:
                seen_images.add(img_id)
                image_refs.append(img_id)

        inspected_images: list[dict[str, Any]] = []
        if image_refs:
            rc, out, err = self._run(["image", "inspect", *image_refs])
            parsed_imgs = _parse_json_list(out)
            if parsed_imgs is not None:
                inspected_images = parsed_imgs
            if rc == 0 and parsed_imgs is not None:
                reads.append(DockerRead(path="/images/{id}/json", ok=True))
            else:
                reads.append(DockerRead(path="/images/{id}/json", ok=False, error=_short_error(err, f"exit {rc}")))

        # 6. Inspect referenced networks (`docker network inspect`).
        network_refs: list[str] = []
        seen_networks: set[str] = set()
        for ctr in inspected_containers:
            net_settings = ctr.get("NetworkSettings")
            if not isinstance(net_settings, dict):
                continue
            networks_map = net_settings.get("Networks")
            if not isinstance(networks_map, dict):
                continue
            for net_name, net_cfg in networks_map.items():
                ref = ""
                if isinstance(net_cfg, dict) and isinstance(net_cfg.get("NetworkID"), str) and net_cfg["NetworkID"]:
                    ref = net_cfg["NetworkID"]
                elif isinstance(net_name, str) and net_name:
                    ref = net_name
                if ref and ref not in seen_networks:
                    seen_networks.add(ref)
                    network_refs.append(ref)

        inspected_networks: list[dict[str, Any]] = []
        if network_refs:
            rc, out, err = self._run(["network", "inspect", *network_refs])
            parsed_nets = _parse_json_list(out)
            if parsed_nets is not None:
                inspected_networks = parsed_nets
            if rc == 0 and parsed_nets is not None:
                reads.append(DockerRead(path="/networks/{id}", ok=True))
            else:
                reads.append(DockerRead(path="/networks/{id}", ok=False, error=_short_error(err, f"exit {rc}")))

        return RawDockerSnapshot(
            observed_at=observed_at,
            host_id=host_id,
            version=version,
            info=info,
            containers=inspected_containers,
            images=inspected_images,
            networks=inspected_networks,
            reads=reads,
        )


def _container_matches_target(container: dict[str, Any], target: str) -> bool:
    want = target.strip().lstrip("/")
    if not want:
        return False
    cid = str(container.get("Id") or "")
    cname = str(container.get("Name") or "").lstrip("/")
    if want == cname or want == cid:
        return True
    if len(want) >= 6 and cid.startswith(want):
        return True
    return False


def _filter_snapshot_for_targets(
    snap: RawDockerSnapshot,
    targets: Sequence[str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    matched_containers = [c for c in snap.containers if any(_container_matches_target(c, t) for t in targets)]
    if not matched_containers:
        return [], [], []

    image_ids = {str(c.get("Image")) for c in matched_containers if c.get("Image")}
    image_names = {
        str((c.get("Config") or {}).get("Image"))
        for c in matched_containers
        if isinstance(c.get("Config"), dict) and (c.get("Config") or {}).get("Image")
    }
    matched_images = [
        img
        for img in snap.images
        if str(img.get("Id") or "") in image_ids or any(str(tag) in image_names for tag in (img.get("RepoTags") or []))
    ]

    net_ids: set[str] = set()
    net_names: set[str] = set()
    for c in matched_containers:
        networks_map = (c.get("NetworkSettings") or {}).get("Networks")
        if isinstance(networks_map, dict):
            for nname, ncfg in networks_map.items():
                net_names.add(str(nname))
                if isinstance(ncfg, dict) and ncfg.get("NetworkID"):
                    net_ids.add(str(ncfg["NetworkID"]))
    matched_networks = [
        net for net in snap.networks if str(net.get("Id") or "") in net_ids or str(net.get("Name") or "") in net_names
    ]
    return matched_containers, matched_images, matched_networks


def _coerce_read(read: DockerRead | dict[str, Any]) -> DockerRead:
    if isinstance(read, DockerRead):
        return read
    return DockerRead(**read)


def build_docker_stack_record(
    snapshots: RawDockerSnapshot | Sequence[RawDockerSnapshot],
    *,
    target_containers: Sequence[str] | None = None,
    out_of_band: Sequence[dict[str, Any]] | None = None,
    run_uid: str | None = None,
    run_eid: str | None = None,
    run_user: str | None = None,
    derived_from: list[str] | None = None,
    scrub: bool = True,
    policy: ScrubPolicy | None = None,
    salt: str | None = None,
) -> StackRecord:
    """Build (and by default scrub) a `StackRecord` from one or more Docker Engine snapshots.

    Raises `TargetUnresolvedError` when `target_containers` is given and matches nothing
    in the first snapshot.
    """
    snaps = [snapshots] if isinstance(snapshots, RawDockerSnapshot) else list(snapshots)
    if not snaps:
        raise ValueError("at least one Docker snapshot is required")

    target_list = [str(t) for t in target_containers] if target_containers is not None else None
    observations: list[DockerObservation] = []
    targets: list[dict[str, Any]] = []

    for index, snap in enumerate(snaps):
        if target_list is not None:
            containers, images, networks = _filter_snapshot_for_targets(snap, target_list)
            if index == 0:
                if not containers:
                    raise TargetUnresolvedError(
                        f"target containers {target_list!r} matched no container in the first Docker snapshot"
                    )
                targets = [docker_container_reference(c) for c in containers]
        else:
            containers = copy.deepcopy(snap.containers)
            images = copy.deepcopy(snap.images)
            networks = copy.deepcopy(snap.networks)

        observations.append(
            DockerObservation(
                time=snap.observed_at,
                version=copy.deepcopy(snap.version),
                info=copy.deepcopy(snap.info),
                containers=containers,
                images=images,
                networks=networks,
                reads=[_coerce_read(r) for r in snap.reads],
            )
        )

    first = snaps[0]
    host_id = first.host_id
    if not host_id and isinstance(first.info, dict):
        host_id = str(first.info.get("ID") or first.info.get("Name") or "") or None

    oob_entries = [OutOfBand(**entry) for entry in (out_of_band or [])]
    oob_dicts = [entry.model_dump(mode="json") for entry in oob_entries]
    scrub_policy = PolicyScrubber(policy).policy

    rec = StackRecord(
        kind="stack-record",
        version=StackRecord.VERSIONS[-1],
        run=Run(
            uid=run_uid or f"sr-{uuid.uuid4().hex[:12]}",
            eid=run_eid,
            cid=host_id,
            user=run_user,
            time=RunTime(start=observations[0].time, end=observations[-1].time),
        ),
        producer=Producer(name="stack-record", version=PACKAGE_VERSION),
        derived_from=derived_from,
        stack_hash=compute_stack_hash(
            out_of_band=oob_dicts,
            policy=scrub_policy,
            docker_observation=observations[0],
        ),
        anonymized=False,
        scrub_policy=ScrubPolicyRef(version=scrub_policy.policy_version, digest=scrub_policy.digest),
        docker=DockerSection(
            targets=targets,
            observations=observations,
        ),
        out_of_band=oob_entries,
    )
    if scrub:
        return rec.anonymize(policy=scrub_policy, salt=salt)
    return rec


@dataclass
class DockerCaptureSession:
    """Handle yielded by `with capture_docker(...) as session:`."""

    target_containers: list[str] | None = None
    all_containers: bool = False
    record: StackRecord | None = None
    snapshots: list[RawDockerSnapshot] = field(default_factory=list)
    out_of_band: list[dict[str, Any]] = field(default_factory=list)
    _reader: DockerReader | None = field(default=None, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def checkpoint(self) -> RawDockerSnapshot:
        """Read the Docker Engine now (thread-safe). Adds one observation to the record."""
        if self._reader is None:
            raise RuntimeError("DockerCaptureSession has no attached DockerReader")
        with self._lock:
            snap = self._reader.snapshot(
                containers=self.target_containers,
                all_containers=self.all_containers,
            )
            self.snapshots.append(snap)
            return snap

    def add_out_of_band(
        self,
        *,
        method: str,
        path: str,
        response: Any,
        target: dict[str, Any] | None = None,
    ) -> None:
        """Attach a verbatim response from an API outside the Docker Engine (e.g. `/server_info`)."""
        self.out_of_band.append({"target": target, "request": {"method": method, "path": path}, "response": response})


def capture_docker_once(
    *,
    containers: Sequence[str] | None = None,
    target_containers: Sequence[str] | None = None,
    all_containers: bool = False,
    host: str | None = None,
    context: str | None = None,
    reader: DockerReader | None = None,
    out_of_band: Sequence[dict[str, Any]] | None = None,
    run_uid: str | None = None,
    run_eid: str | None = None,
    run_user: str | None = None,
    derived_from: list[str] | None = None,
    scrub: bool = True,
    policy: ScrubPolicy | None = None,
    salt: str | None = None,
) -> StackRecord:
    """Single-function entrypoint for a point-in-time Docker Engine stack record."""
    effective_targets = (
        list(target_containers) if target_containers is not None else (list(containers) if containers is not None else None)
    )
    docker_reader = reader or DockerCliReader(host=host, context=context)
    snap = docker_reader.snapshot(containers=effective_targets, all_containers=all_containers)
    return build_docker_stack_record(
        snap,
        target_containers=effective_targets,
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
def capture_docker(
    *,
    containers: Sequence[str] | None = None,
    target_containers: Sequence[str] | None = None,
    all_containers: bool = False,
    host: str | None = None,
    context: str | None = None,
    reader: DockerReader | None = None,
    out_of_band: Sequence[dict[str, Any]] | None = None,
    run_uid: str | None = None,
    run_eid: str | None = None,
    run_user: str | None = None,
    derived_from: list[str] | None = None,
    scrub: bool = True,
    policy: ScrubPolicy | None = None,
    salt: str | None = None,
) -> Iterator[DockerCaptureSession]:
    """Read the Docker Engine before and after the body, and on every `session.checkpoint()`.

    Raises `TargetUnresolvedError` before the body runs when `target_containers` matches nothing.
    """
    effective_targets = (
        list(target_containers) if target_containers is not None else (list(containers) if containers is not None else None)
    )
    docker_reader = reader or DockerCliReader(host=host, context=context)
    session = DockerCaptureSession(
        target_containers=effective_targets,
        all_containers=all_containers,
        out_of_band=list(out_of_band or []),
        _reader=docker_reader,
    )
    first = session.checkpoint()
    if effective_targets is not None:
        matched, _, _ = _filter_snapshot_for_targets(first, effective_targets)
        if not matched:
            raise TargetUnresolvedError(
                f"target containers {effective_targets!r} matched no container in the first Docker snapshot"
            )

    try:
        yield session
    finally:
        session.checkpoint()
        session.record = build_docker_stack_record(
            session.snapshots,
            target_containers=effective_targets,
            out_of_band=session.out_of_band,
            run_uid=run_uid,
            run_eid=run_eid,
            run_user=run_user,
            derived_from=derived_from,
            scrub=scrub,
            policy=policy,
            salt=salt,
        )
