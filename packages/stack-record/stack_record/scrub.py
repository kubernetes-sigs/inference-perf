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

"""Data-driven, type-preserving projection of native Kubernetes objects for publication.

Policy rules load from a versioned YAML data file (default_scrub_policy.yaml) so Python
producers and JS/Go consumers (Prism, llm-d-lens) can enforce and audit the same policy.

What the projection guarantees about a published object:
- It never has a field the API did not return, a JSON type never changes, and a number
  never changes. A withheld value keeps its slot and holds a marker string.
- `metadata` and `status` are allowlists: only listed fields are copied.
- `spec` is copied field for field with the redaction rules applied, so that configuration
  the policy has never heard of is not lost. The cost is that an identity-bearing field no
  rule covers is published as written. `audit_serialized_json` catches known patterns only.
"""

from __future__ import annotations

import contextvars
import copy
import hashlib
import hmac
import json
import re
import secrets
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator, Literal, Protocol, runtime_checkable

import yaml

DEFAULT_POLICY_PATH = Path(__file__).parent / "policies" / "default_scrub_policy.yaml"

_NAMESPACE_ARG_FLAGS = frozenset({"--pool-namespace", "--poolnamespace", "--namespace"})
_POOL_NAME_ARG_FLAGS = frozenset({"--pool-name", "--poolname"})
_SHELL_ENV_REF_RE = re.compile(
    r"\$(?:\{([A-Za-z_][A-Za-z0-9_]*)(?:[:\-+?][^}]*)?\}|\(([A-Za-z_][A-Za-z0-9_]*)\)|([A-Za-z_][A-Za-z0-9_]*))"
)
_BLOCKED_REFERENCED_ENV_KEYS = frozenset(
    {
        "POD_NAME",
        "POD_IP",
        "POD_NAMESPACE",
        "HOST_IP",
        "NODE_NAME",
        "MY_POD_NAME",
        "MY_POD_IP",
        "MY_POD_NAMESPACE",
        "MY_NODE_NAME",
        "HOSTNAME",
        "NAMESPACE",
        "CLUSTER_NAME",
        "PROJECT_ID",
        "GCP_PROJECT",
        "GOOGLE_CLOUD_PROJECT",
    }
)


_DEFAULT_REDACTED_VALUE_FLAGS = (
    "--download-dir",
    "--gcs",
    "--s3",
    "--snapshot-location",
    "--ingress-allowed-spiffe-ids",
)
_DEFAULT_REDACTED_LOCATION_FLAGS = (
    "--model-path",
    "--lora-path",
)
_DEFAULT_NOISE_ANNOTATION_KEYS = (
    "kubectl.kubernetes.io/last-applied-configuration",
    "kubectl.kubernetes.io/restartedAt",
    "deployment.kubernetes.io/revision",
    "kubernetes.io/change-cause",
)
# Field names whose string values identify a cluster, host, account, or storage location.
# Used only when a policy file omits `redacted_identity_keys`, so that a partial policy
# cannot silently stop redacting them.
_DEFAULT_REDACTED_IDENTITY_KEYS = (
    "nodeName",
    "hostIP",
    "hostIPs",
    "podIP",
    "podIPs",
    "serviceAccountName",
    "serviceAccount",
    "providerID",
    "clusterIP",
    "clusterIPs",
    "externalIPs",
    "externalName",
    "loadBalancerIP",
    "bucketName",
    "volumeHandle",
)


@dataclass
class ScrubPolicy:
    """Loaded data-driven scrub and allowlist projection policy."""

    policy_version: str
    allowed_node_label_prefixes: tuple[str, ...]
    allowed_node_info_fields: tuple[str, ...]
    allowed_k8s_metadata_keys: frozenset[str]
    blocked_k8s_metadata_prefixes: tuple[str, ...]
    allowed_public_env_keys: frozenset[str]
    confidential_flag_tokens: tuple[str, ...]
    explicit_secret_key_substrings: tuple[str, ...]
    non_secret_token_metric_re: re.Pattern[str]
    allow_email_paths: tuple[str, ...]
    sensitive_patterns: tuple[tuple[str, re.Pattern[str], str], ...]
    public_node_label_values: dict[str, frozenset[str]]
    blocked_hardware_substrings: tuple[str, ...]
    allowed_configmap_yaml_kinds: frozenset[str] = field(default_factory=lambda: frozenset({"EndpointPickerConfig"}))
    allowed_public_env_prefixes: tuple[str, ...] = field(default_factory=tuple)
    blocked_public_env_keys: frozenset[str] = field(default_factory=frozenset)
    allowed_k8s_metadata_prefixes: tuple[str, ...] = field(default_factory=tuple)
    public_system_namespaces: frozenset[str] = field(default_factory=frozenset)
    allowed_event_reasons: frozenset[str] = field(default_factory=frozenset)
    allowed_storageclass_parameter_keys: frozenset[str] = field(default_factory=frozenset)
    public_metadata_key_prefixes: tuple[str, ...] = field(default_factory=tuple)
    redacted_identity_keys: frozenset[str] = field(default_factory=frozenset)
    allowed_status_fields: tuple[str, ...] = field(default_factory=tuple)
    noise_annotation_keys: frozenset[str] = field(default_factory=frozenset)
    config_file_flags: frozenset[str] = field(default_factory=frozenset)
    redacted_value_flags: tuple[str, ...] = field(default_factory=tuple)
    redacted_location_flags: tuple[str, ...] = field(default_factory=tuple)
    # Names of the sensitive_patterns whose replacement carries a per-record alias.
    aliased_pattern_names: frozenset[str] = field(default_factory=frozenset)
    # Label and annotation keys whose value is another object's name (key -> kind) or UID.
    object_name_metadata_keys: dict[str, str] = field(default_factory=dict)
    object_uid_metadata_keys: frozenset[str] = field(default_factory=frozenset)
    # Names that are Kubernetes or platform vocabulary and stay readable, per spec field.
    public_priority_class_names: frozenset[str] = field(default_factory=frozenset)
    public_scheduler_names: frozenset[str] = field(default_factory=frozenset)
    digest: str = ""

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> ScrubPolicy:
        patterns = tuple((p["name"], re.compile(p["regex"]), p["replacement"]) for p in raw.get("sensitive_patterns", []))
        return cls(
            policy_version=str(raw.get("policy_version", "0.1")),
            allowed_node_label_prefixes=tuple(raw.get("allowed_node_label_prefixes", [])),
            allowed_node_info_fields=tuple(raw.get("allowed_node_info_fields", [])),
            allowed_k8s_metadata_keys=frozenset(raw.get("allowed_k8s_metadata_keys", [])),
            blocked_k8s_metadata_prefixes=tuple(raw.get("blocked_k8s_metadata_prefixes", [])),
            allowed_public_env_keys=frozenset(raw.get("allowed_public_env_keys", [])),
            confidential_flag_tokens=tuple(t.lower() for t in raw.get("confidential_flag_tokens", [])),
            explicit_secret_key_substrings=tuple(s.lower() for s in raw.get("explicit_secret_key_substrings", [])),
            non_secret_token_metric_re=re.compile(
                raw.get("non_secret_token_metric_regex", r"tokenizer|tokens"), re.IGNORECASE
            ),
            allow_email_paths=tuple(raw.get("allow_email_paths", [])),
            sensitive_patterns=patterns,
            public_node_label_values={
                str(k): frozenset(str(x) for x in (v or [])) for k, v in (raw.get("public_node_label_values") or {}).items()
            },
            blocked_hardware_substrings=tuple(s.lower() for s in raw.get("blocked_hardware_substrings", [])),
            allowed_configmap_yaml_kinds=frozenset(raw.get("allowed_configmap_yaml_kinds", ["EndpointPickerConfig"])),
            allowed_public_env_prefixes=tuple(raw.get("allowed_public_env_prefixes", [])),
            blocked_public_env_keys=frozenset(raw.get("blocked_public_env_keys", [])),
            allowed_k8s_metadata_prefixes=tuple(raw.get("allowed_k8s_metadata_prefixes", [])),
            public_system_namespaces=frozenset(raw.get("public_system_namespaces", [])),
            allowed_event_reasons=frozenset(raw.get("allowed_event_reasons", [])),
            allowed_storageclass_parameter_keys=frozenset(raw.get("allowed_storageclass_parameter_keys", [])),
            public_metadata_key_prefixes=tuple(raw.get("public_metadata_key_prefixes", [])),
            redacted_identity_keys=frozenset(
                str(k).lower() for k in raw.get("redacted_identity_keys", _DEFAULT_REDACTED_IDENTITY_KEYS)
            ),
            allowed_status_fields=tuple(str(k) for k in raw.get("allowed_status_fields", [])),
            noise_annotation_keys=frozenset(raw.get("noise_annotation_keys", _DEFAULT_NOISE_ANNOTATION_KEYS)),
            config_file_flags=frozenset(str(f).lower() for f in raw.get("config_file_flags", _CONFIG_FILE_FLAGS)),
            # A policy file that omits this key must not silently stop redacting path flags.
            redacted_value_flags=tuple(str(f).lower() for f in raw.get("redacted_value_flags", _DEFAULT_REDACTED_VALUE_FLAGS)),
            redacted_location_flags=tuple(
                str(f).lower() for f in raw.get("redacted_location_flags", _DEFAULT_REDACTED_LOCATION_FLAGS)
            ),
            # Aliasing is opt-in per pattern, so a pattern added without the flag stays a constant marker.
            aliased_pattern_names=frozenset(
                str(p["name"]) for p in raw.get("sensitive_patterns", []) if p.get("alias") is True
            ),
            object_name_metadata_keys={str(k): str(v) for k, v in (raw.get("object_name_metadata_keys") or {}).items()},
            object_uid_metadata_keys=frozenset(str(k) for k in raw.get("object_uid_metadata_keys", [])),
            public_priority_class_names=frozenset(str(n) for n in raw.get("public_priority_class_names", [])),
            public_scheduler_names=frozenset(str(n) for n in raw.get("public_scheduler_names", [])),
            digest="sha256:"
            + hashlib.sha256(json.dumps(raw, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")).hexdigest(),
        )

    @classmethod
    def load(cls, path: Path | str | None = None) -> ScrubPolicy:
        target = Path(path) if path is not None else DEFAULT_POLICY_PATH
        raw = yaml.safe_load(target.read_text(encoding="utf-8"))
        return cls.from_dict(raw)


@dataclass
class ScrubStats:
    """Internal counters collected during a scrub pass (never part of the record)."""

    redaction_counts: dict[str, int] = field(default_factory=dict)
    dropped_fields_count: int = 0
    dropped_objects_count: int = 0
    redacted_env_keys: set[str] = field(default_factory=set)

    def record_redaction(self, category: str, count: int = 1) -> None:
        if count > 0:
            self.redaction_counts[category] = self.redaction_counts.get(category, 0) + count


# A Kubernetes DNS name inside a string: `[<hostname>.]<service>.<namespace>.svc[.<domain>]` or
# `<address>.<namespace>.pod[.<domain>]` (the forms the cluster DNS specification defines).
_K8S_DNS_RE = re.compile(
    r"(?<![A-Za-z0-9.\-])"
    r"(?P<labels>(?:[a-z0-9](?:[a-z0-9\-]*[a-z0-9])?\.){2,})"
    r"(?P<zone>svc|pod)"
    r"(?P<domain>(?:\.[a-z0-9](?:[a-z0-9\-]*[a-z0-9])?)*)"
    r"(?![A-Za-z0-9\-])"
)
# The default cluster domain. Any other domain is site-specific and is pseudonymized.
_DEFAULT_CLUSTER_DOMAIN = ".cluster.local"


@dataclass
class IdentityMap:
    """Per-record keyed pseudonym map that preserves cross-object references."""

    salt: str
    namespaces: dict[str, str] = field(default_factory=dict)
    resources_by_kind_name: dict[tuple[str, str], str] = field(default_factory=dict)
    public_namespaces: frozenset[str] = field(default_factory=frozenset)

    @classmethod
    def from_k8s_objects(
        cls,
        objects: list[dict[str, Any]],
        salt: str,
        *,
        nodes: list[dict[str, Any]] | None = None,
        public_namespaces: frozenset[str] = frozenset(),
    ) -> IdentityMap:
        namespaces: dict[str, str] = {}
        resources: dict[tuple[str, str], str] = {}
        for obj in list(objects) + list(nodes or []):
            if not isinstance(obj, dict):
                continue
            kind = str(obj.get("kind") or "").lower() or "obj"
            meta = obj.get("metadata") or {}
            if not isinstance(meta, dict):
                continue
            ns = str(meta.get("namespace") or "")
            name = str(meta.get("name") or "")
            if ns and ns not in namespaces and ns not in public_namespaces:
                namespaces[ns] = pseudonymize("ns", ns, salt)
            if name and (kind, name) not in resources:
                resources[(kind, name)] = pseudonymize(kind, name, salt)
            # Also register Pod.spec.nodeName so colocation pseudonyms stay consistent even when Nodes were 403.
            if kind == "pod":
                nname = str((obj.get("spec") or {}).get("nodeName") or "")
                if nname and ("node", nname) not in resources:
                    resources[("node", nname)] = pseudonymize("node", nname, salt)

        return cls(
            salt=salt,
            namespaces=namespaces,
            resources_by_kind_name=resources,
            public_namespaces=public_namespaces,
        )

    def pseudonymize_namespace(self, ns: str) -> str:
        if ns in self.public_namespaces:
            return ns
        if ns in self.namespaces:
            return self.namespaces[ns]
        mapped = pseudonymize("ns", ns, self.salt)
        self.namespaces[ns] = mapped
        return mapped

    def pseudonymize_resource(self, kind: str, name: str) -> str:
        lk = (kind or "obj").lower()
        key = (lk, name)
        if key in self.resources_by_kind_name:
            return self.resources_by_kind_name[key]
        mapped = pseudonymize(lk, name, self.salt)
        self.resources_by_kind_name[key] = mapped
        return mapped

    def substitute_service_dns(self, text: str, *, stats: ScrubStats | None = None) -> str:
        """Rewrite Kubernetes DNS names (`<service>.<namespace>.svc...`) inside a string.

        Each label becomes the pseudonym the named object carries elsewhere in the record,
        so a flag that points at a Service can still be matched to that Service. Nothing
        else in the string is touched. A namespace or object name that merely appears as a
        word is left alone: replacing every occurrence of a namespace called `vllm` would
        turn the image `vllm/vllm-openai` into `ns-1a2b/ns-1a2b-openai`, which corrupts the
        value and tells the reader what the namespace is called.
        """
        if not text or (".svc" not in text and ".pod" not in text):
            return text
        count = 0

        def _repl(match: re.Match[str]) -> str:
            nonlocal count
            labels = match.group("labels").rstrip(".").split(".")
            namespace = labels[-1]
            if namespace in self.public_namespaces:
                return match.group(0)
            count += 1
            out: list[str] = []
            if match.group("zone") == "svc":
                # `<hostname>.<service>.<namespace>.svc` names one Pod behind a headless Service.
                out.extend(self.pseudonymize_resource("Pod", host) for host in labels[:-2])
                out.append(self.pseudonymize_resource("Service", labels[-2]))
            else:
                out.extend(pseudonymize("host", host, self.salt) for host in labels[:-1])
            out.append(self.pseudonymize_namespace(namespace))
            domain = match.group("domain")
            if domain and domain != _DEFAULT_CLUSTER_DOMAIN:
                domain = "." + pseudonymize("domain", domain[1:], self.salt)
            return ".".join(out) + "." + match.group("zone") + domain

        out_text = _K8S_DNS_RE.sub(_repl, text)
        if stats and count:
            stats.record_redaction("service_dns_name", count)
        return out_text


def find_mounted_configmap_refs(objects: list[dict[str, Any]]) -> set[tuple[str, str]]:
    """Return {(namespace, configmap_name)} referenced by any non-ConfigMap K8s object."""
    mounted: set[tuple[str, str]] = set()

    def _walk(node: Any, ns: str) -> None:
        if isinstance(node, dict):
            for key in ("configMap", "configMapRef", "configMapKeyRef"):
                ref = node.get(key)
                if isinstance(ref, dict) and ref.get("name"):
                    cm_name = str(ref["name"])
                    if cm_name != "kube-root-ca.crt":
                        mounted.add((ns, cm_name))
            for val in node.values():
                _walk(val, ns)
        elif isinstance(node, list):
            for item in node:
                _walk(item, ns)

    for obj in objects:
        if not isinstance(obj, dict) or obj.get("kind") == "ConfigMap":
            continue
        ns = str((obj.get("metadata") or {}).get("namespace") or "")
        _walk(obj.get("spec"), ns)
    return mounted


def is_configmap_mounted(obj: dict[str, Any], mounted_refs: set[tuple[str, str]]) -> bool:
    if obj.get("kind") != "ConfigMap":
        return False
    meta = obj.get("metadata") or {}
    name = str(meta.get("name") or "")
    ns = str(meta.get("namespace") or "")
    if not name or name == "kube-root-ca.crt":
        return False
    return (ns, name) in mounted_refs or ("", name) in mounted_refs


def parse_allowlisted_configmap_yaml(
    raw_value: Any,
    allowed_kinds: frozenset[str],
) -> list[dict[str, Any]] | None:
    """Parse a ConfigMap YAML string iff every non-empty document has an allowlisted `kind`."""
    if not isinstance(raw_value, str) or not allowed_kinds or "kind" not in raw_value:
        return None
    try:
        docs = [d for d in yaml.safe_load_all(raw_value) if d is not None]
    except yaml.YAMLError:
        return None
    if not docs:
        return None
    if all(isinstance(d, dict) and str(d.get("kind") or "") in allowed_kinds for d in docs):
        return docs
    return None


_CONFIG_FILE_FLAGS = frozenset(
    {
        "--config",
        "--config-file",
        "--config-path",
        "--configfile",
        "--config-file-path",
        "--extra-engine-args-file",
        "--engine-config",
    }
)


def parse_structured_config_payload(raw_value: Any) -> dict[str, Any] | list[Any] | None:
    """Parse a mounted engine --config YAML/JSON payload (stripping comments, rejecting shell scripts)."""
    if not isinstance(raw_value, str):
        return None
    stripped = raw_value.strip()
    if not stripped or stripped.startswith("#!"):
        return None
    try:
        parsed = yaml.safe_load(raw_value)
    except yaml.YAMLError:
        return None
    if isinstance(parsed, dict) and parsed:
        # Reject single-key wrapper or obviously non-config blobs; accept standard key-value configs.
        return parsed
    return None


def _extract_config_flag_paths(
    command: list[Any],
    args: list[Any],
    config_file_flags: frozenset[str] | None = None,
) -> list[str]:
    """Extract file paths referenced via --config / --config-file flags from container command+args."""
    import shlex

    raw_tokens = [str(x) for x in (command or [])] + [str(x) for x in (args or [])]
    tokens: list[str] = []
    i = 0
    while i < len(raw_tokens):
        tok = raw_tokens[i]
        if tok in ("-c", "-lc") and i + 1 < len(raw_tokens):
            script = raw_tokens[i + 1].replace("\\\n", " ")
            try:
                tokens.extend(shlex.split(script))
            except ValueError:
                tokens.extend(script.split())
            i += 2
            continue
        tokens.append(tok)
        i += 1

    cfg_flags = config_file_flags or _CONFIG_FILE_FLAGS
    paths: list[str] = []
    j = 0
    while j < len(tokens):
        tok = tokens[j]
        if "=" in tok:
            flag, val = tok.split("=", 1)
            if flag.lower() in cfg_flags and val.startswith("/"):
                paths.append(val)
            j += 1
            continue
        if tok.lower() in cfg_flags and j + 1 < len(tokens):
            nxt = tokens[j + 1]
            if nxt.startswith("/"):
                paths.append(nxt)
            j += 2
            continue
        j += 1
    return paths


def _iter_pod_specs(obj: dict[str, Any]) -> list[dict[str, Any]]:
    """Return all PodSpec dicts within a Pod, Deployment, LWS, or CRD object."""
    specs: list[dict[str, Any]] = []
    if obj.get("kind") == "Pod" and isinstance(obj.get("spec"), dict):
        specs.append(obj["spec"])
        return specs

    def _walk(node: Any) -> None:
        if isinstance(node, dict):
            if "containers" in node and isinstance(node.get("containers"), list):
                specs.append(node)
                return
            for v in node.values():
                _walk(v)
        elif isinstance(node, list):
            for item in node:
                _walk(item)

    _walk(obj.get("spec"))
    return specs


def find_config_flag_configmap_keys(
    objects: list[dict[str, Any]],
    config_file_flags: frozenset[str] | None = None,
) -> set[tuple[str, str, str]]:
    """Trace --config <path> flags on containers through volumeMounts -> volumes[].configMap.

    Returns {(namespace, configmap_name, data_key)} for ConfigMap keys explicitly passed
    as config files to serving/router containers (e.g. vLLM `--config /etc/vllm/config.yaml`).
    """
    refs: set[tuple[str, str, str]] = set()
    for obj in objects:
        if not isinstance(obj, dict) or obj.get("kind") == "ConfigMap":
            continue
        ns = str((obj.get("metadata") or {}).get("namespace") or "")
        for pspec in _iter_pod_specs(obj):
            # Map volume name -> (configmap_name, {mount_rel_path: data_key}).
            vol_cm_map: dict[str, tuple[str, dict[str, str]]] = {}
            for vol in pspec.get("volumes") or []:
                if not isinstance(vol, dict) or not vol.get("name"):
                    continue
                vname = str(vol["name"])
                cm_sources: list[dict[str, Any]] = []
                if isinstance(vol.get("configMap"), dict):
                    cm_sources.append(vol["configMap"])
                proj = vol.get("projected")
                if isinstance(proj, dict):
                    for src in proj.get("sources") or []:
                        if isinstance(src, dict) and isinstance(src.get("configMap"), dict):
                            cm_sources.append(src["configMap"])
                for cm in cm_sources:
                    cm_name = str(cm.get("name") or "")
                    if not cm_name or cm_name == "kube-root-ca.crt":
                        continue
                    item_map: dict[str, str] = {}
                    for it in cm.get("items") or []:
                        if isinstance(it, dict) and it.get("key"):
                            rel = str(it.get("path") or it["key"]).lstrip("/")
                            item_map[rel] = str(it["key"])
                    vol_cm_map[vname] = (cm_name, item_map)

            if not vol_cm_map:
                continue

            containers = list(pspec.get("containers") or []) + list(pspec.get("initContainers") or [])
            for c in containers:
                if not isinstance(c, dict):
                    continue
                cfg_paths = _extract_config_flag_paths(c.get("command") or [], c.get("args") or [], config_file_flags)
                if not cfg_paths:
                    continue
                mounts = [m for m in (c.get("volumeMounts") or []) if isinstance(m, dict)]
                for cfg_path in cfg_paths:
                    norm_cfg = cfg_path.rstrip("/")
                    for vm in mounts:
                        vname = str(vm.get("name") or "")
                        if vname not in vol_cm_map:
                            continue
                        mpath = str(vm.get("mountPath") or "").rstrip("/")
                        if not mpath:
                            continue
                        cm_name, item_map = vol_cm_map[vname]
                        sub_path = str(vm.get("subPath") or "").lstrip("/")
                        if norm_cfg == mpath and sub_path:
                            key = item_map.get(sub_path, sub_path)
                            refs.add((ns, cm_name, key))
                        elif norm_cfg.startswith(mpath + "/"):
                            rel = norm_cfg[len(mpath) + 1 :]
                            key = item_map.get(rel, rel)
                            refs.add((ns, cm_name, key))
    return refs


def find_env_configmap_keys(
    objects: list[dict[str, Any]],
) -> tuple[dict[tuple[str, str, str], set[str]], dict[tuple[str, str], set[str]]]:
    """Trace ConfigMaps that containers consume as environment variables.

    Returns two maps:
    - {(namespace, configmap_name, data_key): {variable names}} from `env[].valueFrom.configMapKeyRef`;
    - {(namespace, configmap_name): {prefixes}} from `envFrom[].configMapRef`, where every data
      key K becomes the variable `prefix + K`.
    """
    env_keys: dict[tuple[str, str, str], set[str]] = {}
    env_prefixes: dict[tuple[str, str], set[str]] = {}
    for obj in objects:
        if not isinstance(obj, dict) or obj.get("kind") == "ConfigMap":
            continue
        ns = str((obj.get("metadata") or {}).get("namespace") or "")
        for pspec in _iter_pod_specs(obj):
            for c_key in ("containers", "initContainers", "ephemeralContainers"):
                for c in pspec.get(c_key) or []:
                    if not isinstance(c, dict):
                        continue
                    for src in c.get("envFrom") or []:
                        ref = src.get("configMapRef") if isinstance(src, dict) else None
                        if isinstance(ref, dict) and ref.get("name"):
                            env_prefixes.setdefault((ns, str(ref["name"])), set()).add(str(src.get("prefix") or ""))
                    for env in c.get("env") or []:
                        if not isinstance(env, dict) or not env.get("name"):
                            continue
                        value_from = env.get("valueFrom")
                        ref = value_from.get("configMapKeyRef") if isinstance(value_from, dict) else None
                        if isinstance(ref, dict) and ref.get("name") and ref.get("key"):
                            env_keys.setdefault((ns, str(ref["name"]), str(ref["key"])), set()).add(str(env["name"]))
    return env_keys, env_prefixes


@dataclass
class ConfigMapUsage:
    """How the captured workloads consume ConfigMaps. Decides what a published ConfigMap shows."""

    # (namespace, name) of every ConfigMap some captured object references.
    mounted: set[tuple[str, str]] = field(default_factory=set)
    # (namespace, name, data key) passed to a container as a config-file flag.
    config_flag_keys: set[tuple[str, str, str]] = field(default_factory=set)
    # (namespace, name, data key) -> environment variable names it is injected as.
    env_keys: dict[tuple[str, str, str], set[str]] = field(default_factory=dict)
    # (namespace, name) -> prefixes of `envFrom` references to the whole ConfigMap.
    env_prefixes: dict[tuple[str, str], set[str]] = field(default_factory=dict)

    @classmethod
    def from_objects(
        cls,
        objects: list[dict[str, Any]],
        config_file_flags: frozenset[str] | None = None,
    ) -> ConfigMapUsage:
        env_keys, env_prefixes = find_env_configmap_keys(objects)
        return cls(
            mounted=find_mounted_configmap_refs(objects),
            config_flag_keys=find_config_flag_configmap_keys(objects, config_file_flags),
            env_keys=env_keys,
            env_prefixes=env_prefixes,
        )

    def is_config_file(self, namespace: str, name: str, key: str) -> bool:
        return (namespace, name, key) in self.config_flag_keys or ("", name, key) in self.config_flag_keys

    def env_names_for(self, namespace: str, name: str, key: str) -> set[str]:
        """Environment variable names under which containers see this ConfigMap key."""
        names: set[str] = set()
        for scope in {namespace, ""}:
            names |= self.env_keys.get((scope, name, key), set())
            names |= {prefix + key for prefix in self.env_prefixes.get((scope, name), set())}
        return names


@runtime_checkable
class Scrubber(Protocol):
    """Pluggable scrubber interface for records and run bundles."""

    policy: ScrubPolicy

    def scrub_string(self, value: str, *, field_path: str = "", stats: ScrubStats | None = None) -> str: ...

    def project_k8s_node(self, node: dict[str, Any], *, stats: ScrubStats | None = None) -> dict[str, Any]: ...

    def project_k8s_object(
        self,
        obj: dict[str, Any],
        *,
        salt: str,
        stats: ScrubStats | None = None,
    ) -> dict[str, Any] | None: ...


def generate_run_salt() -> str:
    """Random 256-bit key for one record's pseudonyms and aliases.

    The key exists only in the memory of the process that builds the record. It is never
    written to the record or to a log. Once that process exits, no alias can be traced back
    to the value it stands for, and aliases from two records cannot be compared.
    """
    return secrets.token_hex(32)


# Sentinel key used only to compute stack_hash. Under it every identity collapses to a
# constant per-kind token and every withheld value collapses to a constant marker, so the
# hash input is exact (no regex guessing at which strings are pseudonyms) and key-free.
CANONICAL_SALT = "\x00stack-record-canonical"

# Hex characters kept from each keyed digest (48 bits). Aliases are only ever compared inside
# one record: among 10,000 distinct values the chance that any two share an alias is 2e-7.
ALIAS_HEX_CHARS = 12

# Written in place of a whole withheld value, and of a withheld label, annotation, or taint
# key. Both forms are valid under the Kubernetes label grammar, so a scrubbed selector still
# parses with standard libraries and still matches the scrubbed labels it selected.
WITHHELD_VALUE = "REDACTED_VALUE"
WITHHELD_KEY = "REDACTED_KEY"
_WITHHELD_RE = re.compile(rf"(?:{WITHHELD_VALUE}|{WITHHELD_KEY})(?:\.[0-9a-f]{{1,64}})?")

# Scope shared by identifiers (addresses, URLs, bucket URIs, account names, paths). The same
# identifier gets the same alias wherever it appears in a record, including inside text.
IDENTIFIER_SCOPE = ("identifier",)


class AliasRegistry:
    """Guarantees that two different inputs never share an alias inside one record.

    A truncated digest can collide. A collision would make the record state that two
    different values are equal, so when one occurs the later input gets a longer digest.
    """

    def __init__(self) -> None:
        self._alias_by_message: dict[bytes, str] = {}
        self._message_by_alias: dict[str, bytes] = {}
        self.collisions = 0

    def assign(self, message: bytes, full_digest: str) -> str:
        known = self._alias_by_message.get(message)
        if known is not None:
            return known
        length = ALIAS_HEX_CHARS
        while length < len(full_digest) and full_digest[:length] in self._message_by_alias:
            length += 4
        if length != ALIAS_HEX_CHARS:
            self.collisions += 1
        alias = full_digest[:length]
        self._alias_by_message[message] = alias
        self._message_by_alias[alias] = message
        return alias


_ALIAS_REGISTRY: contextvars.ContextVar[AliasRegistry | None] = contextvars.ContextVar(
    "stack_record_alias_registry", default=None
)


@contextmanager
def alias_scope() -> Iterator[AliasRegistry]:
    """Every alias computed inside the block is checked against the others for collisions."""
    registry = AliasRegistry()
    token = _ALIAS_REGISTRY.set(registry)
    try:
        yield registry
    finally:
        _ALIAS_REGISTRY.reset(token)


def _keyed_digest(salt: str, *parts: str) -> str:
    """HMAC-SHA256 under the per-record key, truncated to `ALIAS_HEX_CHARS`.

    Each part is length-prefixed, so two different lists of parts never produce the same
    message (a key string can never be mistaken for a value string, or one scope for another).
    """
    message = b"".join(len(p.encode("utf-8")).to_bytes(4, "big") + p.encode("utf-8") for p in parts)
    digest = hmac.new(salt.encode("utf-8"), message, hashlib.sha256).hexdigest()
    registry = _ALIAS_REGISTRY.get()
    if registry is None:
        return digest[:ALIAS_HEX_CHARS]
    return registry.assign(message, digest)


def pseudonymize(prefix: str, raw_value: str, salt: str) -> str:
    """Per-record pseudonym of an object name, namespace, UID, or hostname: `<prefix>-<alias>`."""
    if salt == CANONICAL_SALT:
        return f"<{prefix}>"
    return f"{prefix}-{_keyed_digest(salt, 'name', prefix, raw_value)}"


def withheld_token(raw_value: str, salt: str | None, *, scope: tuple[str, ...] = ()) -> str:
    """Alias written into the native value slot when policy withholds a non-secret value.

    The alias is a keyed function of the scope and the value. Callers pass the key the value
    sits under as the scope (the label key, the environment variable name), so that:

    - the same value under the same key gets the same alias everywhere in the record. A
      selector term stays equal to the label it selects, and a toleration to its taint;
    - the same value under two different keys gets two unrelated aliases. Learning what one
      alias stands for (a key whose value is publicly known to be "true") therefore says
      nothing about any other key.

    An alias cannot be compared across records and cannot be confirmed by guessing the value,
    because the key it is computed under is never published.
    """
    if raw_value == "":
        return ""
    if not salt or salt == CANONICAL_SALT:
        return WITHHELD_VALUE
    return f"{WITHHELD_VALUE}.{_keyed_digest(salt, 'value', *scope, raw_value)}"


def withheld_key(raw_key: str, salt: str | None) -> str:
    """Alias of a label, annotation, or taint key that the policy withholds.

    Keys have their own domain: a key and a value that happen to be the same string never
    share an alias.
    """
    if not salt or salt == CANONICAL_SALT:
        return WITHHELD_KEY
    return f"{WITHHELD_KEY}.{_keyed_digest(salt, 'key', raw_key)}"


def alias_marker(
    marker: str,
    raw_value: str,
    salt: str | None,
    *,
    scope: tuple[str, ...] = IDENTIFIER_SCOPE,
) -> str:
    """`<MARKER:alias>` for a withheld identifier, or `<MARKER>` when no key is available."""
    if not salt or salt == CANONICAL_SALT:
        return f"<{marker}>"
    return f"<{marker}:{_keyed_digest(salt, 'value', *scope, raw_value)}>"


def is_withheld_token(value: Any) -> bool:
    """True for the alias of a withheld value or of a withheld key."""
    return isinstance(value, str) and _WITHHELD_RE.fullmatch(value) is not None


# Inline `--flag value` / `--flag=value` pairs inside shell snippets (e.g. `sh -c "..."`).
_INLINE_FLAG_RE = re.compile(
    r"(?P<flag>(?<![A-Za-z0-9_])--?[A-Za-z][A-Za-z0-9_.\-]*)"
    r"(?:(?P<eq>=)(?P<v1>\"[^\"]*\"|'[^']*'|[^\s\"']*)"
    r"|(?P<sp>\s+)(?P<v2>\"[^\"]*\"|'[^']*'|[^\s\"'\-][^\s\"']*))"
)


def _iter_json_strings(node: Any) -> list[str]:
    """Extract all unescaped string leaves (keys and values) from a parsed JSON tree."""
    out: list[str] = []
    stack: list[Any] = [node]
    while stack:
        cur = stack.pop()
        if isinstance(cur, str):
            out.append(cur)
        elif isinstance(cur, dict):
            for k, v in cur.items():
                if isinstance(k, str):
                    out.append(k)
                stack.append(v)
        elif isinstance(cur, list):
            stack.extend(cur)
    return out


# Sentinel returned by redaction helpers when a value must be omitted rather than replaced.
_OMIT = object()

# core/v1 Service: "None" marks a headless Service and "" means "allocate one". Neither is an address.
_CLUSTER_IP_SENTINELS = frozenset({"None", ""})

# Field names whose value is an object reference ({kind?, name, namespace?}), mapped to the
# kind assumed when the reference does not state one. Any other `*Ref` / `*Refs` field that
# carries a `name` is pseudonymized too, under a kind derived from the field name.
_OBJECT_REF_DEFAULT_KINDS = {
    "configmap": "ConfigMap",
    "configmapref": "ConfigMap",
    "configmapkeyref": "ConfigMap",
    "scaletargetref": "Deployment",
    "dgdref": "DynamoGraphDeployment",
    "endpointpickerref": "Service",
    "sandboxtemplateref": "SandboxTemplate",
    "warmpoolref": "SandboxWarmPool",
    "datasource": "PersistentVolumeClaim",
    "datasourceref": "PersistentVolumeClaim",
    "backendrefs": "Service",
    "parentrefs": "Gateway",
    "certificaterefs": "Secret",
}

# Field names whose string value is the name of another object, mapped to that object's kind.
_NAME_REF_KINDS = {
    "claimname": "PersistentVolumeClaim",
    "resourceclaimname": "ResourceClaim",
    "resourceclaimtemplatename": "ResourceClaimTemplate",
    "volumename": "PersistentVolume",
    "servicename": "Service",
    "serviceaccountname": "ServiceAccount",
    "serviceaccount": "ServiceAccount",
}


def _derive_ref_kind(field_name: str) -> str:
    """`sandboxTemplateRef` -> `SandboxTemplate`. Used only when a reference names no kind."""
    base = re.sub(r"(?i)refs?$", "", field_name) or "obj"
    return base[0].upper() + base[1:]


class PolicyScrubber:
    """Default data-driven scrubber implementing fail-closed allowlist projection."""

    def __init__(self, policy: ScrubPolicy | None = None):
        self.policy = policy or ScrubPolicy.load()

    def is_email_allowed_at_path(self, field_path: str) -> bool:
        if not field_path:
            return False
        norm = re.sub(r"\[\d+\]", "", field_path)
        for allowed in self.policy.allow_email_paths:
            if norm == allowed or norm.startswith(f"{allowed}.") or norm.endswith(f".{allowed}") or f".{allowed}." in norm:
                return True
        return False

    def is_allowed_public_env_key(self, env_name: str) -> bool:
        """True if env_name is explicitly allowlisted or matches a safe engine prefix (and is not blocked or secret)."""
        if not env_name or self.is_secret_key(env_name):
            return False
        if env_name in self.policy.blocked_public_env_keys:
            return False
        if env_name in self.policy.allowed_public_env_keys:
            return True
        return any(env_name.startswith(prefix) for prefix in self.policy.allowed_public_env_prefixes)

    def extract_referenced_env_vars(
        self,
        command: Any,
        args: Any,
        *,
        env_values: dict[str, str] | None = None,
    ) -> frozenset[str]:
        """Return safe env var names referenced via `$VAR`, `${VAR}`, or `$(VAR)` in command/args.

        Scrubs a copy of command/args first so variables passed to secret or redacted flags
        (`--api-key`, `--download-dir`, `--namespace`, etc.) are never retained. Also excludes
        secret keys, blocked identity keys, and values that look like local filesystem paths or URIs.
        """
        texts: list[str] = []
        if isinstance(command, list) and all(isinstance(x, str) for x in command):
            texts.extend(self.scrub_shell_text(x) for x in command)
        if isinstance(args, list) and all(isinstance(x, str) for x in args):
            texts.extend(self.scrub_args_list(args))
        if not texts:
            return frozenset()

        found: set[str] = set()
        for text in texts:
            for match in _SHELL_ENV_REF_RE.finditer(text):
                name = match.group(1) or match.group(2) or match.group(3)
                if not name:
                    continue
                if (
                    self.is_secret_key(name)
                    or name in self.policy.blocked_public_env_keys
                    or name in _BLOCKED_REFERENCED_ENV_KEYS
                    or name.lower() in self.policy.redacted_identity_keys
                ):
                    continue
                if env_values is not None and name in env_values and self._looks_like_location(env_values[name]):
                    continue
                found.add(name)
        return frozenset(found)

    def is_secret_key(self, key: str) -> bool:
        if not key:
            return False
        # Hyphens and dots normalize to underscores so `--api-key`, `api-key:` and `apiKey`
        # all match the `api_key` policy entry.
        norm = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", key).lower().replace("-", "_").replace(".", "_")
        if any(sub in norm for sub in self.policy.explicit_secret_key_substrings):
            return True
        if re.search(r"(?:^|_|-)(?:token)(?:$|_|-)", norm):
            if not self.policy.non_secret_token_metric_re.search(norm):
                return True
        return False

    def strip_confidential_flags(self, text: str, *, stats: ScrubStats | None = None) -> str:
        out = text
        for tok in self.policy.confidential_flag_tokens:
            # Strip both --flag=val and --flag val forms inside strings (e.g. LIBTPU_INIT_ARGS).
            pat_eq = re.compile(rf"(?:--|-)?{re.escape(tok)}=[^\s'\"`,;]+", re.IGNORECASE)
            out, n1 = pat_eq.subn("<REDACTED_CONFIDENTIAL_FLAG>", out)
            pat_sp = re.compile(rf"(?:--|-)?{re.escape(tok)}(?:\s+[^\s'\"`,;]+)?", re.IGNORECASE)
            out, n2 = pat_sp.subn("<REDACTED_CONFIDENTIAL_FLAG>", out)
            if stats and (n1 + n2):
                stats.record_redaction("confidential_flag", n1 + n2)
        return out

    def scrub_string(
        self,
        value: str,
        *,
        field_path: str = "",
        identity_map: IdentityMap | None = None,
        stats: ScrubStats | None = None,
        salt: str | None = None,
    ) -> str:
        out = self.strip_confidential_flags(value, stats=stats)
        allow_email = self.is_email_allowed_at_path(field_path)
        alias_salt = identity_map.salt if identity_map is not None else salt
        if alias_salt == CANONICAL_SALT:
            alias_salt = None
        for name, pat, repl in self.policy.sensitive_patterns:
            if name == "email" and allow_email:
                continue
            if alias_salt and name in self.policy.aliased_pattern_names:
                # An identifier (address, URL, bucket, account): the marker carries an alias,
                # so two occurrences of the same identifier can be recognised as the same.
                n = 0

                def _alias(match: re.Match[str], _repl: str = repl, _salt: str = alias_salt) -> str:
                    nonlocal n
                    n += 1
                    digest = _keyed_digest(_salt, "value", *IDENTIFIER_SCOPE, match.group(0))
                    return match.expand(_repl).replace(">", f":{digest}>", 1)

                out = pat.sub(_alias, out)
            else:
                out, n = pat.subn(repl, out)
            if stats and n:
                stats.record_redaction(name, n)
        if identity_map is not None:
            out = identity_map.substitute_service_dns(out, stats=stats)
        return out

    def _redacted_arg(self, flag: str, value: str, salt: str | None) -> str:
        """Marker for a withheld flag value.

        A secret gets a constant marker: nothing derived from a secret is ever written. A
        location or identity gets an identifier alias, so two containers that pass the same
        path can be seen to do so.
        """
        if self.is_secret_key(flag.lstrip("-")):
            return "<REDACTED_ARG>"
        return alias_marker("REDACTED_ARG", value.strip().strip("'\""), salt)

    @staticmethod
    def _looks_like_location(value: str) -> bool:
        """True for a filesystem path or URI (as opposed to, say, a Hugging Face model id)."""
        v = value.strip().strip("'\"")
        return v.startswith(("/", "./", "../", "~")) or "://" in v

    def _is_location_flag(self, flag: str) -> bool:
        flag_low = flag.lower()
        return any(k in flag_low for k in self.policy.redacted_location_flags)

    def _is_value_redacted_flag(self, flag: str, value: str | None = None) -> bool:
        """Whether the value of `flag` is withheld.

        Secret-named flags and `redacted_value_flags` always are. `redacted_location_flags`
        are withheld only when the value is a path or URI; when the value is not known yet
        (`value is None`) the answer is True so the caller can decide once it sees it.
        """
        flag_low = flag.lower()
        if self.is_secret_key(flag.lstrip("-")) or any(k in flag_low for k in self.policy.redacted_value_flags):
            return True
        if self._is_location_flag(flag):
            return value is None or self._looks_like_location(value)
        return False

    def scrub_shell_text(
        self,
        text: str,
        *,
        identity_map: IdentityMap | None = None,
        stats: ScrubStats | None = None,
    ) -> str:
        """Scrub a free-text shell snippet while leaving every other character verbatim.

        Only the value following a secret or path flag is replaced, so user-set flags such as
        `--tensor-parallel-size 4` inside `sh -c "..."` stay exactly as the user wrote them.
        """

        alias_salt = identity_map.salt if identity_map is not None else None

        def _repl(match: re.Match[str]) -> str:
            flag = match.group("flag")
            flag_low = flag.lower()
            value = match.group("v1") if match.group("eq") else match.group("v2")
            sep = "=" if match.group("eq") else match.group("sp")
            if flag_low in _NAMESPACE_ARG_FLAGS:
                if identity_map is not None:
                    if stats:
                        stats.record_redaction("namespace_ref", 1)
                    return f"{flag}{sep}{identity_map.pseudonymize_namespace(value or '')}"
                if stats:
                    stats.record_redaction("identity_field", 1)
                return f"{flag}{sep}<REDACTED_IDENTITY>"
            if flag_low in _POOL_NAME_ARG_FLAGS:
                if identity_map is not None:
                    if stats:
                        stats.record_redaction("resource_ref", 1)
                    return f"{flag}{sep}{identity_map.pseudonymize_resource('InferencePool', value or '')}"
                if stats:
                    stats.record_redaction("identity_field", 1)
                return f"{flag}{sep}<REDACTED_IDENTITY>"
            if not self._is_value_redacted_flag(flag, value or ""):
                return match.group(0)
            if stats:
                stats.record_redaction("secret_arg", 1)
            return f"{flag}{sep}{self._redacted_arg(flag, value or '', alias_salt)}"

        return self.scrub_string(_INLINE_FLAG_RE.sub(_repl, text), identity_map=identity_map, stats=stats)

    def scrub_args_list(
        self,
        args: list[str],
        *,
        identity_map: IdentityMap | None = None,
        stats: ScrubStats | None = None,
    ) -> list[str]:
        """Scrub a container `args` array element by element.

        Length and order are always preserved: element i of the output corresponds to
        element i of the input, either verbatim or with a redaction marker in place.
        """
        cleaned: list[str] = []
        alias_salt = identity_map.salt if identity_map is not None else None
        next_mode: Literal[None, "redact", "redact_location", "namespace", "inferencepool"] = None
        # The flag whose value the next element holds. None after a confidential flag, whose
        # value always gets the constant marker.
        pending_flag: str | None = None
        for arg in args:
            if next_mode == "redact_location":
                next_mode = None
                if self._looks_like_location(arg):
                    cleaned.append(self._redacted_arg(pending_flag or "", arg, alias_salt))
                    if stats:
                        stats.record_redaction("secret_arg", 1)
                    continue
                # Not a path or URI (for example a Hugging Face model id): handled like any other element.
            if next_mode == "redact":
                cleaned.append(self._redacted_arg(pending_flag, arg, alias_salt) if pending_flag else "<REDACTED_ARG>")
                if stats:
                    stats.record_redaction("secret_arg", 1)
                next_mode = None
                continue
            if next_mode == "namespace":
                if identity_map is not None:
                    cleaned.append(identity_map.pseudonymize_namespace(arg))
                    if stats:
                        stats.record_redaction("namespace_ref", 1)
                else:
                    cleaned.append("<REDACTED_IDENTITY>")
                    if stats:
                        stats.record_redaction("identity_field", 1)
                next_mode = None
                continue
            if next_mode == "inferencepool":
                if identity_map is not None:
                    cleaned.append(identity_map.pseudonymize_resource("InferencePool", arg))
                    if stats:
                        stats.record_redaction("resource_ref", 1)
                else:
                    cleaned.append("<REDACTED_IDENTITY>")
                    if stats:
                        stats.record_redaction("identity_field", 1)
                next_mode = None
                continue

            if any(ch.isspace() for ch in arg):
                # Shell snippet or multi-word value: flag-aware in-place redaction.
                cleaned.append(self.scrub_shell_text(arg, identity_map=identity_map, stats=stats))
                continue

            low = arg.lower()
            if any(tok in low for tok in self.policy.confidential_flag_tokens):
                if "=" in arg:
                    cleaned.append("<REDACTED_CONFIDENTIAL_FLAG>")
                else:
                    cleaned.append("<REDACTED_CONFIDENTIAL_FLAG>")
                    next_mode = "redact"
                    pending_flag = None
                if stats:
                    stats.record_redaction("confidential_flag", 1)
                continue
            if "=" in arg:
                flag, val = arg.split("=", 1)
                flag_low = flag.lower()
                if flag_low in _NAMESPACE_ARG_FLAGS:
                    if identity_map is not None:
                        cleaned.append(f"{flag}={identity_map.pseudonymize_namespace(val)}")
                        if stats:
                            stats.record_redaction("namespace_ref", 1)
                    else:
                        cleaned.append(f"{flag}=<REDACTED_IDENTITY>")
                        if stats:
                            stats.record_redaction("identity_field", 1)
                elif flag_low in _POOL_NAME_ARG_FLAGS:
                    if identity_map is not None:
                        cleaned.append(f"{flag}={identity_map.pseudonymize_resource('InferencePool', val)}")
                        if stats:
                            stats.record_redaction("resource_ref", 1)
                    else:
                        cleaned.append(f"{flag}=<REDACTED_IDENTITY>")
                        if stats:
                            stats.record_redaction("identity_field", 1)
                elif self._is_value_redacted_flag(flag, val):
                    cleaned.append(f"{flag}={self._redacted_arg(flag, val, alias_salt)}")
                    if stats:
                        stats.record_redaction("secret_arg", 1)
                else:
                    cleaned.append(f"{flag}={self.scrub_string(val, identity_map=identity_map, stats=stats)}")
            elif low in _NAMESPACE_ARG_FLAGS:
                cleaned.append(arg)
                next_mode = "namespace"
            elif low in _POOL_NAME_ARG_FLAGS:
                cleaned.append(arg)
                next_mode = "inferencepool"
            elif low.startswith("-") and self._is_value_redacted_flag(low):
                cleaned.append(arg)
                pending_flag = arg
                secret_or_always = self.is_secret_key(low.lstrip("-")) or any(
                    k in low for k in self.policy.redacted_value_flags
                )
                next_mode = "redact" if secret_or_always else "redact_location"
            else:
                cleaned.append(self.scrub_string(arg, identity_map=identity_map, stats=stats))
        return cleaned

    def _is_allowed_node_label(self, key: str) -> bool:
        if any(key.startswith(b) for b in self.policy.blocked_k8s_metadata_prefixes):
            return False
        return any(key.startswith(p) for p in self.policy.allowed_node_label_prefixes)

    def _is_allowed_metadata_key(self, key: str) -> bool:
        if any(key.startswith(b) for b in self.policy.blocked_k8s_metadata_prefixes):
            return False
        if key in self.policy.allowed_k8s_metadata_keys:
            return True
        return any(key.startswith(p) for p in self.policy.allowed_k8s_metadata_prefixes)

    def _is_noise_metadata_key(self, key: str) -> bool:
        return any(
            key == entry or (entry.endswith("/") and key.startswith(entry)) for entry in self.policy.noise_annotation_keys
        )

    def _is_public_metadata_key(self, key: str) -> bool:
        """True when the key itself is public vocabulary (its value may still be withheld)."""
        if self.is_secret_key(key):
            return False
        if any(key.startswith(b) for b in self.policy.blocked_k8s_metadata_prefixes):
            return False
        return any(key.startswith(p) for p in self.policy.public_metadata_key_prefixes)

    def _is_object_name_key(self, key: str) -> bool:
        return key in self.policy.object_name_metadata_keys or key in self.policy.object_uid_metadata_keys

    def _is_readable_key(self, key: str) -> bool:
        """Whether a label, annotation, or taint key is published as written.

        One rule for every place a key can appear (labels, annotations, selectors, node
        selectors and affinity, taints, tolerations, `topologyKey`, `matchLabelKeys`), so a
        key is never readable in one field and aliased in another.
        """
        if not key:
            return True
        return (
            self._is_allowed_node_label(key)
            or self._is_allowed_metadata_key(key)
            or self._is_public_metadata_key(key)
            or self._is_object_name_key(key)
        )

    def _project_label_key(self, key: str, salt: str | None) -> str:
        return key if self._is_readable_key(key) else withheld_key(key, salt)

    def _object_name_alias(
        self,
        key: str,
        value: str,
        *,
        salt: str | None,
        identity_map: IdentityMap | None,
    ) -> str | None:
        """Pseudonym for a label or annotation whose key says its value names another object.

        `kubernetes.io/hostname` is the Node name, `kubernetes.io/service-name` the Service
        name, `batch.kubernetes.io/controller-uid` the Job UID. The value becomes the same
        pseudonym that object carries in `metadata.name` or `metadata.uid`, so the label can
        be matched to the object. Returns None when the key is not such a key.
        """
        if not value:
            return None
        eff_salt = identity_map.salt if identity_map is not None else salt
        if key in self.policy.object_uid_metadata_keys:
            return pseudonymize("uid", value, eff_salt) if eff_salt else None
        kind = self.policy.object_name_metadata_keys.get(key)
        if kind is None:
            return None
        if identity_map is not None:
            if kind == "Namespace":
                return identity_map.pseudonymize_namespace(value)
            return identity_map.pseudonymize_resource(kind, value)
        if eff_salt:
            return pseudonymize("ns" if kind == "Namespace" else kind.lower(), value, eff_salt)
        return None

    # -- native map[string]string fields and selectors ------------------------------------
    def _project_kv_map(
        self,
        raw: dict[str, Any],
        *,
        allowed: Callable[[str], bool],
        salt: str | None,
        identity_map: IdentityMap | None = None,
        stats: ScrubStats | None = None,
        field_path: str = "",
    ) -> dict[str, str]:
        """Project a native map[string]string (labels, annotations, selectors, nodeSelector).

        Allowlisted entries keep their value. Every other entry keeps its slot: a readable
        key stays as written with an alias in place of its value, any other key is aliased
        as well. The value alias is a keyed function of the key and the value, so a selector
        term and the label it selects carry the same alias inside one record, while the same
        value under a different key does not. A value that names another object becomes that
        object's pseudonym. Only keys the policy lists as noise are omitted.
        """
        out: dict[str, str] = {}
        for k, v in raw.items():
            sk = str(k)
            sv = "" if v is None else str(v)
            named = self._object_name_alias(sk, sv, salt=salt, identity_map=identity_map)
            if named is not None:
                out[sk] = named
                if stats:
                    stats.record_redaction("resource_ref", 1)
                continue
            if allowed(sk):
                out[sk] = self.scrub_string(
                    sv, field_path=f"{field_path}.{sk}", identity_map=identity_map, stats=stats, salt=salt
                )
                continue
            if self._is_noise_metadata_key(sk):
                if stats:
                    stats.dropped_fields_count += 1
                continue
            if stats:
                stats.record_redaction("metadata_value_withheld", 1)
            if self.is_secret_key(sk):
                # Nothing derived from a secret value is written, not even an alias.
                out[withheld_key(sk, salt)] = "REDACTED_SECRET"
            else:
                out[self._project_label_key(sk, salt)] = withheld_token(sv, salt, scope=("kv", sk))
        return out

    def _project_selector_requirements(
        self,
        reqs: list[Any],
        *,
        allowed: Callable[[str], bool],
        salt: str | None,
        identity_map: IdentityMap | None = None,
        stats: ScrubStats | None = None,
        field_path: str = "",
        keys_are_fields: bool = False,
    ) -> list[dict[str, Any]]:
        """Project `matchExpressions` / `matchFields` requirement lists.

        No requirement is dropped and `values` keeps its length, so the selector never
        looks broader than it is. `operator` is always verbatim.
        """
        kept: list[dict[str, Any]] = []
        for expr in reqs:
            if not isinstance(expr, dict):
                continue
            key = str(expr.get("key") or "")
            key_allowed = allowed(key)
            key_readable = keys_are_fields or self._is_readable_key(key)
            # core/v1 NodeSelectorTerm.matchFields supports one field, the Node name.
            names_nodes = keys_are_fields and key == "metadata.name"
            entry: dict[str, Any] = {}
            for ek, ev in expr.items():
                if ek == "key":
                    entry["key"] = key if key_readable else withheld_key(key, salt)
                elif ek == "values" and isinstance(ev, list):
                    if names_nodes:
                        entry["values"] = [
                            (
                                identity_map.pseudonymize_resource("Node", str(val))
                                if identity_map is not None
                                else pseudonymize("node", str(val), salt or "")
                            )
                            for val in ev
                        ]
                    elif self._is_object_name_key(key):
                        entry["values"] = [
                            self._object_name_alias(key, str(val), salt=salt, identity_map=identity_map)
                            or withheld_token(str(val), salt, scope=("kv", key))
                            for val in ev
                        ]
                    elif key_allowed:
                        entry["values"] = [
                            self.scrub_string(
                                str(val),
                                field_path=f"{field_path}.{key}",
                                identity_map=identity_map,
                                stats=stats,
                                salt=salt,
                            )
                            for val in ev
                        ]
                    else:
                        entry["values"] = [withheld_token(str(val), salt, scope=("kv", key)) for val in ev]
                        if stats:
                            stats.record_redaction("metadata_value_withheld", len(ev))
                else:
                    entry[ek] = copy.deepcopy(ev)
            kept.append(entry)
        return kept

    def _project_node_selector(
        self,
        selector: dict[str, Any],
        *,
        salt: str | None = None,
        identity_map: IdentityMap | None = None,
        stats: ScrubStats | None = None,
    ) -> dict[str, Any]:
        return self._project_kv_map(
            selector,
            allowed=self._is_allowed_node_label,
            salt=salt,
            identity_map=identity_map,
            stats=stats,
            field_path="nodeSelector",
        )

    def _project_node_selector_term(
        self,
        term: dict[str, Any],
        *,
        salt: str | None,
        identity_map: IdentityMap | None,
        stats: ScrubStats | None,
    ) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for tk, tv in term.items():
            if tk in ("matchExpressions", "matchFields") and isinstance(tv, list):
                out[tk] = self._project_selector_requirements(
                    tv,
                    allowed=self._is_allowed_node_label,
                    salt=salt,
                    identity_map=identity_map,
                    stats=stats,
                    field_path="nodeAffinity",
                    keys_are_fields=(tk == "matchFields"),
                )
        return out

    def _project_node_affinity(
        self,
        node_affinity: dict[str, Any],
        *,
        salt: str | None = None,
        identity_map: IdentityMap | None = None,
        stats: ScrubStats | None = None,
    ) -> dict[str, Any]:
        out: dict[str, Any] = {}
        req = node_affinity.get("requiredDuringSchedulingIgnoredDuringExecution")
        if isinstance(req, dict):
            out["requiredDuringSchedulingIgnoredDuringExecution"] = {
                "nodeSelectorTerms": [
                    self._project_node_selector_term(term, salt=salt, identity_map=identity_map, stats=stats)
                    for term in (req.get("nodeSelectorTerms") or [])
                    if isinstance(term, dict)
                ]
            }
        pref = node_affinity.get("preferredDuringSchedulingIgnoredDuringExecution")
        if isinstance(pref, list):
            clean_prefs: list[dict[str, Any]] = []
            for item in pref:
                if not isinstance(item, dict):
                    continue
                entry: dict[str, Any] = {}
                for ik, iv in item.items():
                    if ik == "preference" and isinstance(iv, dict):
                        entry["preference"] = self._project_node_selector_term(
                            iv, salt=salt, identity_map=identity_map, stats=stats
                        )
                    elif ik == "weight":
                        entry["weight"] = iv
                clean_prefs.append(entry)
            out["preferredDuringSchedulingIgnoredDuringExecution"] = clean_prefs
        return out

    def _project_label_selector(
        self,
        selector: dict[str, Any],
        *,
        salt: str | None = None,
        identity_map: IdentityMap | None = None,
        stats: ScrubStats | None = None,
    ) -> dict[str, Any]:
        if "matchLabels" in selector or "matchExpressions" in selector:
            out: dict[str, Any] = {}
            for sk, sv in selector.items():
                if sk == "matchLabels" and isinstance(sv, dict):
                    out[sk] = self._project_kv_map(
                        sv,
                        allowed=self._is_allowed_metadata_key,
                        salt=salt,
                        identity_map=identity_map,
                        stats=stats,
                        field_path="selector.matchLabels",
                    )
                elif sk == "matchExpressions" and isinstance(sv, list):
                    out[sk] = self._project_selector_requirements(
                        sv,
                        allowed=self._is_allowed_metadata_key,
                        salt=salt,
                        identity_map=identity_map,
                        stats=stats,
                        field_path="selector.matchExpressions",
                    )
            return out
        # Flat selector map (Service.spec.selector, InferencePool v1alpha2 selector).
        return self._project_kv_map(
            selector,
            allowed=self._is_allowed_metadata_key,
            salt=salt,
            identity_map=identity_map,
            stats=stats,
            field_path="selector",
        )

    def _project_k8s_metadata(
        self,
        meta: dict[str, Any],
        *,
        kind: str,
        salt: str,
        identity_map: IdentityMap | None = None,
        stats: ScrubStats | None = None,
        include_owner_refs: bool = True,
    ) -> dict[str, Any]:
        """Allowlist projection of meta/v1 ObjectMeta. Only fields present in the input appear."""
        projected_meta: dict[str, Any] = {}
        if meta.get("name"):
            raw_name = str(meta["name"])
            if kind == "Namespace":
                # A Namespace object is named after the namespace, so it carries the pseudonym
                # that `metadata.namespace` carries on every object inside it.
                projected_meta["name"] = (
                    identity_map.pseudonymize_namespace(raw_name)
                    if identity_map is not None
                    else pseudonymize("ns", raw_name, salt)
                )
            else:
                projected_meta["name"] = (
                    identity_map.pseudonymize_resource(kind, raw_name)
                    if identity_map is not None
                    else pseudonymize(kind.lower() or "obj", raw_name, salt)
                )
        if meta.get("namespace"):
            raw_ns = str(meta["namespace"])
            projected_meta["namespace"] = (
                identity_map.pseudonymize_namespace(raw_ns) if identity_map is not None else pseudonymize("ns", raw_ns, salt)
            )
        if meta.get("uid"):
            projected_meta["uid"] = pseudonymize("uid", str(meta["uid"]), salt)
        # Native change-detection fields. resourceVersion is an opaque string by API contract,
        # so a per-run pseudonym keeps it type-valid while preventing cross-record correlation.
        if isinstance(meta.get("generation"), int) and not isinstance(meta.get("generation"), bool):
            projected_meta["generation"] = meta["generation"]
        if meta.get("resourceVersion"):
            projected_meta["resourceVersion"] = pseudonymize("rv", str(meta["resourceVersion"]), salt)
        for ts_key in ("creationTimestamp", "deletionTimestamp"):
            if meta.get(ts_key):
                projected_meta[ts_key] = str(meta[ts_key])

        for map_key in ("labels", "annotations"):
            raw_map = meta.get(map_key)
            if isinstance(raw_map, dict) and raw_map:
                kept = self._project_kv_map(
                    raw_map,
                    allowed=self._is_allowed_metadata_key,
                    salt=salt,
                    identity_map=identity_map,
                    stats=stats,
                    field_path=f"metadata.{map_key}",
                )
                if kept:
                    projected_meta[map_key] = kept

        if include_owner_refs and isinstance(meta.get("ownerReferences"), list):
            owner_refs: list[dict[str, Any]] = []
            for ref in meta["ownerReferences"]:
                if not isinstance(ref, dict):
                    continue
                ref_kind = str(ref.get("kind") or "")
                out_ref: dict[str, Any] = {}
                for rk, rv in ref.items():
                    if rk in ("apiVersion", "kind") and isinstance(rv, str):
                        out_ref[rk] = rv
                    elif rk == "name" and isinstance(rv, str) and rv:
                        out_ref[rk] = (
                            identity_map.pseudonymize_resource(ref_kind or "obj", rv)
                            if identity_map is not None
                            else pseudonymize(ref_kind.lower() or "obj", rv, salt)
                        )
                    elif rk == "uid" and isinstance(rv, str) and rv:
                        out_ref[rk] = pseudonymize("uid", rv, salt)
                    elif rk in ("controller", "blockOwnerDeletion") and isinstance(rv, bool):
                        out_ref[rk] = rv
                owner_refs.append(out_ref)
            projected_meta["ownerReferences"] = owner_refs
        return projected_meta

    def _rewrite_object_ref(
        self,
        ref: dict[str, Any],
        *,
        default_kind: str,
        field_path: str,
        salt: str | None,
        identity_map: IdentityMap | None,
        stats: ScrubStats | None,
    ) -> dict[str, Any]:
        out: dict[str, Any] = {}
        target_kind = str(ref.get("kind") or default_kind)
        eff_salt = identity_map.salt if identity_map is not None else salt
        for rk, rv in ref.items():
            srk = str(rk)
            if srk == "name" and isinstance(rv, str) and rv and identity_map is not None:
                out[srk] = identity_map.pseudonymize_resource(target_kind, rv)
                if stats:
                    stats.record_redaction("resource_ref", 1)
            elif srk == "namespace" and isinstance(rv, str) and rv and identity_map is not None:
                out[srk] = identity_map.pseudonymize_namespace(rv)
                if stats:
                    stats.record_redaction("namespace_ref", 1)
            elif srk == "uid" and isinstance(rv, str) and rv and eff_salt:
                out[srk] = pseudonymize("uid", rv, eff_salt)
            elif srk == "resourceVersion" and isinstance(rv, str) and rv and eff_salt:
                out[srk] = pseudonymize("rv", rv, eff_salt)
            else:
                out[srk] = self.scrub_value(
                    rv,
                    field_path=f"{field_path}.{srk}",
                    salt=salt,
                    identity_map=identity_map,
                    stats=stats,
                )
        return out

    def _redact_strings(
        self,
        value: Any,
        *,
        marker: str,
        name_kind: str | None,
        salt: str | None,
        identity_map: IdentityMap | None,
        stats: ScrubStats | None,
    ) -> Any:
        """Type-preserving redaction of everything under a sensitive key.

        Objects stay objects and arrays stay arrays, so the result is still shaped like the
        native type. Every string becomes `marker`. When `name_kind` is given, `name` and
        `secretName` become that kind's per-run pseudonym instead, so a reader can see
        which Pods reference the same Secret. null and booleans are kept. Numbers are
        omitted (returns `_OMIT`): a numeric secret must not leak and no placeholder number
        would be truthful.
        """
        if value is None or isinstance(value, bool):
            return value
        if isinstance(value, str):
            if stats:
                stats.record_redaction("secret_field", 1)
            return marker
        if isinstance(value, list):
            out_list: list[Any] = []
            for item in value:
                red = self._redact_strings(
                    item, marker=marker, name_kind=name_kind, salt=salt, identity_map=identity_map, stats=stats
                )
                if red is not _OMIT:
                    out_list.append(red)
            return out_list
        if isinstance(value, dict):
            out: dict[str, Any] = {}
            for k, v in value.items():
                sk = str(k)
                if name_kind and sk in ("name", "secretName") and isinstance(v, str) and v:
                    if identity_map is not None:
                        out[sk] = identity_map.pseudonymize_resource(name_kind, v)
                    elif salt:
                        out[sk] = pseudonymize(name_kind.lower(), v, salt)
                    else:
                        out[sk] = marker
                    continue
                red = self._redact_strings(
                    v, marker=marker, name_kind=name_kind, salt=salt, identity_map=identity_map, stats=stats
                )
                if red is not _OMIT:
                    out[sk] = red
            return out
        return _OMIT

    @staticmethod
    def _redact_identity_value(value: Any, *, keep: frozenset[str] = frozenset(), salt: str | None = None) -> Any:
        """Type-preserving replacement of identity strings (IPs, account names, volume handles).

        Each string becomes `<REDACTED_IDENTITY:alias>`. Identifiers share one alias scope, so
        the same address or handle is recognisable wherever it appears in the record.
        """
        if isinstance(value, str):
            if value in keep or value == "":
                return value
            return alias_marker("REDACTED_IDENTITY", value, salt)
        if isinstance(value, list):
            return [PolicyScrubber._redact_identity_value(v, keep=keep, salt=salt) for v in value]
        if isinstance(value, dict):
            return {str(k): PolicyScrubber._redact_identity_value(v, keep=keep, salt=salt) for k, v in value.items()}
        return value

    def _project_tolerations(
        self,
        tolerations: list[Any],
        *,
        salt: str | None,
        stats: ScrubStats | None,
    ) -> list[Any]:
        """Project core/v1 Tolerations with the key and value rules used for Node taints.

        A toleration therefore carries the same key (or key alias) and the same value alias
        as the taint it tolerates, and never shows a key or value the taint withholds.
        """
        out: list[Any] = []
        for tol in tolerations:
            if not isinstance(tol, dict):
                out.append(copy.deepcopy(tol))
                continue
            key = str(tol.get("key") or "")
            value_allowed = self._is_allowed_node_label(key)
            entry: dict[str, Any] = {}
            for tk, tv in tol.items():
                if tk == "key":
                    entry["key"] = self._project_label_key(key, salt)
                elif tk == "value":
                    sv = "" if tv is None else str(tv)
                    if value_allowed:
                        entry["value"] = self.scrub_string(sv, field_path="tolerations", stats=stats, salt=salt)
                    else:
                        entry["value"] = withheld_token(sv, salt, scope=("kv", key))
                        if stats and sv:
                            stats.record_redaction("metadata_value_withheld", 1)
                else:
                    entry[tk] = copy.deepcopy(tv)  # operator, effect, tolerationSeconds
            out.append(entry)
        return out

    def _project_env_var(
        self,
        item: dict[str, Any],
        *,
        field_path: str,
        salt: str | None,
        identity_map: IdentityMap | None,
        stats: ScrubStats | None,
        extra_allowed_env_keys: frozenset[str] | None = None,
    ) -> dict[str, Any]:
        """Project one core/v1 EnvVar, keeping whichever of `value` / `valueFrom` it has."""
        env_name = str(item.get("name", ""))
        out: dict[str, Any] = {"name": env_name}
        if "valueFrom" in item:
            # The value is not in this object. The native reference says where it comes from.
            out["valueFrom"] = self.scrub_value(
                item["valueFrom"],
                field_path=f"{field_path}.valueFrom",
                salt=salt,
                identity_map=identity_map,
                stats=stats,
            )
            return out
        if "value" not in item:
            return out
        raw_value = "" if item["value"] is None else str(item["value"])
        if self.is_allowed_public_env_key(env_name) or (
            extra_allowed_env_keys is not None
            and env_name in extra_allowed_env_keys
            and not self.is_secret_key(env_name)
            and env_name not in self.policy.blocked_public_env_keys
        ):
            out["value"] = self.scrub_string(
                raw_value, field_path=f"{field_path}.{env_name}", identity_map=identity_map, stats=stats
            )
            return out
        if stats:
            stats.record_redaction("env_redacted", 1)
            if env_name:
                stats.redacted_env_keys.add(env_name)
        if self.is_secret_key(env_name):
            # Nothing derived from a secret value is ever written.
            out["value"] = "<REDACTED_ENV>"
        else:
            out["value"] = withheld_token(raw_value, salt, scope=("env", env_name))
        return out

    def scrub_value(
        self,
        value: Any,
        *,
        field_path: str = "",
        salt: str | None = None,
        identity_map: IdentityMap | None = None,
        stats: ScrubStats | None = None,
    ) -> Any:
        """Scrub an arbitrary JSON value. The output has the same JSON type as the input at
        every path it keeps: strings stay strings, arrays stay arrays, objects stay objects.
        """
        leaf = field_path.rsplit(".", 1)[-1] if field_path else ""
        eff_salt = identity_map.salt if identity_map is not None else salt
        if self.is_secret_key(leaf):
            redacted = self._redact_strings(
                value,
                marker="<REDACTED_SECRET>",
                name_kind="Secret",
                salt=eff_salt,
                identity_map=identity_map,
                stats=stats,
            )
            return None if redacted is _OMIT else redacted

        if isinstance(value, str):
            return self.scrub_string(value, field_path=field_path, identity_map=identity_map, stats=stats)

        if isinstance(value, list):
            leaf_low = leaf.lower()
            if leaf_low == "env" and all(isinstance(x, dict) and "name" in x for x in value):
                return [
                    self._project_env_var(item, field_path=field_path, salt=eff_salt, identity_map=identity_map, stats=stats)
                    for item in value
                ]
            if leaf_low == "command" and all(isinstance(x, str) for x in value):
                return [self.scrub_shell_text(x, identity_map=identity_map, stats=stats) for x in value]
            if leaf_low in ("volumes", "volumemounts"):
                filtered: list[Any] = []
                for i, item in enumerate(value):
                    if isinstance(item, dict) and str(item.get("name", "")).startswith("kube-api-access-"):
                        if stats:
                            stats.dropped_fields_count += 1
                        continue
                    filtered.append(
                        self.scrub_value(
                            item,
                            field_path=f"{field_path}[{i}]",
                            salt=salt,
                            identity_map=identity_map,
                            stats=stats,
                        )
                    )
                return filtered
            if leaf_low.endswith("refs") and identity_map is not None:
                default_kind = _OBJECT_REF_DEFAULT_KINDS.get(leaf_low) or _derive_ref_kind(leaf)
                return [
                    (
                        self._rewrite_object_ref(
                            item,
                            default_kind=default_kind,
                            field_path=f"{field_path}[{i}]",
                            salt=salt,
                            identity_map=identity_map,
                            stats=stats,
                        )
                        if isinstance(item, dict) and isinstance(item.get("name"), str)
                        else self.scrub_value(
                            item,
                            field_path=f"{field_path}[{i}]",
                            salt=salt,
                            identity_map=identity_map,
                            stats=stats,
                        )
                    )
                    for i, item in enumerate(value)
                ]
            return [
                self.scrub_value(
                    v,
                    field_path=f"{field_path}[{i}]",
                    salt=salt,
                    identity_map=identity_map,
                    stats=stats,
                )
                for i, v in enumerate(value)
            ]

        if isinstance(value, dict):
            in_k8s_tree = field_path.startswith(("spec", "configmap.data"))
            if (
                identity_map is not None
                and field_path.startswith("spec")
                and isinstance(value.get("kind"), str)
                and value.get("kind")
                and isinstance(value.get("name"), str)
                and value.get("name")
                and "metadata" not in value
            ):
                # A `{kind, name}` reference under any field name (ReferenceGrant `to`, a
                # policy's `targetRefs`, a field of a custom resource this code has never
                # seen): the name becomes the pseudonym the named object carries.
                return self._rewrite_object_ref(
                    value,
                    default_kind=str(value["kind"]),
                    field_path=field_path,
                    salt=salt,
                    identity_map=identity_map,
                    stats=stats,
                )
            out: dict[str, Any] = {}
            referenced_env_keys: frozenset[str] = frozenset()
            raw_env_list = value.get("env")
            if (
                isinstance(raw_env_list, list)
                and all(isinstance(x, dict) and "name" in x for x in raw_env_list)
                and ("command" in value or "args" in value)
            ):
                raw_env_map = {
                    str(e["name"]): "" if e.get("value") is None else str(e["value"]) for e in raw_env_list if "value" in e
                }
                referenced_env_keys = self.extract_referenced_env_vars(
                    value.get("command"),
                    value.get("args"),
                    env_values=raw_env_map,
                )
            for k, v in value.items():
                sk = str(k)
                lk = sk.lower()
                child_path = f"{field_path}.{sk}" if field_path else sk
                if (
                    lk == "env"
                    and isinstance(v, list)
                    and all(isinstance(x, dict) and "name" in x for x in v)
                    and referenced_env_keys
                ):
                    out[sk] = [
                        self._project_env_var(
                            item,
                            field_path=child_path,
                            salt=eff_salt,
                            identity_map=identity_map,
                            stats=stats,
                            extra_allowed_env_keys=referenced_env_keys,
                        )
                        for item in v
                    ]
                    continue
                if lk == "secretname" and isinstance(v, str) and v:
                    if identity_map is not None:
                        out[sk] = identity_map.pseudonymize_resource("Secret", v)
                    elif eff_salt:
                        out[sk] = pseudonymize("secret", v, eff_salt)
                    else:
                        out[sk] = "<REDACTED_SECRET>"
                    if stats:
                        stats.record_redaction("resource_ref", 1)
                elif self.is_secret_key(sk):
                    redacted = self._redact_strings(
                        v,
                        marker="<REDACTED_SECRET>",
                        name_kind="Secret",
                        salt=eff_salt,
                        identity_map=identity_map,
                        stats=stats,
                    )
                    if redacted is not _OMIT:
                        out[sk] = redacted
                elif lk == "args" and isinstance(v, list) and all(isinstance(x, str) for x in v):
                    out[sk] = self.scrub_args_list(v, identity_map=identity_map, stats=stats)
                elif lk == "nodename" and isinstance(v, str) and v and identity_map is not None:
                    out[sk] = identity_map.pseudonymize_resource("Node", v)
                    if stats:
                        stats.record_redaction("resource_ref", 1)
                elif lk in _NAME_REF_KINDS and isinstance(v, str) and v and identity_map is not None:
                    out[sk] = identity_map.pseudonymize_resource(_NAME_REF_KINDS[lk], v)
                    if stats:
                        stats.record_redaction("resource_ref", 1)
                elif lk == "namespace" and isinstance(v, str) and v and identity_map is not None:
                    out[sk] = identity_map.pseudonymize_namespace(v)
                    if stats:
                        stats.record_redaction("namespace_ref", 1)
                elif (
                    lk == "namespaces"
                    and isinstance(v, list)
                    and v
                    and all(isinstance(x, str) for x in v)
                    and identity_map is not None
                ):
                    out[sk] = [identity_map.pseudonymize_namespace(x) for x in v]
                    if stats:
                        stats.record_redaction("namespace_ref", len(v))
                elif lk == "priorityclassname" and isinstance(v, str) and v and in_k8s_tree:
                    # A PriorityClass name is chosen by the cluster administrator. The priority
                    # it resolves to stays readable in `spec.priority`.
                    if v in self.policy.public_priority_class_names:
                        out[sk] = v
                    elif identity_map is not None:
                        out[sk] = identity_map.pseudonymize_resource("PriorityClass", v)
                    else:
                        out[sk] = pseudonymize("priorityclass", v, eff_salt) if eff_salt else WITHHELD_VALUE
                elif lk == "schedulername" and isinstance(v, str) and v and in_k8s_tree:
                    out[sk] = (
                        v if v in self.policy.public_scheduler_names else withheld_token(v, eff_salt, scope=("schedulerName",))
                    )
                elif lk == "tolerations" and isinstance(v, list) and in_k8s_tree:
                    out[sk] = self._project_tolerations(v, salt=eff_salt, stats=stats)
                elif lk == "topologykey" and isinstance(v, str) and in_k8s_tree:
                    out[sk] = self._project_label_key(v, eff_salt)
                elif (
                    lk in ("matchlabelkeys", "mismatchlabelkeys")
                    and isinstance(v, list)
                    and all(isinstance(x, str) for x in v)
                    and in_k8s_tree
                ):
                    out[sk] = [self._project_label_key(x, eff_salt) for x in v]
                elif lk in self.policy.redacted_identity_keys:
                    keep = _CLUSTER_IP_SENTINELS if lk in ("clusterip", "clusterips") else frozenset()
                    out[sk] = self._redact_identity_value(v, keep=keep, salt=eff_salt)
                    if stats:
                        stats.record_redaction("identity_field", 1)
                elif lk == "nodeselector" and isinstance(v, dict):
                    out[sk] = self._project_node_selector(v, salt=eff_salt, identity_map=identity_map, stats=stats)
                elif lk == "nodeaffinity" and isinstance(v, dict):
                    out[sk] = self._project_node_affinity(v, salt=eff_salt, identity_map=identity_map, stats=stats)
                elif lk.endswith("selector") and isinstance(v, dict) and in_k8s_tree:
                    out[sk] = self._project_label_selector(v, salt=eff_salt, identity_map=identity_map, stats=stats)
                elif lk == "metadata" and isinstance(v, dict) and in_k8s_tree:
                    nested_kind = str(value.get("kind") or "template")
                    out[sk] = self._project_k8s_metadata(
                        v,
                        kind=nested_kind,
                        salt=eff_salt or "",
                        identity_map=identity_map,
                        stats=stats,
                        include_owner_refs=False,
                    )
                elif (
                    (
                        lk in _OBJECT_REF_DEFAULT_KINDS
                        or (lk.endswith("ref") and isinstance(v, dict) and isinstance(v.get("name"), str))
                    )
                    and isinstance(v, dict)
                    and identity_map is not None
                ):
                    out[sk] = self._rewrite_object_ref(
                        v,
                        default_kind=_OBJECT_REF_DEFAULT_KINDS.get(lk) or _derive_ref_kind(sk),
                        field_path=child_path,
                        salt=salt,
                        identity_map=identity_map,
                        stats=stats,
                    )
                elif lk == "uid" and isinstance(v, str) and v and in_k8s_tree and eff_salt:
                    out[sk] = pseudonymize("uid", v, eff_salt)
                elif lk == "hostname" and isinstance(v, str) and v and in_k8s_tree:
                    out[sk] = pseudonymize("host", v, eff_salt or "")
                    if stats:
                        stats.record_redaction("identity_field", 1)
                elif lk == "hostnames" and isinstance(v, list) and in_k8s_tree:
                    out[sk] = [pseudonymize("host", str(h), eff_salt or "") if isinstance(h, str) and h else h for h in v]
                    if stats and v:
                        stats.record_redaction("identity_field", len(v))
                else:
                    out[sk] = self.scrub_value(
                        v,
                        field_path=child_path,
                        salt=salt,
                        identity_map=identity_map,
                        stats=stats,
                    )
            return out
        return value

    def project_k8s_node(
        self,
        node: dict[str, Any],
        *,
        stats: ScrubStats | None = None,
        identity_map: IdentityMap | None = None,
        salt: str | None = None,
    ) -> dict[str, Any]:
        """Allowlist projection of a core/v1 Node. Only fields present in the input appear.

        Published: `metadata.{name (pseudonym), uid (pseudonym), creationTimestamp, labels}`,
        `spec.{unschedulable, taints}`, `status.{capacity, allocatable, nodeInfo, conditions}`.
        Pod-to-Node placement stays readable because `Pod.spec.nodeName` carries the same
        pseudonym. Everything else on a Node is omitted as a whole field:
        `metadata.annotations`, `spec.providerID`, `spec.podCIDR(s)`, `status.addresses`,
        `status.images`, `status.volumesAttached`, `status.volumesInUse`, `status.daemonEndpoints`.
        """
        meta = node.get("metadata") or {}
        eff_salt = identity_map.salt if identity_map is not None else salt

        node_meta: dict[str, Any] = {}
        raw_name = str(meta.get("name") or "")
        if raw_name:
            if identity_map is not None:
                node_meta["name"] = identity_map.pseudonymize_resource("Node", raw_name)
            elif salt:
                node_meta["name"] = pseudonymize("node", raw_name, salt)
            if stats:
                stats.record_redaction("resource_ref", 1)
        if meta.get("uid") and eff_salt:
            node_meta["uid"] = pseudonymize("uid", str(meta["uid"]), eff_salt)
        if meta.get("creationTimestamp"):
            node_meta["creationTimestamp"] = str(meta["creationTimestamp"])
        raw_labels = meta.get("labels")
        if isinstance(raw_labels, dict) and raw_labels:
            node_meta["labels"] = self._project_kv_map(
                raw_labels,
                allowed=self._is_allowed_node_label,
                salt=eff_salt,
                identity_map=identity_map,
                stats=stats,
                field_path="node.labels",
            )

        raw_spec = node.get("spec") or {}
        spec_out: dict[str, Any] = {}
        if isinstance(raw_spec.get("unschedulable"), bool):
            spec_out["unschedulable"] = raw_spec["unschedulable"]
        if isinstance(raw_spec.get("taints"), list):
            taints_out: list[dict[str, Any]] = []
            for taint in raw_spec["taints"]:
                if not isinstance(taint, dict):
                    continue
                key = str(taint.get("key") or "")
                value_allowed = self._is_allowed_node_label(key)
                entry: dict[str, Any] = {}
                for tk, tv in taint.items():
                    if tk == "key":
                        entry["key"] = self._project_label_key(key, eff_salt)
                    elif tk == "value":
                        entry["value"] = (
                            self.scrub_string(str(tv), field_path="node.taints", stats=stats, salt=eff_salt)
                            if value_allowed
                            else withheld_token(str(tv), eff_salt, scope=("kv", key))
                        )
                    elif tk in ("effect", "timeAdded") and tv is not None:
                        entry[tk] = str(tv)
                taints_out.append(entry)
            spec_out["taints"] = taints_out

        raw_status = node.get("status") or {}
        status_out: dict[str, Any] = {}
        for qty_key in ("capacity", "allocatable"):
            if isinstance(raw_status.get(qty_key), dict):
                status_out[qty_key] = copy.deepcopy(raw_status[qty_key])
        raw_node_info = raw_status.get("nodeInfo")
        if isinstance(raw_node_info, dict):
            status_out["nodeInfo"] = {
                k: self.scrub_string(str(raw_node_info[k]), field_path=f"node.nodeInfo.{k}", stats=stats)
                for k in self.policy.allowed_node_info_fields
                if k in raw_node_info
            }
        if isinstance(raw_status.get("conditions"), list):
            status_out["conditions"] = [
                {ck: cond[ck] for ck in ("type", "status", "reason", "lastTransitionTime") if cond.get(ck) is not None}
                for cond in raw_status["conditions"]
                if isinstance(cond, dict)
            ]

        if stats:
            for dropped in ("images", "addresses", "volumesAttached", "volumesInUse"):
                if dropped in raw_status:
                    stats.dropped_fields_count += 1
            if "providerID" in raw_spec:
                stats.dropped_fields_count += 1
            if meta.get("annotations"):
                stats.dropped_fields_count += len(meta["annotations"])

        out: dict[str, Any] = {}
        for top_key in ("apiVersion", "kind"):
            if isinstance(node.get(top_key), str):
                out[top_key] = node[top_key]
        out["metadata"] = node_meta
        if spec_out:
            out["spec"] = spec_out
        if status_out:
            out["status"] = status_out
        return out

    def _project_class_metadata(
        self,
        meta: dict[str, Any],
        *,
        salt: str,
        identity_map: IdentityMap | None,
        stats: ScrubStats | None,
        keep_namespace: bool = False,
        include_maps: bool = True,
    ) -> dict[str, Any]:
        """Metadata for objects whose names are public platform vocabulary (classes, system workloads)."""
        out_meta: dict[str, Any] = {}
        if meta.get("name"):
            out_meta["name"] = self.scrub_string(str(meta["name"]), identity_map=identity_map, stats=stats)
        if keep_namespace and meta.get("namespace"):
            out_meta["namespace"] = str(meta["namespace"])
        if meta.get("uid"):
            out_meta["uid"] = pseudonymize("uid", str(meta["uid"]), salt)
        if isinstance(meta.get("generation"), int) and not isinstance(meta.get("generation"), bool):
            out_meta["generation"] = meta["generation"]
        if meta.get("resourceVersion"):
            out_meta["resourceVersion"] = pseudonymize("rv", str(meta["resourceVersion"]), salt)
        if meta.get("creationTimestamp"):
            out_meta["creationTimestamp"] = str(meta["creationTimestamp"])
        if not include_maps:
            return out_meta
        for map_key in ("labels", "annotations"):
            raw_map = meta.get(map_key)
            if isinstance(raw_map, dict) and raw_map:
                kept = self._project_kv_map(
                    raw_map,
                    allowed=self._is_allowed_metadata_key,
                    salt=salt,
                    identity_map=identity_map,
                    stats=stats,
                    field_path=f"metadata.{map_key}",
                )
                if kept:
                    out_meta[map_key] = kept
        return out_meta

    def project_cluster_class(
        self,
        obj: dict[str, Any],
        *,
        salt: str,
        identity_map: IdentityMap | None = None,
        stats: ScrubStats | None = None,
    ) -> dict[str, Any]:
        """Allowlist projection of cluster-scoped class objects, keeping each native shape.

        Free-form fields that commonly carry project or key identifiers (StorageClass
        parameters outside the policy allowlist, DeviceClass opaque parameters) keep their
        slot with a withheld marker rather than their value.
        """
        kind = str(obj.get("kind") or "")
        out: dict[str, Any] = {}
        for top_key in ("apiVersion", "kind"):
            if isinstance(obj.get(top_key), str):
                out[top_key] = obj[top_key]
        out["metadata"] = self._project_class_metadata(
            obj.get("metadata") or {}, salt=salt, identity_map=identity_map, stats=stats
        )
        if kind == "StorageClass":
            for key in ("provisioner", "reclaimPolicy", "volumeBindingMode"):
                if isinstance(obj.get(key), str):
                    out[key] = self.scrub_string(obj[key], identity_map=identity_map, stats=stats)
            if isinstance(obj.get("allowVolumeExpansion"), bool):
                out["allowVolumeExpansion"] = obj["allowVolumeExpansion"]
            params = obj.get("parameters")
            if isinstance(params, dict):
                out["parameters"] = {
                    str(k): (
                        self.scrub_string(str(v), identity_map=identity_map, stats=stats)
                        if str(k) in self.policy.allowed_storageclass_parameter_keys
                        else withheld_token(str(v), salt, scope=("parameter", str(k)))
                    )
                    for k, v in params.items()
                }
            if isinstance(obj.get("mountOptions"), list):
                out["mountOptions"] = [
                    self.scrub_string(str(m), identity_map=identity_map, stats=stats) for m in obj["mountOptions"]
                ]
        elif kind == "RuntimeClass":
            if isinstance(obj.get("handler"), str):
                out["handler"] = self.scrub_string(obj["handler"], identity_map=identity_map, stats=stats)
            if isinstance(obj.get("overhead"), dict):
                out["overhead"] = copy.deepcopy(obj["overhead"])
            sched = obj.get("scheduling")
            if isinstance(sched, dict) and isinstance(sched.get("nodeSelector"), dict):
                out["scheduling"] = {
                    "nodeSelector": self._project_node_selector(
                        sched["nodeSelector"], salt=salt, identity_map=identity_map, stats=stats
                    )
                }
        elif kind == "GatewayClass":
            spec = obj.get("spec") or {}
            spec_out: dict[str, Any] = {}
            if isinstance(spec.get("controllerName"), str):
                spec_out["controllerName"] = self.scrub_string(spec["controllerName"], identity_map=identity_map, stats=stats)
            if isinstance(spec.get("parametersRef"), dict):
                spec_out["parametersRef"] = self._rewrite_object_ref(
                    spec["parametersRef"],
                    default_kind=str(spec["parametersRef"].get("kind") or "ConfigMap"),
                    field_path="spec.parametersRef",
                    salt=salt,
                    identity_map=identity_map,
                    stats=stats,
                )
            if isinstance(obj.get("spec"), dict):
                out["spec"] = spec_out
        elif kind == "DeviceClass":
            spec = obj.get("spec") or {}
            spec_out = {}
            if isinstance(spec.get("selectors"), list):
                spec_out["selectors"] = self.scrub_value(
                    spec["selectors"],
                    field_path="spec.selectors",
                    salt=salt,
                    identity_map=identity_map,
                    stats=stats,
                )
            if isinstance(spec.get("config"), list):
                cfg_out: list[dict[str, Any]] = []
                for entry in spec["config"]:
                    opaque = entry.get("opaque") if isinstance(entry, dict) else None
                    if isinstance(opaque, dict):
                        opaque_out: dict[str, Any] = {}
                        if isinstance(opaque.get("driver"), str):
                            opaque_out["driver"] = self.scrub_string(opaque["driver"], identity_map=identity_map, stats=stats)
                        if "parameters" in opaque:
                            # RawExtension: arbitrary driver-defined JSON. Shape kept, strings withheld.
                            opaque_out["parameters"] = self._redact_strings(
                                opaque["parameters"],
                                marker=withheld_token(
                                    json.dumps(opaque["parameters"], sort_keys=True, default=str),
                                    salt,
                                    scope=("opaque-parameters",),
                                ),
                                name_kind=None,
                                salt=salt,
                                identity_map=identity_map,
                                stats=stats,
                            )
                            if opaque_out["parameters"] is _OMIT:
                                opaque_out.pop("parameters")
                        cfg_out.append({"opaque": opaque_out})
                spec_out["config"] = cfg_out
            if isinstance(obj.get("spec"), dict):
                out["spec"] = spec_out
        return out

    def project_system_workload(
        self,
        obj: dict[str, Any],
        *,
        salt: str,
        identity_map: IdentityMap | None = None,
        stats: ScrubStats | None = None,
    ) -> dict[str, Any]:
        """Allowlist projection of a controller workload in a public system namespace.

        Keeps the native Deployment/DaemonSet/StatefulSet shape. Published: name, namespace,
        `spec.replicas`, and each template container's name and image. `command` and `args`
        keep their arity with withheld markers because system controller flags often carry
        cluster identity. Labels, annotations, and every other template field are omitted.
        """

        workload_meta = obj.get("metadata") or {}
        workload_id = (str(workload_meta.get("namespace") or ""), str(workload_meta.get("name") or ""))

        def _containers(raw: Any) -> list[dict[str, Any]]:
            out_c: list[dict[str, Any]] = []
            for c in raw or []:
                if not isinstance(c, dict):
                    continue
                entry: dict[str, Any] = {}
                if isinstance(c.get("name"), str):
                    entry["name"] = c["name"]
                if isinstance(c.get("image"), str):
                    entry["image"] = self.scrub_string(c["image"], identity_map=identity_map, stats=stats)
                for key in ("command", "args"):
                    if isinstance(c.get(key), list):
                        # No flag name is published here, so the alias is scoped to the
                        # container: it shows whether this container's flags changed between
                        # observations and nothing about any other container.
                        scope = ("arg", *workload_id, str(c.get("name") or ""), key)
                        entry[key] = [withheld_token(str(x), salt, scope=scope) for x in c[key]]
                out_c.append(entry)
            return out_c

        out: dict[str, Any] = {}
        for top_key in ("apiVersion", "kind"):
            if isinstance(obj.get(top_key), str):
                out[top_key] = obj[top_key]
        out["metadata"] = self._project_class_metadata(
            obj.get("metadata") or {},
            salt=salt,
            identity_map=identity_map,
            stats=stats,
            keep_namespace=True,
            include_maps=False,
        )
        raw_spec = obj.get("spec")
        if isinstance(raw_spec, dict):
            spec_out: dict[str, Any] = {}
            if isinstance(raw_spec.get("replicas"), int) and not isinstance(raw_spec.get("replicas"), bool):
                spec_out["replicas"] = raw_spec["replicas"]
            template = raw_spec.get("template")
            if isinstance(template, dict):
                pod_spec = template.get("spec")
                template_out: dict[str, Any] = {}
                if isinstance(pod_spec, dict):
                    pod_spec_out: dict[str, Any] = {}
                    for c_key in ("initContainers", "containers"):
                        if isinstance(pod_spec.get(c_key), list):
                            pod_spec_out[c_key] = _containers(pod_spec[c_key])
                    template_out["spec"] = pod_spec_out
                spec_out["template"] = template_out
            out["spec"] = spec_out
        return out

    def project_k8s_event(
        self,
        ev: dict[str, Any],
        *,
        salt: str,
        identity_map: IdentityMap | None = None,
        stats: ScrubStats | None = None,
    ) -> dict[str, Any]:
        """Allowlist projection of a Kubernetes Event, keeping the native Event shape.

        The free-text `message` (core/v1) and `note` (events.k8s.io/v1) fields are never
        copied. An Event whose `reason` is not on the policy allowlist is still published,
        with the reason withheld, so a reader can see that something was reported about an
        object and when.
        """

        def _ident(kind: str, name: str) -> str:
            if identity_map is not None:
                return identity_map.pseudonymize_resource(kind, name)
            return pseudonymize(kind.lower() or "obj", name, salt)

        def _ns(ns: str) -> str:
            if identity_map is not None:
                return identity_map.pseudonymize_namespace(ns)
            return pseudonymize("ns", ns, salt)

        def _ref(ref: Any) -> dict[str, Any] | None:
            if not isinstance(ref, dict):
                return None
            out_ref: dict[str, Any] = {}
            ref_kind = str(ref.get("kind") or "")
            for key in ("apiVersion", "kind", "fieldPath"):
                if isinstance(ref.get(key), str) and ref[key]:
                    out_ref[key] = self.scrub_string(ref[key], identity_map=identity_map, stats=stats)
            if ref.get("namespace"):
                out_ref["namespace"] = _ns(str(ref["namespace"]))
            if ref.get("name"):
                out_ref["name"] = _ident(ref_kind, str(ref["name"]))
            if ref.get("uid"):
                out_ref["uid"] = pseudonymize("uid", str(ref["uid"]), salt)
            return out_ref

        meta = ev.get("metadata") or {}
        out_meta: dict[str, Any] = {}
        if meta.get("name"):
            out_meta["name"] = _ident("Event", str(meta["name"]))
        if meta.get("namespace"):
            out_meta["namespace"] = _ns(str(meta["namespace"]))
        if meta.get("uid"):
            out_meta["uid"] = pseudonymize("uid", str(meta["uid"]), salt)
        if meta.get("resourceVersion"):
            out_meta["resourceVersion"] = pseudonymize("rv", str(meta["resourceVersion"]), salt)
        if meta.get("creationTimestamp"):
            out_meta["creationTimestamp"] = str(meta["creationTimestamp"])

        out: dict[str, Any] = {}
        for top_key in ("apiVersion", "kind"):
            if isinstance(ev.get(top_key), str):
                out[top_key] = ev[top_key]
        out["metadata"] = out_meta
        if isinstance(ev.get("reason"), str):
            reason = ev["reason"]
            if reason in self.policy.allowed_event_reasons:
                out["reason"] = reason
            else:
                out["reason"] = withheld_token(reason, salt, scope=("event-reason",))
                if stats:
                    stats.record_redaction("event_reason_withheld", 1)
        for ref_key in ("regarding", "related", "involvedObject"):
            projected_ref = _ref(ev.get(ref_key))
            if projected_ref is not None:
                out[ref_key] = projected_ref
        for key in ("type", "action", "reportingController", "reportingComponent"):
            val = ev.get(key)
            if isinstance(val, str) and re.fullmatch(r"[A-Za-z0-9._/\-]{1,128}", val):
                out[key] = val
        for key in (
            "eventTime",
            "firstTimestamp",
            "lastTimestamp",
            "deprecatedFirstTimestamp",
            "deprecatedLastTimestamp",
        ):
            if ev.get(key):
                out[key] = str(ev[key])
        for key in ("count", "deprecatedCount"):
            if isinstance(ev.get(key), int) and not isinstance(ev.get(key), bool):
                out[key] = ev[key]
        series = ev.get("series")
        if isinstance(series, dict):
            out["series"] = {k: series[k] for k in ("count", "lastObservedTime") if series.get(k) is not None}
        for source_key in ("source", "deprecatedSource"):
            source = ev.get(source_key)
            if isinstance(source, dict):
                src_out: dict[str, Any] = {}
                if isinstance(source.get("component"), str):
                    src_out["component"] = source["component"]
                if source.get("host"):
                    src_out["host"] = _ident("Node", str(source["host"]))
                out[source_key] = src_out
        return out

    def project_native_object(
        self,
        obj: dict[str, Any],
        *,
        salt: str,
        identity_map: IdentityMap | None = None,
        stats: ScrubStats | None = None,
        configmap_usage: ConfigMapUsage | None = None,
    ) -> dict[str, Any] | None:
        """Single entry point: project any captured Kubernetes object, keeping its native type.

        Returns None only for objects that are never published as a whole: Secrets, the
        auto-injected `kube-root-ca.crt` ConfigMap, and ConfigMaps no captured workload uses.
        """
        kind = str(obj.get("kind") or "")
        meta = obj.get("metadata") or {}
        ns = str(meta.get("namespace") or "")
        if kind == "Node":
            return self.project_k8s_node(obj, stats=stats, identity_map=identity_map, salt=salt)
        if kind == "Event":
            return self.project_k8s_event(obj, salt=salt, identity_map=identity_map, stats=stats)
        if kind in ("GatewayClass", "StorageClass", "RuntimeClass", "DeviceClass"):
            return self.project_cluster_class(obj, salt=salt, identity_map=identity_map, stats=stats)
        # A workload in a public system namespace keeps its name only when nothing owns it
        # (a platform controller). One that another object owns was generated from that
        # object and usually carries its name, so it is projected like any other workload.
        if (
            kind in ("Deployment", "DaemonSet", "StatefulSet")
            and ns in self.policy.public_system_namespaces
            and not meta.get("ownerReferences")
        ):
            return self.project_system_workload(obj, salt=salt, identity_map=identity_map, stats=stats)
        return self.project_k8s_object(
            obj,
            salt=salt,
            stats=stats,
            identity_map=identity_map,
            configmap_usage=configmap_usage,
        )

    @staticmethod
    def _dump_config_text(original: str, scrubbed: Any) -> str:
        """Re-serialize a scrubbed structured config in the format the user wrote it in."""
        if original.lstrip().startswith(("{", "[")):
            return json.dumps(scrubbed, indent=2)
        if isinstance(scrubbed, list):
            return yaml.safe_dump_all(scrubbed, sort_keys=False, default_flow_style=False, width=4096)
        return yaml.safe_dump(scrubbed, sort_keys=False, default_flow_style=False, width=4096)

    def _project_configmap_payload(
        self,
        obj: dict[str, Any],
        *,
        salt: str,
        identity_map: IdentityMap | None = None,
        stats: ScrubStats | None = None,
        configmap_usage: ConfigMapUsage | None = None,
    ) -> tuple[dict[str, str] | None, dict[str, str] | None]:
        """Projection of ConfigMap `data` / `binaryData`. Every value stays a string.

        - A key consumed as an environment variable follows the same rule as an inline
          `env` entry: published when the variable name is on the env allowlist.
        - A structured config that is an allowlisted kind (EndpointPickerConfig) or the
          file a container passes to a config flag is parsed, scrubbed as structure, and
          re-serialized: keys, values, and nesting are the user's, comments are dropped.
        - Everything else (scripts, blobs) keeps its key with a withheld marker.
        """
        meta = obj.get("metadata") or {}
        cm_ns = str(meta.get("namespace") or "")
        cm_name = str(meta.get("name") or "")
        projected_data: dict[str, str] | None = None
        raw_data = obj.get("data")
        if isinstance(raw_data, dict):
            projected_data = {}
            for ck, cv in raw_data.items():
                sck = str(ck)
                if self.is_secret_key(sck):
                    projected_data[sck] = "<REDACTED_SECRET>"
                    if stats:
                        stats.record_redaction("secret_field", 1)
                    continue

                env_names = configmap_usage.env_names_for(cm_ns, cm_name, sck) if configmap_usage else set()
                if env_names:
                    if any(self.is_secret_key(n) for n in env_names):
                        projected_data[sck] = "<REDACTED_SECRET>"
                        if stats:
                            stats.record_redaction("secret_field", 1)
                        continue
                    if any(self.is_allowed_public_env_key(n) for n in env_names):
                        projected_data[sck] = self.scrub_string(
                            str(cv), field_path=f"configmap.data.{sck}", identity_map=identity_map, stats=stats
                        )
                        continue

                parsed_docs = parse_allowlisted_configmap_yaml(cv, self.policy.allowed_configmap_yaml_kinds)
                if parsed_docs is not None:
                    scrubbed_docs = [
                        self.scrub_value(
                            doc,
                            field_path=f"configmap.data.{sck}",
                            salt=salt,
                            identity_map=identity_map,
                            stats=stats,
                        )
                        for doc in parsed_docs
                    ]
                    projected_data[sck] = self._dump_config_text(
                        str(cv), scrubbed_docs[0] if len(scrubbed_docs) == 1 else scrubbed_docs
                    )
                    continue

                if configmap_usage is not None and configmap_usage.is_config_file(cm_ns, cm_name, sck):
                    parsed_cfg = parse_structured_config_payload(cv)
                    if parsed_cfg is not None:
                        projected_data[sck] = self._dump_config_text(
                            str(cv),
                            self.scrub_value(
                                parsed_cfg,
                                field_path=f"configmap.data.{sck}",
                                salt=salt,
                                identity_map=identity_map,
                                stats=stats,
                            ),
                        )
                        continue

                projected_data[sck] = withheld_token(str(cv), salt, scope=("configmap-data", sck))
                if stats:
                    stats.record_redaction("configmap_data_withheld", 1)

        projected_bin: dict[str, str] | None = None
        raw_bin = obj.get("binaryData")
        if isinstance(raw_bin, dict):
            projected_bin = {}
            for bk, bv in raw_bin.items():
                sbk = str(bk)
                if self.is_secret_key(sbk):
                    projected_bin[sbk] = "<REDACTED_SECRET>"
                    if stats:
                        stats.record_redaction("secret_field", 1)
                else:
                    projected_bin[sbk] = withheld_token(str(bv), salt, scope=("configmap-binarydata", sbk))
                    if stats:
                        stats.record_redaction("configmap_data_withheld", 1)

        return projected_data, projected_bin

    def _project_container_status(
        self,
        cs: dict[str, Any],
        *,
        identity_map: IdentityMap | None,
        stats: ScrubStats | None,
    ) -> dict[str, Any]:
        entry: dict[str, Any] = {}
        for ck, cval in cs.items():
            if ck == "name" and isinstance(cval, str):
                entry[ck] = cval
            elif ck in ("image", "imageID") and isinstance(cval, str):
                entry[ck] = self.scrub_string(cval, identity_map=identity_map, stats=stats)
            elif ck in ("ready", "started") and isinstance(cval, bool):
                entry[ck] = cval
            elif ck == "restartCount" and isinstance(cval, int) and not isinstance(cval, bool):
                entry[ck] = cval
            elif ck in ("state", "lastState") and isinstance(cval, dict):
                safe_state: dict[str, Any] = {}
                for phase_key in ("running", "waiting", "terminated"):
                    detail = cval.get(phase_key)
                    if isinstance(detail, dict):
                        safe_state[phase_key] = {
                            dk: detail[dk]
                            for dk in ("reason", "exitCode", "signal", "startedAt", "finishedAt")
                            if detail.get(dk) is not None
                        }
                entry[ck] = safe_state
        return entry

    def _project_status(
        self,
        raw_status: dict[str, Any],
        *,
        salt: str,
        identity_map: IdentityMap | None,
        stats: ScrubStats | None,
    ) -> dict[str, Any]:
        """Allowlist projection of `status`. Free-text `message` fields, IPs and container IDs
        are never copied. The scalar fields come from the policy's `allowed_status_fields`."""
        safe_status: dict[str, Any] = {}
        scalar_fields = self.policy.allowed_status_fields
        for sk, sval in raw_status.items():
            if sk in scalar_fields:
                if isinstance(sval, bool):
                    continue
                if isinstance(sval, int):
                    safe_status[sk] = sval
                elif isinstance(sval, str):
                    safe_status[sk] = self.scrub_string(sval, identity_map=identity_map, stats=stats)
            elif sk == "capacity" and isinstance(sval, dict):
                safe_status[sk] = {str(k): str(v) for k, v in sval.items()}
            elif sk == "conditions" and isinstance(sval, list):
                safe_status[sk] = [
                    {
                        ck: cond[ck]
                        for ck in ("type", "status", "reason", "lastTransitionTime", "observedGeneration")
                        if cond.get(ck) is not None
                    }
                    for cond in sval
                    if isinstance(cond, dict)
                ]
            elif sk in ("containerStatuses", "initContainerStatuses", "ephemeralContainerStatuses") and isinstance(sval, list):
                safe_status[sk] = [
                    self._project_container_status(cs, identity_map=identity_map, stats=stats)
                    for cs in sval
                    if isinstance(cs, dict)
                ]
            elif sk == "resourceClaimStatuses" and isinstance(sval, list):
                claims: list[dict[str, Any]] = []
                for claim in sval:
                    if not isinstance(claim, dict):
                        continue
                    claim_out: dict[str, Any] = {}
                    if isinstance(claim.get("name"), str):
                        claim_out["name"] = claim["name"]
                    if isinstance(claim.get("resourceClaimName"), str) and claim["resourceClaimName"]:
                        claim_out["resourceClaimName"] = (
                            identity_map.pseudonymize_resource("ResourceClaim", claim["resourceClaimName"])
                            if identity_map is not None
                            else pseudonymize("resourceclaim", claim["resourceClaimName"], salt)
                        )
                    claims.append(claim_out)
                safe_status[sk] = claims
        return safe_status

    def project_k8s_object(
        self,
        obj: dict[str, Any],
        *,
        salt: str,
        stats: ScrubStats | None = None,
        identity_map: IdentityMap | None = None,
        configmap_usage: ConfigMapUsage | None = None,
    ) -> dict[str, Any] | None:
        """Projection of a namespaced workload object, Pod, ConfigMap, or custom resource.

        `metadata` and `status` are allowlist projections. `spec` is copied field for field
        with the scrub rules applied (so anything the user configured stays where they set
        it). Kinds that keep their content outside `spec` (for example EndpointSlice)
        publish only `metadata` and `status`.

        Returns None for Secret objects, kube-root-ca.crt, and ConfigMaps that no captured
        workload uses (when `configmap_usage` is provided).
        """
        kind = str(obj.get("kind") or "")
        meta_name = str((obj.get("metadata") or {}).get("name", ""))
        if kind == "Secret" or (kind == "ConfigMap" and meta_name == "kube-root-ca.crt"):
            if stats:
                stats.dropped_objects_count += 1
            return None
        if kind == "ConfigMap" and configmap_usage is not None and not is_configmap_mounted(obj, configmap_usage.mounted):
            if stats:
                stats.dropped_objects_count += 1
            return None
        if kind == "Node":
            return self.project_k8s_node(obj, stats=stats, identity_map=identity_map, salt=salt)

        projected: dict[str, Any] = {}
        for top_key in ("apiVersion", "kind"):
            if isinstance(obj.get(top_key), str):
                projected[top_key] = obj[top_key]
        projected["metadata"] = self._project_k8s_metadata(
            obj.get("metadata") or {},
            kind=kind,
            salt=salt,
            identity_map=identity_map,
            stats=stats,
            include_owner_refs=True,
        )

        if kind == "ConfigMap":
            p_data, p_bin = self._project_configmap_payload(
                obj,
                salt=salt,
                identity_map=identity_map,
                stats=stats,
                configmap_usage=configmap_usage,
            )
            if p_data is not None:
                projected["data"] = p_data
            if p_bin is not None:
                projected["binaryData"] = p_bin
            if isinstance(obj.get("immutable"), bool):
                projected["immutable"] = obj["immutable"]
        elif isinstance(obj.get("spec"), dict):
            projected["spec"] = self.scrub_value(
                obj["spec"],
                field_path="spec",
                salt=salt,
                identity_map=identity_map,
                stats=stats,
            )

        raw_status = obj.get("status")
        if isinstance(raw_status, dict):
            safe_status = self._project_status(raw_status, salt=salt, identity_map=identity_map, stats=stats)
            if safe_status:
                projected["status"] = safe_status

        return projected

    def scrub_out_of_band_payload(
        self,
        payload: Any,
        *,
        salt: str,
        identity_map: IdentityMap | None = None,
        stats: ScrubStats | None = None,
    ) -> Any:
        """Scrub a verbatim out-of-band API response (Substrate ateapi, Ray Dashboard, engine info).

        Rules key off the fields present in the payload, never off a label describing it.
        """
        data = copy.deepcopy(payload)
        if isinstance(data, dict):
            if data.get("atespace"):
                data["atespace"] = pseudonymize("atespace", str(data["atespace"]), salt)
            for tpl in data.get("actor_templates") or []:
                if isinstance(tpl, dict):
                    meta = tpl.get("metadata")
                    if isinstance(meta, dict):
                        if meta.get("atespace"):
                            meta["atespace"] = pseudonymize("atespace", str(meta["atespace"]), salt)
                        if meta.get("name"):
                            meta["name"] = pseudonymize("actortemplate", str(meta["name"]), salt)
                    if isinstance(tpl.get("containers"), list):
                        tpl["containers"] = self.scrub_value(
                            tpl["containers"],
                            field_path="actor_template.containers",
                            salt=salt,
                            identity_map=identity_map,
                            stats=stats,
                        )
                    if isinstance(tpl.get("snapshotConfig"), dict):
                        tpl["snapshotConfig"] = self.scrub_value(
                            tpl["snapshotConfig"],
                            field_path="actor_template.snapshotConfig",
                            salt=salt,
                            identity_map=identity_map,
                            stats=stats,
                        )
            for pol in data.get("egress_policies") or []:
                if isinstance(pol, dict):
                    for rule in pol.get("rules") or []:
                        if isinstance(rule, dict):
                            for proto_key in ("http", "https", "tls_passthrough", "tlsPassthrough"):
                                block = rule.get(proto_key)
                                if isinstance(block, dict) and isinstance(block.get("hostnames"), list):
                                    block["hostnames"] = [pseudonymize("host", str(h), salt) for h in block["hostnames"]]
                                    if stats:
                                        stats.record_redaction("egress_hostname", len(block["hostnames"]))
                    pol.pop("credentialHeaders", None)
                    pol.pop("credential_headers", None)
            if "access_policies" in data:
                redacted = self._redact_strings(
                    data["access_policies"],
                    marker="<REDACTED_ACCESS_POLICY>",
                    name_kind=None,
                    salt=salt,
                    identity_map=identity_map,
                    stats=stats,
                )
                if redacted is _OMIT:
                    data.pop("access_policies")
                else:
                    data["access_policies"] = redacted
                if stats:
                    stats.record_redaction("access_policy", 1)
        return self.scrub_value(
            data,
            field_path="out_of_band",
            salt=salt,
            identity_map=identity_map,
            stats=stats,
        )

    def audit_serialized_json(
        self,
        serialized: str,
        *,
        allow_emails: bool = False,
    ) -> list[str]:
        """Verify zero leaked sensitive patterns, confidential flags, or unreleased hardware.

        Audits unescaped JSON string leaves so JSON escape sequences (such as `\\"http://\\"`)
        never trigger false positives.
        """
        try:
            parsed = json.loads(serialized)
            strings = _iter_json_strings(parsed)
        except Exception:
            strings = [serialized]

        reasons: list[str] = []
        seen: set[str] = set()

        def _add(reason: str) -> None:
            if reason not in seen:
                seen.add(reason)
                reasons.append(reason)

        for tok in self.policy.confidential_flag_tokens:
            if any(tok in s.lower() for s in strings):
                _add(f"confidential_flag_detected:{tok}")

        for name, pat, _ in self.policy.sensitive_patterns:
            if name == "email" and allow_emails:
                continue
            if any(pat.search(s) for s in strings):
                _add(f"sensitive_pattern_detected:{name}")

        lowered = [s.lower() for s in strings]
        for blocked in self.policy.blocked_hardware_substrings:
            if any(blocked in s for s in lowered):
                _add(f"unreleased_hardware_blocked:{blocked}")
        return reasons


def anonymize_run_bundle(
    benchmark_report_dict: dict[str, Any],
    stack_record: Any,
    *,
    policy: ScrubPolicy | None = None,
    salt: str | None = None,
) -> tuple[dict[str, Any], Any]:
    """Scrub a benchmark-report dict and StackRecord together using ONE per-run salt.

    Guarantees run.cid and run.pid pseudonymize identically across both files so
    joins survive scrubbing, while preserving attribution emails on allowlisted paths
    (e.g. run.submitter) and stripping emails everywhere else.
    """
    scrubber = PolicyScrubber(policy)
    run_salt = salt or generate_run_salt()

    scrubbed_record = stack_record.anonymize(policy=scrubber.policy, salt=run_salt)
    report_copy = copy.deepcopy(benchmark_report_dict)
    run_block = report_copy.get("run")
    if isinstance(run_block, dict):
        if run_block.get("cid"):
            run_block["cid"] = pseudonymize("cid", str(run_block["cid"]), run_salt)
        if run_block.get("pid"):
            run_block["pid"] = pseudonymize("pid", str(run_block["pid"]), run_salt)
        if run_block.get("user"):
            run_block["user"] = pseudonymize("user", str(run_block["user"]), run_salt)
    report_copy = scrubber.scrub_value(report_copy, field_path="")
    return report_copy, scrubbed_record
