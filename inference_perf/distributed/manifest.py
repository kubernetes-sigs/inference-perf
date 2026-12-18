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
"""Pinned dataset and trace manifests for deterministic distributed runs.

Mutable remote or shared paths (globs, PVCs, S3 prefixes, HuggingFace datasets)
can resolve differently across pods if files change or list in different order.
The coordinator resolves the manifest once and ships the pinned digests to every
worker, which verifies every file before signaling stage readiness.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional, Sequence

from inference_perf.config import Config, DataGenType
from inference_perf.datagen.base import SessionGenerator
from inference_perf.datagen.replay.remote_trace_store import is_remote


class ManifestVerificationError(RuntimeError):
    """Raised when a worker's view of pinned dataset or trace files disagrees with the coordinator."""


@dataclass(frozen=True)
class PinnedFile:
    """One resolved data or trace file with its content digest or remote ETag."""

    uri: str
    digest_kind: str  # "sha256" for local/PVC files, "etag" for S3 objects
    digest: str
    byte_size: int


@dataclass(frozen=True)
class PinnedManifest:
    """Immutable data-source snapshot pinned by the coordinator at run startup."""

    data_type: str
    hf_dataset_path: Optional[str] = None
    hf_revision: Optional[str] = None
    files: tuple[PinnedFile, ...] = field(default_factory=tuple)

    def to_json(self) -> str:
        payload = {
            "data_type": self.data_type,
            "hf_dataset_path": self.hf_dataset_path,
            "hf_revision": self.hf_revision,
            "files": [asdict(f) for f in self.files],
        }
        return json.dumps(payload, sort_keys=True)

    @classmethod
    def from_json(cls, raw: str) -> "PinnedManifest":
        data = json.loads(raw)
        if not isinstance(data, dict):
            raise ValueError("PinnedManifest JSON must be an object.")
        raw_files = data.get("files", [])
        files: list[PinnedFile] = []
        for entry in raw_files:
            files.append(
                PinnedFile(
                    uri=str(entry["uri"]),
                    digest_kind=str(entry["digest_kind"]),
                    digest=str(entry["digest"]),
                    byte_size=int(entry["byte_size"]),
                )
            )
        hf_path = data.get("hf_dataset_path")
        hf_rev = data.get("hf_revision")
        return cls(
            data_type=str(data["data_type"]),
            hf_dataset_path=str(hf_path) if hf_path is not None else None,
            hf_revision=str(hf_rev) if hf_rev is not None else None,
            files=tuple(files),
        )


def sha256_file(path: Path) -> tuple[str, int]:
    """Compute hex SHA-256 and byte length of a local or PVC-mounted file."""
    hasher = hashlib.sha256()
    total = 0
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            hasher.update(chunk)
            total += len(chunk)
    return hasher.hexdigest(), total


def _collect_local_files(entries: Sequence[str], directory: Optional[str]) -> list[Path]:
    paths: list[Path] = []
    for entry in entries:
        if is_remote(entry):
            continue
        p = Path(entry)
        if p.is_dir():
            paths.extend(sorted(f for f in p.rglob("*") if f.is_file()))
        elif p.is_file():
            paths.append(p)
        else:
            raise FileNotFoundError(f"Configured data/trace path does not exist on coordinator: {entry}")
    if directory and not is_remote(directory):
        d = Path(directory)
        if not d.is_dir():
            raise FileNotFoundError(f"Configured trace directory does not exist on coordinator: {directory}")
        paths.extend(sorted(f for f in d.rglob("*") if f.is_file()))
    # Deduplicate while preserving deterministic sorted order.
    seen: set[Path] = set()
    unique: list[Path] = []
    for p in sorted(paths, key=lambda item: str(item)):
        resolved = p.resolve()
        if resolved not in seen:
            seen.add(resolved)
            unique.append(p)
    return unique


def _head_s3_object(uri: str) -> PinnedFile:
    import boto3

    without_scheme = uri[len("s3://") :]
    bucket, _, key = without_scheme.partition("/")
    if not bucket or not key:
        raise ValueError(f"Invalid S3 URI: {uri}")
    client = boto3.client("s3")
    resp = client.head_object(Bucket=bucket, Key=key)
    etag = str(resp.get("ETag", "")).strip('"')
    size = int(resp.get("ContentLength", 0))
    return PinnedFile(uri=uri, digest_kind="etag", digest=etag, byte_size=size)


def _expand_s3_uris(entries: Sequence[str], directory: Optional[str]) -> list[str]:
    remote_entries = [e for e in entries if is_remote(e)]
    if directory and is_remote(directory):
        remote_entries.append(directory)
    if not remote_entries:
        return []
    import boto3

    client = boto3.client("s3")
    resolved: list[str] = []
    for uri in remote_entries:
        without_scheme = uri[len("s3://") :]
        bucket, _, key = without_scheme.partition("/")
        if "*" in key or key.endswith("/") or not key:
            prefix = key.split("*", 1)[0]
            paginator = client.get_paginator("list_objects_v2")
            for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
                for obj in page.get("Contents", []):
                    obj_key = str(obj["Key"])
                    if not obj_key.endswith("/"):
                        resolved.append(f"s3://{bucket}/{obj_key}")
        else:
            resolved.append(uri)
    return sorted(set(resolved))


def build_pinned_manifest(config: Config) -> PinnedManifest:
    """Resolve all file-backed and remote data/trace inputs into a digest-pinned manifest."""
    data = config.data
    files: list[PinnedFile] = []
    hf_path: Optional[str] = None
    hf_rev: Optional[str] = None

    if data.path:
        path_obj = Path(data.path)
        if path_obj.exists():
            if path_obj.is_file():
                digest, size = sha256_file(path_obj)
                files.append(PinnedFile(uri=str(path_obj), digest_kind="sha256", digest=digest, byte_size=size))
            elif path_obj.is_dir():
                for child in sorted(f for f in path_obj.rglob("*") if f.is_file()):
                    digest, size = sha256_file(child)
                    files.append(PinnedFile(uri=str(child), digest_kind="sha256", digest=digest, byte_size=size))
        elif is_remote(data.path):
            for uri in _expand_s3_uris([data.path], None):
                files.append(_head_s3_object(uri))
        else:
            # HuggingFace dataset repo path (or identifier resolved by datasets).
            hf_path = data.path

    trace_files: list[str] = []
    trace_dir: Optional[str] = None
    if data.type == DataGenType.OTelTraceReplay and data.otel_trace_replay is not None:
        trace_files = list(data.otel_trace_replay.trace_files or [])
        trace_dir = data.otel_trace_replay.trace_directory
    elif data.type == DataGenType.WekaTraceReplay and data.weka_trace_replay is not None:
        trace_files = list(data.weka_trace_replay.trace_files or [])
        trace_dir = data.weka_trace_replay.trace_directory
    elif data.type == DataGenType.TraceLabTraceReplay and data.tracelab_trace_replay is not None:
        trace_files = list(data.tracelab_trace_replay.trace_files or [])
        trace_dir = data.tracelab_trace_replay.trace_directory
        if data.tracelab_trace_replay.hf_dataset_path:
            hf_path = str(data.tracelab_trace_replay.hf_dataset_path)

    if trace_files or trace_dir:
        for local_path in _collect_local_files(trace_files, trace_dir):
            digest, size = sha256_file(local_path)
            files.append(PinnedFile(uri=str(local_path), digest_kind="sha256", digest=digest, byte_size=size))
        for remote_uri in _expand_s3_uris(trace_files, trace_dir):
            files.append(_head_s3_object(remote_uri))

    return PinnedManifest(
        data_type=data.type.value,
        hf_dataset_path=hf_path,
        hf_revision=hf_rev,
        files=tuple(sorted(files, key=lambda item: item.uri)),
    )


def verify_pinned_manifest(manifest: PinnedManifest) -> None:
    """Verify every pinned file exists locally or on S3 and matches the coordinator's digest."""
    for pinned in manifest.files:
        if pinned.digest_kind == "sha256":
            path = Path(pinned.uri)
            if not path.is_file():
                raise ManifestVerificationError(
                    f"Pinned file missing on worker: {pinned.uri}. Ensure all workers mount the same data path."
                )
            digest, size = sha256_file(path)
            if digest != pinned.digest or size != pinned.byte_size:
                raise ManifestVerificationError(
                    f"Pinned file digest mismatch for {pinned.uri}: expected sha256={pinned.digest} "
                    f"({pinned.byte_size} bytes), got sha256={digest} ({size} bytes)."
                )
        elif pinned.digest_kind == "etag":
            current = _head_s3_object(pinned.uri)
            if current.digest != pinned.digest or current.byte_size != pinned.byte_size:
                raise ManifestVerificationError(
                    f"Pinned S3 object changed for {pinned.uri}: expected etag={pinned.digest} "
                    f"({pinned.byte_size} bytes), got etag={current.digest} ({current.byte_size} bytes)."
                )
        else:
            raise ManifestVerificationError(f"Unsupported digest kind {pinned.digest_kind!r} for {pinned.uri}.")


@dataclass(frozen=True)
class SessionPlanItem:
    """One session queued for dynamic assignment to workers."""

    session_index: int
    session_id: str
    estimated_cost: int


def plan_sessions_lpt(
    datagen: SessionGenerator,
    start_cursor: int,
    count: int,
) -> list[SessionPlanItem]:
    """Order sessions longest-processing-time-first (LPT) to reduce multi-host drain tails.

    Uses ``num_events`` (or ``total_prompt_tokens`` when available) from
    ``get_session_info`` as the cost estimate, breaking ties deterministically
    by ``session_index``.
    """
    items: list[SessionPlanItem] = []
    for idx in range(start_cursor, start_cursor + count):
        info = datagen.get_session_info(idx)
        session_id = str(info.get("session_id", f"session_{idx}"))
        cost_raw = info.get("num_events", 1)
        cost = int(cost_raw) if isinstance(cost_raw, (int, float)) else 1
        items.append(SessionPlanItem(session_index=idx, session_id=session_id, estimated_cost=max(1, cost)))
    items.sort(key=lambda item: (-item.estimated_cost, item.session_index))
    return items
