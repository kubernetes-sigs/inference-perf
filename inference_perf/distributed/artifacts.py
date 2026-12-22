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
"""Streamed, compressed request-log chunks and memory-bounded fleet aggregation.

Aligned with the Durable Artifacts design (llm-d-benchmark#2107 / #2184):
* Workers run ``correct_streamed_response_metrics`` locally and discard raw
  prompt/response bodies before writing compact JSONL records into append-only,
  independently readable gzip chunks (each with a SHA-256 content digest).
* Chunks are flushed periodically so worker RAM stays flat and crash forensics
  retain every closed chunk up to the point of failure.
* On a clean run, the coordinator streams closed chunks into compact typed array
  accumulators (``array('d')`` / ``array('f')``) rather than instantiating
  millions of Pydantic ``RequestLifecycleMetric`` objects in memory, keeping
  coordinator RAM bounded while computing exact fleet percentiles.
* On any worker loss or failure, the coordinator writes ``run_manifest.json``
  with ``status: "FAILED"`` and emits no summary or Benchmark Report.
"""

from __future__ import annotations

import array
import gzip
import hashlib
import json
import time
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Iterator, Mapping, Optional, Sequence

import numpy as np

from inference_perf.apis import (
    ErrorResponseInfo,
    InferenceInfo,
    RequestLifecycleMetric,
    SessionLifecycleMetric,
    StreamedResponseMetrics,
    UnaryResponseMetrics,
)
from inference_perf.apis.base import is_stage_teardown_cancelled
from inference_perf.config import GoodputConfig
from inference_perf.payloads import RequestMetrics, Text
from inference_perf.reportgen.base import (
    SERVER_OUTPUT_TOKEN_KEYS,
    SERVER_PROMPT_TOKEN_KEYS,
    build_error_counts,
    compute_request_latency_metrics,
    correct_streamed_response_metrics,
    effective_output_tokens,
    extract_cached_prompt_tokens,
    first_content_token_time,
    reported_output_tokens,
    summarize,
)
from inference_perf.utils.custom_tokenizer import CustomTokenizer

_MAX_ERROR_MSG_BYTES = 2048
_SLO_NAME_TO_METRIC = (
    ("time_to_first_token", "ttft"),
    ("time_per_output_token", "tpot"),
    ("normalized_time_per_output_token", "ntpot"),
    ("request_latency", "request_latency"),
    ("inter_token_latency", "itl"),
)


def _extract_server_count(server_usage: Optional[Mapping[str, object]], keys: tuple[str, ...]) -> Optional[int]:
    if not server_usage:
        return None
    for key in keys:
        val = server_usage.get(key)
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            return int(val)
    return None


@dataclass(frozen=True)
class CompactRequestRecord:
    """Compact, body-free request record emitted by workers into closed gzip chunks."""

    stage_id: int
    start_time: float
    end_time: float
    scheduled_time: float
    request_size_bytes: int
    input_tokens: int
    output_len: int
    reported_output_tokens: int
    effective_output_tokens: int
    server_prompt_tokens: Optional[int]
    server_output_tokens: Optional[int]
    client_fallback_prompt: bool
    client_fallback_output: bool
    streamed: bool
    token_ids_returned: bool
    has_tool_calls: bool
    token_count_mismatch: bool
    tool_token_count_mismatch: bool
    request_latency: float
    ttft: Optional[float]
    ttfo: Optional[float]
    tpot: Optional[float]
    ntpot: Optional[float]
    itl: Optional[float]
    inter_token_latencies: tuple[float, ...]
    first_content_token_time: Optional[float]
    error_type: Optional[str]
    error_msg: Optional[str]
    cancelled: bool
    retries_attempted: int
    retries_recovered: bool
    retry_wasted_sec: Optional[float]
    session_id: Optional[str]
    request_session_id: Optional[str]
    graph_event_id: Optional[str]
    lora_adapter: Optional[str]
    cached_prompt_tokens: Optional[int]
    cacheable_prompt_tokens: Optional[int]
    ttft_slo_sec: Optional[float]
    tpot_slo_sec: Optional[float]
    request_latency_slo_sec: Optional[float]
    labels: dict[str, str] = field(default_factory=dict)

    def to_json_line(self) -> bytes:
        """Encode as a single compact UTF-8 JSON line without dataclasses.asdict deepcopy overhead."""
        return (json.dumps(self.__dict__, separators=(",", ":")) + "\n").encode("utf-8")

    @classmethod
    def from_json_line(cls, raw: str) -> "CompactRequestRecord":
        obj = json.loads(raw)
        if not isinstance(obj, dict):
            raise ValueError("CompactRequestRecord JSON line must decode to an object.")
        raw_itls = obj.get("inter_token_latencies", [])
        itls = tuple(float(v) for v in raw_itls) if isinstance(raw_itls, list) else ()
        raw_labels = obj.get("labels", {})
        labels = {str(k): str(v) for k, v in raw_labels.items()} if isinstance(raw_labels, dict) else {}
        return cls(
            stage_id=int(obj["stage_id"]),
            start_time=float(obj["start_time"]),
            end_time=float(obj["end_time"]),
            scheduled_time=float(obj["scheduled_time"]),
            request_size_bytes=int(obj["request_size_bytes"]),
            input_tokens=int(obj["input_tokens"]),
            output_len=int(obj["output_len"]),
            reported_output_tokens=int(obj["reported_output_tokens"]),
            effective_output_tokens=int(obj["effective_output_tokens"]),
            server_prompt_tokens=int(obj["server_prompt_tokens"]) if obj.get("server_prompt_tokens") is not None else None,
            server_output_tokens=int(obj["server_output_tokens"]) if obj.get("server_output_tokens") is not None else None,
            client_fallback_prompt=bool(obj["client_fallback_prompt"]),
            client_fallback_output=bool(obj["client_fallback_output"]),
            streamed=bool(obj["streamed"]),
            token_ids_returned=bool(obj["token_ids_returned"]),
            has_tool_calls=bool(obj["has_tool_calls"]),
            token_count_mismatch=bool(obj["token_count_mismatch"]),
            tool_token_count_mismatch=bool(obj["tool_token_count_mismatch"]),
            request_latency=float(obj["request_latency"]),
            ttft=float(obj["ttft"]) if obj.get("ttft") is not None else None,
            ttfo=float(obj["ttfo"]) if obj.get("ttfo") is not None else None,
            tpot=float(obj["tpot"]) if obj.get("tpot") is not None else None,
            ntpot=float(obj["ntpot"]) if obj.get("ntpot") is not None else None,
            itl=float(obj["itl"]) if obj.get("itl") is not None else None,
            inter_token_latencies=itls,
            first_content_token_time=(
                float(obj["first_content_token_time"]) if obj.get("first_content_token_time") is not None else None
            ),
            error_type=str(obj["error_type"]) if obj.get("error_type") is not None else None,
            error_msg=str(obj["error_msg"]) if obj.get("error_msg") is not None else None,
            cancelled=bool(obj["cancelled"]),
            retries_attempted=int(obj["retries_attempted"]),
            retries_recovered=bool(obj["retries_recovered"]),
            retry_wasted_sec=float(obj["retry_wasted_sec"]) if obj.get("retry_wasted_sec") is not None else None,
            session_id=str(obj["session_id"]) if obj.get("session_id") is not None else None,
            request_session_id=str(obj["request_session_id"]) if obj.get("request_session_id") is not None else None,
            graph_event_id=str(obj["graph_event_id"]) if obj.get("graph_event_id") is not None else None,
            lora_adapter=str(obj["lora_adapter"]) if obj.get("lora_adapter") is not None else None,
            cached_prompt_tokens=int(obj["cached_prompt_tokens"]) if obj.get("cached_prompt_tokens") is not None else None,
            cacheable_prompt_tokens=(
                int(obj["cacheable_prompt_tokens"]) if obj.get("cacheable_prompt_tokens") is not None else None
            ),
            ttft_slo_sec=float(obj["ttft_slo_sec"]) if obj.get("ttft_slo_sec") is not None else None,
            tpot_slo_sec=float(obj["tpot_slo_sec"]) if obj.get("tpot_slo_sec") is not None else None,
            request_latency_slo_sec=(
                float(obj["request_latency_slo_sec"]) if obj.get("request_latency_slo_sec") is not None else None
            ),
            labels=labels,
        )

    def to_lightweight_lifecycle_metric(self) -> RequestLifecycleMetric:
        """Reconstruct a body-free ``RequestLifecycleMetric`` for BR v0.2 or session enrichment."""
        server_usage: Optional[dict[str, object]] = None
        if (
            self.server_prompt_tokens is not None
            or self.server_output_tokens is not None
            or self.cached_prompt_tokens is not None
        ):
            server_usage = {}
            if self.server_prompt_tokens is not None:
                server_usage["prompt_tokens"] = self.server_prompt_tokens
            if self.server_output_tokens is not None:
                server_usage["completion_tokens"] = self.server_output_tokens
            if self.cached_prompt_tokens is not None:
                server_usage["prompt_tokens_details"] = {"cached_tokens": self.cached_prompt_tokens}

        response_metrics: Optional[UnaryResponseMetrics | StreamedResponseMetrics] = None
        if self.error_type is None:
            if self.streamed:
                token_times: list[float] = []
                if self.ttft is not None:
                    t = self.start_time + self.ttft
                    token_times.append(t)
                    for delta in self.inter_token_latencies:
                        t += delta
                        token_times.append(t)
                chunk_times: list[float] = []
                if self.first_content_token_time is not None:
                    chunk_times.append(self.first_content_token_time)
                response_metrics = StreamedResponseMetrics(
                    output_tokens=self.output_len,
                    server_usage=server_usage,
                    output_token_times=token_times,
                    chunk_times=chunk_times,
                    has_tool_calls=self.has_tool_calls,
                    token_ids_returned=self.token_ids_returned,
                )
            else:
                response_metrics = UnaryResponseMetrics(
                    output_tokens=self.output_len,
                    server_usage=server_usage,
                )

        info = InferenceInfo(
            request_metrics=RequestMetrics(text=Text(input_tokens=self.input_tokens)),
            response_metrics=response_metrics,
            lora_adapter=self.lora_adapter,
            graph_event_id=self.graph_event_id,
            labels=dict(self.labels),
            retries_attempted=self.retries_attempted,
            retries_recovered=self.retries_recovered,
            retry_wasted_sec=self.retry_wasted_sec,
        )
        error = (
            ErrorResponseInfo(error_type=self.error_type, error_msg=self.error_msg or "")
            if self.error_type is not None
            else None
        )
        return RequestLifecycleMetric(
            stage_id=self.stage_id,
            session_id=self.session_id,
            request_session_id=self.request_session_id,
            request_data="",
            response_data=None,
            info=info,
            error=error,
            start_time=self.start_time,
            end_time=self.end_time,
            scheduled_time=self.scheduled_time,
            ttft_slo_sec=self.ttft_slo_sec,
            tpot_slo_sec=self.tpot_slo_sec,
            request_latency_slo_sec=self.request_latency_slo_sec,
        )


def compact_from_lifecycle_metric(
    metric: RequestLifecycleMetric,
    tokenizer: Optional[CustomTokenizer] = None,
    *,
    use_server_output_tokens: bool = False,
) -> CompactRequestRecord:
    """Correct streamed timings on the worker and strip bulky raw bodies into a compact record."""
    cancelled = is_stage_teardown_cancelled(metric.error)
    token_mismatch = False
    tool_mismatch = False
    ttft: Optional[float] = None
    ttfo: Optional[float] = None
    tpot: Optional[float] = None
    ntpot: Optional[float] = None
    itl: Optional[float] = None
    itl_deltas: tuple[float, ...] = ()
    first_content_ts: Optional[float] = None
    streamed = False
    token_ids_returned = False
    has_tool_calls = False

    if metric.error is None:
        mismatched = correct_streamed_response_metrics(metric, tokenizer)
        if isinstance(metric.info.response_metrics, StreamedResponseMetrics):
            streamed = True
            token_ids_returned = metric.info.response_metrics.token_ids_returned
            has_tool_calls = metric.info.response_metrics.has_tool_calls
            first_content_ts = first_content_token_time(metric.info.response_metrics)
        if mismatched:
            if has_tool_calls:
                tool_mismatch = True
            else:
                token_mismatch = True

        latency = compute_request_latency_metrics(metric, use_server_output_tokens)
        req_latency = float(latency["request_latency"])
        ttft = float(latency["time_to_first_token"]) if latency["time_to_first_token"] is not None else None
        ttfo = float(latency["time_to_first_output_token"]) if latency["time_to_first_output_token"] is not None else None
        tpot = float(latency["time_per_output_token"]) if latency["time_per_output_token"] is not None else None
        ntpot = (
            float(latency["normalized_time_per_output_token"])
            if latency["normalized_time_per_output_token"] is not None
            else None
        )
        itl = float(latency["inter_token_latency"]) if latency["inter_token_latency"] is not None else None
        raw_deltas = latency["inter_token_latency_deltas"]
        itl_deltas = tuple(float(d) for d in raw_deltas) if isinstance(raw_deltas, list) else ()
    else:
        req_latency = metric.end_time - metric.start_time

    resp = metric.info.response_metrics
    server_usage = resp.server_usage if resp is not None else None
    srv_prompt = _extract_server_count(server_usage, SERVER_PROMPT_TOKEN_KEYS)
    srv_output = _extract_server_count(server_usage, SERVER_OUTPUT_TOKEN_KEYS)
    cache_pair = extract_cached_prompt_tokens(server_usage) if metric.error is None else None
    output_len = int(resp.output_tokens) if resp is not None else 0
    rep_out_raw = reported_output_tokens(resp) if metric.error is None else None
    rep_out = int(rep_out_raw) if rep_out_raw is not None else 0
    eff_out = int(effective_output_tokens(resp, use_server_output_tokens)) if metric.error is None else 0

    err_type: Optional[str] = None
    err_msg: Optional[str] = None
    if metric.error is not None:
        err_type = metric.error.error_type
        err_msg = metric.error.error_msg[:_MAX_ERROR_MSG_BYTES]

    return CompactRequestRecord(
        stage_id=metric.stage_id if metric.stage_id is not None else 0,
        start_time=metric.start_time,
        end_time=metric.end_time,
        scheduled_time=metric.scheduled_time,
        request_size_bytes=len(metric.request_data.encode("utf-8")) if metric.request_data else 0,
        input_tokens=int(metric.info.request_metrics.text.input_tokens),
        output_len=output_len,
        reported_output_tokens=rep_out,
        effective_output_tokens=eff_out,
        server_prompt_tokens=srv_prompt,
        server_output_tokens=srv_output,
        client_fallback_prompt=(metric.error is None and srv_prompt is None),
        client_fallback_output=(metric.error is None and srv_output is None),
        streamed=streamed,
        token_ids_returned=token_ids_returned,
        has_tool_calls=has_tool_calls,
        token_count_mismatch=token_mismatch,
        tool_token_count_mismatch=tool_mismatch,
        request_latency=req_latency,
        ttft=ttft,
        ttfo=ttfo,
        tpot=tpot,
        ntpot=ntpot,
        itl=itl,
        inter_token_latencies=itl_deltas,
        first_content_token_time=first_content_ts,
        error_type=err_type,
        error_msg=err_msg,
        cancelled=cancelled,
        retries_attempted=int(metric.info.retries_attempted),
        retries_recovered=bool(metric.info.retries_recovered),
        retry_wasted_sec=metric.info.retry_wasted_sec,
        session_id=metric.session_id,
        request_session_id=metric.request_session_id,
        graph_event_id=metric.info.graph_event_id,
        lora_adapter=metric.info.lora_adapter,
        cached_prompt_tokens=cache_pair[0] if cache_pair is not None else None,
        cacheable_prompt_tokens=cache_pair[1] if cache_pair is not None else None,
        ttft_slo_sec=metric.ttft_slo_sec,
        tpot_slo_sec=metric.tpot_slo_sec,
        request_latency_slo_sec=metric.request_latency_slo_sec,
        labels=dict(metric.info.labels),
    )


@dataclass(frozen=True)
class ClosedArtifactChunk:
    """Metadata and bytes of one closed, immutable gzip request-log chunk."""

    chunk_id: str
    stage_id: int
    worker_rank: int
    sha256: str
    byte_size: int
    record_count: int
    relative_path: str
    compressed_bytes: bytes = b""
    streamed_via_rpc: bool = False


@dataclass(frozen=True, slots=True)
class SealedChunkBuffer:
    """Immutable raw JSONL snapshot handed off to background C gzip/SHA-256 compression."""

    raw_bytes: bytes
    chunk_id: str
    stage_id: int
    worker_rank: int
    record_count: int
    relative_path: str
    output_dir: Optional[Path]
    compresslevel: int


def compress_sealed_chunk(sealed: SealedChunkBuffer) -> ClosedArtifactChunk:
    """Compress a sealed JSONL buffer with zlib, hash with SHA-256, and optionally persist atomically.

    Intended to run off the event loop in a single-thread executor: zlib compression,
    OpenSSL SHA-256 hashing, and filesystem writes release the CPython GIL so mid-stage
    chunk flushes do not stall HTTP/SSE dispatch pacing.
    """
    compressed = gzip.compress(sealed.raw_bytes, compresslevel=sealed.compresslevel)
    digest = hashlib.sha256(compressed).hexdigest()
    if sealed.output_dir is not None:
        target = sealed.output_dir / sealed.relative_path
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp_target = target.with_suffix(".gz.tmp")
        tmp_target.write_bytes(compressed)
        tmp_target.replace(target)
    return ClosedArtifactChunk(
        chunk_id=sealed.chunk_id,
        stage_id=sealed.stage_id,
        worker_rank=sealed.worker_rank,
        sha256=digest,
        byte_size=len(compressed),
        record_count=sealed.record_count,
        relative_path=sealed.relative_path,
        compressed_bytes=b"" if sealed.output_dir is not None else compressed,
        streamed_via_rpc=sealed.output_dir is None,
    )


class GzipChunkWriter:
    """Buffers compact request records and flushes closed, digest-verified gzip chunks."""

    def __init__(
        self,
        run_id: str,
        stage_id: int,
        worker_rank: int,
        *,
        max_records: int = 10_000,
        max_interval_sec: float = 10.0,
        output_dir: Optional[Path] = None,
        on_chunk_closed: Optional[Callable[[ClosedArtifactChunk], None]] = None,
        compresslevel: int = 1,
    ) -> None:
        self.run_id = run_id
        self.stage_id = stage_id
        self.worker_rank = worker_rank
        self.max_records = max_records
        self.max_interval_sec = max_interval_sec
        self.output_dir = output_dir
        self._on_chunk_closed = on_chunk_closed
        self.compresslevel = compresslevel

        self._buffer = bytearray()
        self._buffered_count = 0
        self._last_flush_mono = time.monotonic()
        self._chunk_seq = 0
        self.closed_chunks: list[ClosedArtifactChunk] = []

    def append_and_seal(self, record: CompactRequestRecord) -> Optional[SealedChunkBuffer]:
        """Append one record and return a sealed raw buffer when flush thresholds trigger."""
        self._buffer.extend(record.to_json_line())
        self._buffered_count += 1
        now = time.monotonic()
        if self._buffered_count >= self.max_records or (now - self._last_flush_mono) >= self.max_interval_sec:
            return self.seal()
        return None

    def seal(self) -> Optional[SealedChunkBuffer]:
        """Snapshot the current raw JSONL buffer and reset memory without running gzip."""
        if self._buffered_count == 0:
            return None
        chunk_id = f"stage{self.stage_id}_w{self.worker_rank}_{self._chunk_seq:06d}"
        rel_path = f"chunks/worker_{self.worker_rank}/{chunk_id}.jsonl.gz"
        self._chunk_seq += 1
        sealed = SealedChunkBuffer(
            raw_bytes=bytes(self._buffer),
            chunk_id=chunk_id,
            stage_id=self.stage_id,
            worker_rank=self.worker_rank,
            record_count=self._buffered_count,
            relative_path=rel_path,
            output_dir=self.output_dir,
            compresslevel=self.compresslevel,
        )
        self._buffer.clear()
        self._buffered_count = 0
        self._last_flush_mono = time.monotonic()
        return sealed

    def record_closed_chunk(self, chunk: ClosedArtifactChunk) -> None:
        """Record a completed chunk and invoke any registered close callback."""
        self.closed_chunks.append(chunk)
        if self._on_chunk_closed is not None:
            self._on_chunk_closed(chunk)

    def append(self, record: CompactRequestRecord) -> Optional[ClosedArtifactChunk]:
        """Append one record; synchronously flushes and returns a closed chunk when thresholds trigger."""
        sealed = self.append_and_seal(record)
        if sealed is None:
            return None
        chunk = compress_sealed_chunk(sealed)
        self.record_closed_chunk(chunk)
        return chunk

    def flush(self) -> Optional[ClosedArtifactChunk]:
        """Close the current buffer as an independent gzip member and reset memory."""
        sealed = self.seal()
        if sealed is None:
            return None
        chunk = compress_sealed_chunk(sealed)
        self.record_closed_chunk(chunk)
        return chunk


def iter_chunk_records(path: Path, *, expected_sha256: Optional[str] = None) -> Iterator[CompactRequestRecord]:
    """Stream ``CompactRequestRecord`` entries from a closed gzip chunk, verifying its SHA-256."""
    raw_bytes = path.read_bytes()
    if expected_sha256 is not None:
        actual = hashlib.sha256(raw_bytes).hexdigest()
        if actual != expected_sha256:
            raise ValueError(f"Chunk digest mismatch for {path}: expected {expected_sha256}, got {actual}.")
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if stripped:
                yield CompactRequestRecord.from_json_line(stripped)


class StreamingSummaryAggregator:
    """Memory-bounded numeric accumulator matching ``reportgen.base.summarize_requests``.

    Stores scalar series in compact C-typed ``array('d')`` / ``array('f')``
    buffers rather than holding ``RequestLifecycleMetric`` Pydantic objects in
    RAM, keeping 500k+ requests comfortably inside small coordinator memory limits.
    """

    def __init__(self, *, goodput_config: Optional[GoodputConfig] = None, max_error_messages: int = 100) -> None:
        self.goodput_config = goodput_config
        self.max_error_messages = max_error_messages

        self.total_count = 0
        self.success_count = 0
        self.failed_count = 0
        self.cancelled_count = 0

        self.min_start_all: Optional[float] = None
        self.max_start_all: Optional[float] = None
        self.min_start_answered: Optional[float] = None
        self.max_end_answered: Optional[float] = None
        self.max_end_all: Optional[float] = None

        self.schedule_delays = array.array("d")
        self.request_latencies = array.array("d")
        self.ttfts = array.array("d")
        self.ttfos = array.array("d")
        self.tpots = array.array("d")
        self.ntpots = array.array("d")
        self.itls = array.array("f")

        self.request_sizes = array.array("d")
        self.success_prompt_tokens = array.array("d")
        self.success_cached_prompt_tokens = 0.0
        self.success_output_lens = array.array("d")
        self.success_output_tokens = array.array("d")
        self.sum_input_tokens = 0.0
        self.sum_effective_output_tokens = 0.0

        self.token_count_mismatches = 0
        self.tool_token_count_mismatches = 0
        self.requests_with_token_ids = 0
        self.client_fallback_prompt = 0
        self.client_fallback_output = 0

        self.failed_latencies = array.array("d")
        self.failed_prompt_tokens = array.array("d")
        self.failed_cached_prompt_tokens = 0.0
        self.failed_errors: list[tuple[str, str, Optional[str]]] = []

        self.cancelled_in_flight = array.array("d")
        self.cancelled_prompt_tokens = array.array("d")
        self.cancelled_cached_prompt_tokens = 0.0

        self.retried_count = 0
        self.retry_attempts = 0
        self.retries_recovered = 0
        self.retry_wasted = array.array("d")

        # Goodput accumulators (mirrors calculate_goodput_metrics).
        self._has_any_slo = bool(goodput_config and goodput_config.constraints)
        self._good_requests = 0
        self._good_total_tokens = 0
        self._good_output_tokens = 0
        self._slo_attainment: dict[str, int] = defaultdict(int)
        self._slo_applicable: dict[str, int] = defaultdict(int)

    def add(self, rec: CompactRequestRecord) -> None:
        """Fold one compact request record into the numeric accumulators."""
        self.total_count += 1
        self.schedule_delays.append(rec.start_time - rec.scheduled_time)

        if self.min_start_all is None or rec.start_time < self.min_start_all:
            self.min_start_all = rec.start_time
        if self.max_start_all is None or rec.start_time > self.max_start_all:
            self.max_start_all = rec.start_time
        if self.max_end_all is None or rec.end_time > self.max_end_all:
            self.max_end_all = rec.end_time

        if rec.ttft_slo_sec is not None or rec.tpot_slo_sec is not None or rec.request_latency_slo_sec is not None:
            self._has_any_slo = True

        if rec.cancelled:
            self.cancelled_count += 1
            self.cancelled_in_flight.append(rec.end_time - rec.start_time)
            self.cancelled_prompt_tokens.append(float(rec.input_tokens))
            if rec.cached_prompt_tokens is not None:
                self.cancelled_cached_prompt_tokens += float(rec.cached_prompt_tokens)
            return

        if self.min_start_answered is None or rec.start_time < self.min_start_answered:
            self.min_start_answered = rec.start_time
        if self.max_end_answered is None or rec.end_time > self.max_end_answered:
            self.max_end_answered = rec.end_time

        if rec.retries_attempted > 0:
            self.retried_count += 1
            self.retry_attempts += rec.retries_attempted
            if rec.retries_recovered:
                self.retries_recovered += 1
            if rec.retry_wasted_sec is not None:
                self.retry_wasted.append(rec.retry_wasted_sec)

        if rec.error_type is not None:
            self.failed_count += 1
            self.failed_latencies.append(rec.end_time - rec.start_time)
            self.failed_prompt_tokens.append(float(rec.input_tokens))
            if rec.cached_prompt_tokens is not None:
                self.failed_cached_prompt_tokens += float(rec.cached_prompt_tokens)
            self.failed_errors.append((rec.error_type, rec.error_msg or "", rec.session_id))
            return

        self.success_count += 1
        self.request_latencies.append(rec.request_latency)
        if rec.ttft is not None:
            self.ttfts.append(rec.ttft)
        if rec.ttfo is not None:
            self.ttfos.append(rec.ttfo)
        if rec.tpot is not None:
            self.tpots.append(rec.tpot)
        if rec.ntpot is not None:
            self.ntpots.append(rec.ntpot)
        if rec.inter_token_latencies:
            self.itls.extend(rec.inter_token_latencies)

        self.request_sizes.append(float(rec.request_size_bytes))
        self.success_prompt_tokens.append(float(rec.input_tokens))
        if rec.cached_prompt_tokens is not None:
            self.success_cached_prompt_tokens += float(rec.cached_prompt_tokens)
        self.success_output_lens.append(float(rec.output_len))
        self.success_output_tokens.append(float(rec.reported_output_tokens))
        self.sum_input_tokens += float(rec.input_tokens)
        self.sum_effective_output_tokens += float(rec.effective_output_tokens)

        if rec.token_count_mismatch:
            self.token_count_mismatches += 1
        if rec.tool_token_count_mismatch:
            self.tool_token_count_mismatches += 1
        if rec.token_ids_returned:
            self.requests_with_token_ids += 1
        if rec.client_fallback_prompt:
            self.client_fallback_prompt += 1
        if rec.client_fallback_output:
            self.client_fallback_output += 1

        if self._has_any_slo:
            self._accumulate_goodput(rec)

    def _accumulate_goodput(self, rec: CompactRequestRecord) -> None:
        constraints = self.goodput_config.constraints if self.goodput_config else {}
        is_good = True
        eff_ttft_slo = rec.ttft_slo_sec if rec.ttft_slo_sec is not None else constraints.get("ttft")
        eff_tpot_slo = rec.tpot_slo_sec if rec.tpot_slo_sec is not None else constraints.get("tpot")
        eff_req_slo = (
            rec.request_latency_slo_sec if rec.request_latency_slo_sec is not None else constraints.get("request_latency")
        )

        checks: list[tuple[str, Optional[float], Optional[float]]] = [
            ("ttft", rec.ttft, eff_ttft_slo),
            ("tpot", rec.tpot, eff_tpot_slo),
            ("request_latency", rec.request_latency, eff_req_slo),
            ("ntpot", rec.ntpot, constraints.get("ntpot")),
            ("itl", rec.itl, constraints.get("itl")),
        ]
        for key, measured, limit in checks:
            if limit is None:
                continue
            self._slo_applicable[key] += 1
            if measured is not None and measured <= limit:
                self._slo_attainment[key] += 1
            else:
                is_good = False
        if is_good:
            self._good_requests += 1
            self._good_total_tokens += rec.input_tokens + rec.effective_output_tokens
            self._good_output_tokens += rec.effective_output_tokens

    @staticmethod
    def _summarize_array(buf: array.array[float], percentiles: Sequence[float]) -> Optional[dict[str, float]]:
        if not buf:
            return None
        if buf.typecode == "d":
            arr_f64 = np.frombuffer(buf, dtype=np.float64)
            mean_val = float(np.mean(arr_f64))
            min_val = float(np.min(arr_f64))
            max_val = float(np.max(arr_f64))
            pct_vals = np.percentile(arr_f64, list(percentiles))
        else:
            arr_f32 = np.frombuffer(buf, dtype=np.float32)
            mean_val = float(np.mean(arr_f32))
            min_val = float(np.min(arr_f32))
            max_val = float(np.max(arr_f32))
            pct_vals = np.percentile(arr_f32, list(percentiles))
        result: dict[str, float] = {
            "mean": mean_val,
            "min": min_val,
            "max": max_val,
        }
        for p, val in zip(percentiles, pct_vals, strict=True):
            key = "median" if p == 50 else f"p{p:g}"
            result[key] = float(val)
        return result

    @classmethod
    def _summarize_prompt_tokens(
        cls,
        values: array.array[float],
        cached_total: float,
        percentiles: list[float],
    ) -> dict[str, float]:
        total = float(np.sum(np.frombuffer(values, dtype=np.float64))) if values else 0.0
        result: dict[str, float] = {
            "total": total,
            "cached": cached_total,
            "uncached": max(total - cached_total, 0.0),
        }
        dist = cls._summarize_array(values, percentiles)
        if dist is not None:
            result.update(dist)
        return result

    @classmethod
    def _summarize_output_tokens(cls, values: array.array[float], percentiles: list[float]) -> dict[str, float]:
        total = float(np.sum(np.frombuffer(values, dtype=np.float64))) if values else 0.0
        result: dict[str, float] = {"total": total}
        dist = cls._summarize_array(values, percentiles)
        if dist is not None:
            result.update(dist)
        return result

    def build_summary(
        self,
        percentiles: list[float],
        *,
        stage_rate: Optional[float] = None,
        stage_request_interval: Optional[float | str] = None,
        stage_concurrency: Optional[int] = None,
    ) -> dict[str, object]:
        """Materialize a ``ResponsesSummary``-compatible dict from the accumulated arrays."""
        if self.total_count == 0:
            load_summary: dict[str, object] = {"count": 0, "schedule_delay": None}
            if stage_rate is not None or stage_request_interval is not None:
                load_summary["send_duration"] = 0.0
                if stage_rate is not None:
                    load_summary["requested_rate"] = stage_rate
                else:
                    load_summary["request_interval"] = stage_request_interval
                load_summary["achieved_rate"] = 0.0
                if stage_concurrency is not None:
                    load_summary["concurrency"] = stage_concurrency
            return {
                "benchmark_time_seconds": 0.0,
                "load_summary": load_summary,
                "successes": {
                    "count": 0,
                    "latency": {
                        "request_latency": None,
                        "normalized_time_per_output_token": None,
                        "time_per_output_token": None,
                        "time_to_first_token": None,
                        "time_to_first_output_token": None,
                        "inter_token_latency": None,
                    },
                    "throughput": {
                        "input_tokens_per_sec": 0.0,
                        "output_tokens_per_sec": 0.0,
                        "total_tokens_per_sec": 0.0,
                        "requests_per_sec": 0.0,
                        "images_per_sec": 0.0,
                        "videos_per_sec": 0.0,
                        "audios_per_sec": 0.0,
                    },
                    "request_size_bytes": None,
                    "image": None,
                    "video": None,
                    "audio": None,
                    "prompt_tokens": None,
                    "output_len": None,
                    "output_tokens": None,
                    "token_count_mismatches": 0,
                    "tool_token_count_mismatches": 0,
                    "requests_with_token_ids": 0,
                    "client_fallback_requests": {"prompt": 0, "output": 0},
                },
                "failures": {
                    "count": 0,
                    "request_latency": None,
                    "prompt_tokens": None,
                    "by_label": {},
                },
                "retries": None,
                "cancelled": None,
            }

        if self.min_start_answered is not None and self.max_end_answered is not None:
            total_time = self.max_end_answered - self.min_start_answered
        else:
            assert self.max_end_all is not None and self.min_start_all is not None
            total_time = self.max_end_all - self.min_start_all

        assert self.max_start_all is not None and self.min_start_all is not None
        send_duration = self.max_start_all - self.min_start_all
        sched_summary = self._summarize_array(self.schedule_delays, percentiles)

        load_summary = {"count": self.total_count, "schedule_delay": sched_summary}
        if stage_rate is not None or stage_request_interval is not None:
            achieved_rate = (self.total_count - 1) / send_duration if send_duration > 0 else 0.0
            load_summary["send_duration"] = send_duration
            if stage_rate is not None:
                load_summary["requested_rate"] = stage_rate
            else:
                load_summary["request_interval"] = stage_request_interval
            load_summary["achieved_rate"] = achieved_rate
            if stage_concurrency is not None:
                load_summary["concurrency"] = stage_concurrency

        successes_dict: dict[str, object] = {
            "count": self.success_count,
            "latency": {
                "request_latency": self._summarize_array(self.request_latencies, percentiles),
                "normalized_time_per_output_token": self._summarize_array(self.ntpots, percentiles),
                "time_per_output_token": self._summarize_array(self.tpots, percentiles),
                "time_to_first_token": self._summarize_array(self.ttfts, percentiles),
                "time_to_first_output_token": self._summarize_array(self.ttfos, percentiles),
                "inter_token_latency": self._summarize_array(self.itls, percentiles),
            },
            "throughput": {
                "input_tokens_per_sec": (self.sum_input_tokens / total_time if total_time > 0 else 0.0),
                "output_tokens_per_sec": (self.sum_effective_output_tokens / total_time if total_time > 0 else 0.0),
                "total_tokens_per_sec": (
                    (self.sum_input_tokens + self.sum_effective_output_tokens) / total_time if total_time > 0 else 0.0
                ),
                "requests_per_sec": (self.success_count / total_time if total_time > 0 else 0.0),
                "images_per_sec": 0.0,
                "videos_per_sec": 0.0,
                "audios_per_sec": 0.0,
            },
            "request_size_bytes": self._summarize_array(self.request_sizes, percentiles),
            "image": None,
            "video": None,
            "audio": None,
            "prompt_tokens": self._summarize_prompt_tokens(
                self.success_prompt_tokens, self.success_cached_prompt_tokens, percentiles
            ),
            "output_len": self._summarize_array(self.success_output_lens, percentiles),
            "output_tokens": self._summarize_output_tokens(self.success_output_tokens, percentiles),
            "token_count_mismatches": self.token_count_mismatches,
            "tool_token_count_mismatches": self.tool_token_count_mismatches,
            "requests_with_token_ids": self.requests_with_token_ids,
            "client_fallback_requests": {
                "prompt": self.client_fallback_prompt,
                "output": self.client_fallback_output,
            },
        }

        if self._has_any_slo and self.total_count > 0:
            gp: dict[str, object] = {
                "goodput_percentage": (self._good_requests / self.success_count * 100.0) if self.success_count > 0 else 0.0,
                "submitted_attainment_percentage": (self._good_requests / self.total_count * 100.0),
                "request_goodput": (self._good_requests / total_time if total_time > 0 else 0.0),
                "token_goodput": (self._good_total_tokens / total_time if total_time > 0 else 0.0),
                "output_token_goodput": (self._good_output_tokens / total_time if total_time > 0 else 0.0),
                "good_requests": self._good_requests,
                "good_output_tokens": self._good_output_tokens,
                "total_requests": self.success_count,
                "submitted_requests": self.total_count,
            }
            for key, applicable in self._slo_applicable.items():
                if applicable > 0:
                    gp[f"{key}_attainment_percentage"] = self._slo_attainment[key] / applicable * 100.0
            successes_dict["goodput_metrics"] = gp

        retries_dict: Optional[dict[str, object]] = None
        if self.retried_count > 0:
            wasted_arr = np.frombuffer(self.retry_wasted, dtype=np.float64) if self.retry_wasted else np.empty(0)
            retries_dict = {
                "requests_retried": self.retried_count,
                "attempts": self.retry_attempts,
                "recovered": self.retries_recovered,
                "failed_after_retry": self.retried_count - self.retries_recovered,
                "wasted_sec_total": float(np.sum(wasted_arr)) if wasted_arr.size else 0.0,
                "wasted_sec": summarize(wasted_arr.tolist(), percentiles) if wasted_arr.size else None,
            }

        cancelled_dict: Optional[dict[str, object]] = None
        if self.cancelled_count > 0:
            cancelled_dict = {
                "count": self.cancelled_count,
                "in_flight_sec": self._summarize_array(self.cancelled_in_flight, percentiles),
                "prompt_tokens": self._summarize_prompt_tokens(
                    self.cancelled_prompt_tokens, self.cancelled_cached_prompt_tokens, percentiles
                ),
            }

        summary_out: dict[str, object] = {
            "benchmark_time_seconds": total_time,
            "load_summary": load_summary,
            "successes": successes_dict,
            "failures": {
                "count": self.failed_count,
                "request_latency": self._summarize_array(self.failed_latencies, percentiles),
                "prompt_tokens": self._summarize_prompt_tokens(
                    self.failed_prompt_tokens, self.failed_cached_prompt_tokens, percentiles
                ),
                "by_label": build_error_counts(self.failed_errors, self.max_error_messages),
            },
        }
        if retries_dict is not None:
            summary_out["retries"] = retries_dict
        if cancelled_dict is not None:
            summary_out["cancelled"] = cancelled_dict
        return summary_out


def enrich_sessions_from_chunks(
    session_metrics: list[SessionLifecycleMetric],
    chunk_paths: Sequence[tuple[Path, Optional[str]]],
) -> None:
    """Enrich session token counts, cache hit totals, errors, and TFUT by streaming closed chunks."""
    if not session_metrics:
        return
    token_by_session: dict[str, tuple[int, int]] = defaultdict(lambda: (0, 0))
    error_by_session: dict[str, ErrorResponseInfo] = {}
    retry_by_session: dict[str, tuple[int, int]] = defaultdict(lambda: (0, 0))
    cache_by_session: dict[str, tuple[int, int]] = {}
    uf_first_content: dict[str, dict[str, Optional[float]]] = defaultdict(dict)
    uf_streamed: dict[str, dict[str, bool]] = defaultdict(dict)

    wanted_sessions = {sm.session_id for sm in session_metrics}
    for path, digest in chunk_paths:
        for rec in iter_chunk_records(path, expected_sha256=digest):
            sid = rec.session_id
            if not sid or sid not in wanted_sessions:
                continue
            inp, out = token_by_session[sid]
            token_by_session[sid] = (inp + rec.input_tokens, out + rec.effective_output_tokens)
            if sid not in error_by_session and rec.error_type is not None and not rec.cancelled:
                error_by_session[sid] = ErrorResponseInfo(error_type=rec.error_type, error_msg=rec.error_msg or "")
            if rec.retries_attempted:
                prev_att, prev_rec = retry_by_session[sid]
                retry_by_session[sid] = (prev_att + rec.retries_attempted, prev_rec + (1 if rec.retries_recovered else 0))
            if rec.error_type is None and rec.cached_prompt_tokens is not None and rec.cacheable_prompt_tokens is not None:
                prev_c, prev_p = cache_by_session.get(sid, (0, 0))
                cache_by_session[sid] = (prev_c + rec.cached_prompt_tokens, prev_p + rec.cacheable_prompt_tokens)
            if rec.graph_event_id:
                uf_first_content[sid][rec.graph_event_id] = rec.first_content_token_time
                uf_streamed[sid][rec.graph_event_id] = rec.streamed

    for sm in session_metrics:
        inp, out = token_by_session.get(sm.session_id, (0, 0))
        sm.total_input_tokens = inp
        sm.total_output_tokens = out
        cache_pair = cache_by_session.get(sm.session_id)
        sm.total_cached_tokens = cache_pair[0] if cache_pair is not None else None
        sm.total_cacheable_input_tokens = cache_pair[1] if cache_pair is not None else None
        sm.retries_attempted, sm.retries_recovered = retry_by_session.get(sm.session_id, (0, 0))
        req_err = error_by_session.get(sm.session_id)
        if req_err is not None and sm.error is None:
            sm.error = req_err
        sm.success = None if sm.truncated else ((sm.num_events_completed == sm.num_events) and (sm.error is None))

        uf_ids = sm.user_facing_event_ids
        if not uf_ids:
            sm.tfut_none_reason = "no_user_facing"
            continue
        if sm.dispatch_perf_counter is None:
            sm.tfut_none_reason = "no_dispatch_anchor"
            continue
        candidates: list[float] = []
        has_non_streaming = False
        has_no_output_tokens = False
        for eid in uf_ids:
            if eid not in uf_streamed.get(sm.session_id, {}):
                continue
            if not uf_streamed[sm.session_id][eid]:
                has_non_streaming = True
                continue
            first_ts = uf_first_content[sm.session_id].get(eid)
            if first_ts is None:
                has_no_output_tokens = True
                continue
            candidates.append(first_ts - sm.dispatch_perf_counter)
        if candidates:
            sm.tfut_sec = min(candidates)
        elif has_non_streaming:
            sm.tfut_none_reason = "non_streaming"
        elif has_no_output_tokens:
            sm.tfut_none_reason = "no_output_tokens"
        else:
            sm.tfut_none_reason = "no_user_facing"


@dataclass
class RunManifest:
    """Durable run manifest recording validity, clock skew, digests, and failure forensics."""

    schema_version: str = "distributed-v0alpha1"
    run_id: str = ""
    status: str = "RUNNING"  # RUNNING | COMPLETED | FAILED
    num_workers: int = 0
    max_clock_skew_ms: float = 0.0
    max_clock_skew_budget_ms: float = 0.0
    failure_reason: Optional[str] = None
    pinned_manifest: dict[str, object] = field(default_factory=dict)
    workers: list[dict[str, object]] = field(default_factory=list)
    chunks: list[dict[str, object]] = field(default_factory=list)
    stage_accounting: dict[str, dict[str, object]] = field(default_factory=dict)

    def write(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(asdict(self), indent=2, sort_keys=True), encoding="utf-8")
        tmp.replace(path)
