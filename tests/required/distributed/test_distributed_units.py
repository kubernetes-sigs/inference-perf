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
"""Focused unit tests for distributed factory, manifest, sharding, clock, artifacts, worker, and coordinator helpers."""

from __future__ import annotations

import dataclasses
import gzip
import hashlib
import json
import logging
import sys
import types
from pathlib import Path
from typing import Generator, Optional
from unittest.mock import MagicMock, patch

import pytest

from inference_perf.apis import (
    CompletionAPIData,
    InferenceAPIData,
    InferenceInfo,
    RequestLifecycleMetric,
    SessionLifecycleMetric,
    StreamedResponseMetrics,
    UnaryResponseMetrics,
)
from inference_perf.apis.base import stage_teardown_cancelled_error
from inference_perf.config import (
    APIConfig,
    APIType,
    BatchJobConfig,
    BatchLoadStage,
    CircuitBreakerConfig,
    ConcurrentLoadStage,
    Config,
    ConversationReplayConfig,
    CustomTokenizerConfig,
    DataConfig,
    DataGenType,
    DistributedConfig,
    DistributedRole,
    Distribution,
    DistributionType,
    GoogleCloudStorageConfig,
    LoadConfig,
    LoadType,
    MetricsClientConfig,
    MetricsClientType,
    MetricsSpec,
    ModelServerClientConfig,
    ModelServerType,
    MultiLoRAConfig,
    OTelTraceReplayConfig,
    PrometheusClientConfig,
    SharedPrefix,
    SimpleStorageServiceConfig,
    StandardLoadStage,
    StorageConfig,
    StorageConfigBase,
    SyntheticAgenticConfig,
    TraceLabTraceReplayConfig,
    TraceSessionReplayLoadStage,
    TriggerConsecutive,
    VisionArenaConfig,
    WaitFor,
)
from inference_perf.config.datagen import WekaTraceReplayConfig
from inference_perf.config.distributed.config import _validate_lease_timing
from inference_perf.datagen import DataGenerator, MockDataGenerator
from inference_perf.distributed import factory as dist_factory
from inference_perf.distributed import manifest as dist_manifest
from inference_perf.distributed.artifacts import (
    ClosedArtifactChunk,
    CompactRequestRecord,
    GzipChunkWriter,
    RunManifest,
    SealedChunkBuffer,
    StreamingSummaryAggregator,
    compact_from_lifecycle_metric,
    compress_sealed_chunk,
    enrich_sessions_from_chunks,
    iter_chunk_records,
)
from inference_perf.distributed.clock import (
    ClockCalibration,
    ClockProbeResult,
    StageClock,
    calibrate_worker_clock,
    validate_clock_skew,
)
from inference_perf.distributed.coordinator import DistributedCoordinator
from inference_perf.distributed.manifest import (
    ManifestVerificationError,
    PinnedFile,
    PinnedManifest,
    build_pinned_manifest,
    plan_sessions_lpt,
    sha256_file,
    verify_pinned_manifest,
)
from inference_perf.distributed.proto import distributed_pb2 as pb
from inference_perf.distributed.proto import generate as proto_generate
from inference_perf.distributed.sharding import (
    build_global_arrival_offsets,
    build_worker_stage_requests,
    derive_stage_seed,
    derive_worker_seed,
)
from inference_perf.distributed.worker import (
    DistributedWorker,
    DistributedWorkerMetricCollector,
    _calibrate_metric_timestamps,
    _LocalBreakerMatcher,
)
from inference_perf.metrics.request_collector import LocalRequestMetricCollector
from inference_perf.payloads import RequestMetrics, Text
from inference_perf.utils.custom_tokenizer import CustomTokenizer


# Builds a minimal CompactRequestRecord with configurable fields for unit tests.
def _make_record(
    *,
    stage_id: int = 0,
    start_time: float = 100.0,
    end_time: float = 100.5,
    scheduled_time: float = 99.99,
    input_tokens: int = 12,
    output_len: int = 4,
    streamed: bool = True,
    error_type: Optional[str] = None,
    error_msg: Optional[str] = None,
    cancelled: bool = False,
    session_id: Optional[str] = None,
    graph_event_id: Optional[str] = None,
    first_content_token_time: Optional[float] = 100.1,
    cached_prompt_tokens: Optional[int] = None,
    cacheable_prompt_tokens: Optional[int] = None,
    retries_attempted: int = 0,
    retries_recovered: bool = False,
    retry_wasted_sec: Optional[float] = None,
    token_mismatch: bool = False,
    tool_mismatch: bool = False,
    has_tool_calls: bool = False,
    ttft_slo_sec: Optional[float] = None,
    tpot_slo_sec: Optional[float] = None,
    request_latency_slo_sec: Optional[float] = None,
) -> CompactRequestRecord:
    return CompactRequestRecord(
        stage_id=stage_id,
        start_time=start_time,
        end_time=end_time,
        scheduled_time=scheduled_time,
        request_size_bytes=64,
        input_tokens=input_tokens,
        output_len=output_len,
        reported_output_tokens=output_len,
        effective_output_tokens=output_len,
        server_prompt_tokens=input_tokens,
        server_output_tokens=output_len,
        client_fallback_prompt=False,
        client_fallback_output=False,
        request_latency=end_time - start_time,
        ttft=0.1 if (streamed and error_type is None) else None,
        ttfo=0.1 if (streamed and error_type is None) else None,
        tpot=0.05 if (streamed and error_type is None) else None,
        ntpot=0.05 if (streamed and error_type is None) else None,
        itl=0.05 if (streamed and error_type is None) else None,
        inter_token_latencies=(0.04, 0.05, 0.06) if (streamed and error_type is None) else (),
        streamed=streamed,
        token_ids_returned=False,
        has_tool_calls=has_tool_calls,
        token_count_mismatch=token_mismatch,
        tool_token_count_mismatch=tool_mismatch,
        first_content_token_time=first_content_token_time if (streamed and error_type is None) else None,
        error_type=error_type,
        error_msg=error_msg,
        cancelled=cancelled,
        retries_attempted=retries_attempted,
        retries_recovered=retries_recovered,
        retry_wasted_sec=retry_wasted_sec,
        session_id=session_id,
        request_session_id=session_id,
        graph_event_id=graph_event_id,
        lora_adapter="adapter-a",
        cached_prompt_tokens=cached_prompt_tokens,
        cacheable_prompt_tokens=cacheable_prompt_tokens,
        ttft_slo_sec=ttft_slo_sec,
        tpot_slo_sec=tpot_slo_sec,
        request_latency_slo_sec=request_latency_slo_sec,
        labels={"tier": "gold"},
    )


# Builds a lightweight fake DataGenerator that assigns preferred_worker_id values cyclically.
class _AffinityTestGenerator(DataGenerator):
    def __init__(self, preferred_workers: list[int], pinned_count: int) -> None:
        super().__init__(APIConfig(type=APIType.Completion), DataConfig(type=DataGenType.Mock), None)
        self._preferred = preferred_workers
        self._pinned_count = pinned_count

    def get_supported_apis(self) -> list[APIType]:
        return [APIType.Completion]

    def get_data(self) -> Generator[InferenceAPIData, None, None]:
        idx = 0
        while True:
            item = CompletionAPIData(prompt=f"prompt-{idx}", max_tokens=4)
            item.preferred_worker_id = self._preferred[idx % len(self._preferred)]
            idx += 1
            yield item

    def is_io_distribution_supported(self) -> bool:
        return False

    def is_shared_prefix_supported(self) -> bool:
        return False

    def is_preferred_worker_requested(self) -> bool:
        return True

    def preferred_worker_count(self) -> int:
        return self._pinned_count


# Wraps a session-replay DataConfig in the trace_session_replay load type those data types require.
def _session_replay_config(data: DataConfig) -> Config:
    return Config(
        data=data,
        load=LoadConfig(
            type=LoadType.TRACE_SESSION_REPLAY,
            stages=[TraceSessionReplayLoadStage(concurrent_sessions=2, num_sessions=4)],
        ),
    )


# Returns a copy of cfg with data fields overwritten after validation, to reach guards that a
# validated Config can no longer trigger (e.g. a required sub-config set to None).
def _with_data(cfg: Config, **updates: object) -> Config:
    return cfg.model_copy(update={"data": cfg.data.model_copy(update=updates)})


# Verifies _validate_lease_timing rejects lease_ttl <= heartbeat_interval and accepts strictly greater values.
def test_validate_lease_timing_boundaries() -> None:
    _validate_lease_timing(2.0, 1.0)
    with pytest.raises(ValueError, match="lease_ttl_sec"):
        _validate_lease_timing(1.0, 1.0)
    with pytest.raises(ValueError, match="lease_ttl_sec"):
        _validate_lease_timing(0.5, 1.0)


# Exercises ClockProbeResult properties, StageClock translations, and empty calibration edge cases.
def test_clock_helpers_and_edge_cases() -> None:
    probe = ClockProbeResult(
        probe_id=0,
        t1_coord_wall_ns=1_000_000_000,
        t2_worker_recv_wall_ns=1_003_000_000,
        t3_worker_send_wall_ns=1_004_000_000,
        t4_coord_recv_wall_ns=1_005_000_000,
    )
    assert probe.rtt_ms == pytest.approx(4.0)
    assert probe.abs_offset_ms == pytest.approx(1.0)

    with pytest.raises(ValueError, match="at least one clock probe"):
        calibrate_worker_clock(0, [])

    assert validate_clock_skew([], 50.0) == 0.0

    cal = ClockCalibration(worker_rank=0, offset_ns=2_000_000, rtt_ns=1_000_000, sample_count=1)
    assert cal.abs_offset_ms == pytest.approx(2.0)
    assert cal.rtt_ms == pytest.approx(1.0)

    now_mono = 50.0
    clock = StageClock(
        stage_wall_t0_ns=10_000_000_000,
        clock_offset_ns=0,
        wall_ns_fn=lambda: 9_000_000_000,
        mono_fn=lambda: now_mono,
    )
    assert clock.mono_t0 == pytest.approx(51.0)
    assert clock.stage_offset_now() == pytest.approx(-1.0)
    assert clock.to_stage_offset(53.5) == pytest.approx(2.5)
    assert clock.local_mono_for_coord_wall_ns(12_500_000_000) == pytest.approx(53.5)


# Exercises factory helpers across storage backends, metrics clients, model servers, datagens, and config roundtrips.
def test_factory_builders_and_config_roundtrip(tmp_path: Path) -> None:
    # max_stage_requests across Standard, Concurrent, and Batch stages.
    std_cfg = Config(load=LoadConfig(stages=[StandardLoadStage(rate=10, duration=3)]))
    assert dist_factory.max_stage_requests(std_cfg) == 30
    conc_cfg = Config(
        load=LoadConfig(type=LoadType.CONCURRENT, stages=[ConcurrentLoadStage(concurrency_level=2, num_requests=17)])
    )
    assert dist_factory.max_stage_requests(conc_cfg) == 17
    batch_cfg = Config(
        load=LoadConfig(
            type=LoadType.BATCH,
            stages=[BatchLoadStage(batches=[BatchJobConfig(batch_size=4), BatchJobConfig(batch_size=9)])],
        ),
        api=APIConfig(type=APIType.Completion, streaming=False),
        server=ModelServerClientConfig(type=ModelServerType.VLLM, base_url="http://127.0.0.1:8000"),
    )
    assert dist_factory.max_stage_requests(batch_cfg) == 13

    # build_storage_clients covers None, local, GCS, and S3.
    assert dist_factory.build_storage_clients(Config(storage=None)) == []
    with (
        patch.object(dist_factory, "GoogleCloudStorageClient", return_value=MagicMock()) as gcs_cls,
        patch.object(dist_factory, "SimpleStorageServiceClient", return_value=MagicMock()) as s3_cls,
    ):
        stor_cfg = Config(
            storage=StorageConfig(
                local_storage=StorageConfigBase(path=str(tmp_path / "out")),
                google_cloud_storage=GoogleCloudStorageConfig(bucket_name="b-gcs"),
                simple_storage_service=SimpleStorageServiceConfig(bucket_name="b-s3"),
            )
        )
        clients = dist_factory.build_storage_clients(stor_cfg)
        assert len(clients) == 3
        gcs_cls.assert_called_once()
        s3_cls.assert_called_once()

    # build_server_metrics_client covers None, Prometheus, and Google Managed Prometheus.
    assert dist_factory.build_server_metrics_client(Config(metrics=None)) is None
    with (
        patch.object(dist_factory, "PrometheusMetricsClient", return_value=MagicMock()) as prom_cls,
        patch.object(dist_factory, "GoogleManagedPrometheusMetricsClient", return_value=MagicMock()) as gmp_cls,
    ):
        prom_cfg = Config(
            metrics=MetricsClientConfig(
                type=MetricsClientType.PROMETHEUS,
                prometheus=PrometheusClientConfig(url="http://127.0.0.1:9090", google_managed=False),
            )
        )
        assert dist_factory.build_server_metrics_client(prom_cfg) is not None
        prom_cls.assert_called_once()

        gmp_cfg = Config(
            metrics=MetricsClientConfig(
                type=MetricsClientType.PROMETHEUS,
                prometheus=PrometheusClientConfig(google_managed=True),
            )
        )
        assert dist_factory.build_server_metrics_client(gmp_cfg) is not None
        gmp_cls.assert_called_once()

    # build_tokenizer covers None and configured tokenizer.
    assert dist_factory.build_tokenizer(Config(tokenizer=None)) is None
    with patch.object(dist_factory, "CustomTokenizer", return_value=MagicMock()) as tok_cls:
        tok_cfg = Config(tokenizer=CustomTokenizerConfig(pretrained_model_name_or_path="fake/model"))
        assert dist_factory.build_tokenizer(tok_cfg) is not None
        tok_cls.assert_called_once()

    # build_model_server_client covers missing server, VLLM, SGLang, TGI, Ollama, and MOCK.
    collector = LocalRequestMetricCollector()
    with pytest.raises(ValueError, match="model server client config missing"):
        dist_factory.build_model_server_client(Config(server=None), collector)

    for srv_type, cls_name in (
        (ModelServerType.VLLM, "vLLMModelServerClient"),
        (ModelServerType.SGLANG, "SGlangModelServerClient"),
        (ModelServerType.TGI, "TGImodelServerClient"),
        (ModelServerType.OLLAMA, "OllamaModelServerClient"),
    ):
        fake_client = MagicMock(tokenizer=MagicMock())
        with patch.object(dist_factory, cls_name, return_value=fake_client) as mocked_cls:
            cfg = Config(server=ModelServerClientConfig(type=srv_type, base_url="http://127.0.0.1:8000"))
            cli, tok = dist_factory.build_model_server_client(cfg, collector, wait_for_override=WaitFor.NONE)
            assert cli is fake_client
            assert tok is fake_client.tokenizer
            mocked_cls.assert_called_once()

    mock_cfg = Config(server=ModelServerClientConfig(type=ModelServerType.MOCK, base_url="http://127.0.0.1:1"))
    cli, tok = dist_factory.build_model_server_client(mock_cfg, collector, mock_latency=0.001)
    assert cli is not None
    assert tok is None

    # serialize_resolved_config and deserialize_resolved_config across LoadTypes and error cases.
    expr_cfg = Config(
        load=LoadConfig(stages=[StandardLoadStage(rate="5 + t", duration=2)]),
        server=ModelServerClientConfig(type=ModelServerType.VLLM, base_url="http://127.0.0.1:8000", api_key="secret-123"),
    )
    raw = dist_factory.serialize_resolved_config(expr_cfg)
    assert "secret-123" not in raw
    roundtripped = dist_factory.deserialize_resolved_config(raw)
    assert isinstance(roundtripped.load.stages[0], StandardLoadStage)
    assert roundtripped.load.stages[0].rate == "5 + t"

    for typed_cfg in (
        conc_cfg,
        batch_cfg,
        Config(
            load=LoadConfig(
                type=LoadType.TRACE_SESSION_REPLAY,
                stages=[TraceSessionReplayLoadStage(concurrent_sessions=2, num_sessions=4)],
            )
        ),
    ):
        rt = dist_factory.deserialize_resolved_config(dist_factory.serialize_resolved_config(typed_cfg))
        assert rt.load.type == typed_cfg.load.type

    with pytest.raises(ValueError, match="mapping"):
        dist_factory.deserialize_resolved_config("[1, 2, 3]")

    assert dist_factory.is_session_replay_data(DataGenType.SyntheticAgentic) is True
    assert dist_factory.is_session_replay_data(DataGenType.Mock) is False


# Calls build_datagen with one config per DataGenType (generator classes mocked) and expects the matching class
# to be constructed once; also expects each guard's ValueError when the tokenizer or a required sub-config is missing.
def test_factory_build_datagen_branches() -> None:
    fake_tok = MagicMock()
    dist_obj = Distribution(type=DistributionType.POISSON, min=4, max=8, mean=6, std_dev=1)
    concurrent_load = LoadConfig(type=LoadType.CONCURRENT, stages=[ConcurrentLoadStage(concurrency_level=1, num_requests=1)])

    random_cfg = Config(data=DataConfig(type=DataGenType.Random, input_distribution=dist_obj, output_distribution=dist_obj))
    shared_prefix_cfg = Config(
        data=DataConfig(
            type=DataGenType.SharedPrefix,
            shared_prefix=SharedPrefix(num_groups=2, num_prompts_per_group=2, system_prompt_len=8, question_len=8),
        )
    )
    conversation_cfg = Config(
        data=DataConfig(type=DataGenType.ConversationReplay, conversation_replay=ConversationReplayConfig()),
        load=concurrent_load,
    )
    visionarena_cfg = Config(data=DataConfig(type=DataGenType.VisionArena, visionarena=VisionArenaConfig()))

    # Guards: one case per condition.
    with pytest.raises(ValueError, match="requires a configured tokenizer"):
        dist_factory.build_datagen(Config(data=DataConfig(type=DataGenType.ShareGPT)), None)
    with pytest.raises(ValueError, match="requires 'input_distribution'"):
        dist_factory.build_datagen(_with_data(random_cfg, input_distribution=None), fake_tok)
    with pytest.raises(ValueError, match="requires 'output_distribution'"):
        dist_factory.build_datagen(_with_data(random_cfg, output_distribution=None), fake_tok)
    with pytest.raises(ValueError, match="requires 'shared_prefix' config"):
        dist_factory.build_datagen(_with_data(shared_prefix_cfg, shared_prefix=None), fake_tok)
    with pytest.raises(ValueError, match="requires 'conversation_replay' config"):
        dist_factory.build_datagen(_with_data(conversation_cfg, conversation_replay=None), fake_tok)
    with pytest.raises(ValueError, match="requires 'visionarena' config"):
        dist_factory.build_datagen(_with_data(visionarena_cfg, visionarena=None), fake_tok)

    # Mock generator succeeds without a tokenizer.
    assert isinstance(dist_factory.build_datagen(Config(data=DataConfig(type=DataGenType.Mock)), None), MockDataGenerator)

    # Dispatch: every DataGenType reaches its own generator class.
    cases: list[tuple[Config, str]] = [
        (Config(data=DataConfig(type=DataGenType.ShareGPT)), "HFShareGPTDataGenerator"),
        (Config(data=DataConfig(type=DataGenType.CNNDailyMail)), "CNNDailyMailDataGenerator"),
        (
            Config(data=DataConfig(type=DataGenType.Synthetic, input_distribution=dist_obj, output_distribution=dist_obj)),
            "SyntheticDataGenerator",
        ),
        (random_cfg, "RandomDataGenerator"),
        (shared_prefix_cfg, "SharedPrefixDataGenerator"),
        (conversation_cfg, "ConversationReplayDataGenerator"),
        (Config(data=DataConfig(type=DataGenType.InfinityInstruct)), "InfinityInstructDataGenerator"),
        (Config(data=DataConfig(type=DataGenType.BillsumConversations)), "BillsumConversationsDataGenerator"),
        (visionarena_cfg, "VisionArenaDataGenerator"),
        (
            _session_replay_config(
                DataConfig(
                    type=DataGenType.OTelTraceReplay,
                    otel_trace_replay=OTelTraceReplayConfig(trace_files=["/traces/a.json"]),
                )
            ),
            "OTelTraceReplayDataGenerator",
        ),
        (
            _session_replay_config(
                DataConfig(
                    type=DataGenType.WekaTraceReplay,
                    weka_trace_replay=WekaTraceReplayConfig(trace_files=["/traces/a.json"]),
                )
            ),
            "WekaTraceReplayDataGenerator",
        ),
        (
            _session_replay_config(
                DataConfig(
                    type=DataGenType.TraceLabTraceReplay,
                    tracelab_trace_replay=TraceLabTraceReplayConfig(trace_files=["/traces/a.jsonl"]),
                )
            ),
            "TraceLabTraceReplayDataGenerator",
        ),
        (
            _session_replay_config(
                DataConfig(
                    type=DataGenType.SyntheticAgentic,
                    synthetic_agentic=SyntheticAgenticConfig(
                        num_sessions=2,
                        input_tokens_per_turn=Distribution(type=DistributionType.FIXED, mean=8),
                        output_tokens_per_turn=Distribution(type=DistributionType.FIXED, mean=4),
                    ),
                )
            ),
            "SyntheticAgenticDataGenerator",
        ),
    ]
    for cfg, target_cls in cases:
        sentinel = MagicMock()
        with patch.object(dist_factory, target_cls, return_value=sentinel) as patched:
            assert dist_factory.build_datagen(cfg, fake_tok) is sentinel
            patched.assert_called_once()


# Tests PinnedManifest local directory/file resolution, mocked S3 expansion/verification, and error branches.
def test_manifest_local_s3_and_verification(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="object"):
        PinnedManifest.from_json("[1, 2]")

    data_dir = tmp_path / "dataset"
    data_dir.mkdir()
    f1 = data_dir / "a.jsonl"
    f2 = data_dir / "b.jsonl"
    f1.write_text('{"x": 1}\n', encoding="utf-8")
    f2.write_text('{"x": 2}\n', encoding="utf-8")

    # Local directory path pinning + verification + tamper detection.
    cfg_dir = Config(data=DataConfig(type=DataGenType.ShareGPT, path=str(data_dir)))
    manifest = build_pinned_manifest(cfg_dir)
    assert len(manifest.files) == 2
    verify_pinned_manifest(manifest)

    # Trace replay sources: explicit files, a directory, and a HuggingFace dataset path.
    cfg_otel_files = _session_replay_config(
        DataConfig(type=DataGenType.OTelTraceReplay, otel_trace_replay=OTelTraceReplayConfig(trace_files=[str(f1)]))
    )
    assert len(build_pinned_manifest(cfg_otel_files).files) == 1

    cfg_otel_dir = _session_replay_config(
        DataConfig(type=DataGenType.OTelTraceReplay, otel_trace_replay=OTelTraceReplayConfig(trace_directory=str(data_dir)))
    )
    assert len(build_pinned_manifest(cfg_otel_dir).files) == 2

    cfg_weka = _session_replay_config(
        DataConfig(type=DataGenType.WekaTraceReplay, weka_trace_replay=WekaTraceReplayConfig(trace_files=[str(f1)]))
    )
    assert len(build_pinned_manifest(cfg_weka).files) == 1

    cfg_tl_files = _session_replay_config(
        DataConfig(
            type=DataGenType.TraceLabTraceReplay,
            tracelab_trace_replay=TraceLabTraceReplayConfig(trace_files=[str(f2)]),
        )
    )
    assert len(build_pinned_manifest(cfg_tl_files).files) == 1

    cfg_tl_hf = _session_replay_config(
        DataConfig(
            type=DataGenType.TraceLabTraceReplay,
            tracelab_trace_replay=TraceLabTraceReplayConfig(hf_dataset_path="org/ds"),
        )
    )
    tl_manifest = build_pinned_manifest(cfg_tl_hf)
    assert tl_manifest.hf_dataset_path == "org/ds"
    assert len(tl_manifest.files) == 0

    # Non-existent data.path falls back to hf_dataset_path.
    cfg_hf = Config(data=DataConfig(type=DataGenType.ShareGPT, path="org/sharegpt-hf"))
    assert build_pinned_manifest(cfg_hf).hf_dataset_path == "org/sharegpt-hf"

    # Missing trace file or directory raises FileNotFoundError.
    with pytest.raises(FileNotFoundError):
        dist_manifest._collect_local_files([str(tmp_path / "missing.jsonl")], None)
    with pytest.raises(FileNotFoundError):
        dist_manifest._collect_local_files([], str(tmp_path / "missing_dir"))

    # Missing local file on verify raises ManifestVerificationError.
    f2.unlink()
    with pytest.raises(ManifestVerificationError, match="missing on worker"):
        verify_pinned_manifest(manifest)

    # Unsupported digest kind raises ManifestVerificationError.
    bad_kind = PinnedManifest(
        data_type="mock",
        files=(PinnedFile(uri=str(f1), digest_kind="md5", digest="abc", byte_size=1),),
    )
    with pytest.raises(ManifestVerificationError, match="Unsupported digest kind"):
        verify_pinned_manifest(bad_kind)

    # Mocked S3 expansion, head_object, invalid URI, and etag verification.
    fake_s3 = MagicMock()
    fake_s3.head_object.return_value = {"ETag": '"etag-1"', "ContentLength": 42}
    fake_paginator = MagicMock()
    fake_paginator.paginate.return_value = [{"Contents": [{"Key": "prefix/"}, {"Key": "prefix/one.json"}]}]
    fake_s3.get_paginator.return_value = fake_paginator
    fake_boto3 = types.SimpleNamespace(client=lambda _svc: fake_s3)

    with patch.dict(sys.modules, {"boto3": fake_boto3}):
        with pytest.raises(ValueError, match="Invalid S3 URI"):
            dist_manifest._head_s3_object("s3://bucket-only")
        s3_cfg = Config(data=DataConfig(type=DataGenType.ShareGPT, path="s3://my-bucket/prefix/*"))
        s3_manifest = build_pinned_manifest(s3_cfg)
        assert len(s3_manifest.files) == 1
        assert s3_manifest.files[0].digest == "etag-1"
        verify_pinned_manifest(s3_manifest)

        # Direct non-glob S3 URI + ETag mismatch detection.
        direct_uris = dist_manifest._expand_s3_uris(["s3://my-bucket/exact.json"], "s3://my-bucket/dir/")
        assert "s3://my-bucket/exact.json" in direct_uris
        fake_s3.head_object.return_value = {"ETag": '"etag-changed"', "ContentLength": 42}
        with pytest.raises(ManifestVerificationError, match="S3 object changed"):
            verify_pinned_manifest(s3_manifest)

    # plan_sessions_lpt orders descending by num_events and breaks ties by session_index.
    fake_sess_gen = MagicMock()
    fake_sess_gen.get_session_info.side_effect = [
        {"session_id": "s0", "num_events": 2},
        {"session_id": "s1", "num_events": 5},
        {"session_id": "s2", "num_events": 5},
    ]
    planned = plan_sessions_lpt(fake_sess_gen, 0, 3)
    assert [p.session_id for p in planned] == ["s1", "s2", "s0"]
    assert sha256_file(f1)[1] == len(f1.read_bytes())


# Exercises build_global_arrival_offsets for constant, Poisson, zero-rate, and LoRA/affinity sharding.
def test_sharding_constant_poisson_lora_and_affinity() -> None:
    seed = derive_stage_seed(123, 0)
    assert derive_worker_seed(123, 0) != derive_worker_seed(123, 1)

    const_stage = StandardLoadStage(rate=10, duration=3)
    const_offsets = build_global_arrival_offsets(const_stage, LoadType.CONSTANT, seed)
    assert len(const_offsets) == 30
    assert float(const_offsets[-1]) == pytest.approx(3.0)

    pois_offsets = build_global_arrival_offsets(const_stage, LoadType.POISSON, seed)
    assert len(pois_offsets) > 0
    assert all(0.0 <= float(x) <= 3.0 + 1e-6 for x in pois_offsets)

    zero_stage = StandardLoadStage(rate=0.1, duration=1)
    assert len(build_global_arrival_offsets(zero_stage, LoadType.CONSTANT, seed)) == 0

    datagen = _AffinityTestGenerator(preferred_workers=[0, 1, 2, 3], pinned_count=2)
    with pytest.raises(ValueError, match="worker_rank"):
        build_worker_stage_requests(0, const_offsets, datagen, worker_rank=2, num_workers=2)

    w0 = build_worker_stage_requests(
        0,
        const_offsets[:8],
        datagen,
        worker_rank=0,
        num_workers=4,
        lora_adapters=["a", "b"],
        lora_weights=[0.5, 0.5],
        stage_seed=seed,
    )
    w1 = build_worker_stage_requests(
        0,
        const_offsets[:8],
        datagen,
        worker_rank=1,
        num_workers=4,
        lora_adapters=["a", "b"],
        lora_weights=[0.5, 0.5],
        stage_seed=seed,
    )
    w2 = build_worker_stage_requests(
        0,
        const_offsets[:8],
        datagen,
        worker_rank=2,
        num_workers=4,
        lora_adapters=["a", "b"],
        lora_weights=[0.5, 0.5],
        stage_seed=seed,
    )
    # pinned_count=2 routes all affinity requests to ranks 0 and 1, leaving rank 2 empty.
    assert len(w0) == 4
    assert len(w1) == 4
    assert len(w2) == 0
    assert all(r.lora_adapter in ("a", "b") for r in w0 + w1)


# Verifies CompactRequestRecord JSONL parity with asdict(), lightweight reconstruction, aggregator, and session enrichment.
def test_artifacts_parity_reconstruction_aggregation_and_enrichment(tmp_path: Path) -> None:
    rec_stream = _make_record(
        cached_prompt_tokens=6,
        cacheable_prompt_tokens=12,
        retries_attempted=1,
        retries_recovered=True,
        retry_wasted_sec=0.02,
        ttft_slo_sec=0.2,
        tpot_slo_sec=0.1,
        request_latency_slo_sec=1.0,
        session_id="sess-1",
        graph_event_id="ev-stream",
        first_content_token_time=100.1,
    )
    # Fast self.__dict__ encoding must match dataclasses.asdict() byte-for-byte.
    expected_json = (json.dumps(dataclasses.asdict(rec_stream), separators=(",", ":")) + "\n").encode("utf-8")
    assert rec_stream.to_json_line() == expected_json
    assert CompactRequestRecord.from_json_line(rec_stream.to_json_line().decode("utf-8")) == rec_stream

    with pytest.raises(ValueError, match="must decode to an object"):
        CompactRequestRecord.from_json_line("[1, 2]")

    # Lightweight RequestLifecycleMetric reconstruction for streamed, unary, and error records.
    lm_stream = rec_stream.to_lightweight_lifecycle_metric()
    assert isinstance(lm_stream.info.response_metrics, StreamedResponseMetrics)
    assert len(lm_stream.info.response_metrics.output_token_times) == 4
    assert lm_stream.info.response_metrics.chunk_times == [100.1]

    rec_unary = _make_record(streamed=False, session_id="sess-nonstream", graph_event_id="ev-unary")
    lm_unary = rec_unary.to_lightweight_lifecycle_metric()
    assert isinstance(lm_unary.info.response_metrics, UnaryResponseMetrics)

    rec_err = _make_record(error_type="HTTP Error 500", error_msg="boom", session_id="sess-1", graph_event_id="ev-err")
    lm_err = rec_err.to_lightweight_lifecycle_metric()
    assert lm_err.error is not None and lm_err.error.error_type == "HTTP Error 500"

    rec_cancel = _make_record(error_type="StageTeardownCancelled", error_msg="cancelled", cancelled=True)
    rec_tool_mismatch = _make_record(tool_mismatch=True, has_tool_calls=True)
    rec_tok_mismatch = _make_record(token_mismatch=True)
    rec_no_first = _make_record(
        streamed=True,
        session_id="sess-no-out",
        graph_event_id="ev-empty",
        first_content_token_time=None,
    )

    # Seal + compress_sealed_chunk for both shared output_dir and RPC-streamed modes.
    shared_dir = tmp_path / "shared"
    writer = GzipChunkWriter("run-1", 0, 0, max_records=100, output_dir=shared_dir)
    for r in (rec_stream, rec_unary, rec_err, rec_cancel, rec_tool_mismatch, rec_tok_mismatch, rec_no_first):
        assert writer.append_and_seal(r) is None
    sealed = writer.seal()
    assert isinstance(sealed, SealedChunkBuffer)
    chunk = compress_sealed_chunk(sealed)
    writer.record_closed_chunk(chunk)
    assert chunk.streamed_via_rpc is False
    chunk_path = shared_dir / chunk.relative_path
    assert chunk_path.is_file()
    assert hashlib.sha256(chunk_path.read_bytes()).hexdigest() == chunk.sha256
    assert len(list(iter_chunk_records(chunk_path, expected_sha256=chunk.sha256))) == 7

    with pytest.raises(ValueError, match="digest mismatch"):
        list(iter_chunk_records(chunk_path, expected_sha256="0" * 64))

    # StreamingSummaryAggregator exercises goodput, SLOs, cache hits, retries, failures, cancellations, mismatches.
    agg = StreamingSummaryAggregator()
    for r in (rec_stream, rec_unary, rec_err, rec_cancel, rec_tool_mismatch, rec_tok_mismatch):
        agg.add(r)
    summary = agg.build_summary([50.0, 90.0, 99.0])
    succ = summary["successes"]
    fail = summary["failures"]
    canc = summary["cancelled"]
    assert isinstance(succ, dict) and succ["count"] == 4
    assert isinstance(fail, dict) and fail["count"] == 1
    assert isinstance(canc, dict) and canc["count"] == 1

    # enrich_sessions_from_chunks covers empty input and all TFUT branches.
    enrich_sessions_from_chunks([], [(chunk_path, chunk.sha256)])
    sessions = [
        SessionLifecycleMetric(
            session_id="sess-1",
            stage_id=0,
            file_path="f",
            start_time=100.0,
            end_time=101.0,
            duration_sec=1.0,
            dispatch_perf_counter=100.0,
            num_events=2,
            num_events_completed=2,
            user_facing_event_ids=["ev-stream"],
        ),
        SessionLifecycleMetric(
            session_id="sess-no-uf",
            stage_id=0,
            file_path="f",
            start_time=100.0,
            end_time=101.0,
            duration_sec=1.0,
            dispatch_perf_counter=100.0,
            num_events=1,
            num_events_completed=1,
            user_facing_event_ids=[],
        ),
        SessionLifecycleMetric(
            session_id="sess-no-anchor",
            stage_id=0,
            file_path="f",
            start_time=100.0,
            end_time=101.0,
            duration_sec=1.0,
            dispatch_perf_counter=None,
            num_events=1,
            num_events_completed=1,
            user_facing_event_ids=["ev-stream"],
        ),
        SessionLifecycleMetric(
            session_id="sess-nonstream",
            stage_id=0,
            file_path="f",
            start_time=100.0,
            end_time=101.0,
            duration_sec=1.0,
            dispatch_perf_counter=100.0,
            num_events=1,
            num_events_completed=1,
            user_facing_event_ids=["ev-unary"],
        ),
        SessionLifecycleMetric(
            session_id="sess-no-out",
            stage_id=0,
            file_path="f",
            start_time=100.0,
            end_time=101.0,
            duration_sec=1.0,
            dispatch_perf_counter=100.0,
            num_events=1,
            num_events_completed=1,
            user_facing_event_ids=["ev-empty"],
        ),
        SessionLifecycleMetric(
            session_id="sess-missing-ev",
            stage_id=0,
            file_path="f",
            start_time=100.0,
            end_time=101.0,
            duration_sec=1.0,
            dispatch_perf_counter=100.0,
            num_events=1,
            num_events_completed=1,
            user_facing_event_ids=["ev-never-seen"],
        ),
    ]
    enrich_sessions_from_chunks(sessions, [(chunk_path, chunk.sha256)])
    assert sessions[0].tfut_sec == pytest.approx(0.1)
    assert sessions[0].total_cached_tokens == 6
    assert sessions[0].retries_attempted == 1
    assert sessions[0].error is not None
    assert sessions[1].tfut_none_reason == "no_user_facing"
    assert sessions[2].tfut_none_reason == "no_dispatch_anchor"
    assert sessions[3].tfut_none_reason == "non_streaming"
    assert sessions[4].tfut_none_reason == "no_output_tokens"
    assert sessions[5].tfut_none_reason == "no_user_facing"

    # RunManifest atomic write.
    rm = RunManifest(run_id="run-1", status="COMPLETED", num_workers=2)
    m_path = tmp_path / "manifest" / "run_manifest.json"
    rm.write(m_path)
    assert json.loads(m_path.read_text(encoding="utf-8"))["status"] == "COMPLETED"


# Verifies DistributedWorkerMetricCollector async chunk-boundary compression ordering, error propagation, and breakers.
async def test_worker_collector_async_gzip_ordering_and_error_propagation() -> None:
    delivered: list[ClosedArtifactChunk] = []
    errors: list[Exception] = []
    breaker_cfg = CircuitBreakerConfig(
        name="err-breaker",
        metrics=MetricsSpec(matches=["error != null"], rules=["error != null"]),
        triggers=[TriggerConsecutive(type="consecutive", threshold=2)],
    )
    matcher = _LocalBreakerMatcher(breaker_cfg)
    collector = DistributedWorkerMetricCollector(
        tokenizer=None,
        use_server_output_tokens=False,
        breaker_matchers=[matcher],
        on_chunk_ready=delivered.append,
        on_compaction_error=errors.append,
    )
    clock = StageClock(
        stage_wall_t0_ns=1_000_000_000, clock_offset_ns=0, wall_ns_fn=lambda: 1_000_000_000, mono_fn=lambda: 10.0
    )
    writer = GzipChunkWriter("run-async", 0, 0, max_records=2, compresslevel=1)
    collector.configure_stage(clock, writer, collect_telemetry=True)

    for idx in range(5):
        collector.register_sent_index(10.0 + idx, idx)
        metric = RequestLifecycleMetric(
            stage_id=0,
            scheduled_time=10.0 + idx,
            start_time=10.001 + idx,
            end_time=10.01 + idx,
            request_data="{}",
            info=InferenceInfo(
                request_metrics=RequestMetrics(text=Text(input_tokens=4)),
                response_metrics=StreamedResponseMetrics(
                    output_tokens=2,
                    chunk_times=[10.005 + idx],
                    output_token_times=[10.005 + idx, 10.008 + idx],
                    reasoning_chunk_times=[10.004 + idx],
                    tool_chunk_times=[10.009 + idx],
                ),
            ),
            error=stage_teardown_cancelled_error() if idx == 4 else None,
        )
        collector.record_metric(metric)

    await collector.drain_pending()
    await collector.flush_stage(writer)
    collector.close()
    collector.close()  # Idempotent close.

    assert errors == []
    assert [c.chunk_id for c in delivered] == [
        "stage0_w0_000000",
        "stage0_w0_000001",
        "stage0_w0_000002",
    ]
    assert [c.record_count for c in delivered] == [2, 2, 1]
    assert collector.cancelled_count == 1
    assert collector.recorded_count == 5
    assert collector.get_metrics() == []
    samples, hits = collector.drain_telemetry()
    assert len(samples) == 5
    # Only the cancelled request (idx 4) carries an error, so the breaker matches exactly once.
    assert [h.hit for h in hits] == [1]
    # Verify compressed bytes are valid gzip JSONL.
    decoded_lines = gzip.decompress(delivered[0].compressed_bytes).decode("utf-8").strip().splitlines()
    assert len(decoded_lines) == 2

    # Verify compression error propagation to callback, drain_pending, and flush_stage.
    err_collector = DistributedWorkerMetricCollector(
        tokenizer=None,
        use_server_output_tokens=False,
        breaker_matchers=[],
        on_chunk_ready=lambda _c: None,
        on_compaction_error=errors.append,
    )
    err_writer = GzipChunkWriter("run-err", 0, 0, max_records=1)
    err_collector.configure_stage(clock, err_writer, collect_telemetry=False)
    with patch("inference_perf.distributed.worker.compress_sealed_chunk", side_effect=OSError("disk full")):
        err_collector.record_metric(
            RequestLifecycleMetric(
                stage_id=0,
                scheduled_time=10.0,
                start_time=10.0,
                end_time=10.1,
                request_data="{}",
                info=InferenceInfo(
                    request_metrics=RequestMetrics(text=Text(input_tokens=1)),
                    response_metrics=UnaryResponseMetrics(output_tokens=1),
                ),
                error=None,
            )
        )
        with pytest.raises(OSError, match="disk full"):
            await err_collector.flush_stage(err_writer)
        with pytest.raises(OSError, match="disk full"):
            await err_collector.drain_pending()
    err_collector.close()
    assert len(errors) == 1


# Exercises main-thread calls to worker and coordinator setup helpers so coverage traces code normally run in to_thread.
def test_worker_and_coordinator_blocking_helpers_on_main_thread(tmp_path: Path) -> None:
    cfg = Config(
        api=APIConfig(type=APIType.Completion, streaming=True),
        data=DataConfig(type=DataGenType.Mock),
        load=LoadConfig(
            base_seed=77,
            stages=[StandardLoadStage(rate=4, duration=2)],
            lora_traffic_split=[MultiLoRAConfig(name="lora-a", split=1.0)],
            circuit_breakers=["cb-1"],
        ),
        circuit_breakers=[
            CircuitBreakerConfig(
                name="cb-1",
                metrics=MetricsSpec(matches=["error != null"], rules=["error != null"]),
                triggers=[TriggerConsecutive(type="consecutive", threshold=3)],
            )
        ],
        server=ModelServerClientConfig(type=ModelServerType.MOCK, base_url="http://127.0.0.1:1"),
        storage=StorageConfig(local_storage=StorageConfigBase(path=str(tmp_path / "reports"))),
        distributed=DistributedConfig(role=DistributedRole.COORDINATOR, num_workers=2),
    )

    # Coordinator _resolve_once on main thread (plus validation guards).
    coord = DistributedCoordinator(cfg, artifact_dir=tmp_path / "coord_art")
    coord._resolve_once()
    assert coord.manifest_path.is_file()
    assert "cb-1" in coord._breakers

    no_server_coord = DistributedCoordinator(
        Config(server=None, distributed=DistributedConfig(role=DistributedRole.COORDINATOR))
    )
    with pytest.raises(ValueError, match="server"):
        no_server_coord._resolve_once()

    no_stage_coord = DistributedCoordinator(
        Config(
            server=ModelServerClientConfig(type=ModelServerType.MOCK, base_url="http://127.0.0.1:1"),
            load=LoadConfig(stages=[]),
            distributed=DistributedConfig(role=DistributedRole.COORDINATOR),
        )
    )
    with pytest.raises(ValueError, match="at least one stage"):
        no_stage_coord._resolve_once()

    # Worker _build_runtime_components + _prepare_stage_blocking on main thread.
    worker = DistributedWorker(DistributedConfig(role=DistributedRole.WORKER, worker_id="w-unit"))
    worker.config = cfg
    worker.worker_rank = 0
    worker.num_workers = 2
    worker._build_runtime_components()
    # Second call is a no-op once components exist.
    worker._build_runtime_components()

    planned, reqs = worker._prepare_stage_blocking(
        pb.PrepareStage(
            run_id="run-u",
            stage_id=0,
            stage_kind=pb.STAGE_KIND_STANDARD,
            stage_seed=derive_stage_seed(77, 0),
            planned_total_requests=8,
        )
    )
    assert planned == 4
    assert len(reqs) == 4
    assert all(r.lora_adapter == "lora-a" for r in reqs)

    # Error branches for mismatched stage kind and unsupported stage kind.
    with pytest.raises(TypeError, match="SessionGenerator"):
        worker._prepare_stage_blocking(pb.PrepareStage(run_id="run-u", stage_id=0, stage_kind=pb.STAGE_KIND_SESSION_REPLAY))
    with pytest.raises(ValueError, match="Unsupported stage kind"):
        worker._prepare_stage_blocking(pb.PrepareStage(run_id="run-u", stage_id=0, stage_kind=pb.STAGE_KIND_UNSPECIFIED))

    # _compute_queued_count + _calibrate_metric_timestamps direct checks.
    assert worker._compute_queued_count() == 0
    worker._stage_scheduled_monos = [1.0, 2.0, 3.0]
    worker._mono_fn = lambda: 2.5
    assert worker._compute_queued_count() == 2

    clock = StageClock(
        stage_wall_t0_ns=5_000_000_000, clock_offset_ns=0, wall_ns_fn=lambda: 5_000_000_000, mono_fn=lambda: 1.0
    )
    m = RequestLifecycleMetric(
        stage_id=0,
        scheduled_time=1.0,
        start_time=1.1,
        end_time=1.5,
        request_data="{}",
        info=InferenceInfo(
            request_metrics=RequestMetrics(text=Text(input_tokens=1)),
            response_metrics=StreamedResponseMetrics(
                output_tokens=1,
                chunk_times=[1.2],
                output_token_times=[1.2],
                reasoning_chunk_times=[1.15],
                tool_chunk_times=[1.25],
            ),
        ),
        error=None,
    )
    _calibrate_metric_timestamps(m, clock, client_mono_shift=0.0)
    assert m.start_time == pytest.approx(5.1)


# Exercises proto/generate.py CLI main() in --check (pass and stale) and write modes against a temp directory.
def test_proto_generate_main_check_and_write(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_rendered = {name: f"# content for {name}\n" for name in proto_generate.GENERATED_FILES}
    monkeypatch.setattr(proto_generate, "PROTO_DIR", tmp_path)
    monkeypatch.setattr(proto_generate, "render_generated_files", lambda: fake_rendered)

    # Stale/missing check returns exit code 1.
    monkeypatch.setattr(sys, "argv", ["generate.py", "--check"])
    assert proto_generate.main() == 1

    # Write mode creates all files and returns exit code 0.
    monkeypatch.setattr(sys, "argv", ["generate.py"])
    assert proto_generate.main() == 0
    for name, expected in fake_rendered.items():
        assert (tmp_path / name).read_text(encoding="utf-8") == expected

    # Now --check passes with exit code 0.
    monkeypatch.setattr(sys, "argv", ["generate.py", "--check"])
    assert proto_generate.main() == 0


# Exercises main_cli() distributed worker and coordinator role dispatch including error exit paths.
def test_main_cli_distributed_role_dispatch(monkeypatch: pytest.MonkeyPatch) -> None:
    import inference_perf.main as main_mod

    monkeypatch.setattr(sys, "argv", ["inference-perf"])
    base_cfg = Config(distributed=DistributedConfig(role=DistributedRole.WORKER, coordinator_address="127.0.0.1:50051"))
    ran_roles: list[str] = []

    class _FakeWorker:
        def __init__(self, _cfg: DistributedConfig, *, initial_config: Optional[Config] = None) -> None:
            assert initial_config is base_cfg

        async def run(self) -> None:
            ran_roles.append("worker")

    class _FakeCoordinator:
        def __init__(self, _cfg: Config) -> None:
            pass

        async def run(self) -> object:
            ran_roles.append("coordinator")
            return types.SimpleNamespace(
                run_id="r-1",
                reports=[
                    types.SimpleNamespace(name="summary_lifecycle_metrics", contents={"ok": True}),
                    types.SimpleNamespace(name="stage_0_lifecycle_metrics", contents={"ok": True}),
                ],
            )

    monkeypatch.setattr(main_mod, "read_config", lambda *_a, **_kw: base_cfg)
    with patch("inference_perf.distributed.worker.DistributedWorker", _FakeWorker):
        main_mod.main_cli()
    assert ran_roles == ["worker"]

    coord_cfg = Config(distributed=DistributedConfig(role=DistributedRole.COORDINATOR, num_workers=1))
    monkeypatch.setattr(main_mod, "read_config", lambda *_a, **_kw: coord_cfg)
    with patch("inference_perf.distributed.coordinator.DistributedCoordinator", _FakeCoordinator):
        main_mod.main_cli()
    assert ran_roles == ["worker", "coordinator"]

    # Verify non-zero exit when worker or coordinator raises.
    class _FailingWorker:
        def __init__(self, _cfg: DistributedConfig, *, initial_config: Optional[Config] = None) -> None:
            assert initial_config is base_cfg

        async def run(self) -> None:
            raise RuntimeError("boom")

    monkeypatch.setattr(main_mod, "read_config", lambda *_a, **_kw: base_cfg)
    with patch("inference_perf.distributed.worker.DistributedWorker", _FailingWorker):
        with pytest.raises(SystemExit) as exc_info:
            main_mod.main_cli()
        assert exc_info.value.code == 1

    class _FailingCoordinator:
        def __init__(self, _cfg: Config) -> None:
            pass

        async def run(self) -> object:
            raise RuntimeError("coord-boom")

    monkeypatch.setattr(main_mod, "read_config", lambda *_a, **_kw: coord_cfg)
    with patch("inference_perf.distributed.coordinator.DistributedCoordinator", _FailingCoordinator):
        with pytest.raises(SystemExit) as exc_info:
            main_mod.main_cli()
        assert exc_info.value.code == 1


# Builds a streamed metric with two one-token completion chunks and a configurable server completion_tokens count.
def _streamed_metric_with_server_count(server_tokens: int, *, has_tool_calls: bool) -> RequestLifecycleMetric:
    chunks = [json.dumps({"choices": [{"text": " a"}]}), json.dumps({"choices": [{"text": " b"}]})]
    return RequestLifecycleMetric(
        stage_id=0,
        scheduled_time=1.0,
        start_time=1.0,
        end_time=2.0,
        request_data="{}",
        info=InferenceInfo(
            request_metrics=RequestMetrics(text=Text(input_tokens=3)),
            response_metrics=StreamedResponseMetrics(
                output_tokens=2,
                response_chunks=chunks,
                chunk_times=[1.2, 1.4],
                output_token_times=[1.2, 1.4],
                server_usage={"completion_tokens": server_tokens},
                has_tool_calls=has_tool_calls,
            ),
        ),
        error=None,
    )


# Compacts streamed metrics whose re-tokenized chunk count is 2 against server counts of 5, 500 (tool turn) and 2.
# Expects token_count_mismatch for the plain response, tool_token_count_mismatch for the tool turn, neither when they agree.
def test_compact_flags_token_and_tool_count_mismatch() -> None:
    tokenizer = MagicMock(spec=CustomTokenizer)
    tokenizer.count_tokens.return_value = 1

    plain = compact_from_lifecycle_metric(_streamed_metric_with_server_count(5, has_tool_calls=False), tokenizer)
    assert (plain.token_count_mismatch, plain.tool_token_count_mismatch) == (True, False)

    tool = compact_from_lifecycle_metric(_streamed_metric_with_server_count(500, has_tool_calls=True), tokenizer)
    assert (tool.token_count_mismatch, tool.tool_token_count_mismatch) == (False, True)

    agreeing = compact_from_lifecycle_metric(_streamed_metric_with_server_count(2, has_tool_calls=False), tokenizer)
    assert (agreeing.token_count_mismatch, agreeing.tool_token_count_mismatch) == (False, False)


# Builds summaries from an empty aggregator, a failed-only one, a cancelled-only one, and one flagged record.
# Expects zero counts with the requested rate or interval echoed when empty, cached prompt tokens kept per outcome,
# and the benchmark window taken from all requests (100.0 to 100.5) when every request was cancelled.
def test_summary_aggregator_empty_unanswered_and_flag_counters() -> None:
    empty_rate = StreamingSummaryAggregator().build_summary([50.0], stage_rate=5.0, stage_concurrency=3)
    assert empty_rate["benchmark_time_seconds"] == 0.0
    assert empty_rate["load_summary"] == {
        "count": 0,
        "schedule_delay": None,
        "send_duration": 0.0,
        "requested_rate": 5.0,
        "achieved_rate": 0.0,
        "concurrency": 3,
    }

    empty_interval = StreamingSummaryAggregator().build_summary([50.0], stage_request_interval="Exponential(2)")
    assert empty_interval["load_summary"] == {
        "count": 0,
        "schedule_delay": None,
        "send_duration": 0.0,
        "request_interval": "Exponential(2)",
        "achieved_rate": 0.0,
    }

    failed_only = StreamingSummaryAggregator()
    failed_only.add(
        _make_record(error_type="HTTP Error 500", error_msg="boom", cached_prompt_tokens=6, cacheable_prompt_tokens=12)
    )
    assert failed_only.failed_cached_prompt_tokens == 6.0

    cancelled_only = StreamingSummaryAggregator()
    cancelled_only.add(
        _make_record(
            error_type="StageTeardownCancelled",
            error_msg="cancelled",
            cancelled=True,
            cached_prompt_tokens=4,
            cacheable_prompt_tokens=12,
        )
    )
    assert cancelled_only.cancelled_cached_prompt_tokens == 4.0
    assert cancelled_only.build_summary([50.0])["benchmark_time_seconds"] == pytest.approx(0.5)

    flagged = StreamingSummaryAggregator()
    flagged.add(
        dataclasses.replace(_make_record(), token_ids_returned=True, client_fallback_prompt=True, client_fallback_output=True)
    )
    assert (flagged.requests_with_token_ids, flagged.client_fallback_prompt, flagged.client_fallback_output) == (1, 1, 1)


# Records one metric with no running event loop and a 1-record chunk limit.
# Expects the chunk to be compressed and delivered synchronously, with a digest that matches its bytes.
def test_worker_collector_compresses_synchronously_without_event_loop() -> None:
    delivered: list[ClosedArtifactChunk] = []
    collector = DistributedWorkerMetricCollector(
        tokenizer=None,
        use_server_output_tokens=False,
        breaker_matchers=[],
        on_chunk_ready=delivered.append,
    )
    clock = StageClock(
        stage_wall_t0_ns=1_000_000_000, clock_offset_ns=0, wall_ns_fn=lambda: 1_000_000_000, mono_fn=lambda: 10.0
    )
    writer = GzipChunkWriter("run-sync", 0, 0, max_records=1)
    collector.configure_stage(clock, writer, collect_telemetry=False)
    collector.record_metric(
        RequestLifecycleMetric(
            stage_id=0,
            scheduled_time=10.0,
            start_time=10.0,
            end_time=10.1,
            request_data="{}",
            info=InferenceInfo(
                request_metrics=RequestMetrics(text=Text(input_tokens=1)),
                response_metrics=UnaryResponseMetrics(output_tokens=1),
            ),
            error=None,
        )
    )
    collector.close()

    assert [c.record_count for c in delivered] == [1]
    assert writer.closed_chunks == delivered
    assert hashlib.sha256(delivered[0].compressed_bytes).hexdigest() == delivered[0].sha256


# Calls the worker's chunk-closed and compaction-error callbacks directly.
# Expects only an RPC-streamed chunk to be queued for upload, and a compaction error to fence the worker with the
# error text in its abort reason.
async def test_worker_queues_only_rpc_chunks_and_fences_on_compaction_error() -> None:
    worker = DistributedWorker(DistributedConfig(role=DistributedRole.WORKER, worker_id="w-callbacks"))
    rpc_chunk = ClosedArtifactChunk(
        chunk_id="c0",
        stage_id=0,
        worker_rank=0,
        sha256="0" * 64,
        byte_size=1,
        record_count=1,
        relative_path="chunks/worker_0/c0.jsonl.gz",
        compressed_bytes=b"x",
        streamed_via_rpc=True,
    )
    shared_dir_chunk = dataclasses.replace(rpc_chunk, chunk_id="c1", compressed_bytes=b"", streamed_via_rpc=False)

    worker._on_chunk_closed(shared_dir_chunk)
    assert worker._upload_queue.qsize() == 0
    worker._on_chunk_closed(rpc_chunk)
    assert worker._upload_queue.qsize() == 1

    assert not worker._fenced_event.is_set()
    worker._on_compaction_error(OSError("disk full"))
    assert worker._fenced_event.is_set()
    assert worker._stage_halt_event.is_set()
    assert worker._abort_reason is not None and "OSError: disk full" in worker._abort_reason


# Evaluates twice a matcher whose match expression raises at search time (abs() of an object), then a matcher
# whose metric matches while no rule holds. Expects no hit and a single warning for the first, hit=0 for the second.
def test_local_breaker_matcher_expression_failure_and_rule_miss(caplog: pytest.LogCaptureFixture) -> None:
    payload: dict[str, object] = {"error": {"error_type": "HTTP Error 500"}}
    broken = _LocalBreakerMatcher(
        CircuitBreakerConfig(
            name="broken",
            metrics=MetricsSpec(matches=["abs(error) > `0`"], rules=["error != null"]),
            triggers=[TriggerConsecutive(type="consecutive", threshold=2)],
        )
    )
    with caplog.at_level(logging.WARNING, logger="inference_perf.distributed.worker"):
        assert broken.evaluate(payload, 1.0) is None
        assert broken.evaluate(payload, 2.0) is None
    assert sum("Local breaker 'broken'" in record.getMessage() for record in caplog.records) == 1

    rule_miss = _LocalBreakerMatcher(
        CircuitBreakerConfig(
            name="rule-miss",
            metrics=MetricsSpec(matches=["error != null"], rules=["error.error_type == 'never'"]),
            triggers=[TriggerConsecutive(type="consecutive", threshold=2)],
        )
    )
    hit = rule_miss.evaluate(payload, 3.0)
    assert hit is not None
    assert (hit.matched, hit.hit) == (True, 0)


# Starts a runtime metrics server on an ephemeral port, then triggers an OSError port collision on that same port.
# Expects the first call to bind and serve, the collision to log an error and return None without raising, and linger helpers to stop cleanly.
async def test_runtime_metrics_server_bind_collision_and_linger(caplog: pytest.LogCaptureFixture) -> None:
    import asyncio
    import time

    from prometheus_client import CollectorRegistry

    from inference_perf.config import RuntimeMetricsConfig
    from inference_perf.distributed.factory import linger_runtime_metrics_async, start_runtime_metrics_server

    registry = CollectorRegistry()
    assert start_runtime_metrics_server(registry, None) is None

    server = start_runtime_metrics_server(registry, RuntimeMetricsConfig(port=0, linger_seconds=0.0), addr="127.0.0.1")
    assert server is not None
    assert server.bound_port is not None and server.bound_port > 0
    try:
        with caplog.at_level(logging.ERROR, logger="inference_perf.distributed.factory"):
            collided = start_runtime_metrics_server(
                registry,
                RuntimeMetricsConfig(port=server.bound_port, linger_seconds=0.0),
                addr="127.0.0.1",
            )
        assert collided is None
        assert any("Could not start the runtime metrics endpoint" in r.getMessage() for r in caplog.records)
    finally:
        await linger_runtime_metrics_async(server, linger_seconds=0.0, run_end_mono=time.perf_counter())
        assert server.bound_port is None

    await linger_runtime_metrics_async(None, linger_seconds=1.0, run_end_mono=time.perf_counter())

    # Positive linger stops after wait; cancelling an active linger still stops the server cleanly.
    server2 = start_runtime_metrics_server(registry, RuntimeMetricsConfig(port=0, linger_seconds=0.01), addr="127.0.0.1")
    assert server2 is not None
    await linger_runtime_metrics_async(server2, linger_seconds=0.01, run_end_mono=time.perf_counter())
    assert server2.bound_port is None

    server3 = start_runtime_metrics_server(registry, RuntimeMetricsConfig(port=0, linger_seconds=10.0), addr="127.0.0.1")
    assert server3 is not None
    linger_task = asyncio.create_task(
        linger_runtime_metrics_async(server3, linger_seconds=10.0, run_end_mono=time.perf_counter())
    )
    await asyncio.sleep(0.02)
    linger_task.cancel()
    await linger_task
    assert server3.bound_port is None
