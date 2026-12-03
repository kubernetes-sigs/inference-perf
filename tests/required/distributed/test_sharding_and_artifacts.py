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
"""Unit tests for deterministic expression sharding, streaming aggregation parity, and coordinator memory bounds."""

from __future__ import annotations

import json
import tempfile
import tracemalloc
from collections import defaultdict
from pathlib import Path

import numpy as np
import pytest
from tokenizers import Tokenizer, models, pre_tokenizers

from inference_perf.apis import (
    ErrorResponseInfo,
    InferenceInfo,
    RequestLifecycleMetric,
    StreamedResponseMetrics,
    UnaryResponseMetrics,
)
from inference_perf.apis.base import stage_teardown_cancelled_error
from inference_perf.config import (
    APIConfig,
    APIType,
    CustomTokenizerConfig,
    DataConfig,
    DataGenType,
    GoodputConfig,
    LoadType,
    SharedPrefix,
    StandardLoadStage,
)
from inference_perf.datagen.synthetic.mock_datagen import MockDataGenerator
from inference_perf.datagen.synthetic.shared_prefix_datagen import SharedPrefixDataGenerator
from inference_perf.distributed.artifacts import (
    CompactRequestRecord,
    GzipChunkWriter,
    StreamingSummaryAggregator,
    compact_from_lifecycle_metric,
    iter_chunk_records,
)
from inference_perf.distributed.sharding import (
    build_global_arrival_offsets,
    build_worker_stage_requests,
    derive_stage_seed,
    derive_worker_seed,
)
from inference_perf.payloads import RequestMetrics, Text
from inference_perf.reportgen.base import summarize_requests
from inference_perf.utils.custom_tokenizer import CustomTokenizer


# Builds a lightweight offline CustomTokenizer from a temporary WordLevel tokenizer.json (~4ms load).
def _build_fast_test_tokenizer() -> CustomTokenizer:
    with tempfile.TemporaryDirectory() as tmpdir:
        dest = Path(tmpdir)
        vocab = {"<unk>": 0, **{f"w{i}": i + 1 for i in range(512)}}
        tok = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
        tok.pre_tokenizer = pre_tokenizers.Whitespace()
        tok.save(str(dest / "tokenizer.json"))
        (dest / "tokenizer_config.json").write_text(
            json.dumps({"tokenizer_class": "PreTrainedTokenizerFast", "unk_token": "<unk>"}),
            encoding="utf-8",
        )
        return CustomTokenizer(CustomTokenizerConfig(pretrained_model_name_or_path=str(dest)))


# Verifies that rate expressions (#829) and stochastic request_interval expressions (#856 Exponential & Gamma)
# partition cleanly across 1, 2, 4, and 7 workers with exact global offset union and zero overlap.
@pytest.mark.parametrize(
    "stage",
    [
        StandardLoadStage(rate="Min(5 + t/2, 20)", duration=10),
        StandardLoadStage(request_interval="Exponential(12)", duration=10),
        StandardLoadStage(request_interval="Gamma(0.25, 0.4)", duration=10),
    ],
)
@pytest.mark.parametrize("num_workers", [1, 2, 4, 7])
def test_expression_schedule_sharding_preserves_exact_global_union(stage: StandardLoadStage, num_workers: int) -> None:
    stage_seed = derive_stage_seed(base_seed=42, stage_id=0)
    expected_offsets = build_global_arrival_offsets(stage, LoadType.CONSTANT, stage_seed)
    assert len(expected_offsets) > 0

    seen_indices: list[int] = []
    reconstructed_offsets: dict[int, float] = {}
    for rank in range(num_workers):
        datagen = MockDataGenerator(APIConfig(type=APIType.Completion), DataConfig(type=DataGenType.Mock), None)
        worker_offsets = build_global_arrival_offsets(stage, LoadType.CONSTANT, stage_seed)
        np.testing.assert_array_equal(worker_offsets, expected_offsets)
        reqs = build_worker_stage_requests(0, worker_offsets, datagen, rank, num_workers, stage_seed=stage_seed)
        for req in reqs:
            seen_indices.append(req.global_index)
            reconstructed_offsets[req.global_index] = req.offset_sec

    assert sorted(seen_indices) == list(range(len(expected_offsets)))
    for idx, off in enumerate(expected_offsets):
        assert reconstructed_offsets[idx] == pytest.approx(float(off), abs=1e-12)


# Verifies multi-turn SharedPrefix pins all rounds of a user_session_id to one pod even when num_groups % N != 0,
# while preserving identical shared prefixes across pods (no num_groups multiplication).
def test_shared_prefix_multi_turn_pins_sessions_and_preserves_working_set() -> None:
    tok = _build_fast_test_tokenizer()
    cfg_data = DataConfig(
        type=DataGenType.SharedPrefix,
        shared_prefix=SharedPrefix(
            num_groups=3,
            num_prompts_per_group=4,
            system_prompt_len=8,
            question_len=4,
            output_len=4,
            enable_multi_turn_chat=True,
            seed=1234,
        ),
    )
    stage = StandardLoadStage(rate="6", duration=2)
    stage_seed = derive_stage_seed(base_seed=99, stage_id=0)
    offsets = build_global_arrival_offsets(stage, LoadType.CONSTANT, stage_seed)
    num_workers = 2

    session_owners: dict[int, set[int]] = defaultdict(set)
    prefixes_by_worker: list[list[str]] = []
    for rank in range(num_workers):
        dg = SharedPrefixDataGenerator(APIConfig(type=APIType.Completion), cfg_data, tok)
        prefixes_by_worker.append(list(dg.prefix_texts))
        reqs = build_worker_stage_requests(0, offsets, dg, rank, num_workers, stage_seed=stage_seed)
        for req in reqs:
            group_id = req.global_index % 3
            session_owners[group_id].add(rank)

    # Identical prefix corpus across all pods (exact KV-cache working set).
    assert prefixes_by_worker[0] == prefixes_by_worker[1]
    # Every user group is owned by exactly one worker pod.
    for group_id, owners in session_owners.items():
        assert len(owners) == 1, f"Group {group_id} split across pods {owners}"


# Ensures derive_worker_seed generates distinct, non-sequential seeds across worker ranks.
def test_derive_worker_seed_produces_independent_streams() -> None:
    seeds = [derive_worker_seed(42, r) for r in range(8)]
    assert len(set(seeds)) == 8
    assert seeds[1] != seeds[0] + 1


# Builds a mixed sample of streamed successes, retries, failures, and stage-teardown cancellations.
def _sample_lifecycle_metrics() -> list[RequestLifecycleMetric]:
    metrics: list[RequestLifecycleMetric] = []
    base_t = 1_700_000_000.0
    for i in range(20):
        sched = base_t + i * 0.1
        start = sched + 0.005 * (i % 4)
        ttft = 0.04 + 0.002 * (i % 5)
        token_times = [start + ttft + k * 0.01 for k in range(5)]
        end = token_times[-1] + 0.002
        metrics.append(
            RequestLifecycleMetric(
                stage_id=0,
                request_data='{"prompt": "hello world"}',
                info=InferenceInfo(
                    request_metrics=RequestMetrics(text=Text(input_tokens=10 + i)),
                    response_metrics=StreamedResponseMetrics(
                        output_tokens=5,
                        output_token_times=token_times,
                        chunk_times=token_times,
                        server_usage={"prompt_tokens": 10 + i, "completion_tokens": 5},
                    ),
                    retries_attempted=1 if i == 3 else 0,
                    retries_recovered=(i == 3),
                    retry_wasted_sec=0.05 if i == 3 else None,
                ),
                error=None,
                start_time=start,
                end_time=end,
                scheduled_time=sched,
            )
        )
    # One failed request
    metrics.append(
        RequestLifecycleMetric(
            stage_id=0,
            request_data='{"prompt": "fail"}',
            info=InferenceInfo(
                request_metrics=RequestMetrics(text=Text(input_tokens=12)),
                response_metrics=UnaryResponseMetrics(output_tokens=0),
            ),
            error=ErrorResponseInfo(error_type="HTTP Error 503", error_msg="Service Unavailable"),
            start_time=base_t + 2.1,
            end_time=base_t + 2.2,
            scheduled_time=base_t + 2.1,
        )
    )
    # One stage-teardown cancelled request
    metrics.append(
        RequestLifecycleMetric(
            stage_id=0,
            request_data='{"prompt": "cancel"}',
            info=InferenceInfo(request_metrics=RequestMetrics(text=Text(input_tokens=8))),
            error=stage_teardown_cancelled_error(),
            start_time=base_t + 2.2,
            end_time=base_t + 2.5,
            scheduled_time=base_t + 2.2,
        )
    )
    return metrics


# Recursively compares nested summary dicts with float tolerance since pytest.approx rejects nested mappings.
def _assert_approx_nested(actual: object, expected: object, *, rel: float = 1e-6, path: str = "") -> None:
    if isinstance(expected, dict):
        assert isinstance(actual, dict), f"{path}: expected dict, got {type(actual)}"
        assert set(actual.keys()) == set(expected.keys()), (
            f"{path}: keys differ {set(actual.keys())} != {set(expected.keys())}"
        )
        for k, exp_v in expected.items():
            _assert_approx_nested(actual[k], exp_v, rel=rel, path=f"{path}.{k}")
    elif isinstance(expected, float):
        assert isinstance(actual, (int, float)), f"{path}: expected float, got {actual!r}"
        assert float(actual) == pytest.approx(expected, rel=rel, abs=1e-9), f"{path}: {actual} != {expected}"
    else:
        assert actual == expected, f"{path}: {actual!r} != {expected!r}"


# Compares StreamingSummaryAggregator fed from closed gzip chunks against reportgen.base.summarize_requests.
# Asserts numeric equality on latency percentiles, throughput, load_summary, retries, cancelled, failures, and goodput.
def test_streaming_aggregator_matches_summarize_requests_exact(tmp_path: Path) -> None:
    metrics = _sample_lifecycle_metrics()
    percentiles = [0.1, 1.0, 50.0, 90.0, 99.0]
    goodput = GoodputConfig(constraints={"ttft": 0.045, "request_latency": 0.2})

    expected = summarize_requests(
        metrics,
        percentiles,
        stage_rate=10.0,
        goodput_config=goodput,
    ).model_dump()

    writer = GzipChunkWriter("run-test", stage_id=0, worker_rank=0, max_records=7, output_dir=tmp_path)
    for m in metrics:
        writer.append(compact_from_lifecycle_metric(m, tokenizer=None))
    writer.flush()
    assert len(writer.closed_chunks) >= 3

    agg = StreamingSummaryAggregator(goodput_config=goodput)
    for chunk in writer.closed_chunks:
        for rec in iter_chunk_records(tmp_path / chunk.relative_path, expected_sha256=chunk.sha256):
            agg.add(rec)
    actual = agg.build_summary(percentiles, stage_rate=10.0)

    _assert_approx_nested(actual["benchmark_time_seconds"], expected["benchmark_time_seconds"], rel=1e-6, path="bench_time")
    _assert_approx_nested(actual["load_summary"], expected["load_summary"], rel=1e-6, path="load_summary")
    act_succ = actual["successes"]
    act_fail = actual["failures"]
    assert isinstance(act_succ, dict)
    assert isinstance(act_fail, dict)
    assert act_succ["count"] == expected["successes"]["count"]
    assert act_fail["count"] == expected["failures"]["count"]
    _assert_approx_nested(actual["retries"], expected["retries"], rel=1e-6, path="retries")
    _assert_approx_nested(actual["cancelled"], expected["cancelled"], rel=1e-6, path="cancelled")

    exp_lat = expected["successes"]["latency"]
    act_lat = act_succ["latency"]
    assert isinstance(act_lat, dict)
    for field_name in ("request_latency", "time_to_first_token", "time_per_output_token", "normalized_time_per_output_token"):
        _assert_approx_nested(act_lat[field_name], exp_lat[field_name], rel=1e-5, path=f"latency.{field_name}")
    _assert_approx_nested(act_lat["inter_token_latency"], exp_lat["inter_token_latency"], rel=1e-5, path="latency.itl")
    _assert_approx_nested(act_succ["throughput"], expected["successes"]["throughput"], rel=1e-6, path="throughput")
    _assert_approx_nested(act_succ["goodput_metrics"], expected["successes"]["goodput_metrics"], rel=1e-6, path="goodput")


# Corrupts one byte of a closed gzip chunk file and confirms iter_chunk_records raises ValueError on digest check.
def test_gzip_chunk_digest_verification_rejects_corruption(tmp_path: Path) -> None:
    writer = GzipChunkWriter("run-corrupt", stage_id=0, worker_rank=0, max_records=1, output_dir=tmp_path)
    rec = compact_from_lifecycle_metric(_sample_lifecycle_metrics()[0])
    closed = writer.append(rec)
    assert closed is not None
    chunk_path = tmp_path / closed.relative_path
    corrupted = bytearray(chunk_path.read_bytes())
    corrupted[-1] ^= 0xFF
    chunk_path.write_bytes(bytes(corrupted))

    with pytest.raises(ValueError, match="Chunk digest mismatch"):
        list(iter_chunk_records(chunk_path, expected_sha256=closed.sha256))


# Streams 100,000 compact request records from closed gzip chunks through StreamingSummaryAggregator.
# Asserts exact count, summary correctness, and peak Python heap allocation under 32 MiB (coordinator memory cap).
def test_coordinator_memory_cap_streaming_100k_requests(tmp_path: Path) -> None:
    total_records = 100_000
    chunk_size = 25_000
    writer = GzipChunkWriter("run-scale", stage_id=0, worker_rank=0, max_records=chunk_size, output_dir=tmp_path)
    base_t = 1_700_000_000.0
    for i in range(total_records):
        rec = CompactRequestRecord(
            stage_id=0,
            start_time=base_t + i * 0.001,
            end_time=base_t + i * 0.001 + 0.05,
            scheduled_time=base_t + i * 0.001,
            request_size_bytes=128,
            input_tokens=32,
            output_len=16,
            reported_output_tokens=16,
            effective_output_tokens=16,
            server_prompt_tokens=32,
            server_output_tokens=16,
            client_fallback_prompt=False,
            client_fallback_output=False,
            streamed=True,
            token_ids_returned=False,
            has_tool_calls=False,
            token_count_mismatch=False,
            tool_token_count_mismatch=False,
            request_latency=0.05,
            ttft=0.01,
            ttfo=0.01,
            tpot=0.0025,
            ntpot=0.05 / 16.0,
            itl=0.0025,
            inter_token_latencies=(0.0025,),
            first_content_token_time=base_t + i * 0.001 + 0.01,
            error_type=None,
            error_msg=None,
            cancelled=False,
            retries_attempted=0,
            retries_recovered=False,
            retry_wasted_sec=None,
            session_id=None,
            request_session_id=None,
            graph_event_id=None,
            lora_adapter=None,
            cached_prompt_tokens=None,
            cacheable_prompt_tokens=None,
            ttft_slo_sec=None,
            tpot_slo_sec=None,
            request_latency_slo_sec=None,
        )
        writer.append(rec)
    writer.flush()
    assert len(writer.closed_chunks) == 4

    tracemalloc.start()
    try:
        agg = StreamingSummaryAggregator()
        for chunk in writer.closed_chunks:
            for rec in iter_chunk_records(tmp_path / chunk.relative_path, expected_sha256=chunk.sha256):
                agg.add(rec)
        summary = agg.build_summary([50.0, 99.0], stage_rate=1000.0)
        _current, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert agg.total_count == total_records
    assert agg.success_count == total_records
    assert isinstance(summary["load_summary"], dict)
    assert summary["load_summary"]["count"] == total_records
    # 100k requests must aggregate in well under 32 MiB of traced Python heap (vs ~600+ MiB for Pydantic objects).
    assert peak_bytes < 32 * 1024 * 1024, f"Coordinator streaming aggregation used {peak_bytes / (1024 * 1024):.1f} MiB"
