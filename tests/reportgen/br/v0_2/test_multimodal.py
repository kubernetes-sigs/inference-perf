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
from __future__ import annotations

from typing import Any, cast

import pytest
import yaml

from inference_perf.apis import ErrorResponseInfo, InferenceInfo, RequestLifecycleMetric
from inference_perf.apis import UnaryResponseMetrics
from inference_perf.payloads import Audio, Audios, Image, Images, RequestMetrics, Text
from inference_perf.payloads import Video, Videos
from inference_perf.reportgen.base import summarize_requests
from inference_perf.reportgen.br.v0_2 import build_partial_report
from inference_perf.reportgen.br.v0_2.schema import BenchmarkReportV021


@pytest.fixture
def mixed_requests() -> list[RequestLifecycleMetric]:
    media = RequestMetrics(
        text=Text(input_tokens=4),
        image=Images(
            count=2,
            instances=[
                Image(pixels=100, bytes=10, aspect_ratio=1),
                Image(pixels=300, bytes=30, aspect_ratio=2),
            ],
        ),
        video=Videos(
            count=2,
            instances=[
                Video(pixels=200, bytes=20, aspect_ratio=1, frames=2),
                Video(pixels=600, bytes=60, aspect_ratio=2, frames=6),
            ],
        ),
        audio=Audios(
            count=2,
            instances=[
                Audio(bytes=100, seconds=1),
                Audio(bytes=300, seconds=3),
            ],
        ),
    )
    first = RequestLifecycleMetric(
        stage_id=0,
        scheduled_time=10,
        start_time=10,
        end_time=12,
        request_data='{"prompt":"é"}',
        response_data="ok",
        info=InferenceInfo(
            request_metrics=media,
            response_metrics=UnaryResponseMetrics(output_tokens=2),
        ),
        error=None,
    )
    text = first.model_copy(deep=True)
    text.start_time = 11
    text.end_time = 14
    text.request_data = "{}"
    text.info.request_metrics = RequestMetrics(text=Text(input_tokens=2))
    failed = first.model_copy(deep=True)
    failed.end_time = 40
    failed.request_data = "excluded" * 100
    failed.error = ErrorResponseInfo(error_type="timeout", error_msg="timed out")
    return [first, text, failed]


def _aggregate(metrics: list[RequestLifecycleMetric]) -> dict[str, Any]:
    report = build_partial_report(metrics, None, run_uid="test")
    # Validate the serialized form consumed by downstream report composers.
    decoded = yaml.safe_load(yaml.safe_dump(report))
    BenchmarkReportV021.model_validate(decoded)
    return cast(dict[str, Any], decoded["results"]["request_performance"]["aggregate"])


def test_request_size_uses_successful_utf8_payloads(
    mixed_requests: list[RequestLifecycleMetric],
) -> None:
    sizes = [len(m.request_data.encode("utf-8")) for m in mixed_requests[:2]]
    stats = _aggregate(mixed_requests)["requests"]["request_size"]
    assert stats["units"] == "bytes"
    assert stats["mean"] == sum(sizes) / 2
    assert stats["min"] == min(sizes)
    assert stats["max"] == max(sizes)
    assert stats["p50"] == sum(sizes) / 2


@pytest.mark.parametrize(
    "modality,field,native_field,unit,expected",
    [
        ("image", "count", "count", "count", 1),
        ("image", "filesize", "bytes", "bytes", 20),
        ("image", "pixels", "pixels", "pixels", 200),
        ("image", "aspect_ratio", "aspect_ratio", "ratio", 1.5),
        ("video", "count", "count", "count", 1),
        ("video", "filesize", "bytes", "bytes", 40),
        ("video", "aspect_ratio", "aspect_ratio", "ratio", 1.5),
        ("video", "frames", "frames", "count", 4),
        ("audio", "count", "count", "count", 1),
        ("audio", "filesize", "bytes", "bytes", 200),
        ("audio", "duration", "seconds", "s", 2),
    ],
)
def test_media_statistics_match_native_report(
    mixed_requests: list[RequestLifecycleMetric],
    modality: str,
    field: str,
    native_field: str,
    unit: str,
    expected: float,
) -> None:
    stats = _aggregate(mixed_requests)["requests"]["multimodal"][modality][field]
    native = summarize_requests(mixed_requests, [50]).successes
    assert stats["units"] == unit
    assert stats["mean"] == expected
    assert stats["mean"] == native[modality][native_field]["mean"]


@pytest.mark.parametrize(
    "modality,unit",
    [
        ("image", "images/s"),
        ("video", "videos/s"),
        ("audio", "audios/s"),
    ],
)
def test_media_rates_exclude_failures_but_use_full_window(
    mixed_requests: list[RequestLifecycleMetric],
    modality: str,
    unit: str,
) -> None:
    stats = _aggregate(mixed_requests)["throughput"][modality + "_rate"]
    assert stats == {"units": unit, "mean": pytest.approx(2 / 30)}
    native = summarize_requests(mixed_requests, [50]).successes
    assert stats["mean"] == native["throughput"][modality + "s_per_sec"]


def test_text_only_omits_media_fields(mixed_requests: list[RequestLifecycleMetric]) -> None:
    aggregate = _aggregate([mixed_requests[1]])
    assert "multimodal" not in aggregate["requests"]
    assert "request_size" in aggregate["requests"]
    for modality in ("image", "video", "audio"):
        assert modality + "_rate" not in aggregate["throughput"]


def test_all_failed_omits_new_measurements(mixed_requests: list[RequestLifecycleMetric]) -> None:
    aggregate = _aggregate([mixed_requests[2]])
    assert "request_size" not in aggregate["requests"]
    assert "multimodal" not in aggregate["requests"]
    assert "throughput" not in aggregate


def test_zero_window_omits_rates(mixed_requests: list[RequestLifecycleMetric]) -> None:
    metric = mixed_requests[0]
    metric.end_time = metric.start_time
    aggregate = _aggregate([metric])
    assert "multimodal" in aggregate["requests"]
    assert "throughput" not in aggregate


def test_recorded_zero_count_is_preserved(mixed_requests: list[RequestLifecycleMetric]) -> None:
    metric = mixed_requests[1]
    metric.info.request_metrics.image = Images()
    aggregate = _aggregate([metric])
    image = aggregate["requests"]["multimodal"]["image"]
    assert image["count"]["mean"] == 0
    assert "filesize" not in image
    assert "video" not in aggregate["requests"]["multimodal"]
    assert aggregate["throughput"]["image_rate"]["mean"] == 0


def test_instance_statistics_are_not_averages_of_requests(
    mixed_requests: list[RequestLifecycleMetric],
) -> None:
    second = mixed_requests[1]
    second.info.request_metrics.image = Images(
        count=1,
        instances=[Image(pixels=800, bytes=80, aspect_ratio=3)],
    )
    image = _aggregate(mixed_requests)["requests"]["multimodal"]["image"]
    assert image["count"]["mean"] == 1.5
    assert image["pixels"]["mean"] == 400
    assert image["filesize"]["mean"] == 40
    assert image["filesize"]["p50"] == 30
    assert image["aspect_ratio"]["mean"] == 2


def test_video_pixels_sum_frames_per_instance(mixed_requests: list[RequestLifecycleMetric]) -> None:
    stats = _aggregate(mixed_requests)["requests"]["multimodal"]["video"]["pixels"]
    # Different frame counts catch multiplying the two means instead of each instance.
    assert stats["units"] == "pixels"
    assert stats["mean"] == pytest.approx(2000)
    assert stats["min"] == 400
    assert stats["max"] == 3600
    assert stats["p50"] == pytest.approx(2000)


# The text request gains an image sent by URL (nothing measured) and a 500-pixel,
# 50-byte video whose frame count was never seen. Expects image filesize over the
# measured 10 and 30 only (mean 20), video pixels still 400..3600 with the frameless
# video left out, and video filesize including its 50 bytes: (20 + 60 + 50) / 3.
def test_unmeasured_media_stays_out_of_br_statistics(mixed_requests: list[RequestLifecycleMetric]) -> None:
    text = mixed_requests[1]
    text.info.request_metrics.image = Images(count=1, instances=[Image()])
    text.info.request_metrics.video = Videos(count=1, instances=[Video(pixels=500, bytes=50, aspect_ratio=1)])

    multimodal = _aggregate(mixed_requests)["requests"]["multimodal"]

    assert multimodal["image"]["count"]["mean"] == 1.5
    assert multimodal["image"]["filesize"]["mean"] == 20
    assert multimodal["video"]["pixels"]["min"] == 400
    assert multimodal["video"]["pixels"]["max"] == 3600
    assert multimodal["video"]["filesize"]["mean"] == pytest.approx(130 / 3)


# The text request gains a 10-frame video whose resolution was never seen. Expects
# video pixels still 400..3600 with that video left out, and its frame count kept:
# frames over 2, 6 and 10 (mean 6).
def test_video_without_resolution_stays_out_of_br_pixels(mixed_requests: list[RequestLifecycleMetric]) -> None:
    text = mixed_requests[1]
    text.info.request_metrics.video = Videos(count=1, instances=[Video(frames=10)])

    video = _aggregate(mixed_requests)["requests"]["multimodal"]["video"]

    assert video["pixels"]["min"] == 400
    assert video["pixels"]["max"] == 3600
    assert video["pixels"]["mean"] == pytest.approx(2000)
    assert video["frames"]["max"] == 10
    assert video["frames"]["mean"] == pytest.approx(6)


# Response media statistics mirror request media in output_multimodal and
# throughput.output_*_rate, and match the native summarize_requests report.
def test_response_media_statistics_and_rates_match_native_report(mixed_requests: list[RequestLifecycleMetric]) -> None:
    mixed_requests[0].response_data = '{"media":"é"}'
    mixed_requests[1].response_data = "{}"
    mixed_requests[0].info.response_metrics = UnaryResponseMetrics(
        output_tokens=2,
        image=Images(
            count=2,
            instances=[
                Image(pixels=100, bytes=10, aspect_ratio=1),
                Image(pixels=300, bytes=30, aspect_ratio=2),
            ],
        ),
        video=Videos(
            count=1,
            instances=[
                Video(pixels=200, bytes=20, aspect_ratio=1.5, frames=4, seconds=2.5),
            ],
        ),
        audio=Audios(
            count=2,
            instances=[
                Audio(bytes=100, seconds=1.0),
                Audio(bytes=300, seconds=3.0),
            ],
        ),
    )

    aggregate = _aggregate(mixed_requests)
    native = summarize_requests(mixed_requests, [50]).successes

    sizes = [len((m.response_data or "").encode("utf-8")) for m in mixed_requests[:2]]
    rs = aggregate["requests"]["response_size"]
    assert rs["units"] == "bytes"
    assert rs["mean"] == sum(sizes) / 2
    assert rs["min"] == min(sizes)
    assert rs["max"] == max(sizes)

    out_mm = aggregate["requests"]["output_multimodal"]
    assert out_mm["image"]["count"]["units"] == "count"
    assert out_mm["image"]["count"]["mean"] == 1.0
    assert out_mm["image"]["count"]["mean"] == native["output_image"]["count"]["mean"]
    assert out_mm["image"]["filesize"]["mean"] == 20
    assert out_mm["image"]["pixels"]["mean"] == 200
    assert out_mm["image"]["aspect_ratio"]["mean"] == 1.5

    assert out_mm["video"]["count"]["mean"] == 0.5
    assert out_mm["video"]["filesize"]["mean"] == 20
    assert out_mm["video"]["pixels"]["mean"] == 800
    assert out_mm["video"]["frames"]["mean"] == 4
    assert out_mm["video"]["duration"]["units"] == "s"
    assert out_mm["video"]["duration"]["mean"] == 2.5
    assert out_mm["video"]["duration"]["mean"] == native["output_video"]["seconds"]["mean"]

    assert out_mm["audio"]["count"]["mean"] == 1
    assert out_mm["audio"]["filesize"]["mean"] == 200
    assert out_mm["audio"]["duration"]["mean"] == 2.0

    tp = aggregate["throughput"]
    assert tp["output_image_rate"] == {"units": "images/s", "mean": pytest.approx(2 / 30)}
    assert tp["output_video_rate"] == {"units": "videos/s", "mean": pytest.approx(1 / 30)}
    assert tp["output_audio_rate"] == {"units": "audios/s", "mean": pytest.approx(2 / 30)}
    assert tp["output_image_rate"]["mean"] == native["throughput"]["output_images_per_sec"]
    assert tp["output_video_rate"]["mean"] == native["throughput"]["output_videos_per_sec"]
    assert tp["output_audio_rate"]["mean"] == native["throughput"]["output_audios_per_sec"]


def test_response_media_omitted_for_text_only_and_none_response_data(
    mixed_requests: list[RequestLifecycleMetric],
) -> None:
    text = mixed_requests[1]
    text.response_data = None
    aggregate = _aggregate([text])
    assert "response_size" not in aggregate["requests"]
    assert "output_multimodal" not in aggregate["requests"]
    for modality in ("image", "video", "audio"):
        assert f"output_{modality}_rate" not in aggregate["throughput"]


def test_response_media_url_only_keeps_count_and_omits_unmeasured_stats(
    mixed_requests: list[RequestLifecycleMetric],
) -> None:
    text = mixed_requests[1]
    text.info.response_metrics = UnaryResponseMetrics(
        output_tokens=0,
        image=Images(count=1, instances=[Image()]),
    )
    aggregate = _aggregate([text])
    image = aggregate["requests"]["output_multimodal"]["image"]
    assert image["count"]["mean"] == 1
    assert "filesize" not in image
    assert "pixels" not in image
    assert "aspect_ratio" not in image


# The second request's stored body is 2 bytes but it recorded 1000 bytes received, the way a
# successful embeddings response is stored without its vectors. The first body is 3 bytes.
# Expects a mean response size of (3 + 1000) / 2 in the BR aggregate and in the native report.
def test_response_size_is_the_recorded_size_of_a_stripped_body(mixed_requests: list[RequestLifecycleMetric]) -> None:
    mixed_requests[0].response_data = "aé"
    mixed_requests[1].response_data = "{}"
    mixed_requests[1].response_size_bytes = 1000

    size = _aggregate(mixed_requests)["requests"]["response_size"]
    assert size["mean"] == 501.5
    assert size["mean"] == summarize_requests(mixed_requests, [50]).successes["response_size_bytes"]["mean"]
