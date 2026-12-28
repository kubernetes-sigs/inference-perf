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
"""Tests for the BR0.2 partial-report validator."""

from __future__ import annotations

from typing import List

import pytest

from inference_perf.payloads import Audio, Audios, Image, Images, Video, Videos

from inference_perf.reportgen.br.v0_2.validation import BrPartialValidator
from inference_perf.reportgen.validation import Finding, ValidationReport, run_validators
from inference_perf.utils import ReportFile

from .helpers import make_report_set, make_stage_metrics, tampered

PARTIAL_0_FILE = "inference-perf.partial.stage_0.yaml"


def _validate(reports: List[ReportFile]) -> ValidationReport:
    return run_validators([BrPartialValidator()], reports)


def _errors_for_check(result: ValidationReport, check: str) -> List[Finding]:
    return [f for f in result.all_errors() if f.check == check]


def test_real_partials_are_clean_and_covered() -> None:
    result = _validate(make_report_set())

    assert not result.all_errors(), [f.message for f in result.all_errors()]
    assert not result.all_warnings(), [f.message for f in result.all_warnings()]
    assert result.reports[PARTIAL_0_FILE].is_clean()
    assert result.reports["inference-perf.partial.stage_1.yaml"].is_clean()


def test_no_partials_is_skipped_silently() -> None:
    result = _validate(make_report_set(with_br_partials=False))

    assert not result.reports
    assert not result.all_errors() and not result.all_warnings()


# Dropping producer from an otherwise valid partial is the upstream
# producer-missing rule. Expects one br_partial.rules error naming that rule.
def test_missing_producer_is_a_rules_error() -> None:
    reports, contents = tampered(make_report_set(), PARTIAL_0_FILE)
    del contents["producer"]

    errors = _errors_for_check(_validate(reports), "br_partial.rules")
    assert len(errors) == 1
    assert "producer-missing" in errors[0].message
    assert errors[0].report == PARTIAL_0_FILE


def test_schema_invalid_partial_is_an_error() -> None:
    reports, contents = tampered(make_report_set(), PARTIAL_0_FILE)
    contents["run"] = "not-a-run-block"

    result = _validate(reports)
    assert _errors_for_check(result, "br_partial.schema")


def test_wrong_version_is_an_error() -> None:
    reports, contents = tampered(make_report_set(), PARTIAL_0_FILE)
    contents["version"] = "0.0.9"

    result = _validate(reports)
    assert _errors_for_check(result, "br_partial.version")


def test_null_value_violates_the_merge_contract() -> None:
    reports, contents = tampered(make_report_set(), PARTIAL_0_FILE)
    contents["results"]["request_performance"]["aggregate"]["requests"]["failures"] = None

    result = _validate(reports)
    errors = _errors_for_check(result, "br_partial.nulls")
    assert errors and "failures" in errors[0].message


def test_disagreement_with_stage_lifecycle_is_an_error() -> None:
    reports, contents = tampered(make_report_set(), PARTIAL_0_FILE)
    aggregate = contents["results"]["request_performance"]["aggregate"]
    aggregate["latency"]["request_latency"]["mean"] *= 1.5

    result = _validate(reports)
    errors = _errors_for_check(result, "br_partial.lifecycle_agreement")
    assert errors and "request_latency" in errors[0].message
    assert errors[0].report == PARTIAL_0_FILE


def test_count_disagreement_with_stage_lifecycle_is_an_error() -> None:
    reports, contents = tampered(make_report_set(), PARTIAL_0_FILE)
    contents["results"]["request_performance"]["aggregate"]["requests"]["total"] += 1

    result = _validate(reports)
    assert _errors_for_check(result, "br_partial.lifecycle_agreement")


# Stage 0's lifecycle report says 2 requests were cancelled, its partial says 1 was
# incomplete. Expects a br_partial.lifecycle_agreement error naming requests.incomplete.
def test_incomplete_disagreeing_with_native_cancelled_is_an_error() -> None:
    reports, stage = tampered(make_report_set(), "stage_0_lifecycle_metrics.json")
    stage["cancelled"] = {"count": 2}
    reports, partial = tampered(reports, PARTIAL_0_FILE)
    partial["results"]["request_performance"]["aggregate"]["requests"]["incomplete"] = 1

    errors = _errors_for_check(_validate(reports), "br_partial.lifecycle_agreement")
    assert errors and "requests.incomplete" in errors[0].message


# Stage 0's partial claims a 99s run while its own run.time.start and
# run.time.end sit 2.05s apart. Expected: one br_partial.run_time error.
def test_run_time_duration_contradicting_start_and_end_is_an_error() -> None:
    reports, contents = tampered(make_report_set(), PARTIAL_0_FILE)
    contents["run"]["time"]["duration"] = "PT99.000S"

    result = _validate(reports)
    assert _errors_for_check(result, "br_partial.run_time")


# Stage 0 untouched: its offered-load window is 2.05s (load opens 0.25s before
# the first request and closes 0.4s before the last one drains) while the
# stage lifecycle report's request window is 2.2s. Expected: no run_time
# finding, because the two are different measurements and only agree by
# accident.
def test_load_window_shorter_than_the_request_window_is_clean() -> None:
    reports = make_report_set()
    partial = next(r for r in reports if r.get_filename() == PARTIAL_0_FILE).get_contents()
    stage = next(r for r in reports if r.get_filename() == "stage_0_lifecycle_metrics.json").get_contents()
    assert partial["run"]["time"]["duration"] == "PT2.050S"
    assert stage["benchmark_time_seconds"] == 2.2

    result = _validate(reports)
    assert not _errors_for_check(result, "br_partial.run_time")


def test_agreement_is_skipped_without_the_stage_lifecycle_report() -> None:
    reports, contents = tampered(make_report_set(), PARTIAL_0_FILE)
    contents["results"]["request_performance"]["aggregate"]["requests"]["total"] += 1
    reports = [r for r in reports if r.get_filename() != "stage_0_lifecycle_metrics.json"]

    result = _validate(reports)
    assert not _errors_for_check(result, "br_partial.lifecycle_agreement")


@pytest.fixture
def media_reports() -> List[ReportFile]:
    stages = make_stage_metrics()
    media = stages[0][0].info.request_metrics
    media.image = Images(count=1, instances=[Image(pixels=100, bytes=10, aspect_ratio=1)])
    media.video = Videos(count=1, instances=[Video(pixels=200, bytes=20, aspect_ratio=2, frames=4)])
    media.audio = Audios(count=1, instances=[Audio(bytes=30, seconds=2)])
    stages[1][0].request_data = "a different request size"
    return make_report_set(stages)


@pytest.mark.parametrize(
    "path",
    [
        ("requests", "request_size", "mean"),
        *[("throughput", f"{modality}_rate", "mean") for modality in ("image", "video", "audio")],
        *[
            ("requests", "multimodal", modality, field, "mean")
            for modality, fields in (
                ("image", ("count", "filesize", "pixels", "aspect_ratio")),
                ("video", ("count", "filesize", "aspect_ratio", "frames")),
                ("audio", ("count", "filesize", "duration")),
            )
            for field in fields
        ],
    ],
)
def test_new_measurement_disagreement_is_detected(media_reports: List[ReportFile], path: tuple[str, ...]) -> None:
    reports, contents = tampered(media_reports, PARTIAL_0_FILE)
    value = contents["results"]["request_performance"]["aggregate"]
    for key in path[:-1]:
        value = value[key]
    value[path[-1]] *= 1.5
    errors = _errors_for_check(_validate(reports), "br_partial.lifecycle_agreement")
    assert len(errors) == 1
    assert ".".join(path) in errors[0].message
    assert errors[0].report == PARTIAL_0_FILE


def test_media_agreement_uses_each_stage_and_skips_absent_modalities(
    media_reports: List[ReportFile],
) -> None:
    # Stage 1 is text-only, while stage 0 has media and a different request size.
    # BR video pixels sum frames; native video pixels intentionally remain per-frame.
    result = _validate(media_reports)
    assert not result.all_errors(), [f.message for f in result.all_errors()]
    assert not result.all_warnings()
