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
"""Tests for the cross-report (global) consistency validator."""

from __future__ import annotations

from typing import Dict, List

import pytest

from inference_perf.reportgen.cross_report.validation import CrossReportValidator
from inference_perf.reportgen.validation import ValidationReport, run_validators
from inference_perf.utils import ReportFile

from .helpers import make_report_set, tampered

PER_REQUEST_FILE = "per_request_lifecycle_metrics.json"
STAGE_0_FILE = "stage_0_lifecycle_metrics.json"


def _validate(reports: List[ReportFile]) -> ValidationReport:
    return run_validators([CrossReportValidator()], reports)


def test_consistent_report_set_is_clean() -> None:
    result = _validate(make_report_set())

    assert not result.all_errors(), [f.message for f in result.all_errors()]
    assert not result.all_warnings(), [f.message for f in result.all_warnings()]


def test_stage_counts_not_summing_to_run_summary_is_a_global_error() -> None:
    reports, contents = tampered(make_report_set(), STAGE_0_FILE)
    contents["load_summary"]["count"] += 1
    contents["successes"]["count"] += 1

    result = _validate(reports)
    checks = {f.check for f in result.global_findings.errors}
    assert "cross_report.stage_totals" in checks


def test_per_request_record_count_mismatch_is_a_global_error() -> None:
    reports, records = tampered(make_report_set(), PER_REQUEST_FILE)
    records.pop()

    result = _validate(reports)
    checks = {f.check for f in result.global_findings.errors}
    assert "cross_report.per_request_count" in checks


def test_gap_in_stage_numbering_is_a_warning() -> None:
    reports = [
        ReportFile(name="stage_2_lifecycle_metrics", contents=r.get_contents())
        if r.get_filename() == "stage_1_lifecycle_metrics.json"
        else r
        for r in make_report_set(with_br_partials=False)
    ]

    result = _validate(reports)
    assert any(f.check == "cross_report.stage_indices" for f in result.global_findings.warnings)


def test_more_stage_reports_than_configured_stages_is_a_global_error() -> None:
    reports = make_report_set()
    reports = [
        ReportFile(name="config", file_type="yaml", contents={"load": {"stages": [{"rate": 1}]}})
        if r.get_filename() == "config.yaml"
        else r
        for r in reports
    ]

    result = _validate(reports)
    assert any(f.check == "cross_report.configured_stages" for f in result.global_findings.errors)


# The two-stage report set, with config.yaml's load section replaced by `load`.
def _with_load(load: Dict[str, object]) -> List[ReportFile]:
    return [
        ReportFile(name="config", file_type="yaml", contents={"load": load}) if r.get_filename() == "config.yaml" else r
        for r in make_report_set()
    ]


# A sweep run with 2 workers: config.yaml has load.stages [] and load.sweep.num_stages 2, and both stages
# have reports. The sweep declares those two stages: no error and no warning at all.
def test_sweep_stages_match_num_stages() -> None:
    sweep = {"type": "linear", "num_stages": 2, "stage_duration": 2}

    result = _validate(_with_load({"type": "constant", "stages": [], "sweep": sweep, "num_workers": 2}))

    assert not result.all_errors(), [f.message for f in result.all_errors()]
    assert not result.all_warnings(), [f.message for f in result.all_warnings()]


# The same sweep with num_stages 1: the report for stage 1 is undeclared, a configured_stages error.
def test_sweep_with_fewer_num_stages_than_reports_is_an_error() -> None:
    sweep = {"type": "linear", "num_stages": 1, "stage_duration": 2}

    result = _validate(_with_load({"type": "constant", "stages": [], "sweep": sweep, "num_workers": 2}))

    assert [f.message for f in result.global_findings.errors if f.check == "cross_report.configured_stages"] == [
        "per-stage report(s) for stage(s) [1] but the config declares only 1 stage(s)"
    ]


# The same sweep with num_stages 3: stage 2 has no report, a configured_stages warning.
def test_sweep_with_more_num_stages_than_reports_is_a_warning() -> None:
    sweep = {"type": "linear", "num_stages": 3, "stage_duration": 2}

    result = _validate(_with_load({"type": "constant", "stages": [], "sweep": sweep, "num_workers": 2}))

    assert [f.message for f in result.global_findings.warnings if f.check == "cross_report.configured_stages"] == [
        "config declares 3 stage(s) but stage(s) [2] emitted no lifecycle report"
    ]


# A sweep block without num_stages: there is no count to compare, so no error and no warning at all.
def test_sweep_without_num_stages_is_not_checked() -> None:
    sweep = {"type": "linear", "stage_duration": 2}

    result = _validate(_with_load({"type": "constant", "stages": [], "sweep": sweep, "num_workers": 2}))

    assert not result.all_errors(), [f.message for f in result.all_errors()]
    assert not result.all_warnings(), [f.message for f in result.all_warnings()]


# A sweep block with load.num_workers 0, where the run does not sweep and runs load.stages: the empty
# load.stages declares no stage, so the two stage reports are undeclared.
def test_sweep_with_no_workers_is_checked_against_stages() -> None:
    sweep = {"type": "linear", "num_stages": 2, "stage_duration": 2}

    result = _validate(_with_load({"type": "constant", "stages": [], "sweep": sweep, "num_workers": 0}))

    assert [f.message for f in result.global_findings.errors if f.check == "cross_report.configured_stages"] == [
        "per-stage report(s) for stage(s) [0, 1] but the config declares only 0 stage(s)"
    ]


# The same empty load.stages without a sweep block still reports the two stage reports as undeclared.
def test_stage_reports_without_sweep_or_stages_are_undeclared() -> None:
    result = _validate(_with_load({"type": "constant", "stages": [], "sweep": None}))

    assert any(f.check == "cross_report.configured_stages" for f in result.global_findings.errors)


# The config has stage 0 (warmup), 1 and 2, and only stage 1 has a report. The missing stage 2 is a warning, the missing
# stage 0 is not.
def test_a_warmup_stage_needs_no_stage_report() -> None:
    stages = [{"rate": 1.0, "warmup": True}, {"rate": 1.0, "warmup": False}, {"rate": 1.0, "warmup": False}]
    reports = [r for r in _with_load({"type": "constant", "stages": stages}) if r.get_filename() != STAGE_0_FILE]

    warnings = {f.check: f.message for f in _validate(reports).global_findings.warnings}
    assert "cross_report.stage_indices" not in warnings
    assert "stage(s) [2] emitted no lifecycle report" in warnings["cross_report.configured_stages"]


# Stage 0 is a warmup stage and has a stage report all the same: an error that names it.
def test_a_stage_report_for_a_warmup_stage_is_an_error() -> None:
    result = _validate(_with_load({"type": "constant", "stages": [{"rate": 1.0, "warmup": True}, {"rate": 1.0}]}))

    assert [f.message for f in result.global_findings.errors if f.check == "cross_report.configured_stages"] == [
        "per-stage report(s) for warmup stage(s) [0], whose requests the reports leave out"
    ]


# Stage 0 has no report and config.yaml does not mark it warmup: true. The config is missing or not a mapping, load.stages is
# not a list, the stage is not a mapping, or its warmup is a truthy value other than true. Expects the usual warning about
# the gap at stage 0, and no crashed check.
@pytest.mark.parametrize(
    "config",
    [
        pytest.param(None, id="no-config"),
        pytest.param(["load"], id="config-not-a-mapping"),
        pytest.param({"load": {"stages": None}}, id="stages-not-a-list"),
        pytest.param({"load": {"stages": [None, {"rate": 1.0}]}}, id="stage-not-a-mapping"),
        pytest.param({"load": {"stages": [{"rate": 1.0, "warmup": "false"}, {"rate": 1.0}]}}, id="warmup-a-string"),
        pytest.param({"load": {"stages": [{"rate": 1.0, "warmup": 1}, {"rate": 1.0}]}}, id="warmup-a-number"),
    ],
)
def test_only_warmup_true_excuses_a_missing_stage_report(config: object) -> None:
    reports = [r for r in make_report_set() if r.get_filename() not in (STAGE_0_FILE, "config.yaml")]
    if config is not None:
        reports.append(ReportFile(name="config", file_type="yaml", contents=config))

    findings = _validate(reports).global_findings
    assert [f.message for f in findings.warnings if f.check == "cross_report.stage_indices"] == [
        "no per-stage lifecycle report for stage(s) [0] — those stages recorded no requests"
    ]
    assert not [f.message for f in findings.errors if f.check == "cross_report.internal"]


def test_fewer_stage_reports_than_configured_stages_is_a_warning() -> None:
    reports = [r for r in make_report_set(with_br_partials=False) if r.get_filename() != "stage_1_lifecycle_metrics.json"]

    result = _validate(reports)
    assert any(f.check == "cross_report.configured_stages" for f in result.global_findings.warnings)


def test_decreasing_stage_rate_is_a_warning() -> None:
    reports, contents = tampered(make_report_set(), STAGE_0_FILE)
    contents["load_summary"]["requested_rate"] = 2.0  # stage 1 keeps the helpers' rate of 1.0

    result = _validate(reports)
    assert any(f.check == "cross_report.stage_rates" for f in result.global_findings.warnings)


# The two-stage report set with requested_rate 8.0 then 4.0, and config.yaml's load section replaced by `load`.
def _decreasing_rates_with_load(load: Dict[str, object]) -> List[ReportFile]:
    reports, contents = tampered(make_report_set(), STAGE_0_FILE)
    contents["load_summary"]["requested_rate"] = 8.0
    reports, contents = tampered(reports, "stage_1_lifecycle_metrics.json")
    contents["load_summary"]["requested_rate"] = 4.0
    return [
        ReportFile(name="config", file_type="yaml", contents={"load": load}) if r.get_filename() == "config.yaml" else r
        for r in reports
    ]


# requested_rate 8.0 then 4.0 under a load type with no configured request rate: concurrent (the stages'
# num_requests 8 and 4), trace_session_replay (an optional session_rate), trace_replay and batch. No warning.
@pytest.mark.parametrize(
    "load",
    [
        {
            "type": "concurrent",
            "stages": [{"num_requests": 8, "concurrency_level": 1}, {"num_requests": 4, "concurrency_level": 4}],
        },
        {
            "type": "trace_session_replay",
            "stages": [{"concurrent_sessions": 2, "session_rate": 8}, {"concurrent_sessions": 2}],
        },
        {"type": "trace_replay", "stages": [{"rate": 8, "duration": 5}, {"rate": 4, "duration": 5}]},
        {"type": "batch", "stages": [{}, {}]},
    ],
    ids=["concurrent", "trace_session_replay", "trace_replay", "batch"],
)
def test_load_types_without_a_request_rate_skip_the_rate_ordering_check(load: Dict[str, object]) -> None:
    result = _validate(_decreasing_rates_with_load(load))

    assert not any(f.check == "cross_report.stage_rates" for f in result.global_findings.warnings)


# The same requested_rate 8.0 then 4.0 under constant and poisson is a ramp down: it warns.
@pytest.mark.parametrize("load_type", ["constant", "poisson"])
def test_rate_load_types_with_a_decreasing_rate_warn(load_type: str) -> None:
    load: Dict[str, object] = {"type": load_type, "stages": [{"rate": 8, "duration": 5}, {"rate": 4, "duration": 5}]}

    result = _validate(_decreasing_rates_with_load(load))

    assert any(f.check == "cross_report.stage_rates" for f in result.global_findings.warnings)


def test_equal_stage_rates_are_clean() -> None:
    # Monotonically increasing means non-decreasing: a sweep may repeat a
    # rate, and the helpers give every stage the same rate.
    result = _validate(make_report_set())
    assert not any(f.check == "cross_report.stage_rates" for f in result.global_findings.warnings)


def test_non_numeric_stage_rate_skips_the_rate_ordering_check() -> None:
    # Rates are floats today; a future rate type has no defined ordering, so
    # the check must skip instead of comparing across types.
    reports, contents = tampered(make_report_set(), STAGE_0_FILE)
    contents["load_summary"]["requested_rate"] = {"distribution": "poisson", "mean": 2.0}

    result = _validate(reports)
    assert not any(f.check == "cross_report.stage_rates" for f in result.global_findings.warnings)
