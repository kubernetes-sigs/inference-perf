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
"""The BR0.2 partials a run writes pass llmd-benchmark-report's own checks.

docs/versioning.md keeps report field names and types for downstream parsers in 1.x. The parser here is the
llmd-benchmark-report package itself: each inference-perf.partial.stage_<n>.yaml of a finished run must load
through load_benchmark_report() and pass BenchmarkReportV02.validate(), and keep the fields docs/br_v0_2.md says
inference-perf fills. validate() runs as for a partial (complete=False): scenario.stack is the composer's to add.
"""

import subprocess
from pathlib import Path
from typing import List, Tuple

import yaml
from llmd_benchmark_report import BenchmarkReportV02, load_benchmark_report

FinishedRun = Tuple[subprocess.CompletedProcess[str], Path]

# validate() rules the partials do not meet yet. llmd-benchmark-report 0.2.2 added a top-level producer
# block (tool name and version) and checks it; inference-perf does not write one. Once it does, the rule stops
# firing and test_partial_passes_validate fails until the entry is removed.
NOT_YET_MET = frozenset({"producer-missing"})


# Loads every BR0.2 partial of the finished run through llmd-benchmark-report, e.g. inference-perf.partial.stage_0.yaml.
def _partials(finished_run: FinishedRun) -> List[BenchmarkReportV02]:
    result, report_dir = finished_run
    assert result.returncode == 0, result.stderr[-2000:]
    paths = sorted(report_dir.glob("inference-perf.partial.stage_*.yaml"))
    assert paths, f"no BR0.2 partial in {report_dir}"
    reports = []
    for path in paths:
        report = load_benchmark_report(yaml.safe_load(path.read_text()))
        assert isinstance(report, BenchmarkReportV02), path.name
        reports.append(report)
    return reports


# The one-stage mock run writes one partial. It declares a version of the 0.2 schema line (0.2.1 today) and
# loads as a 0.2 report.
def test_partial_loads_as_br_0_2(finished_run: FinishedRun) -> None:
    reports = _partials(finished_run)
    assert len(reports) == 1
    assert reports[0].version.split(".")[:2] == ["0", "2"]


# validate() finds exactly the NOT_YET_MET rules in the partial: run times in order, counts within their totals,
# no negative latency or throughput.
def test_partial_passes_validate(finished_run: FinishedRun) -> None:
    for report in _partials(finished_run):
        assert {issue.rule for issue in report.validate()} == NOT_YET_MET


# The fields docs/br_v0_2.md lists as inference-perf's: run.uid, run.eid, run.time, scenario.load and
# results.request_performance.aggregate with requests, latency and throughput, each with a value the mock run sets.
def test_partial_keeps_documented_fields(finished_run: FinishedRun) -> None:
    for report in _partials(finished_run):
        assert report.run.uid and report.run.eid
        assert report.run.time is not None
        assert report.run.time.start is not None and report.run.time.end is not None and report.run.time.duration
        assert report.scenario is not None and report.scenario.load is not None
        standardized = report.scenario.load.standardized
        assert standardized.tool == "inference-perf"
        assert standardized.source is not None and standardized.stage == 0
        assert report.results.request_performance is not None
        aggregate = report.results.request_performance.aggregate
        assert aggregate is not None
        assert aggregate.requests is not None and aggregate.requests.total is not None and aggregate.requests.total > 0
        assert aggregate.latency is not None and aggregate.latency.request_latency is not None
        assert aggregate.latency.request_latency.mean is not None and aggregate.latency.request_latency.mean > 0
        assert aggregate.throughput is not None and aggregate.throughput.request_rate is not None
        assert aggregate.throughput.request_rate.mean is not None and aggregate.throughput.request_rate.mean > 0
