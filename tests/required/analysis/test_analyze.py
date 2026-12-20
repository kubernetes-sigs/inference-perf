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
import json
from typing import TextIO

import pytest
from pathlib import Path
from inference_perf.analysis.analyze import (
    analyze_reports,
    _generate_multi_plot,
    _extract_latency_metric,
    _extract_throughput_metric,
)
from inference_perf.reportgen.base import ResponsesSummary


@pytest.fixture
def mock_report_data() -> ResponsesSummary:
    return ResponsesSummary(
        benchmark_time_seconds=31.42,
        load_summary={
            "count": 60,
            "schedule_delay": {
                "mean": 0.00044983585054675737,
                "min": -0.0006079088198021054,
                "p0.1": -0.0005960080651566386,
                "p1": -0.0004889012733474374,
                "p5": -0.0002833204809576273,
                "p10": -0.0002156400354579091,
                "p25": 0.00015595677541568875,
                "median": 0.0005210512899793684,
                "p75": 0.0007308190106414258,
                "p90": 0.0009630696615204217,
                "p95": 0.0011399090639315544,
                "p99": 0.0015012771042529482,
                "p99.9": 0.0016855146751040626,
                "max": 0.0017059855163097382,
            },
            "send_duration": 58.51001774193719,
            "requested_rate": 1.0,
            "achieved_rate": 1.0254654214024423,
        },
        successes={
            "count": 60,
            "latency": {
                "request_latency": {
                    "mean": 0.48048226445680486,
                    "min": 0.47253478108905256,
                    "p0.1": 0.4726674221145222,
                    "p1": 0.47386119134374893,
                    "p5": 0.4752197924011853,
                    "p10": 0.475656164821703,
                    "p25": 0.4778720944887027,
                    "median": 0.4796094944467768,
                    "p75": 0.48374426225200295,
                    "p90": 0.48580294536659496,
                    "p95": 0.48651613232214,
                    "p99": 0.489441333723953,
                    "p99.9": 0.4899891945802374,
                    "max": 0.4900500680087134,
                },
                "normalized_time_per_output_token": {
                    "mean": 0.0076659232914650915,
                    "min": 0.007025085322846494,
                    "p0.1": 0.007034749209689163,
                    "p1": 0.007121724191273178,
                    "p5": 0.007270589464601609,
                    "p10": 0.00731774064945057,
                    "p25": 0.007364180857817141,
                    "median": 0.007457680346515889,
                    "p75": 0.007612397971411516,
                    "p90": 0.00841689943131713,
                    "p95": 0.008489072611285209,
                    "p99": 0.01064582721341003,
                    "p99.9": 0.013100320472625663,
                    "max": 0.013373041945871793,
                },
                "time_per_output_token": {
                    "mean": 0.0034734172405264745,
                    "min": 0.0034534218531578433,
                    "p0.1": 0.003453474750541974,
                    "p1": 0.0034539508269991466,
                    "p5": 0.003455240081665431,
                    "p10": 0.0034566809881709576,
                    "p25": 0.003459879160405664,
                    "median": 0.003468046240533825,
                    "p75": 0.0034801688969366314,
                    "p90": 0.0034946888832324873,
                    "p95": 0.003515250179709058,
                    "p99": 0.003521602816623455,
                    "p99.9": 0.0035254566003550423,
                    "max": 0.003525884798547441,
                },
                "time_to_first_token": {
                    "mean": 0.03112733216257766,
                    "min": 0.02462312299758196,
                    "p0.1": 0.024646742470911705,
                    "p1": 0.02485931773087941,
                    "p5": 0.026703713228926063,
                    "p10": 0.02763690750580281,
                    "p25": 0.028787746792659163,
                    "median": 0.031026913959067315,
                    "p75": 0.03280432426254265,
                    "p90": 0.03540639606071636,
                    "p95": 0.03623536097584292,
                    "p99": 0.039696927970508104,
                    "p99.9": 0.040956884782877775,
                    "max": 0.041096879984252155,
                },
                "inter_token_latency": {
                    "mean": 0.003473417240526474,
                    "min": 3.1779054552316666e-06,
                    "p0.1": 3.3066191244870424e-06,
                    "p1": 3.962450427934528e-06,
                    "p5": 9.558990132063628e-06,
                    "p10": 9.892042726278305e-06,
                    "p25": 1.0971998563036323e-05,
                    "median": 3.718049265444279e-05,
                    "p75": 0.007073927990859374,
                    "p90": 0.007126822473946959,
                    "p95": 0.007165764196543023,
                    "p99": 0.007376356361201032,
                    "p99.9": 0.008639025989570658,
                    "max": 0.009143111994490027,
                },
            },
            "throughput": {
                "input_tokens_per_sec": 207.6018611826434,
                "output_tokens_per_sec": 64.23350089997027,
                "total_tokens_per_sec": 271.83536208261364,
                "requests_per_sec": 1.0171575756131475,
            },
            "prompt_tokens": {
                "mean": 204.1,
                "min": 196.0,
                "p0.1": 196.059,
                "p1": 196.59,
                "p5": 197.0,
                "p10": 198.0,
                "p25": 201.75,
                "median": 205.0,
                "p75": 207.0,
                "p90": 209.0,
                "p95": 209.05,
                "p99": 211.41,
                "p99.9": 211.941,
                "max": 212.0,
            },
            "output_len": {
                "mean": 63.15,
                "min": 36.0,
                "p0.1": 37.062,
                "p1": 46.62,
                "p5": 56.95,
                "p10": 57.0,
                "p25": 63.75,
                "median": 64.5,
                "p75": 65.0,
                "p90": 65.0,
                "p95": 66.0,
                "p99": 67.41,
                "p99.9": 67.941,
                "max": 68.0,
            },
        },
        failures={"count": 0, "request_latency": {}, "prompt_tokens": {}},
    )


@pytest.mark.asyncio
async def test_analyze_reports(tmp_path: Path, mock_report_data: ResponsesSummary) -> None:
    # Creating a temporary directory for the test report
    r = tmp_path / "test_report"
    r.mkdir()
    f = r / "stage_0_lifecycle_metrics.json"
    f.write_text(mock_report_data.model_dump_json(), encoding="utf-8")

    analyze_reports([r.as_posix(), r.as_posix()])

    # Creating a temporary directory for analysis output
    a = tmp_path / "analysis_report"
    a.mkdir()

    analyze_reports([r.as_posix(), r.as_posix()], a.as_posix())

    _generate_multi_plot([], 2, [], "", a)

    assert _extract_latency_metric(mock_report_data.failures["request_latency"], "request_latency") is None
    assert _extract_latency_metric(mock_report_data.failures["request_latency"], "time_to_first_token") is None
    assert _extract_latency_metric(mock_report_data.failures["request_latency"], "inter_token_latency") is None

    assert _extract_latency_metric(mock_report_data.successes["latency"], "request_latency") == 0.48048226445680486
    assert _extract_latency_metric(mock_report_data.successes["latency"], "time_to_first_token") == 0.03112733216257766
    assert _extract_latency_metric(mock_report_data.successes["latency"], "inter_token_latency") == 0.003473417240526474

    assert _extract_latency_metric(mock_report_data.successes["latency"], "request_latency", True) == 480.48226445680486
    assert _extract_latency_metric(mock_report_data.successes["latency"], "time_to_first_token", True) == 31.12733216257766
    assert _extract_latency_metric(mock_report_data.successes["latency"], "inter_token_latency", True) == 3.4734172405264743

    assert _extract_throughput_metric(mock_report_data.failures["prompt_tokens"], "input_tokens_per_sec") is None
    assert _extract_throughput_metric(mock_report_data.failures["prompt_tokens"], "output_tokens_per_sec") is None
    assert _extract_throughput_metric(mock_report_data.failures["prompt_tokens"], "total_tokens_per_sec") is None
    assert _extract_throughput_metric(mock_report_data.failures["prompt_tokens"], "requests_per_sec") is None

    assert _extract_throughput_metric(mock_report_data.successes["throughput"], "input_tokens_per_sec") == 207.6018611826434
    assert _extract_throughput_metric(mock_report_data.successes["throughput"], "output_tokens_per_sec") == 64.23350089997027
    assert _extract_throughput_metric(mock_report_data.successes["throughput"], "total_tokens_per_sec") == 271.83536208261364
    assert _extract_throughput_metric(mock_report_data.successes["throughput"], "requests_per_sec") == 1.0171575756131475


# Writes one stage report per stage id into a new directory, plus a validation.json whose
# "reports" lists exactly the given filenames. Every stage report holds the same mock data,
# so only the selection decides which ones the analyzer reads.
def _write_stage_reports(report_dir: Path, mock_report_data: ResponsesSummary, stages: list[int], listed: list[str]) -> None:
    report_dir.mkdir()
    for stage in stages:
        (report_dir / f"stage_{stage}_lifecycle_metrics.json").write_text(mock_report_data.model_dump_json(), encoding="utf-8")
    reports: dict[str, dict[str, list[str]]] = {name: {"warnings": [], "errors": []} for name in listed}
    (report_dir / "validation.json").write_text(
        json.dumps({"global": {"warnings": [], "errors": []}, "reports": reports}), encoding="utf-8"
    )


# Runs analyze_reports over one directory and returns the stage report filenames it opened, sorted.
# json.load is wrapped, so the list holds the files the analyzer actually read, not the ones on disk.
def _analyzed_stage_files(monkeypatch: pytest.MonkeyPatch, report_dir: Path) -> list[str]:
    opened: list[str] = []
    real_load = json.load

    def recording_load(fp: TextIO) -> object:
        opened.append(Path(fp.name).name)
        return real_load(fp)

    monkeypatch.setattr("inference_perf.analysis.analyze.json.load", recording_load)
    analyze_reports([report_dir.as_posix()])
    return sorted(name for name in opened if name.startswith("stage_"))


# A two-stage run, then a one-stage run into the same path: stage 1 is a leftover the
# manifest does not list, so only stage 0 is analyzed.
def test_analyze_skips_stage_files_left_over_from_an_earlier_run(
    tmp_path: Path, mock_report_data: ResponsesSummary, monkeypatch: pytest.MonkeyPatch
) -> None:
    report_dir = tmp_path / "reports"
    _write_stage_reports(
        report_dir, mock_report_data, [0, 1], ["summary_lifecycle_metrics.json", "stage_0_lifecycle_metrics.json"]
    )

    assert _analyzed_stage_files(monkeypatch, report_dir) == ["stage_0_lifecycle_metrics.json"]


# A manifest that lists both stage files: both are analyzed.
def test_analyze_reads_every_stage_file_the_run_listed(
    tmp_path: Path, mock_report_data: ResponsesSummary, monkeypatch: pytest.MonkeyPatch
) -> None:
    report_dir = tmp_path / "reports"
    listed = ["stage_0_lifecycle_metrics.json", "stage_1_lifecycle_metrics.json"]
    _write_stage_reports(report_dir, mock_report_data, [0, 1], listed)

    assert _analyzed_stage_files(monkeypatch, report_dir) == listed


# A run from before v0.7.0 wrote no manifest: every stage file in the directory is analyzed.
def test_analyze_reads_all_stage_files_without_validation_json(
    tmp_path: Path, mock_report_data: ResponsesSummary, monkeypatch: pytest.MonkeyPatch
) -> None:
    report_dir = tmp_path / "reports"
    _write_stage_reports(report_dir, mock_report_data, [0, 1], [])
    (report_dir / "validation.json").unlink()

    assert _analyzed_stage_files(monkeypatch, report_dir) == [
        "stage_0_lifecycle_metrics.json",
        "stage_1_lifecycle_metrics.json",
    ]


# A readable manifest that lists no stage file, as a rerun with per_stage off writes into a reused
# directory: no stage report is read, and the caller reports that it found none instead of plotting
# the previous run's stages.
def test_analyze_reads_no_stage_file_when_the_run_listed_none(
    tmp_path: Path, mock_report_data: ResponsesSummary, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    report_dir = tmp_path / "reports"
    _write_stage_reports(report_dir, mock_report_data, [0, 1], ["summary_lifecycle_metrics.json"])

    assert _analyzed_stage_files(monkeypatch, report_dir) == []
    assert "No stage lifecycle metrics files found" in caplog.text


# A manifest whose "reports" is null or a list cannot say which files the run wrote, so it counts as
# unusable and every stage file is read rather than the analysis failing with a traceback.
@pytest.mark.parametrize("reports", [None, [{"warnings": [], "errors": []}]])
def test_analyze_reads_every_stage_file_when_reports_is_not_a_mapping(
    tmp_path: Path, mock_report_data: ResponsesSummary, monkeypatch: pytest.MonkeyPatch, reports: object
) -> None:
    report_dir = tmp_path / "reports"
    _write_stage_reports(report_dir, mock_report_data, [0, 1], [])
    (report_dir / "validation.json").write_text(
        json.dumps({"global": {"warnings": [], "errors": []}, "reports": reports}), encoding="utf-8"
    )

    assert _analyzed_stage_files(monkeypatch, report_dir) == [
        "stage_0_lifecycle_metrics.json",
        "stage_1_lifecycle_metrics.json",
    ]


# The warning states the one fact the reader has, that the file is not listed in validation.json. It
# does not call the file older than the manifest, which the reader cannot know.
def test_analyze_warns_about_the_files_the_manifest_does_not_list(
    tmp_path: Path, mock_report_data: ResponsesSummary, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    report_dir = tmp_path / "reports"
    _write_stage_reports(report_dir, mock_report_data, [0, 1], ["stage_0_lifecycle_metrics.json"])

    assert _analyzed_stage_files(monkeypatch, report_dir) == ["stage_0_lifecycle_metrics.json"]
    assert "Skipping stage_1_lifecycle_metrics.json" in caplog.text
    assert "validation.json does not list them" in caplog.text
    assert "earlier run" not in caplog.text
