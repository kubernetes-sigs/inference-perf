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
"""Report labels, rate axis and latency statistic options of analyze_reports (issue #741)."""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple

import numpy as np
import pytest

from inference_perf.analysis.analyze import (
    AnalysisOptionError,
    _extract_latency_metric,
    _latency_stat_key,
    analyze_reports,
)

if TYPE_CHECKING:
    from matplotlib.figure import Figure

# (x label, y label, x values, y values) of the first line in one subplot.
Subplot = Tuple[str, str, List[float], List[float]]


# Every statistic of one latency metric, in seconds: mean=base, min=base/2, max=4*base,
# median=2*base, p90=3*base. There is no p97, so p97 is a missing percentile.
def _latency_stats(base: float) -> Dict[str, float]:
    return {"mean": base, "min": base / 2, "max": 4 * base, "median": 2 * base, "p90": 3 * base}


# One stage report. TTFT uses base=ttft, NTPOT base=ttft/10 and ITL base=ttft/100, so every
# metric and every statistic plots a different value. Output throughput is 100 * achieved,
# goodput is 90% and request goodput is achieved / 2. With concurrency set, the stage goes
# to the concurrency charts in place of the QPS charts.
def _stage_report(requested: float, achieved: float, ttft: float, concurrency: Optional[int] = None) -> Dict[str, object]:
    load_summary: Dict[str, object] = {"count": 10, "requested_rate": requested, "achieved_rate": achieved}
    if concurrency is not None:
        load_summary["concurrency"] = concurrency
    return {
        "load_summary": load_summary,
        "successes": {
            "count": 10,
            "latency": {
                "time_to_first_token": _latency_stats(ttft),
                "normalized_time_per_output_token": _latency_stats(ttft / 10),
                "inter_token_latency": _latency_stats(ttft / 100),
            },
            "throughput": {"output_tokens_per_sec": 100.0 * achieved},
            "goodput_metrics": {"goodput_percentage": 90.0, "request_goodput": achieved / 2},
        },
    }


# Writes tmp_path/<name> with two stages: stage 0 requested 1.0 / achieved 0.75 / TTFT 0.25 s,
# stage 1 requested 2.0 / achieved 1.5 / TTFT 0.5 s. concurrency=True gives the stages
# concurrency 4 and 8.
def _write_report(tmp_path: Path, name: str, concurrency: bool = False) -> Path:
    report_dir = tmp_path / name
    report_dir.mkdir()
    stages = [(1.0, 0.75, 0.25, 4), (2.0, 1.5, 0.5, 8)]
    for stage, (requested, achieved, ttft, users) in enumerate(stages):
        report = _stage_report(requested, achieved, ttft, users if concurrency else None)
        (report_dir / f"stage_{stage}_lifecycle_metrics.json").write_text(json.dumps(report))
    return report_dir


# Replaces plt.savefig so each chart's Figure is kept under its output path, e.g.
# figures[str(report_dir / "latency_vs_qps.png")], and nothing is written to disk.
# Skips the test when matplotlib (the "analysis" extra) is not installed.
@pytest.fixture
def figures(monkeypatch: pytest.MonkeyPatch) -> Dict[str, Figure]:
    plt = pytest.importorskip("matplotlib.pyplot")
    saved: Dict[str, Figure] = {}

    def fake_savefig(fname: Path, *args: object, **kwargs: object) -> None:
        saved[str(fname)] = plt.gcf()

    monkeypatch.setattr(plt, "savefig", fake_savefig)
    return saved


# Every subplot of a saved chart, left to right. For latency_vs_qps with the defaults, the first
# one is ("QPS (achieved rate)", "Mean TTFT (ms)", [0.75, 1.5], [250.0, 500.0]).
def _subplots(figure: Figure) -> List[Subplot]:
    result: List[Subplot] = []
    for ax in figure.axes:
        line = ax.get_lines()[0]
        xs = np.asarray(line.get_xdata()).tolist()
        ys = np.asarray(line.get_ydata()).tolist()
        result.append((ax.get_xlabel(), ax.get_ylabel(), xs, ys))
    return result


# Checks the subplots of one chart against (x label, y label, x values, y values) rows.
# Labels must be equal, and values equal to within pytest.approx.
def _assert_subplots(figure: Figure, expected: List[Subplot]) -> None:
    actual = _subplots(figure)
    assert [(xlabel, ylabel) for xlabel, ylabel, _, _ in actual] == [(xlabel, ylabel) for xlabel, ylabel, _, _ in expected]
    for (_, _, xs, ys), (_, _, expected_xs, expected_ys) in zip(actual, expected, strict=True):
        assert xs == pytest.approx(expected_xs)
        assert ys == pytest.approx(expected_ys)


# Default call: x is achieved_rate (0.75, 1.5), the axis says "QPS (achieved rate)", and the
# latency charts plot the mean. Before #741 this chart plotted achieved_rate under the label
# "QPS (requested rate)".
def test_default_plots_achieved_rate_and_names_it(tmp_path: Path, figures: Dict[str, Figure]) -> None:
    report = _write_report(tmp_path, "run")

    analyze_reports([str(report)])

    _assert_subplots(
        figures[str(report / "latency_vs_qps.png")],
        [
            ("QPS (achieved rate)", "Mean TTFT (ms)", [0.75, 1.5], [250.0, 500.0]),
            ("QPS (achieved rate)", "Mean Norm. Time (ms/token)", [0.75, 1.5], [25.0, 50.0]),
            ("QPS (achieved rate)", "Mean ITL (ms)", [0.75, 1.5], [2.5, 5.0]),
        ],
    )
    for xlabel, _, xs, _ in _subplots(figures[str(report / "throughput_vs_qps.png")]):
        assert (xlabel, xs) == ("QPS (achieved rate)", [0.75, 1.5])


# rate="requested": x is requested_rate (1.0, 2.0) and every QPS chart says "QPS (requested rate)",
# the goodput chart too. The latency values do not change: mean TTFT 250 ms and 500 ms.
def test_requested_rate_plots_configured_rate_and_names_it(tmp_path: Path, figures: Dict[str, Figure]) -> None:
    report = _write_report(tmp_path, "run")

    analyze_reports([str(report)], rate="requested")

    xlabel, _, xs, ys = _subplots(figures[str(report / "latency_vs_qps.png")])[0]
    assert (xlabel, xs) == ("QPS (requested rate)", [1.0, 2.0])
    assert ys == pytest.approx([250.0, 500.0])
    for chart in ("latency_vs_qps.png", "throughput_vs_qps.png", "goodput_vs_qps.png"):
        for xlabel, _, xs, _ in _subplots(figures[str(report / chart)]):
            assert (chart, xlabel, xs) == (chart, "QPS (requested rate)", [1.0, 2.0])


# latency_stat="p90" plots the p90 values (3 * base, in ms) of TTFT, NTPOT and ITL, with a "P90"
# label on the latency axes and on the x axes of the throughput-vs-latency chart.
def test_p90_latency_stat_plots_p90_and_names_it(tmp_path: Path, figures: Dict[str, Figure]) -> None:
    report = _write_report(tmp_path, "run")

    analyze_reports([str(report)], latency_stat="p90")

    _assert_subplots(
        figures[str(report / "latency_vs_qps.png")],
        [
            ("QPS (achieved rate)", "P90 TTFT (ms)", [0.75, 1.5], [750.0, 1500.0]),
            ("QPS (achieved rate)", "P90 Norm. Time (ms/token)", [0.75, 1.5], [75.0, 150.0]),
            ("QPS (achieved rate)", "P90 ITL (ms)", [0.75, 1.5], [7.5, 15.0]),
        ],
    )
    _assert_subplots(
        figures[str(report / "throughput_vs_latency.png")],
        [
            ("P90 Norm. Time (ms/token)", "Output Tokens/sec", [75.0, 150.0], [75.0, 150.0]),
            ("P90 TTFT (ms)", "Output Tokens/sec", [750.0, 1500.0], [75.0, 150.0]),
            ("P90 ITL (ms)", "Output Tokens/sec", [7.5, 15.0], [75.0, 150.0]),
        ],
    )


# Stages with concurrency 4 and 8 and latency_stat="p90": the concurrency latency chart
# plots the p90 values against concurrency, with "P90" in each y label.
def test_p90_latency_stat_names_the_concurrency_chart(tmp_path: Path, figures: Dict[str, Figure]) -> None:
    report = _write_report(tmp_path, "run", concurrency=True)

    analyze_reports([str(report)], latency_stat="p90")

    _assert_subplots(
        figures[str(report / "latency_vs_concurrency.png")],
        [
            ("Concurrency", "P90 TTFT (ms)", [4.0, 8.0], [750.0, 1500.0]),
            ("Concurrency", "P90 Norm. Time (ms/token)", [4.0, 8.0], [75.0, 150.0]),
            ("Concurrency", "P90 ITL (ms)", [4.0, 8.0], [7.5, 15.0]),
        ],
    )


# Reports store p50 under "median", so latency_stat="p50" plots the median TTFT
# (500 ms and 1000 ms) and labels the axis "Median TTFT (ms)".
def test_p50_latency_stat_reads_median(tmp_path: Path, figures: Dict[str, Figure]) -> None:
    report = _write_report(tmp_path, "run")

    analyze_reports([str(report)], latency_stat="p50")

    _, ylabel, _, ys = _subplots(figures[str(report / "latency_vs_qps.png")])[0]
    assert ylabel == "Median TTFT (ms)"
    assert ys == pytest.approx([500.0, 1000.0])


# {"time_to_first_token": {"mean": 0.1, "p99": 0.4}}: stat="p99" gives 0.4 (400 ms with
# convert_to_ms), no stat gives the mean 0.1, and a stat the report lacks gives None.
def test_extract_latency_metric_reads_the_given_stat() -> None:
    latency = {"time_to_first_token": {"mean": 0.1, "p99": 0.4}}

    assert _extract_latency_metric(latency, "time_to_first_token", stat="p99") == 0.4
    assert _extract_latency_metric(latency, "time_to_first_token", convert_to_ms=True, stat="p99") == pytest.approx(400.0)
    assert _extract_latency_metric(latency, "time_to_first_token") == 0.1
    assert _extract_latency_metric(latency, "time_to_first_token", stat="p90") is None


# Names map to report keys the way reportgen writes them: "p50" -> "median",
# "p90.0" -> "p90", "P99" -> "p99", and "p0.1" stays "p0.1".
@pytest.mark.parametrize(
    ("stat", "key"),
    [
        ("mean", "mean"),
        ("median", "median"),
        ("min", "min"),
        ("max", "max"),
        ("p50", "median"),
        ("p90", "p90"),
        ("p90.0", "p90"),
        ("P99", "p99"),
        ("p99.9", "p99.9"),
        ("p0.1", "p0.1"),
        ("p100", "p100"),
    ],
)
def test_latency_stat_key_matches_report_keys(stat: str, key: str) -> None:
    assert _latency_stat_key(stat) == key


# Names that are not a summary statistic or a percentile from p0 to p100 raise AnalysisOptionError.
@pytest.mark.parametrize("stat", ["avg", "90", "p", "p101", "p-1", "p90x", ""])
def test_unknown_latency_stat_raises(stat: str) -> None:
    with pytest.raises(AnalysisOptionError, match="is not valid"):
        _latency_stat_key(stat)


# Two reports with labels ["vLLM", "SGLang"]: the unified chart legend and
# analyzed_reports_legend.json use those names in place of "Report 1" and "Report 2".
def test_labels_name_the_unified_legend(tmp_path: Path, figures: Dict[str, Figure]) -> None:
    first, second = _write_report(tmp_path, "a"), _write_report(tmp_path, "b")
    out = tmp_path / "out"
    out.mkdir()

    analyze_reports([str(first), str(second)], str(out), labels=["vLLM", "SGLang"])

    legend = figures[str(out / "latency_vs_qps.png")].axes[0].get_legend()
    assert legend is not None
    assert [text.get_text() for text in legend.get_texts()] == ["vLLM", "SGLang"]
    assert json.loads((out / "analyzed_reports_legend.json").read_text()) == {"vLLM": str(first), "SGLang": str(second)}


# No options: the unified legend is "Report 1", "Report 2", the latency axis says
# "Mean TTFT (ms)" and x is achieved_rate, as before the options existed.
def test_default_labels_and_stat_are_unchanged(tmp_path: Path, figures: Dict[str, Figure]) -> None:
    first, second = _write_report(tmp_path, "a"), _write_report(tmp_path, "b")
    out = tmp_path / "out"
    out.mkdir()

    analyze_reports([str(first), str(second)], str(out))

    unified = figures[str(out / "latency_vs_qps.png")]
    legend = unified.axes[0].get_legend()
    assert legend is not None
    assert [text.get_text() for text in legend.get_texts()] == ["Report 1", "Report 2"]
    assert json.loads((out / "analyzed_reports_legend.json").read_text()) == {"Report 1": str(first), "Report 2": str(second)}
    xlabel, ylabel, xs, ys = _subplots(unified)[0]
    assert (xlabel, ylabel) == ("QPS (achieved rate)", "Mean TTFT (ms)")
    assert xs == [0.75, 1.5]
    assert ys == pytest.approx([250.0, 500.0])


# Bad options raise AnalysisOptionError, a ValueError, before any report is read: 1 label for
# 2 reports, a repeated label, a labelled directory given twice, and rate="configured".
@pytest.mark.parametrize(
    ("dirs", "labels", "rate", "message"),
    [
        (["a", "b"], ["only"], "achieved", r"number of labels \(1\) is not equal to the number of report directories \(2\)"),
        (["a", "b"], ["same", "same"], "achieved", "labels are the same"),
        (["a", "a"], ["x", "y"], "achieved", "report directory occurs more than one time"),
        (["a"], None, "configured", "Rate 'configured' is not valid"),
    ],
)
def test_bad_options_raise(dirs: List[str], labels: Optional[List[str]], rate: str, message: str) -> None:
    with pytest.raises(AnalysisOptionError, match=message) as error:
        analyze_reports(dirs, labels=labels, rate=rate)
    assert isinstance(error.value, ValueError)


# latency_stat="p97" with reports that have mean/min/max/median/p90 but no p97: each stage logs a
# warning that names p97, the metrics and the file, and no latency_vs_qps chart is saved.
def test_missing_percentile_warns_and_skips_points(
    tmp_path: Path, figures: Dict[str, Figure], caplog: pytest.LogCaptureFixture
) -> None:
    report = _write_report(tmp_path, "run")

    with caplog.at_level(logging.WARNING, logger="inference_perf.analysis.analyze"):
        analyze_reports([str(report)], latency_stat="p97")

    metrics = "time_to_first_token, normalized_time_per_output_token, inter_token_latency"
    assert f"No 'p97' value for {metrics} in stage_0_lifecycle_metrics.json" in caplog.text
    assert f"No 'p97' value for {metrics} in stage_1_lifecycle_metrics.json" in caplog.text
    assert str(report / "latency_vs_qps.png") not in figures
    assert str(report / "throughput_vs_qps.png") in figures


# Next to the two stages' request reports lies a session report and a batch report of stage 0, which have no latencies
# to plot. They are passed over without a warning: the chart has the two stages' achieved rates, 0.75 and 1.5.
def test_session_and_batch_stage_reports_are_passed_over(
    tmp_path: Path, figures: Dict[str, Figure], caplog: pytest.LogCaptureFixture
) -> None:
    report = _write_report(tmp_path, "run")
    for kind in ("session", "batch"):
        (report / f"stage_0_{kind}_lifecycle_metrics.json").write_text("{}")

    with caplog.at_level(logging.WARNING, logger="inference_perf.analysis.analyze"):
        analyze_reports([str(report)])

    assert "Skipping" not in caplog.text
    _, _, xs, _ = _subplots(figures[str(report / "latency_vs_qps.png")])[0]
    assert sorted(xs) == [0.75, 1.5]


# The folder of a batch run has a stage report, but of batches, so it has no stage report to plot.
def test_a_folder_of_batch_reports_has_nothing_to_plot(
    tmp_path: Path, figures: Dict[str, Figure], caplog: pytest.LogCaptureFixture
) -> None:
    (tmp_path / "stage_0_batch_lifecycle_metrics.json").write_text("{}")

    with caplog.at_level(logging.ERROR, logger="inference_perf.analysis.analyze"):
        analyze_reports([str(tmp_path)])

    assert f"No stage lifecycle metrics files found in {tmp_path}" in caplog.text
    assert figures == {}


# A report with two stages is plotted and analyze_reports returns True.
def test_analyze_reports_returns_true_when_the_charts_are_drawn(tmp_path: Path, figures: Dict[str, Figure]) -> None:
    report = _write_report(tmp_path, "run")

    assert analyze_reports([str(report)]) is True
    assert str(report / "latency_vs_qps.png") in figures


# A report directory that does not exist has no stage report: the error is logged, no chart is
# saved and analyze_reports returns False.
def test_analyze_reports_returns_false_for_a_directory_without_stage_reports(
    tmp_path: Path, figures: Dict[str, Figure], caplog: pytest.LogCaptureFixture
) -> None:
    missing = tmp_path / "missing"

    with caplog.at_level(logging.ERROR, logger="inference_perf.analysis.analyze"):
        assert analyze_reports([str(missing)]) is False

    assert f"No stage lifecycle metrics files found in {missing}" in caplog.text
    assert figures == {}


# Without matplotlib (here hidden from the import), analyze_reports logs how to install it and returns False.
def test_analyze_reports_returns_false_without_matplotlib(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    report = _write_report(tmp_path, "run")
    monkeypatch.setitem(sys.modules, "matplotlib", None)

    with caplog.at_level(logging.ERROR, logger="inference_perf.analysis.analyze"):
        assert analyze_reports([str(report)]) is False

    assert "matplotlib is not installed" in caplog.text


# Stage 0 has no requested_rate. With rate="requested" it is skipped with a warning,
# and only stage 1 (requested 2.0, TTFT 500 ms) is plotted.
def test_stage_without_requested_rate_is_skipped(
    tmp_path: Path, figures: Dict[str, Figure], caplog: pytest.LogCaptureFixture
) -> None:
    report = _write_report(tmp_path, "run")
    stage_0 = report / "stage_0_lifecycle_metrics.json"
    contents = json.loads(stage_0.read_text())
    del contents["load_summary"]["requested_rate"]
    stage_0.write_text(json.dumps(contents))

    with caplog.at_level(logging.WARNING, logger="inference_perf.analysis.analyze"):
        analyze_reports([str(report)], rate="requested")

    assert "Could not find requested_rate in stage_0_lifecycle_metrics.json. Skipping." in caplog.text
    _, _, xs, ys = _subplots(figures[str(report / "latency_vs_qps.png")])[0]
    assert xs == [2.0]
    assert ys == pytest.approx([500.0])


# Writes tmp_path/<name> as a run with api.streaming false: the same two stages as _write_report,
# but time_to_first_token and inter_token_latency are null, as reportgen writes them when no
# response was streamed. NTPOT is 0.125 s in stage 0 and 0.25 s in stage 1.
def _write_unary_report(tmp_path: Path, name: str) -> Path:
    report_dir = _write_report(tmp_path, name)
    for stage, ntpot in enumerate([0.125, 0.25]):
        stage_file = report_dir / f"stage_{stage}_lifecycle_metrics.json"
        contents = json.loads(stage_file.read_text())
        contents["successes"]["latency"] = {
            "time_to_first_token": None,
            "normalized_time_per_output_token": _latency_stats(ntpot),
            "inter_token_latency": None,
        }
        stage_file.write_text(json.dumps(contents))
    return report_dir


# The lines of each subplot of a unified chart, left to right:
# (title, y label, [(legend name, y values) for each line]).
def _unified_lines(figure: Figure) -> List[Tuple[str, str, List[Tuple[str, List[float]]]]]:
    result: List[Tuple[str, str, List[Tuple[str, List[float]]]]] = []
    for ax in figure.axes:
        legend = ax.get_legend()
        assert legend is not None
        names = [text.get_text() for text in legend.get_texts()]
        values = [np.asarray(line.get_ydata()).tolist() for line in ax.get_lines()]
        assert len(names) == len(values)
        result.append((ax.get_title(), ax.get_ylabel(), list(zip(names, values, strict=True))))
    return result


# A streaming run (TTFT 250/500 ms, NTPOT 25/50 ms, ITL 2.5/5 ms) and a non-streaming run
# (NTPOT 125/250 ms only) on the unified latency chart, in both orders. Expects three subplots:
# TTFT and ITL with the streaming line only, NTPOT with one line for each run under its own name.
# On the unified throughput-vs-latency chart, the TTFT subplot's one line is named "streaming".
@pytest.mark.parametrize("unary_first", [False, True])
def test_unified_latency_chart_keeps_each_metric_on_its_own_subplot(
    tmp_path: Path, figures: Dict[str, Figure], unary_first: bool
) -> None:
    runs = [("streaming", _write_report(tmp_path, "streaming")), ("unary", _write_unary_report(tmp_path, "unary"))]
    if unary_first:
        runs.reverse()
    out = tmp_path / "out"
    out.mkdir()

    analyze_reports([str(path) for _, path in runs], str(out), labels=[name for name, _ in runs])

    ntpot_lines = {"streaming": [25.0, 50.0], "unary": [125.0, 250.0]}
    subplots = _unified_lines(figures[str(out / "latency_vs_qps.png")])
    assert [(title, ylabel) for title, ylabel, _ in subplots] == [
        ("Time to First Token vs. QPS", "Mean TTFT (ms)"),
        ("Norm. Time per Output Token vs. QPS", "Mean Norm. Time (ms/token)"),
        ("Inter-Token Latency vs. QPS", "Mean ITL (ms)"),
    ]
    expected = [
        [("streaming", [250.0, 500.0])],
        [(name, ntpot_lines[name]) for name, _ in runs],
        [("streaming", [2.5, 5.0])],
    ]
    for (_, _, lines), expected_lines in zip(subplots, expected, strict=True):
        assert [name for name, _ in lines] == [name for name, _ in expected_lines]
        for (_, ys), (_, expected_ys) in zip(lines, expected_lines, strict=True):
            assert ys == pytest.approx(expected_ys)

    throughput = {title: lines for title, _, lines in _unified_lines(figures[str(out / "throughput_vs_latency.png")])}
    assert [name for name, _ in throughput["Throughput vs. Time to First Token"]] == ["streaming"]
