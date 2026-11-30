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
"""Unit tests for grouping a finished run's requests by label (``--analyze-group-by-labels``)."""

import json
from pathlib import Path
from typing import Dict, List, Optional

import pytest
import yaml
from rich.console import Console

from inference_perf.analysis import label_slices
from inference_perf.analysis.analyze import AnalysisOptionError
from inference_perf.analysis.label_slices import (
    LABEL_SLICES_FILENAME,
    MAX_TABLE_ROWS,
    MISSING_LABEL_VALUE,
    analyze_label_slices,
    group_metrics_by_labels,
    load_per_request_metrics,
    load_report_config,
    parse_label_groups,
    print_label_slice_table,
    summarize_label_slices,
)
from inference_perf.apis import (
    ErrorResponseInfo,
    InferenceInfo,
    RequestLifecycleMetric,
    ResponseMetrics,
    StreamedResponseMetrics,
    UnaryResponseMetrics,
)
from inference_perf.apis.base import stage_teardown_cancelled_error
from inference_perf.config import GoodputConfig, PerRequestFieldsConfig, ReportConfig
from inference_perf.payloads import RequestMetrics, Text
from inference_perf.reportgen.base import build_per_request_lifecycle_entry, metric_from_per_request_entry, summarize_requests
from inference_perf.reportgen.validation import PER_REQUEST_FILENAME

_HTTP_500 = ErrorResponseInfo(error_type="HTTP Error 500", error_msg="Internal Server Error")


# One request in stage 0 that starts at `start` and ends 1s later, with 10 input tokens and the given labels.
def _req(
    labels: Optional[Dict[str, str]] = None,
    *,
    start: float = 0.0,
    response: Optional[ResponseMetrics] = None,
    error: Optional[ErrorResponseInfo] = None,
    ttft_slo_sec: Optional[float] = None,
) -> RequestLifecycleMetric:
    return RequestLifecycleMetric(
        stage_id=0,
        scheduled_time=start,
        start_time=start,
        end_time=start + 1.0,
        request_data="prompt",
        response_data=None if error else "answer",
        info=InferenceInfo(
            request_metrics=RequestMetrics(text=Text(input_tokens=10)),
            response_metrics=response,
            labels=labels or {},
        ),
        error=error,
        ttft_slo_sec=ttft_slo_sec,
    )


# A streamed response of 3 tokens, the first `ttft` seconds after `start` and the rest 0.1s apart.
# The server reports the same 3 output tokens.
def _streamed(start: float, ttft: float) -> StreamedResponseMetrics:
    times = [start + ttft, start + ttft + 0.1, start + ttft + 0.2]
    return StreamedResponseMetrics(
        output_tokens=3,
        response_chunks=["a", "b", "c"],
        chunk_times=times,
        output_token_times=times,
        server_usage={"completion_tokens": 3},
    )


# Four requests of one run: tenant a streamed in 0.2s TTFT under a 0.5s TTFT SLO, tenant a unary,
# tenant b failed with HTTP 500 under the same SLO, and tenant b cancelled at stage teardown.
def _run() -> List[RequestLifecycleMetric]:
    return [
        _req({"tenant": "a"}, start=0.0, response=_streamed(0.0, 0.2), ttft_slo_sec=0.5),
        _req({"tenant": "a"}, start=1.0, response=UnaryResponseMetrics(output_tokens=4)),
        _req({"tenant": "b"}, start=2.0, response=_streamed(2.0, 0.3), error=_HTTP_500, ttft_slo_sec=0.5),
        _req({"tenant": "b"}, start=3.0, error=stage_teardown_cancelled_error()),
    ]


# Writes the per-request report a run would write for these requests into `report_dir`.
def _write_per_request(
    report_dir: Path, metrics: List[RequestLifecycleMetric], fields: Optional[PerRequestFieldsConfig] = None
) -> None:
    entries = [build_per_request_lifecycle_entry(metric, fields or PerRequestFieldsConfig()) for metric in metrics]
    (report_dir / PER_REQUEST_FILENAME).write_text(json.dumps(entries))


# Replaces the console the tables print to and returns it, so a test can read what was printed.
def _recorded_console(monkeypatch: pytest.MonkeyPatch, width: int = 200) -> Console:
    console = Console(record=True, width=width)
    monkeypatch.setattr("inference_perf.analysis.label_slices.Console", lambda: console)
    return console


# "tenant" and "tenant, priority" parse to [["tenant"], ["tenant", "priority"]]; a group with an empty name is rejected.
# A grouping given twice, or a label repeated inside one, is kept once.
def test_parse_label_groups() -> None:
    assert parse_label_groups(["tenant", "tenant, priority"]) == [["tenant"], ["tenant", "priority"]]
    assert parse_label_groups(["tenant", "tenant", "tenant,tenant", "priority"]) == [["tenant"], ["priority"]]
    with pytest.raises(AnalysisOptionError, match="has an empty label"):
        parse_label_groups(["tenant,"])


# "tenant,priority" and "priority,tenant" are the same grouping: it is kept once, in the order given first.
def test_parse_label_groups_ignores_label_order() -> None:
    assert parse_label_groups(["tenant,priority", "priority,tenant", "tenant"]) == [["tenant", "priority"], ["tenant"]]


# Grouping by ["tenant", "priority"] keys each group by the value pair in that order, one group per pair seen.
def test_group_by_two_labels_is_joint() -> None:
    metrics = [
        _req({"tenant": "a", "priority": "high"}),
        _req({"tenant": "a", "priority": "low"}),
        _req({"tenant": "b", "priority": "high"}),
        _req({"tenant": "a", "priority": "high"}),
    ]
    groups = group_metrics_by_labels(metrics, ["tenant", "priority"])
    assert {key: len(value) for key, value in groups.items()} == {("a", "high"): 2, ("a", "low"): 1, ("b", "high"): 1}


# A request with no "tenant" label lands in the MISSING_LABEL_VALUE group instead of being dropped.
def test_missing_label_uses_fallback_value() -> None:
    metrics = [_req({"tenant": "a"}), _req({"priority": "high"}), _req()]
    groups = group_metrics_by_labels(metrics, ["tenant"])
    assert {key: len(value) for key, value in groups.items()} == {("a",): 1, (MISSING_LABEL_VALUE,): 2}


# The four-request run, written as a per-request report and read back, summarizes to the same numbers
# as the in-memory requests: counts, latency, throughput, failures and SLO goodput. This holds with
# and without the raw chunks in the report.
@pytest.mark.parametrize("response_chunks", [True, False])
def test_loaded_metrics_summarize_like_the_run(tmp_path: Path, response_chunks: bool) -> None:
    _write_per_request(tmp_path, _run(), PerRequestFieldsConfig(response_chunks=response_chunks))
    goodput = GoodputConfig(constraints={"request_latency": 5.0})

    loaded = summarize_requests(load_per_request_metrics(tmp_path), [50, 90], goodput_config=goodput).model_dump()
    in_run = summarize_requests(_run(), [50, 90], goodput_config=goodput).model_dump()

    assert loaded == in_run
    assert loaded["load_summary"]["count"] == 4
    assert loaded["failures"]["count"] == 1


# A streamed tool-call response: a reasoning chunk at 0.1s that also carries the tool name, then content at 0.3s.
# The run reports a 0.1s time to first output token. Read back with the raw chunks, the report gives 0.1s too.
# Read back without them (response_chunks off) it gives 0.3s, the documented limit; TTFT is 0.1s either way.
@pytest.mark.parametrize(("response_chunks", "ttfo"), [(True, 0.1), (False, 0.3)])
def test_time_to_first_output_token_needs_the_raw_chunks(tmp_path: Path, response_chunks: bool, ttfo: float) -> None:
    tool_delta = {"reasoning_content": "hm", "tool_calls": [{"index": 0, "function": {"name": "f", "arguments": "{"}}]}
    response = StreamedResponseMetrics(
        output_tokens=2,
        response_chunks=["a"],
        chunk_times=[0.3],
        reasoning_chunks=[json.dumps({"choices": [{"delta": tool_delta}]})],
        reasoning_chunk_times=[0.1],
        output_token_times=[0.1, 0.3],
        has_tool_calls=True,
    )
    in_run = summarize_requests([_req({"tenant": "a"}, response=response.model_copy(deep=True))], [50])
    assert in_run.successes["latency"]["time_to_first_output_token"]["mean"] == pytest.approx(0.1)

    _write_per_request(
        tmp_path, [_req({"tenant": "a"}, response=response)], PerRequestFieldsConfig(response_chunks=response_chunks)
    )
    latency = summarize_requests(load_per_request_metrics(tmp_path), [50]).successes["latency"]

    assert latency["time_to_first_output_token"]["mean"] == pytest.approx(ttfo)
    assert latency["time_to_first_token"]["mean"] == pytest.approx(0.1)


# A response that returned token ids, with 3 token times against a server count of 7: read back, it is
# still counted as a token count mismatch, since that check needs no tokenizer.
def test_token_id_mismatch_is_counted_without_a_tokenizer(tmp_path: Path) -> None:
    response = _streamed(0.0, 0.2)
    response.token_ids_returned = True
    response.server_usage = {"completion_tokens": 7}
    _write_per_request(tmp_path, [_req({"tenant": "a"}, response=response)])

    assert summarize_requests(load_per_request_metrics(tmp_path), [50]).successes["token_count_mismatches"] == 1


# An entry read back keeps its response type: streamed keeps its token times, unary stays unary.
def test_entry_read_back_keeps_the_response_type() -> None:
    streamed, unary, _, cancelled = (
        metric_from_per_request_entry(build_per_request_lifecycle_entry(metric, PerRequestFieldsConfig())).info
        for metric in _run()
    )

    assert isinstance(streamed.response_metrics, StreamedResponseMetrics)
    assert streamed.response_metrics.output_token_times == pytest.approx([0.2, 0.3, 0.4])
    assert isinstance(unary.response_metrics, UnaryResponseMetrics)
    assert cancelled.response_metrics is None


# The failed tenant-b request had a 0.5s TTFT SLO. Its entry carries it at the top level with
# computed_metrics off, and the metric read back has it. A request with no SLO has no SLO keys.
def test_slo_of_a_failed_request_survives_the_report() -> None:
    _, unary, failed, _ = _run()

    entry = build_per_request_lifecycle_entry(failed, PerRequestFieldsConfig())
    assert entry["ttft_slo_sec"] == 0.5
    assert "tpot_slo_sec" not in entry
    assert metric_from_per_request_entry(json.loads(json.dumps(entry))).ttft_slo_sec == 0.5

    assert "ttft_slo_sec" not in build_per_request_lifecycle_entry(unary, PerRequestFieldsConfig())


# Each of the three per-request SLOs, set to 0.5s on the failed request, is written at the top level
# of its entry and read back onto the metric.
@pytest.mark.parametrize("slo_field", ["ttft_slo_sec", "tpot_slo_sec", "request_latency_slo_sec"])
def test_each_slo_survives_the_report(slo_field: str) -> None:
    failed = _run()[2].model_copy(update={"ttft_slo_sec": None, slo_field: 0.5})

    entry = build_per_request_lifecycle_entry(failed, PerRequestFieldsConfig())

    assert entry[slo_field] == 0.5
    assert getattr(metric_from_per_request_entry(json.loads(json.dumps(entry))), slo_field) == 0.5


# A report written with per_request_fields.request off has no request text: the entries load
# with empty request data and the summary gives the request size as 0 bytes.
def test_report_without_request_text_loads(tmp_path: Path) -> None:
    _write_per_request(tmp_path, _run(), PerRequestFieldsConfig(request=False))

    loaded = load_per_request_metrics(tmp_path)

    assert [metric.request_data for metric in loaded] == [""] * 4
    assert summarize_requests(loaded, [50]).successes["request_size_bytes"]["mean"] == 0.0


# The same report grouped by tenant: each group reports its request size as None, not the 0 bytes
# the summary gives. Written with the request text, tenant a reports the 6 bytes of "prompt".
@pytest.mark.parametrize("request_text, mean_size", [(False, None), (True, 6.0)])
def test_request_size_is_none_without_request_text(tmp_path: Path, request_text: bool, mean_size: Optional[float]) -> None:
    _write_per_request(tmp_path, _run(), PerRequestFieldsConfig(request=request_text))

    slices = summarize_label_slices(load_per_request_metrics(tmp_path), ["tenant"], ReportConfig())

    sizes = {labels["tenant"]: summary.successes["request_size_bytes"] for labels, summary in slices}
    assert (sizes["a"] or {}).get("mean") == mean_size
    assert sizes["b"] is None


# An entry as older runs wrote it, with the SLO only under computed_metrics and no scheduled_time:
# the 0.5s SLO is read from computed_metrics and the scheduled time is the start time.
def test_entry_from_an_older_run() -> None:
    entry = build_per_request_lifecycle_entry(_run()[0], PerRequestFieldsConfig(computed_metrics=True))
    del entry["ttft_slo_sec"]
    del entry["scheduled_time"]

    metric = metric_from_per_request_entry(entry)

    assert metric.ttft_slo_sec == 0.5
    assert metric.scheduled_time == metric.start_time == 0.0


# A report directory with no per-request report: the error names the file and the option that writes it.
def test_missing_per_request_report(tmp_path: Path) -> None:
    with pytest.raises(AnalysisOptionError, match=r"per_request_lifecycle_metrics\.json not found.*per_request set to true"):
        load_per_request_metrics(tmp_path)


# A per-request report cut short mid-write, or written with per_request_fields.info off, is an
# error that names the file and the option that writes `info`, not a traceback.
def test_unreadable_per_request_report(tmp_path: Path) -> None:
    (tmp_path / PER_REQUEST_FILENAME).write_text('[{"start_time": 0.0, ')
    with pytest.raises(AnalysisOptionError, match=r"per_request_lifecycle_metrics\.json cannot be read"):
        load_per_request_metrics(tmp_path)

    _write_per_request(tmp_path, _run(), PerRequestFieldsConfig(info=False))
    with pytest.raises(AnalysisOptionError, match=r"(?s)info\n.*Field required.*per_request_fields\.info"):
        load_per_request_metrics(tmp_path)


# A per-request report that is JSON but not a list of entries is the same error, not a traceback:
# a number (cannot be iterated), a list of numbers and an object (their items are not entries).
@pytest.mark.parametrize("contents", ["5", "[1, 2]", '{"start_time": 0.0}'])
def test_per_request_report_of_the_wrong_shape(tmp_path: Path, contents: str) -> None:
    (tmp_path / PER_REQUEST_FILENAME).write_text(contents)
    with pytest.raises(AnalysisOptionError, match=r"per_request_lifecycle_metrics\.json cannot be read"):
        load_per_request_metrics(tmp_path)


# A per-request report that exists but cannot be opened (permission denied) is the same error.
def test_per_request_report_that_cannot_be_opened(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _write_per_request(tmp_path, _run())

    def denied(path: Path) -> None:
        raise PermissionError(13, "Permission denied", str(path))

    monkeypatch.setattr(label_slices, "open", denied, raising=False)
    with pytest.raises(AnalysisOptionError, match=r"cannot be read as a per-request report.*Permission denied"):
        load_per_request_metrics(tmp_path)


# The report options come from the run's config.yaml: percentiles [50, 75] and a 5s request latency constraint.
def test_report_config_is_read_from_the_run(tmp_path: Path) -> None:
    report = {"request_lifecycle": {"percentiles": [50, 75]}, "goodput": {"constraints": {"request_latency": 5.0}}}
    (tmp_path / "config.yaml").write_text(yaml.safe_dump({"report": report, "api": {"type": "chat"}}))

    config = load_report_config(tmp_path)

    assert config.request_lifecycle.percentiles == [50, 75]
    assert config.goodput == GoodputConfig(constraints={"request_latency": 5.0})


# A config.yaml with no `report` section, or an empty one, is a run made with the default report
# options: they are used and nothing is warned about.
@pytest.mark.parametrize("contents", ["api: {type: chat}", "report:\napi: {type: chat}"])
def test_report_config_defaults_without_a_report_section(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, contents: str
) -> None:
    (tmp_path / "config.yaml").write_text(contents)

    assert load_report_config(tmp_path) == ReportConfig()
    assert caplog.text == ""


# With no config.yaml, one that is not YAML, or one with a report option this version does not know,
# the default report options are used and a warning says so.
@pytest.mark.parametrize("contents", [None, "report: [unclosed", "report: {no_such_option: true}", "- not a mapping"])
def test_report_config_defaults_when_unreadable(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, contents: Optional[str]
) -> None:
    if contents is not None:
        (tmp_path / "config.yaml").write_text(contents)

    assert load_report_config(tmp_path) == ReportConfig()
    assert "Using the default percentiles and no goodput constraints" in caplog.text


# The four-request run grouped by tenant: label_slices.json holds tenant a (2 requests, 2 successes) and
# tenant b (2 requests, 1 failure), each with its `labels`, and the table has one row for each.
def test_analyze_label_slices_writes_file_and_prints_table(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _write_per_request(tmp_path, _run())
    console = _recorded_console(monkeypatch)

    analyze_label_slices([str(tmp_path)], ["tenant"])

    written = {entry["labels"]["tenant"]: entry for entry in json.loads((tmp_path / LABEL_SLICES_FILENAME).read_text())}
    a, b = written["a"], written["b"]
    assert a["labels"] == {"tenant": "a"}
    assert (a["load_summary"]["count"], a["successes"]["count"], a["failures"]["count"]) == (2, 2, 0)
    assert (b["load_summary"]["count"], b["successes"]["count"], b["failures"]["count"]) == (2, 0, 1)
    table = console.export_text()
    assert "Summary by Request Labels" in table
    assert "tenant=a" in table
    assert "tenant=b" in table


# Tenant a meets its 0.5s TTFT SLO and tenant b's only SLO request failed: goodput is 100% for a
# and 0% for b, read back from the report, and the table has a Goodput % column.
def test_slo_goodput_per_group(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    streamed, _, failed, _ = _run()
    _write_per_request(tmp_path, [streamed, failed])
    console = _recorded_console(monkeypatch)

    analyze_label_slices([str(tmp_path)], ["tenant"])

    written = json.loads((tmp_path / LABEL_SLICES_FILENAME).read_text())
    goodput = {entry["labels"]["tenant"]: entry["successes"]["goodput_metrics"]["goodput_percentage"] for entry in written}
    assert goodput == {"a": 100.0, "b": 0.0}
    assert "Goodput %" in console.export_text()


# Groupings "tenant" and "tenant,priority" print two tables, the tenant rows then the pair rows,
# and label_slices.json holds the groups of both in that order.
def test_one_table_per_grouping(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _write_per_request(tmp_path, [_req({"tenant": "a", "priority": "high"}), _req({"tenant": "a", "priority": "low"})])
    console = _recorded_console(monkeypatch)

    analyze_label_slices([str(tmp_path)], ["tenant", "tenant,priority"])

    first, second = console.export_text().split("Summary by Request Labels")[1:]
    assert "tenant=a" in first and "priority" not in first
    assert "tenant=a, priority=high" in second and "tenant=a, priority=low" in second
    written = json.loads((tmp_path / LABEL_SLICES_FILENAME).read_text())
    assert [entry["labels"] for entry in written] == [
        {"tenant": "a"},
        {"tenant": "a", "priority": "high"},
        {"tenant": "a", "priority": "low"},
    ]


# Grouping by "tenat" when the requests carry "tenant" is an error that names the label and lists the
# labels the run has. A run with no labels says it has none. Nothing is written.
def test_label_no_request_carries_is_rejected(tmp_path: Path) -> None:
    _write_per_request(tmp_path, _run())
    with pytest.raises(AnalysisOptionError, match=r"has the label tenat\. Labels in this run: tenant\."):
        analyze_label_slices([str(tmp_path)], ["tenant", "tenat"])
    assert not (tmp_path / LABEL_SLICES_FILENAME).exists()

    _write_per_request(tmp_path, [_req()])
    with pytest.raises(AnalysisOptionError, match="Labels in this run: none"):
        analyze_label_slices([str(tmp_path)], ["tenant"])


# Two report directories, the second with no per-request report: the error is raised and
# nothing is written into the first.
def test_nothing_is_written_when_a_directory_cannot_be_read(tmp_path: Path) -> None:
    good, bad = tmp_path / "good", tmp_path / "bad"
    good.mkdir()
    bad.mkdir()
    _write_per_request(good, _run())

    with pytest.raises(AnalysisOptionError, match="not found"):
        analyze_label_slices([str(good), str(bad)], ["tenant"])

    assert not (good / LABEL_SLICES_FILENAME).exists()


# The same report directory given twice is read and grouped once: one table is printed, not two.
def test_report_directory_given_twice_is_grouped_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _write_per_request(tmp_path, _run())
    console = _recorded_console(monkeypatch)

    analyze_label_slices([str(tmp_path), str(tmp_path)], ["tenant"])

    assert console.export_text().count("Summary by Request Labels") == 1


# "runs/a" and "runs/a/" are the same report directory: it is grouped once.
def test_report_directory_given_with_a_trailing_slash_is_grouped_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _write_per_request(tmp_path, _run())
    console = _recorded_console(monkeypatch)

    analyze_label_slices([str(tmp_path), f"{tmp_path}/"], ["tenant"])

    assert console.export_text().count("Summary by Request Labels") == 1


# label_slices.json cannot be written because a directory already has that name: the error names
# the file and says it cannot be written, instead of a traceback.
def test_label_slices_file_that_cannot_be_written(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _write_per_request(tmp_path, _run())
    _recorded_console(monkeypatch)
    (tmp_path / LABEL_SLICES_FILENAME).mkdir()

    with pytest.raises(AnalysisOptionError, match=r"label_slices\.json cannot be written"):
        analyze_label_slices([str(tmp_path)], ["tenant"])


# Groups are ordered by request count, largest first: tenant b (2 requests) comes before tenant a (1).
def test_groups_are_ordered_by_request_count() -> None:
    metrics = [_req({"tenant": "a"}), _req({"tenant": "b"}), _req({"tenant": "b"})]
    slices = summarize_label_slices(metrics, ["tenant"], ReportConfig())
    assert [labels for labels, _ in slices] == [{"tenant": "b"}, {"tenant": "a"}]


# A 0.5s request latency constraint in the run's report config, on a request that takes 1s: its group
# has goodput metrics at 0%. With the default report config there are none.
def test_goodput_constraints_of_the_run_apply_to_each_group() -> None:
    metrics = [_req({"tenant": "a"}, response=UnaryResponseMetrics(output_tokens=4))]
    report_config = ReportConfig(goodput=GoodputConfig(constraints={"request_latency": 0.5}))

    ((_, constrained),) = summarize_label_slices(metrics, ["tenant"], report_config)
    ((_, unconstrained),) = summarize_label_slices(metrics, ["tenant"], ReportConfig())

    assert constrained.successes["goodput_metrics"]["goodput_percentage"] == 0.0
    assert "goodput_metrics" not in unconstrained.successes


# One 1s request whose response the client counted as 4 output tokens and the server as 8: the group
# reports 4 output tokens/s by default and 8 with the run's use_server_output_tokens.
@pytest.mark.parametrize(("use_server_output_tokens", "tokens_per_sec"), [(False, 4.0), (True, 8.0)])
def test_use_server_output_tokens_of_the_run_applies(use_server_output_tokens: bool, tokens_per_sec: float) -> None:
    response = UnaryResponseMetrics(output_tokens=4, server_usage={"completion_tokens": 8})
    report_config = ReportConfig.model_validate({"request_lifecycle": {"use_server_output_tokens": use_server_output_tokens}})

    ((_, summary),) = summarize_label_slices([_req({"tenant": "a"}, response=response)], ["tenant"], report_config)

    assert summary.successes["throughput"]["output_tokens_per_sec"] == pytest.approx(tokens_per_sec)


# Two HTTP 500 failures with different messages and the run's max_error_messages at 1: the group
# counts both failures and keeps one message.
def test_max_error_messages_of_the_run_applies() -> None:
    metrics = [
        _req({"tenant": "a"}, error=ErrorResponseInfo(error_type="HTTP Error 500", error_msg=message))
        for message in ("first", "second")
    ]
    report_config = ReportConfig.model_validate({"request_lifecycle": {"max_error_messages": 1}})

    ((_, summary),) = summarize_label_slices(metrics, ["tenant"], report_config)

    by_label = summary.failures["by_label"]
    assert sum(label["count"] for label in by_label.values()) == 2
    assert sum(len(label["messages"]) for label in by_label.values()) == 1


# A streamed response with no token ids cannot be compared with the server's count without a tokenizer,
# so its group reports token_count_mismatches as None, not 0. A group of unary responses, which the run
# does not check either, keeps 0, and so does a group whose streamed response returned token ids.
def test_token_count_mismatches_is_none_for_unchecked_responses() -> None:
    with_ids = _streamed(0.0, 0.2)
    with_ids.token_ids_returned = True
    metrics = [
        _req({"tenant": "unchecked"}, response=_streamed(0.0, 0.2)),
        _req({"tenant": "unary"}, response=UnaryResponseMetrics(output_tokens=4)),
        _req({"tenant": "ids"}, response=with_ids),
    ]

    slices = summarize_label_slices(metrics, ["tenant"], ReportConfig())

    counts = {labels["tenant"]: summary.successes["token_count_mismatches"] for labels, summary in slices}
    assert counts == {"unchecked": None, "unary": 0, "ids": 0}
    assert [summary.successes["tool_token_count_mismatches"] for _, summary in slices] == [0, 0, 0]


# A group with one streamed response that returned token ids and mismatches the server count (3 token
# times against 7) and one streamed response with no token ids: the mismatch found is kept, so the count is 1.
def test_token_count_mismatch_found_is_kept_next_to_an_unchecked_response() -> None:
    mismatched = _streamed(0.0, 0.2)
    mismatched.token_ids_returned = True
    mismatched.server_usage = {"completion_tokens": 7}
    metrics = [_req({"tenant": "a"}, response=mismatched), _req({"tenant": "a"}, response=_streamed(0.0, 0.2))]

    ((_, summary),) = summarize_label_slices(metrics, ["tenant"], ReportConfig())

    assert summary.successes["token_count_mismatches"] == 1


# A streamed response with no token ids from a server that sent no usage: the run had no server count
# to compare it with and wrote 0, so its group keeps 0 too.
def test_token_count_mismatches_stays_0_without_a_server_token_count() -> None:
    no_usage = _streamed(0.0, 0.2)
    no_usage.server_usage = None

    ((_, summary),) = summarize_label_slices([_req({"tenant": "a"}, response=no_usage)], ["tenant"], ReportConfig())

    assert summary.successes["token_count_mismatches"] == 0


# The tool call counter is marked on its own: a streamed tool call response with no token ids makes
# tool_token_count_mismatches None and leaves token_count_mismatches at 0.
def test_tool_token_count_mismatches_is_none_for_unchecked_tool_responses() -> None:
    tool_response = _streamed(0.0, 0.2)
    tool_response.has_tool_calls = True

    ((_, summary),) = summarize_label_slices([_req({"tenant": "a"}, response=tool_response)], ["tenant"], ReportConfig())

    assert summary.successes["tool_token_count_mismatches"] is None
    assert summary.successes["token_count_mismatches"] == 0


# A failed streamed response is not compared in the run either: next to a unary success it leaves
# the group's token_count_mismatches at 0.
def test_failed_response_does_not_mark_the_count_unchecked() -> None:
    metrics = [
        _req({"tenant": "a"}, response=UnaryResponseMetrics(output_tokens=4)),
        _req({"tenant": "a"}, response=_streamed(0.0, 0.2), error=_HTTP_500),
    ]

    ((_, summary),) = summarize_label_slices(metrics, ["tenant"], ReportConfig())

    assert summary.successes["token_count_mismatches"] == 0


# Tenant a with one success and one HTTP 500: its row shows a 50.0% error rate.
def test_table_row_shows_the_error_rate(monkeypatch: pytest.MonkeyPatch) -> None:
    console = _recorded_console(monkeypatch)
    metrics = [_req({"tenant": "a"}, response=UnaryResponseMetrics(output_tokens=4)), _req({"tenant": "a"}, error=_HTTP_500)]
    print_label_slice_table(summarize_label_slices(metrics, ["tenant"], ReportConfig()))
    assert "50.0%" in console.export_text()


# The cells of the row of `tenant` in the printed table, without the Labels cell.
def _row_cells(table: str, tenant: str = "a") -> List[str]:
    (row,) = [line for line in table.splitlines() if f"tenant={tenant}" in line]
    return [cell.strip() for cell in row.strip("│").split("│")][1:]


# A group whose only request was cancelled at stage teardown has no answered request: its row
# shows "-" for the error rate and the TTFT, not 0.0%.
def test_table_row_of_an_all_cancelled_group_has_no_error_rate(monkeypatch: pytest.MonkeyPatch) -> None:
    console = _recorded_console(monkeypatch)
    metrics = [_req({"tenant": "a"}, error=stage_teardown_cancelled_error())]

    print_label_slice_table(summarize_label_slices(metrics, ["tenant"], ReportConfig()))

    requests, error_rate, _, ttft_mean = _row_cells(console.export_text())
    assert (requests, error_rate, ttft_mean) == ("1", "-", "-")


# Tenant a has a 0.2s TTFT under a 0.5s TTFT SLO and tenant b has no SLO: the Goodput % column
# shows 100.0 for a and "-" for b, which has no goodput.
def test_table_goodput_cell(monkeypatch: pytest.MonkeyPatch) -> None:
    console = _recorded_console(monkeypatch)
    metrics = [
        _req({"tenant": "a"}, response=_streamed(0.0, 0.2), ttft_slo_sec=0.5),
        _req({"tenant": "b"}, response=_streamed(0.0, 0.2)),
    ]

    print_label_slice_table(summarize_label_slices(metrics, ["tenant"], ReportConfig()))

    table = console.export_text()
    assert "Goodput %" in table
    assert (_row_cells(table, "a")[-1], _row_cells(table, "b")[-1]) == ("100.0", "-")


# A streamed tenant-a request with a 0.2s TTFT: its row shows 1 request, 0.0% errors and 200.0 ms TTFT,
# and there is no Goodput % column without goodput.
def test_table_row(monkeypatch: pytest.MonkeyPatch) -> None:
    console = _recorded_console(monkeypatch)
    print_label_slice_table(
        summarize_label_slices([_req({"tenant": "a"}, response=_streamed(0.0, 0.2))], ["tenant"], ReportConfig())
    )
    text = console.export_text()
    assert "tenant=a" in text
    assert "0.0%" in text
    assert "200.0" in text
    assert "TTFT P90" in text
    assert "Goodput" not in text


# The same request summarized with percentiles [50, 75]: the table has no TTFT P90 column, and keeps the mean.
def test_table_has_no_p90_column_without_the_percentile(monkeypatch: pytest.MonkeyPatch) -> None:
    console = _recorded_console(monkeypatch)
    report_config = ReportConfig.model_validate({"request_lifecycle": {"percentiles": [50, 75]}})
    print_label_slice_table(
        summarize_label_slices([_req({"tenant": "a"}, response=_streamed(0.0, 0.2))], ["tenant"], report_config)
    )
    text = console.export_text()
    assert "TTFT Mean" in text
    assert "TTFT P90" not in text
    assert "200.0" in text


# In an 80-column console a tenant value of 40 "z" folds onto further lines: all 40 are printed, none cut off.
# A value that looks like rich markup, "[red]x", is printed as written.
def test_table_prints_label_values_whole(monkeypatch: pytest.MonkeyPatch) -> None:
    console = _recorded_console(monkeypatch, width=80)
    print_label_slice_table(
        summarize_label_slices([_req({"tenant": "z" * 40}), _req({"tenant": "[red]x"})], ["tenant"], ReportConfig())
    )
    text = console.export_text()
    assert text.count("z") == 40
    assert "tenant=[red]x" in text


# At MAX_TABLE_ROWS groups every row is printed with no note. Two groups more and the note counts those two.
@pytest.mark.parametrize("extra, note", [(0, None), (2, "2 more groups")])
def test_table_truncates_past_the_row_limit(monkeypatch: pytest.MonkeyPatch, extra: int, note: Optional[str]) -> None:
    console = _recorded_console(monkeypatch)
    metrics = [_req({"tenant": f"t{i}"}) for i in range(MAX_TABLE_ROWS + extra)]
    print_label_slice_table(summarize_label_slices(metrics, ["tenant"], ReportConfig()))
    text = console.export_text()
    assert text.count("tenant=t") == MAX_TABLE_ROWS
    assert ("more groups" in text) == (note is not None)
    if note:
        assert note in text
