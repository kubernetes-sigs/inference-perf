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
"""Request lifecycle metrics of a finished run, grouped by request label.

Reads per_request_lifecycle_metrics.json back into request metrics and runs the
summary the run's own reports use over each group of label values.
"""

import json
import logging
from collections import defaultdict
from pathlib import Path
from typing import List, Optional

import yaml
from rich.console import Console
from rich.markup import escape
from rich.table import Table

from inference_perf.analysis.analyze import AnalysisOptionError
from inference_perf.apis import RequestLifecycleMetric, StreamedResponseMetrics
from inference_perf.config import ReportConfig
from inference_perf.reportgen.base import (
    SERVER_OUTPUT_TOKEN_KEYS,
    ResponsesSummary,
    metric_from_per_request_entry,
    server_reported_tokens,
    summarize_requests,
)
from inference_perf.reportgen.validation import CONFIG_FILENAME, PER_REQUEST_FILENAME

logger = logging.getLogger(__name__)

# Group of a request that has no value for a grouped label. OTel trace replay
# writes the same value for a span that lacks a mapped attribute.
MISSING_LABEL_VALUE = "default"

LABEL_SLICES_FILENAME = "label_slices.json"

# Rows a table prints before it truncates; label_slices.json holds every group.
MAX_TABLE_ROWS = 15

# The label values of one group and the summary of its requests.
LabelSlice = tuple[dict[str, str], ResponsesSummary]


def parse_label_groups(specs: List[str]) -> List[List[str]]:
    """Turn each "key,key" argument into one grouping of label keys. A repeated label or grouping is kept once.

    The same labels in another order are the same grouping: the first order given is kept.
    """
    groups: dict[frozenset[str], List[str]] = {}
    for spec in specs:
        group = list(dict.fromkeys(key.strip() for key in spec.split(",")))
        if not all(group):
            raise AnalysisOptionError(f"Label group '{spec}' has an empty label. Give label names separated by commas.")
        groups.setdefault(frozenset(group), group)
    return list(groups.values())


def group_metrics_by_labels(
    metrics: List[RequestLifecycleMetric], label_keys: List[str]
) -> dict[tuple[str, ...], List[RequestLifecycleMetric]]:
    """Bucket requests by their values for label_keys, one bucket per combination of values seen."""
    groups: dict[tuple[str, ...], List[RequestLifecycleMetric]] = defaultdict(list)
    for metric in metrics:
        groups[tuple(metric.info.labels.get(key, MISSING_LABEL_VALUE) for key in label_keys)].append(metric)
    return groups


def load_per_request_metrics(report_dir: Path) -> List[RequestLifecycleMetric]:
    """Read the per-request report of a run back into request metrics."""
    path = report_dir / PER_REQUEST_FILENAME
    if not path.is_file():
        raise AnalysisOptionError(
            f"{path} not found. Grouping by label reads the per-request report: "
            "run with report.request_lifecycle.per_request set to true."
        )
    try:
        with open(path) as f:
            return [metric_from_per_request_entry(entry) for entry in json.load(f)]
    except (OSError, ValueError, TypeError, AttributeError) as e:
        # A pydantic ValidationError is a ValueError. It names the entry field that is missing.
        raise AnalysisOptionError(
            f"{path} cannot be read as a per-request report: {e}\n"
            "Each entry needs its 'info', which report.request_lifecycle.per_request_fields.info writes."
        ) from e


def load_report_config(report_dir: Path) -> ReportConfig:
    """The `report` section the run was made with, from its config.yaml. Defaults, with a warning, if it cannot be read."""
    path = report_dir / CONFIG_FILENAME
    try:
        with open(path) as f:
            return ReportConfig.model_validate(yaml.safe_load(f).get("report") or {})
    except (OSError, ValueError, AttributeError, yaml.YAMLError) as e:
        logger.warning(f"Using the default percentiles and no goodput constraints: {path} cannot be read ({e}).")
        return ReportConfig()


def _mark_unchecked_token_counts(summary: ResponsesSummary, group: List[RequestLifecycleMetric]) -> None:
    """Set a token count mismatch counter that is 0 to None when the group has a response it could not check.

    With no tokenizer, summarize_requests compares only the responses that returned token ids
    with the server count. A 0 for the others would read as a check that passed. A count
    above 0 is kept: those mismatches were found.

    A response with no server token count is not one of the others: the run had nothing to
    compare it with either, and wrote 0.
    """
    streamed = [
        metric.info.response_metrics
        for metric in group
        if metric.error is None and isinstance(metric.info.response_metrics, StreamedResponseMetrics)
    ]
    for counter, has_tool_calls in (("token_count_mismatches", False), ("tool_token_count_mismatches", True)):
        unchecked = any(
            not r.token_ids_returned and server_reported_tokens(r.server_usage, SERVER_OUTPUT_TOKEN_KEYS) is not None
            for r in streamed
            if r.has_tool_calls == has_tool_calls
        )
        if unchecked and summary.successes[counter] == 0:
            summary.successes[counter] = None


def summarize_label_slices(
    metrics: List[RequestLifecycleMetric], label_keys: List[str], report_config: ReportConfig
) -> List[LabelSlice]:
    """One summary for each combination of values of label_keys, largest group first.

    Token times are used as the run wrote them: nothing is tokenized again. A group whose
    requests were all written without their request text reports no request size.
    """
    options = report_config.request_lifecycle
    slices: List[LabelSlice] = []
    for label_values, group in group_metrics_by_labels(metrics, label_keys).items():
        summary = summarize_requests(
            group,
            options.percentiles,
            goodput_config=report_config.goodput,
            use_server_output_tokens=options.use_server_output_tokens,
            max_error_messages=options.max_error_messages,
        )
        _mark_unchecked_token_counts(summary, group)
        if not any(metric.request_data for metric in group):
            # per_request_fields.request was off: the sizes are unknown, not 0.
            summary.successes["request_size_bytes"] = None
        slices.append((dict(zip(label_keys, label_values, strict=True)), summary))
    return sorted(slices, key=lambda labelled: labelled[1].load_summary["count"], reverse=True)


def _ms(seconds: Optional[float]) -> str:
    return "-" if seconds is None else f"{seconds * 1000.0:.1f}"


def print_label_slice_table(slices: List[LabelSlice]) -> None:
    """Print one row per group, for the first MAX_TABLE_ROWS groups."""
    has_goodput = any("goodput_metrics" in summary.successes for _, summary in slices)
    # The run's percentiles decide whether there is a P90 to show.
    has_p90 = any("p90" in (summary.successes.get("latency", {}).get("time_to_first_token") or {}) for _, summary in slices)
    headers = (
        ["Requests", "Error Rate", "Req/s", "TTFT Mean (ms)"]
        + (["TTFT P90 (ms)"] if has_p90 else [])
        + (["Goodput %"] if has_goodput else [])
    )

    table = Table(title="[bold magenta]Summary by Request Labels[/bold magenta]", show_header=True, header_style="bold cyan")
    # Label values come from trace attributes: fold long ones instead of cutting them off.
    table.add_column("Labels", justify="left", overflow="fold")
    for header in headers:
        table.add_column(header, justify="right")

    for labels, summary in slices[:MAX_TABLE_ROWS]:
        successes = summary.successes
        failed = summary.failures.get("count", 0)
        answered = successes.get("count", 0) + failed
        ttft = successes.get("latency", {}).get("time_to_first_token") or {}
        row = [
            # Escaped so a value such as "[red]" is printed, not read as markup.
            escape(", ".join(f"{key}={value}" for key, value in labels.items())),
            str(summary.load_summary["count"]),
            # A group with only cancelled requests has no error rate.
            f"{failed / answered * 100.0:0.1f}%" if answered else "-",
            f"{successes.get('throughput', {}).get('requests_per_sec', 0.0):.2f}",
            _ms(ttft.get("mean")),
        ]
        if has_p90:
            row.append(_ms(ttft.get("p90")))
        if has_goodput:
            goodput = successes.get("goodput_metrics", {}).get("goodput_percentage")
            row.append("-" if goodput is None else f"{goodput:.1f}")
        table.add_row(*row)

    console = Console()
    console.print(table)
    if len(slices) > MAX_TABLE_ROWS:
        console.print(f"... and {len(slices) - MAX_TABLE_ROWS} more groups (see {LABEL_SLICES_FILENAME})")


def analyze_label_slices(report_dirs: List[str], group_specs: List[str]) -> None:
    """Group each run's requests by label, print a table per grouping and write label_slices.json into the report directory.

    Every report directory is read and checked before anything is written. A directory given twice is grouped once.

    Raises:
        AnalysisOptionError: If a label group is empty, a per-request report cannot be read,
            a run has no request with one of the labels, or label_slices.json cannot be written.
    """
    groups = parse_label_groups(group_specs)
    # As paths, so "runs/a" and "runs/a/" are one directory.
    runs = [(report_path, load_per_request_metrics(report_path)) for report_path in dict.fromkeys(map(Path, report_dirs))]
    for report_path, metrics in runs:
        # A label no request carries would give one group holding the whole run, which reads
        # as a breakdown and is not one. Most often it is a typo.
        seen = {key for metric in metrics for key in metric.info.labels}
        unknown = sorted({key for group in groups for key in group} - seen)
        if unknown:
            raise AnalysisOptionError(
                f"No request in {report_path} has the label {', '.join(unknown)}. "
                f"Labels in this run: {', '.join(sorted(seen)) or 'none'}."
            )

    for report_path, metrics in runs:
        report_config = load_report_config(report_path)
        written = []
        for label_keys in groups:
            slices = summarize_label_slices(metrics, label_keys, report_config)
            print_label_slice_table(slices)
            written += [{"labels": labels, **summary.model_dump()} for labels, summary in slices]
        output_path = report_path / LABEL_SLICES_FILENAME
        try:
            with open(output_path, "w") as f:
                json.dump(written, f, indent=2)
        except OSError as e:
            raise AnalysisOptionError(f"{output_path} cannot be written: {e}") from e
        logger.info(f"Wrote {len(written)} label groups over {len(metrics)} requests to {output_path}")
