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
"""Validation of the emitted BR0.2 partial reports.

Four contracts are enforced per ``inference-perf.partial.stage_<n>.yaml``:

1. **Schema**: the partial must validate as a ``BenchmarkReportV021`` document
   on its own (required fields populated, optional sections absent).
2. **Mergeability**: no ``None`` values anywhere — a downstream composer's
   deep-merge must never see an inference-perf ``null`` clobber real data.
3. **Agreement**: the BR aggregate and the native per-stage lifecycle report
   are two projections of the same request metrics through two code paths
   (``br/v0_2/adapter.py`` vs ``reportgen/base.py``). Any disagreement is
   #564-family drift: one of the paths changed and the other did not.
4. **Self-consistency**: ``run.time.duration`` must match the window its own
   ``start`` and ``end`` describe. It is deliberately not checked against the
   lifecycle report's ``benchmark_time_seconds``, which measures a different
   window; see :meth:`BrPartialValidator._check_run_time`.
"""

from __future__ import annotations

import datetime
import re
from typing import Any, Dict, List, Optional, Sequence

from inference_perf.reportgen.validation import (
    Check,
    Finding,
    ReportSet,
    ReportSetValidator,
    Severity,
    StopValidation,
    approx_eq,
    distribution_findings,
    get_path,
    is_number,
)

from .schema import VERSION, BenchmarkReportV021

_ISO_DURATION_RE = re.compile(r"^PT(\d+(?:\.\d+)?)S$")

# run.time.duration is serialized as PT<seconds>S rounded to milliseconds, so
# it can sit up to half a millisecond off the start/end span it was derived
# from. This tolerance covers that rounding and nothing else.
_DURATION_ABS_TOL = 1e-3

# (path into the BR aggregate, path into the stage lifecycle file)
_AGREEMENT_PATHS: List[tuple[tuple[str, ...], tuple[str, ...]]] = [
    (("requests", "total"), ("load_summary", "count")),
    (("requests", "failures"), ("failures", "count")),
    (("requests", "incomplete"), ("cancelled", "count")),
    # Video pixels cannot be compared directly: BR sums frames, native is per-frame.
    (("requests", "request_size", "mean"), ("successes", "request_size_bytes", "mean")),
    (("requests", "response_size", "mean"), ("successes", "response_size_bytes", "mean")),
    (("throughput", "image_rate", "mean"), ("successes", "throughput", "images_per_sec")),
    (("throughput", "video_rate", "mean"), ("successes", "throughput", "videos_per_sec")),
    (("throughput", "audio_rate", "mean"), ("successes", "throughput", "audios_per_sec")),
    (("requests", "multimodal", "image", "count", "mean"), ("successes", "image", "count", "mean")),
    (("requests", "multimodal", "image", "filesize", "mean"), ("successes", "image", "bytes", "mean")),
    (("requests", "multimodal", "image", "pixels", "mean"), ("successes", "image", "pixels", "mean")),
    (("requests", "multimodal", "image", "aspect_ratio", "mean"), ("successes", "image", "aspect_ratio", "mean")),
    (("requests", "multimodal", "video", "count", "mean"), ("successes", "video", "count", "mean")),
    (("requests", "multimodal", "video", "filesize", "mean"), ("successes", "video", "bytes", "mean")),
    (("requests", "multimodal", "video", "aspect_ratio", "mean"), ("successes", "video", "aspect_ratio", "mean")),
    (("requests", "multimodal", "video", "frames", "mean"), ("successes", "video", "frames", "mean")),
    (("requests", "multimodal", "video", "duration", "mean"), ("successes", "video", "seconds", "mean")),
    (("requests", "multimodal", "audio", "count", "mean"), ("successes", "audio", "count", "mean")),
    (("requests", "multimodal", "audio", "filesize", "mean"), ("successes", "audio", "bytes", "mean")),
    (("requests", "multimodal", "audio", "duration", "mean"), ("successes", "audio", "seconds", "mean")),
    (("latency", "request_latency", "mean"), ("successes", "latency", "request_latency", "mean")),
    (("latency", "request_latency", "min"), ("successes", "latency", "request_latency", "min")),
    (("latency", "request_latency", "max"), ("successes", "latency", "request_latency", "max")),
    (("latency", "request_latency", "p50"), ("successes", "latency", "request_latency", "median")),
    (("latency", "time_to_first_token", "mean"), ("successes", "latency", "time_to_first_token", "mean")),
    (("latency", "inter_token_latency", "mean"), ("successes", "latency", "inter_token_latency", "mean")),
    (
        ("latency", "normalized_time_per_output_token", "mean"),
        ("successes", "latency", "normalized_time_per_output_token", "mean"),
    ),
    (("throughput", "request_rate", "mean"), ("successes", "throughput", "requests_per_sec")),
    (("throughput", "input_token_rate", "mean"), ("successes", "throughput", "input_tokens_per_sec")),
    (("throughput", "output_token_rate", "mean"), ("successes", "throughput", "output_tokens_per_sec")),
    (("throughput", "total_token_rate", "mean"), ("successes", "throughput", "total_tokens_per_sec")),
]
# Response media is reported with the fields of request media: output_multimodal against
# output_<modality>, and output_<modality>_rate against output_<modality>s_per_sec.
_AGREEMENT_PATHS += [
    (("requests", "output_multimodal", *br[2:]), ("successes", f"output_{native[1]}", *native[2:]))
    for br, native in _AGREEMENT_PATHS
    if br[:2] == ("requests", "multimodal")
] + [
    (("throughput", f"output_{br[1]}", "mean"), ("successes", "throughput", f"output_{native[2]}"))
    for br, native in _AGREEMENT_PATHS
    if br[0] == "throughput" and br[1] in ("image_rate", "video_rate", "audio_rate")
]


def _partial_filename(stage_id: int) -> str:
    return f"inference-perf.partial.stage_{stage_id}.yaml"


def _find_nulls(node: Any, path: str = "") -> List[str]:
    paths: List[str] = []
    if node is None:
        return [path or "<root>"]
    if isinstance(node, dict):
        for key, value in node.items():
            paths.extend(_find_nulls(value, f"{path}.{key}" if path else str(key)))
    elif isinstance(node, list):
        for i, item in enumerate(node):
            paths.extend(_find_nulls(item, f"{path}[{i}]"))
    return paths


class BrPartialValidator(ReportSetValidator):
    name = "br_partial"

    def covers(self, reports: ReportSet) -> List[str]:
        return [_partial_filename(stage_id) for stage_id in sorted(reports.br_partial_files())]

    def checks(self) -> Sequence[Check]:
        return [
            self._check_schema,
            self._check_version,
            self._check_nulls,
            self._check_distributions,
            self._check_run_time,
            self._check_lifecycle_agreement,
        ]

    def _schema_valid(self, reports: ReportSet) -> Dict[int, Any]:
        """Partials that validate against the schema; the rest are skipped."""
        valid: Dict[int, Any] = {}
        for stage_id, contents in reports.br_partial_files().items():
            try:
                BenchmarkReportV021.model_validate(contents)
            except Exception:
                continue
            valid[stage_id] = contents
        return valid

    def _check_schema(self, reports: ReportSet) -> List[Finding]:
        partials = reports.br_partial_files()
        if not partials:
            raise StopValidation()
        findings: List[Finding] = []
        for stage_id, contents in sorted(partials.items()):
            try:
                BenchmarkReportV021.model_validate(contents)
            except Exception as exc:
                findings.append(
                    Finding(
                        check=f"{self.name}.schema",
                        severity=Severity.ERROR,
                        message=f"does not validate as a BR {VERSION} document: {exc}",
                        report=_partial_filename(stage_id),
                    )
                )
        return findings

    def _check_version(self, reports: ReportSet) -> List[Finding]:
        # Runs over every partial, not just schema-valid ones: a wrong version
        # literal can itself be the schema failure, and it should still be
        # named explicitly.
        findings: List[Finding] = []
        for stage_id, contents in sorted(reports.br_partial_files().items()):
            version = get_path(contents, "version")
            if version != VERSION:
                findings.append(
                    Finding(
                        check=f"{self.name}.version",
                        severity=Severity.ERROR,
                        message=f"declares version {version!r}, expected {VERSION!r}",
                        report=_partial_filename(stage_id),
                    )
                )
        return findings

    def _check_nulls(self, reports: ReportSet) -> List[Finding]:
        """The merge contract: a partial must never carry a null value."""
        findings: List[Finding] = []
        for stage_id, contents in sorted(reports.br_partial_files().items()):
            null_paths = _find_nulls(contents)
            if null_paths:
                sample = ", ".join(null_paths[:5])
                findings.append(
                    Finding(
                        check=f"{self.name}.nulls",
                        severity=Severity.ERROR,
                        message=f"{len(null_paths)} null value(s) would clobber composer data on merge: {sample}",
                        report=_partial_filename(stage_id),
                    )
                )
        return findings

    def _check_distributions(self, reports: ReportSet) -> List[Finding]:
        findings: List[Finding] = []
        for stage_id, contents in sorted(self._schema_valid(reports).items()):
            # results only: scenario.load.native.config echoes the run config, where a field the run does not use (the
            # default mean of a uniform length) need not lie within [min, max].
            findings += distribution_findings(
                _partial_filename(stage_id),
                {"results": contents.get("results")},
                f"{self.name}.distributions",
                negative_ok_substrings=(),
            )
        return findings

    def _check_run_time(self, reports: ReportSet) -> List[Finding]:
        """run.time must be internally consistent: end - start == duration.

        Deliberately not a comparison against the stage lifecycle report's
        ``benchmark_time_seconds``. The two are different windows: ``run.time``
        is the stage's offered-load window from ``StageRuntimeInfo``, which
        closes before teardown, while ``benchmark_time_seconds`` runs from the
        earliest start to the latest end of non-cancelled requests (successful
        and failed) and so includes the requests that finish draining during
        teardown. They differ by the dispatch lead
        at the front and the teardown overhang at the back, routinely by far
        more than the serialization tolerance, so equality is not an invariant
        and asserting it would fail ordinary runs. Comparing the two windows
        like-for-like needs the stage window in the lifecycle report, which it
        does not carry today.
        """
        findings: List[Finding] = []
        for stage_id, contents in sorted(self._schema_valid(reports).items()):
            run_time = get_path(contents, "run", "time")
            if not isinstance(run_time, dict):
                continue
            duration = _parse_iso_duration(run_time.get("duration"))
            span = _timestamp_span(run_time.get("start"), run_time.get("end"))
            if duration is None or span is None:
                continue
            if abs(duration - span) > _DURATION_ABS_TOL:
                findings.append(
                    Finding(
                        check=f"{self.name}.run_time",
                        severity=Severity.ERROR,
                        message=f"run.time.duration ({duration}s) disagrees with its own start/end window ({span}s)",
                        report=_partial_filename(stage_id),
                    )
                )
        return findings

    def _check_lifecycle_agreement(self, reports: ReportSet) -> List[Finding]:
        """The BR aggregate must agree with the native per-stage report."""
        findings: List[Finding] = []
        stage_files = reports.stage_lifecycle_files()
        for stage_id, contents in sorted(self._schema_valid(reports).items()):
            stage = stage_files.get(stage_id)
            if not isinstance(stage, dict):
                continue
            aggregate = get_path(contents, "results", "request_performance", "aggregate")
            if not isinstance(aggregate, dict):
                continue
            for br_path, stage_path in _AGREEMENT_PATHS:
                br_value = get_path(aggregate, *br_path)
                stage_value = get_path(stage, *stage_path)
                if not (is_number(br_value) and is_number(stage_value)):
                    continue
                if not approx_eq(float(br_value), float(stage_value)):
                    findings.append(
                        Finding(
                            check=f"{self.name}.lifecycle_agreement",
                            severity=Severity.ERROR,
                            message=f"aggregate.{'.'.join(br_path)} ({br_value}) disagrees with the stage "
                            f"lifecycle {'.'.join(stage_path)} ({stage_value}) — the BR adapter and the "
                            "native report math have drifted apart",
                            report=_partial_filename(stage_id),
                        )
                    )
        return findings


def _parse_iso_duration(value: Any) -> Optional[float]:
    if not isinstance(value, str):
        return None
    match = _ISO_DURATION_RE.match(value)
    return float(match.group(1)) if match else None


def _timestamp_span(start: Any, end: Any) -> Optional[float]:
    """Seconds from ``start`` to ``end``, or ``None`` if either is unusable."""
    start_dt = _parse_timestamp(start)
    end_dt = _parse_timestamp(end)
    if start_dt is None or end_dt is None:
        return None
    return (end_dt - start_dt).total_seconds()


def _parse_timestamp(value: Any) -> Optional[datetime.datetime]:
    """One ISO-8601 timestamp as a timezone-aware UTC datetime.

    YAML resolves an unquoted timestamp to a ``datetime`` on its own, so a
    partial read back from disk can carry either shape.
    """
    if isinstance(value, datetime.datetime):
        parsed = value
    elif isinstance(value, str):
        try:
            parsed = datetime.datetime.fromisoformat(value)
        except ValueError:
            return None
    else:
        return None
    return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=datetime.timezone.utc)
