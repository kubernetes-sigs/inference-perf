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

"""Unit tests for the minimal StackRecord caller adapter in inference-perf."""

from __future__ import annotations

from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any, Iterator
from unittest.mock import patch

from inference_perf.config.reportgen.config import ReportConfig, StackRecordReportConfig
from inference_perf.reportgen.stack_record import StackRecordCaptureAdapter


class _FakeRecord:
    def __init__(self, payload: dict[str, Any]) -> None:
        self._payload = payload

    def model_dump(self, mode: str = "json", exclude_none: bool = True) -> dict[str, Any]:
        return dict(self._payload)


def test_report_config_stack_record_is_disabled_by_default() -> None:
    cfg = ReportConfig()
    assert cfg.stack_record is None
    adapter = StackRecordCaptureAdapter(cfg.stack_record)
    assert not adapter.enabled
    adapter.start()
    adapter.checkpoint()
    assert adapter.finish() == []


def test_capture_uses_server_base_url_and_autodiscovers_namespaces() -> None:
    captured_kwargs: dict[str, Any] = {}
    checkpoints = 0
    fake_rec = _FakeRecord({"kind": "stack-record", "version": "0.2.3", "anonymized": True})

    class _FakeSession:
        record = fake_rec

        def checkpoint(self) -> None:
            nonlocal checkpoints
            checkpoints += 1

    @contextmanager
    def _fake_capture(**kwargs: Any) -> Iterator[_FakeSession]:
        captured_kwargs.update(kwargs)
        yield _FakeSession()

    cfg = StackRecordReportConfig(enabled=True)
    adapter = StackRecordCaptureAdapter(cfg, target_url="http://vllm.serving.svc.cluster.local:8000")

    with patch(
        "inference_perf.reportgen.stack_record._load_capture_module",
        return_value=SimpleNamespace(capture=_fake_capture),
    ):
        adapter.start()
        adapter.checkpoint()
        reports = adapter.finish()

    assert checkpoints == 1
    assert captured_kwargs == {
        "namespaces": None,
        "target_ref": None,
        "target_url": "http://vllm.serving.svc.cluster.local:8000",
        "enable_watch": True,
        "scrub": True,
    }
    assert [r.get_filename() for r in reports] == ["stack-record.json"]
    assert reports[0].contents["kind"] == "stack-record"


def test_target_ref_overrides_url_and_scrub_false_exposes_raw_record() -> None:
    captured_kwargs: dict[str, Any] = {}
    fake_rec = _FakeRecord({"kind": "stack-record", "version": "0.2.3", "anonymized": False})

    @contextmanager
    def _fake_capture(**kwargs: Any) -> Iterator[Any]:
        captured_kwargs.update(kwargs)
        yield SimpleNamespace(record=fake_rec, checkpoint=lambda: None)

    cfg = StackRecordReportConfig(enabled=True, scrub=False, target_ref="InferencePool/serving/pool")
    adapter = StackRecordCaptureAdapter(cfg, target_url="http://localhost:8000")

    with patch(
        "inference_perf.reportgen.stack_record._load_capture_module",
        return_value=SimpleNamespace(capture=_fake_capture),
    ):
        adapter.start()
        reports = adapter.finish()

    assert captured_kwargs["target_ref"] == "InferencePool/serving/pool"
    assert captured_kwargs["target_url"] is None
    assert captured_kwargs["scrub"] is False
    assert adapter.raw_record is fake_rec
    assert [r.get_filename() for r in reports] == ["stack-record.json"]


def test_capture_errors_are_best_effort_and_do_not_fail_run() -> None:
    def _boom(**_kwargs: Any) -> Any:
        raise RuntimeError("cluster unreachable")

    with patch(
        "inference_perf.reportgen.stack_record._load_capture_module",
        return_value=SimpleNamespace(capture=_boom),
    ):
        adapter = StackRecordCaptureAdapter(StackRecordReportConfig(enabled=True), target_url="http://vllm:8000")
        adapter.start()
        assert adapter.finish() == []
