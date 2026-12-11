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
from types import ModuleType, SimpleNamespace
from typing import Iterator
from unittest.mock import patch

import pytest

from inference_perf.config import Config, ModelServerClientConfig
from inference_perf.config.reportgen.config import ReportConfig, StackRecordReportConfig
from inference_perf.reportgen.stack_record import StackRecordCaptureAdapter, _load_capture_module


class _FakeRecord:
    def __init__(self, payload: dict[str, object]) -> None:
        self._payload = payload

    def model_dump(self, *, mode: str = "json", exclude_none: bool = True) -> dict[str, object]:
        return dict(self._payload)


def test_report_config_stack_record_is_disabled_by_default() -> None:
    cfg = ReportConfig()
    assert cfg.stack_record is None
    adapter = StackRecordCaptureAdapter(cfg.stack_record)
    assert not adapter.enabled
    adapter.start()
    adapter.checkpoint()
    assert adapter.finish() == []


def test_from_config_reads_report_and_server_settings() -> None:
    reader = object()
    cfg = Config(
        report=ReportConfig(stack_record=StackRecordReportConfig(enabled=True, scrub=False)),
        server=ModelServerClientConfig(base_url="http://vllm.local:8000", model_name="test-model"),
    )
    adapter = StackRecordCaptureAdapter.from_config(cfg, reader=reader)
    assert adapter.enabled
    assert adapter.record is None
    assert adapter.raw_record is None


def test_load_capture_module_success_and_missing_dependency() -> None:
    sentinel = ModuleType("fake_stack_record")
    with patch("inference_perf.reportgen.stack_record.importlib.import_module", return_value=sentinel):
        assert _load_capture_module() is sentinel

    with (
        patch("inference_perf.reportgen.stack_record.importlib.import_module", side_effect=ImportError("missing")),
        pytest.raises(RuntimeError, match="llmd-benchmark-report"),
    ):
        _load_capture_module()


def test_capture_uses_server_base_url_and_autodiscovers_namespaces() -> None:
    captured_kwargs: dict[str, object] = {}
    checkpoints = 0
    fake_rec = _FakeRecord({"kind": "stack-record", "version": "0.2.3", "anonymized": True})

    class _FakeSession:
        record = fake_rec

        def checkpoint(self) -> None:
            nonlocal checkpoints
            checkpoints += 1

    @contextmanager
    def _fake_capture(**kwargs: object) -> Iterator[_FakeSession]:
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
        "target_url": "http://vllm.serving.svc.cluster.local:8000",
        "enable_watch": True,
        "scrub": True,
    }
    assert adapter.record is fake_rec
    assert adapter.raw_record is None
    assert [r.get_filename() for r in reports] == ["stack-record.json"]
    assert reports[0].contents["kind"] == "stack-record"


def test_scrub_false_exposes_raw_record_and_forwards_reader() -> None:
    captured_kwargs: dict[str, object] = {}
    fake_rec = _FakeRecord({"kind": "stack-record", "version": "0.2.3", "anonymized": False})
    fake_reader = object()

    @contextmanager
    def _fake_capture(**kwargs: object) -> Iterator[SimpleNamespace]:
        captured_kwargs.update(kwargs)
        yield SimpleNamespace(record=fake_rec, checkpoint=lambda: None)

    cfg = StackRecordReportConfig(enabled=True, scrub=False)
    adapter = StackRecordCaptureAdapter(cfg, target_url="https://model.example.com/v1", reader=fake_reader)

    with patch(
        "inference_perf.reportgen.stack_record._load_capture_module",
        return_value=SimpleNamespace(capture=_fake_capture),
    ):
        adapter.start()
        reports = adapter.finish()

    assert captured_kwargs["target_url"] == "https://model.example.com/v1"
    assert captured_kwargs["scrub"] is False
    assert captured_kwargs["reader"] is fake_reader
    assert adapter.raw_record is fake_rec
    assert [r.get_filename() for r in reports] == ["stack-record.json"]


def test_capture_errors_are_best_effort_and_do_not_fail_run() -> None:
    def _boom(**_kwargs: object) -> object:
        raise RuntimeError("cluster unreachable")

    with patch(
        "inference_perf.reportgen.stack_record._load_capture_module",
        return_value=SimpleNamespace(capture=_boom),
    ):
        adapter = StackRecordCaptureAdapter(StackRecordReportConfig(enabled=True), target_url="http://vllm:8000")
        adapter.start()
        assert adapter.finish() == []


def test_checkpoint_exit_errors_and_none_record_are_best_effort() -> None:
    class _FailingCheckpointSession:
        record = None

        def checkpoint(self) -> None:
            raise RuntimeError("checkpoint boom")

    @contextmanager
    def _none_record_capture(**_kwargs: object) -> Iterator[_FailingCheckpointSession]:
        yield _FailingCheckpointSession()

    with patch(
        "inference_perf.reportgen.stack_record._load_capture_module",
        return_value=SimpleNamespace(capture=_none_record_capture),
    ):
        adapter = StackRecordCaptureAdapter(StackRecordReportConfig(enabled=True))
        adapter.start()
        adapter.checkpoint()
        assert adapter.finish() == []

    class _FailingExitCtx:
        def __enter__(self) -> SimpleNamespace:
            return SimpleNamespace(record=None, checkpoint=lambda: None)

        def __exit__(self, _exc_type: object, _exc: object, _tb: object) -> None:
            raise RuntimeError("exit boom")

    with patch(
        "inference_perf.reportgen.stack_record._load_capture_module",
        return_value=SimpleNamespace(capture=lambda **_kwargs: _FailingExitCtx()),
    ):
        adapter = StackRecordCaptureAdapter(StackRecordReportConfig(enabled=True))
        adapter.start()
        assert adapter.finish() == []
