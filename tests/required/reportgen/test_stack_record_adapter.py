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

"""Unit tests for the thin StackRecord caller adapter in inference-perf."""

from __future__ import annotations

from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any, Iterator
from unittest.mock import patch

import pytest
from inference_perf.config.reportgen.config import ReportConfig, StackRecordReportConfig
from inference_perf.reportgen.stack_record import StackRecordCaptureAdapter


class _FakeRecord:
    def __init__(self, payload: dict[str, Any]) -> None:
        self._payload = payload

    def model_dump(self, mode: str = "json", exclude_none: bool = True) -> dict[str, Any]:
        return dict(self._payload)


class _FakeComponent:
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


def test_k8s_capture_emits_stack_record_and_optional_br0_2_projection() -> None:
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

    fake_mod = SimpleNamespace(capture=_fake_capture)
    fake_proj = lambda _rec: [_FakeComponent({"metadata": {"label": "vllm-replica"}})]  # noqa: E731

    cfg = StackRecordReportConfig(
        enabled=True,
        namespaces=["serving"],
        target_ref="InferencePool/serving/qwen3-pool",
        emit_br0_2_projection=True,
    )
    adapter = StackRecordCaptureAdapter(cfg, default_target_url="http://gateway:8000")

    with (
        patch("inference_perf.reportgen.stack_record._load_capture_module", return_value=fake_mod),
        patch("inference_perf.reportgen.stack_record._load_projector", return_value=fake_proj),
    ):
        adapter.start()
        adapter.checkpoint()
        reports = adapter.finish()

    assert checkpoints == 1
    assert captured_kwargs["namespaces"] == ["serving"]
    assert captured_kwargs["target_ref"] == "InferencePool/serving/qwen3-pool"
    assert captured_kwargs["target_url"] is None
    assert captured_kwargs["scrub"] is True

    by_name = {r.get_filename(): r for r in reports}
    assert set(by_name) == {"stack-record.json", "stack-record.br0_2.yaml"}
    assert by_name["stack-record.json"].contents["kind"] == "stack-record"
    assert by_name["stack-record.br0_2.yaml"].contents["scenario"]["stack"][0]["metadata"]["label"] == "vllm-replica"


def test_docker_capture_and_default_error_isolation() -> None:
    captured_kwargs: dict[str, Any] = {}
    fake_rec = _FakeRecord({"kind": "stack-record", "version": "0.2.3", "docker": {"observations": []}})

    @contextmanager
    def _fake_capture_docker(**kwargs: Any) -> Iterator[Any]:
        captured_kwargs.update(kwargs)
        yield SimpleNamespace(record=fake_rec, checkpoint=lambda: None)

    cfg = StackRecordReportConfig(enabled=True, platform="docker", target_containers=["vllm-0"], scrub=False)
    adapter = StackRecordCaptureAdapter(cfg)
    with patch(
        "inference_perf.reportgen.stack_record._load_capture_module",
        return_value=SimpleNamespace(capture_docker=_fake_capture_docker),
    ):
        adapter.start()
        reports = adapter.finish()

    assert captured_kwargs == {"target_containers": ["vllm-0"], "scrub": False}
    assert adapter.raw_record is fake_rec
    assert [r.get_filename() for r in reports] == ["stack-record.json"]


def test_capture_error_isolated_by_default_and_raised_when_configured() -> None:
    def _boom(**_kwargs: Any) -> Any:
        raise RuntimeError("cluster unreachable")

    fake_mod = SimpleNamespace(capture=_boom)
    with patch("inference_perf.reportgen.stack_record._load_capture_module", return_value=fake_mod):
        soft = StackRecordCaptureAdapter(StackRecordReportConfig(enabled=True, fail_on_error=False))
        soft.start()
        assert soft.finish() == []

        strict = StackRecordCaptureAdapter(StackRecordReportConfig(enabled=True, fail_on_error=True))
        with pytest.raises(RuntimeError, match="cluster unreachable"):
            strict.start()
