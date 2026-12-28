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

"""Tests for OpenTelemetry instrumentation."""

import base64
from multiprocessing.queues import SimpleQueue
from typing import TYPE_CHECKING, Any, Optional
from unittest.mock import MagicMock

import pytest

from inference_perf.client.modelserver import otel_instrumentation as otel_module
from inference_perf.client.modelserver.otel_instrumentation import (
    OTelInstrumentation,
    get_otel_instrumentation,
    summarize_media,
)
from inference_perf.utils.mp_context import MP_CONTEXT

if TYPE_CHECKING:
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter


def test_otel_instrumentation_init() -> None:
    """Test OTEL instrumentation initialization."""
    otel = OTelInstrumentation(service_name="test-service", enabled=True)
    assert otel.service_name == "test-service"
    # Should be enabled if packages are available, otherwise disabled
    assert isinstance(otel.enabled, bool)


def test_otel_instrumentation_disabled() -> None:
    """Test OTEL instrumentation when disabled."""
    otel = OTelInstrumentation(service_name="test-service", enabled=False)
    assert otel.service_name == "test-service"
    assert otel.enabled is False
    assert otel.tracer is None


def test_trace_llm_request_disabled() -> None:
    """Test tracing when OTEL is disabled."""
    otel = OTelInstrumentation(service_name="test-service", enabled=False)

    with otel.trace_llm_request(
        operation_name="chat.completions",
        model_name="test-model",
        request_data={"max_tokens": 100},
    ) as span:
        assert span is None


def test_record_response_metrics_disabled() -> None:
    """Test recording metrics when OTEL is disabled."""
    otel = OTelInstrumentation(service_name="test-service", enabled=False)

    # Should not raise an error
    otel.record_response_metrics(
        span=None,
        response_info={"prompt_tokens": 10, "completion_tokens": 20},
        error=None,
    )


# A deliberately truncated session. Expects status UNSET and the explicit truncation
# attribute, so trace-based error counts agree with the session report.
def test_end_session_span_marks_truncation_without_error_status() -> None:
    otel = OTelInstrumentation(enabled=True)
    pytest.importorskip("opentelemetry.sdk")
    exporter = _capture_spans(otel)
    span, _ = otel.start_session_span("truncated", None, None)

    otel.end_session_span(span, truncated=True)

    (finished,) = exporter.get_finished_spans()
    attributes = dict(finished.attributes or {})
    assert finished.status.status_code.name == "UNSET"
    assert attributes["inference_perf.session.truncated"] is True


# A session that failed during teardown. Expects an error status carrying the failure
# text and no deliberate-truncation marker.
def test_end_session_span_keeps_failure_status() -> None:
    otel = OTelInstrumentation(enabled=True)
    pytest.importorskip("opentelemetry.sdk")
    exporter = _capture_spans(otel)
    span, _ = otel.start_session_span("failed", None, None)

    otel.end_session_span(span, error="Session failed")

    (finished,) = exporter.get_finished_spans()
    attributes = dict(finished.attributes or {})
    assert finished.status.status_code.name == "ERROR"
    assert finished.status.description == "Session failed"
    assert "inference_perf.session.truncated" not in attributes


def test_get_otel_instrumentation() -> None:
    """Test getting global OTEL instrumentation instance."""
    otel1 = get_otel_instrumentation(service_name="test-service", enabled=True)
    otel2 = get_otel_instrumentation(service_name="test-service", enabled=True)

    # Should return the same instance
    assert otel1 is otel2


def test_trace_llm_request_with_data() -> None:
    """Test tracing with request data."""
    otel = OTelInstrumentation(service_name="test-service", enabled=True)

    request_data = {
        "max_tokens": 100,
        "temperature": 0.7,
        "top_p": 0.9,
        "stream": True,
    }

    with otel.trace_llm_request(
        operation_name="chat.completions",
        model_name="test-model",
        request_data=request_data,
    ) as span:
        # Span may be None if OTEL packages are not installed
        if span is not None:
            # If span exists, it should have the operation name set
            pass


def test_record_response_metrics_with_data() -> None:
    """Test recording response metrics with data."""
    otel = OTelInstrumentation(service_name="test-service", enabled=True)

    response_info = {
        "prompt_tokens": 50,
        "completion_tokens": 100,
        "time_to_first_token": 0.5,
        "time_per_output_token": 0.01,
        "total_latency": 1.5,
        "finish_reason": "stop",
        "response_id": "test-123",
    }

    with otel.trace_llm_request(
        operation_name="chat.completions",
        model_name="test-model",
    ) as span:
        # Should not raise an error
        otel.record_response_metrics(
            span=span,
            response_info=response_info,
            error=None,
        )


def test_record_response_metrics_with_error() -> None:
    """Test recording response metrics with error."""
    otel = OTelInstrumentation(service_name="test-service", enabled=True)

    with otel.trace_llm_request(
        operation_name="chat.completions",
        model_name="test-model",
    ) as span:
        # Should not raise an error
        otel.record_response_metrics(
            span=span,
            response_info=None,
            error="Connection timeout",
        )


# Hooks an in-memory exporter onto the tracer provider otel uses and returns it, so a test
# can read the spans that finished after this call. Skips when the otel extra is missing.
def _capture_spans(otel: OTelInstrumentation) -> "InMemorySpanExporter":
    pytest.importorskip("opentelemetry.sdk")
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    exporter = InMemorySpanExporter()
    otel._provider.add_span_processor(SimpleSpanProcessor(exporter))
    return exporter


# Only the two chat operations export a chat span. A plain completion and an unknown suffix use text_completion.
@pytest.mark.parametrize(
    ("operation", "expected"),
    [
        ("chat.completions", "chat"),
        ("chat.completions.batch", "chat"),
        ("completions", "text_completion"),
        ("chat.completions.other", "text_completion"),
    ],
)
def test_trace_llm_request_exports_request_type(operation: str, expected: str) -> None:
    otel = OTelInstrumentation(service_name="test-service", enabled=True)
    exporter = _capture_spans(otel)
    with otel.trace_llm_request(operation_name=operation, model_name="test-model"):
        pass

    (finished,) = exporter.get_finished_spans()
    assert dict(finished.attributes or {})["llm.request.type"] == expected


# A request cancelled at stage teardown, recorded with its error text and cancelled=True.
# Expects status UNSET, inference_perf.request.cancelled=True, and no error.message.
def test_record_response_metrics_cancelled_leaves_status_unset() -> None:
    otel = OTelInstrumentation(service_name="test-service", enabled=True)
    exporter = _capture_spans(otel)

    with otel.trace_llm_request(operation_name="chat.completions", model_name="test-model") as span:
        otel.record_response_metrics(span=span, error="Cancelled by the load generator", cancelled=True)

    (finished,) = exporter.get_finished_spans()
    attributes = dict(finished.attributes or {})
    assert finished.status.status_code.name == "UNSET"
    assert attributes["inference_perf.request.cancelled"] is True
    assert "error.message" not in attributes


# A request that failed with "Connection timeout". Expects status ERROR carrying that text,
# error.message set to it, and no cancelled marker.
def test_record_response_metrics_error_sets_error_status() -> None:
    otel = OTelInstrumentation(service_name="test-service", enabled=True)
    exporter = _capture_spans(otel)

    with otel.trace_llm_request(operation_name="chat.completions", model_name="test-model") as span:
        otel.record_response_metrics(span=span, error="Connection timeout")

    (finished,) = exporter.get_finished_spans()
    attributes = dict(finished.attributes or {})
    assert finished.status.status_code.name == "ERROR"
    assert finished.status.description == "Connection timeout"
    assert attributes["error.message"] == "Connection timeout"
    assert "inference_perf.request.cancelled" not in attributes


def test_summarize_media_replaces_inline_payloads_and_keeps_everything_else() -> None:
    """Spans carry a size and hash summary of each inline image or audio clip, never its bytes."""
    png = base64.b64encode(b"\x89PNG fake image bytes").decode()
    messages: list[dict[str, Any]] = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "hi"},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{png}"}},
            ],
        },
        {"role": "user", "content": [{"type": "input_audio", "input_audio": {"data": "AAAA", "format": "wav"}}]},
        {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}]},
    ]
    summary = summarize_media(messages)

    assert summary[0]["content"][1]["image_url"]["url"].startswith("data:image/png;base64,[21 bytes, sha256:")
    assert png not in str(summary)
    assert summary[0]["content"][0] == {"type": "text", "text": "hi"}
    assert summary[1]["content"][0]["input_audio"]["format"] == "wav"
    assert summary[1]["content"][0]["input_audio"]["data"].startswith("[3 bytes, sha256:")
    assert summary[2] == messages[2]
    assert messages[0]["content"][1]["image_url"]["url"].endswith(png)  # the request itself is untouched


# Runs in the worker: opens one span and reports whether it is recording.
def _span_records_in_worker(otel: OTelInstrumentation, result: "SimpleQueue[bool]") -> None:
    with otel.trace_llm_request(operation_name="completions", model_name="test-model") as span:
        result.put(span is not None and span.is_recording())


@pytest.mark.parametrize("otlp_endpoint", [None, "http://localhost:4317"])
# An enabled instance goes to a forkserver worker, once with the console exporter and once with OTLP.
# The worker reports True: the instance pickled and the worker built a live tracer of its own.
def test_enabled_instrumentation_traces_in_forkserver_worker(
    monkeypatch: pytest.MonkeyPatch, otlp_endpoint: Optional[str]
) -> None:
    pytest.importorskip("opentelemetry.sdk.trace")
    if otlp_endpoint is None:
        monkeypatch.delenv("OTEL_EXPORTER_OTLP_ENDPOINT", raising=False)
    else:
        monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", otlp_endpoint)
    otel = OTelInstrumentation(service_name="test-service", enabled=True)

    result: "SimpleQueue[bool]" = MP_CONTEXT.SimpleQueue()
    worker = MP_CONTEXT.Process(target=_span_records_in_worker, args=(otel, result))
    worker.start()
    worker.join(timeout=60)

    assert worker.exitcode == 0
    assert result.get() is True


# Starting a stage span when OTEL is disabled returns (None, None); ending with None is a no-op.
def test_stage_and_session_spans_noop_when_disabled() -> None:
    otel = OTelInstrumentation(service_name="test-service", enabled=False)

    assert otel.start_stage_span(stage_id=0, stage_info={"rate": 5.0}) == (None, None)
    assert otel.start_session_span(session_id="s1", session_info={"num_graph_events": 2}) == (None, None)
    otel.end_stage_span(None)
    otel.end_session_span(None)


# Stage -> session -> LLM request spans linked through propagated traceparent dicts share one
# trace_id and preserve parent span IDs, stage/session attributes, and OK/ERROR end statuses.
def test_stage_session_and_llm_span_hierarchy_and_attributes() -> None:
    pytest.importorskip("opentelemetry.sdk")
    otel = OTelInstrumentation(service_name="test-service", enabled=True)
    exporter = _capture_spans(otel)

    stage_span, stage_ctx = otel.start_stage_span(
        stage_id=2,
        stage_info={"num_sessions": 4, "duration": 30, "rate": 1.5, "concurrent_sessions": 2},
    )
    assert stage_span is not None and stage_ctx is not None
    assert "traceparent" in stage_ctx

    session_span, session_ctx = otel.start_session_span(
        session_id="sess-7",
        session_info={"num_graph_events": 3, "file_path": "/tmp/trace.json"},
        parent_context=stage_ctx,
    )
    assert session_span is not None and session_ctx is not None

    with otel.trace_llm_request(
        operation_name="completions",
        model_name="llama",
        parent_context=session_ctx,
    ) as llm_span:
        otel.record_response_metrics(
            span=llm_span,
            response_info={
                "prompt_tokens": 10,
                "completion_tokens": 5,
                "retry_wasted_sec": 0.25,
                "input_messages": '[{"role":"user","content":"hi"}]',
                "tool_definitions": '[{"name":"search"}]',
                "output_text": "hello",
                "output_message": '{"role":"assistant"}',
            },
        )

    otel.end_session_span(session_span)
    otel.end_stage_span(stage_span)

    spans = {s.name: s for s in exporter.get_finished_spans()}
    llm_fin = spans["llm.completions"]
    sess_fin = spans["session.sess-7"]
    stage_fin = spans["stage.2"]

    assert stage_fin.context is not None and sess_fin.context is not None and llm_fin.context is not None
    assert sess_fin.context.trace_id == stage_fin.context.trace_id
    assert llm_fin.context.trace_id == stage_fin.context.trace_id
    assert sess_fin.parent is not None and sess_fin.parent.span_id == stage_fin.context.span_id
    assert llm_fin.parent is not None and llm_fin.parent.span_id == sess_fin.context.span_id

    stage_attrs = dict(stage_fin.attributes or {})
    assert stage_attrs["stage.id"] == 2
    assert stage_attrs["stage.num_sessions"] == 4
    assert stage_attrs["stage.duration"] == 30
    assert stage_attrs["stage.rate"] == 1.5
    assert stage_attrs["stage.concurrent_sessions"] == 2
    assert stage_fin.status.status_code.name == "OK"

    sess_attrs = dict(sess_fin.attributes or {})
    assert sess_attrs["session.id"] == "sess-7"
    assert sess_attrs["session.num_events"] == 3
    assert sess_attrs["session.file_path"] == "/tmp/trace.json"
    assert sess_fin.status.status_code.name == "OK"

    llm_attrs = dict(llm_fin.attributes or {})
    assert llm_attrs["gen_ai.response.retry_wasted_sec"] == 0.25
    assert llm_attrs["gen_ai.input.messages"] == '[{"role":"user","content":"hi"}]'
    assert llm_attrs["gen_ai.tool.definitions"] == '[{"name":"search"}]'
    assert llm_attrs["gen_ai.output.text"] == "hello"
    assert llm_attrs["gen_ai.output.message"] == '{"role":"assistant"}'


# record_response_metrics records gen_ai.prompt when input_prompt is passed without input_messages.
def test_record_response_metrics_records_input_prompt() -> None:
    pytest.importorskip("opentelemetry.sdk")
    otel = OTelInstrumentation(service_name="test-service", enabled=True)
    exporter = _capture_spans(otel)

    with otel.trace_llm_request(operation_name="completions", model_name="llama") as span:
        otel.record_response_metrics(span=span, response_info={"input_prompt": "Once upon a time"})

    (finished,) = exporter.get_finished_spans()
    assert dict(finished.attributes or {})["gen_ai.prompt"] == "Once upon a time"


# end_stage_span records ERROR status when error is provided, and catches span.end failures cleanly.
def test_end_stage_and_session_span_error_and_exception_paths(caplog: pytest.LogCaptureFixture) -> None:
    pytest.importorskip("opentelemetry.sdk")
    otel = OTelInstrumentation(service_name="test-service", enabled=True)
    exporter = _capture_spans(otel)

    stage_span, _ = otel.start_stage_span(stage_id=9)
    otel.end_stage_span(stage_span, error="stage aborted")
    (finished,) = exporter.get_finished_spans()
    assert finished.status.status_code.name == "ERROR"
    assert finished.status.description == "stage aborted"

    broken_span = MagicMock()
    broken_span.set_status.side_effect = RuntimeError("span failure")
    with caplog.at_level("WARNING"):
        otel.end_stage_span(broken_span)
        otel.end_session_span(broken_span)
        otel.record_response_metrics(broken_span)

    assert "Failed to end stage span" in caplog.text
    assert "Failed to end session span" in caplog.text
    assert "Failed to record response metrics" in caplog.text


# An exception raised inside trace_llm_request marks the span ERROR, records the exception, and re-raises.
def test_trace_llm_request_records_exception_and_reraises() -> None:
    pytest.importorskip("opentelemetry.sdk")
    otel = OTelInstrumentation(service_name="test-service", enabled=True)
    exporter = _capture_spans(otel)

    with pytest.raises(RuntimeError, match="upstream boom"):
        with otel.trace_llm_request(operation_name="chat.completions", model_name="test-model"):
            raise RuntimeError("upstream boom")

    (finished,) = exporter.get_finished_spans()
    assert finished.status.status_code.name == "ERROR"
    assert finished.status.description == "RuntimeError: upstream boom"
    assert any(ev.name == "exception" for ev in finished.events)


# When TraceContextTextMapPropagator.extract raises, start_session_span and trace_llm_request warn and continue.
def test_parent_context_extraction_failure_logs_and_continues(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    pytest.importorskip("opentelemetry.sdk")
    otel = OTelInstrumentation(service_name="test-service", enabled=True)

    class _BadPropagator:
        # Simulates a propagator failure when reading a malformed parent context.
        def extract(self, carrier: dict[str, str]) -> object:
            raise ValueError("corrupt traceparent")

        # Accepts inject calls without modifying the carrier.
        def inject(self, carrier: dict[str, str], context: object = None) -> None:
            pass

    monkeypatch.setattr(otel_module, "TraceContextTextMapPropagator", _BadPropagator)
    with caplog.at_level("WARNING"):
        span, _ = otel.start_session_span("s-bad", parent_context={"traceparent": "bad"})
        otel.end_session_span(span)
        with otel.trace_llm_request("completions", "m", parent_context={"traceparent": "bad"}) as req_span:
            assert req_span is not None

    assert caplog.text.count("Failed to extract parent context: corrupt traceparent") == 2


# shutdown flushes and shuts down the provider, and logs a warning if the provider raises.
def test_shutdown_flushes_and_handles_provider_errors(caplog: pytest.LogCaptureFixture) -> None:
    otel = OTelInstrumentation(service_name="test-service", enabled=False)
    fake_provider = MagicMock()
    otel._provider = fake_provider

    otel.shutdown()
    fake_provider.force_flush.assert_called_once_with(timeout_millis=5000)
    fake_provider.shutdown.assert_called_once_with()

    fake_provider.force_flush.side_effect = RuntimeError("flush failed")
    with caplog.at_level("WARNING"):
        otel.shutdown()
    assert "Error during OTEL shutdown: flush failed" in caplog.text


# When OTEL_AVAILABLE is False, enabling OTelInstrumentation logs a warning and leaves it disabled.
def test_init_and_setup_when_otel_unavailable(monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    monkeypatch.setattr(otel_module, "OTEL_AVAILABLE", False)
    with caplog.at_level("WARNING"):
        otel = OTelInstrumentation(service_name="svc", enabled=True)
    otel._setup_tracer()

    assert otel.enabled is False
    assert otel.tracer is None
    assert "OpenTelemetry packages not installed" in caplog.text


# _setup_tracer configures OTLP when available and falls back to ConsoleSpanExporter if OTLP import fails.
def test_setup_tracer_otlp_success_and_import_fallback(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    pytest.importorskip("opentelemetry.sdk")
    import builtins
    import sys
    import types

    real_import = builtins.__import__
    captured_providers: list[object] = []

    monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://localhost:4317")
    monkeypatch.setattr("inference_perf.client.modelserver.otel_instrumentation.trace.get_tracer_provider", lambda: object())
    monkeypatch.setattr(
        "inference_perf.client.modelserver.otel_instrumentation.trace.set_tracer_provider", captured_providers.append
    )
    monkeypatch.setattr("inference_perf.client.modelserver.otel_instrumentation.trace.get_tracer", MagicMock())

    # First: fake OTLPSpanExporter import succeeds and attaches a BatchSpanProcessor.
    fake_exporter_cls = MagicMock()
    fake_mod = types.ModuleType("opentelemetry.exporter.otlp.proto.grpc.trace_exporter")
    monkeypatch.setattr(fake_mod, "OTLPSpanExporter", fake_exporter_cls, raising=False)
    monkeypatch.setitem(sys.modules, "opentelemetry.exporter.otlp.proto.grpc.trace_exporter", fake_mod)

    otel_ok = OTelInstrumentation(service_name="otlp-svc", enabled=True)
    fake_exporter_cls.assert_called_once_with(endpoint="http://localhost:4317", insecure=True)
    otel_ok.shutdown()

    # Second: OTLP import raises ImportError and falls back to ConsoleSpanExporter.
    from collections.abc import Mapping, Sequence

    monkeypatch.delitem(sys.modules, "opentelemetry.exporter.otlp.proto.grpc.trace_exporter", raising=False)

    # Intercepts the OTLP exporter import to simulate a missing grpc extra.
    def failing_import(
        name: str,
        globals_map: Mapping[str, object] | None = None,
        locals_map: Mapping[str, object] | None = None,
        fromlist: Sequence[str] = (),
        level: int = 0,
    ) -> types.ModuleType:
        if name == "opentelemetry.exporter.otlp.proto.grpc.trace_exporter":
            raise ImportError("no grpc exporter")
        return real_import(name, globals_map, locals_map, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", failing_import)
    with caplog.at_level("WARNING"):
        otel_fallback = OTelInstrumentation(service_name="fallback-svc", enabled=True)
    otel_fallback.shutdown()

    assert len(captured_providers) == 2
    assert "OTLP exporter not available" in caplog.text


# summarize_media returns scalar/non-container values unchanged.
def test_summarize_media_returns_scalars_unchanged() -> None:
    assert summarize_media("plain text") == "plain text"
    assert summarize_media(42) == 42
    assert summarize_media(None) is None
