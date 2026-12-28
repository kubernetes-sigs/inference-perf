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
"""Server readiness wait before the run contacts the server (#979).

With wait_for=ready, the client polls the profile's route before model detection.
On 404 it switches to the profile's fallback if present, otherwise the wait ends.
A 401 or 403 fails at once (#1034). All probes share one readiness deadline.
"""

import logging
import socket
from typing import Any, List, Optional, Type
from unittest.mock import MagicMock, patch

import pytest
import requests

from backend_client_suite import BASE_URI, MODEL, FakeUnaryResponse, StubTokenizer, make_session, recorded_metric
from inference_perf.apis import CompletionAPIData
from inference_perf.client.modelserver.openai_client import (
    _READINESS_PROBE_TIMEOUT_SEC,
    openAIModelServerClient,
)
from inference_perf.client.modelserver.sglang_client import SGlangModelServerClient
from inference_perf.client.modelserver.tgi_client import TGImodelServerClient
from inference_perf.client.modelserver.vllm_client import vLLMModelServerClient
from inference_perf.config import APIConfig, APIType, CustomTokenizerConfig, MultiLoRAConfig, WaitFor

HEALTH_URL = f"{BASE_URI}/health"
READY_URL = f"{BASE_URI}/ready"
MODELS_URL = f"{BASE_URI}/v1/models"


# A clock that records sleeps and lets a fake request advance time without sleeping.
class FakeClock:
    # Starts at t=0 with no sleeps recorded.
    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: List[float] = []

    # Returns the current fake time, e.g. 0.0 before any sleep.
    def monotonic(self) -> float:
        return self.now

    # sleep(1.0) at t=2.0 -> t=3.0, and 1.0 appended to sleeps.
    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


# status 200 -> a response whose status_code is 200 and whose json() is `body`.
def _response(status: int, body: Optional[Any] = None) -> MagicMock:
    response = MagicMock()
    response.status_code = status
    response.json.return_value = body
    return response


# vLLM client, model_name=MODEL, readiness budget 10 s -> constructed with requests.get and the clock faked.
def _build(
    mock_get: MagicMock,
    clock: FakeClock,
    client_cls: Type[openAIModelServerClient] = vLLMModelServerClient,
    model_name: Optional[str] = MODEL,
    timeout_sec: float = 10.0,
    headers: Optional[dict[str, str]] = None,
    uri: str = BASE_URI,
    **kwargs: Any,
) -> openAIModelServerClient:
    with (
        patch("inference_perf.client.modelserver.openai_client.CustomTokenizer", StubTokenizer),
        patch("inference_perf.client.modelserver.openai_client.requests.get", mock_get),
        patch("inference_perf.client.modelserver.openai_client.time", clock),
        patch.object(client_cls, "readiness_timeout_sec", timeout_sec),
    ):
        return client_cls(
            metrics_collector=MagicMock(),
            api_config=APIConfig(type=APIType.Completion, streaming=False, headers=headers),
            uri=uri,
            model_name=model_name,
            tokenizer_config=None,
            max_tcp_connections=4,
            additional_filters=[],
            **kwargs,
        )


# vLLM probes /health, SGLang probes /ready, and TGI uses the default /v1/models.
def test_readiness_route_per_profile() -> None:
    assert vLLMModelServerClient.readiness_route == "/health"
    assert SGlangModelServerClient.readiness_route == "/ready"
    assert TGImodelServerClient.readiness_route is None


# Every profile inherits the 600 s budget; a profile that boots slower overrides the class attribute.
def test_readiness_budget_is_a_class_attribute() -> None:
    assert openAIModelServerClient.readiness_timeout_sec == 600.0
    assert vLLMModelServerClient.readiness_timeout_sec == 600.0
    assert SGlangModelServerClient.readiness_timeout_sec == 600.0


# A pinned model name no longer skips the wait: construction still probes /health once.
def test_pinned_model_name_still_waits() -> None:
    mock_get = MagicMock(return_value=_response(200))
    _build(mock_get, FakeClock())
    mock_get.assert_called_once()
    assert mock_get.call_args.args == (HEALTH_URL,)


# /health answers 503, then refuses the connection, then 200 -> three probes, two 1 s sleeps, construction succeeds.
def test_polls_until_health_answers_200() -> None:
    mock_get = MagicMock(
        side_effect=[_response(503), requests.ConnectionError("connection refused"), _response(200)],
    )
    clock = FakeClock()
    _build(mock_get, clock)
    assert mock_get.call_count == 3
    assert clock.sleeps == [1.0, 1.0]
    for call in mock_get.call_args_list:
        assert call.args == (HEALTH_URL,)
        assert call.kwargs["headers"] == {"Content-Type": "application/json"}
        assert call.kwargs["timeout"] == _READINESS_PROBE_TIMEOUT_SEC
        assert call.kwargs["cert"] is None


# api_key "k", cert and key paths set -> the probe carries "Authorization: Bearer k" and the client certificate.
def test_probe_sends_auth_header_and_client_certificate() -> None:
    mock_get = MagicMock(return_value=_response(200))
    _build(mock_get, FakeClock(), api_key="k", cert_path="/tmp/c.crt", key_path="/tmp/c.key")
    mock_get.assert_called_once()
    assert mock_get.call_args.kwargs["headers"]["Authorization"] == "Bearer k"
    assert mock_get.call_args.kwargs["cert"] == ("/tmp/c.crt", "/tmp/c.key")


# /health answers 503 forever, budget 3 s -> raises at t=3 naming the URL and "HTTP 503".
def test_deadline_raises_with_last_status() -> None:
    mock_get = MagicMock(return_value=_response(503))
    clock = FakeClock()
    with pytest.raises(Exception, match=rf"{HEALTH_URL} did not answer 200 within 3.0s \(last: HTTP 503\)"):
        _build(mock_get, clock, timeout_sec=3.0)
    assert clock.now == 3.0
    assert mock_get.call_count == 3


# Budget 2.5 s -> no probe waits past the deadline: the third probe gets timeout 0.5, the last sleep 0.5.
def test_probe_and_sleep_never_overrun_the_deadline() -> None:
    mock_get = MagicMock(side_effect=requests.ConnectionError("connection refused"))
    clock = FakeClock()
    with pytest.raises(Exception, match=r"last: ConnectionError: connection refused"):
        _build(mock_get, clock, timeout_sec=2.5)
    assert [call.kwargs["timeout"] for call in mock_get.call_args_list] == [2.5, 1.5, 0.5]
    assert clock.sleeps == [1.0, 1.0, 0.5]


# model_name unset -> /health is polled to 200 first, then /v1/models is probed for the model id.
def test_waits_before_model_auto_detection() -> None:
    mock_get = MagicMock(
        side_effect=[_response(503), _response(200), _response(200, {"data": [{"id": MODEL}]})],
    )
    client = _build(mock_get, FakeClock(), model_name=None)
    assert [call.args[0] for call in mock_get.call_args_list] == [HEALTH_URL, HEALTH_URL, MODELS_URL]
    assert client.model_name == MODEL


# TGI has no readiness route. A 200 from /v1/models ends the wait after one probe.
def test_profile_without_route_probes_models(caplog: pytest.LogCaptureFixture) -> None:
    mock_get = MagicMock(return_value=_response(200))
    _build(mock_get, FakeClock(), client_cls=TGImodelServerClient)
    mock_get.assert_called_once()
    assert mock_get.call_args.args == (MODELS_URL,)
    assert "does not serve" not in caplog.text


# A pinned SGLang model still waits through a 503 on /ready. A 200 starts the run without a model lookup.
def test_sglang_waits_for_ready() -> None:
    mock_get = MagicMock(side_effect=[_response(503), _response(200)])
    clock = FakeClock()
    _build(mock_get, clock, client_cls=SGlangModelServerClient)
    assert [call.args[0] for call in mock_get.call_args_list] == [READY_URL, READY_URL]
    assert clock.sleeps == [1.0]


# With a pinned model and no metadata lookups, public /ready returns 200 even with a wrong key.
# The first protected inference request then records HTTP 401.
async def test_sglang_public_ready_defers_auth_failure_to_inference() -> None:
    mock_get = MagicMock(return_value=_response(200))
    client = _build(mock_get, FakeClock(), client_cls=SGlangModelServerClient, model_name=MODEL, api_key="wrong")
    mock_get.assert_called_once()
    assert mock_get.call_args.args == (READY_URL,)
    assert mock_get.call_args.kwargs["headers"]["Authorization"] == "Bearer wrong"

    session = await make_session(client, FakeUnaryResponse('{"error":"Unauthorized"}', status=401))
    await session.process_request(CompletionAPIData(prompt="Hello"), stage_id=0, scheduled_time=0.0)
    assert isinstance(session.session, MagicMock)
    session.session.post.assert_called_once()
    assert session.session.post.call_args.kwargs["headers"]["Authorization"] == "Bearer wrong"
    metric = recorded_metric(client)
    assert metric.error is not None
    assert metric.error.error_type == "HTTP Error 401"


# SGLang without a model name still looks it up on /v1/models after /ready succeeds.
def test_sglang_detects_model_after_ready() -> None:
    mock_get = MagicMock(side_effect=[_response(200), _response(200, {"data": [{"id": MODEL}]})])
    client = _build(mock_get, FakeClock(), client_cls=SGlangModelServerClient, model_name=None)
    assert [call.args[0] for call in mock_get.call_args_list] == [READY_URL, MODELS_URL]
    assert client.model_name == MODEL


# A 404 on /gateway/ready immediately probes /gateway/v1/models with the same credentials.
# A 200 or a second 404 ends the wait.
@pytest.mark.parametrize("status", [200, 404])
def test_sglang_falls_back_to_models_on_404(status: int) -> None:
    mock_get = MagicMock(side_effect=[_response(404), _response(status)])
    clock = FakeClock()
    uri = f"{BASE_URI}/gateway"
    _build(
        mock_get,
        clock,
        client_cls=SGlangModelServerClient,
        uri=uri,
        api_key="k",
        headers={"X-Tenant": "test"},
        cert_path="/tmp/c.crt",
        key_path="/tmp/c.key",
    )
    assert [call.args[0] for call in mock_get.call_args_list] == [f"{uri}/ready", f"{uri}/v1/models"]
    assert clock.sleeps == []
    for call in mock_get.call_args_list:
        assert call.kwargs["headers"]["Authorization"] == "Bearer k"
        assert call.kwargs["headers"]["X-Tenant"] == "test"
        assert call.kwargs["cert"] == ("/tmp/c.crt", "/tmp/c.key")


# After one second on /ready, its 404 leaves 1.5 s for /v1/models. Only the latter is retried until the deadline.
def test_sglang_fallback_shares_the_readiness_deadline() -> None:
    mock_get = MagicMock(side_effect=[_response(503), _response(404), _response(503), _response(503)])
    clock = FakeClock()
    with pytest.raises(Exception, match=rf"{MODELS_URL} did not answer 200 within 2.5s \(last: HTTP 503\)"):
        _build(mock_get, clock, client_cls=SGlangModelServerClient, readiness_timeout_sec=2.5)
    assert [call.args[0] for call in mock_get.call_args_list] == [READY_URL, READY_URL, MODELS_URL, MODELS_URL]
    assert [call.kwargs["timeout"] for call in mock_get.call_args_list] == [2.5, 1.5, 1.5, 0.5]
    assert clock.sleeps == [1.0, 1.0, 0.5]


# A 404 at the deadline leaves no time to probe /v1/models, so the timeout still names /ready.
def test_sglang_does_not_start_fallback_after_deadline() -> None:
    clock = FakeClock()

    # The /ready response arrives at t=1 without a polling sleep.
    def slow_404(url: str, **kwargs: object) -> MagicMock:
        clock.now += 1.0
        return _response(404)

    mock_get = MagicMock(side_effect=slow_404)
    with pytest.raises(Exception) as exc:
        _build(mock_get, clock, client_cls=SGlangModelServerClient, readiness_timeout_sec=1.0)
    assert str(exc.value) == f"Server not ready: {READY_URL} did not answer 200 within 1.0s (last: HTTP 404 from {READY_URL})"
    mock_get.assert_called_once()
    assert mock_get.call_args.args == (READY_URL,)
    assert clock.sleeps == []


# vLLM's /health answers 404 -> the route is not served here, the wait ends after one probe and the run starts.
def test_404_route_is_not_waited_for() -> None:
    mock_get = MagicMock(return_value=_response(404))
    clock = FakeClock()
    _build(mock_get, clock)
    mock_get.assert_called_once()
    assert clock.sleeps == []


# /health answers 401 or 403 -> raises after one probe, naming the URL and the status, with no sleep.
@pytest.mark.parametrize("status", [401, 403])
def test_auth_failure_is_not_waited_for(status: int) -> None:
    mock_get = MagicMock(return_value=_response(status))
    clock = FakeClock()
    with pytest.raises(Exception, match=rf"{HEALTH_URL} answered HTTP {status}"):
        _build(mock_get, clock)
    mock_get.assert_called_once()
    assert clock.sleeps == []


# TGI with a wrong api_key fails on the first 401 from /v1/models.
def test_auth_failure_on_models_fallback_route() -> None:
    mock_get = MagicMock(return_value=_response(401))
    clock = FakeClock()
    with pytest.raises(Exception, match=rf"{MODELS_URL} answered HTTP 401"):
        _build(mock_get, clock, client_cls=TGImodelServerClient, api_key="wrong")
    mock_get.assert_called_once()
    assert clock.now == 0.0


# A 401 or 403 on /ready or its fallback fails immediately and names the route that refused the probe.
@pytest.mark.parametrize("status", [401, 403])
@pytest.mark.parametrize("urls", [[READY_URL], [READY_URL, MODELS_URL]])
def test_sglang_auth_failure_stops_probing(status: int, urls: List[str]) -> None:
    responses = [_response(404)] if len(urls) == 2 else []
    mock_get = MagicMock(side_effect=[*responses, _response(status)])
    clock = FakeClock()
    with pytest.raises(Exception, match=rf"{urls[-1]} answered HTTP {status}"):
        _build(mock_get, clock, client_cls=SGlangModelServerClient, api_key="wrong")
    assert [call.args[0] for call in mock_get.call_args_list] == urls
    assert clock.sleeps == []


# /health answers 503, then 403 -> the wait ends on the 403 after one sleep instead of polling to the budget.
def test_auth_failure_ends_the_wait_after_earlier_failures() -> None:
    mock_get = MagicMock(side_effect=[_response(503), _response(403)])
    clock = FakeClock()
    with pytest.raises(Exception, match=r"answered HTTP 403"):
        _build(mock_get, clock)
    assert mock_get.call_count == 2
    assert clock.sleeps == [1.0]


# /health answers 404 after one 503 -> the wait ends on the 404 instead of polling to the budget.
def test_404_ends_the_wait_after_earlier_failures() -> None:
    mock_get = MagicMock(side_effect=[_response(503), _response(404)])
    clock = FakeClock()
    _build(mock_get, clock)
    assert mock_get.call_count == 2
    assert clock.sleeps == [1.0]


# --- server.wait_for (#1065) ---------------------------------------------
# reachable accepts any HTTP response. Neither reachable nor none looks up server metadata.
# The socket tests below probe a local port.


# wait_for=reachable and /health answers 503, as a gateway does for a pool scaled to zero -> one probe, no sleep,
# and no other request (no /v1/models lookup for the model, tokenizer or LoRA adapters).
def test_reachable_any_status_ends_the_wait() -> None:
    mock_get = MagicMock(return_value=_response(503))
    clock = FakeClock()
    client = _build(mock_get, clock, wait_for=WaitFor.REACHABLE)
    mock_get.assert_called_once()
    assert mock_get.call_args.args == (HEALTH_URL,)
    assert clock.sleeps == []
    assert client.model_name == MODEL


# wait_for=reachable: connection refused, then a connect timeout, then HTTP 503 -> three probes and two 1 s sleeps.
def test_reachable_polls_through_connection_errors() -> None:
    mock_get = MagicMock(
        side_effect=[
            requests.ConnectionError("connection refused"),
            requests.ConnectTimeout("connect timed out"),
            _response(503),
        ],
    )
    clock = FakeClock()
    _build(mock_get, clock, wait_for=WaitFor.REACHABLE)
    assert mock_get.call_count == 3
    assert clock.sleeps == [1.0, 1.0]


# wait_for=reachable and the probe connects but gets no response in time (a gateway holding it) -> reachable, one probe.
def test_reachable_counts_a_read_timeout() -> None:
    mock_get = MagicMock(side_effect=requests.ReadTimeout("read timed out"))
    clock = FakeClock()
    _build(mock_get, clock, wait_for=WaitFor.REACHABLE)
    mock_get.assert_called_once()
    assert clock.sleeps == []


# wait_for=reachable, api_key "k", cert and key paths set -> the probe carries "Authorization: Bearer k" and the cert.
def test_reachable_probe_sends_auth_header_and_client_certificate() -> None:
    mock_get = MagicMock(return_value=_response(401))
    _build(mock_get, FakeClock(), wait_for=WaitFor.REACHABLE, api_key="k", cert_path="/tmp/c.crt", key_path="/tmp/c.key")
    mock_get.assert_called_once()
    assert mock_get.call_args.kwargs["headers"]["Authorization"] == "Bearer k"
    assert mock_get.call_args.kwargs["cert"] == ("/tmp/c.crt", "/tmp/c.key")


# wait_for=reachable, connection refused forever, budget 2.5 s -> probe timeouts 2.5, 1.5, 0.5, sleeps 1, 1, 0.5,
# then an error naming the URL and the last error.
def test_reachable_deadline_raises_with_last_error() -> None:
    mock_get = MagicMock(side_effect=requests.ConnectionError("connection refused"))
    clock = FakeClock()
    with pytest.raises(
        Exception,
        match=rf"{HEALTH_URL} gave no HTTP response within 2.5s \(last: ConnectionError: connection refused\)",
    ):
        _build(mock_get, clock, wait_for=WaitFor.REACHABLE, timeout_sec=2.5)
    assert [call.kwargs["timeout"] for call in mock_get.call_args_list] == [2.5, 1.5, 0.5]
    assert clock.sleeps == [1.0, 1.0, 0.5]
    assert clock.now == 2.5


# wait_for=reachable with a budget of 0 s -> raises before any probe, with "last: no response".
def test_reachable_zero_budget_raises_without_probing() -> None:
    mock_get = MagicMock()
    with pytest.raises(Exception, match=r"gave no HTTP response within 0.0s \(last: no response\)"):
        _build(mock_get, FakeClock(), wait_for=WaitFor.REACHABLE, timeout_sec=0.0)
    mock_get.assert_not_called()


# SGLang and TGI with wait_for=reachable keep probing /v1/models and accept the first 503.
@pytest.mark.parametrize("client_cls", [SGlangModelServerClient, TGImodelServerClient])
def test_reachable_probes_models(client_cls: Type[openAIModelServerClient]) -> None:
    mock_get = MagicMock(return_value=_response(503))
    _build(mock_get, FakeClock(), client_cls=client_cls, wait_for=WaitFor.REACHABLE)
    mock_get.assert_called_once()
    assert mock_get.call_args.args == (MODELS_URL,)


# wait_for=none -> no request at all before the run, and no sleep, even on profiles with a readiness route.
@pytest.mark.parametrize("client_cls", [vLLMModelServerClient, SGlangModelServerClient])
def test_none_sends_no_request(client_cls: Type[openAIModelServerClient]) -> None:
    mock_get = MagicMock()
    clock = FakeClock()
    client = _build(mock_get, clock, client_cls=client_cls, wait_for=WaitFor.NONE)
    mock_get.assert_not_called()
    assert clock.sleeps == []
    assert client.model_name == MODEL


# wait_for=none without model_name -> ValueError naming model_name, before any request (the name would come from
# /v1/models).
def test_none_without_model_name_raises() -> None:
    mock_get = MagicMock()
    with pytest.raises(ValueError, match="wait_for none requires model_name"):
        _build(mock_get, FakeClock(), model_name=None, wait_for=WaitFor.NONE)
    mock_get.assert_not_called()


# wait_for=none with a LoRA adapter the server may not list yet -> no /v1/models check, and a log line saying so.
def test_none_skips_the_lora_adapter_check(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level("INFO")
    mock_get = MagicMock()
    _build(mock_get, FakeClock(), wait_for=WaitFor.NONE, lora_config=[MultiLoRAConfig(name="adapter-a", split=1.0)])
    mock_get.assert_not_called()
    assert "LoRA adapter names are not checked against /v1/models" in caplog.text


# wait_for=none, no tokenizer path, and model_name "pinned-alias" has no tokenizer files -> the tokenizer error names
# tokenizer.pretrained_model_name_or_path, with no /v1/models probe for the entry's root.
def test_none_does_not_probe_models_for_the_tokenizer_root() -> None:
    # Loads only MODEL; any other path raises, as an alias with no tokenizer files does.
    class AliasRejectingTokenizer:
        # config.pretrained_model_name_or_path "pinned-alias" -> RuntimeError.
        def __init__(self, config: Optional[CustomTokenizerConfig] = None) -> None:
            if config is None or config.pretrained_model_name_or_path != MODEL:
                raise RuntimeError("no tokenizer files")

    mock_get = MagicMock()
    with (
        patch("inference_perf.client.modelserver.openai_client.CustomTokenizer", AliasRejectingTokenizer),
        patch("inference_perf.client.modelserver.openai_client.requests.get", mock_get),
        patch("inference_perf.client.modelserver.openai_client.time", FakeClock()),
        pytest.raises(Exception, match="Set 'tokenizer.pretrained_model_name_or_path' explicitly"),
    ):
        vLLMModelServerClient(
            metrics_collector=MagicMock(),
            api_config=APIConfig(type=APIType.Completion, streaming=False),
            uri=BASE_URI,
            model_name="pinned-alias",
            tokenizer_config=None,
            max_tcp_connections=4,
            additional_filters=[],
            wait_for=WaitFor.NONE,
        )
    mock_get.assert_not_called()


# vLLM client against a real local address, wait_for=reachable, probe timeout 0.2 s, readiness clock faked.
def _build_against(port: int, clock: FakeClock) -> openAIModelServerClient:
    with (
        patch("inference_perf.client.modelserver.openai_client.CustomTokenizer", StubTokenizer),
        patch("inference_perf.client.modelserver.openai_client.time", clock),
        patch("inference_perf.client.modelserver.openai_client._READINESS_PROBE_TIMEOUT_SEC", 0.2),
        patch.object(vLLMModelServerClient, "readiness_timeout_sec", 3.0),
    ):
        return vLLMModelServerClient(
            metrics_collector=MagicMock(),
            api_config=APIConfig(type=APIType.Completion, streaming=False),
            uri=f"http://127.0.0.1:{port}",
            model_name=MODEL,
            tokenizer_config=None,
            max_tcp_connections=4,
            additional_filters=[],
            wait_for=WaitFor.REACHABLE,
        )


# A socket that accepts connections and never answers, as a gateway holding requests for an empty pool ->
# the first probe times out reading and the wait ends without a sleep.
def test_reachable_against_a_socket_that_holds_the_request() -> None:
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        clock = FakeClock()
        _build_against(listener.getsockname()[1], clock)
    assert clock.sleeps == []


# A port nothing listens on, budget 3 s -> every probe is refused, three sleeps, then the deadline error.
def test_reachable_against_a_closed_port_waits_out_the_budget() -> None:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    clock = FakeClock()
    with pytest.raises(Exception, match=r"gave no HTTP response within 3.0s \(last: ConnectionError"):
        _build_against(port, clock)
    assert clock.sleeps == [1.0, 1.0, 1.0]


# The readiness wait's log lines at `level`, e.g. INFO -> ["Waiting up to 10.0s for .../health ..."].
def _wait_messages(caplog: pytest.LogCaptureFixture, level: int) -> List[str]:
    return [
        r.getMessage()
        for r in caplog.records
        if r.name == "inference_perf.client.modelserver.openai_client" and r.levelno == level and "Waiting" in r.getMessage()
    ]


# /health answers 503, then refuses the connection, then 200 -> one info line naming the URL, the 10 s budget
# and "HTTP 503"; the second failed probe is logged at debug only (#1032).
def test_first_failed_probe_is_logged_at_info(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG, logger="inference_perf.client.modelserver.openai_client")
    mock_get = MagicMock(
        side_effect=[_response(503), requests.ConnectionError("connection refused"), _response(200)],
    )
    _build(mock_get, FakeClock())
    assert _wait_messages(caplog, logging.INFO) == [f"Waiting up to 10.0s for {HEALTH_URL} to answer 200 (last: HTTP 503)"]
    assert _wait_messages(caplog, logging.DEBUG) == [f"Waiting for {HEALTH_URL}: ConnectionError: connection refused"]


# A wrong base_url refuses every connection, budget 3 s -> the info line names the connection error before the
# deadline error, and it is logged once, not on every probe.
def test_unreachable_server_is_announced_once(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG, logger="inference_perf.client.modelserver.openai_client")
    mock_get = MagicMock(side_effect=requests.ConnectionError("connection refused"))
    with pytest.raises(Exception, match=r"did not answer 200 within 3.0s"):
        _build(mock_get, FakeClock(), timeout_sec=3.0)
    assert _wait_messages(caplog, logging.INFO) == [
        f"Waiting up to 3.0s for {HEALTH_URL} to answer 200 (last: ConnectionError: connection refused)"
    ]
    assert len(_wait_messages(caplog, logging.DEBUG)) == 2


# /health answers 200 on the first probe -> nothing about waiting is logged at any level.
def test_ready_server_logs_no_wait(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG, logger="inference_perf.client.modelserver.openai_client")
    _build(MagicMock(return_value=_response(200)), FakeClock())
    assert _wait_messages(caplog, logging.INFO) == []
    assert _wait_messages(caplog, logging.DEBUG) == []


# wait_for=reachable: connection refused twice, then HTTP 503 -> one info line naming the URL and the refused
# connection, the second refusal at debug only.
def test_reachable_first_failed_probe_is_logged_at_info(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG, logger="inference_perf.client.modelserver.openai_client")
    mock_get = MagicMock(
        side_effect=[
            requests.ConnectionError("connection refused"),
            requests.ConnectionError("connection refused"),
            _response(503),
        ],
    )
    _build(mock_get, FakeClock(), wait_for=WaitFor.REACHABLE)
    assert _wait_messages(caplog, logging.INFO) == [
        f"Waiting up to 10.0s for {HEALTH_URL} to give any HTTP response (last: ConnectionError: connection refused)"
    ]
    assert _wait_messages(caplog, logging.DEBUG) == [f"Waiting for {HEALTH_URL}: ConnectionError: connection refused"]


# --- server.wait_timeout -------------------------------------------------
# A budget given to the constructor replaces the profile's own for that one client, for both waits.


# Profile budget 10 s, readiness_timeout_sec=3 on each profile, route answers 503 forever -> raises at t=3
# naming "within 3.0s", not at t=10.
@pytest.mark.parametrize("client_cls", [vLLMModelServerClient, SGlangModelServerClient, TGImodelServerClient])
def test_wait_timeout_replaces_the_profile_budget(client_cls: Type[openAIModelServerClient]) -> None:
    mock_get = MagicMock(return_value=_response(503))
    clock = FakeClock()
    with pytest.raises(Exception, match=r"did not answer 200 within 3.0s \(last: HTTP 503\)"):
        _build(mock_get, clock, client_cls=client_cls, readiness_timeout_sec=3.0)
    assert clock.now == 3.0


# wait_for=reachable, profile budget 10 s, readiness_timeout_sec=3, connection refused forever -> raises at t=3.
def test_wait_timeout_bounds_the_reachable_wait() -> None:
    mock_get = MagicMock(side_effect=requests.ConnectionError("connection refused"))
    clock = FakeClock()
    with pytest.raises(Exception, match=r"gave no HTTP response within 3.0s"):
        _build(mock_get, clock, wait_for=WaitFor.REACHABLE, readiness_timeout_sec=3.0)
    assert clock.now == 3.0


# readiness_timeout_sec=None, the way an unset server.wait_timeout arrives -> the profile's 10 s budget applies.
def test_unset_wait_timeout_keeps_the_profile_budget() -> None:
    mock_get = MagicMock(return_value=_response(503))
    clock = FakeClock()
    with pytest.raises(Exception, match=r"did not answer 200 within 10.0s"):
        _build(mock_get, clock, readiness_timeout_sec=None)
    assert clock.now == 10.0


# readiness_timeout_sec=3 on one client -> that client's budget is 3 s and the class still says 600 s.
def test_wait_timeout_leaves_the_profile_default_alone() -> None:
    client = _build(MagicMock(return_value=_response(200)), FakeClock(), readiness_timeout_sec=3.0)
    assert client.readiness_timeout_sec == 3.0
    assert vLLMModelServerClient.readiness_timeout_sec == 600.0
