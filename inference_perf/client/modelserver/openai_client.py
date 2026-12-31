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

from abc import abstractmethod
from inference_perf.metrics.request_collector import RequestMetricCollector
from inference_perf.config import (
    APIConfig,
    APIType,
    AsyncPollingConfig,
    CustomTokenizerConfig,
    MultiLoRAConfig,
    WaitFor,
)
from inference_perf.config.apis.config import parse_slo_header_value
from inference_perf.apis import (
    InferenceAPIData,
    InferenceInfo,
    MultipartFile,
    RequestLifecycleMetric,
    ErrorResponseInfo,
    StreamedResponseMetrics,
)
from inference_perf.apis.anthropic_messages import ANTHROPIC_VERSION, parse_anthropic_content
from inference_perf.apis.response_errors import InvalidResponseError
from inference_perf.apis.base import is_stage_teardown_cancelled, stage_teardown_cancelled_error
from inference_perf.apis.request_phase import server_request_id_of, watch_server_request_id
from inference_perf.apis.streaming_parser import StreamInterruptedError
from inference_perf.apis.request_body import build_request_body
from inference_perf.client.batch.client import BatchClient
from inference_perf.payloads import RequestBody, RequestMetrics, Text
from inference_perf.utils import CustomTokenizer
from .base import ModelServerClient, ModelServerClientSession
from .metrics import Metric, BaseMetrics
from .otel_instrumentation import get_otel_instrumentation, summarize_media
from typing import Iterator, List, Mapping, Optional, Any, Dict, Sequence, Tuple, Union
import aiohttp
import asyncio
import random
from asyncio import sleep
import json
import time
import logging
import requests
import ssl
import urllib.parse
import uuid


logger = logging.getLogger(__name__)

# Bound for the /v1/models probe that backs model auto-detection. ``request_timeout``
# is optional and defaults to None; an unresponsive server must not hang startup, so
# the probe falls back to this bounded deadline.
_SUPPORTED_MODELS_TIMEOUT_SEC = 30.0

# Readiness wait: the pause between probes of the readiness route, and the cap on a
# single probe so one hung connection cannot eat the whole readiness budget.
_READINESS_POLL_INTERVAL_SEC = 1.0
_READINESS_PROBE_TIMEOUT_SEC = 5.0
# Probed when a profile names no readiness route of its own.
_READINESS_FALLBACK_ROUTE = "/v1/models"


class OpenAIMetrics(BaseMetrics):
    def __init__(
        self,
        filters: List[str],
        prompt_tokens: Metric[Any],
        output_tokens: Metric[Any],
        requests: Metric[Any],
        request_latency: Metric[Any],
        queue_length: Metric[Any],
        time_per_output_token: Metric[Any],
        custom_metrics: Optional[Dict[str, Metric[Any]]] = None,
    ) -> None:
        super().__init__(filters, custom_metrics)
        self.prompt_tokens = prompt_tokens
        self.output_tokens = output_tokens
        self.requests = requests
        self.request_latency = request_latency
        self.queue_length = queue_length
        self.time_per_output_token = time_per_output_token

    def _iter_metrics(self) -> Iterator[Tuple[str, Metric[Any]]]:
        yield "prompt_tokens", self.prompt_tokens
        yield "output_tokens", self.output_tokens
        yield "requests", self.requests
        yield "request_latency", self.request_latency
        yield "queue_length", self.queue_length
        yield "time_per_output_token", self.time_per_output_token
        yield from super()._iter_metrics()


class openAIModelServerClient(ModelServerClient):
    _session: "Optional[openAIModelServerClientSession]" = None
    _session_lock = asyncio.Lock()
    # Route that answers 200 once the server can take requests. A profile without one
    # probes _READINESS_FALLBACK_ROUTE instead.
    readiness_route: Optional[str] = None
    # Budget for the readiness wait. Profiles override it when their boot takes longer,
    # and server.wait_timeout overrides it for one run.
    readiness_timeout_sec: float = 600.0

    def __init__(
        self,
        metrics_collector: RequestMetricCollector,
        api_config: APIConfig,
        uri: str,
        model_name: Optional[str],
        tokenizer_config: Optional[CustomTokenizerConfig],
        max_tcp_connections: int,
        additional_filters: List[str],
        ignore_eos: bool = True,
        api_key: Optional[str] = None,
        timeout: Optional[float] = None,
        cert_path: Optional[str] = None,
        key_path: Optional[str] = None,
        lora_config: Optional[List[MultiLoRAConfig]] = None,
        request_retries: int = 0,
        request_retry_backoff_sec: float = 0.5,
        wait_for: WaitFor = WaitFor.READY,
        readiness_timeout_sec: Optional[float] = None,
    ) -> None:
        super().__init__(
            api_config,
            timeout,
            request_retries=request_retries,
            request_retry_backoff_sec=request_retry_backoff_sec,
        )
        if readiness_timeout_sec is not None:
            # set on the instance, so the profile's default stays as it is for other clients
            self.readiness_timeout_sec = readiness_timeout_sec
        self.uri = uri
        self.max_completion_tokens = 30  # default to use when not set at the request level
        self.ignore_eos = ignore_eos
        self.metrics_collector = metrics_collector
        self.max_tcp_connections = max_tcp_connections
        self.additional_filters = additional_filters
        self.api_key = api_key
        self.cert_path = cert_path
        self.key_path = key_path
        self.lora_config = lora_config

        # Initialize OTEL instrumentation (configured via environment variables)
        self.otel = get_otel_instrumentation()

        # One config object is shared with the caller: the candidates below resolve a
        # path into it, and report generation rebuilds its tokenizer from the same
        # object (main.py copies it back into the run config).
        tokenizer_config = tokenizer_config if tokenizer_config is not None else CustomTokenizerConfig()
        self.tokenizer_config = tokenizer_config

        # Before the /v1/models probe below, so a server still loading its weights is
        # waited for instead of failing model auto-detection. With 'reachable' or 'none'
        # nothing may be serving yet (a gateway in front of a pool scaled to zero), so the
        # client asks the server nothing before the run: no model, tokenizer or LoRA lookup.
        queries_server = wait_for == WaitFor.READY
        if queries_server:
            self.wait_until_ready()
        elif model_name is None:
            raise ValueError(f"wait_for {wait_for.value} requires model_name: an unset name is read from /v1/models")
        elif wait_for == WaitFor.REACHABLE:
            self.wait_until_reachable()

        supported_models: Optional[List[dict[str, Any]]] = None
        inferred_entry: Optional[dict[str, Any]] = None
        probe_for_root = False
        if model_name is None:
            supported_models = self.get_supported_models()
            if not supported_models:
                logger.error("No supported models found")
                raise Exception("openAI client init failed, no model_name could be found")
            inferred_entry = supported_models[0]
            inferred_id = inferred_entry.get("id")
            if not isinstance(inferred_id, str):
                raise Exception(f"openAI client init failed, model entry has no string 'id': {supported_models[0]}")
            self.model_name: str = inferred_id
            logger.info(f"Inferred model {self.model_name}")
            if len(supported_models) > 1:
                logger.warning(f"More than one supported model found {supported_models}, selecting {self.model_name}")
        else:
            self.model_name = model_name
            # Deferred, not probed here: a name that loads its own tokenizer never needs
            # the entry, and probing first would cost every pinned-name run one request
            # (and one timeout against a server that has no /v1/models at all).
            probe_for_root = queries_server and not tokenizer_config.pretrained_model_name_or_path

        if self.lora_config is not None and queries_server:
            if supported_models is None:
                supported_models = self.get_supported_models()
            supported_model_names = set()
            for model in supported_models:
                supported_model_names.add(model.get("id"))
            lora_adapters = [config.name for config in self.lora_config]
            for adapter in lora_adapters:
                if adapter not in supported_model_names:
                    raise ValueError(f"LoRA adapter {adapter} not found in model server's available models")
        elif self.lora_config is not None:
            logger.info(f"wait_for {wait_for.value}: LoRA adapter names are not checked against /v1/models")

        if tokenizer_config.pretrained_model_name_or_path:
            self.tokenizer = CustomTokenizer(tokenizer_config)
        else:
            self.tokenizer = self._load_tokenizer_from_candidates(
                tokenizer_config, inferred_entry, probe_for_root, known_models=supported_models
            )

    def _load_tokenizer_from_candidates(
        self,
        tokenizer_config: CustomTokenizerConfig,
        inferred_entry: Optional[dict[str, Any]],
        probe_for_root: bool = False,
        known_models: Optional[List[dict[str, Any]]] = None,
    ) -> CustomTokenizer:
        """Load the tokenizer from the first candidate that works.

        Candidates are the resolved model name (``id``) and, when the client has the
        ``/v1/models`` entry, the entry's ``root``: vLLM sets ``id`` to
        ``--served-model-name``, which can be an alias the tokenizer cannot load under,
        while ``root`` is the real model path. With ``probe_for_root`` the entry is
        fetched only if the name itself fails -- an explicit ``model_name`` defers it
        here so a name that loads pays no probe. ``known_models`` are entries the caller
        already fetched (the LoRA adapter check); reusing them keeps startup at one
        ``/v1/models`` request. If nothing loads, the error names the config field the
        user must set. The candidate that loaded is written back into
        ``tokenizer_config``, which the caller keeps in the run config.
        """
        candidates = [self.model_name]
        if inferred_entry is not None:
            root = inferred_entry.get("root")
            if isinstance(root, str) and root != self.model_name:
                candidates.append(root)
        errors: list[str] = []
        for candidate in candidates:
            tokenizer = self._try_tokenizer(tokenizer_config, candidate, errors)
            if tokenizer is not None:
                return tokenizer
        if probe_for_root and inferred_entry is None:
            models = known_models if known_models is not None else self.get_supported_models()
            entry = next((model for model in models if model.get("id") == self.model_name), None)
            root = entry.get("root") if entry is not None else None
            if isinstance(root, str) and root != self.model_name:
                candidates.append(root)
                tokenizer = self._try_tokenizer(tokenizer_config, root, errors)
                if tokenizer is not None:
                    return tokenizer
        raise Exception(
            "Unable to load a tokenizer for any candidate model name "
            f"{candidates}. Set 'tokenizer.pretrained_model_name_or_path' explicitly. Errors: {errors}"
        )

    def _try_tokenizer(
        self, tokenizer_config: CustomTokenizerConfig, candidate: str, errors: list[str]
    ) -> Optional[CustomTokenizer]:
        """Load the tokenizer under one candidate, recording why it failed if it did."""
        config = tokenizer_config.model_copy(update={"pretrained_model_name_or_path": candidate})
        try:
            tokenizer = CustomTokenizer(config)
        except Exception as e:
            errors.append(f"'{candidate}': {e}")
            return None
        tokenizer_config.pretrained_model_name_or_path = candidate
        return tokenizer

    def new_session(self) -> "ModelServerClientSession":
        return openAIModelServerClientSession(self)

    async def process_request(
        self, data: InferenceAPIData, stage_id: int, scheduled_time: float, lora_adapter: Optional[str] = None
    ) -> None:
        """
        Create an internal client session if not already, then use that to
        process the request.
        """
        session: openAIModelServerClientSession
        # ensure session is only created once.
        async with self._session_lock:
            if self._session is None:
                self._session = openAIModelServerClientSession(self)
            session = self._session
        await session.process_request(data, stage_id, scheduled_time, lora_adapter)

    async def close(self) -> None:
        """Close the internal session created by process_request, if any."""
        if self._session is not None:
            await self._session.close()
            self._session = None

        # Shutdown OTEL instrumentation to flush pending spans
        if self.otel:
            self.otel.shutdown()

    def get_supported_apis(self) -> List[APIType]:
        return []

    @abstractmethod
    def get_prometheus_metric_metadata(self) -> BaseMetrics:
        raise NotImplementedError

    def wait_until_reachable(self) -> None:
        """Poll the server's readiness route until it gives any HTTP response.

        For a server that answers 503 until the run's first requests bring a backend up, such
        as a gateway in front of a pool scaled to zero. A refused connection, a DNS failure
        and a connect timeout keep polling, for at most ``readiness_timeout_sec``. A probe
        that connects and then gets no response in time also counts as reachable: that is a
        gateway holding the request until a backend exists. The first failed probe is logged
        at info, the rest at debug.
        """
        route = self.readiness_route if self.readiness_route is not None else _READINESS_FALLBACK_ROUTE
        url = f"{self.uri}{route}"
        headers = _build_request_headers(self.api_config, self.api_key)
        cert = (self.cert_path, self.key_path) if self.cert_path and self.key_path else None
        timeout = self.readiness_timeout_sec
        deadline = time.monotonic() + timeout
        last_seen = "no response"
        announced = False
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise Exception(f"Server not reachable: {url} gave no HTTP response within {timeout}s (last: {last_seen})")
            try:
                response = requests.get(url, headers=headers, timeout=min(remaining, _READINESS_PROBE_TIMEOUT_SEC), cert=cert)
                logger.info(f"Server reachable: {url} answered HTTP {response.status_code}")
                return
            except requests.ReadTimeout:
                logger.info(f"Server reachable: {url} accepted the connection and holds the request")
                return
            except requests.RequestException as e:
                last_seen = f"{type(e).__name__}: {e}"
            if announced:
                logger.debug(f"Waiting for {url}: {last_seen}")
            else:
                logger.info(f"Waiting up to {timeout}s for {url} to give any HTTP response (last: {last_seen})")
                announced = True
            time.sleep(min(_READINESS_POLL_INTERVAL_SEC, max(0.0, deadline - time.monotonic())))

    def wait_until_ready(self) -> None:
        """Poll the server's readiness route until it answers 200.

        A profile without a readiness route probes ``/v1/models`` instead. A 404 means the
        route is not served here, so the run carries on without waiting. A 401 or 403 means the
        credentials are wrong and will not fix themselves, so it raises at once. Any other status
        and any transport error count as not ready yet, for at most
        ``readiness_timeout_sec``; the first of them is logged at info, the rest at debug, and
        the error raised at the deadline names the last one seen.
        """
        route = self.readiness_route if self.readiness_route is not None else _READINESS_FALLBACK_ROUTE
        url = f"{self.uri}{route}"
        headers = _build_request_headers(self.api_config, self.api_key)
        cert = (self.cert_path, self.key_path) if self.cert_path and self.key_path else None
        timeout = self.readiness_timeout_sec
        deadline = time.monotonic() + timeout
        last_seen = "no response"
        announced = False
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise Exception(f"Server not ready: {url} did not answer 200 within {timeout}s (last: {last_seen})")
            try:
                response = requests.get(url, headers=headers, timeout=min(remaining, _READINESS_PROBE_TIMEOUT_SEC), cert=cert)
                if response.status_code == 200:
                    logger.info(f"Server ready: {url} answered 200")
                    return
                if response.status_code == 404:
                    logger.info(f"Server does not serve {url}, starting without waiting for it")
                    return
                if response.status_code in (401, 403):
                    raise Exception(
                        f"Server refused the readiness probe: {url} answered HTTP {response.status_code}; "
                        "check the api_key and any auth headers"
                    )
                last_seen = f"HTTP {response.status_code}"
            except requests.RequestException as e:
                last_seen = f"{type(e).__name__}: {e}"
            if announced:
                logger.debug(f"Waiting for {url}: {last_seen}")
            else:
                # The first failed probe is logged at info so a wrong base_url shows before the deadline.
                logger.info(f"Waiting up to {timeout}s for {url} to answer 200 (last: {last_seen})")
                announced = True
            time.sleep(min(_READINESS_POLL_INTERVAL_SEC, max(0.0, deadline - time.monotonic())))

    def get_supported_models(self) -> List[dict[str, Any]]:
        try:
            timeout = self.timeout if self.timeout is not None else _SUPPORTED_MODELS_TIMEOUT_SEC
            cert = (self.cert_path, self.key_path) if self.cert_path and self.key_path else None
            response = requests.get(
                f"{self.uri}/v1/models",
                headers=_build_request_headers(self.api_config, self.api_key),
                timeout=timeout,
                cert=cert,
            )
            response.raise_for_status()
            data = response.json()
            if "data" in data and isinstance(data["data"], list):
                return data["data"]
            else:
                return []
        except Exception as e:
            logger.error(f"Got exception retrieving supported models {e}")
            return []


def _update_headers_case_insensitive(target: dict[str, str], source: dict[str, str]) -> None:
    for k, v in source.items():
        k_lower = k.lower()
        matching_keys = [exist_k for exist_k in target.keys() if exist_k.lower() == k_lower]
        for mk in matching_keys:
            del target[mk]
        target[k] = v


def _ensure_request_id(headers: dict[str, str], header_key: Optional[str]) -> Optional[str]:
    """Return the request's ID under ``header_key`` (sent as is, returned stripped), generated unless the headers set one."""
    if not header_key:
        return None
    for name in [name for name in headers if name.lower() == header_key.lower()]:
        if existing_id := headers[name].strip():
            return existing_id
        del headers[name]
    request_id = uuid.uuid4().hex
    headers[header_key] = request_id
    return request_id


def _build_request_headers(
    api_config: APIConfig, api_key: Optional[str], *, default_content_type: Optional[str] = "application/json"
) -> dict[str, str]:
    headers: dict[str, str] = {}
    if default_content_type is not None:
        headers["Content-Type"] = default_content_type
    if api_key:
        if api_config.type == APIType.AnthropicMessages:
            headers["x-api-key"] = api_key
            headers["anthropic-version"] = ANTHROPIC_VERSION
        else:
            headers["Authorization"] = f"Bearer {api_key}"
    if api_config.headers:
        _update_headers_case_insensitive(headers, api_config.headers)
    return headers


def _build_multipart_form(payload: RequestBody, files: Sequence[MultipartFile]) -> aiohttp.FormData:
    """Build a fresh aiohttp FormData from form fields and file descriptors (#960).

    Rebuilt per retry attempt because aiohttp consumes the writer on send.
    Replaced by ``Request.files`` when #909 and #879 land.
    """
    form = aiohttp.FormData()
    for key, value in payload.items():
        if value is not None:
            form.add_field(key, str(value))
    for part in files:
        form.add_field(
            part.field,
            part.content,
            filename=part.filename,
            content_type=part.content_type,
        )
    return form


def _strip_embeddings_vectors(response_content: str) -> str:
    """Keep only `model` and `usage` from a successful embeddings or pooling response body.

    The body is stored on every request's metric, and for these APIs it is mostly
    the vectors, which nothing reads. Keeping them grows memory with every request.
    A body that is not a JSON object is returned unchanged.
    """
    try:
        body = json.loads(response_content)
    except ValueError:
        return response_content
    if not isinstance(body, dict):
        return response_content
    return json.dumps({key: body[key] for key in ("model", "usage") if key in body})


def _is_x_request_id(name: Optional[str]) -> bool:
    return name is not None and name.lower() == "x-request-id"


def _read_body_request_id(body: str) -> Optional[str]:
    """Return the server's ID from a body that is a single JSON object, else None."""
    # JSON nested too deeply to parse raises RecursionError, which is not a ValueError.
    try:
        return server_request_id_of(json.loads(body))
    except (ValueError, RecursionError):
        return None


def _server_request_id(
    *,
    reported_ids: List[str],
    response: Optional[aiohttp.ClientResponse],
    response_content: str,
    error: Optional[ErrorResponseInfo],
    enqueued_id: Optional[str],
    enqueue_response: Optional[aiohttp.ClientResponse],
    read_header: bool,
) -> Optional[str]:
    """The server's ID for a request: from its body, else the job a 202 named, else the x-request-id header.

    Parsers report the ID of each body they read that carries one, so a body is parsed here only when the request
    failed and no ID was reported.
    """
    body_id = reported_ids[0] if reported_ids else None
    if body_id is None and response is not None and error is not None:
        body_id = _read_body_request_id(response_content)
    # Not stripped, unlike the header: it is the ID the poll URL used. A blank one counts as none.
    job_id = enqueued_id if enqueued_id and enqueued_id.strip() else ""
    # With no response (the 202 named no job), the 202's own header is read.
    header_source = response if response is not None else enqueue_response
    header = header_source.headers.get("x-request-id") if read_header and header_source is not None else None
    # isinstance rather than a truth test: a mocked response's headers return Mock objects.
    header_id = header.strip() if isinstance(header, str) else ""
    return body_id or job_id or header_id or None


def is_retryable_transport_error(exc: BaseException) -> bool:
    """True for a connection fault raised before response headers were obtained.

    ``ClientConnectionError`` is exactly that family: a connection refused, reset, or
    closed while idle in the pool. ``ClientPayloadError`` sits deliberately outside it --
    a body that broke mid-transfer is past the point where a response was established, so
    retrying it could mix or discard token-level measurements and duplicate work the server
    already did.

    The boundary is the *client's* view, and it is narrower than "the server did no
    work". No response was established, so no TTFT or partial ITLs exist to be
    contaminated -- but the request bytes may already have been sent, and the server may
    have received or begun processing the attempt. A retry therefore avoids mixing partial
    client-side response measurements across attempts, while still being capable of
    duplicating work on the endpoint -- which is why it is bounded (``request_retries``)
    and backed off rather than unconditional.

    Two families are excluded despite inheriting from ``ClientConnectionError``:

    - Timeouts (``ServerTimeoutError``, ``SocketTimeoutError``). The request may have
      reached the model, and ``request_timeout`` applies per attempt, so re-sending
      multiplies the deadline.
    - Deterministic TLS failures. A rejected certificate or a mismatched fingerprint is a
      configuration error, not a transient one: every attempt fails identically, so
      retrying only spends the backoff. ``ClientSSLError`` covers both connector variants,
      and ``ClientConnectorCertificateError`` in particular also inherits from
      ``ClientOSError`` -- the class we retry for connection resets -- so it has to be
      excluded by name rather than left to the family check.

    Note this excludes TLS *verification* failures, not connectivity ones:
    ``ClientConnectorError`` (connection refused, DNS failure) stays retryable, since those
    do recover.
    """
    if isinstance(exc, (asyncio.TimeoutError, aiohttp.ClientSSLError, aiohttp.ServerFingerprintMismatch)):
        return False
    return isinstance(exc, aiohttp.ClientConnectionError)


class openAIModelServerClientSession(ModelServerClientSession):
    client: openAIModelServerClient

    def __init__(self, client: openAIModelServerClient):
        timeout = aiohttp.ClientTimeout(total=client.timeout) if client.timeout else aiohttp.helpers.sentinel
        connector = None
        if client.cert_path and client.key_path:
            ssl_context = ssl.create_default_context(ssl.Purpose.SERVER_AUTH)  # Use system trust store
            ssl_context.load_cert_chain(certfile=client.cert_path, keyfile=client.key_path)
            connector = aiohttp.TCPConnector(limit=client.max_tcp_connections, ssl=ssl_context)
        else:
            connector = aiohttp.TCPConnector(limit=client.max_tcp_connections)

        self.client = client
        self.session = aiohttp.ClientSession(timeout=timeout, connector=connector)
        # Server-assigned session tokens keyed by session identity, captured from
        # the response header named by api_config.session_token_header_key.
        # Sessions are pinned to a worker (preferred_worker_id), so a per-worker
        # store sees every request of its sessions.
        self._session_tokens: dict[str, str] = {}
        # (threshold, value) pairs of per-request SLO headers already reported as invalid.
        self._warned_slo_values: set[tuple[str, str]] = set()

    def _get_session_otel_context(self, data: InferenceAPIData) -> Optional[Dict[str, str]]:
        """Get session OTEL context if available (for OTel trace replay)."""

        if hasattr(data, "otel_context") and data.otel_context is not None:
            return data.otel_context

        return None

    def _record_otel_metrics(
        self,
        span: Any,
        data: InferenceAPIData,
        response: Optional[aiohttp.ClientResponse],
        info: Optional[InferenceInfo],
        response_content: str,
        error: Optional[ErrorResponseInfo],
        start_time: float,
        end_time: float,
        retry_wasted_sec: Optional[float] = None,
    ) -> None:
        """Record OTEL metrics for the request.

        ``start_time`` is the logical request's dispatch time, so ``total_latency`` matches
        the span's own wall duration -- the span opens outside the attempt loop and
        therefore already covers every attempt plus backoff. ``retry_wasted_sec`` is the
        share of that duration lost to attempts that failed, computed by the caller so this
        span and the request metric report one number rather than two derivations of it;
        it is None on a request that never retried.
        """
        if not self.client.otel.enabled or span is None:
            return

        cancelled = is_stage_teardown_cancelled(error)

        if info:
            inner = info.response_metrics
            otel_response_info: Dict[str, Any] = {
                "prompt_tokens": info.request_metrics.text.input_tokens,
                "completion_tokens": inner.output_tokens if inner else 0,
                "total_latency": end_time - start_time,
            }

            # Time lost to failed attempts and backoff. total_latency above still counts
            # it; this says how much of it was waste.
            if retry_wasted_sec is not None:
                otel_response_info["retry_wasted_sec"] = retry_wasted_sec

            # Calculate TTFT if token times are available (streaming only)
            if isinstance(inner, StreamedResponseMetrics) and inner.output_token_times:
                ttft = inner.output_token_times[0] - start_time
                otel_response_info["time_to_first_token"] = ttft

                # Calculate average TPOT if we have multiple tokens
                if len(inner.output_token_times) > 1:
                    total_decode_time = inner.output_token_times[-1] - inner.output_token_times[0]
                    num_decode_tokens = len(inner.output_token_times) - 1
                    tpot = total_decode_time / num_decode_tokens if num_decode_tokens > 0 else 0
                    otel_response_info["time_per_output_token"] = tpot

            if inner and inner.finish_reason is not None:
                otel_response_info["finish_reason"] = inner.finish_reason

            # Extract input and output following GenAI semantic conventions
            try:
                # Extract input based on request type
                if hasattr(data, "messages") and data.messages:
                    # Serialize each message, preserving tool_calls when present, with inline
                    # media summarized so a span never carries the full bytes.
                    input_messages = summarize_media([msg.to_dict() for msg in data.messages])
                    otel_response_info["input_messages"] = json.dumps(input_messages)

                    # Record tool definitions so they appear in Jaeger alongside the request.
                    if hasattr(data, "tool_definitions") and data.tool_definitions:
                        otel_response_info["tool_definitions"] = json.dumps(data.tool_definitions)
                elif hasattr(data, "prompt"):
                    # Text completion - store as prompt string (gen_ai.prompt)
                    otel_response_info["input_prompt"] = data.prompt

                # Extract output text (gen_ai.output.text)
                if self.client.api_config.type == APIType.AnthropicMessages and response and response.status == 200:
                    if not self.client.api_config.streaming and response_content:
                        response_json = json.loads(response_content)
                        output_text, output_message = parse_anthropic_content(response_json.get("content"))
                        if output_text:
                            otel_response_info["output_text"] = output_text
                        if output_message and output_message.get("tool_calls"):
                            otel_response_info["output_message"] = json.dumps(output_message)
                        if response_json.get("stop_reason"):
                            otel_response_info["finish_reason"] = response_json["stop_reason"]
                elif self.client.api_config.type == APIType.Responses:
                    # Responses bodies and events carry no chat choices; process_response kept the text.
                    if info is not None and isinstance(info.extra_info.get("output_text"), str):
                        otel_response_info["output_text"] = info.extra_info["output_text"]
                elif self.client.api_config.streaming and response_content:
                    stripped_response = response_content.strip()
                    if stripped_response.startswith("data:"):
                        output_parts = []
                        reasoning_parts = []
                        # A streaming tool call arrives as many deltas: id and name on the
                        # first, arguments split across the rest. Accumulate by index so
                        # output_message matches the non-streaming branch's assembled dict.
                        tool_call_chunks: Dict[int, Dict[str, Any]] = {}
                        for line in stripped_response.splitlines():
                            line = line.strip()
                            if not line or not line.startswith("data:"):
                                continue
                            payload = line[len("data:") :].strip()
                            if not payload or payload == "[DONE]":
                                continue
                            try:
                                chunk = json.loads(payload)
                            except json.JSONDecodeError:
                                continue
                            choices = chunk.get("choices", [])
                            if not choices:
                                continue
                            delta = choices[0].get("delta", {})
                            if delta.get("content"):
                                output_parts.append(delta["content"])
                            reasoning_chunk = delta.get("reasoning") or delta.get("reasoning_content")
                            if reasoning_chunk:
                                reasoning_parts.append(reasoning_chunk)
                            for tc_chunk in delta.get("tool_calls") or []:
                                idx = tc_chunk.get("index", 0)
                                if idx not in tool_call_chunks:
                                    tool_call_chunks[idx] = {
                                        "id": tc_chunk.get("id", ""),
                                        "type": tc_chunk.get("type", "function"),
                                        "function": {"name": "", "arguments": ""},
                                    }
                                tc_fn = tc_chunk.get("function") or {}
                                if tc_fn.get("name"):
                                    tool_call_chunks[idx]["function"]["name"] += tc_fn["name"]
                                if tc_fn.get("arguments"):
                                    tool_call_chunks[idx]["function"]["arguments"] += tc_fn["arguments"]
                                if tc_chunk.get("id"):
                                    tool_call_chunks[idx]["id"] = tc_chunk["id"]

                        streamed_text = "".join(output_parts)
                        otel_response_info["output_text"] = streamed_text
                        if reasoning_parts:
                            otel_response_info["reasoning_text"] = "".join(reasoning_parts)
                        if tool_call_chunks:
                            # Same shape as the non-streaming branch: one assistant message dict.
                            assembled_message: Dict[str, Any] = {
                                "role": "assistant",
                                "tool_calls": [tool_call_chunks[i] for i in sorted(tool_call_chunks)],
                            }
                            if streamed_text:
                                assembled_message["content"] = streamed_text
                            otel_response_info["output_message"] = json.dumps(assembled_message)
                elif response and response.status == 200 and response_content:
                    response_json = json.loads(response_content)
                    choices = response_json.get("choices", [])
                    if choices:
                        if "message" in choices[0]:
                            msg_out = choices[0].get("message", {})
                            output_text = msg_out.get("content") or ""
                            reasoning_content = msg_out.get("reasoning") or msg_out.get("reasoning_content")

                            otel_response_info["output_text"] = output_text
                            if reasoning_content:
                                otel_response_info["reasoning_text"] = reasoning_content

                            if msg_out.get("tool_calls") or reasoning_content:
                                otel_response_info["output_message"] = json.dumps(msg_out)
                        elif "text" in choices[0]:
                            output_text = choices[0].get("text", "")
                            otel_response_info["output_text"] = output_text
                    elif isinstance(response_json, dict) and isinstance(response_json.get("text"), str):
                        otel_response_info["output_text"] = response_json["text"]
            except Exception as e:
                logger.warning(f"Failed to extract messages for OTEL: {e}")

            self.client.otel.record_response_metrics(
                span=span,
                response_info=otel_response_info,
                error=error.error_msg if error else None,
                cancelled=cancelled,
            )
        elif error:
            # No `info` to draw response metrics from, but the retry cost is known -- and
            # this is the request that wasted the most, since no attempt answered.
            failed_info: Dict[str, Any] = {}
            if retry_wasted_sec is not None:
                failed_info["retry_wasted_sec"] = retry_wasted_sec
            self.client.otel.record_response_metrics(
                span=span,
                response_info=failed_info or None,
                error=error.error_msg,
                cancelled=cancelled,
            )

    async def process_request(
        self, data: InferenceAPIData, stage_id: int, scheduled_time: float, lora_adapter: Optional[str] = None
    ) -> None:
        # Compute effective model name: use LoRA adapter if provided, otherwise use client's model name
        effective_model_name = lora_adapter if lora_adapter else self.client.model_name
        payload = await build_request_body(
            data,
            self.client.api_config,
            model_name=effective_model_name,
            max_tokens=self.client.max_completion_tokens,
            ignore_eos=self.client.ignore_eos,
            streaming=self.client.api_config.streaming,
        )

        # Multipart file parts (e.g. /v1/audio/*). Kept on the data class hook
        # until #909 and #879 replace it with Request.files.
        multipart_files: Optional[List[MultipartFile]] = (
            data.to_multipart_files() if isinstance(data, InferenceAPIData) else None
        )

        # Opt-in: per-chunk token ids give an exact token timeline (#917).
        if self.client.api_config.return_token_ids:
            payload["return_token_ids"] = True

        # Omit the default JSON Content-Type for multipart uploads so aiohttp
        # sets multipart/form-data with the generated boundary.
        headers = _build_request_headers(
            self.client.api_config,
            self.client.api_key,
            default_content_type=None if multipart_files is not None else "application/json",
        )

        if data.headers:
            _update_headers_case_insensitive(headers, data.headers)

        # Trace replay carries session identity as session_id (stamped by the loadgen);
        # conversation_replay and shared_prefix carry it as user_session_id.
        # Child conversations can use a separate wire identity while metrics
        # remain associated with the enclosing scheduler session.
        session_id = data.request_session_id or getattr(data, "session_id", None) or getattr(data, "user_session_id", None)

        if self.client.api_config.session_id_header_key and session_id:
            headers[self.client.api_config.session_id_header_key] = session_id

        session_token_header = self.client.api_config.session_token_header_key
        if session_id and session_token_header:
            session_token = self._session_tokens.get(session_id)
            if session_token:
                headers[session_token_header] = session_token

        # Generated before the attempt loop, so every retry of this request carries the same ID.
        request_id = _ensure_request_id(headers, self.client.api_config.request_id_header_key)

        request_data = json.dumps(payload)
        # Keep what the wire payload actually asked for (not the client defaults),
        # so requested-versus-delivered output length and ignore_eos shortfalls are
        # accurate across APIs that omit ignore_eos (Anthropic), nest parameters
        # (SGLang /generate), or override ignore_eos per request (trace replay).
        requested_max_tokens = data.requested_max_tokens(payload)
        requested_ignore_eos = data.requested_ignore_eos(payload)

        # Determine operation name based on API type
        if self.client.api_config.type == APIType.Chat:
            operation_name = "chat.completions"
        elif self.client.api_config.type == APIType.AnthropicMessages:
            operation_name = "messages"
        elif self.client.api_config.type == APIType.Responses:
            operation_name = "responses"
        elif self.client.api_config.type == APIType.Embeddings:
            operation_name = "embeddings"
        elif self.client.api_config.type == APIType.Rerank:
            operation_name = "rerank"
        elif self.client.api_config.type == APIType.AudioTranscription:
            operation_name = "audio.transcriptions"
        elif self.client.api_config.type == APIType.AudioTranslation:
            operation_name = "audio.translations"
        elif self.client.api_config.type == APIType.VLLMGenerativeScoring:
            operation_name = "generative_scoring"
        elif self.client.api_config.type == APIType.Pooling:
            operation_name = "pooling"
        else:
            operation_name = "completions"

        # Two clocks, deliberately. `start` is the logical request's dispatch time and
        # never moves: the report derives schedule_delay, send_duration, achieved_rate and
        # request latency from it, so re-stamping it would charge a retry's backoff to
        # scheduling and hide time the workload genuinely spent waiting. `attempt_start`
        # tracks the attempt that answered, for the serving-side view of the same request.
        start = time.perf_counter()
        attempt_start = start
        response: Optional[aiohttp.ClientResponse] = None
        info = None
        error = None
        response_content = ""
        caught_exception: Optional[Exception] = None
        # Set when the load generator cancels this request at stage teardown. The
        # request is still recorded below, with its own cancelled outcome rather
        # than as a failure, and the cancellation is re-raised once it has been.
        cancelled = False
        retries_attempted = 0
        retries_recovered = False
        # Set once the attempt loop exits; read again after the span closes.
        retry_wasted_sec: Optional[float] = None
        # The server's ID, as the response parsers report it. Not cleared between attempts:
        # only an attempt that got no response is retried, so at most one reads a body.
        reported_request_ids: List[str] = []

        # Get session OTEL context if available (for OTel trace replay)
        parent_context = self._get_session_otel_context(data)

        # Start OTEL tracing
        with (
            self.client.otel.trace_llm_request(
                operation_name=operation_name,
                model_name=effective_model_name,
                request_data=payload,
                parent_context=parent_context,
            ) as span,
            watch_server_request_id(reported_request_ids.append),
        ):
            # Attempt loop for transport faults raised before response headers were
            # obtained (see is_retryable_transport_error). Retries stay inside the span and
            # record one RequestLifecycleMetric, so a recovered request is not counted twice.
            max_attempts = 1 + max(0, self.client.request_retries)
            for attempt in range(max_attempts):
                # Only the attempt clock is re-stamped. `start` stays at logical dispatch
                # so end-to-end latency, TTFT and the scheduling metrics keep counting the
                # failed attempt and its backoff -- the workload really did wait for them.
                attempt_start = time.perf_counter()
                raw_polling_cfg = getattr(self.client.api_config, "async_polling", None)
                polling_cfg: Optional[AsyncPollingConfig] = (
                    raw_polling_cfg if isinstance(raw_polling_cfg, AsyncPollingConfig) else None
                )
                response = None
                info = None
                error = None
                response_content = ""
                caught_exception = None
                log_message = ""
                # The 202's job ID and response, kept for server_request_id.
                enqueued_id: Optional[str] = None
                enqueue_response: Optional[aiohttp.ClientResponse] = None
                try:
                    post_data: Union[str, aiohttp.FormData] = (
                        _build_multipart_form(payload, multipart_files) if multipart_files is not None else request_data
                    )
                    async with self.session.post(self.client.uri + data.get_route(), headers=headers, data=post_data) as resp:
                        response = resp
                        if session_id and session_token_header:
                            received_token = resp.headers.get(session_token_header)
                            if received_token:
                                self._session_tokens[session_id] = received_token
                        enqueue_pending = False
                        enqueue_body = ""
                        try:
                            if self.client.api_config.streaming and response.status == 200:
                                info = await data.process_response(
                                    response=response,
                                    config=self.client.api_config,
                                    tokenizer=self.client.tokenizer,
                                    lora_adapter=lora_adapter,
                                )
                                # pop (not get) to release the raw SSE body from InferenceInfo immediately;
                                # holding it in extra_info for the lifetime of the object causes unbounded
                                # memory growth when many sessions run concurrently.
                                response_content = info.extra_info.pop("raw_response", "") if info else ""
                            elif response.status == 202 and polling_cfg is not None:
                                enqueue_body = await response.text()
                                enqueue_pending = True
                            else:
                                # Read response body once to avoid double-read issue
                                response_content = await response.text()

                                if response.status == 200:
                                    info = await data.process_response(
                                        response=response,
                                        config=self.client.api_config,
                                        tokenizer=self.client.tokenizer,
                                        lora_adapter=lora_adapter,
                                    )

                            if not enqueue_pending and response.status != 200:
                                # Handle HTTP error responses (status != 200).
                                #
                                # For OTel trace replay, process_failure() is called to:
                                # 1. Mark the session as failed in WorkerSessionTracker
                                # 2. Call registry.record_failure() to unblock dependent events via EventFailedError
                                # 3. Immediately notify the main process via session_completion_queue
                                #
                                # This ensures that if request X fails and request Y depends on X's output,
                                # Y raises EventFailedError and skips rather than hanging indefinitely.
                                #
                                # Note: We call process_failure() for all data types on non-200 responses
                                # to ensure proper state cleanup (e.g. releasing locks in multi-turn chat)
                                # and failure propagation.
                                if response is not None:
                                    error = ErrorResponseInfo(
                                        error_msg=response_content,
                                        error_type=f"HTTP Error {response.status}",
                                    )
                                    exception = Exception(f"{error.error_type}: {error.error_msg}")
                                    info = await data.process_failure(
                                        response=response,
                                        config=self.client.api_config,
                                        tokenizer=self.client.tokenizer,
                                        exception=exception,
                                        lora_adapter=lora_adapter,
                                    )
                        except Exception as read_error:
                            # Handle errors reading response body or streaming.
                            # For 200 responses, process_response() raised (e.g. ClientPayloadError
                            # from a broken SSE stream). Call process_failure() here so that session
                            # locks are released before the context manager exits. Re-raising would
                            # run ClientResponse.__aexit__ on a broken connection, which can raise
                            # a second exception that masks the original and bypasses the outer
                            # aiohttp.ClientError handler.
                            if response is not None and response.status == 200 and not info:
                                caught_exception = read_error
                                # If the stream broke partway, recover the bytes
                                # received so the per-request report shows what the
                                # server actually sent, and report the underlying
                                # exception (e.g. ClientPayloadError) rather than the
                                # StreamInterruptedError wrapper.
                                original_error: Exception = read_error
                                if isinstance(read_error, StreamInterruptedError):
                                    original_error = read_error.original
                                    if read_error.raw_content:
                                        response_content = read_error.raw_content
                                # A 200 whose body is not a completion (an in-band
                                # error payload, or no content and no usage) is
                                # reported under its own type; the body it carries
                                # is the evidence, so keep it as the response.
                                elif isinstance(read_error, InvalidResponseError) and read_error.raw_content:
                                    response_content = read_error.raw_content
                                error = ErrorResponseInfo(
                                    error_msg=str(original_error),
                                    error_type=type(original_error).__name__,
                                )
                                info = await data.process_failure(
                                    response=None,
                                    config=self.client.api_config,
                                    tokenizer=self.client.tokenizer,
                                    exception=original_error,
                                    lora_adapter=lora_adapter,
                                )
                            else:
                                if not response_content:
                                    response_content = f"Failed to read response text: {read_error}"
                                raise

                    if enqueue_pending and polling_cfg is not None:
                        enqueued_id = _extract_async_request_id(enqueue_body, polling_cfg)
                        enqueue_response = response
                        response, response_content, info, error, caught_exception = await self._poll_enqueued_result(
                            data=data,
                            polling_cfg=polling_cfg,
                            enqueue_body=enqueue_body,
                            req_id=enqueued_id,
                            request_headers=headers,
                            attempt_start=attempt_start,
                            lora_adapter=lora_adapter,
                        )

                except aiohttp.ClientError as e:
                    caught_exception = e
                    log_message = "Client error during request:"
                    error = ErrorResponseInfo(error_msg=str(e), error_type=type(e).__name__)
                except asyncio.TimeoutError as e:
                    caught_exception = e
                    log_message = "Request timed out:"
                    error = ErrorResponseInfo(error_msg="Request timed out", error_type="TimeoutError")
                except asyncio.CancelledError:
                    # Not an Exception, so nothing above sees it. Without this the
                    # request would leave no lifecycle metric and be missing from the
                    # report: sent to the server, then counted nowhere.
                    cancelled = True
                    error = stage_teardown_cancelled_error()
                except Exception as e:
                    caught_exception = e
                    log_message = "Unexpected error during request processing:"
                    error = ErrorResponseInfo(error_msg=str(e), error_type=type(e).__name__)

                # Retry only a connection fault that produced no response at all. Once
                # `response` is set the server answered, so whatever failed afterwards
                # (a broken body, a bad status) is a real result and is reported as one.
                if (
                    caught_exception is not None
                    and response is None
                    and attempt < max_attempts - 1
                    and is_retryable_transport_error(caught_exception)
                ):
                    retries_attempted += 1
                    backoff = self.client.request_retry_backoff_sec * (2**attempt)
                    # Jitter keeps concurrent requests from resynchronizing into a burst
                    # against a server that is already shedding connections.
                    try:
                        await sleep(backoff * (0.5 + random.random()))
                    except asyncio.CancelledError:
                        # Cancelled between attempts: the fault being retried is no
                        # longer what ended this request.
                        cancelled = True
                        caught_exception = None
                        error = stage_teardown_cancelled_error()
                        break
                    logger.warning(
                        f"Retrying request after {type(caught_exception).__name__} (attempt {attempt + 2}/{max_attempts})."
                    )
                    continue

                # Deferred to here so a fault that is about to be retried does not log an
                # ERROR with a stack trace: only a fault we are giving up on is an error.
                if caught_exception is not None:
                    logger.error(log_message, exc_info=caught_exception)

                # Recovered means the request succeeded, not just that the transport fault
                # stopped recurring: a final attempt can return a failing status without
                # raising, and error is set on every such path.
                if retries_attempted and caught_exception is None and error is None:
                    retries_recovered = True
                break

            end_time = time.perf_counter()

            # Time this request lost to attempts that bought nothing. Computed once here
            # and handed to both the span below and the request metric further down, which
            # cannot derive it from a shared source: `info` is still None at this point on
            # the failure path, since process_failure runs after the span is recorded.
            #
            # A recovered request wasted everything before the attempt that answered. A
            # request that never answered has no answering attempt to stop the clock at, so
            # its whole life was waste. Gated on retries_attempted rather than on
            # `attempt_start != start`, which is always true -- the loop re-stamps the
            # attempt clock on the first attempt too.
            if retries_attempted:
                retry_wasted_sec = (attempt_start - start) if retries_recovered else (end_time - start)

            # Record OTEL metrics
            self._record_otel_metrics(
                span=span,
                data=data,
                response=response,
                info=info,
                response_content=response_content,
                error=error,
                start_time=start,
                end_time=end_time,
                retry_wasted_sec=retry_wasted_sec,
            )

        if caught_exception is not None and not info:
            info = await data.process_failure(
                response=response,
                config=self.client.api_config,
                tokenizer=self.client.tokenizer,
                exception=caught_exception,
                lora_adapter=lora_adapter,
            )

        if not info:
            info = InferenceInfo(request_metrics=RequestMetrics(text=Text(input_tokens=0)))
        # Set after the default-fill above: a request whose every attempt failed gets a
        # fresh InferenceInfo, which still needs to report the retries it burned.
        info.retries_attempted = retries_attempted
        info.retries_recovered = retries_recovered
        # The same value the span carries. start_time on the metric below stays at
        # dispatch, so the request's own latency still counts this time; the field says how
        # much of it was waste.
        info.retry_wasted_sec = retry_wasted_sec
        if data.labels:
            info.labels = data.labels
        if data.graph_event_id:
            info.graph_event_id = data.graph_event_id

        # When session_id_header_key or session_token_header_key is x-request-id, that header carries the session ID or
        # token, which a server may echo or build its body ID from (chatcmpl-<value>): the response header is not read,
        # and for a token, which may be a credential, no server ID is reported at all.
        server_request_id: Optional[str] = None
        if not _is_x_request_id(self.client.api_config.session_token_header_key):
            server_request_id = _server_request_id(
                reported_ids=reported_request_ids,
                response=response,
                response_content=response_content,
                error=error,
                enqueued_id=enqueued_id,
                enqueue_response=enqueue_response,
                read_header=not _is_x_request_id(self.client.api_config.session_id_header_key),
            )

        # Only a successful body is stripped. A failed one is kept whole because it
        # carries the server's error message, including a 200 recorded as a failure.
        if self.client.api_config.type in (APIType.Embeddings, APIType.Pooling) and error is None:
            response_content = _strip_embeddings_vectors(response_content)

        metric = RequestLifecycleMetric(
            stage_id=stage_id,
            session_id=data.session_id if isinstance(data.session_id, str) else None,
            request_session_id=data.request_session_id if isinstance(data.request_session_id, str) else None,
            request_id=request_id,
            server_request_id=server_request_id,
            request_data=request_data,
            response_data=response_content,
            info=info,
            error=error,
            max_tokens=requested_max_tokens,
            ignore_eos=requested_ignore_eos,
            start_time=start,
            end_time=end_time,
            scheduled_time=scheduled_time,
        )

        ttft_slo, tpot_slo, req_lat_slo = extract_request_slo_thresholds(
            self.client.api_config, data.headers, warned=self._warned_slo_values
        )
        if req_lat_slo is not None:
            metric.request_latency_slo_sec = req_lat_slo

        # Attach TTFT/TPOT thresholds when streaming is enabled (including failed/cancelled
        # requests so all-failed streaming runs still report submitted_attainment_percentage: 0.0)
        # or when streamed token timestamps were recorded.
        if self.client.api_config.streaming or (
            metric.info
            and isinstance(metric.info.response_metrics, StreamedResponseMetrics)
            and metric.info.response_metrics.output_token_times
        ):
            metric.ttft_slo_sec = ttft_slo
            metric.tpot_slo_sec = tpot_slo

        # Record the metric
        self.client.metrics_collector.record_metric(metric)

        if cancelled:
            raise asyncio.CancelledError()

    def batch_client(self) -> BatchClient:
        """A Batch API client on this session, sending the auth and api.headers headers process_request sends."""
        return BatchClient(self.session, self.client.uri, _build_request_headers(self.client.api_config, self.client.api_key))

    async def _poll_enqueued_result(
        self,
        *,
        data: InferenceAPIData,
        polling_cfg: AsyncPollingConfig,
        enqueue_body: str,
        req_id: Optional[str],
        request_headers: Mapping[str, str],
        attempt_start: float,
        lora_adapter: Optional[str],
    ) -> Tuple[
        Optional[aiohttp.ClientResponse], str, Optional[InferenceInfo], Optional[ErrorResponseInfo], Optional[Exception]
    ]:
        if not req_id:
            err = ErrorResponseInfo(
                error_msg=enqueue_body or "202 Accepted response missing request ID",
                error_type="InvalidEnqueueResponse",
            )
            exc = Exception(f"{err.error_type}: {err.error_msg}")
            fail_info = await data.process_failure(
                response=None,
                config=self.client.api_config,
                tokenizer=self.client.tokenizer,
                exception=exc,
                lora_adapter=lora_adapter,
            )
            return None, enqueue_body, fail_info, err, None

        encoded_id = urllib.parse.quote(req_id, safe="")
        rendered = polling_cfg.poll_url_template.replace("{id}", encoded_id)
        poll_url = f"{self.client.uri.rstrip('/')}{rendered}"

        poll_headers: Dict[str, str] = {k: v for k, v in request_headers.items() if k.lower() != "content-type"}

        # Treat client.timeout == 0 as no timeout, matching openAIModelServerClientSession.__init__.
        max_poll = self.client.timeout if self.client.timeout else None
        poll_deadline = (attempt_start + max_poll) if max_poll is not None else None

        while True:
            final_poll = False
            if poll_deadline is not None:
                remaining = poll_deadline - time.perf_counter()
                if remaining <= 0:
                    raise asyncio.TimeoutError("Async poll timed out waiting for terminal response")
                if remaining <= polling_cfg.poll_interval_sec:
                    sleep_dur = remaining
                    final_poll = True
                else:
                    sleep_dur = polling_cfg.poll_interval_sec
            else:
                sleep_dur = polling_cfg.poll_interval_sec

            await sleep(sleep_dur)

            if poll_deadline is not None:
                # The sleep can end past the deadline or just before it, so give every GET a minimum
                # timeout (aiohttp treats ClientTimeout(total=0) as unbounded).
                remaining = poll_deadline - time.perf_counter()
                poll_timeout_sec = max(remaining, min(polling_cfg.poll_interval_sec, 1.0))
                get_cm = self.session.get(
                    poll_url,
                    headers=poll_headers,
                    timeout=aiohttp.ClientTimeout(total=poll_timeout_sec),
                )
            else:
                get_cm = self.session.get(poll_url, headers=poll_headers)

            async with get_cm as poll_resp:
                if poll_resp.status == 202:
                    await poll_resp.read()
                    if final_poll:
                        raise asyncio.TimeoutError("Async poll timed out waiting for terminal response")
                    continue

                poll_body = await poll_resp.text()
                if poll_resp.status == 200:
                    try:
                        poll_info = await data.process_response(
                            response=poll_resp,
                            config=self.client.api_config,
                            tokenizer=self.client.tokenizer,
                            lora_adapter=lora_adapter,
                        )
                        return poll_resp, poll_body, poll_info, None, None
                    except Exception as read_err:
                        orig: Exception = read_err
                        if isinstance(read_err, InvalidResponseError) and read_err.raw_content:
                            poll_body = read_err.raw_content
                        err = ErrorResponseInfo(error_msg=str(orig), error_type=type(orig).__name__)
                        fail_info = await data.process_failure(
                            response=None,
                            config=self.client.api_config,
                            tokenizer=self.client.tokenizer,
                            exception=orig,
                            lora_adapter=lora_adapter,
                        )
                        return poll_resp, poll_body, fail_info, err, orig

                err = ErrorResponseInfo(
                    error_msg=poll_body,
                    error_type=f"HTTP Error {poll_resp.status}",
                )
                exc = Exception(f"{err.error_type}: {err.error_msg}")
                fail_info = await data.process_failure(
                    response=poll_resp,
                    config=self.client.api_config,
                    tokenizer=self.client.tokenizer,
                    exception=exc,
                    lora_adapter=lora_adapter,
                )
                return poll_resp, poll_body, fail_info, err, None

    async def close(self) -> None:
        await self.session.close()


def _slo_unit_factor(unit_name: str) -> float:
    unit_to_s = {"s": 1.0, "ms": 0.001, "us": 0.000001}
    return unit_to_s.get(unit_name.lower(), 1.0)


def _parse_positive_slo_seconds(
    raw_value: Optional[str], factor: float, label: str, warned: set[tuple[str, str]]
) -> Optional[float]:
    """Parse a positive, finite SLO threshold header value and convert it to seconds.

    An invalid value is dropped, with a warning unless ``warned`` already holds it.
    """
    if raw_value is None:
        return None
    try:
        threshold = parse_slo_header_value(raw_value)
    except ValueError:
        if (label, raw_value) not in warned:
            warned.add((label, raw_value))
            logger.warning(f"Invalid {label} SLO value: {raw_value}")
        return None
    return None if threshold is None else threshold * factor


def extract_request_slo_thresholds(
    api_config: APIConfig,
    data_headers: Optional[Mapping[str, str]] = None,
    warned: Optional[set[tuple[str, str]]] = None,
) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    """Extract (ttft_slo_sec, tpot_slo_sec, request_latency_slo_sec) from configured and per-request headers.

    ``warned`` holds the (threshold, value) pairs already logged as invalid, so that a caller which passes
    the same set for every request logs each one once.
    """
    combined_headers: Dict[str, str] = {}
    cfg_headers = getattr(api_config, "headers", None)
    if isinstance(cfg_headers, Mapping):
        for k, v in cfg_headers.items():
            if isinstance(k, str) and isinstance(v, str):
                combined_headers[k.lower()] = v
    if isinstance(data_headers, Mapping):
        for k, v in data_headers.items():
            if isinstance(k, str) and isinstance(v, str):
                combined_headers[k.lower()] = v

    if not combined_headers:
        return None, None, None

    factor = _slo_unit_factor(api_config.slo_unit or "ms")
    warned = set() if warned is None else warned
    ttft_slo, tpot_slo, req_lat_slo = (
        _parse_positive_slo_seconds(combined_headers.get(header), factor, label, warned)
        for label, header in api_config.slo_headers()
    )
    return ttft_slo, tpot_slo, req_lat_slo


def _extract_async_request_id(
    enqueue_body: str,
    polling_cfg: AsyncPollingConfig,
) -> Optional[str]:
    """Extract the enqueued request ID from a 202 JSON response body."""
    if not enqueue_body.strip():
        return None
    try:
        parsed = json.loads(enqueue_body)
    except ValueError:
        return None
    if not isinstance(parsed, dict):
        return None
    node: object = parsed
    for part in polling_cfg.id_json_field.split("."):
        if isinstance(node, dict) and part in node:
            node = node[part]
        else:
            return None
    if isinstance(node, (str, int)) and not isinstance(node, bool) and str(node):
        return str(node)
    return None
