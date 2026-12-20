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
"""Unit tests for GoogleManagedPrometheusMetricsClient ADC setup and auth headers."""

from unittest.mock import MagicMock

import pytest

from inference_perf.client.server_metrics.prometheus_client.google_managed_prometheus_client import (
    GoogleManagedPrometheusMetricsClient,
)
from inference_perf.config import PrometheusClientConfig

_GOOGLE_AUTH_DEFAULT = (
    "inference_perf.client.server_metrics.prometheus_client.google_managed_prometheus_client.google.auth.default"
)
_GOOGLE_AUTH_REQUEST = "inference_perf.client.server_metrics.prometheus_client.google_managed_prometheus_client.google.auth.transport.requests.Request"


# Initializing with ADC builds the global GMP monitoring URL from the ADC project ID.
def test_init_sets_gmp_url_from_adc_project(monkeypatch: pytest.MonkeyPatch) -> None:
    creds = MagicMock()
    monkeypatch.setattr(_GOOGLE_AUTH_DEFAULT, MagicMock(return_value=(creds, "demo-project")))

    config = PrometheusClientConfig(google_managed=True, headers={"X-Custom": "1"})
    client = GoogleManagedPrometheusMetricsClient(config)

    assert client.credentials is creds
    assert client.project_id == "demo-project"
    assert str(config.url) == "https://monitoring.googleapis.com/v1/projects/demo-project/location/global/prometheus"


# Initializing with google_managed=None raises Exception before touching google.auth.default.
def test_init_raises_when_google_managed_config_is_none(monkeypatch: pytest.MonkeyPatch) -> None:
    default_fn = MagicMock()
    monkeypatch.setattr(_GOOGLE_AUTH_DEFAULT, default_fn)
    config = PrometheusClientConfig.model_construct(url=None)
    monkeypatch.setattr(config, "google_managed", None)

    with pytest.raises(Exception, match="google managed prometheus config missing"):
        GoogleManagedPrometheusMetricsClient(config)

    default_fn.assert_not_called()


# get_headers refreshes ADC credentials and merges the Bearer token with configured extra headers.
def test_get_headers_refreshes_token_and_preserves_extra_headers(monkeypatch: pytest.MonkeyPatch) -> None:
    creds = MagicMock()
    creds.token = "fake-adc-token"
    request_sentinel = object()
    monkeypatch.setattr(_GOOGLE_AUTH_DEFAULT, MagicMock(return_value=(creds, "demo-project")))
    monkeypatch.setattr(_GOOGLE_AUTH_REQUEST, MagicMock(return_value=request_sentinel))

    client = GoogleManagedPrometheusMetricsClient(PrometheusClientConfig(google_managed=True, headers={"X-Tenant": "team-a"}))
    headers = client.get_headers()

    creds.refresh.assert_called_once_with(request_sentinel)
    assert headers == {"X-Tenant": "team-a", "Authorization": "Bearer fake-adc-token"}


# get_headers raises Exception when credential refresh yields an empty or None token.
def test_get_headers_raises_when_token_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    creds = MagicMock()
    creds.token = None
    monkeypatch.setattr(_GOOGLE_AUTH_DEFAULT, MagicMock(return_value=(creds, "demo-project")))
    monkeypatch.setattr(_GOOGLE_AUTH_REQUEST, MagicMock())

    client = GoogleManagedPrometheusMetricsClient(PrometheusClientConfig(google_managed=True))

    with pytest.raises(Exception, match="Failed to get credentials token"):
        client.get_headers()
