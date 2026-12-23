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
from enum import Enum
import logging
from typing import Optional

from inference_perf.config.common import StrictBaseModel
from pydantic import Field, model_validator

from inference_perf.config.client.server_metrics import PrometheusClientConfig

logger = logging.getLogger(__name__)


class MetricsClientType(Enum):
    PROMETHEUS = "prometheus"
    DEFAULT = "default"


class MetricsClientConfig(StrictBaseModel):
    type: MetricsClientType = Field(description="Metrics client used to collect server-side metrics.")
    prometheus: Optional[PrometheusClientConfig] = Field(
        default=None, description="Prometheus client settings. Required when type is 'prometheus'."
    )

    @model_validator(mode="after")
    def warn_deprecated_default(self) -> "MetricsClientConfig":
        if self.type == MetricsClientType.DEFAULT:
            logger.warning(
                "metrics.type 'default' is deprecated and will be removed in a future release; "
                "it is a no-op, so omit the 'metrics' section instead."
            )
        return self
