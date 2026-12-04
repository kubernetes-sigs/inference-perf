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

"""Aggregation point for the exported metric sets.

``core.py`` holds the run/stage/request specs exported on every run,
``progress.py`` the stage-completion family the CLI's progress bars are built
from, ``latency.py`` the per-request histograms (TTFT and TPOT gated on
streaming), and ``media.py`` the media sent and received per modality.
Further config-conditional sets should live in sibling modules and be
appended to ``ALL_SPECS`` here as they are added.
"""

from typing import Any, Tuple

from inference_perf.observability.metrics.registry import MetricSpec

from .core import CORE_SPECS
from .latency import LATENCY_SPECS
from .media import MEDIA_SPECS
from .progress import PROGRESS_SPECS
from .workers import COORDINATOR_WORKER_SPECS, WORKER_RUNTIME_SPECS, WORKERS_SPECS

# Disjoint partition of CORE_SPECS across coordinator and worker pods so
# multi-pod scraping never double-counts fleet vs. per-worker series.
COORDINATOR_CORE_NAMES = frozenset(
    {
        "inference_perf_run_elapsed_seconds",
        "inference_perf_stages",
        "inference_perf_stage_running",
        "inference_perf_stage_start_timestamp_seconds",
        "inference_perf_stage_end_timestamp_seconds",
        "inference_perf_workers_lost",
        "inference_perf_stage_stops",
    }
)
WORKER_CORE_NAMES = frozenset(
    {
        "inference_perf_requests_in_flight",
        "inference_perf_requests_queued",
        "inference_perf_requests",
        "inference_perf_last_completion_timestamp_seconds",
        "inference_perf_prompt_tokens",
        "inference_perf_output_tokens",
    }
)

ALL_SPECS: Tuple[MetricSpec[Any], ...] = (*CORE_SPECS, *PROGRESS_SPECS, *LATENCY_SPECS, *MEDIA_SPECS, *WORKERS_SPECS)
COORDINATOR_SPECS = (
    tuple(spec for spec in CORE_SPECS if spec.name in COORDINATOR_CORE_NAMES) + PROGRESS_SPECS + COORDINATOR_WORKER_SPECS
)
WORKER_SPECS = (
    tuple(spec for spec in CORE_SPECS if spec.name in WORKER_CORE_NAMES) + LATENCY_SPECS + MEDIA_SPECS + WORKER_RUNTIME_SPECS
)

__all__ = [
    "ALL_SPECS",
    "COORDINATOR_SPECS",
    "COORDINATOR_WORKER_SPECS",
    "CORE_SPECS",
    "LATENCY_SPECS",
    "MEDIA_SPECS",
    "PROGRESS_SPECS",
    "WORKERS_SPECS",
    "WORKER_RUNTIME_SPECS",
    "WORKER_SPECS",
]
