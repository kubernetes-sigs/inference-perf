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
"""Each latency distribution in a lifecycle report carries the number of samples behind it."""

from typing import List

from inference_perf.apis import InferenceInfo, RequestLifecycleMetric, StreamedResponseMetrics
from inference_perf.payloads import RequestMetrics, Text
from inference_perf.reportgen.base import summarize, summarize_requests


# One successful streamed request sent at `start`, whose tokens arrive at the given offsets after it.
def _streamed(start: float, token_offsets: List[float]) -> RequestLifecycleMetric:
    times = [start + offset for offset in token_offsets]
    return RequestLifecycleMetric(
        stage_id=0,
        scheduled_time=start,
        start_time=start,
        end_time=times[-1],
        request_data="prompt",
        info=InferenceInfo(
            request_metrics=RequestMetrics(text=Text(input_tokens=10)),
            response_metrics=StreamedResponseMetrics(
                response_chunks=[], chunk_times=times, output_tokens=len(times), output_token_times=times
            ),
        ),
        error=None,
    )


# Three streamed successes: one with a single token at 0.1 s, two with tokens at 0.1, 0.2
# and 0.3 s. request_latency and time_to_first_token rest on 3 samples, time_per_output_token
# on 2 (one token has no decode interval) and inter_token_latency on 4 token gaps, against a
# successes count of 3.
def test_latency_counts_follow_each_distribution_not_the_success_count() -> None:
    metrics = [_streamed(0.0, [0.1]), _streamed(1.0, [0.1, 0.2, 0.3]), _streamed(2.0, [0.1, 0.2, 0.3])]
    successes = summarize_requests(metrics, [50, 99]).model_dump()["successes"]
    assert successes["count"] == 3
    counts = {name: block["count"] for name, block in successes["latency"].items()}
    assert counts == {
        "request_latency": 3,
        "normalized_time_per_output_token": 3,
        "time_per_output_token": 2,
        "time_to_first_token": 3,
        "time_to_first_output_token": 3,
        "inter_token_latency": 4,
    }


# The same three requests (latencies 0.1, 0.3 and 0.3 s): request_latency holds exactly what
# summarize() gives for those values at percentiles 50 and 99, plus the count.
def test_count_is_the_only_key_added() -> None:
    metrics = [_streamed(0.0, [0.1]), _streamed(1.0, [0.1, 0.2, 0.3]), _streamed(2.0, [0.1, 0.2, 0.3])]
    block = summarize_requests(metrics, [50, 99]).model_dump()["successes"]["latency"]["request_latency"]
    expected = summarize([m.end_time - m.start_time for m in metrics], [50, 99])
    assert expected is not None
    assert block == {**expected, "count": 3}
