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
from typing import Optional

import pytest

from inference_perf.apis import InferenceInfo, RequestLifecycleMetric, UnaryResponseMetrics
from inference_perf.payloads import RequestMetrics, Text
from inference_perf.reportgen.base import summarize_cache_reuse_by_wait, summarize_requests


# One request of a session from `start` to `end`, with `prompt` input and 10 output tokens. `cached` is what the server
# reported as cached, None when it reported nothing.
def _turn(
    start: float,
    end: float,
    prompt: int,
    cached: Optional[int],
    session: Optional[str] = "s",
    conversation: Optional[str] = None,
) -> RequestLifecycleMetric:
    details = None if cached is None else {"cached_tokens": cached}
    usage = {"prompt_tokens": prompt, "completion_tokens": 10, "prompt_tokens_details": details}
    return RequestLifecycleMetric(
        session_id=session,
        request_session_id=conversation,
        scheduled_time=start,
        start_time=start,
        end_time=end,
        request_data="",
        info=InferenceInfo(
            request_metrics=RequestMetrics(text=Text(input_tokens=prompt)),
            response_metrics=UnaryResponseMetrics(output_tokens=10, server_usage=usage),
        ),
        error=None,
    )


# A first turn of 90 + 10 tokens, then turns after 0.5, 20 and 60 s that report 80, 50 and 0 cached tokens -> of the 100,
# 200 and 300 tokens before each of them, 80%, 25% and 0% were still there. The first turn has nothing to reuse.
def test_reuse_is_measured_against_the_previous_turn() -> None:
    turns = [_turn(0, 1, 90, 0), _turn(1.5, 2, 190, 80), _turn(22, 23, 290, 50), _turn(83, 84, 390, 0)]
    assert summarize_requests(turns[::-1], [50]).successes["cache_reuse_by_wait"] == {
        "<1s": {"requests": 1, "reusable_tokens": 100, "reused_tokens": 80, "reused_percent": 80.0},
        "15-60s": {"requests": 1, "reusable_tokens": 200, "reused_tokens": 50, "reused_percent": 25.0},
        ">=60s": {"requests": 1, "reusable_tokens": 300, "reused_tokens": 0, "reused_percent": 0.0},
    }


# 150 cached tokens where the previous turn left 100 (another session shares the prefix) -> 100%, not 150%.
def test_reuse_never_exceeds_the_previous_turn() -> None:
    summary = summarize_cache_reuse_by_wait([_turn(0, 1, 90, 0), _turn(3, 4, 300, 150)])
    assert summary is not None and summary["1-5s"]["reused_percent"] == 100.0


# Two calls sent side by side after the first one, and a third that starts while the slow one still runs -> each is
# compared with the last call that had ended, so the third has the fast sibling (190 + 10 tokens) before it.
def test_parallel_calls_use_the_last_one_that_had_ended() -> None:
    summary = summarize_cache_reuse_by_wait(
        [_turn(0, 1, 90, 0), _turn(2, 9, 140, 100), _turn(2, 3, 190, 100), _turn(5, 6, 250, 200)]
    )
    assert summary == {"1-5s": {"requests": 3, "reusable_tokens": 400, "reused_tokens": 400, "reused_percent": 100.0}}


# Turns without a session, turns whose server reported no cache information, and the first turns of two conversations in
# one session -> no pair to compare, and the report has no block.
@pytest.mark.parametrize(
    "turns",
    [
        [_turn(0, 1, 90, 0, session=None), _turn(2, 3, 190, 100, session=None)],
        [_turn(0, 1, 90, None), _turn(2, 3, 190, None)],
        [_turn(0, 1, 90, 0, conversation="a"), _turn(2, 3, 190, 100, conversation="b")],
    ],
)
def test_no_pair_no_block(turns: list[RequestLifecycleMetric]) -> None:
    assert summarize_cache_reuse_by_wait(turns) is None
    assert "cache_reuse_by_wait" not in summarize_requests(turns, [50]).successes
