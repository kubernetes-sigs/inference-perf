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
import time
from abc import ABC, abstractmethod
from typing import Generator, Optional, Tuple, Union
import numpy as np
from inference_perf.utils.numeric.request_schedule import RequestSchedule
from inference_perf.utils.numeric.rate_schedule import RateSchedule
from inference_perf.utils.trace_reader import TraceReader
from pathlib import Path


class LoadTimer(ABC):
    """Abstract base class for load generators."""

    @abstractmethod
    def __init__(self, *args: Tuple[int, ...]) -> None:
        # TODO: Commmon functionallity
        pass

    @abstractmethod
    def start_timer(self, initial: Optional[float] = None) -> Generator[float, None, None]:
        """Yield the times at which requests should be made."""
        raise NotImplementedError


class ConstantLoadTimer(LoadTimer):
    """
    A load generator that generates requests at a constant rate.
    Introduces a small amount of random noise in timing for a numeric rate.
    A rate written as an expression is sent at exact times, with no noise.
    """

    def __init__(self, rate: Union[float, RateSchedule], duration: float) -> None:
        # A rate expression, constant or not, is placed exactly: request k
        # where the area under the rate reaches k. A numeric rate keeps the
        # original jittered time-space arithmetic.
        self._schedule: Optional[RateSchedule] = None
        if isinstance(rate, RateSchedule):
            if rate.is_expression:
                self._schedule = rate
                rate = rate.mean_rate
            else:
                rate = rate.constant_rate
        self._rate = rate
        self._duration = duration
        # TODO: Make random state a global seed
        self._rand = np.random.default_rng()

    def start_timer(self, initial: Optional[float] = None) -> Generator[float, None, None]:
        if self._schedule is not None:
            start = time.monotonic() if initial is None else initial
            for offset in self._schedule.send_times():
                yield start + float(offset)
            return

        num_requests = int(self._rate * self._duration)
        if num_requests == 0:
            return

        # Generate random intervals
        intervals = self._rand.exponential(1 / self._rate, num_requests)

        # Normalize intervals to sum to the duration
        total_interval_time = np.sum(intervals)
        scale_factor = self._duration / total_interval_time
        normalized_intervals = intervals * scale_factor

        # Yield request times
        next_time = time.monotonic() if initial is None else initial
        for interval in normalized_intervals:
            next_time += interval
            yield next_time


class PoissonLoadTimer(LoadTimer):
    """
    A load generator that generates requests based on a Poisson distribution.
    """

    def __init__(self, rate: Union[float, RateSchedule], duration: float) -> None:
        if isinstance(rate, RateSchedule):
            # load.type: poisson rejects rate expressions, so only a constant
            # schedule reaches this timer
            rate = rate.constant_rate
        self._rate = rate
        self._duration = duration
        self._rand = np.random.default_rng()

    def start_timer(self, initial: Optional[float] = None) -> Generator[float, None, None]:
        # a zero rate never draws a request, so the loop below would never yield
        if self._rate == 0:
            return

        # Set start time
        next_time = time.perf_counter() if initial is None else initial

        # Given a rate, yield a time to wait before the next request
        while True:
            # How many requests in the next second
            req_count = self._rand.poisson(self._rate)

            # If no requests, wait for 1 second
            if req_count < 1:
                next_time += 1.0
                continue

            # Schedule the requests over the next second
            timer = ConstantLoadTimer(req_count, 1.0)
            time_generator = timer.start_timer(next_time)
            for _ in range(req_count):
                next_time = next(time_generator)
                yield next_time


class RequestIntervalLoadTimer(LoadTimer):
    """
    A load generator that sends each request at the time its stage's
    request_interval gaps put it. The gaps are already drawn, so the timer is
    finite: it yields one time per scheduled request and stops.
    """

    def __init__(self, schedule: RequestSchedule) -> None:
        self._schedule = schedule

    def start_timer(self, initial: Optional[float] = None) -> Generator[float, None, None]:
        start = time.perf_counter() if initial is None else initial
        for offset in self._schedule.offsets:
            yield start + float(offset)


class TraceReplayLoadTimer(LoadTimer):
    def __init__(self, trace_reader: TraceReader, trace_file: Path) -> None:
        self._trace_reader = trace_reader
        self._trace_file = trace_file

    def start_timer(self, initial: Optional[float] = None) -> Generator[float, None, None]:
        start_time = time.monotonic() if initial is None else initial
        for timestamp, _, _ in self._trace_reader.load_traces(self._trace_file):
            yield start_time + timestamp
