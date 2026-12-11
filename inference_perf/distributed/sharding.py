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
"""Deterministic schedule construction and request sharding across worker pods.

Every worker computes the identical global arrival sequence for a stage from the
coordinator-supplied ``stage_seed`` and extracts only the requests belonging to
its ``worker_rank``:

* Stateless datagens: stride slice ``request_index % num_workers == worker_rank``.
  This preserves exact global arrival curves for deterministic ``rate(t)``
  expressions (#829), homogeneous and non-homogeneous ``Exponential`` (#856), and
  non-Poisson bursty intervals like ``Gamma`` or ``Weibull`` (#856) without
  Palm-Khintchine smoothing distortion and without per-request coordinator RPCs.
* Affinity-pinned datagens (e.g. ``SharedPrefixDataGenerator`` with
  ``enable_multi_turn_chat=True``): route by ``preferred_worker_id % active_pods``
  so every turn of a user session stays on one worker pod and the fleet preserves
  the exact configured ``num_groups`` KV-cache working set.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from numpy.typing import NDArray

from inference_perf.apis import InferenceAPIData
from inference_perf.config import LoadType, StandardLoadStage
from inference_perf.datagen import DataGenerator
from inference_perf.utils.numeric.expression import Expression
from inference_perf.utils.numeric.rate_schedule import RateSchedule
from inference_perf.utils.numeric.request_schedule import RequestSchedule


def derive_worker_seed(base_seed: int, worker_rank: int) -> int:
    """Derive an independent per-worker RNG seed via SeedSequence (never base_seed + rank)."""
    seq = np.random.SeedSequence([abs(int(base_seed)), int(worker_rank)])
    return int(seq.generate_state(1, dtype=np.uint32)[0])


def derive_stage_seed(base_seed: int, stage_id: int) -> int:
    """Derive a deterministic stage schedule seed shared across all workers."""
    seq = np.random.SeedSequence([abs(int(base_seed)), 0x51A6E, int(stage_id)])
    return int(seq.generate_state(1, dtype=np.uint64)[0])


@dataclass(frozen=True)
class ScheduledRequest:
    """One request owned by a worker pod, with its global index and stage-relative send offset."""

    global_index: int
    offset_sec: float
    data: InferenceAPIData
    lora_adapter: Optional[str]


def build_global_arrival_offsets(
    stage: StandardLoadStage,
    load_type: LoadType,
    stage_seed: int,
) -> NDArray[np.float64]:
    """Compute the exact fleet-wide stage-relative arrival offsets (seconds) deterministically.

    Every worker calls this with the coordinator's ``stage_seed`` so all workers
    agree bit-for-bit on the global arrival timeline before slicing their share.
    """
    duration = float(stage.effective_duration)
    rng = np.random.default_rng(stage_seed)

    if stage.request_interval is not None:
        expr = Expression(stage.request_interval, minimum=0, duration=duration, time_in_parameters=True)
        expr.require_valid_draws()
        schedule = RequestSchedule(expr, duration, rng=rng)
        return schedule.offsets

    assert stage.rate is not None
    rate_schedule: RateSchedule = stage.rate_schedule
    if rate_schedule.is_expression:
        return rate_schedule.send_times()

    rate_val = rate_schedule.constant_rate
    if rate_val <= 0.0:
        return np.empty(0, dtype=np.float64)

    if load_type == LoadType.POISSON:
        # Match PoissonLoadTimer's per-second counts while remaining seeded and finite over duration.
        offsets: list[float] = []
        t_sec = 0.0
        while t_sec < duration:
            window = min(1.0, duration - t_sec)
            req_count = int(rng.poisson(rate_val * window))
            if req_count > 0:
                intervals = rng.exponential(1.0 / (rate_val * window), req_count)
                total = float(np.sum(intervals))
                if total > 0:
                    intervals = intervals * (window / total)
                acc = t_sec
                for gap in intervals:
                    acc += float(gap)
                    if acc <= duration + 1e-9:
                        offsets.append(acc)
            t_sec += 1.0
        return np.asarray(offsets, dtype=np.float64)

    # Bare numeric constant rate: match ConstantLoadTimer's normalized exponential gaps deterministically.
    num_requests = int(rate_val * duration)
    if num_requests == 0:
        return np.empty(0, dtype=np.float64)
    intervals = rng.exponential(1.0 / rate_val, num_requests)
    scale = duration / float(np.sum(intervals))
    return np.cumsum(intervals * scale, dtype=np.float64)


def build_worker_stage_requests(
    stage_id: int,
    offsets: NDArray[np.float64],
    datagen: DataGenerator,
    worker_rank: int,
    num_workers: int,
    *,
    lora_adapters: Optional[list[str]] = None,
    lora_weights: Optional[list[float]] = None,
    stage_seed: int = 0,
) -> list[ScheduledRequest]:
    """Partition the global stage schedule deterministically to this worker pod.

    Advances ``datagen.get_data()`` in lockstep across the global index space so
    every global request ``i`` is emitted by exactly one worker pod, with no
    duplicated prompts and preserved multi-turn session affinity.
    """
    if worker_rank < 0 or worker_rank >= num_workers:
        raise ValueError(f"worker_rank ({worker_rank}) must be in [0, {num_workers}).")

    active_pods = num_workers
    if datagen.is_preferred_worker_requested():
        pinned = datagen.preferred_worker_count()
        if pinned:
            active_pods = max(1, min(num_workers, pinned))

    lora_rng = np.random.default_rng(stage_seed ^ 0x10A4A) if (lora_adapters and lora_weights) else None
    data_iter = datagen.get_data()

    assigned: list[ScheduledRequest] = []
    for global_idx in range(len(offsets)):
        req_data = next(data_iter)
        lora: Optional[str] = None
        if lora_rng is not None and lora_adapters is not None and lora_weights is not None:
            lora = str(lora_rng.choice(lora_adapters, p=lora_weights))

        pref = req_data.preferred_worker_id
        owner_rank = (pref % active_pods) if pref >= 0 else (global_idx % num_workers)
        if owner_rank != worker_rank:
            continue

        req_data.stage_id = stage_id
        assigned.append(
            ScheduledRequest(
                global_index=global_idx,
                offset_sec=float(offsets[global_idx]),
                data=req_data,
                lora_adapter=lora,
            )
        )
    return assigned
