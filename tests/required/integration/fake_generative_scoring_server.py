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
"""In-process stand-in for vLLM's /generative_scoring route (#976).

llm-d-inference-sim does not serve /generative_scoring, so the e2e tier points
inference-perf at this instead. The response takes the shape of vLLM's
GenerativeScoringResponse (vllm/entrypoints/generate/generative_scoring/
serving.py): one ``data`` entry per item, and ``usage`` with one completion
token per item, as vLLM v0.33.0 returns it on CPU. The prompt count is fixed.
The server records each request body.

This encodes our reading of vLLM's route, not vLLM itself.
"""

import time
from dataclasses import dataclass
from types import TracebackType
from typing import Dict, List, Optional, Type

from aiohttp import web

MODEL = "fake-vllm-scoring"


@dataclass
class ServedScoring:
    """One /generative_scoring request the fake answered."""

    body: Dict[str, object]
    arrival_time: float = 0.0


class FakeGenerativeScoringServer:
    """Serves POST /generative_scoring, GET /health (the vllm client's readiness
    probe) and GET /v1/models. Use as an async context manager; ``base_url`` is
    the server root."""

    def __init__(self, *, prompt_tokens: int = 30) -> None:
        self.prompt_tokens = prompt_tokens
        self.served: List[ServedScoring] = []
        self._runner: Optional[web.AppRunner] = None
        self.port = 0

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    async def _health(self, request: web.Request) -> web.Response:
        return web.Response()

    async def _models(self, request: web.Request) -> web.Response:
        return web.json_response({"object": "list", "data": [{"id": MODEL, "object": "model", "owned_by": "vllm"}]})

    async def _score(self, request: web.Request) -> web.Response:
        body = await request.json()
        self.served.append(ServedScoring(body=body, arrival_time=time.perf_counter()))
        items = body.get("items")
        n = len(items) if isinstance(items, list) else 0
        return web.json_response(
            {
                "id": f"generative-scoring-{len(self.served)}",
                "object": "list",
                "created": int(time.time()),
                "model": body.get("model", MODEL),
                "data": [{"index": i, "object": "score", "score": 0.5} for i in range(n)],
                "usage": {
                    "prompt_tokens": self.prompt_tokens,
                    "total_tokens": self.prompt_tokens + n,
                    "completion_tokens": n,
                    "prompt_tokens_details": None,
                    "completion_tokens_details": None,
                },
            }
        )

    async def __aenter__(self) -> "FakeGenerativeScoringServer":
        app = web.Application()
        app.router.add_get("/health", self._health)
        app.router.add_get("/v1/models", self._models)
        app.router.add_post("/generative_scoring", self._score)
        self._runner = web.AppRunner(app)
        await self._runner.setup()
        site = web.TCPSite(self._runner, "127.0.0.1", 0)
        await site.start()
        self.port = self._runner.addresses[0][1]
        return self

    async def __aexit__(
        self, exc_type: Optional[Type[BaseException]], exc: Optional[BaseException], tb: Optional[TracebackType]
    ) -> None:
        if self._runner is not None:
            await self._runner.cleanup()
