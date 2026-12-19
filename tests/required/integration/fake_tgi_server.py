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
"""In-process stand-in for TGI's native /generate and /generate_stream routes (#996).

llm-d-inference-sim does not serve these routes, so the e2e tier points
inference-perf at this instead. Responses take the shapes TGI's router writes
(router/src/lib.rs, server.rs, v3.3.7): /generate_stream sends one SSE event per
token, framed ``data: `` as axum 0.7 writes it, with ``generated_text`` and
``details`` (including ``input_length``) on the last event and no [DONE];
/generate returns ``generated_text`` and ``details`` and the prompt count in
the ``x-prompt-tokens`` header. Every request gets the same scripted tokens,
stopped at ``length``, and the server records when each request arrived and
when each event was sent.

This encodes our reading of TGI's router, not TGI itself.
"""

import asyncio
import json
import time
from dataclasses import dataclass, field
from types import TracebackType
from typing import Dict, List, Optional, Type

from aiohttp import web

MODEL = "fake-tgi"


@dataclass
class ServedGenerate:
    """What the fake did for one request. Times are perf_counter() stamps,
    taken after each event was written and drained."""

    route: str
    body: Dict[str, object]
    arrival_time: float = 0.0
    send_times: List[float] = field(default_factory=list)


class FakeTGIServer:
    """Serves POST /generate and /generate_stream, and GET /v1/models and
    /health. Use as an async context manager; ``base_url`` is the server root."""

    def __init__(self, tokens: List[str], *, delay: float = 0.0, prompt_tokens: int = 4) -> None:
        self.tokens = tokens
        self.delay = delay
        self.prompt_tokens = prompt_tokens
        self.served: List[ServedGenerate] = []
        self._runner: Optional[web.AppRunner] = None
        self.port = 0

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def _token(self, i: int) -> Dict[str, object]:
        return {"id": 1000 + i, "text": self.tokens[i], "logprob": -0.5, "special": False}

    def _details(self) -> Dict[str, object]:
        return {"finish_reason": "length", "generated_tokens": len(self.tokens), "seed": None}

    async def _models(self, request: web.Request) -> web.Response:
        return web.json_response({"object": "list", "data": [{"id": MODEL, "object": "model", "owned_by": "fake"}]})

    async def _health(self, request: web.Request) -> web.Response:
        return web.Response()

    async def _generate(self, request: web.Request) -> web.Response:
        served = ServedGenerate(route="/generate", body=await request.json(), arrival_time=time.perf_counter())
        self.served.append(served)
        n = len(self.tokens)
        await asyncio.sleep(self.delay * n)
        details = {**self._details(), "prefill": [], "tokens": [self._token(i) for i in range(n)]}
        return web.json_response(
            {"generated_text": "".join(self.tokens), "details": details},
            headers={"x-prompt-tokens": str(self.prompt_tokens), "x-generated-tokens": str(n)},
        )

    async def _generate_stream(self, request: web.Request) -> web.StreamResponse:
        served = ServedGenerate(route="/generate_stream", body=await request.json(), arrival_time=time.perf_counter())
        self.served.append(served)
        n = len(self.tokens)
        response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await response.prepare(request)
        for i in range(n):
            await asyncio.sleep(self.delay)
            last = i == n - 1
            event = {
                "index": i + 1,
                "token": self._token(i),
                "top_tokens": [],
                "generated_text": "".join(self.tokens) if last else None,
                "details": {**self._details(), "input_length": self.prompt_tokens} if last else None,
            }
            await response.write(b"data: " + json.dumps(event).encode() + b"\n\n")
            served.send_times.append(time.perf_counter())
        await response.write_eof()
        return response

    async def __aenter__(self) -> "FakeTGIServer":
        app = web.Application()
        app.router.add_get("/v1/models", self._models)
        app.router.add_get("/health", self._health)
        app.router.add_post("/generate", self._generate)
        app.router.add_post("/generate_stream", self._generate_stream)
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
