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
"""In-process stand-in for Ollama's native /api/generate and /api/chat routes (#1000).

llm-d-inference-sim does not serve Ollama's routes, so the e2e tier points
inference-perf at this instead. It streams the way Ollama 0.12 does:
newline-delimited JSON, one object per line with only the new text, then a
done line carrying prompt_eval_count and eval_count. Every request gets the
same scripted tokens, one per line, and the server records when each request
arrived and when each line was sent.
"""

import asyncio
import json
import time
from dataclasses import dataclass, field
from types import TracebackType
from typing import Dict, List, Optional, Type

from aiohttp import web

MODEL = "fake-ollama:1b"


@dataclass
class ServedOllama:
    """What the fake did for one request. Times are perf_counter() stamps,
    taken after each line was written and drained."""

    route: str
    body: Dict[str, object]
    arrival_time: float = 0.0
    send_times: List[float] = field(default_factory=list)


class FakeOllamaServer:
    """Serves POST /api/generate and /api/chat, streamed or unary, and GET /v1/models
    (the readiness probe of the ollama client). Use as an async context manager;
    ``base_url`` is the server root."""

    def __init__(self, tokens: List[str], *, delay: float = 0.0, prompt_tokens: int = 4) -> None:
        self.tokens = tokens
        self.delay = delay
        self.prompt_tokens = prompt_tokens
        self.served: List[ServedOllama] = []
        self._runner: Optional[web.AppRunner] = None
        self.port = 0

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    @staticmethod
    def _text(route: str, text: str) -> Dict[str, object]:
        if route == "/api/chat":
            return {"message": {"role": "assistant", "content": text}}
        return {"response": text}

    def _done(self, route: str, text: str) -> Dict[str, object]:
        return {
            "model": MODEL,
            **self._text(route, text),
            "done": True,
            "done_reason": "length",
            "prompt_eval_count": self.prompt_tokens,
            "eval_count": len(self.tokens),
        }

    async def _models(self, request: web.Request) -> web.Response:
        return web.json_response({"object": "list", "data": [{"id": MODEL, "object": "model", "owned_by": "library"}]})

    async def _generate(self, request: web.Request) -> web.StreamResponse:
        route = request.path
        served = ServedOllama(route=route, body=await request.json(), arrival_time=time.perf_counter())
        self.served.append(served)
        # Ollama streams unless the body says "stream": false.
        if served.body.get("stream") is False:
            await asyncio.sleep(self.delay * len(self.tokens))
            return web.json_response(self._done(route, "".join(self.tokens)))

        response = web.StreamResponse(headers={"Content-Type": "application/x-ndjson"})
        await response.prepare(request)
        for token in self.tokens:
            await asyncio.sleep(self.delay)
            line = {"model": MODEL, **self._text(route, token), "done": False}
            await response.write(json.dumps(line).encode() + b"\n")
            served.send_times.append(time.perf_counter())
        await response.write(json.dumps(self._done(route, "")).encode() + b"\n")
        await response.write_eof()
        return response

    async def __aenter__(self) -> "FakeOllamaServer":
        app = web.Application()
        app.router.add_get("/v1/models", self._models)
        app.router.add_post("/api/generate", self._generate)
        app.router.add_post("/api/chat", self._generate)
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
