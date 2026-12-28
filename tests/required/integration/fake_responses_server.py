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
"""In-process server that keeps conversations on /v1/responses, as vLLM does with its response store on (#765)."""

import json
from types import TracebackType
from typing import Dict, List, NamedTuple, Optional, Tuple, Type

from aiohttp import web

Message = Tuple[str, str]  # role, text


class Served(NamedTuple):
    """One request: its input messages, the rest of its body, and the conversation the server read for it."""

    sent: List[Message]
    options: Dict[str, object]
    conversation: List[Message]


class FakeResponsesServer:
    """Answers the n-th turn of a conversation with "a<n>" and counts words as tokens.

    A request with ``store: true`` keeps its conversation under the response's id. One that names an unknown
    ``previous_response_id`` gets a 404, and request number ``fail`` a 500. ``with_ids`` False answers without an id.
    """

    def __init__(self, *, fail: int = 0, with_ids: bool = True) -> None:
        self.fail = fail
        self.with_ids = with_ids
        self.served: List[Served] = []
        self.base_url = ""
        self._stored: Dict[Optional[str], List[Message]] = {None: []}
        self._runner: Optional[web.AppRunner] = None

    async def _health(self, request: web.Request) -> web.Response:
        return web.Response()

    async def _respond(self, request: web.Request) -> web.Response:
        body = await request.json()
        sent = [(item["role"], item["content"]) for item in body.pop("input")]
        stored = self._stored.get(body.get("previous_response_id"))
        conversation = [*(stored or []), *sent]
        self.served.append(Served(sent, body, conversation))
        n = len(self.served)
        if n == self.fail or stored is None:
            return web.json_response({"error": {"message": "failed"}}, status=500 if n == self.fail else 404)
        answer = f"a{sum(role == 'user' for role, _ in conversation)}"
        if body["store"]:
            self._stored[f"resp_{n}"] = [*conversation, ("assistant", answer)]
        usage = {"input_tokens": sum(len(text.split()) for _, text in conversation), "output_tokens": 1}
        output = [{"type": "message", "content": [{"type": "output_text", "text": answer}]}]
        done = {"id": f"resp_{n}" if self.with_ids else None, "status": "completed", "output": output, "usage": usage}
        if not body["stream"]:
            return web.json_response(done)
        events = [{"type": "response.output_text.delta", "delta": answer}, {"type": "response.completed", "response": done}]
        return web.Response(text="".join(f"data: {json.dumps(e)}\n\n" for e in events), content_type="text/event-stream")

    async def __aenter__(self) -> "FakeResponsesServer":
        app = web.Application()
        app.router.add_get("/health", self._health)
        app.router.add_post("/v1/responses", self._respond)
        self._runner = web.AppRunner(app)
        await self._runner.setup()
        await web.TCPSite(self._runner, "127.0.0.1", 0).start()
        self.base_url = f"http://127.0.0.1:{self._runner.addresses[0][1]}"
        return self

    async def __aexit__(
        self, exc_type: Optional[Type[BaseException]], exc: Optional[BaseException], tb: Optional[TracebackType]
    ) -> None:
        if self._runner is not None:
            await self._runner.cleanup()
