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
"""/v1/completions with token ids both ways, and multi-turn sessions kept in them (#649).

``prompt`` is a list of token ids. With ``return_token_ids``, which the client adds to the body when
``api.return_token_ids`` is set, each choice returns the ids it generated as ``token_ids``, next to the text. That is
where vLLM's /inference/v1/generate returns them, so the response is read as that route's.
"""

from typing import Mapping, Optional

from inference_perf.apis import InferenceAPIData, VLLMGenerateAPIData
from inference_perf.apis.user_session import UserSessionVLLMGenerateAPIData
from inference_perf.config import APIType
from inference_perf.payloads import RequestBody


class TokenIdCompletionAPIData(VLLMGenerateAPIData):
    """One completion. Its route and request body are a completion's; the rest is as on /inference/v1/generate."""

    def get_api_type(self) -> APIType:
        return APIType.Completion

    def get_route(self) -> str:
        return "/v1/completions"

    async def to_request_body(
        self, effective_model_name: str, max_tokens: int, ignore_eos: bool, streaming: bool
    ) -> RequestBody:
        if self.max_tokens == 0:
            self.max_tokens = max_tokens
        return {
            "model": effective_model_name,
            "prompt": self.token_ids,
            "max_tokens": self.max_tokens,
            "ignore_eos": ignore_eos,
            "stream": streaming,
            **({"stream_options": {"include_usage": True}} if streaming else {}),
        }

    # Both are top-level fields of a completion, not sampling_params.
    def requested_max_tokens(self, payload: Mapping[str, object]) -> Optional[int]:
        return InferenceAPIData.requested_max_tokens(self, payload)

    def requested_ignore_eos(self, payload: Mapping[str, object]) -> Optional[bool]:
        return InferenceAPIData.requested_ignore_eos(self, payload)


class UserSessionTokenIdCompletionAPIData(UserSessionVLLMGenerateAPIData, TokenIdCompletionAPIData):
    """One turn of a token-id session, sent as a completion.

    The session class comes first: it takes the turn and builds the prompt's ids, and its super() calls then reach the
    completion.
    """
