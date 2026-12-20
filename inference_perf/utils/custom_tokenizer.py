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
from __future__ import annotations

import logging
import threading
from typing import TYPE_CHECKING

from transformers import AutoTokenizer, PreTrainedTokenizerBase
from transformers.tokenization_utils_base import VERY_LARGE_INTEGER

if TYPE_CHECKING:
    # Avoid a circular import (inference_perf.config imports inference_perf.utils).
    from inference_perf.config import CustomTokenizerConfig

logger = logging.getLogger(__name__)


class CustomTokenizer:
    def __init__(self, config: CustomTokenizerConfig) -> None:
        self.tokenizer: PreTrainedTokenizerBase = _load_tokenizer_with_deadline(config)
        # A tokenizer.json may ship with truncation or padding enabled. Every call
        # that passes no truncation/padding would switch them off on first use
        # anyway; doing it here, before any thread uses the tokenizer, means no
        # call ever mutates the shared Rust backend (see count_tokens).
        backend = getattr(self.tokenizer, "backend_tokenizer", None)
        if backend is not None:
            if backend.truncation is not None:
                backend.no_truncation()
            if backend.padding is not None:
                backend.no_padding()

    def count_tokens(self, text: str, add_special_tokens: bool = True) -> int:
        if text == "":
            return 0

        # add_special_tokens=False is for counting a fragment of a larger sequence (e.g. a single
        # streamed chunk), where prepending a BOS per call would over-count by one token per fragment.
        #
        # The count is capped at model_max_length, as truncating to it would, but without passing
        # truncation settings: a fast tokenizer applies them to its backend before encoding, and the
        # backend is shared by every thread using this tokenizer. With open loop, payloads are built on
        # a datagen thread (encoding with truncation=False) while responses are counted here on the
        # event loop; a truncating call would let one thread encode under the other's setting and
        # silently cut a prompt to model_max_length. verbose=False skips the long-sequence warning.
        # Tokenizers that don't set model_max_length default to VERY_LARGE_INTEGER, so nothing is capped.
        n = len(self.tokenizer(text, add_special_tokens=add_special_tokens, verbose=False).input_ids)
        max_length = self.tokenizer.model_max_length
        return min(n, max_length) if 0 < max_length < VERY_LARGE_INTEGER else n

    def has_chat_template(self) -> bool:
        return getattr(self.tokenizer, "chat_template", None) is not None

    def apply_chat_template(self, text: str) -> str:
        """Render text as a single user turn of the tokenizer's chat template.

        The rendered string already contains the template's special tokens
        (e.g. BOS), so it must be tokenized/counted with
        add_special_tokens=False to avoid double-counting them.
        """
        rendered = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": text}], add_generation_prompt=True, tokenize=False
        )
        assert isinstance(rendered, str)
        return rendered

    def get_tokenizer(self) -> PreTrainedTokenizerBase:
        return self.tokenizer


def _load_tokenizer_with_deadline(config: CustomTokenizerConfig) -> PreTrainedTokenizerBase:
    # AutoTokenizer.from_pretrained downloads tokenizer files from Hugging Face Hub when they
    # are not cached, and a wedged transfer (e.g. hf_xet hanging on a CDN error instead of
    # raising) would otherwise block the whole benchmark forever with no visible failure.
    # Loading in a daemon thread bounds the wait; the stuck thread cannot be cancelled, but it
    # no longer blocks the process from failing fast or exiting. The deadline only bounds loads
    # blocked in operations that release the GIL (network and file I/O, the hang class this
    # targets); a loader wedged in pure-Python or GIL-holding native code would also starve the
    # timer thread.
    result: dict[str, PreTrainedTokenizerBase] = {}
    error: dict[str, Exception] = {}

    token = config.token.get_secret_value() if config.token else None

    def load() -> None:
        try:
            result["tokenizer"] = AutoTokenizer.from_pretrained(
                config.pretrained_model_name_or_path, token=token, trust_remote_code=config.trust_remote_code
            )
        except Exception as e:
            error["error"] = e

    logger.info("Loading tokenizer '%s'", config.pretrained_model_name_or_path)
    thread = threading.Thread(target=load, name="tokenizer-load", daemon=True)
    thread.start()
    # load_timeout=None must reach join() untouched: join(timeout=None) waits
    # indefinitely, which is how null disables the deadline. Coercing None to a
    # number (join(timeout=0) returns immediately) would fail every load.
    thread.join(timeout=config.load_timeout)
    if thread.is_alive():
        raise TimeoutError(
            f"Loading tokenizer '{config.pretrained_model_name_or_path}' did not finish within "
            f"{config.load_timeout} seconds. This usually means the download from Hugging Face Hub "
            "is stuck (network issues or a Hub/CDN outage). Check connectivity to huggingface.co, "
            "try HF_HUB_DISABLE_XET=1 to surface the underlying download error, pre-populate the "
            "HF cache, or point 'tokenizer.pretrained_model_name_or_path' at a local directory. "
            "The deadline is configurable via 'tokenizer.load_timeout' (null disables it)."
        )
    if "error" in error:
        raise error["error"]
    if "tokenizer" not in result:
        raise RuntimeError(
            f"Tokenizer loader thread for '{config.pretrained_model_name_or_path}' exited without "
            "producing a tokenizer or an error."
        )
    return result["tokenizer"]
