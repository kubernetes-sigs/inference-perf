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
import logging
import os
import time
from pathlib import Path
from typing import Generator, List, Optional

import numpy as np

from inference_perf.apis import (
    ChatCompletionAPIData,
    ChatMessage,
    CompletionAPIData,
    EmbeddingsAPIData,
    VLLMGenerativeScoringAPIData,
    InferenceAPIData,
    LazyLoadInferenceAPIData,
    OllamaChatAPIData,
    OllamaGenerateAPIData,
    PoolingAPIData,
    RerankAPIData,
    ResponsesAPIData,
    KServeV2GenerateAPIData,
    KServeV2InferAPIData,
    SGLangGenerateAPIData,
    TGIGenerateAPIData,
)
from inference_perf.apis.kserve_v2 import is_integer_input_datatype
from inference_perf.config import APIConfig, APIType, DataConfig, RerankConfig
from inference_perf.utils.custom_tokenizer import CustomTokenizer
from ..base import DataGenerator, LazyLoadDataMixin
from ..datagen_utils import converge_to_exact_length_text, pregenerate_lengths

logger = logging.getLogger(__name__)

# Heartbeat interval for synthetic datagen progress logs. Synthetic prompt
# materialization happens lazily in worker processes; on large runs with slow
# tokenizers this can take tens of minutes with no other observable signal,
# making the run look hung from outside.
_PROGRESS_LOG_INTERVAL_SEC = 10.0


class SyntheticDataGenerator(DataGenerator, LazyLoadDataMixin):
    def __init__(
        self,
        api_config: APIConfig,
        config: DataConfig,
        tokenizer: Optional[CustomTokenizer],
        seed: Optional[int] = None,
        total_count: Optional[int] = None,
    ) -> None:
        super().__init__(api_config, config, tokenizer)

        # Read the raw config values, not the base-class attributes: those
        # only carry the structured Distribution view, and these fields may
        # hold expression strings.
        input_spec = config.input_distribution
        output_spec = config.output_distribution
        # Embeddings, rerank, generative scoring and pooling requests generate no output, so they take no output lengths.
        is_embeddings = api_config.type == APIType.Embeddings
        is_rerank = api_config.type == APIType.Rerank
        is_scoring = api_config.type == APIType.VLLMGenerativeScoring
        is_pooling = api_config.type == APIType.Pooling
        if (
            input_spec is None
            or (output_spec is None and not (is_embeddings or is_rerank or is_scoring or is_pooling))
            or self.tokenizer is None
        ):
            raise ValueError("IODistribution and tokenizer are required for SyntheticDataGenerator")

        self.rng: np.random.Generator = np.random.default_rng(seed)

        # total_count counts requests. An embeddings request carries batch_size inputs; a
        # rerank request carries one query plus document_count documents. Each input has
        # its own length drawn from input_distribution.
        self.embeddings_batch_size = api_config.embeddings.batch_size if api_config.embeddings else 1
        self.rerank_document_count = (api_config.rerank or RerankConfig()).document_count
        # A generative scoring request carries one query plus item_count items.
        self.scoring_item_count = api_config.vllm_generative_scoring.item_count if api_config.vllm_generative_scoring else 1
        if is_embeddings:
            inputs_per_request = self.embeddings_batch_size
        elif is_rerank:
            inputs_per_request = self.rerank_document_count + 1
        elif is_scoring:
            inputs_per_request = self.scoring_item_count + 1
        else:
            inputs_per_request = 1
        self.input_lengths = pregenerate_lengths(input_spec, total_count, self.rng, per_request=inputs_per_request)
        self.output_lengths = (
            pregenerate_lengths(output_spec, total_count, self.rng) if output_spec is not None else np.array([], dtype=np.int_)
        )
        if api_config.type == APIType.TGIGenerate and (min_input := int(self.input_lengths.min())) < 1:
            raise ValueError(
                f"Minimum input length ({min_input}) must be at least 1 with api.type: tgi_generate: "
                "TGI rejects an empty inputs string."
            )
        if self.config and self.config.corpus_file_path:
            corpus_path = Path(self.config.corpus_file_path)
        else:
            corpus_path = Path(__file__).resolve().parents[2] / "assets" / "shakespeare.txt"

        if not corpus_path.is_file():
            raise FileNotFoundError(f"Prompt corpus file not found: {corpus_path}")

        corpus_text = corpus_path.read_text(encoding="utf-8")
        logger.info(f"Loaded prompt corpus from: {corpus_path} ({len(corpus_text)} chars)")

        base_prompt = "Pick as many lines as you can from these poem lines:\n"
        self.token_ids: list[int] = self.tokenizer.get_tokenizer().encode(base_prompt + corpus_text)

        # Per-process counters for the progress heartbeat emitted from
        # load_lazy_data. Each worker process tracks its own count and
        # log timestamp; aggregating across workers is not worth the
        # plumbing for a tactical visibility fix.
        self._materialized_count: int = 0
        self._last_progress_log_time: Optional[float] = None

    def get_supported_apis(self) -> List[APIType]:
        return [
            APIType.Completion,
            APIType.Chat,
            APIType.Responses,
            APIType.Embeddings,
            APIType.Rerank,
            APIType.SGLangGenerate,
            APIType.OllamaGenerate,
            APIType.OllamaChat,
            APIType.VLLMGenerativeScoring,
            APIType.TGIGenerate,
            APIType.Pooling,
            APIType.KServeV2Infer,
            APIType.KServeV2Generate,
        ]

    def is_io_distribution_supported(self) -> bool:
        return True

    def is_shared_prefix_supported(self) -> bool:
        return False

    def _generate_exact_length_text(self, target_len: int, add_special_tokens: bool = True) -> str:
        """Generates a string from self.token_ids that tokenizes to exactly target_len.

        add_special_tokens says how the server tokenizes the text: False for a text it
        tokenizes without them, such as a generative scoring item.
        """
        if target_len <= 0:
            return ""

        if self.tokenizer is None:
            raise ValueError("Tokenizer is required for generating exact length prompts.")

        # Select a random start offset to ensure unique prompts
        max_start = len(self.token_ids) - target_len
        start_idx = 0
        if max_start > 0:
            start_idx = int(self.rng.integers(0, max_start))

        # Start with a slice of target_len
        current_slice_len = target_len

        initial_slice_len = min(target_len, len(self.token_ids))
        initial_tokens = self.token_ids[start_idx : start_idx + initial_slice_len]

        def adjust_tokens(current_tokens: List[int], current_len: int, target_len: int) -> Optional[List[int]]:
            nonlocal current_slice_len, start_idx
            if current_len == target_len:
                # Only called here for a text that ends in U+FFFD: the slice stops inside a
                # multi-byte character. Move the window one token along the corpus, or give
                # up when it already ends at the last token.
                if start_idx + min(current_slice_len, len(self.token_ids)) >= len(self.token_ids):
                    return None
                start_idx += 1
            elif current_len < target_len:
                diff = target_len - current_len
                current_slice_len += diff
            else:
                diff = current_len - target_len
                current_slice_len -= diff
                if current_slice_len <= 0:
                    current_slice_len = 1  # Keep at least one

            slice_to_use = min(current_slice_len, len(self.token_ids))
            end_idx = start_idx + slice_to_use
            if end_idx > len(self.token_ids):
                adjusted_start = max(0, len(self.token_ids) - slice_to_use)
                return self.token_ids[adjusted_start : adjusted_start + slice_to_use]
            return self.token_ids[start_idx:end_idx]

        text, _ = converge_to_exact_length_text(
            tokenizer=self.tokenizer,
            target_len=target_len,
            initial_tokens=initial_tokens,
            adjust_tokens_fn=adjust_tokens,
            add_special_tokens=add_special_tokens,
        )
        return text

    def load_lazy_data(self, data: LazyLoadInferenceAPIData) -> InferenceAPIData:
        n = data.data_index

        if self.tokenizer is None:
            raise ValueError("Tokenizer is required for SyntheticDataGenerator")

        if self.api_config.type == APIType.Completion:
            length = self.input_lengths[n % len(self.input_lengths)]
            prompt_text = self._generate_exact_length_text(length)
            self._log_progress()
            return CompletionAPIData(
                prompt=prompt_text,
                max_tokens=self.output_lengths[n % len(self.output_lengths)],
            )
        elif self.api_config.type == APIType.Chat:
            length = self.input_lengths[n % len(self.input_lengths)]
            prompt_text = self._generate_exact_length_text(length)
            self._log_progress()
            return ChatCompletionAPIData(
                messages=[ChatMessage(role="user", content=prompt_text)],
                max_tokens=self.output_lengths[n % len(self.output_lengths)],
            )
        elif self.api_config.type == APIType.Responses:
            length = self.input_lengths[n % len(self.input_lengths)]
            prompt_text = self._generate_exact_length_text(length)
            self._log_progress()
            return ResponsesAPIData(
                messages=[ChatMessage(role="user", content=prompt_text)],
                max_tokens=self.output_lengths[n % len(self.output_lengths)],
            )
        elif self.api_config.type == APIType.SGLangGenerate:
            length = self.input_lengths[n % len(self.input_lengths)]
            prompt_text = self._generate_exact_length_text(length)
            self._log_progress()
            return SGLangGenerateAPIData(prompt=prompt_text, max_tokens=self.output_lengths[n % len(self.output_lengths)])
        elif self.api_config.type == APIType.OllamaGenerate:
            length = self.input_lengths[n % len(self.input_lengths)]
            prompt_text = self._generate_exact_length_text(length)
            self._log_progress()
            return OllamaGenerateAPIData(prompt=prompt_text, max_tokens=self.output_lengths[n % len(self.output_lengths)])
        elif self.api_config.type == APIType.OllamaChat:
            length = self.input_lengths[n % len(self.input_lengths)]
            prompt_text = self._generate_exact_length_text(length)
            self._log_progress()
            return OllamaChatAPIData(
                messages=[ChatMessage(role="user", content=prompt_text)],
                max_tokens=self.output_lengths[n % len(self.output_lengths)],
            )
        elif self.api_config.type == APIType.TGIGenerate:
            length = self.input_lengths[n % len(self.input_lengths)]
            prompt_text = self._generate_exact_length_text(length)
            self._log_progress()
            return TGIGenerateAPIData(prompt=prompt_text, max_tokens=self.output_lengths[n % len(self.output_lengths)])
        elif self.api_config.type == APIType.Pooling:
            length = self.input_lengths[n % len(self.input_lengths)]
            prompt_text = self._generate_exact_length_text(length)
            self._log_progress()
            return PoolingAPIData(input=prompt_text)
        elif self.api_config.type == APIType.KServeV2Infer:
            length = self.input_lengths[n % len(self.input_lengths)]
            prompt_text = self._generate_exact_length_text(length)
            self._log_progress()
            infer_options = self.api_config.kserve_v2_infer
            prompt_token_ids: Optional[List[int]] = None
            if infer_options is not None and is_integer_input_datatype(infer_options.input_datatype):
                if self.tokenizer is None:
                    raise ValueError("Tokenizer is required when kserve_v2_infer.input_datatype is an integer type.")
                prompt_token_ids = list(self.tokenizer.get_tokenizer().encode(prompt_text))
            return KServeV2InferAPIData.from_prompt(
                prompt=prompt_text,
                max_tokens=self.output_lengths[n % len(self.output_lengths)],
                options=infer_options,
                prompt_token_ids=prompt_token_ids,
            )
        elif self.api_config.type == APIType.KServeV2Generate:
            length = self.input_lengths[n % len(self.input_lengths)]
            prompt_text = self._generate_exact_length_text(length)
            self._log_progress()
            return KServeV2GenerateAPIData.from_prompt(
                prompt=prompt_text,
                max_tokens=self.output_lengths[n % len(self.output_lengths)],
                options=self.api_config.kserve_v2_generate,
            )
        elif self.api_config.type == APIType.Embeddings:
            batch_count = max(1, len(self.input_lengths) // self.embeddings_batch_size)
            start = (n % batch_count) * self.embeddings_batch_size
            lengths = self.input_lengths[start : start + self.embeddings_batch_size]
            texts = [self._generate_exact_length_text(length) for length in lengths]
            self._log_progress()
            return EmbeddingsAPIData.from_texts(texts, self.api_config.embeddings)
        elif self.api_config.type == APIType.Rerank:
            inputs_per_request = self.rerank_document_count + 1
            batch_count = max(1, len(self.input_lengths) // inputs_per_request)
            start = (n % batch_count) * inputs_per_request
            lengths = self.input_lengths[start : start + inputs_per_request]
            texts = [self._generate_exact_length_text(length) for length in lengths]
            self._log_progress()
            return RerankAPIData.from_query_and_documents(texts[0], texts[1:], self.api_config.rerank)
        elif self.api_config.type == APIType.VLLMGenerativeScoring:
            inputs_per_request = self.scoring_item_count + 1
            batch_count = max(1, len(self.input_lengths) // inputs_per_request)
            start = (n % batch_count) * inputs_per_request
            lengths = self.input_lengths[start : start + inputs_per_request]
            # vLLM tokenizes the query with special tokens and each item without.
            query = self._generate_exact_length_text(lengths[0])
            items = [self._generate_exact_length_text(length, add_special_tokens=False) for length in lengths[1:]]
            self._log_progress()
            return VLLMGenerativeScoringAPIData.from_query_and_items(query, items, self.api_config.vllm_generative_scoring)
        else:
            raise Exception("Unsupported API type")

    def _log_progress(self) -> None:
        self._materialized_count += 1
        now = time.monotonic()
        if self._last_progress_log_time is None or (now - self._last_progress_log_time) >= _PROGRESS_LOG_INTERVAL_SEC:
            logger.info(
                "Synthetic datagen progress: materialized %d prompts (worker pid=%d)",
                self._materialized_count,
                os.getpid(),
            )
            self._last_progress_log_time = now

    def get_data(self) -> Generator[InferenceAPIData, None, None]:
        if self.tokenizer is None:
            raise ValueError("Tokenizer is required for SyntheticDataGenerator")
        if self.api_config.type not in self.get_supported_apis():
            raise Exception("Unsupported API type")

        i = 0
        while True:
            yield LazyLoadInferenceAPIData(data_index=i)
            i += 1
