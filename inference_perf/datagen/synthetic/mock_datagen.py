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
from typing import Generator, List, Optional
from inference_perf.config import APIConfig, APIType, DataConfig, RerankConfig
from inference_perf.datagen.base import DataGenerator
from inference_perf.apis import (
    AnthropicMessagesAPIData,
    AudioTranscriptionAPIData,
    AudioTranslationAPIData,
    ChatCompletionAPIData,
    ChatMessage,
    CompletionAPIData,
    EmbeddingsAPIData,
    VLLMGenerativeScoringAPIData,
    InferenceAPIData,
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
from inference_perf.payloads import SyntheticAudioSpec
from inference_perf.utils.custom_tokenizer import CustomTokenizer


class MockDataGenerator(DataGenerator):
    def __init__(self, api_config: APIConfig, config: DataConfig, tokenizer: Optional[CustomTokenizer]) -> None:
        super().__init__(api_config, config, tokenizer)

    def get_supported_apis(self) -> List[APIType]:
        return [
            APIType.Completion,
            APIType.Chat,
            APIType.AnthropicMessages,
            APIType.Responses,
            APIType.Embeddings,
            APIType.Rerank,
            APIType.SGLangGenerate,
            APIType.OllamaGenerate,
            APIType.OllamaChat,
            APIType.AudioTranscription,
            APIType.AudioTranslation,
            APIType.VLLMGenerativeScoring,
            APIType.TGIGenerate,
            APIType.Pooling,
            APIType.KServeV2Infer,
            APIType.KServeV2Generate,
        ]

    def get_data(self) -> Generator[InferenceAPIData, None, None]:
        i = 0
        if self.api_config.type == APIType.Completion:
            while True:
                i += 1
                yield CompletionAPIData(prompt=f"1 2 3 {i}")
        elif self.api_config.type == APIType.Chat:
            while True:
                i += 1
                yield ChatCompletionAPIData(messages=[ChatMessage(role="user", content=f"mock prompt {i}")])
        elif self.api_config.type == APIType.AnthropicMessages:
            while True:
                i += 1
                yield AnthropicMessagesAPIData(messages=[ChatMessage(role="user", content=f"mock prompt {i}")])
        elif self.api_config.type == APIType.Responses:
            while True:
                i += 1
                yield ResponsesAPIData(messages=[ChatMessage(role="user", content=f"mock prompt {i}")])
        elif self.api_config.type == APIType.Embeddings:
            options = self.api_config.embeddings
            batch_size = options.batch_size if options else 1
            while True:
                i += 1
                yield EmbeddingsAPIData.from_texts([f"mock prompt {i}-{j}" for j in range(batch_size)], options)
        elif self.api_config.type == APIType.Rerank:
            rerank_options = self.api_config.rerank
            document_count = (rerank_options or RerankConfig()).document_count
            while True:
                i += 1
                documents = [f"mock document {i}-{j}" for j in range(document_count)]
                yield RerankAPIData.from_query_and_documents(f"mock query {i}", documents, rerank_options)
        elif self.api_config.type == APIType.SGLangGenerate:
            while True:
                i += 1
                yield SGLangGenerateAPIData(prompt=f"1 2 3 {i}")
        elif self.api_config.type == APIType.OllamaGenerate:
            while True:
                i += 1
                yield OllamaGenerateAPIData(prompt=f"1 2 3 {i}")
        elif self.api_config.type == APIType.OllamaChat:
            while True:
                i += 1
                yield OllamaChatAPIData(messages=[ChatMessage(role="user", content=f"mock prompt {i}")])
        elif self.api_config.type == APIType.AudioTranscription:
            while True:
                yield AudioTranscriptionAPIData(audio=SyntheticAudioSpec(duration=1.0, insertion_point=0.0))
        elif self.api_config.type == APIType.AudioTranslation:
            while True:
                yield AudioTranslationAPIData(audio=SyntheticAudioSpec(duration=1.0, insertion_point=0.0))
        elif self.api_config.type == APIType.VLLMGenerativeScoring:
            scoring_options = self.api_config.vllm_generative_scoring
            item_count = scoring_options.item_count if scoring_options else 1
            while True:
                i += 1
                items = [f"mock item {i}-{j}" for j in range(item_count)]
                yield VLLMGenerativeScoringAPIData.from_query_and_items(f"mock query {i}", items, scoring_options)
        elif self.api_config.type == APIType.TGIGenerate:
            while True:
                i += 1
                yield TGIGenerateAPIData(prompt=f"1 2 3 {i}")
        elif self.api_config.type == APIType.Pooling:
            while True:
                i += 1
                yield PoolingAPIData(input=f"mock prompt {i}")
        elif self.api_config.type == APIType.KServeV2Infer:
            infer_options = self.api_config.kserve_v2_infer
            use_ids = infer_options is not None and is_integer_input_datatype(infer_options.input_datatype)
            while True:
                i += 1
                yield KServeV2InferAPIData.from_prompt(
                    prompt=f"1 2 3 {i}",
                    options=infer_options,
                    prompt_token_ids=[1, 2, 3, i] if use_ids else None,
                )
        elif self.api_config.type == APIType.KServeV2Generate:
            gen_options = self.api_config.kserve_v2_generate
            while True:
                i += 1
                yield KServeV2GenerateAPIData.from_prompt(prompt=f"1 2 3 {i}", options=gen_options)
        else:
            raise Exception("Unsupported API type")

    def is_io_distribution_supported(self) -> bool:
        return False

    def is_shared_prefix_supported(self) -> bool:
        return False
