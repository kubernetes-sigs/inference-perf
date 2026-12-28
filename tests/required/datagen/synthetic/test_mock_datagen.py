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
import pytest

from inference_perf.apis import (
    AudioTranscriptionAPIData,
    AudioTranslationAPIData,
    ClassifyAPIData,
    EmbeddingsAPIData,
    VLLMGenerativeScoringAPIData,
    OllamaChatAPIData,
    OllamaGenerateAPIData,
    PoolingAPIData,
    RerankAPIData,
    ResponsesAPIData,
    SGLangGenerateAPIData,
    TGIGenerateAPIData,
)
from inference_perf.config import (
    APIConfig,
    APIType,
    ClassifyConfig,
    DataConfig,
    DataGenType,
    EmbeddingsConfig,
    VLLMGenerativeScoringConfig,
    RerankConfig,
)
from inference_perf.datagen.synthetic.mock_datagen import MockDataGenerator
from inference_perf.payloads import SyntheticAudioSpec


# Mock classification sends a single string by default and distinct strings for a batch of two.
@pytest.mark.parametrize("options", [None, ClassifyConfig(batch_size=2)])
def test_mock_datagen_classify(options: ClassifyConfig | None) -> None:
    api = APIConfig(type=APIType.Classify, classify=options)
    generator = MockDataGenerator(api, DataConfig(type=DataGenType.Mock), None)

    data = next(generator.get_data())

    assert isinstance(data, ClassifyAPIData)
    assert data.input == ("mock prompt 1-0" if options is None else ["mock prompt 1-0", "mock prompt 1-1"])


def test_mock_datagen_embeddings_single_input() -> None:
    generator = MockDataGenerator(APIConfig(type=APIType.Embeddings), DataConfig(type=DataGenType.Mock), None)

    data = next(generator.get_data())

    assert isinstance(data, EmbeddingsAPIData)
    assert data.input == "mock prompt 1-0"


def test_mock_datagen_embeddings_batch_and_options() -> None:
    api_config = APIConfig(type=APIType.Embeddings, embeddings=EmbeddingsConfig(batch_size=3, dimensions=64))
    generator = MockDataGenerator(api_config, DataConfig(type=DataGenType.Mock), None)

    data = next(generator.get_data())

    assert isinstance(data, EmbeddingsAPIData)
    assert data.input == ["mock prompt 1-0", "mock prompt 1-1", "mock prompt 1-2"]
    assert data.dimensions == 64


def test_mock_datagen_rerank_default_document_count() -> None:
    generator = MockDataGenerator(APIConfig(type=APIType.Rerank), DataConfig(type=DataGenType.Mock), None)

    data = next(generator.get_data())

    assert isinstance(data, RerankAPIData)
    assert data.query == "mock query 1"
    assert len(data.documents) == 10
    assert data.documents[0] == "mock document 1-0"


def test_mock_datagen_rerank_document_count_and_options() -> None:
    api_config = APIConfig(type=APIType.Rerank, rerank=RerankConfig(document_count=3, top_n=2))
    generator = MockDataGenerator(api_config, DataConfig(type=DataGenType.Mock), None)

    data = next(generator.get_data())

    assert isinstance(data, RerankAPIData)
    assert data.query == "mock query 1"
    assert data.documents == ["mock document 1-0", "mock document 1-1", "mock document 1-2"]
    assert data.top_n == 2


# api.type responses -> the first request is a /v1/responses request with one user message, "mock prompt 1".
def test_mock_datagen_responses() -> None:
    generator = MockDataGenerator(APIConfig(type=APIType.Responses), DataConfig(type=DataGenType.Mock), None)

    data = next(generator.get_data())

    assert isinstance(data, ResponsesAPIData)
    assert [(m.role, m.content) for m in data.messages] == [("user", "mock prompt 1")]


# api.type sglang_generate -> the first request is a /generate request with prompt "1 2 3 1".
def test_mock_datagen_sglang_generate() -> None:
    generator = MockDataGenerator(APIConfig(type=APIType.SGLangGenerate), DataConfig(type=DataGenType.Mock), None)

    data = next(generator.get_data())

    assert isinstance(data, SGLangGenerateAPIData)
    assert data.prompt == "1 2 3 1"


# api.type vllm_generative_scoring with 2 items and label token ids [7] -> the first request scores
# "mock item 1-0" and "mock item 1-1" against "mock query 1" by [7].
def test_mock_datagen_generative_scoring() -> None:
    options = VLLMGenerativeScoringConfig(item_count=2, label_token_ids=[7])
    generator = MockDataGenerator(
        APIConfig(type=APIType.VLLMGenerativeScoring, vllm_generative_scoring=options), DataConfig(type=DataGenType.Mock), None
    )

    data = next(generator.get_data())

    assert isinstance(data, VLLMGenerativeScoringAPIData)
    assert (data.query, data.items, data.label_token_ids) == ("mock query 1", ["mock item 1-0", "mock item 1-1"], [7])


# api.type vllm_generative_scoring in a config built without validation, so without its options -> the first
# request fails with the config error instead of sending requests the server rejects.
def test_mock_datagen_generative_scoring_without_options() -> None:
    api_config = APIConfig.model_construct(type=APIType.VLLMGenerativeScoring, vllm_generative_scoring=None)
    generator = MockDataGenerator(api_config, DataConfig(type=DataGenType.Mock), None)

    with pytest.raises(ValueError, match="label_token_ids is required"):
        next(generator.get_data())


# api.type tgi_generate -> the first request is a TGI /generate request with prompt "1 2 3 1".
def test_mock_datagen_tgi_generate() -> None:
    generator = MockDataGenerator(APIConfig(type=APIType.TGIGenerate), DataConfig(type=DataGenType.Mock), None)

    data = next(generator.get_data())

    assert isinstance(data, TGIGenerateAPIData)
    assert data.prompt == "1 2 3 1"


# api.type pooling -> the first request is a /pooling request with input "mock prompt 1".
def test_mock_datagen_pooling() -> None:
    generator = MockDataGenerator(APIConfig(type=APIType.Pooling), DataConfig(type=DataGenType.Mock), None)

    data = next(generator.get_data())

    assert isinstance(data, PoolingAPIData)
    assert data.input == "mock prompt 1"


# api.type ollama_generate -> the first request is an /api/generate request with prompt "1 2 3 1".
def test_mock_datagen_ollama_generate() -> None:
    generator = MockDataGenerator(APIConfig(type=APIType.OllamaGenerate), DataConfig(type=DataGenType.Mock), None)

    data = next(generator.get_data())

    assert isinstance(data, OllamaGenerateAPIData)
    assert data.prompt == "1 2 3 1"


# api.type ollama_chat -> the first request is an /api/chat request with one user message "mock prompt 1".
def test_mock_datagen_ollama_chat() -> None:
    generator = MockDataGenerator(APIConfig(type=APIType.OllamaChat), DataConfig(type=DataGenType.Mock), None)

    data = next(generator.get_data())

    assert isinstance(data, OllamaChatAPIData)
    assert [(m.role, m.content) for m in data.messages] == [("user", "mock prompt 1")]


# api.type audio_transcription -> yields AudioTranscriptionAPIData with a 1.0s SyntheticAudioSpec.
def test_mock_datagen_audio_transcription() -> None:
    generator = MockDataGenerator(APIConfig(type=APIType.AudioTranscription), DataConfig(type=DataGenType.Mock), None)

    data = next(generator.get_data())

    assert isinstance(data, AudioTranscriptionAPIData)
    assert isinstance(data.audio, SyntheticAudioSpec)
    assert data.audio.duration == 1.0


# api.type audio_translation -> yields AudioTranslationAPIData with a 1.0s SyntheticAudioSpec.
def test_mock_datagen_audio_translation() -> None:
    generator = MockDataGenerator(APIConfig(type=APIType.AudioTranslation), DataConfig(type=DataGenType.Mock), None)

    data = next(generator.get_data())

    assert isinstance(data, AudioTranslationAPIData)
    assert isinstance(data.audio, SyntheticAudioSpec)
    assert data.audio.duration == 1.0
