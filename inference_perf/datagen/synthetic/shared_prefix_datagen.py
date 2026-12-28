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
from itertools import count
from typing import ClassVar, Dict, Generator, Iterator, List, Optional, Tuple, Union

import numpy as np

from inference_perf.apis.base import InferenceAPIData, LazyLoadInferenceAPIData
from inference_perf.apis.completion import CompletionAPIData
from inference_perf.apis.chat import ChatCompletionAPIData, ChatMessage
from inference_perf.apis.responses import ResponsesAPIData
from inference_perf.apis.user_session import (
    PROMPT_TOKEN_BUFFER,
    LocalResponsesUserSession,
    LocalTokenIdUserSession,
    LocalUserSession,
    UserSessionCompletionAPIData,
    UserSessionResponsesAPIData,
    UserSessionVLLMGenerateAPIData,
)
from inference_perf.apis.vllm_generate import VLLMGenerateAPIData
from inference_perf.config import (
    APIConfig,
    APIType,
    DataConfig,
    Distribution,
    SyntheticMultimodalDatagenConfig,
)
from inference_perf.datagen.multimodal_sampling import (
    resolution_to_wh,
    sample_audio_duration,
    sample_image_resolution,
    sample_insertion_point,
    sample_video_profile,
)
from inference_perf.payloads import (
    ImageRepresentation,
    MultimodalSpec,
    SyntheticAudioSpec,
    SyntheticFramesVideoSpec,
    SyntheticImageSpec,
    SyntheticMp4VideoSpec,
    VideoRepresentation,
    VideoSpecUnion,
)
from inference_perf.utils.custom_tokenizer import CustomTokenizer
from inference_perf.utils.numeric.distribution import sample_lengths, sample_values

from ..base import DataGenerator, LazyLoadDataMixin
from ..datagen_utils import (
    build_word_start_token_ids,
    check_output_leaves_prompt_budget,
    converge_to_exact_length_text,
    generate_random_exact_length_text,
    init_vocab_sampling,
    random_token_ids,
)

logger = logging.getLogger(__name__)


# Shared Prefix Generator generates shared prefix in the prompts that are sent.
# This can be used to benchmark prefix caching cases.
class SharedPrefixDataGenerator(DataGenerator, LazyLoadDataMixin):
    # LocalUserSession is process-global, so each generator needs a distinct
    # namespace when multiple generators are materialized in one process. A
    # process-local counter is deterministic and survives pickling as the
    # already-assigned string on each generator instance.
    _session_namespace_counter: ClassVar[Iterator[int]] = count()

    @staticmethod
    def _resolve_length(
        param: Union[int, Distribution, str],
        legacy_dist: Optional[Distribution] = None,
    ) -> Union[int, Distribution, str]:
        """Resolve a length field plus its optional legacy distribution into the value to sample from.

        The legacy field only applies when the inline field was left as a
        plain int (the config validator rejects the ambiguous combinations);
        sample_lengths handles each resulting form.
        """
        if isinstance(param, int) and legacy_dist is not None:
            return legacy_dist
        return param

    def __init__(
        self,
        api_config: APIConfig,
        config: DataConfig,
        tokenizer: Optional[CustomTokenizer],
        seed: Optional[int] = None,
    ) -> None:
        super().__init__(api_config, config, tokenizer)

        if self.tokenizer is None:
            raise ValueError("Tokenizer is required for SharedPrefixDataGenerator but was not initialized.")

        self.vocab_size, self.special_token_ids, self.valid_token_ids = init_vocab_sampling(self.tokenizer)
        # vLLM's /inference/v1/generate takes the prompt as token ids: they are drawn and sent as they are.
        self.token_ids_only: bool = api_config.type == APIType.VLLMGenerate
        if not self.token_ids_only:
            # Decodes the whole vocabulary, and only text prompts use it.
            self.word_start_token_ids = build_word_start_token_ids(self.tokenizer, self.valid_token_ids)

        if self.shared_prefix is None:
            raise ValueError("Shared Prefix config is required for SharedPrefixDataGenerator")

        self.num_groups: int = self.shared_prefix.num_groups
        self.num_prompts_per_group: int = self.shared_prefix.num_prompts_per_group
        self.enable_multi_turn_chat: bool = self.shared_prefix.enable_multi_turn_chat
        if self.enable_multi_turn_chat and api_config.type == APIType.Chat:
            raise ValueError("shared_prefix enable_multi_turn_chat supports only api.type completion/responses/vllm_generate")
        # Keep the default aligned with ConversationReplayDataGenerator.  The
        # optional config value lets multi-turn shared-prefix runs use the
        # target model's actual context window when it is smaller.
        self.max_model_len: int = self.shared_prefix.max_model_len or 225000
        self.session_namespace: str = f"shared_prefix_generator_{next(SharedPrefixDataGenerator._session_namespace_counter)}"

        # Deterministic seeded RNG: data.shared_prefix.seed when set, else the run's load.base_seed (seed).
        self.rng: np.random.Generator = np.random.default_rng(
            self.shared_prefix.seed if self.shared_prefix.seed is not None else seed
        )

        self.prefix_multimodal: Optional[SyntheticMultimodalDatagenConfig] = self.shared_prefix.multimodal
        self.payload_multimodal: Optional[SyntheticMultimodalDatagenConfig] = config.multimodal
        takes = {APIType.VLLMGenerate: "token ids", APIType.Responses: "text"}.get(api_config.type)
        if takes and (self.prefix_multimodal or self.payload_multimodal):
            raise ValueError(
                f"shared_prefix multimodal is not supported with api.type {api_config.type.value}, which takes {takes} only"
            )

        # Resolve each length field to the value to sample from
        system_prompt_spec = self._resolve_length(self.shared_prefix.system_prompt_len)
        question_spec = self._resolve_length(self.shared_prefix.question_len, self.shared_prefix.question_distribution)
        output_spec = self._resolve_length(self.shared_prefix.output_len, self.shared_prefix.output_distribution)

        if self.enable_multi_turn_chat:
            # A token-id session reserves nothing on top of the output (UserSessionVLLMGenerateAPIData).
            buffer = 0 if self.token_ids_only else PROMPT_TOKEN_BUFFER
            check_output_leaves_prompt_budget(output_spec, "output_len", self.max_model_len, buffer)

        # Generate per-group system prompt lengths
        self.system_prompt_lens_per_group: List[int] = sample_lengths(system_prompt_spec, self.num_groups, self.rng).tolist()

        # Generate separate distributions for each group
        self.question_len_list_per_group: List[List[int]] = []
        self.output_len_list_per_group: List[List[int]] = []

        for _ in range(self.num_groups):
            question_lens = sample_lengths(question_spec, self.num_prompts_per_group, self.rng)
            self.question_len_list_per_group.append(question_lens.tolist())

            output_lens = sample_lengths(output_spec, self.num_prompts_per_group, self.rng)
            self.output_len_list_per_group.append(output_lens.tolist())

        # Per-prompt storage, all parallel (same length after _generate_prompts).
        # ``prompts[i]`` is the full prompt text (prefix + " " + question);
        # ``prefix_texts[i]`` is just the shared system prompt portion (empty
        # string when no prefix is configured). ``question_texts[i]`` is the
        # exact remainder of the combined decode after that prefix, preserving
        # tokenizer-specific boundary text. ``prompt_groups[i]`` is the group_id
        # used to look up per-group prefix multimodal specs.
        self.prompts: List[str] = []
        self.prefix_texts: List[str] = []
        self.question_texts: List[str] = []
        self.prompt_groups: List[int] = []

        # Prefix-side multimodal spec per group, sampled once at init. Reused
        # across all requests in the group; combined with deterministic byte
        # materialization in chat.py, this gives identical wire bytes across
        # requests in a group → server prefix-cache hits.
        self.prefix_specs_by_group: Dict[int, MultimodalSpec] = {}

        # api.type vllm_generate only, in place of the texts: each prompt's prefix and question ids.
        self.prefix_ids: List[List[int]] = []
        self.question_ids: List[List[int]] = []

        self.user_sessions: List[LocalUserSession] = []
        self.flat_output_lens: List[int] = []
        if self.token_ids_only:
            self._generate_prompt_ids()
        else:
            self._generate_prompts()

    def get_supported_apis(self) -> List[APIType]:
        return [APIType.Completion, APIType.Chat, APIType.VLLMGenerate, APIType.Responses]

    def is_io_distribution_supported(self) -> bool:
        return True

    def is_shared_prefix_supported(self) -> bool:
        return True

    def is_preferred_worker_requested(self) -> bool:
        return True if self.enable_multi_turn_chat else False

    def preferred_worker_count(self) -> Optional[int]:
        # get_data pins request i to worker i % num_groups.
        return self.num_groups if self.enable_multi_turn_chat else None

    def _sample_payload_spec(self) -> Optional[MultimodalSpec]:
        """Sample a fresh payload-side multimodal spec for one request."""
        if not self.payload_multimodal:
            return None
        return _sample_spec(self.payload_multimodal, self.rng)

    def load_lazy_data(self, data: LazyLoadInferenceAPIData) -> InferenceAPIData:
        i = data.data_index % len(self.prompt_groups)
        output_len = self.flat_output_lens[i]

        if self.prefix_multimodal or self.payload_multimodal:
            if self.enable_multi_turn_chat:
                raise NotImplementedError("Multimodal multi-turn shared prefix is not supported yet.")

            group_id = self.prompt_groups[i]
            prefix_text = self.prefix_texts[i]
            question_text = self.question_texts[i]
            return ChatCompletionAPIData(
                messages=[ChatMessage(role="user", content=question_text)],
                prefix_text=prefix_text or None,
                prefix_multimodal_spec=self.prefix_specs_by_group.get(group_id),
                prefix_cache_key=group_id if self.prefix_multimodal else None,
                multimodal_spec=self._sample_payload_spec(),
                max_tokens=output_len,
            )

        if self.enable_multi_turn_chat:
            user_id = data.data_index % len(self.user_sessions)
            round = data.data_index // len(self.user_sessions)
            session = self.user_sessions[user_id]
            registered_session = LocalUserSession._instances.get(session.user_session_id)
            if registered_session is not session:
                # LoadGenerator clears the process-local session registry between
                # stages. Recreate the session from the immutable shared prefix
                # so the next stage starts a fresh conversation instead of using
                # a bare session or carrying over the previous stage's history.
                session = self._new_session(session.user_session_id, i)
                self.user_sessions[user_id] = session
                LocalUserSession._instances[session.user_session_id] = session

            if self.token_ids_only:
                return UserSessionVLLMGenerateAPIData(
                    token_ids=self.question_ids[i],
                    max_tokens=output_len,
                    user_session_id=session.user_session_id,
                    target_round=round,
                )
            if self.api_config.type == APIType.Responses:
                return UserSessionResponsesAPIData(
                    messages=[ChatMessage(role="user", content=self.question_texts[i])],
                    max_tokens=output_len,
                    user_session_id=session.user_session_id,
                    target_round=round,
                    stateful=self.api_config.responses is not None and self.api_config.responses.stateful,
                )
            return UserSessionCompletionAPIData(
                prompt=self.question_texts[i],
                max_tokens=output_len,
                user_session_id=session.user_session_id,
                target_round=round,
            )

        if self.token_ids_only:
            return VLLMGenerateAPIData(token_ids=self.prefix_ids[i] + self.question_ids[i], max_tokens=output_len)
        if self.api_config.type == APIType.Chat:
            return ChatCompletionAPIData(messages=[ChatMessage(role="user", content=self.prompts[i])], max_tokens=output_len)
        if self.api_config.type == APIType.Responses:
            return ResponsesAPIData(messages=[ChatMessage(role="user", content=self.prompts[i])], max_tokens=output_len)
        return CompletionAPIData(prompt=self.prompts[i], max_tokens=output_len)

    def get_data(self) -> Generator[InferenceAPIData, None, None]:
        if not self.prompt_groups:
            return

        i = 0
        while True:
            preferred_worker_id = i % self.num_groups if self.enable_multi_turn_chat else -1
            yield LazyLoadInferenceAPIData(data_index=i, preferred_worker_id=preferred_worker_id)
            i += 1

    def _generate_random_token_ids(self, length: int) -> List[int]:
        """Generates a list of random token IDs of a specified length."""
        return random_token_ids(self.rng, self.valid_token_ids, length)

    def _sample_suffix_ids(self, length: int) -> List[int]:
        """Sample suffix IDs decoding to exactly ``length`` tokens, first token word-start.

        The first token is word-start so the suffix decodes with a leading whitespace
        character, preventing BPE merges across the prefix/suffix boundary. The
        convergence loop then settles the rest of the suffix to the exact count
        regardless of random-token roundtrip drift. The suffix is counted without
        special tokens because it is appended to the prefix, which already
        carries them.
        """
        if length <= 0:
            return []
        if self.tokenizer is None:
            raise ValueError("Tokenizer is required for sampling suffix IDs.")
        initial = [int(self.rng.choice(self.word_start_token_ids))]
        if length > 1:
            initial += random_token_ids(self.rng, self.valid_token_ids, length - 1)

        seen_lens: List[int] = []

        def adjust(current: List[int], current_len: int, target_len: int) -> Optional[List[int]]:
            # Re-tokenizing can merge a token with its neighbour, so appending or trimming
            # n ids can move the count by n+1 and the loop bounces between target-1 and
            # target+1. When a length repeats the tail is the problem: drop it and resample
            # in its place. The word-start first id is never dropped. A call at the target
            # length means the text ends in U+FFFD: the tail is resampled the same way, and
            # a suffix that is only the word-start id has no other candidate.
            if current_len == target_len and len(current) <= 1:
                return None
            stuck = current_len == target_len or current_len in seen_lens
            seen_lens.append(current_len)
            if stuck and len(current) > 1:
                current = current[:-1]
                current_len -= 1
            if current_len < target_len:
                current.extend(random_token_ids(self.rng, self.valid_token_ids, target_len - current_len))
                return current
            diff = current_len - target_len
            # Preserve the word-start first token so the boundary stays stable.
            if diff < len(current) - 1:
                return current[:-diff] if diff else current
            return current[:1]

        _, ids = converge_to_exact_length_text(
            tokenizer=self.tokenizer,
            target_len=length,
            initial_tokens=initial,
            adjust_tokens_fn=adjust,
            add_special_tokens=False,
        )
        return ids

    def _new_session(self, user_session_id: str, i: int) -> LocalUserSession:
        """A session at prompt ``i``'s shared prefix, with no turns yet."""
        if self.token_ids_only:
            return LocalTokenIdUserSession(user_session_id, self.prefix_ids[i], self.max_model_len)
        if self.api_config.type == APIType.Responses:
            return LocalResponsesUserSession(
                user_session_id, system_prompt=self.prefix_texts[i], tokenizer=self.tokenizer, max_model_len=self.max_model_len
            )
        return LocalUserSession(
            user_session_id=user_session_id,
            context=self.prefix_texts[i],
            system_prompt=self.prefix_texts[i],
            tokenizer=self.tokenizer,
            max_model_len=self.max_model_len,
            accumulate_history=True,
            preserve_initial_prompt_boundary=True,
        )

    def _generate_prompt_ids(self) -> None:
        """Draws each group's prefix and each prompt's question as token ids, for api.type vllm_generate.

        The route takes the ids as they are, so each length is exact and nothing is decoded or re-tokenized.
        """
        for group_id in range(self.num_groups):
            prefix_ids = self._generate_random_token_ids(self.system_prompt_lens_per_group[group_id])
            for question_len in self.question_len_list_per_group[group_id]:
                self.prefix_ids.append(prefix_ids)
                self.question_ids.append(self._generate_random_token_ids(question_len))
                self.prompt_groups.append(group_id)
            self.flat_output_lens.extend(self.output_len_list_per_group[group_id])

        # Shuffled with the seeded RNG, as the texts are. A session is named after its prompt's place before the shuffle.
        indices = self.rng.permutation(len(self.prompt_groups))
        self.prefix_ids = [self.prefix_ids[i] for i in indices]
        self.question_ids = [self.question_ids[i] for i in indices]
        self.prompt_groups = [self.prompt_groups[i] for i in indices]
        self.flat_output_lens = [self.flat_output_lens[i] for i in indices]
        if self.enable_multi_turn_chat:
            for i, k in enumerate(indices):
                session = self._new_session(f"{self.session_namespace}_user_session_{k}", i)
                self.user_sessions.append(session)
                LocalUserSession._instances[session.user_session_id] = session

    def _generate_exact_length_text(self, target_len: int) -> Tuple[str, List[int]]:
        """Generates a string + its underlying token IDs, tokenizing to exactly target_len."""
        if self.tokenizer is None:
            raise ValueError("Tokenizer is required for generating exact length prompts.")
        return generate_random_exact_length_text(self.rng, self.valid_token_ids, self.tokenizer, target_len)

    def _generate_prompts(self) -> None:
        """Pre-generates all per-group prefix texts/specs and per-prompt question texts."""
        if self.tokenizer is None:
            raise ValueError("Tokenizer is not available for generating prompts.")

        if self.shared_prefix is None:
            raise ValueError("Shared prefix is not available for generating prompts.")

        hf_tokenizer = self.tokenizer.get_tokenizer()

        for group_id in range(self.num_groups):
            sys_prompt_len = self.system_prompt_lens_per_group[group_id]
            shared_prefix_text, shared_prefix_ids = self._generate_exact_length_text(sys_prompt_len)

            if self.prefix_multimodal:
                # Sample the prefix-side spec once per group. Bytes are
                # materialized at request time in chat.py with deterministic
                # per-instance seeding (seeded by group_id via
                # ``ChatCompletionAPIData.prefix_cache_key``), so requests in
                # this group produce identical wire bytes (server prefix-cache
                # hits) while across-group bytes diverge.
                self.prefix_specs_by_group[group_id] = _sample_spec(self.prefix_multimodal, self.rng)

            for prompt_id in range(self.num_prompts_per_group):
                q_len = self.question_len_list_per_group[group_id][prompt_id]
                suffix_ids = self._sample_suffix_ids(q_len)
                full_text = hf_tokenizer.decode(shared_prefix_ids + suffix_ids, skip_special_tokens=True)
                full_text_str = full_text if isinstance(full_text, str) else " ".join(full_text)
                question_text = hf_tokenizer.decode(suffix_ids, skip_special_tokens=True)
                question_text_str = question_text if isinstance(question_text, str) else " ".join(question_text)
                if full_text_str.startswith(shared_prefix_text):
                    # The combined decode is authoritative at the token
                    # boundary: BPE tokenizers may decode the suffix with a
                    # boundary string that differs from an independent decode
                    # (for example ``::`` or leading whitespace). Preserve
                    # that remainder so the first request reproduces the
                    # generated full prompt exactly. Fall back to the
                    # independent suffix when the tokenizer does not retain
                    # the prefix text verbatim.
                    question_text_str = full_text_str[len(shared_prefix_text) :]

                self.prompts.append(full_text_str)
                self.prefix_texts.append(shared_prefix_text)
                self.question_texts.append(question_text_str)
                self.prompt_groups.append(group_id)

                if self.enable_multi_turn_chat:
                    # Multi-turn is text-only (multimodal+multi-turn raises in
                    # load_lazy_data). The shared prefix serves as the session's
                    # initial context.
                    k = self.num_prompts_per_group * group_id + prompt_id
                    session = self._new_session(f"{self.session_namespace}_user_session_{k}", k)
                    self.user_sessions.append(session)
                    LocalUserSession._instances[session.user_session_id] = session

        # Flatten output lengths to match prompts ordering
        self.flat_output_lens = [
            self.output_len_list_per_group[g][p] for g in range(self.num_groups) for p in range(self.num_prompts_per_group)
        ]

        # Shuffle using seeded RNG for reproducibility. Group ids and prefix
        # texts shuffle alongside so per-prompt lookups remain consistent.
        indices = self.rng.permutation(len(self.prompts))
        self.prompts = [self.prompts[i] for i in indices]
        self.prefix_texts = [self.prefix_texts[i] for i in indices]
        self.question_texts = [self.question_texts[i] for i in indices]
        self.prompt_groups = [self.prompt_groups[i] for i in indices]
        self.flat_output_lens = [self.flat_output_lens[i] for i in indices]
        if self.enable_multi_turn_chat:
            self.user_sessions = [self.user_sessions[i] for i in indices]


def _sample_spec(cfg: SyntheticMultimodalDatagenConfig, rng: np.random.Generator) -> MultimodalSpec:
    """Sample a ``MultimodalSpec`` from a multimodal config block.

    Shared between prefix-side (sampled once per group at init) and
    payload-side (sampled fresh per request).
    """
    spec = MultimodalSpec()

    img_cfg = cfg.image
    if img_cfg and img_cfg.count:
        count = int(sample_values(img_cfg.count, 1, rng, integer=True)[0])
        for _ in range(count):
            w, h = sample_image_resolution(img_cfg, rng)
            spec.images.append(
                SyntheticImageSpec(
                    width=w,
                    height=h,
                    insertion_point=sample_insertion_point(img_cfg.insertion_point, rng),
                    representation=img_cfg.representation,
                )
            )

    vid_cfg = cfg.video
    if vid_cfg and vid_cfg.count:
        count = int(sample_values(vid_cfg.count, 1, rng, integer=True)[0])
        for _ in range(count):
            profile = sample_video_profile(vid_cfg, rng)
            w, h = resolution_to_wh(profile.resolution)
            insertion_point = sample_insertion_point(vid_cfg.insertion_point, rng)
            video_spec: VideoSpecUnion
            if vid_cfg.representation == VideoRepresentation.MP4:
                video_spec = SyntheticMp4VideoSpec(width=w, height=h, frames=profile.frames, insertion_point=insertion_point)
            else:
                video_spec = SyntheticFramesVideoSpec(
                    width=w,
                    height=h,
                    frames=profile.frames,
                    insertion_point=insertion_point,
                    frame_representation=(
                        ImageRepresentation.JPEG
                        if vid_cfg.representation == VideoRepresentation.JPEG_FRAMES
                        else ImageRepresentation.PNG
                    ),
                )
            spec.videos.append(video_spec)

    aud_cfg = cfg.audio
    if aud_cfg and aud_cfg.count:
        count = int(sample_values(aud_cfg.count, 1, rng, integer=True)[0])
        for _ in range(count):
            spec.audios.append(
                SyntheticAudioSpec(
                    duration=sample_audio_duration(aud_cfg, rng),
                    insertion_point=sample_insertion_point(aud_cfg.insertion_point, rng),
                )
            )

    return spec
