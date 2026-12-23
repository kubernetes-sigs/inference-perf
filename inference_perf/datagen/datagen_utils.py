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

from typing import Callable, List, Optional, Set, Tuple, Union

import numpy as np
from transformers import PreTrainedTokenizerBase

from inference_perf.apis.user_session import PROMPT_TOKEN_BUFFER
from inference_perf.config import Distribution, DistributionType
from inference_perf.utils.custom_tokenizer import CustomTokenizer
from inference_perf.utils.numeric.distribution import generate_distribution, sample_lengths, value_ceiling


def pregenerate_lengths(
    distribution: Union[Distribution, str],
    run_count: Optional[int],
    rng: np.random.Generator,
    per_request: int = 1,
) -> np.ndarray:
    """Pre-generate the length array for one synthetic/random IO field.

    A Distribution keeps :func:`generate_distribution`'s legacy contract
    (mean-in-bounds validation, min-shifted lognormal, clip and round into
    the config bounds) and takes the larger of the run-derived count and its
    own total_count. An expression string samples through
    :func:`sample_lengths` with the run-derived count, which is then required.
    The resolved count is multiplied by ``per_request`` for requests that
    carry several inputs each (an embeddings batch).
    """
    if isinstance(distribution, str):
        if run_count is None:
            raise ValueError("IODistribution requires total_count to be set")
        return sample_lengths(distribution, run_count * per_request, rng)
    return generate_distribution(
        distribution.min,
        distribution.max,
        distribution.mean,
        distribution.std_dev,
        effective_sample_count(run_count, distribution) * per_request,
        dist_type=distribution.type,
        rng=rng,
    )


def smallest_input_length(spec: Union[Distribution, str, None], drawn: np.ndarray) -> int:
    """The smallest input length the config allows, not the smallest one this seed drew.

    A Distribution's draws are clipped into [min, max], so a min below 1 allows an empty prompt on some seed;
    fixed sends int(mean) and ignores the bounds. Expression strings, and lengths read from a trace (no spec),
    keep the smallest length drawn.
    """
    if isinstance(spec, Distribution):
        return int(spec.mean) if spec.type == DistributionType.FIXED else spec.min
    return int(drawn.min())


def effective_sample_count(run_count: Optional[int], distribution: Distribution) -> int:
    """Resolve how many values to pre-generate for one IO distribution.

    Both the run-level count (derived from the load stages by main) and the
    optional user-supplied ``total_count`` on the distribution are floors; the
    pre-generated array must satisfy whichever is larger.

    Raises:
        ValueError: If neither count is provided.
    """
    candidates = [c for c in (run_count, distribution.total_count) if c is not None]
    if not candidates:
        raise ValueError("IODistribution requires total_count to be set")
    return max(candidates)


# What a decoder writes for bytes that do not form a complete UTF-8 character.
_REPLACEMENT_CHAR = "\ufffd"


def strip_trailing_partial_char(text: str) -> str:
    """Remove U+FFFD characters from the end of ``text``.

    Decoded random token ids can end with an id that holds only part of a multi-byte
    character, which decodes to U+FFFD. Some servers mishandle a prompt that ends this
    way. Stripping needs no new sample, so it leaves a seeded generator's random stream
    untouched. A text made only of U+FFFD is returned unchanged, so that a non-empty
    text never becomes empty.
    """
    stripped = text.rstrip(_REPLACEMENT_CHAR)
    return stripped if stripped else text


def init_vocab_sampling(tokenizer: CustomTokenizer) -> Tuple[int, Set[int], np.ndarray]:
    """Resolve a tokenizer's vocab size and build the valid-token-id pool for random sampling.

    Returns:
        (vocab_size, special_token_ids, valid_token_ids) where valid_token_ids excludes
        the tokenizer's special tokens.

    Raises:
        ValueError: If the tokenizer exposes no usable vocab-size signal, or if the
          resolved vocab size is non-positive.
    """
    hf_tokenizer = tokenizer.get_tokenizer()
    if hasattr(hf_tokenizer, "vocab_size") and hf_tokenizer.vocab_size is not None:
        vocab_size: int = hf_tokenizer.vocab_size
    elif hasattr(hf_tokenizer, "get_vocab") and callable(hf_tokenizer.get_vocab):
        vocab_size = len(hf_tokenizer.get_vocab())
    else:
        try:
            vocab_size = len(hf_tokenizer)
        except TypeError as e:
            raise ValueError(
                "Tokenizer does not have a 'vocab_size' attribute, 'get_vocab()' method, "
                "or support len() for vocabulary size. Cannot use random token generation."
            ) from e
    if vocab_size <= 0:
        raise ValueError(f"Tokenizer vocabulary size must be positive, got {vocab_size}.")

    special_token_ids: Set[int] = set(getattr(hf_tokenizer, "all_special_ids", None) or [])
    valid_token_ids = np.array([i for i in range(vocab_size) if i not in special_token_ids], dtype=np.int64)
    return vocab_size, special_token_ids, valid_token_ids


def random_token_ids(rng: np.random.Generator, valid_token_ids: np.ndarray, length: int) -> List[int]:
    """Sample `length` token IDs uniformly from `valid_token_ids` using `rng`.

    Returns an empty list when length <= 0. The returned list is plain python
    ints so callers can pass it straight to HF tokenizer decode().
    """
    if length <= 0:
        return []
    return rng.choice(valid_token_ids, size=length).tolist()  # type: ignore[no-any-return]


def _count_tokens_batch(tokenizer: CustomTokenizer, texts: List[str]) -> List[int]:
    """Token count of each text, without special tokens.

    A Hugging Face tokenizer encodes the whole list in one call, which keeps
    startup cheap on large vocabularies (Qwen2.5 has about 150k ids). Other
    tokenizers, such as the lightweight fakes in tests, fall back to one
    ``count_tokens`` call per text.
    """
    if not texts:
        return []
    hf_tokenizer = tokenizer.get_tokenizer()
    if isinstance(hf_tokenizer, PreTrainedTokenizerBase):
        return [len(ids) for ids in hf_tokenizer(texts, add_special_tokens=False).input_ids]
    return [tokenizer.count_tokens(text, add_special_tokens=False) for text in texts]


def build_word_start_token_ids(tokenizer: CustomTokenizer, valid_token_ids: np.ndarray) -> np.ndarray:
    """Token IDs whose decoded form starts with whitespace and re-tokenizes to one token.

    Used to pin the first token of a suffix when appending it to a prefix:
    a whitespace-prefixed token prevents BPE merges across the boundary,
    so ``len(decode(prefix_ids + suffix_ids))`` retokenizes exactly and the
    prefix's server-side tokens stay stable. Ids whose decoded text comes
    back as more than one token (e.g. gpt2 ids that decode to an incomplete
    UTF-8 sequence) are left out: a one-token suffix starting with one of
    them can never converge.

    Some tokenizers (e.g. T5, ALBERT, BERT) never decode a single id with
    leading whitespace. For those the pool falls back to every valid id that
    still re-tokenizes to one token.

    Raises:
        ValueError: If no valid id decodes to text that re-tokenizes to one token.
    """
    hf_tokenizer = tokenizer.get_tokenizer()
    decoded_ids: List[int] = []
    decoded_texts: List[str] = []
    for tid in valid_token_ids:
        decoded = hf_tokenizer.decode([int(tid)], skip_special_tokens=True)
        if isinstance(decoded, str):
            decoded_ids.append(int(tid))
            decoded_texts.append(decoded)

    word_start_ids = [tid for tid, text in zip(decoded_ids, decoded_texts, strict=True) if text[:1].isspace()]
    word_start_texts = [text for text in decoded_texts if text[:1].isspace()]
    counts = _count_tokens_batch(tokenizer, word_start_texts)
    word_starts = [tid for tid, count in zip(word_start_ids, counts, strict=True) if count == 1]
    if word_starts:
        return np.array(word_starts, dtype=np.int64)
    counts = _count_tokens_batch(tokenizer, decoded_texts)
    single_tokens = [tid for tid, count in zip(decoded_ids, counts, strict=True) if count == 1]
    if single_tokens:
        return np.array(single_tokens, dtype=np.int64)
    name = getattr(hf_tokenizer, "name_or_path", "") or type(hf_tokenizer).__name__
    raise ValueError(
        f"Tokenizer {name!r} has no token id whose decoded text re-tokenizes to exactly one token, "
        "so shared-prefix suffixes cannot be sized exactly."
    )


def converge_to_exact_length_text(
    tokenizer: CustomTokenizer,
    target_len: int,
    initial_tokens: List[int],
    adjust_tokens_fn: Callable[[List[int], int, int], Optional[List[int]]],
    wrap_fn: Optional[Callable[[str], str]] = None,
    add_special_tokens: bool = True,
) -> Tuple[str, List[int]]:
    """Generate text tokenizing to exactly target_len; return (text, ids).

    ``adjust_tokens_fn`` takes ``(current_tokens, current_len, target_len)``
    and returns new tokens. The returned ids let callers compose with another
    chunk at the token level instead of by string concat (which would
    re-tokenize across the boundary).

    When ``wrap_fn`` is given (e.g. a chat template), each candidate text is
    wrapped before counting and the WRAPPED text is returned, so target_len
    applies to the final string that goes on the wire. The wrapped text is
    counted with add_special_tokens=False because the wrapper embeds its own
    special tokens; the returned ids remain the unwrapped content ids.
    Callers must ensure target_len exceeds the wrapper's fixed overhead.

    Set ``add_special_tokens=False`` when the text is a fragment appended to
    another sequence (e.g. a shared-prefix suffix): the tokenizer's special
    tokens (BERT's [CLS]/[SEP], T5's </s>) belong to the whole prompt, not to
    the fragment, so counting them would make short targets unreachable.

    A text of the right length that ends in U+FFFD is not accepted while
    attempts remain. Byte-level BPE vocabularies (gpt2, Qwen) hold ids for part
    of a multi-byte character, and a tail id of that kind decodes to U+FFFD.
    vLLM streams the whole prompt back in the first chunk of a completion for
    such a prompt (vllm-project/vllm#48853), which the report then counts as
    output.

    So ``adjust_tokens_fn`` is also called with ``current_len == target_len``,
    and only then for a text that ends in U+FFFD. It must return tokens with a
    different tail, or ``None`` when it has no other candidate. On ``None``, or
    when the attempts run out, the last text of the right length is returned
    as before.
    """
    if target_len <= 0:
        return "", []

    hf_tokenizer = tokenizer.get_tokenizer()

    current_tokens = initial_tokens

    max_iterations = 20
    last_len = -1
    exact_fallback: Optional[Tuple[str, List[int]]] = None
    for _ in range(max_iterations):
        text = hf_tokenizer.decode(current_tokens, skip_special_tokens=True)
        if isinstance(text, list):
            text = " ".join(text)

        if wrap_fn is None:
            current_len = tokenizer.count_tokens(text, add_special_tokens=add_special_tokens)
        else:
            text = wrap_fn(text)
            current_len = tokenizer.count_tokens(text, add_special_tokens=False)

        if current_len == target_len:
            if not text.endswith(_REPLACEMENT_CHAR):
                return text, current_tokens
            exact_fallback = (text, list(current_tokens))

        last_len = current_len
        next_tokens = adjust_tokens_fn(current_tokens, current_len, target_len)
        if next_tokens is None:
            break
        current_tokens = next_tokens

    if exact_fallback is not None:
        return exact_fallback

    raise ValueError(
        f"Could not generate a prompt of exactly {target_len} tokens after {max_iterations} "
        f"attempts (got {last_len}). The token count did not converge: either re-tokenization keeps "
        f"merging tokens across the edited boundary, or tokenizer.pretrained_model_name_or_path "
        f"does not match the model the server is running."
    )


def generate_random_exact_length_text(
    rng: np.random.Generator,
    valid_token_ids: np.ndarray,
    tokenizer: CustomTokenizer,
    target_len: int,
    wrap_fn: Optional[Callable[[str], str]] = None,
) -> Tuple[str, List[int]]:
    """Generate random text tokenizing to exactly target_len; return (text, ids).

    With ``wrap_fn`` set, target_len applies to the wrapped text; see
    converge_to_exact_length_text.
    """
    if target_len <= 0:
        return "", []

    initial_tokens = random_token_ids(rng, valid_token_ids, target_len)
    seen_lens: List[int] = []

    def adjust_tokens(current_tokens: List[int], current_len: int, target_len: int) -> List[int]:
        # Re-tokenizing can merge a token with its neighbour, so appending or
        # trimming n tokens may move the count by n+1 and the loop can bounce
        # between target-1 and target+1 forever. When a length repeats, the
        # tail is the problem: drop it and resample fresh tokens in its place
        # instead of appending to / trimming the same tail again. A call at
        # the target length means the text ends in U+FFFD, which is the same
        # case: the tail has to go.
        stuck = current_len == target_len or current_len in seen_lens
        seen_lens.append(current_len)
        if stuck and current_tokens:
            current_tokens = current_tokens[:-1]
            current_len -= 1
        if current_len < target_len:
            current_tokens.extend(random_token_ids(rng, valid_token_ids, target_len - current_len))
            return current_tokens
        diff = current_len - target_len
        if diff < len(current_tokens):
            return current_tokens[:-diff] if diff else current_tokens
        return []

    return converge_to_exact_length_text(
        tokenizer=tokenizer,
        target_len=target_len,
        initial_tokens=initial_tokens,
        adjust_tokens_fn=adjust_tokens,
        wrap_fn=wrap_fn,
    )


def check_output_leaves_prompt_budget(output_spec: Union[int, Distribution, str], field: str, max_model_len: int) -> None:
    """Reject an output length whose ceiling leaves no room for a prompt in multi-turn chat.

    Truncation can only clamp the prompt, so an output ceiling that consumes
    the whole context would silently send empty prompts for the entire run.
    The ceiling is the value itself, a fixed Distribution's mean, any other
    Distribution's max, or an expression string's provable upper bound. An
    expression without one (``Normal(50, 10)``, or a form the bounds walk
    can't reason about) is rejected: the check has to hold for every draw.
    """
    limit = max_model_len - PROMPT_TOKEN_BUFFER
    ceiling = value_ceiling(output_spec)
    if isinstance(output_spec, str):
        if ceiling is None or ceiling >= limit:
            raise ValueError(
                f"{field} {output_spec!r} is not provably at most {limit - 1} tokens, so it can leave no room for a "
                f"prompt within max_model_len ({max_model_len}) after reserving the {PROMPT_TOKEN_BUFFER} token safety "
                f"buffer. Bound it, e.g. 'Min({output_spec}, {limit - 1})', or raise max_model_len."
            )
        return

    assert ceiling is not None
    if isinstance(output_spec, int):
        desc = field
    elif output_spec.type == DistributionType.FIXED:
        desc, ceiling = f"{field}.mean", float(int(output_spec.mean))
    else:
        desc = f"{field}.max"
    if ceiling >= limit:
        raise ValueError(
            f"{desc} ({int(ceiling)}) leaves no room for a prompt within max_model_len ({max_model_len}) after "
            f"reserving the {PROMPT_TOKEN_BUFFER} token safety buffer. Lower it below {limit} or raise max_model_len."
        )
