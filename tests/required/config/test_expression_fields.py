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
"""Expression strings as config values for length and IO distribution fields.

The fields that accepted int/Distribution also accept an expression string
(``"floor(Uniform(256, 768))"``), validated at config-load time. Dataset generators
use the IO distribution's min/max as filter bounds, so strings there are a
config error rather than a runtime crash.
"""

import logging
import pickle

import pytest
from pydantic import ValidationError

from inference_perf.config import (
    Config,
    ConversationReplayConfig,
    DataConfig,
    DataGenType,
    Distribution,
    DistributionType,
    ImageDatagenConfig,
    SharedPrefix,
    SyntheticAgenticConfig,
    SyntheticMultimodalDatagenConfig,
)
from inference_perf.config.common import check_seconds
from inference_perf.utils.numeric.distribution import value_bounds


class TestSharedPrefixLengthExpressions:
    # Each length field accepts an expression string, and the parsed model
    # stores it verbatim for the datagen to sample from.
    @pytest.mark.parametrize("field", ["system_prompt_len", "question_len", "output_len"])
    def test_expression_string_accepted(self, field: str) -> None:
        sp = SharedPrefix(**{field: "floor(Max(Normal(50, 10), 1))"})
        assert getattr(sp, field) == "floor(Max(Normal(50, 10), 1))"

    # A misspelled distribution name ("Nrml") fails at config-load time with
    # a field validation error, not at first sample.
    def test_unknown_function_rejected(self) -> None:
        with pytest.raises(ValidationError, match="unknown function"):
            SharedPrefix(question_len="Nrml(50, 10)")

    # Lengths never vary with stage time, so the time variable t is rejected.
    def test_time_variable_rejected(self) -> None:
        with pytest.raises(ValidationError, match="disallowed symbol"):
            SharedPrefix(question_len="50 + t")

    # An expression on question_len or output_len plus its legacy *_distribution field is
    # ambiguous, exactly like an inline Distribution plus the legacy field.
    @pytest.mark.parametrize(
        ("field", "legacy_field"),
        [("question_len", "question_distribution"), ("output_len", "output_distribution")],
    )
    def test_expression_conflicts_with_legacy_distribution(self, field: str, legacy_field: str) -> None:
        with pytest.raises(ValidationError, match="one or the other"):
            SharedPrefix(
                **{
                    field: "floor(Max(Normal(50, 10), 1))",
                    legacy_field: Distribution(mean=50.0, min=1, max=100),
                }
            )

    # A plain int stays an int. A legacy Distribution block is rewritten on
    # load to the expression string it stood for, clamped to its [min, max] and rounded.
    def test_int_kept_and_legacy_block_rewritten(self) -> None:
        sp = SharedPrefix(question_len=50, output_len=Distribution(mean=25.0, min=1, max=100))
        assert sp.question_len == 50
        assert sp.output_len == "floor(Min(Max(Normal(25, 200), 1), 100) + 1/2)"


class TestDataConfigDistributionExpressions:
    # synthetic and random sample lengths from the field, so an expression
    # string is a valid value for both IO distribution fields.
    @pytest.mark.parametrize("gen_type", [DataGenType.Synthetic, DataGenType.Random])
    def test_expression_string_accepted_for_sampling_types(self, gen_type: DataGenType) -> None:
        config = DataConfig(
            type=gen_type,
            input_distribution="1 + floor(LogNormal(5.0, 0.5))",
            output_distribution="floor(Uniform(10, 100))",
        )
        assert config.input_distribution == "1 + floor(LogNormal(5.0, 0.5))"
        assert config.output_distribution == "floor(Uniform(10, 100))"

    # shareGPT filters its dataset by the value's provable bounds, so an
    # expression with an open side, here the top, is rejected at config-load
    # time and a clamped one is accepted.
    @pytest.mark.parametrize("field", ["input_distribution", "output_distribution"])
    def test_unbounded_expression_rejected_for_dataset_types(self, field: str) -> None:
        with pytest.raises(ValidationError, match="provably bounded on both sides"):
            DataConfig(type=DataGenType.ShareGPT, **{field: "floor(Max(Normal(512, 200), 10))"})
        config = DataConfig(type=DataGenType.ShareGPT, **{field: "floor(Min(Max(Normal(512, 200), 10), 1024))"})
        assert getattr(config, field) == "floor(Min(Max(Normal(512, 200), 10), 1024))"

    # Invalid expression strings fail field validation before the scope check.
    def test_invalid_expression_rejected(self) -> None:
        with pytest.raises(ValidationError, match="unknown function"):
            DataConfig(type=DataGenType.Synthetic, input_distribution="Nrml(512, 200)")

    # A legacy Distribution block on an IO field is rewritten on load to the
    # expression generate_distribution drew from, clamped to its [min, max] and rounded.
    def test_legacy_block_rewritten_on_io_fields(self) -> None:
        config = DataConfig(type=DataGenType.Synthetic, input_distribution=Distribution(mean=512.0, min=10, max=1024))
        assert config.input_distribution == "floor(Min(Max(Normal(512, 200), 10), 1024) + 1/2)"
        uniform = DataConfig(type=DataGenType.Random, output_distribution=Distribution(type="uniform", min=10, max=100))
        assert uniform.output_distribution == "floor(Uniform(10, 100) + 1/2)"


class TestWholeNumberExpressions:
    # A continuous expression on a whole-number field is rejected at config load, and the error carries both
    # fixes to paste. Input: question_len 'Uniform(10, 100)', in range but fractional. Expected: the message names
    # 'floor(Uniform(10, 100))' and 'floor(Uniform(10, 100) + 1/2)'.
    def test_continuous_expression_rejected_with_the_floor_form(self) -> None:
        with pytest.raises(ValidationError, match=r"floor\(Uniform\(10, 100\)\)'.*floor\(Uniform\(10, 100\) \+ 1/2\)"):
            SharedPrefix(question_len="Uniform(10, 100)")

    # An unbounded continuous expression misses both rules, and the error gives one form that fixes both.
    # Input: question_len 'Normal(50, 10)'. Expected: the message names 'Max(floor(Normal(50, 10)), 1)'.
    def test_unbounded_continuous_expression_gets_one_fix(self) -> None:
        with pytest.raises(ValidationError, match=r"Max\(floor\(Normal\(50, 10\)\), 1\)"):
            SharedPrefix(question_len="Normal(50, 10)")

    # A discrete distribution needs no wrapper. Input: question_len '1 + Poisson(50)'. Expected: stored as written.
    def test_discrete_expression_accepted(self) -> None:
        assert SharedPrefix(question_len="1 + Poisson(50)").question_len == "1 + Poisson(50)"

    # The IO fields follow the same rule. Input: output_distribution 'Uniform(10, 100)'. Expected: rejected.
    def test_io_field_rejects_continuous_expression(self) -> None:
        with pytest.raises(ValidationError, match="not whole numbers"):
            DataConfig(type=DataGenType.Synthetic, output_distribution="Uniform(10, 100)")

    # check_seconds accepts non-negative numeric durations and rejects negative ones directly.
    def test_check_seconds_numeric_bounds(self) -> None:
        check_seconds(0)
        check_seconds(0.5)
        with pytest.raises(ValueError, match="below 0"):
            check_seconds(-0.5)

    # check_seconds also rejects legacy Distribution durations that can go negative: FIXED checks
    # mean (ignoring min), while all other types check min. Zero boundaries pass on both models.
    def test_check_seconds_rejects_negative_distribution_durations(self) -> None:
        check_seconds(Distribution(type=DistributionType.FIXED, mean=0.0, min=-5, max=10))
        check_seconds(Distribution(type=DistributionType.NORMAL, mean=1.0, min=0, max=5, std_dev=0.5))
        with pytest.raises(ValueError, match="below 0"):
            check_seconds(Distribution(type=DistributionType.FIXED, mean=-0.5, min=0, max=5))
        with pytest.raises(ValueError, match="below 0"):
            check_seconds(Distribution(type=DistributionType.NORMAL, mean=1.0, min=-1, max=5, std_dev=0.5))

        with pytest.raises(ValidationError, match="cannot be negative"):
            ConversationReplayConfig(tool_call_latency_sec=Distribution(type=DistributionType.FIXED, mean=-1.0))
        with pytest.raises(ValidationError, match="cannot be negative"):
            SyntheticAgenticConfig(
                num_sessions=1,
                input_tokens_per_turn="100",
                output_tokens_per_turn="50",
                user_think_time_sec=Distribution(type=DistributionType.NORMAL, min=-2, max=5, mean=1.0, std_dev=0.5),
            )

    # An inline legacy block on question_len (even one compiling to int like {type: fixed, mean: 50})
    # still conflicts with legacy question_distribution instead of being silently overwritten.
    def test_inline_fixed_block_conflicts_with_legacy_alias(self) -> None:
        with pytest.raises(ValidationError, match="one or the other"):
            SharedPrefix(
                question_len={"type": "fixed", "mean": 50},
                question_distribution={"min": 10, "max": 100, "mean": 50, "std_dev": 10},
            )

    # Setting a legacy block on question_distribution logs a single deprecation warning pointing at
    # question_len (not a contradictory warning recommending question_distribution first) and warns
    # when total_count is ignored.
    def test_legacy_alias_and_total_count_warnings(self, caplog: pytest.LogCaptureFixture) -> None:
        with caplog.at_level(logging.WARNING):
            sp = SharedPrefix(
                question_distribution={"min": 10, "max": 100, "mean": 50, "std_dev": 10, "total_count": 500},
            )
        assert isinstance(sp.question_len, str)
        warnings = [record.getMessage() for record in caplog.records if record.levelno == logging.WARNING]
        assert any("shared_prefix.question_distribution is deprecated" in w and "question_len:" in w for w in warnings)
        assert not any("Replace it with `question_distribution:" in w for w in warnings)
        assert any("total_count is ignored" in w for w in warnings)

    # On synthetic/random, a legacy normal block whose mean sits outside [min, max] is rejected at load
    # (preserving generate_distribution's check); on dataset types, fixed/zero-spread blocks preserve
    # their [min, max] token filter bounds instead of collapsing to a point bound.
    def test_io_legacy_blocks_mean_bounds_and_dataset_filter_bounds(self) -> None:
        with pytest.raises(ValidationError, match="Mean cannot be outside"):
            DataConfig(type=DataGenType.Synthetic, input_distribution={"min": 10, "max": 100})

        cfg_fixed = DataConfig(
            type=DataGenType.ShareGPT,
            input_distribution={"type": "fixed", "min": 10, "max": 100, "mean": 50},
            output_distribution={"min": 10, "max": 100, "mean": 50, "std_dev": 0},
        )
        assert cfg_fixed.input_distribution is not None and cfg_fixed.output_distribution is not None
        assert value_bounds(cfg_fixed.input_distribution) == (10.0, 100.0)
        assert value_bounds(cfg_fixed.output_distribution) == (10.0, 100.0)

        # Error hint for unbounded dataset filter suggests a valid integer expression.
        with pytest.raises(ValidationError, match=r"floor\(Uniform\(10, 1024\)\)"):
            DataConfig(type=DataGenType.ShareGPT, input_distribution="floor(Max(Normal(512, 200), 10))")


# A Config carrying expression strings survives both JSON dump/validate and pickle round-trips
# unchanged, which multi-worker spawn/forkserver hand-off and report metadata rely on.
def test_expression_config_json_and_pickle_roundtrip() -> None:
    cfg = Config(
        data=DataConfig(
            type=DataGenType.Synthetic,
            input_distribution="Max(floor(Min(LogNormal(6, 0.5), 4096)), 1)",
            output_distribution="floor(Uniform(8, 25))",
            multimodal=SyntheticMultimodalDatagenConfig(
                image=ImageDatagenConfig(count="Poisson(2)", insertion_point="Beta(2, 5)")
            ),
        )
    )
    via_json = Config.model_validate(cfg.model_dump(mode="json"))
    via_pickle = pickle.loads(pickle.dumps(cfg))
    assert via_json == cfg
    assert via_pickle == cfg


# String data.type "random" stays on the sampling path (preserving Normal compilation and
# mean-in-bounds checks), while dataset types accept min=0 max-only filters and min==max point filters.
def test_dataset_filter_and_random_string_type_legacy_blocks() -> None:
    random_cfg = DataConfig.model_validate(
        {
            "type": "random",
            "input_distribution": {"type": "normal", "min": 10, "max": 100, "mean": 50, "std_dev": 10},
        }
    )
    assert random_cfg.input_distribution == "floor(Min(Max(Normal(50, 10), 10), 100) + 1/2)"
    with pytest.raises(ValidationError, match="Mean cannot be outside"):
        DataConfig.model_validate({"type": "random", "input_distribution": {"min": 10, "max": 100, "mean": 5}})

    max_only = DataConfig(type=DataGenType.ShareGPT, input_distribution={"min": 0, "max": 1024})
    assert max_only.input_distribution == "floor(Uniform(0, 1024))"
    assert value_bounds(max_only.input_distribution) == (0.0, 1024.0)

    point_filter = DataConfig(type=DataGenType.ShareGPT, input_distribution={"min": 64, "max": 64})
    assert point_filter.input_distribution == 64
    assert value_bounds(point_filter.input_distribution) == (64.0, 64.0)


# SharedPrefix rejects boolean values on question_len alongside a legacy alias, and InsertionPoint
# rejects legacy blocks whose mean is below min (not only above max).
def test_legacy_conflict_bool_and_insertion_point_lower_mean_bound() -> None:
    with pytest.raises(ValidationError, match="Cannot specify both"):
        SharedPrefix.model_validate({"question_len": True, "question_distribution": {"type": "fixed", "mean": 50}})
    with pytest.raises(ValidationError, match=r"mean must be within \[min, max\]"):
        ImageDatagenConfig(insertion_point={"type": "normal", "min": 0, "max": 1, "mean": -0.5, "std_dev": 0.2})


# total_count logs an ignored warning on non-alias fields (_rewrite_legacy_block and dataset
# filters), and rejected legacy blocks emit no deprecation warning suggesting an invalid replacement.
def test_total_count_warnings_and_no_warning_on_rejected_legacy_block(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING):
        DataConfig(type=DataGenType.Synthetic, input_distribution={"type": "fixed", "mean": 50, "total_count": 200})
    assert "input_distribution.total_count is ignored" in caplog.text

    caplog.clear()
    with caplog.at_level(logging.WARNING):
        DataConfig(type=DataGenType.ShareGPT, input_distribution={"min": 10, "max": 100, "total_count": 200})
    assert "input_distribution.total_count is ignored" in caplog.text

    caplog.clear()
    with caplog.at_level(logging.WARNING):
        with pytest.raises(ValidationError):
            ImageDatagenConfig(insertion_point={"type": "normal", "min": 0, "max": 5, "mean": 0.5, "std_dev": 0.2})
        with pytest.raises(ValidationError):
            SharedPrefix(question_distribution={"type": "fixed", "mean": 0})
        with pytest.raises(ValidationError):
            DataConfig(type=DataGenType.Synthetic, input_distribution={"type": "fixed", "mean": 0})
    assert "Replace it with" not in caplog.text
    assert "is deprecated" not in caplog.text
