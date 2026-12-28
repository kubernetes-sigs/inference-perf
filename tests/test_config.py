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
from pydantic import ValidationError
from inference_perf.config import (
    APIType,
    Config,
    DataConfig,
    DataGenType,
    Distribution,
    DistributionType,
    LoadType,
    VideoProfile,
    MetricsClientType,
    deep_merge,
    read_config,
    ResponseFormat,
    ResponseFormatType,
    SimpleStorageServiceConfig,
    StandardLoadStage,
    ConcurrentLoadStage,
    LoadConfig,
    PrometheusClientConfig,
    MultiLoRAConfig,
    GoodputConfig,
    ReportConfig,
)
import os
import tempfile

import pytest
import yaml


def test_read_config() -> None:
    config_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "config.yml"))
    config = read_config(config_path)

    assert isinstance(config, Config)
    assert config.api.type == APIType.Completion
    assert config.data.type == DataGenType.ShareGPT
    assert config.load.type == LoadType.CONSTANT
    if config.metrics:
        assert config.metrics.type == MetricsClientType.PROMETHEUS
    assert config.report.request_lifecycle.summary is True


def test_deep_merge() -> None:
    base = {
        "api": APIType.Chat,
        "data": {"type": DataGenType.ShareGPT},
        "load": {"type": LoadType.CONSTANT},
        "metrics": {"type": MetricsClientType.PROMETHEUS},
    }
    override = {
        "data": {"type": DataGenType.Mock},
        "load": {"type": LoadType.POISSON},
    }
    merged = deep_merge(base, override)

    assert merged["api"] == APIType.Chat
    assert merged["data"]["type"] == DataGenType.Mock
    assert merged["load"]["type"] == LoadType.POISSON
    assert merged["metrics"]["type"] == MetricsClientType.PROMETHEUS
    assert merged["metrics"]["type"] == MetricsClientType.PROMETHEUS


def test_read_config_accepts_anthropic_messages_api_type() -> None:
    with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as tmp:
        yaml.dump({"api": {"type": "anthropic_messages"}}, tmp)
        tmp_path = tmp.name

    try:
        config = read_config(tmp_path)
        assert config.api.type == APIType.AnthropicMessages
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def test_read_config_timestamp_substitution() -> None:
    # Create a minimalistic config with {timestamp} in the storage path
    config_content = {
        "storage": {
            "local_storage": {"path": "reports-{timestamp}"},
            "google_cloud_storage": {"bucket_name": "my-bucket", "path": "gcs-reports-{timestamp}"},
            "simple_storage_service": {"bucket_name": "my-bucket", "path": "s3-reports-{timestamp}"},
        }
    }

    with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as tmp:
        yaml.dump(config_content, tmp)
        tmp_path = tmp.name

    try:
        config = read_config(tmp_path)
        # Verify substitution happened
        assert config.storage is not None
        assert "{timestamp}" not in config.storage.local_storage.path
        assert config.storage.local_storage.path.startswith("reports-")

        assert config.storage.google_cloud_storage is not None
        assert "{timestamp}" not in config.storage.google_cloud_storage.path
        assert config.storage.google_cloud_storage.path.startswith("gcs-reports-")

        assert config.storage.simple_storage_service is not None
        assert "{timestamp}" not in config.storage.simple_storage_service.path
        assert config.storage.simple_storage_service.path.startswith("s3-reports-")
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def test_shared_prefix_aliases() -> None:
    # Test using the short names (field names)
    config_short = Config.model_validate(
        {
            "data": {
                "type": DataGenType.SharedPrefix,
                "shared_prefix": {"num_groups": 5, "num_prompts_per_group": 20},
            }
        }
    )
    assert config_short.data.shared_prefix is not None
    assert config_short.data.shared_prefix.num_groups == 5
    assert config_short.data.shared_prefix.num_prompts_per_group == 20

    # Test using the long names (aliases)
    config_long = Config.model_validate(
        {
            "data": {
                "type": DataGenType.SharedPrefix,
                "shared_prefix": {"num_unique_system_prompts": 7, "num_users_per_system_prompt": 15},
            }
        }
    )
    assert config_long.data.shared_prefix is not None
    assert config_long.data.shared_prefix.num_groups == 7
    assert config_long.data.shared_prefix.num_prompts_per_group == 15

    # Test serialization
    dumped = config_long.model_dump(mode="json", by_alias=True)
    shared_prefix_dump = dumped["data"]["shared_prefix"]
    assert shared_prefix_dump["num_unique_system_prompts"] == 7
    assert shared_prefix_dump["num_users_per_system_prompt"] == 15


def test_response_format_to_api_format() -> None:
    # Test JSON_SCHEMA (default)
    fmt = ResponseFormat(json_schema={"type": "object"})
    assert fmt.to_api_format() == {
        "type": "json_schema",
        "json_schema": {
            "name": "structured_output",
            "schema": {"type": "object"},
        },
    }

    # Test JSON_OBJECT
    fmt2 = ResponseFormat(type=ResponseFormatType.JSON_OBJECT)
    assert fmt2.to_api_format() == {"type": "json_object"}


def test_standard_load_stage_validation() -> None:
    import pytest

    # valid
    StandardLoadStage(rate=10, duration=60)

    # invalid num_requests
    with pytest.raises(ValueError, match="num_requests should not be set"):
        StandardLoadStage(rate=10, duration=60, num_requests=100)

    # invalid concurrency_level
    with pytest.raises(ValueError, match="concurrency_level should not be set"):
        StandardLoadStage(rate=10, duration=60, concurrency_level=5)


def test_concurrent_load_stage() -> None:
    # Just verify we can create it and it hits the validator returning self
    stage = ConcurrentLoadStage(num_requests=100, concurrency_level=10)
    assert stage.num_requests == 100
    assert stage.concurrency_level == 10


def test_load_config_validation() -> None:
    import pytest
    from inference_perf.config import SweepConfig, StageGenType

    # Sweep with CONCURRENT
    with pytest.raises(ValueError, match="Cannot have sweep config with CONCURRENT"):
        LoadConfig(
            type=LoadType.CONCURRENT,
            sweep=SweepConfig(type=StageGenType.GEOM),
            stages=[ConcurrentLoadStage(num_requests=10, concurrency_level=1)],
        )

    # CONCURRENT with non-ConcurrentLoadStage
    with pytest.raises(ValueError, match="CONCURRENT load type requires ConcurrentLoadStage"):
        LoadConfig(
            type=LoadType.CONCURRENT,
            stages=[StandardLoadStage(rate=10, duration=60)],
        )

    # CONSTANT with non-StandardLoadStage
    with pytest.raises(ValueError, match="CONSTANT load type requires StandardLoadStage"):
        LoadConfig(
            type=LoadType.CONSTANT,
            stages=[ConcurrentLoadStage(num_requests=10, concurrency_level=1)],
        )

    # MultiLoRA traffic split not adding up to 1.0
    with pytest.raises(ValueError, match="MultiLoRA traffic split.*does not add up to 1.0"):
        LoadConfig(
            lora_traffic_split=[
                MultiLoRAConfig(name="a", split=0.5),
                MultiLoRAConfig(name="b", split=0.4),
            ]
        )


@pytest.mark.parametrize("weights", [[0.01, 0.29, 0.70], [0.5, 0.5], [0.0, 1.0]])
def test_lora_traffic_split_accepts_valid_fractions(weights: list[float]) -> None:
    config = LoadConfig(lora_traffic_split=[MultiLoRAConfig(name=str(i), split=weight) for i, weight in enumerate(weights)])
    assert config.lora_traffic_split is not None
    assert [adapter.split for adapter in config.lora_traffic_split] == weights


@pytest.mark.parametrize("weights", [[-0.1, 1.1], [1.1, -0.1], [float("nan")], [float("inf")], [float("-inf")]])
def test_lora_traffic_split_rejects_invalid_fractions(weights: list[float]) -> None:
    with pytest.raises(ValidationError) as exc_info:
        LoadConfig(lora_traffic_split=[MultiLoRAConfig(name=str(i), split=weight) for i, weight in enumerate(weights)])
    assert all(error["loc"][-1:] == ("split",) for error in exc_info.value.errors())


def test_prometheus_client_config_validation() -> None:
    import pytest

    # Both set
    with pytest.raises(ValueError, match="Exactly one of 'url' or 'google_managed' must be set"):
        PrometheusClientConfig(url="http://localhost:9090", google_managed=True)

    # Neither set
    with pytest.raises(ValueError, match="Exactly one of 'url' or 'google_managed' must be set"):
        PrometheusClientConfig(google_managed=False)


def test_shared_prefix_inline_distribution() -> None:
    config = Config.model_validate(
        {
            "data": {
                "type": DataGenType.SharedPrefix,
                "shared_prefix": {
                    "num_groups": 5,
                    "question_len": {
                        "type": "skew_normal",
                        "mean": 200,
                        "std_dev": 80,
                        "skew": 2.5,
                        "min": 10,
                        "max": 2000,
                    },
                },
            }
        }
    )
    sp = config.data.shared_prefix
    assert sp is not None
    assert isinstance(sp.question_len, Distribution)
    assert sp.question_len.type == DistributionType.SKEW_NORMAL
    assert sp.question_len.mean == 200
    assert sp.question_len.skew == 2.5


def test_shared_prefix_fixed_int_unchanged() -> None:
    config = Config.model_validate(
        {
            "data": {
                "type": DataGenType.SharedPrefix,
                "shared_prefix": {"question_len": 75},
            }
        }
    )
    sp = config.data.shared_prefix
    assert sp is not None
    assert sp.question_len == 75
    assert isinstance(sp.question_len, int)


def test_shared_prefix_ambiguous_distribution_error() -> None:
    with pytest.raises(Exception, match="Cannot specify both"):
        Config.model_validate(
            {
                "data": {
                    "type": DataGenType.SharedPrefix,
                    "shared_prefix": {
                        "question_len": {
                            "type": "normal",
                            "mean": 200,
                            "min": 10,
                            "max": 2000,
                            "std_dev": 50,
                        },
                        "question_distribution": {
                            "min": 10,
                            "max": 1024,
                            "mean": 512,
                            "std_dev": 200,
                        },
                    },
                }
            }
        )


def test_shared_prefix_legacy_distribution_compat() -> None:
    config = Config.model_validate(
        {
            "data": {
                "type": DataGenType.SharedPrefix,
                "shared_prefix": {
                    "question_len": 50,
                    "question_distribution": {
                        "min": 10,
                        "max": 1024,
                        "mean": 512,
                        "std_dev": 200,
                    },
                },
            }
        }
    )
    sp = config.data.shared_prefix
    assert sp is not None
    assert sp.question_len == 50
    assert sp.question_distribution is not None
    assert sp.question_distribution.mean == 512


def test_shared_prefix_seed_field() -> None:
    config = Config.model_validate(
        {
            "data": {
                "type": DataGenType.SharedPrefix,
                "shared_prefix": {"seed": 42},
            }
        }
    )
    assert config.data.shared_prefix is not None
    assert config.data.shared_prefix.seed == 42


def test_use_chat_template_rejected_for_non_random_types() -> None:
    with pytest.raises(Exception, match="only supported by the 'random' data generator"):
        Config.model_validate(
            {
                "data": {
                    "type": DataGenType.ShareGPT,
                    "use_chat_template": True,
                }
            }
        )


def test_use_chat_template_accepted_for_random_type() -> None:
    config = Config.model_validate(
        {
            "data": {
                "type": DataGenType.Random,
                "use_chat_template": True,
            }
        }
    )
    assert config.data.use_chat_template is True


def test_synthetic_agentic_type_requires_synthetic_agentic_config() -> None:
    with pytest.raises(ValidationError, match="requires 'data.synthetic_agentic' to be configured"):
        DataConfig.model_validate({"type": DataGenType.SyntheticAgentic})


def test_synthetic_agentic_type_accepted_with_synthetic_agentic_config() -> None:
    data = DataConfig.model_validate(
        {
            "type": DataGenType.SyntheticAgentic,
            "synthetic_agentic": {
                "num_sessions": 10,
                "input_tokens_per_turn": {"type": "fixed", "mean": 500},
                "output_tokens_per_turn": {"type": "fixed", "mean": 100},
            },
        }
    )
    assert data.synthetic_agentic is not None
    assert data.synthetic_agentic.num_sessions == 10


def test_distribution_variance_conversion() -> None:
    d = Distribution(type=DistributionType.NORMAL, mean=100.0, variance=6400.0, std_dev=0.0)
    assert abs(d.std_dev - 80.0) < 1e-6


def test_distribution_both_variance_and_std_dev_error() -> None:
    with pytest.raises(Exception, match="Specify either"):
        Distribution(type=DistributionType.NORMAL, mean=100.0, std_dev=10.0, variance=100.0)


def test_simple_storage_service_config_defaults() -> None:
    config = SimpleStorageServiceConfig(bucket_name="my-bucket")

    assert config.bucket_name == "my-bucket"
    assert config.endpoint_url is None
    assert config.region_name is None
    assert config.addressing_style is None


def test_simple_storage_service_config_accepts_addressing_overrides() -> None:
    config = SimpleStorageServiceConfig(
        bucket_name="my-bucket",
        endpoint_url="https://s3.example.com",
        region_name="us-east-1",
        addressing_style="virtual",
    )

    assert config.endpoint_url == "https://s3.example.com"
    assert config.region_name == "us-east-1"
    assert config.addressing_style == "virtual"


def test_simple_storage_service_config_rejects_invalid_addressing_style() -> None:
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        SimpleStorageServiceConfig(bucket_name="my-bucket", addressing_style="hosted")


def test_goodput_config_parsing() -> None:
    config_content = {
        "report": {
            "goodput": {
                "constraints": {
                    "ttft": 0.5,
                    "tpot": 0.1,
                },
            }
        }
    }
    with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as tmp:
        yaml.dump(config_content, tmp)
        tmp_path = tmp.name

    try:
        config = read_config(tmp_path)
        assert config.report.goodput is not None
        assert config.report.goodput.constraints["ttft"] == 0.5
        assert config.report.goodput.constraints["tpot"] == 0.1
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


@pytest.mark.parametrize("key", ["e2el", "TTFT", "latency"])
def test_goodput_config_rejects_unknown_key(key: str) -> None:
    # An unknown key matched no metric, so every request counted as good (goodput 100%).
    with pytest.raises(ValidationError, match="unknown goodput constraint key"):
        GoodputConfig(constraints={key: 0.5})


@pytest.mark.parametrize("value", [0.0, -1.0, float("nan"), float("inf")])
def test_goodput_config_rejects_non_positive_or_non_finite_value(value: float) -> None:
    with pytest.raises(ValidationError):
        GoodputConfig(constraints={"ttft": value})


def test_goodput_config_accepts_all_known_keys() -> None:
    constraints = {"ttft": 0.5, "tpot": 0.05, "itl": 0.05, "ntpot": 0.05, "request_latency": 10.0}
    assert GoodputConfig(constraints=constraints).constraints == constraints


# numpy only rejects these when the reports are built, after the load has run, and no report is written.
@pytest.mark.parametrize("value", [-1.0, 100.1, 999.0, float("nan"), float("inf")])
def test_percentiles_config_rejects_out_of_range_value(value: float) -> None:
    with pytest.raises(ValidationError, match="percentiles"):
        ReportConfig.model_validate({"request_lifecycle": {"percentiles": [50, value]}})


# 0 and 100 are the ends of the range: the minimum and the maximum.
def test_percentiles_config_accepts_range_ends() -> None:
    config = ReportConfig.model_validate({"request_lifecycle": {"percentiles": [0, 99.9, 100]}})
    assert config.request_lifecycle.percentiles == [0, 99.9, 100]


def test_multimodal_config_parsing() -> None:
    config_content = {
        "data": {
            "type": "synthetic",
            "multimodal": {
                "image": {
                    "count": {"type": "uniform", "min": 3, "max": 3, "mean": 3},
                    "insertion_point": 0.5,
                },
                "video": {
                    "count": {"type": "uniform", "min": 1, "max": 1, "mean": 1},
                    "profiles": {"resolution": "1080p", "frames": 30},
                },
            },
        }
    }
    with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as tmp:
        yaml.dump(config_content, tmp)
        tmp_path = tmp.name

    try:
        config = read_config(tmp_path)
        assert config.data.multimodal is not None
        assert config.data.multimodal.image is not None
        assert config.data.multimodal.image.insertion_point == 0.5
        assert isinstance(config.data.multimodal.image.count, Distribution)
        assert config.data.multimodal.image.count.mean == 3
        assert config.data.multimodal.video is not None
        assert isinstance(config.data.multimodal.video.count, Distribution)
        assert config.data.multimodal.video.count.mean == 1
        assert config.data.multimodal.video.profiles is not None
        assert isinstance(config.data.multimodal.video.profiles, VideoProfile)
        assert config.data.multimodal.video.profiles.resolution == "1080p"
        assert config.data.multimodal.video.profiles.frames == 30
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
