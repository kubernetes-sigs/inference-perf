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
"""Unit tests for config deprecations, alias folding, and strict unknown-field enforcement."""

import argparse
import importlib
import inspect
import logging
import pkgutil
import sys
from pathlib import Path
from typing import Optional

import pytest
from pydantic import BaseModel, Field, ValidationError

import inference_perf.config as config_pkg
from inference_perf import main
from inference_perf.config import (
    CircuitBreakerConfig,
    ConcurrentLoadStage,
    Config,
    DataGenType,
    MetricsClientConfig,
    SharedPrefix,
    read_config,
)
from inference_perf.config.common import StrictBaseModel, fold_deprecated_aliases
from inference_perf.config.circuit_breaker.config import MetricsSpec, TriggerConsecutive, TriggerRateOverWindow
from inference_perf.config.datagen.replay import ContextCompactionConfig, ThemeSpec
from inference_perf.utils.cli_parser import add_global_args, add_pydantic_args, unflatten_dict


# Walk every module under inference_perf.config and collect every concrete BaseModel subclass.
# Expected: every config model enforces extra="forbid" so unknown keys fail instead of being silently dropped.
def test_all_config_models_forbid_extra_fields() -> None:
    non_strict: list[str] = []
    for mod_info in pkgutil.walk_packages(config_pkg.__path__, prefix=f"{config_pkg.__name__}."):
        module = importlib.import_module(mod_info.name)
        for _, cls in inspect.getmembers(module, inspect.isclass):
            if cls.__module__ != module.__name__:
                continue
            if issubclass(cls, BaseModel) and cls is not BaseModel:
                if cls.model_config.get("extra") != "forbid":
                    non_strict.append(f"{cls.__module__}.{cls.__name__}")
    assert non_strict == []


# Unknown keys on the 6 formerly non-strict models (circuit breaker + replay submodels) are rejected.
# Inputs: valid payloads plus one unknown key on each model. Expected: ValidationError with extra_forbidden.
@pytest.mark.parametrize(
    ("model_cls", "payload"),
    [
        (TriggerConsecutive, {"type": "consecutive", "threshold": 3, "unknown_key": 1}),
        (TriggerRateOverWindow, {"type": "rate_over_window", "window_sec": 10.0, "threshold": 0.5, "unknown_key": 1}),
        (MetricsSpec, {"matches": ["ttft"], "unknown_key": 1}),
        (
            CircuitBreakerConfig,
            {
                "name": "cb1",
                "metrics": {"matches": ["ttft"]},
                "triggers": [{"type": "consecutive", "threshold": 2}],
                "unknown_key": 1,
            },
        ),
        (ContextCompactionConfig, {"trigger_tokens": "100", "target_tokens": "20", "unknown_key": 1}),
        (ThemeSpec, {"weight": 1.0, "unknown_key": 1}),
    ],
)
def test_formerly_nonstrict_models_reject_unknown_keys(model_cls: type[BaseModel], payload: dict[str, object]) -> None:
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        model_cls.model_validate(payload)


# A StrictBaseModel subclass with a Field(deprecated=...) logs a warning only when that field is set.
# Inputs: model with deprecated string reason and boolean flag, constructed unset vs set. Expected: 0 warnings unset, 1 each when set.
def test_strict_base_model_warns_on_deprecated_field(caplog: pytest.LogCaptureFixture) -> None:
    class _SampleDeprecatedModel(StrictBaseModel):
        old_with_msg: Optional[int] = Field(default=None, deprecated="Use new_field instead.")
        old_bool_flag: Optional[int] = Field(default=None, deprecated=True)
        new_field: Optional[int] = Field(default=None)

    with caplog.at_level(logging.WARNING, logger="inference_perf.config.common"):
        _SampleDeprecatedModel(new_field=1)
    assert caplog.records == []

    with caplog.at_level(logging.WARNING, logger="inference_perf.config.common"):
        _SampleDeprecatedModel(old_with_msg=2, old_bool_flag=3)
    messages = [r.message for r in caplog.records]
    assert any("old_with_msg is deprecated: Use new_field instead." in m for m in messages)
    assert any("old_bool_flag is deprecated." in m for m in messages)


# Canonical SharedPrefix keys produce zero deprecation warnings; legacy num_groups / num_prompts_per_group warn and still load.
# Inputs: canonical dict vs legacy dict vs null legacy keys. Expected: warnings only for non-null legacy keys.
def test_shared_prefix_deprecated_group_aliases_warn(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING, logger="inference_perf.config.datagen.config"):
        canonical = SharedPrefix.model_validate({"num_unique_system_prompts": 4, "num_users_per_system_prompt": 6})
    assert caplog.records == []
    assert canonical.num_groups == 4
    assert canonical.num_prompts_per_group == 6

    with caplog.at_level(logging.WARNING, logger="inference_perf.config.datagen.config"):
        legacy = SharedPrefix.model_validate({"num_groups": 3, "num_prompts_per_group": 8})
    messages = [r.message for r in caplog.records]
    assert any("data.shared_prefix.num_groups is deprecated; use num_unique_system_prompts instead." in m for m in messages)
    assert any(
        "data.shared_prefix.num_prompts_per_group is deprecated; use num_users_per_system_prompt instead." in m
        for m in messages
    )
    assert legacy.num_groups == 3
    assert legacy.num_prompts_per_group == 8

    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="inference_perf.config.datagen.config"):
        null_legacy = SharedPrefix.model_validate({"num_groups": None, "num_unique_system_prompts": 5})
    assert caplog.records == []
    assert null_legacy.num_groups == 5


# Supplying both a deprecated SharedPrefix alias and its canonical name raises ValueError instead of silently dropping one.
# Inputs: num_groups + num_unique_system_prompts, and num_prompts_per_group + num_users_per_system_prompt. Expected: ValueError.
@pytest.mark.parametrize(
    "payload",
    [
        {"num_groups": 3, "num_unique_system_prompts": 5},
        {"num_prompts_per_group": 4, "num_users_per_system_prompt": 6},
    ],
)
def test_shared_prefix_rejects_duplicate_alias_and_canonical(payload: dict[str, int]) -> None:
    with pytest.raises(ValidationError, match="two spellings of the same setting"):
        SharedPrefix.model_validate(payload)


# Both canonical and legacy SharedPrefix CLI flags parse cleanly; canonical flags appear in docs, legacy flags trigger warning.
# Inputs: --data.shared_prefix.num_unique_system_prompts 7 vs --data.shared_prefix.num_groups 9. Expected: both configure SharedPrefix, legacy warns.
def test_shared_prefix_cli_canonical_and_legacy_flags(caplog: pytest.LogCaptureFixture) -> None:
    parser = argparse.ArgumentParser()
    docs: list[str] = []
    add_pydantic_args(parser, Config, docs=docs)

    assert any("`--data.shared_prefix.num_unique_system_prompts`" in row for row in docs)
    assert any("`--data.shared_prefix.num_users_per_system_prompt`" in row for row in docs)
    assert not any("`--data.shared_prefix.num_groups`" in row for row in docs)

    canonical_overrides = unflatten_dict(
        vars(
            parser.parse_args(
                [
                    "--data.type",
                    "shared_prefix",
                    "--data.shared_prefix.num_unique_system_prompts",
                    "7",
                    "--data.shared_prefix.num_users_per_system_prompt",
                    "12",
                ]
            )
        )
    )
    with caplog.at_level(logging.WARNING, logger="inference_perf.config.datagen.config"):
        cfg_canonical = read_config(cli_overrides=canonical_overrides)
    assert caplog.records == []
    assert cfg_canonical.data.shared_prefix is not None
    assert cfg_canonical.data.shared_prefix.num_groups == 7
    assert cfg_canonical.data.shared_prefix.num_prompts_per_group == 12

    legacy_overrides = unflatten_dict(
        vars(
            parser.parse_args(
                [
                    "--data.type",
                    "shared_prefix",
                    "--data.shared_prefix.num_groups",
                    "9",
                    "--data.shared_prefix.num_prompts_per_group",
                    "11",
                ]
            )
        )
    )
    with caplog.at_level(logging.WARNING, logger="inference_perf.config.datagen.config"):
        cfg_legacy = read_config(cli_overrides=legacy_overrides)
    assert len(caplog.records) == 2
    assert cfg_legacy.data.shared_prefix is not None
    assert cfg_legacy.data.shared_prefix.num_groups == 9
    assert cfg_legacy.data.shared_prefix.num_prompts_per_group == 11


# ConcurrentLoadStage rejects rate or duration when supplied at validation time, while keeping runtime assignment working.
# Inputs: rate=10 or duration=60 in dict payload. Expected: ValidationError; clean stage starts None and accepts runtime assignment.
def test_concurrent_load_stage_rejects_configured_rate_and_duration() -> None:
    with pytest.raises(ValidationError, match="rate should not be set for CONCURRENT load types"):
        ConcurrentLoadStage.model_validate({"num_requests": 10, "concurrency_level": 2, "rate": 10})
    with pytest.raises(ValidationError, match="duration should not be set for CONCURRENT load types"):
        ConcurrentLoadStage.model_validate({"num_requests": 10, "concurrency_level": 2, "duration": 60})

    stage = ConcurrentLoadStage(num_requests=10, concurrency_level=2)
    assert stage.rate is None
    assert stage.duration is None
    stage.rate = 10
    stage.duration = 1
    assert (stage.rate, stage.duration) == (10, 1)


# metrics.type: default is a deprecated no-op and logs a warning; metrics.type: prometheus does not warn.
# Inputs: {"type": "default"} vs {"type": "prometheus"}. Expected: 1 warning for default, 0 for prometheus.
def test_metrics_client_type_default_warns(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING, logger="inference_perf.config.metrics.config"):
        MetricsClientConfig.model_validate({"type": "prometheus"})
    assert caplog.records == []

    with caplog.at_level(logging.WARNING, logger="inference_perf.config.metrics.config"):
        cfg = MetricsClientConfig.model_validate({"type": "default"})
    assert cfg.type.value == "default"
    assert any("metrics.type 'default' is deprecated" in r.message for r in caplog.records)


# --config-file is the canonical CLI flag while --config_file remains accepted with a deprecation warning.
# Inputs: --config-file vs --config_file in argv (short-circuited via --analyze). Expected: warning only for --config_file.
def test_config_file_cli_flag_deprecation(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, tmp_path: Path
) -> None:
    parser = argparse.ArgumentParser()
    add_global_args(parser)
    assert parser.parse_args(["--config-file", "a.yaml"]).config_file == "a.yaml"
    assert parser.parse_args(["--config_file", "b.yaml"]).config_file == "b.yaml"
    assert parser.parse_args(["-c", "c.yaml"]).config_file == "c.yaml"

    monkeypatch.setattr(main, "setup_logging", lambda level: None)
    monkeypatch.setattr(main, "analyze_reports", lambda dirs, analysis_dir=None, **kwargs: None)

    monkeypatch.setattr(sys, "argv", ["inference-perf", "--config-file", str(tmp_path / "x.yml"), "--analyze", "run"])
    with caplog.at_level(logging.WARNING, logger="inference_perf.main"):
        main.main_cli()
    assert caplog.records == []

    monkeypatch.setattr(sys, "argv", ["inference-perf", "--config_file", str(tmp_path / "x.yml"), "--analyze", "run"])
    with caplog.at_level(logging.WARNING, logger="inference_perf.main"):
        main.main_cli()
    assert any("--config_file is deprecated; use --config-file or -c instead." in r.message for r in caplog.records)


# Deprecated Field metadata on a config model renders "(Deprecated: ...)" in add_pydantic_args docs.
# Input: synthetic model with Field(description="Old knob.", deprecated="Use new_knob."). Expected: doc row contains both.
def test_cli_parser_annotates_deprecated_pydantic_fields() -> None:
    class _DeprecatedCliModel(StrictBaseModel):
        old_knob: Optional[int] = Field(default=None, description="Old knob.", deprecated="Use new_knob.")

    parser = argparse.ArgumentParser()
    docs: list[str] = []
    add_pydantic_args(parser, _DeprecatedCliModel, docs=docs)
    assert docs == ["| `--old_knob` | int | Old knob. (Deprecated: Use new_knob.) |"]


# Sanity check: DataGenType.SharedPrefix still parses cleanly via Config without warnings when using canonical keys.
# Input: Config dict with data.type=shared_prefix and canonical keys. Expected: no warnings and expected counts.
def test_config_shared_prefix_canonical_no_warnings(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING, logger="inference_perf.config"):
        cfg = Config.model_validate(
            {
                "data": {
                    "type": DataGenType.SharedPrefix,
                    "shared_prefix": {"num_unique_system_prompts": 2, "num_users_per_system_prompt": 3},
                }
            }
        )
    assert caplog.records == []
    assert cfg.data.shared_prefix is not None
    assert (cfg.data.shared_prefix.num_groups, cfg.data.shared_prefix.num_prompts_per_group) == (2, 3)


# fold_deprecated_aliases returns non-dict inputs unchanged and uses the default common logger when log is omitted.
# Inputs: string "raw", and dict {"old": 1} with log=None. Expected: "raw" untouched; dict rewritten with warning.
def test_fold_deprecated_aliases_default_logger_and_nondict(caplog: pytest.LogCaptureFixture) -> None:
    assert fold_deprecated_aliases("raw", {"old": "new"}, "section") == "raw"
    with caplog.at_level(logging.WARNING, logger="inference_perf.config.common"):
        out = fold_deprecated_aliases({"old": 1}, {"old": "new"}, "section")
    assert out == {"new": 1}
    assert any("section.old is deprecated; use new instead." in r.message for r in caplog.records)
