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
import argparse
import json
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest
from pydantic import BaseModel, Field

from inference_perf import main
from inference_perf.config import Config
from inference_perf.utils import ReportFile
from inference_perf.utils.cli_parser import add_global_args, add_pydantic_args, parse_json_or_plain_string


def test_add_global_args_documents_every_flag() -> None:
    parser = argparse.ArgumentParser()
    docs: list[str] = []
    base_args = add_global_args(parser, docs=docs)

    assert base_args == {
        "config_file",
        "analyze",
        "unified_analysis_dir",
        "analyze_labels",
        "analyze_rate",
        "analyze_latency_stat",
        "analyze_group_by_labels",
        "log_level",
    }
    # One doc row per global flag, so a flag added through this helper cannot go undocumented.
    assert len(docs) == len(base_args)
    for dest in base_args:
        assert any(dest in row or dest.replace("_", "-") in row for row in docs)


def test_global_doc_rows_precede_config_rows() -> None:
    parser = argparse.ArgumentParser()
    docs: list[str] = []
    add_global_args(parser, docs=docs)
    global_rows = list(docs)
    add_pydantic_args(parser, Config, docs=docs)

    assert len(docs) > len(global_rows)
    # Config rows are appended after the global rows, which survive as an unchanged prefix.
    assert docs[: len(global_rows)] == global_rows


def test_base_args_filter_separates_config_overrides() -> None:
    parser = argparse.ArgumentParser()
    base_args = add_global_args(parser)
    add_pydantic_args(parser, Config)

    args = parser.parse_args(["-c", "cfg.yaml", "--log-level", "DEBUG", "--api.streaming", "true"])
    overrides = {k: v for k, v in vars(args).items() if k not in base_args}

    assert overrides == {"api.streaming": True}
    assert args.config_file == "cfg.yaml"
    assert args.log_level == "DEBUG"


# `--analyze run` alone: no labels, rate "achieved" and latency stat "mean", the
# values analyze_reports used before these flags existed.
def test_analysis_flags_default_to_previous_behavior() -> None:
    parser = argparse.ArgumentParser()
    add_global_args(parser)

    args = parser.parse_args(["--analyze", "run"])

    assert args.analyze_labels is None
    assert args.analyze_rate == "achieved"
    assert args.analyze_latency_stat == "mean"


# `--analyze-labels vLLM SGLang --analyze-rate requested --analyze-latency-stat p90`
# parses to ["vLLM", "SGLang"], "requested" and "p90". An unknown rate exits with status 2.
def test_analysis_flags_parse() -> None:
    parser = argparse.ArgumentParser()
    add_global_args(parser)

    args = parser.parse_args(
        "--analyze a b --analyze-labels vLLM SGLang --analyze-rate requested --analyze-latency-stat p90".split()
    )

    assert args.analyze == ["a", "b"]
    assert args.analyze_labels == ["vLLM", "SGLang"]
    assert args.analyze_rate == "requested"
    assert args.analyze_latency_stat == "p90"
    with pytest.raises(SystemExit) as exit_info:
        parser.parse_args(["--analyze", "a", "--analyze-rate", "configured"])
    assert exit_info.value.code == 2


# The doc rows for the new flags: --analyze-labels is a list of str, --analyze-rate an
# Enum (achieved, requested) with default achieved, --analyze-latency-stat a str with default mean.
def test_analysis_flag_doc_rows() -> None:
    docs: list[str] = []
    add_global_args(argparse.ArgumentParser(), docs=docs)

    rows = {row.split(" | ")[0]: row for row in docs}
    assert "| list of str |" in rows["| `--analyze-labels`"]
    assert "| Enum (achieved, requested) |" in rows["| `--analyze-rate`"]
    assert rows["| `--analyze-rate`"].endswith("(default: achieved) |")
    assert "| str |" in rows["| `--analyze-latency-stat`"]
    assert rows["| `--analyze-latency-stat`"].endswith("(default: mean) |")


# Replaces setup_logging in main so a main_cli test leaves the root logger alone.
@pytest.fixture
def quiet_main(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(main, "setup_logging", lambda level: None)


# `inference-perf --analyze a b -u out --analyze-labels x y --analyze-rate requested --analyze-latency-stat p99`
# calls analyze_reports(["a", "b"], "out", labels=["x", "y"], rate="requested", latency_stat="p99").
def test_main_cli_passes_analysis_flags(monkeypatch: pytest.MonkeyPatch, quiet_main: None) -> None:
    calls: list[tuple[list[str], str | None, dict[str, object]]] = []

    def fake_analyze_reports(report_dirs: list[str], analysis_dir: str | None = None, **kwargs: object) -> bool:
        calls.append((report_dirs, analysis_dir, kwargs))
        return True

    monkeypatch.setattr(main, "analyze_reports", fake_analyze_reports)
    monkeypatch.setattr(
        sys,
        "argv",
        ["inference-perf", "--analyze", "a", "b", "-u", "out", "--analyze-labels", "x", "y"]
        + ["--analyze-rate", "requested", "--analyze-latency-stat", "p99"],
    )

    main.main_cli()

    assert calls == [(["a", "b"], "out", {"labels": ["x", "y"], "rate": "requested", "latency_stat": "p99"})]


# 2 report directories with 1 label: main_cli exits with status 2 and prints the
# label count error as a usage error, without a traceback.
def test_main_cli_reports_bad_analysis_options_as_usage_error(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], quiet_main: None
) -> None:
    monkeypatch.setattr(sys, "argv", ["inference-perf", "--analyze", "a", "b", "--analyze-labels", "x"])

    with pytest.raises(SystemExit) as exit_info:
        main.main_cli()

    assert exit_info.value.code == 2
    stderr = capsys.readouterr().err
    assert "error: The number of labels (1) is not equal to the number of report directories (2)" in stderr
    assert "Traceback" not in stderr


# A ValueError that is not an option error (here from a fake analyze_reports, as matplotlib
# or numpy could raise while plotting) leaves main_cli as that ValueError, not as exit 2.
def test_main_cli_keeps_other_value_errors(monkeypatch: pytest.MonkeyPatch, quiet_main: None) -> None:
    def failing_analyze_reports(report_dirs: list[str], analysis_dir: str | None = None, **kwargs: object) -> None:
        raise ValueError("bad value while plotting")

    monkeypatch.setattr(main, "analyze_reports", failing_analyze_reports)
    monkeypatch.setattr(sys, "argv", ["inference-perf", "--analyze", "a"])

    with pytest.raises(ValueError, match="bad value while plotting"):
        main.main_cli()


# `inference-perf --analyze a` exits 1 when analyze_reports returns False, as it does when
# matplotlib is not installed or "a" has no stage report.
def test_main_cli_exits_1_when_the_analysis_stops(monkeypatch: pytest.MonkeyPatch, quiet_main: None) -> None:
    monkeypatch.setattr(main, "analyze_reports", lambda dirs, analysis_dir=None, **kwargs: False)
    monkeypatch.setattr(sys, "argv", ["inference-perf", "--analyze", "a"])

    with pytest.raises(SystemExit) as exit_info:
        main.main_cli()

    assert exit_info.value.code == 1


# `inference-perf --analyze a` returns without exiting when analyze_reports returns True.
def test_main_cli_returns_when_the_analysis_draws_the_charts(monkeypatch: pytest.MonkeyPatch, quiet_main: None) -> None:
    monkeypatch.setattr(main, "analyze_reports", lambda dirs, analysis_dir=None, **kwargs: True)
    monkeypatch.setattr(sys, "argv", ["inference-perf", "--analyze", "a"])

    main.main_cli()


# `inference-perf --analyze a --analyze-group-by-labels tenant` groups the requests of "a" and returns
# without exiting when analyze_reports then returns False, as it does without matplotlib: the
# grouping needs neither matplotlib nor the per-stage reports.
def test_main_cli_does_not_exit_when_grouping_succeeds_and_the_charts_stop(
    monkeypatch: pytest.MonkeyPatch, quiet_main: None
) -> None:
    calls: list[str] = []
    monkeypatch.setattr(main, "analyze_label_slices", lambda dirs, groups: calls.append("slices"))
    monkeypatch.setattr(main, "analyze_reports", lambda dirs, analysis_dir=None, **kwargs: False)
    monkeypatch.setattr(sys, "argv", ["inference-perf", "--analyze", "a", "--analyze-group-by-labels", "tenant"])

    main.main_cli()

    assert calls == ["slices"]


# `inference-perf --analyze a --analyze-group-by-labels tenant tenant,priority` groups the requests
# of "a" by those two label groups, then draws the charts as it does without the flag.
def test_main_cli_groups_by_labels_before_charts(monkeypatch: pytest.MonkeyPatch, quiet_main: None) -> None:
    calls: list[tuple[str, list[str], object]] = []
    monkeypatch.setattr(main, "analyze_label_slices", lambda dirs, groups: calls.append(("slices", dirs, groups)))

    def fake_analyze_reports(dirs: list[str], analysis_dir: str | None = None, **kwargs: object) -> bool:
        calls.append(("charts", dirs, None))
        return True

    monkeypatch.setattr(main, "analyze_reports", fake_analyze_reports)
    monkeypatch.setattr(
        sys, "argv", ["inference-perf", "--analyze", "a", "--analyze-group-by-labels", "tenant", "tenant,priority"]
    )

    main.main_cli()

    assert calls == [("slices", ["a"], ["tenant", "tenant,priority"]), ("charts", ["a"], None)]


# Without --analyze-group-by-labels no grouping runs: only the charts are drawn.
def test_main_cli_does_not_group_without_the_flag(monkeypatch: pytest.MonkeyPatch, quiet_main: None) -> None:
    calls: list[str] = []
    monkeypatch.setattr(main, "analyze_label_slices", lambda dirs, groups: calls.append("slices"))

    def fake_analyze_reports(dirs: list[str], analysis_dir: str | None = None, **kwargs: object) -> bool:
        calls.append("charts")
        return True

    monkeypatch.setattr(main, "analyze_reports", fake_analyze_reports)
    monkeypatch.setattr(sys, "argv", ["inference-perf", "--analyze", "a"])

    main.main_cli()

    assert calls == ["charts"]


# A report directory with no per-request report: main_cli exits with status 2 and names the
# missing file as a usage error, without a traceback.
def test_main_cli_reports_missing_per_request_report_as_usage_error(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], quiet_main: None, tmp_path: Path
) -> None:
    monkeypatch.setattr(sys, "argv", ["inference-perf", "--analyze", str(tmp_path), "--analyze-group-by-labels", "tenant"])

    with pytest.raises(SystemExit) as exit_info:
        main.main_cli()

    assert exit_info.value.code == 2
    stderr = capsys.readouterr().err
    assert "per_request_lifecycle_metrics.json not found" in stderr
    assert "Traceback" not in stderr


# --analyze-group-by-labels with no --analyze: main_cli exits with status 2 and says the flag needs
# --analyze, instead of starting a benchmark.
def test_main_cli_rejects_group_by_labels_without_analyze(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], quiet_main: None
) -> None:
    monkeypatch.setattr(sys, "argv", ["inference-perf", "--analyze-group-by-labels", "tenant"])

    with pytest.raises(SystemExit) as exit_info:
        main.main_cli()

    assert exit_info.value.code == 2
    assert "--analyze-group-by-labels needs --analyze" in capsys.readouterr().err


# A config field that is a Distribution OR an expression string keeps both CLI forms. Inputs: the real Config
# parsed with '--data.input_distribution.mean 600' and, separately, '--data.input_distribution "Normal(512, 128)"'.
# Expected: the nested flag exists and lands at data.input_distribution.mean as the float 600.0; the whole-value
# flag lands as a string.
def test_model_or_string_field_keeps_nested_flags() -> None:
    from inference_perf.utils.cli_parser import unflatten_dict

    parser = argparse.ArgumentParser()
    add_pydantic_args(parser, Config)
    nested = unflatten_dict(vars(parser.parse_args(["--data.input_distribution.mean", "600"])))
    assert nested == {"data": {"input_distribution": {"mean": 600.0}}}
    whole = unflatten_dict(vars(parser.parse_args(["--data.input_distribution", "Normal(512, 128)"])))
    assert whole == {"data": {"input_distribution": "Normal(512, 128)"}}


# Setting the whole value and one of its fields in the same command is ambiguous. Input: both
# '--data.input_distribution "Normal(512, 128)"' and '--data.input_distribution.mean 600'. Expected: a ValueError
# naming the conflict, in either key order.
def test_whole_value_and_field_flags_conflict() -> None:
    import pytest

    from inference_perf.utils.cli_parser import unflatten_dict

    for flat in (
        {"data.input_distribution": "Normal(512, 128)", "data.input_distribution.mean": "600"},
        {"data.input_distribution.mean": "600", "data.input_distribution": "Normal(512, 128)"},
    ):
        with pytest.raises(ValueError, match="set the whole value or its fields, not both"):
            unflatten_dict(flat)


# End-to-end read_config with CLI overrides over YAML: an expression CLI flag replaces a YAML
# Distribution block, a nested Distribution CLI flag replaces a YAML expression string, and numeric
# CLI strings on union-typed length/insertion_point fields load cleanly and sample their exact values.
def test_cli_overrides_over_yaml_expressions_and_numeric_strings(tmp_path: Path) -> None:
    import numpy as np

    from inference_perf.config import Distribution, read_config
    from inference_perf.datagen.multimodal_sampling import sample_insertion_point
    from inference_perf.utils.cli_parser import unflatten_dict
    from inference_perf.utils.numeric.distribution import sample_lengths

    parser = argparse.ArgumentParser()
    add_pydantic_args(parser, Config)

    yaml_block = tmp_path / "block.yml"
    yaml_block.write_text(
        "data:\n"
        "  type: synthetic\n"
        "  input_distribution:\n"
        "    min: 10\n"
        "    max: 100\n"
        "    mean: 50\n"
        "  output_distribution: 'floor(Uniform(5, 10))'\n"
    )
    expr_override = unflatten_dict(vars(parser.parse_args(["--data.input_distribution", "floor(Uniform(30, 40))"])))
    cfg_expr = read_config(str(yaml_block), cli_overrides=expr_override)
    assert cfg_expr.data.input_distribution == "floor(Uniform(30, 40))"

    yaml_expr = tmp_path / "expr.yml"
    yaml_expr.write_text(
        "data:\n"
        "  type: synthetic\n"
        "  input_distribution: 'floor(Uniform(10, 20))'\n"
        "  output_distribution: 'floor(Uniform(5, 10))'\n"
    )
    nested_override = unflatten_dict(vars(parser.parse_args(["--data.input_distribution.mean", "600"])))
    cfg_nested = read_config(str(yaml_expr), cli_overrides=nested_override)
    assert isinstance(cfg_nested.data.input_distribution, Distribution)
    assert cfg_nested.data.input_distribution.mean == 600.0

    numeric_cli = unflatten_dict(
        vars(
            parser.parse_args(
                [
                    "--data.type",
                    "shared_prefix",
                    "--data.shared_prefix.question_len",
                    "50",
                    "--data.multimodal.image.insertion_point",
                    "0.5",
                ]
            )
        )
    )
    cfg_num = read_config(cli_overrides=numeric_cli)
    assert cfg_num.data.shared_prefix is not None
    assert cfg_num.data.shared_prefix.question_len == "50"
    assert sample_lengths(cfg_num.data.shared_prefix.question_len, 3, np.random.default_rng(0)).tolist() == [50, 50, 50]
    assert cfg_num.data.multimodal is not None and cfg_num.data.multimodal.image is not None
    assert cfg_num.data.multimodal.image.insertion_point == "0.5"
    assert sample_insertion_point(cfg_num.data.multimodal.image.insertion_point, np.random.default_rng(0)) == 0.5


# A run that reports stage 0's requests, its sessions and its batches prints one stage block, with the request report:
# a harness that reads the block between "=== START_STAGE_0 ===" and "=== END_STAGE_0 ===" finds the report it knows.
def test_main_cli_prints_the_request_report_of_a_stage(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], quiet_main: None
) -> None:
    names = ["stage_0_lifecycle_metrics", "stage_0_session_lifecycle_metrics", "stage_0_batch_lifecycle_metrics"]
    runner = Mock()
    runner.generate_reports.return_value = [ReportFile(name=name, contents={"report": name}) for name in names]
    monkeypatch.setattr(main, "InferencePerfRunner", Mock(return_value=runner))
    monkeypatch.setattr(
        sys,
        "argv",
        ["inference-perf", "--server.type", "mock", "--server.base_url", "http://localhost:8000", "--data.type", "mock"]
        + ["--load.num_workers", "0", "--load.stages", '[{"rate": 1, "duration": 1}]'],
    )

    main.main_cli()

    stdout = capsys.readouterr().out
    assert stdout.count("=== START_STAGE_0 ===") == 1
    assert '=== START_STAGE_0 ===\n{\n  "report": "stage_0_lifecycle_metrics"\n}\n=== END_STAGE_0 ===' in stdout


# The full CLI parser (global flags + every Config field) renders `--help` text without raising.
# A field description with a literal "%" (e.g. "~20-40% of its size") used to crash argparse with
# "TypeError: %o format: an integer is required, not dict".
def test_full_parser_help_renders() -> None:
    parser = argparse.ArgumentParser()
    add_global_args(parser)
    add_pydantic_args(parser, Config)

    help_text = parser.format_help()

    assert "--data.synthetic_agentic.context_compaction.target_tokens" in help_text
    assert "~20-40% of its size" in " ".join(help_text.split())


# A "%" in a field description shows up once in --help and once in the generated docs row.
def test_percent_in_description_is_escaped_for_help_only() -> None:
    class PercentModel(BaseModel):
        share: int = Field(default=1, description="Keep 50% of the window")

    parser = argparse.ArgumentParser()
    docs = add_pydantic_args(parser, PercentModel)

    assert "Keep 50% of the window" in parser.format_help()
    assert docs == ["| `--share` | int | Keep 50% of the window |"]


# Every spelling pydantic reads as a boolean in a YAML config means the same on the command line:
# `--api.streaming on` gives True and `--api.streaming off` gives False, in any letter case.
@pytest.mark.parametrize(
    ("value", "expected"),
    [(value, True) for value in ("true", "True", "1", "yes", "on", "ON", "y", "t")]
    + [(value, False) for value in ("false", "False", "0", "no", "off", "OFF", "n", "f")],
)
def test_boolean_flag_accepts_config_spellings(value: str, expected: bool) -> None:
    parser = argparse.ArgumentParser()
    add_pydantic_args(parser, Config)

    assert vars(parser.parse_args(["--api.streaming", value])) == {"api.streaming": expected}


# `--api.streaming ture` (a typo), `enabled`, `2` and an empty value are not booleans: main_cli exits
# with status 2 and names the flag and the value, instead of running the benchmark with streaming off.
@pytest.mark.parametrize("value", ["ture", "enabled", "2", ""])
def test_main_cli_rejects_a_value_that_is_not_boolean(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], quiet_main: None, value: str
) -> None:
    # Stops a main_cli that accepts the value before it starts a benchmark.
    monkeypatch.setattr(main, "read_config", Mock(side_effect=AssertionError("the value was accepted")))
    monkeypatch.setattr(sys, "argv", ["inference-perf", "--api.streaming", value])

    with pytest.raises(SystemExit) as exit_info:
        main.main_cli()

    assert exit_info.value.code == 2
    assert f"argument --api.streaming: invalid boolean value: {value!r}" in capsys.readouterr().err


_DATASET_PATH_FLAGS = (
    "--data.otel_trace_replay.hf_dataset_path",
    "--data.weka_trace_replay.hf_dataset_path",
    "--data.tracelab_trace_replay.hf_dataset_path",
)


# A plain HuggingFace name and a JSON object both parse for the otel, weka, and tracelab
# dataset-path flags. Input: someuser/somedataset, the quoted form '"someuser/somedataset"',
# and {"path": "someuser/somedataset", "split": "train"}. Expected: the bare name as a string,
# the quoted form as that same string, and the object as a dict.
@pytest.mark.parametrize("flag", _DATASET_PATH_FLAGS)
def test_hf_dataset_path_accepts_a_plain_name_and_a_json_object(flag: str) -> None:
    parser = argparse.ArgumentParser()
    add_pydantic_args(parser, Config)
    dest = flag.removeprefix("--")

    plain = vars(parser.parse_args([flag, "someuser/somedataset"]))
    assert plain[dest] == "someuser/somedataset"

    quoted = vars(parser.parse_args([flag, '"someuser/somedataset"']))
    assert quoted[dest] == "someuser/somedataset"

    raw = '{"path": "someuser/somedataset", "split": "train"}'
    parsed = vars(parser.parse_args([flag, raw]))
    assert parsed[dest] == {"path": "someuser/somedataset", "split": "train"}

    action = parser._option_string_actions[flag]
    assert action.type is parse_json_or_plain_string
    assert action.help is not None and action.help.endswith("(plain string or JSON)")


# A list flag is still JSON only. Input: --load.stages not-json. Expected: argparse exits 2
# and does not keep the plain string.
def test_json_list_flag_still_rejects_a_plain_string() -> None:
    parser = argparse.ArgumentParser()
    add_pydantic_args(parser, Config)

    stages = parser._option_string_actions["--load.stages"]
    assert stages.type is json.loads

    with pytest.raises(SystemExit) as exit_info:
        parser.parse_args(["--load.stages", "not-json"])
    assert exit_info.value.code == 2
