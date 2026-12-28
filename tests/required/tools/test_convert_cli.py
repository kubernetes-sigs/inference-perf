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
"""Exit behavior of ``inference-perf-convert``: 0 converted, 2 refused with

no config written, 1 usage error. The emitted file must load back through
``read_config`` and carry the conversion record in its comment block.
"""

import builtins
from pathlib import Path
from typing import IO, List

import pytest

import inference_perf.tools.convert.cli as cli_module
from inference_perf.config import read_config
from inference_perf.tools.convert import run


@pytest.mark.parametrize(
    "peer_args",
    [
        ["--image-width-mean", "512", "--image-height-mean", "512"],
        ["--audio-length-mean", "5"],
        ["--video-width", "640", "--video-height", "360", "--video-format", "mp4"],
        ["--apply-chat-template"],
    ],
)
@pytest.mark.parametrize("existing_output", [False, True])
# Media and template-length compensation cannot be represented by random
# completions. Exit 2, print no config and leave even an existing file intact.
def test_aiperf_unrepresentable_payload_writes_nothing(
    peer_args: List[str], existing_output: bool, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "converted.yaml"
    if existing_output:
        out.write_text("existing config\n")
    argv = ["aiperf-profile", "--peer-version", "v0.12.0", "-o", str(out), "--"]
    argv += ["--model", "m", "--endpoint-type", "completions", "--osl", "64"] + peer_args
    assert run(argv) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert f"REFUSE {peer_args[0]}:" in captured.err
    if existing_output:
        assert out.read_text() == "existing config\n"
    else:
        assert not out.exists()


def test_convert_writes_a_loadable_config(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "converted.yaml"
    argv = [
        "vllm-bench",
        "--peer-version",
        "v0.10.0",
        "-o",
        str(out),
        "--",
        "--model",
        "google/gemma-3-270m",
        "--dataset-name",
        "random",
        "--num-prompts",
        "600",
        "--request-rate",
        "40",
        "--ignore-eos",
    ]
    assert run(argv) == 0
    text = out.read_text()
    assert text.startswith("# Converted by inference-perf-convert (#755)")
    assert "# assumptions:" in text
    assert "# NO EQUIVALENT:" in text
    config = read_config(str(out))
    assert config.server is not None
    assert config.server.ignore_eos is True


# cp1252_default_open("f", "w") opens f as cp1252, as text-mode open() does on most Windows hosts.
# An explicit encoding= is passed through unchanged.
def cp1252_default_open(file: str, mode: str = "r", encoding: str | None = None) -> IO[str]:
    return builtins.open(file, mode, encoding=encoding or "cp1252")


# --model "caf\u00e9-\u6771\u4eac/gemma-3-270m" reaches the file through the comment block, which echoes the
# peer argv. With open() defaulting to cp1252, the file is still UTF-8: run() exits 0 and read_config
# loads it. cp1252 would write "\u00e9" as a byte that is not valid UTF-8 and cannot encode the CJK text.
def test_convert_writes_utf8_regardless_of_locale(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cli_module, "open", cp1252_default_open, raising=False)
    model = "caf\u00e9-\u6771\u4eac/gemma-3-270m"
    out = tmp_path / "converted.yaml"
    argv = ["vllm-bench", "--peer-version", "v0.10.0", "-o", str(out), "--"]
    argv += ["--model", model, "--dataset-name", "random", "--num-prompts", "600", "--request-rate", "40"]

    assert run(argv) == 0

    assert model in out.read_text(encoding="utf-8")
    config = read_config(str(out))
    assert config.server is not None
    assert config.server.model_name == model


def test_refusal_exits_2_and_writes_nothing(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "converted.yaml"
    argv = [
        "vllm-bench",
        "--peer-version",
        "v0.10.0",
        "-o",
        str(out),
        "--",
        "--model",
        "m",
        "--temperature",
        "0.7",
        "--dataset-name",
        "sonnet",
    ]
    assert run(argv) == 2
    assert not out.exists()
    err = capsys.readouterr().err
    assert "REFUSE --temperature:" in err
    assert "REFUSE --dataset-name:" in err


def test_usage_error_exits_1(capsys: pytest.CaptureFixture[str]) -> None:
    # Missing required --model is a peer usage error, not a refusal.
    argv = ["vllm-bench", "--peer-version", "v0.10.0", "--", "--dataset-name", "random"]
    assert run(argv) == 1
    assert "error:" in capsys.readouterr().err


# The converter's own usage errors exit 1 as well: no --peer-version, an unknown tool, an unknown flag.
@pytest.mark.parametrize(
    "argv, message",
    [
        (["vllm-bench"], "the following arguments are required: --peer-version"),
        (["wrk", "--peer-version", "v0.34.0"], "argument tool: invalid choice: 'wrk'"),
        (["vllm-bench", "--peer-version", "v0.34.0", "--model", "m"], "unrecognized arguments: --model m"),
    ],
)
def test_own_usage_error_exits_1(argv: List[str], message: str, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as error:
        run(argv)
    assert error.value.code == 1
    assert message in capsys.readouterr().err


def test_aiperf_stdout_roundtrip(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    argv = [
        "aiperf-profile",
        "--peer-version",
        "v0.12.0",
        "--",
        "--model",
        "m",
        "--endpoint-type",
        "completions",
        "--streaming",
        "--osl",
        "64",
    ]
    assert run(argv) == 0
    out = capsys.readouterr().out
    assert "aiperf profile @ v0.12.0" in out
    saved = tmp_path / "aiperf.yaml"
    saved.write_text(out)
    config = read_config(str(saved))
    assert config.api.streaming is True


def test_sweep_list_is_a_refusal_not_a_usage_error(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "converted.yaml"
    argv = ["aiperf-profile", "--peer-version", "v0.12.0", "-o", str(out), "--", "--model", "m", "--osl", "64"]
    assert run(argv + ["--concurrency", "8,16"]) == 2
    assert not out.exists()
    err = capsys.readouterr().err
    assert "REFUSE --concurrency: '8,16' is a parameter sweep" in err


def test_api_key_never_reaches_the_emitted_file(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    argv = ["aiperf-profile", "--peer-version", "v0.12.0", "--"]
    argv += ["--model", "m", "--endpoint-type", "completions", "--osl", "64", "--api-key", "sk-test"]
    assert run(argv) == 0
    out = capsys.readouterr().out
    assert "sk-test" not in out
    assert "--api-key '<redacted>'" in out  # the recorded argv is scrubbed too
    body = "\n".join(line for line in out.splitlines() if not line.startswith("#"))
    assert "api_key" not in body
    comment = " ".join(line.lstrip("# ") for line in out.splitlines() if line.startswith("#"))
    assert "set server.api_key" in comment  # the assumption line, however the block wraps
    saved = tmp_path / "aiperf.yaml"
    saved.write_text(out)
    config = read_config(str(saved))
    assert config.server is not None
    assert config.server.api_key is None


def test_api_key_equals_spelling_is_redacted(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    argv = ["aiperf-profile", "--peer-version", "v0.12.0", "--"]
    argv += ["--model", "m", "--endpoint-type", "completions", "--osl", "64", "--api-key=sk-test"]
    assert run(argv) == 0
    out = capsys.readouterr().out
    assert "sk-test" not in out
    assert "--api-key=<redacted>" in out


def test_credential_header_never_reaches_the_emitted_file(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    argv = ["aiperf-profile", "--peer-version", "v0.12.0", "--", "--model", "m", "--endpoint-type", "completions"]
    argv += ["--osl", "64", "-H", "Authorization: Bearer sk-x", "--header", "X-Team: infra"]
    assert run(argv) == 0
    out = capsys.readouterr().out
    assert "sk-x" not in out
    assert "-H 'Authorization: <redacted>'" in out  # the recorded argv keeps the name, loses the value
    body = "\n".join(line for line in out.splitlines() if not line.startswith("#"))
    assert "Authorization" not in body
    assert "X-Team: infra" in body
    comment = " ".join(line.lstrip("# ") for line in out.splitlines() if line.startswith("#"))
    assert "set api.headers Authorization" in comment
    saved = tmp_path / "aiperf.yaml"
    saved.write_text(out)
    config = read_config(str(saved))
    assert config.api.headers == {"X-Team": "infra"}


def test_malformed_header_name_exits_2(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "converted.yaml"
    argv = ["aiperf-profile", "--peer-version", "v0.12.0", "-o", str(out), "--", "--model", "m", "--osl", "64"]
    assert run(argv + ["--header", ' {"X-C": "3"}']) == 2
    assert not out.exists()
    err = capsys.readouterr().err
    assert "REFUSE --header:" in err
    assert "'{\"X-C\"'" in err


# One --header occurrence carrying two tokens (aiperf's consume_multiple): the
# credential in the second token is scrubbed from the recorded argv and
# dropped from the emitted config, exit 0.
def test_multi_token_header_credential_never_reaches_the_emitted_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    argv = ["aiperf-profile", "--peer-version", "v0.12.0", "--", "--model", "m", "--osl", "64"]
    argv += ["--header", "X-Team: infra", "Authorization: Bearer sk-y", "--endpoint-type", "completions"]
    assert run(argv) == 0
    out = capsys.readouterr().out
    assert "sk-y" not in out
    assert "'Authorization: <redacted>'" in out
    saved = tmp_path / "aiperf.yaml"
    saved.write_text(out)
    config = read_config(str(saved))
    assert config.api.headers == {"X-Team": "infra"}


# A mistyped header entry (= where : belongs) exits 1 with a usage error that
# names the occurrence and keeps the credential out of stderr.
def test_header_usage_error_keeps_the_credential_out_of_stderr(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out_path = tmp_path / "converted.yaml"
    argv = ["aiperf-profile", "--peer-version", "v0.12.0", "-o", str(out_path), "--"]
    argv += ["--model", "m", "--endpoint-type", "completions", "--osl", "64", "-H", "Authorization=Bearer sk-live-123"]
    assert run(argv) == 1
    assert not out_path.exists()
    err = capsys.readouterr().err
    assert "sk-live-123" not in err
    assert "--header #1" in err
