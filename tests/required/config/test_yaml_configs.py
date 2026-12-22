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
"""Keep the YAML checked into this repo honest.

Two separate properties, because "is this YAML OK" means two different things:

1. Every tracked YAML file parses as YAML (`test_every_tracked_yaml_parses`). Cheap, and it
   covers workflow files and manifests that nothing else in the unit tier loads.
2. Every file that is an inference-perf *config* still satisfies the current schema
   (`test_config_yaml_matches_schema`). This is the anti-staleness gate: as the schema
   evolves, examples and docs would otherwise desync from the code with no signal.

The third test is the one that keeps this honest over time. Classifying files by directory
means a new directory of configs would simply never be validated, which is the exact silent
failure this file exists to prevent, so `test_every_tracked_yaml_is_classified` fails until
someone puts each new YAML in one bucket or the other.

Note that (2) only has teeth because the config models set `extra="forbid"` (see
`StrictBaseModel`). With Pydantic's default an obsolete key is discarded silently, so a
stale config would validate cleanly while quietly losing the setting it meant to apply.
"""

import math
import re
import subprocess
import typing
from fnmatch import fnmatch
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pytest
from pydantic import BaseModel, ConfigDict
import yaml

from inference_perf.config import DataGenType, read_config
from inference_perf.config.common import LegacyDistributionBlock
from inference_perf.utils.numeric.distribution import sample_values, value_bounds

REPO_ROOT = Path(__file__).resolve().parents[3]

# Directories and files that are inference-perf configs, i.e. loadable by `read_config`.
CONFIG_DIRS = ("examples", "workload-catalog", "e2e")
CONFIG_FILES = ("config.yml", "config-weka.yaml", "demos/kubecon-na-2025/config.yaml")

# YAML that is deliberately not an inference-perf config. Each entry is a directory prefix or
# an exact path, with the reason it cannot be schema-validated.
NON_CONFIG_PREFIXES = {
    ".github/": "GitHub Actions workflows",
    "deploy/": "Helm templates; Go templating is not parseable YAML by design",
    "tests/": "test fixtures and server manifests, not inference-perf configs",
    "demos/kubecon-na-2025/vllm": "multi-document Kubernetes manifests",
}
NON_CONFIG_FILES = {
    "cloudbuild.yaml": "Google Cloud Build config",
    ".coderabbit.yaml": "CodeRabbit PR review config",
    ".pre-push-config.yaml": "pre-commit config",
    "examples/vllm/docker-compose.yml": "docker-compose service definition",
    "examples/vllm/prometheus.yml": "Prometheus scrape config",
    "examples/sglang/docker-compose.yml": "docker-compose service definition",
    "examples/sglang/prometheus.yml": "Prometheus scrape config",
    "examples/tgi/docker-compose.yml": "docker-compose service definition",
    "examples/tgi/prometheus.yml": "Prometheus scrape config",
}
# Like NON_CONFIG_FILES, but with wildcards, for groups of files that keep growing (e.g. one
# per test case directory). Adding a new case directory must not need an edit here. It is a
# per-file pattern rather than a whole-directory one because the inference-perf.yaml sitting
# next to each expected.yaml still needs to be schema-checked.
NON_CONFIG_GLOBS = {
    "e2e/tests/parity/cases/*/expected.yaml": "tool-parity case invariants, not inference-perf configs",
}


def _tracked_yaml_files() -> List[str]:
    out = subprocess.check_output(
        ["git", "ls-files", "*.yaml", "*.yml"],
        cwd=REPO_ROOT,
        text=True,
    )
    return sorted(p for p in out.split("\n") if p)


# True if path matches any NON_CONFIG_GLOBS pattern, e.g.
# "e2e/tests/parity/cases/a_fixed_rate/expected.yaml".
def _matches_non_config_glob(path: str) -> bool:
    return any(fnmatch(path, pattern) for pattern in NON_CONFIG_GLOBS)


def _is_config(path: str) -> bool:
    if path in CONFIG_FILES:
        return True
    if path in NON_CONFIG_FILES or _matches_non_config_glob(path):
        return False
    return any(path.startswith(f"{d}/") for d in CONFIG_DIRS)


def _is_declared_non_config(path: str) -> bool:
    if path in NON_CONFIG_FILES or _matches_non_config_glob(path):
        return True
    return any(path.startswith(prefix) for prefix in NON_CONFIG_PREFIXES)


ALL_YAML = _tracked_yaml_files()
CONFIG_YAML = [p for p in ALL_YAML if _is_config(p)]


def test_repo_has_tracked_yaml() -> None:
    """Guard against the discovery itself silently returning nothing."""
    assert ALL_YAML, "no tracked YAML found; is git ls-files working from the repo root?"
    assert CONFIG_YAML, "no config YAML discovered; CONFIG_DIRS/CONFIG_FILES are likely stale"


@pytest.mark.parametrize("rel_path", ALL_YAML)
def test_every_tracked_yaml_parses(rel_path: str) -> None:
    """Every tracked YAML is syntactically valid, including multi-document files."""
    if rel_path.startswith("deploy/"):
        pytest.skip("Helm template, not parseable as plain YAML")
    with open(REPO_ROOT / rel_path) as f:
        list(yaml.safe_load_all(f))


@pytest.mark.parametrize("rel_path", CONFIG_YAML)
def test_config_yaml_matches_schema(rel_path: str) -> None:
    """Every config YAML in the repo still satisfies the current schema.

    Uses `read_config` rather than `Config(**data)` so the test exercises the same path the
    CLI does, including default merging and load-stage type conversion.
    """
    read_config(str(REPO_ROOT / rel_path))


@pytest.mark.parametrize("rel_path", ALL_YAML)
def test_every_tracked_yaml_is_classified(rel_path: str) -> None:
    """Every tracked YAML is either schema-validated or explicitly declared a non-config.

    If this fails for a file you just added, add it to CONFIG_DIRS/CONFIG_FILES if it is an
    inference-perf config, or to NON_CONFIG_PREFIXES/NON_CONFIG_FILES/NON_CONFIG_GLOBS with a
    reason if it is not. Silently unvalidated config YAML is what this whole module exists to
    prevent.
    """
    assert _is_config(rel_path) or _is_declared_non_config(rel_path), (
        f"{rel_path} is neither validated as a config nor declared a non-config. Add it to "
        "CONFIG_DIRS/CONFIG_FILES or NON_CONFIG_PREFIXES/NON_CONFIG_FILES/NON_CONFIG_GLOBS."
    )


# Return the LegacyDistributionBlock marker carried by a config field annotation, if any.
def _legacy_marker(annotation: object, metadata: List[object]) -> Optional[LegacyDistributionBlock]:
    for item in metadata:
        if isinstance(item, LegacyDistributionBlock):
            return item
    if typing.get_origin(annotation) is typing.Annotated:
        inner, *extras = typing.get_args(annotation)
        return _legacy_marker(inner, list(extras))
    for arg in typing.get_args(annotation):
        found = _legacy_marker(arg, [])
        if found is not None:
            return found
    return None


# Walk a validated Pydantic model and collect every (field_path, value, integer) for expression-capable fields.
def _collect_expression_values(model: BaseModel, prefix: str = "") -> List[Tuple[str, Union[int, float, str], bool]]:
    found: List[Tuple[str, Union[int, float, str], bool]] = []
    for name, info in type(model).model_fields.items():
        if info.deprecated:
            continue
        value = getattr(model, name)
        path = f"{prefix}.{name}" if prefix else name
        marker = _legacy_marker(info.annotation, list(info.metadata))
        if marker is not None and isinstance(value, (int, float, str)) and not isinstance(value, bool):
            found.append((path, value, marker.integer))
        elif isinstance(value, BaseModel):
            found.extend(_collect_expression_values(value, path))
        elif isinstance(value, list):
            for idx, item in enumerate(value):
                if isinstance(item, BaseModel):
                    found.extend(_collect_expression_values(item, f"{path}[{idx}]"))
    return found


# Smoke-test every real config YAML in the repo against the expression-backed distribution samplers:
# every expression/number configured in examples/, workload-catalog/, and e2e/ compiles and draws finite samples.
@pytest.mark.parametrize("rel_path", CONFIG_YAML)
def test_config_yaml_distributions_sample_cleanly(rel_path: str) -> None:
    cfg = read_config(str(REPO_ROOT / rel_path))
    rng = np.random.default_rng(0)
    io_paths = {"data.input_distribution", "data.output_distribution"}

    for path, value, integer in _collect_expression_values(cfg):
        if path in io_paths and cfg.data.type not in (DataGenType.Synthetic, DataGenType.Random):
            # Dataset types (shareGPT, etc.) read provable bounds as a length filter, not as a sampler.
            lo, hi = value_bounds(value)
            assert np.isfinite(lo) and np.isfinite(hi) and lo <= hi, f"{rel_path}:{path} has invalid filter bounds {(lo, hi)}"
            continue
        draws = sample_values(value, 5, rng, integer=integer)
        assert len(draws) == 5 and np.all(np.isfinite(draws)), f"{rel_path}:{path} produced non-finite draws"


class _CatalogFieldSpec(BaseModel):
    model_config = ConfigDict(extra="ignore")

    min: float
    max: float
    mean: float
    standard_deviation: float


class _CatalogConfigJson(BaseModel):
    model_config = ConfigDict(extra="ignore")

    multi_turn: bool
    system_prompt: _CatalogFieldSpec
    number_of_turns: _CatalogFieldSpec
    input_sequence_length: _CatalogFieldSpec
    input_sequence_length_per_turn: _CatalogFieldSpec
    output_sequence_length: _CatalogFieldSpec
    time_between_turns: _CatalogFieldSpec


_LOGNORMAL_CALL_RE = re.compile(r"LogNormal\(\s*([^,\s]+)\s*,\s*([^)\s]+)\s*\)")
_NORMAL_CALL_RE = re.compile(r"Normal\(\s*([^,\s]+)\s*,\s*([^)\s]+)\s*\)")

# Existing catalog overrides where inference-perf.yaml intentionally caps below config.json max.
_CATALOG_MAX_OVERRIDES: Dict[Tuple[str, str], float] = {
    ("code-generation", "tool_call_latency_sec"): 100.0,
}


# Discover every workload-catalog entry that pairs a conversation_replay YAML with config.json.
def _workload_catalog_conversation_replay_dirs() -> List[str]:
    catalog_root = REPO_ROOT / "workload-catalog"
    found: List[str] = []
    for entry in sorted(catalog_root.iterdir()):
        if not entry.is_dir():
            continue
        cfg_yaml = entry / "inference-perf.yaml"
        cfg_json = entry / "config.json"
        if not (cfg_yaml.exists() and cfg_json.exists()):
            continue
        cfg = read_config(str(cfg_yaml))
        if cfg.data.conversation_replay is not None:
            found.append(entry.name)
    return found


CATALOG_CONVERSATION_REPLAY = _workload_catalog_conversation_replay_dirs()


# Guard against catalog moment verification silently skipping entries.
def test_workload_catalog_conversation_replay_discovered() -> None:
    assert len(CATALOG_CONVERSATION_REPLAY) >= 6


# Every migrated workload-catalog expression matches its config.json moments and bounds.
@pytest.mark.parametrize("catalog_name", CATALOG_CONVERSATION_REPLAY)
def test_workload_catalog_expressions_match_config_json(catalog_name: str) -> None:
    entry_dir = REPO_ROOT / "workload-catalog" / catalog_name
    spec = _CatalogConfigJson.model_validate_json((entry_dir / "config.json").read_text())
    cfg = read_config(str(entry_dir / "inference-perf.yaml"))
    cr = cfg.data.conversation_replay
    assert cr is not None

    assert cr.shared_system_prompt_len == spec.system_prompt.mean

    field_pairs: List[Tuple[str, Optional[Union[int, float, str]], _CatalogFieldSpec]] = [
        ("turns_per_conversation", cr.turns_per_conversation, spec.number_of_turns),
        ("output_tokens_per_turn", cr.output_tokens_per_turn, spec.output_sequence_length),
    ]
    if spec.multi_turn:
        field_pairs.extend(
            [
                ("dynamic_system_prompt_len", cr.dynamic_system_prompt_len, spec.input_sequence_length),
                ("input_tokens_per_turn", cr.input_tokens_per_turn, spec.input_sequence_length_per_turn),
                ("tool_call_latency_sec", cr.tool_call_latency_sec, spec.time_between_turns),
            ]
        )
    else:
        field_pairs.append(("input_tokens_per_turn", cr.input_tokens_per_turn, spec.input_sequence_length))

    for field_name, value, target in field_pairs:
        assert value is not None, f"{catalog_name}.{field_name} is missing"
        expected_max = _CATALOG_MAX_OVERRIDES.get((catalog_name, field_name), target.max)

        if isinstance(value, (int, float)):
            assert math.isclose(float(value), target.mean, rel_tol=1e-9), (
                f"{catalog_name}.{field_name}: fixed value {value} != {target.mean}"
            )
            continue

        lo, hi = value_bounds(value)
        assert math.isclose(lo, target.min, rel_tol=1e-9) and math.isclose(hi, expected_max, rel_tol=1e-9), (
            f"{catalog_name}.{field_name}: bounds {(lo, hi)} != {(target.min, expected_max)}"
        )

        if lognormal := _LOGNORMAL_CALL_RE.search(value):
            mu, sigma = float(lognormal.group(1)), float(lognormal.group(2))
            implied_mean = math.exp(mu + sigma**2 / 2.0)
            implied_std = implied_mean * math.sqrt(math.expm1(sigma**2))
            assert math.isclose(implied_mean, target.mean, rel_tol=0.002), (
                f"{catalog_name}.{field_name}: LogNormal({mu}, {sigma}) mean {implied_mean:.3f} != {target.mean}"
            )
            assert math.isclose(implied_std, target.standard_deviation, rel_tol=0.002), (
                f"{catalog_name}.{field_name}: LogNormal({mu}, {sigma}) std {implied_std:.3f} != {target.standard_deviation}"
            )
        elif normal := _NORMAL_CALL_RE.search(value):
            mean, std = float(normal.group(1)), float(normal.group(2))
            assert math.isclose(mean, target.mean, rel_tol=1e-9), (
                f"{catalog_name}.{field_name}: Normal mean {mean} != {target.mean}"
            )
            assert math.isclose(std, target.standard_deviation, rel_tol=1e-9), (
                f"{catalog_name}.{field_name}: Normal std {std} != {target.standard_deviation}"
            )
        elif "Uniform(" in value:
            # Uniform bounds were already verified above.
            pass
        else:
            pytest.fail(f"{catalog_name}.{field_name}: unrecognized distribution expression {value!r}")
