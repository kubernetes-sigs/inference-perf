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
from collections.abc import Sequence
import json
import typing
from enum import Enum
from pydantic import BaseModel, SecretStr

from inference_perf.analysis.analyze import RATE_CHOICES

_DEPRECATED_GLOBAL_FLAGS: dict[str, str] = {
    "--config_file": "--config-file",
}


def normalize_deprecated_global_args(argv: Sequence[str]) -> tuple[list[str], list[str]]:
    """Rewrite deprecated global CLI flags to their canonical spellings before argparse runs.

    Rewriting in argv keeps argparse prefix matching (such as ``--config``) unambiguous while
    still accepting legacy spellings with a single deprecation warning per flag.
    """
    normalized: list[str] = []
    warnings: list[str] = []
    warned: set[str] = set()
    after_double_dash = False
    for arg in argv:
        if after_double_dash:
            normalized.append(arg)
            continue
        if arg == "--":
            after_double_dash = True
            normalized.append(arg)
            continue
        replaced = False
        for old, canonical in _DEPRECATED_GLOBAL_FLAGS.items():
            if arg == old or arg.startswith(f"{old}="):
                normalized.append(canonical + arg[len(old) :])
                if old not in warned:
                    warned.add(old)
                    warnings.append(
                        f"{old} is deprecated and will be removed in a future release; use {canonical} or -c instead."
                    )
                replaced = True
                break
        if not replaced:
            normalized.append(arg)
    return normalized, warnings


def unwrap_type(annotation: typing.Any) -> typing.Tuple[typing.Any, bool]:
    origin = typing.get_origin(annotation)
    if origin is typing.Union:
        args = typing.get_args(annotation)
        # Handle Optional (Union[X, NoneType])
        non_none_args = [arg for arg in args if arg is not type(None)]
        if len(non_none_args) == 1:
            return non_none_args[0], True
    return annotation, False


def add_global_args(
    parser: argparse.ArgumentParser,
    docs: typing.Optional[typing.List[str]] = None,
) -> typing.Set[str]:
    """
    Adds the global (non-Config) CLI arguments. Both the runtime parser and the docs
    generator build these from this single definition so the two cannot drift apart.

    Appends a markdown doc row for each argument to `docs` and returns the set of
    argparse dests so callers can separate global args from Config overrides.
    """
    if docs is None:
        docs = []

    actions = [
        parser.add_argument(
            "-c",
            "--config-file",
            dest="config_file",
            help="Config File (--config_file is deprecated; use --config-file or -c)",
            required=False,
        ),
        parser.add_argument("-a", "--analyze", nargs="*", help="Path to a report directories to analyze", required=False),
        parser.add_argument("-u", "--unified_analysis_dir", help="Unified analysis directory path", required=False),
        parser.add_argument(
            "--analyze-labels",
            nargs="+",
            metavar="LABEL",
            help="Display names for the --analyze report directories, in the same order. The unified analysis legend uses them",
            required=False,
        ),
        parser.add_argument(
            "--analyze-rate",
            help="Request rate on the QPS axis of the analysis charts: the achieved rate or the requested (configured) rate",
            default="achieved",
            choices=list(RATE_CHOICES),
        ),
        parser.add_argument(
            "--analyze-latency-stat",
            metavar="STAT",
            help="Latency statistic in the analysis charts: mean, median, min, max or a percentile such as p90 or p99",
            default="mean",
        ),
        parser.add_argument(
            "--analyze-group-by-labels",
            nargs="+",
            metavar="LABELS",
            help="Group the requests of each --analyze report directory by request label and summarize each group. "
            "Each value is one grouping of comma-separated labels: 'tenant tenant,priority' summarizes per tenant and "
            "per (tenant, priority) pair. Needs the per-request report of the run",
            required=False,
        ),
        parser.add_argument(
            "--log-level", help="Logging level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]
        ),
    ]

    for action in actions:
        flags = ", ".join(f"`{opt}`" for opt in action.option_strings)
        if action.choices is not None:
            arg_type = f"Enum ({', '.join(str(choice) for choice in action.choices)})"
        elif action.nargs in ("*", "+"):
            arg_type = "list of str"
        else:
            arg_type = "str"
        help_text = action.help or ""
        if action.default is not None:
            help_text = f"{help_text} (default: {action.default})"
        docs.append(f"| {flags} | {arg_type} | {help_text} |")

    return {action.dest for action in actions}


def _register_flag(
    parser: argparse.ArgumentParser | argparse._ArgumentGroup,
    arg_name: str,
    deprecated_arg_name: typing.Optional[str],
    arg_type: typing.Callable[[str], object],
    help_text: str,
    choices: typing.Optional[typing.List[str]] = None,
) -> None:
    parser.add_argument(arg_name, type=arg_type, choices=choices, help=help_text, default=argparse.SUPPRESS)
    if deprecated_arg_name is not None:
        parser.add_argument(
            deprecated_arg_name, type=arg_type, choices=choices, help=argparse.SUPPRESS, default=argparse.SUPPRESS
        )


def add_pydantic_args(
    parser: argparse.ArgumentParser | argparse._ArgumentGroup,
    model_cls: type[BaseModel],
    prefix: str = "",
    docs: typing.Optional[typing.List[str]] = None,
) -> typing.List[str]:
    """
    Recursively adds argparse arguments corresponding to a Pydantic model's fields.
    Returns a list of markdown doc strings for each argument.
    """
    if docs is None:
        docs = []

    for name, field in model_cls.model_fields.items():
        canonical_name = field.serialization_alias or name
        arg_name = f"--{prefix}{canonical_name}"
        deprecated_arg_name = f"--{prefix}{name}" if canonical_name != name else None
        help_text = field.description or f"Matches {prefix}{canonical_name} in config"
        if field.deprecated:
            detail = field.deprecated if isinstance(field.deprecated, str) else "deprecated"
            help_text = f"{help_text} (Deprecated: {detail})"
        # argparse %-formats help strings, so a literal "%" in a description must be "%%" there (not in the docs).
        arg_help = help_text.replace("%", "%%")

        annotation, is_optional = unwrap_type(field.annotation)
        origin = typing.get_origin(annotation)

        # Recurse into nested BaseModels
        if isinstance(annotation, type) and issubclass(annotation, BaseModel):
            # To avoid "Nesting argument groups is deprecated" warnings, just keep using the same parser parent when possible
            # or add an argument group on the top level parser if `parser` is ArgumentParser
            target_parser = parser
            if isinstance(parser, argparse.ArgumentParser):
                target_parser = parser.add_argument_group(f"{prefix}{canonical_name} configuration")
            add_pydantic_args(target_parser, annotation, prefix=f"{prefix}{canonical_name}.", docs=docs)
        elif isinstance(annotation, type) and issubclass(annotation, Enum):
            choices = [e.value for e in annotation]
            _register_flag(parser, arg_name, deprecated_arg_name, str, arg_help, choices=choices)
            docs.append(f"| `{arg_name}` | Enum ({', '.join(choices)}) | {help_text} |")
        elif annotation is SecretStr:
            # A credential. Taken on the command line as a plain string, and masked
            # by inference_perf.config.redaction wherever the config is rendered.
            _register_flag(parser, arg_name, deprecated_arg_name, str, arg_help)
            docs.append(f"| `{arg_name}` | str | {help_text} |")
        elif annotation is bool:
            # We accept "true", "1", "yes" as true, anything else as false
            _register_flag(
                parser,
                arg_name,
                deprecated_arg_name,
                lambda x: str(x).lower() in ["true", "1", "yes"],
                f"{arg_help} (true/false)",
            )
            docs.append(f"| `{arg_name}` | boolean | {help_text} |")
        elif annotation in (int, float, str):
            _register_flag(parser, arg_name, deprecated_arg_name, annotation, arg_help)
            docs.append(f"| `{arg_name}` | {annotation.__name__} | {help_text} |")
        else:
            is_json = False
            if origin in (list, dict, typing.List, typing.Dict) or (
                isinstance(annotation, type) and issubclass(annotation, (list, dict))
            ):
                is_json = True
            elif origin is typing.Union:
                args = typing.get_args(annotation)
                if any(typing.get_origin(arg) in (list, dict, typing.List, typing.Dict) for arg in args):
                    is_json = True

            if is_json:
                _register_flag(parser, arg_name, deprecated_arg_name, json.loads, f"{arg_help} (JSON string)")
                docs.append(f"| `{arg_name}` | JSON | {help_text} |")
            else:
                _register_flag(parser, arg_name, deprecated_arg_name, str, f"{arg_help} (handled as string)")
                docs.append(f"| `{arg_name}` | string | {help_text} |")
                # A field that is a model OR a scalar (e.g. a Distribution or an expression
                # string) keeps the model's nested flags too, so `--x.mean 600` still works.
                models = [
                    arg
                    for arg in typing.get_args(annotation)
                    if origin is typing.Union and isinstance(arg, type) and issubclass(arg, BaseModel)
                ]
                if len(models) == 1:
                    add_pydantic_args(parser, models[0], prefix=f"{prefix}{canonical_name}.", docs=docs)

    return docs


def unflatten_dict(flat_dict: dict[str, typing.Any]) -> dict[str, typing.Any]:
    """
    Converts a flat dictionary with dot-separated keys to a nested dictionary.
    """
    result: dict[str, typing.Any] = {}
    for key, value in flat_dict.items():
        if value is None:
            continue
        parts = key.split(".")
        d = result
        for i, part in enumerate(parts[:-1]):
            d = d.setdefault(part, {})
            if not isinstance(d, dict):
                raise ValueError(
                    f"--{key} conflicts with --{'.'.join(parts[: i + 1])}: set the whole value or its fields, not both."
                )
        if isinstance(d.get(parts[-1]), dict):
            raise ValueError(f"--{key} conflicts with --{key}.*: set the whole value or its fields, not both.")
        d[parts[-1]] = value
    return result
