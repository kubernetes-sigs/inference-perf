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
import typing
from enum import Enum
from pydantic import BaseModel, SecretStr

from inference_perf.analysis.analyze import RATE_CHOICES
from inference_perf.config.common import Distribution, LegacyDistributionBlock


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
        parser.add_argument("-c", "--config_file", help="Config File", required=False),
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
        arg_name = f"--{prefix}{name}"
        help_text = field.description or f"Matches {prefix}{name} in config"
        # argparse %-formats help strings, so a literal "%" in a description must be "%%" there (not in the docs).
        arg_help = help_text.replace("%", "%%")

        annotation, is_optional = unwrap_type(field.annotation)
        # Pydantic hoists a field's own Annotated metadata into field.metadata, but
        # leaves it in place inside Optional[Annotated[...]]; look in both.
        legacy_block = next((m for m in field.metadata if isinstance(m, LegacyDistributionBlock)), None)
        if typing.get_origin(annotation) is typing.Annotated:
            inner, *metadata = typing.get_args(annotation)
            legacy_block = legacy_block or next((m for m in metadata if isinstance(m, LegacyDistributionBlock)), None)
            annotation = inner
        origin = typing.get_origin(annotation)

        # Recurse into nested BaseModels
        if isinstance(annotation, type) and issubclass(annotation, BaseModel):
            # To avoid "Nesting argument groups is deprecated" warnings, just keep using the same parser parent when possible
            # or add an argument group on the top level parser if `parser` is ArgumentParser
            target_parser = parser
            if isinstance(parser, argparse.ArgumentParser):
                target_parser = parser.add_argument_group(f"{prefix}{name} configuration")
            add_pydantic_args(target_parser, annotation, prefix=f"{prefix}{name}.", docs=docs)
        elif isinstance(annotation, type) and issubclass(annotation, Enum):
            choices = [e.value for e in annotation]
            parser.add_argument(arg_name, type=str, choices=choices, help=arg_help, default=argparse.SUPPRESS)
            docs.append(f"| `{arg_name}` | Enum ({', '.join(choices)}) | {help_text} |")
        elif annotation is SecretStr:
            # A credential. Taken on the command line as a plain string, and masked
            # by inference_perf.config.redaction wherever the config is rendered.
            parser.add_argument(arg_name, type=str, help=arg_help, default=argparse.SUPPRESS)
            docs.append(f"| `{arg_name}` | str | {help_text} |")
        elif annotation is bool:
            # We accept "true", "1", "yes" as true, anything else as false
            parser.add_argument(
                arg_name,
                type=lambda x: str(x).lower() in ["true", "1", "yes"],
                help=f"{arg_help} (true/false)",
                default=argparse.SUPPRESS,
            )
            docs.append(f"| `{arg_name}` | boolean | {help_text} |")
        elif annotation in (int, float, str):
            parser.add_argument(arg_name, type=annotation, help=arg_help, default=argparse.SUPPRESS)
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
                parser.add_argument(arg_name, type=json.loads, help=f"{arg_help} (JSON string)", default=argparse.SUPPRESS)
                docs.append(f"| `{arg_name}` | JSON | {help_text} |")
            else:
                parser.add_argument(arg_name, type=str, help=f"{arg_help} (handled as string)", default=argparse.SUPPRESS)
                docs.append(f"| `{arg_name}` | string | {help_text} |")
                # A field that still accepts the deprecated distribution block keeps the
                # block's nested flags too, so `--x.mean 600` works until the block goes.
                if legacy_block is not None:
                    add_pydantic_args(parser, Distribution, prefix=f"{prefix}{name}.", docs=docs)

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
