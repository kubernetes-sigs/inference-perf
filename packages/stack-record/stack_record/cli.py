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

"""Standalone zero-ML CLI: `python3 -m stack_record capture|validate|export-schema`."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from stack_record.api import TargetUnresolvedError, capture_once
from stack_record.contract import StackRecord, StackRecordBase, load_artifact
from stack_record.docker import capture_docker_once
from stack_record.publication import PublicationPolicy, evaluate_publication
from stack_record.scrub import ScrubPolicy


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="stack-record", description="Kubernetes stack record CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_cap = sub.add_parser("capture", help="Capture a live cluster stack record (read-only)")
    p_cap.add_argument("-n", "--namespace", action="append", required=True, help="Namespace to read (repeatable)")
    p_cap.add_argument("--context", default=None, help="kubectl context")
    p_cap.add_argument("-l", "--selector", default=None, help="Optional Pod label selector")
    p_cap.add_argument(
        "--target-ref",
        default=None,
        help="Benchmark target as Kind/namespace/name (for example InferencePool/ns/name). "
        "The record then holds only objects reachable from it.",
    )
    p_cap.add_argument(
        "--target-url",
        default=None,
        help="Benchmark target URL, resolved to a Gateway, HTTPRoute, or Service.",
    )
    p_cap.add_argument("--no-scrub", action="store_true", help="Emit the unscrubbed record (never publish this)")
    p_cap.add_argument("--policy", default=None, help="Path to a scrub policy YAML")
    p_cap.add_argument("--eid", default=None, help="Experiment ID to join with benchmark-report.yaml")
    p_cap.add_argument("-o", "--out", default=None, help="Write JSON output to file instead of stdout")

    p_dcap = sub.add_parser("capture-docker", help="Capture a live Docker host stack record (read-only)")
    p_dcap.add_argument(
        "-c",
        "--container",
        action="append",
        default=None,
        help="Target container ID or name (repeatable; defaults to all running containers)",
    )
    p_dcap.add_argument("--all", action="store_true", help="Include stopped containers when no -c target is specified")
    p_dcap.add_argument("--no-scrub", action="store_true", help="Emit the unscrubbed record (never publish this)")
    p_dcap.add_argument("--policy", default=None, help="Path to a scrub policy YAML")
    p_dcap.add_argument("--eid", default=None, help="Experiment ID to join with benchmark-report.yaml")
    p_dcap.add_argument("-o", "--out", default=None, help="Write JSON output to file instead of stdout")

    p_val = sub.add_parser("validate", help="Validate a stack-record JSON file")
    p_val.add_argument("path", help="Path to stack-record.json")
    p_val.add_argument(
        "--publication-gate",
        action="store_true",
        help="Also apply the example consumer publication policy",
    )
    p_val.add_argument("--publication-policy", default=None, help="Path to a publication policy YAML")
    p_val.add_argument("--policy", default=None, help="Path to the scrub policy YAML the consumer trusts")

    p_sch = sub.add_parser("export-schema", help="Export base (open) or concrete (strict) JSON Schema")
    p_sch.add_argument("--kind", choices=("base", "record", "k8s"), default="base")

    args = parser.parse_args(argv)

    if args.cmd == "capture":
        pol = ScrubPolicy.load(args.policy) if args.policy else None
        try:
            rec = capture_once(
                namespaces=args.namespace,
                context=args.context,
                label_selector=args.selector,
                target_ref=args.target_ref,
                target_url=args.target_url,
                run_eid=args.eid,
                scrub=not args.no_scrub,
                policy=pol,
            )
        except TargetUnresolvedError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 3
        out_str = rec.model_dump_json(indent=2, exclude_none=True)
        if args.out:
            Path(args.out).write_text(out_str + "\n", encoding="utf-8")
        else:
            print(out_str)
        return 0

    if args.cmd == "capture-docker":
        pol = ScrubPolicy.load(args.policy) if args.policy else None
        try:
            rec = capture_docker_once(
                target_containers=args.container,
                all_containers=args.all,
                run_eid=args.eid,
                scrub=not args.no_scrub,
                policy=pol,
            )
        except TargetUnresolvedError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 3
        out_str = rec.model_dump_json(indent=2, exclude_none=True)
        if args.out:
            Path(args.out).write_text(out_str + "\n", encoding="utf-8")
        else:
            print(out_str)
        return 0

    if args.cmd == "validate":
        data = json.loads(Path(args.path).read_text(encoding="utf-8"))
        art = load_artifact(data)
        if args.publication_gate and isinstance(art, StackRecord):
            issues = evaluate_publication(
                art,
                pub_policy=PublicationPolicy.load(args.publication_policy) if args.publication_policy else None,
                scrub_policy=ScrubPolicy.load(args.policy) if args.policy else None,
            )
        else:
            issues = art.validate()
        print(json.dumps([i.model_dump(mode="json") for i in issues], indent=2))
        return 1 if issues else 0

    if args.cmd == "export-schema":
        schema = StackRecordBase.base_json_schema() if args.kind == "base" else StackRecord.model_json_schema()
        print(json.dumps(schema, indent=2))
        return 0

    return 2


if __name__ == "__main__":
    sys.exit(main())
